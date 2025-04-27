import os
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from loguru import logger
from tqdm import tqdm
from timeit import default_timer as timer

from ..core.registry.registry import build_from_cfg
from .abc_loader import ABCLoader, PARSER, DECODER
from .decoder.extract_tool_wrapper import ExtractToolWrapper
from .parser.abc_parser import ABCParser
from ..registry import LOADER
from ..utils.common_io_utils import (
    calculate_file_hash,
    get_file_list,
    standardize_file_name,
)


@LOADER.register_module()
class RawVideoLoader(ABCLoader):
    """
    A video loader for raw h264/h265 files that:
        1. Searches for video files (.avi/.mp4).
        2. Deduplicates and validates files (optional).
        3. Loads associated .json metadata if exists.

    Args:
        directory (str): Directory containing video files.
        intermediate_dir (str): Output path for intermediate files.
        enable_deduplicate (bool): Whether to deduplicate files.
        enable_validate (bool): Whether to validate files.
        header_parsers (List[Dict]): List of parser configs.
        decoder (Dict): Decoder config for ExtractToolWrapper.
        extensions (Tuple): Supported file extensions.
        over_written (bool): Whether to overwrite decode results.
    """

    METAINFO_REQ_KEYS = ("parsed",)
    METAINFO_REQ_KEYS_HEADER = "parsed"

    def __init__(
        self,
        directory: str,
        intermediate_dir: str,
        enable_deduplicate: bool = True,
        enable_validate: bool = True,
        header_parsers: Optional[List[Dict[str, Any]]] = None,
        decoder: Optional[Dict[str, Any]] = None,
        extensions: Tuple[str, ...] = (".avi", ".mp4"),
        over_written: bool = True,
    ) -> None:
        super().__init__()

        self.directory = directory
        self.intermediate_dir = intermediate_dir
        self.enable_deduplicate = enable_deduplicate
        self.enable_validate = enable_validate
        self.extensions = extensions
        self.over_written = over_written

        # Build parser and decoder if configs are provided
        header_parsers = header_parsers or []
        self._header_parsers: List[ABCParser] = [
            build_from_cfg(cfg, PARSER) for cfg in header_parsers
        ]

        self._decoder: Optional[ExtractToolWrapper] = (
            build_from_cfg(decoder, DECODER) if decoder else None
        )

    def load(self) -> List[Dict[str, Any]]:
        """
        Main entry to load and parse video files.

        Returns:
            List[Dict[str, Any]]: Result list with video metadata.
        """
        os.makedirs(self.intermediate_dir, exist_ok=True)

        logger.info(f"[Loader] Searching for video files in: {self.directory}")
        video_files, _ = get_file_list(self.directory, self.extensions)
        logger.info(f"[Loader] Found {len(video_files)} video files.")

        if self.enable_deduplicate:
            video_files = self._dedup(video_files)

        if self.enable_validate:
            video_files = self._validate(video_files)

        logger.info(f"[Loader] {len(video_files)} valid and unique video files to process.")

        results = []
        time_start = timer()

        for video_path in tqdm(video_files, desc="[Loader] Processing"):
            basename, ext = os.path.splitext(os.path.basename(video_path))
            is_legal, standardized_name = standardize_file_name(basename)
            if not is_legal:
                logger.warning(f"[Loader] Skipping illegal name: {basename}")
                continue

            output_json_path = os.path.join(
                os.path.dirname(video_path), f"{basename}.{self.METAINFO_REQ_KEYS_HEADER}.json"
            )

            file_result = {"metainfo": {}, "parsed_headers": {}}
            json_data = {}

            if os.path.exists(output_json_path):
                try:
                    with open(output_json_path, "r") as f:
                        json_data = json.load(f)
                        file_result["metainfo"]["is_parsed_success"] = True
                except json.JSONDecodeError:
                    logger.error(f"[Loader] Failed to parse JSON: {output_json_path}")
                    file_result["metainfo"]["is_parsed_success"] = False
            else:
                logger.warning(f"[Loader] JSON file not found: {output_json_path}")
                file_result["metainfo"]["is_parsed_success"] = False

            file_result["metainfo"].update({
                "video_file": video_path,
                "json_file": output_json_path,
                "raw_ai_info": json_data,
            })

            results.append(file_result)

        logger.info(f"[Loader] Total time: {round(timer() - time_start, 2)}s")
        return results

    def _dedup(self, video_files: List[str], hash_algorithm: str = "md5") -> List[str]:
        """
        Deduplicate by file hash.

        Args:
            video_files (List[str]): List of video files.
            hash_algorithm (str): Hash method.

        Returns:
            List[str]: Deduplicated files.
        """
        seen_hashes = set()
        unique_files = []

        for path in video_files:
            file_hash = calculate_file_hash(path, hash_algorithm=hash_algorithm)
            if file_hash and file_hash not in seen_hashes:
                seen_hashes.add(file_hash)
                unique_files.append(path)
            else:
                logger.warning(f"[Loader/Dedup] Duplicate skipped: {path}")

        return unique_files

    def _validate(self, video_files: List[str]) -> List[str]:
        """
        Validate whether required .json exists.

        Args:
            video_files (List[str]): Input video list.

        Returns:
            List[str]: Files with valid metadata.
        """
        validated_files = []
        for video_path in video_files:
            video_dir = Path(video_path).parent
            video_name = Path(video_path).stem

            is_valid = all(
                os.path.exists(video_dir / f"{video_name}.{key}.json")
                for key in self.METAINFO_REQ_KEYS
            )

            if is_valid:
                validated_files.append(video_path)
            else:
                logger.warning(f"[Loader/Validate] Missing metadata for: {video_path}")

        return validated_files
