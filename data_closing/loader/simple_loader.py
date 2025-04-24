import os
import json
from typing import Any, Dict, List, Tuple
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
class SimpleVideoLoader(ABCLoader):
    """
    A simple video loader that:
        1. Searches for raw h264/h265 video files.
        2. Optionally deduplicates and validates files.
        3. Decodes them into .mp4 and .json.
        4. Parses header information via parsers.

    Args:
        header_parsers (List[Dict]): List of parser configs.
        decoder (Dict): Decoder config for ExtractToolWrapper.
        directory (str): Input directory to search video files.
        intermediate_dir (str): Output directory to store intermediate results.
        enable_deduplicate (bool): Whether to deduplicate files.
        enable_validate (bool): Whether to validate files.
        extensions (Tuple): Supported video extensions.
        over_written (bool): Over-written decode results.
    """
    def __init__(
        self,
        header_parsers: List[Dict[str, Any]],
        decoder: Dict[str, Any],
        directory: str,
        intermediate_dir: str,
        enable_deduplicate: bool = True,
        enable_validate: bool = True,
        extensions: Tuple[str, ...] = ('.h264', '.h265', ".264", ".265"),
        over_written: bool = True,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.intermediate_dir = intermediate_dir
        self.enable_deduplicate = enable_deduplicate
        self.enable_validate = enable_validate
        self.extensions = extensions
        self.over_written = over_written

        self._header_parsers: List[ABCParser] = [
            build_from_cfg(
                header_parser_cfg,
                PARSER) for header_parser_cfg in header_parsers]
        self._decoder: ExtractToolWrapper = build_from_cfg(decoder, DECODER)

    def load(self) -> List[Dict[str, Any]]:
        """
        Main loading process. Parses and decodes H264/H265 files.

        Returns:
            List[Dict[str, Any]]: Parsed metadata and header results for each video.
        """
        os.makedirs(self.intermediate_dir, exist_ok=True)

        # 1. Search for video files
        logger.info(f"[Loader] Searching for video files in: {self.directory}")
        video_files, video_names = get_file_list(self.directory, self.extensions)
        logger.info(f"[Loader] Found {len(video_files)} video files.")

        # 2. Deduplication and validation
        video_files = self._dedup(video_files) if self.enable_deduplicate else video_files
        video_files = self._validate(video_files) if self.enable_validate else video_files
        logger.info(f"[Loader] Remaining {len(video_files)} valid and unique video files.")

        # 3. Decode and parse headers
        results = []
        # TODO: 对于解码失败的情况如何处理？目前是依然传递给下游，下游需要检查 h264_result["is_success"] 是否为 True
        time_start = timer()
        for file in tqdm(video_files, desc="[Loader] Decording..."):
            basename = os.path.splitext(os.path.basename(file))[0]
            is_legal, standardized_name = standardize_file_name(basename)
            base_dir = os.path.join(self.intermediate_dir, standardized_name)
            
            output_mp4_path = f"{base_dir}.mp4"
            output_json_path = f"{base_dir}.json"
            if self.over_written:
                decode_result = self._decoder.decode(file, output_mp4_path, output_json_path)
            else:
                if os.path.exists(output_mp4_path) and os.path.exists(output_json_path):
                    logger.info(f"[Loader] Used cached result for: {file}.")
                    decode_result = (output_mp4_path, output_json_path)
                else:
                    logger.warning(f"[Loader] Skipping cached result, output not found for: {file}.")
                    decode_result = None  # explicitly set if file missing
                    
                
            h264_file_result = {"metainfo": {}}
            parsed_headers = {}
            if decode_result is not None:
                try:
                    with open(output_json_path, 'r') as fp:
                        json_data: Dict[str, Any] = json.load(fp)
                    for parser in self._header_parsers:
                        parsed_result = parser.parse(json_data)
                        if parsed_result:
                            parsed_headers.update(parsed_result)
                    h264_file_result["metainfo"]["is_parsed_success"] = True
                except json.JSONDecodeError:
                    logger.error(f"[Loader/Decode] Error decoding JSON from {output_json_path}")
                    h264_file_result["metainfo"]["is_parsed_success"] = False
                    json_data = {}
            else:
                logger.error(f"[Loader/Decode] Error decoding video from {file}")
                h264_file_result["metainfo"]["is_parsed_success"] = False
                parsed_headers = {}
                json_data = {}
            h264_file_result["metainfo"]["video_file"] = output_mp4_path
            h264_file_result["metainfo"]["json_file"] = output_json_path
            h264_file_result["metainfo"]["raw_ai_info"] = json_data
            h264_file_result["parsed_headers"] = parsed_headers
            results.append(h264_file_result)
        
        logger.info(f"[Loader/Decode] Time cost: {round(timer() - time_start, 2)} s.")
        return results

    def _dedup(self, video_files: List[str], hash_algorithm: str = 'md5') -> List[str]:
        """
        Deduplicates video files using file content hash.

        Args:
            video_files (List[str]): List of input file paths.
            hash_algorithm (str): Hash algorithm, e.g. 'md5', 'sha256'.

        Returns:
            List[str]: Deduplicated file list.
            
        # TODO:
        # (1) fastup or other efficent method.
        # (2) global dedup.
        """
        seen_hashes = set()
        unique_files = []
        for file_path in video_files:
            file_hash = calculate_file_hash(file_path, hash_algorithm=hash_algorithm)
            if file_hash and file_hash not in seen_hashes:
                seen_hashes.add(file_hash)
                unique_files.append(file_path)
            else:
                logger.warning(f"[Loader/Dedup] Skipped duplicate: {file_path}")
        return unique_files

    def _validate(self, video_files: List[str]) -> List[str]:
        """
        Placeholder for file validation logic.

        Args:
            video_files (List[str]): List of video paths.

        Returns:
            List[str]: Validated file paths.

        TODO:
            - Implement video file validation (e.g., check if decodable or corrupted).
        """
        return video_files