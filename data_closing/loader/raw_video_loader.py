import os
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from loguru import logger
from tqdm import tqdm
from timeit import default_timer as timer

from .. import const
from ..core.registry.registry import build_from_cfg
from .abc_loader import ABCLoader, PARSER, DECODER
from .simple_loader import SimplePipelineLoader
from .decoder.extract_tool_wrapper import ExtractToolWrapper
from .parser.abc_parser import ABCParser
from ..registry import LOADER
from ..utils.common_io_utils import (
    calculate_file_hash,
    get_file_list,
    standardize_file_name,
)


@LOADER.register_module()
class RawPipelineLoader(ABCLoader):
    def __init__(self, required_keys=None, **kwargs) -> None:
        super().__init__(**kwargs)
        if required_keys is None:
            required_keys = [const.FILE_SUFFIX_PARSED, const.FILE_SUFFIX_RAW]
        self.required_keys = required_keys

    def load(self, video_path) -> List[Dict[str, Any]]:
        if not self._is_valid(video_path) and not self.ignore_error_when_parse_failed:
            return [{
                "metainfo": {
                    "is_parsed_success": False,
                    "video_file": video_path,
                    "json_file": None,
                    "raw_ai_info": None,
                },
                "parsed_headers": {},
            }]
        basename, ext = os.path.splitext(os.path.basename(video_path))
        file_result = {"metainfo": {}, "parsed_headers": {}}

        # ======================================================================================== 解析 json 结果
        # 读取上一次经过 header_parsers 的结果。包含帧头解析/感知增强
        parsed_json_path = os.path.join(
            os.path.dirname(video_path), f"{basename}.{const.FILE_SUFFIX_PARSED}"
        )
        parsed_json_data = {}
        if os.path.exists(parsed_json_path):
            try:
                with open(parsed_json_path, "r") as f:
                    parsed_json_data = json.load(f)
                    file_result["metainfo"]["is_parsed_success"] = True
            except json.JSONDecodeError:
                logger.error(f"[Loader] Failed to parse JSON: {parsed_json_path}")
                file_result["metainfo"]["is_parsed_success"] = False
        else:
            logger.warning(f"[Loader] JSON file not found: {parsed_json_path}")
            file_result["metainfo"]["is_parsed_success"] = False

        # ======================================================================================== 原始帧头 json 结果
        # 读取上一次经过 decoder（ExtractTool）的原始结果。包含 ExtractTool 提取的原始结果
        raw_json_path = os.path.join(
            os.path.dirname(video_path), f"{basename}.{const.FILE_SUFFIX_RAW}"
        )
        raw_json_data = {}
        if os.path.exists(raw_json_path):
            try:
                with open(raw_json_path, "r") as f:
                    raw_json_data = json.load(f)
                    file_result["metainfo"]["is_raw_success"] = True
            except json.JSONDecodeError:
                logger.error(f"[Loader] Failed to raw JSON: {raw_json_path}")
                file_result["metainfo"]["is_raw_success"] = False
        else:
            logger.warning(f"[Loader] JSON file not found: {raw_json_path}")
            file_result["metainfo"]["is_raw_success"] = False

        # ======================================================================================== 问题回归 json 结果
        filter_json_path = os.path.join(
            os.path.dirname(video_path), f"{basename}.{const.FILE_SUFFIX_FILTER}"
        )
        filter_json_data = {}
        if os.path.exists(filter_json_path):
            try:
                with open(filter_json_path, "r") as f:
                    filter_json_data = json.load(f)
                    filter_json_data = {"filter_results": filter_json_data}
            except json.JSONDecodeError:
                logger.error(f"[Loader] Failed to raw JSON: {filter_json_path}")
                file_result["metainfo"]["is_raw_success"] = False

        file_result["metainfo"].update({
            "video_file": video_path,  # 原始视频文件路径
            "json_file": raw_json_path,  # 原始提取的 json 路径
            "raw_ai_info": raw_json_data,  # 经过 decoder（ExtractTool）的原始结果
        })
        file_result.update(**parsed_json_data)
        if len(filter_json_data) > 0:
            file_result.update(**filter_json_data)
        return [file_result]

    def _is_valid(self, video_file: str) -> bool:
        video_dir = Path(video_file).parent
        video_name = Path(video_file).stem

        is_valid = all(
            os.path.exists(video_dir / f"{video_name}.{key}")
            for key in self.required_keys
        )

        basename, ext = os.path.splitext(os.path.basename(video_file))
        is_legal = True
        # is_legal, standardized_name = standardize_file_name(basename)

        if is_valid and is_legal:
            return True
        else:
            if not is_legal:
                logger.warning(f"[Loader/Validate] Missing metadata for: {video_file}")
            else:
                logger.warning(f"[Loader] Skipping illegal name: {basename}")
            return False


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

    def __init__(
        self,
        over_written: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.over_written = over_written
        self._loader_instance = RawPipelineLoader()

    def load(self, video_files) -> List[Dict[str, Any]]:
        """
        Main entry to load and parse video files.

        Returns:
            List[Dict[str, Any]]: Result list with video metadata.
        """
        results = []
        time_start = timer()

        for video_path in tqdm(video_files, desc="[Loader] Processing"):
            file_result = self._loader_instance.load(video_path)[0]
            results.append(file_result)

        logger.info(f"[Loader] Total time: {round(timer() - time_start, 2)}s")
        return results
