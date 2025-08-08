import os
import json
from typing import Any, Dict, List, Optional, Tuple, Union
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
class SimplePipelineLoader(ABCLoader):
    """
    SimpleVerticalLoader 读取单个视频进行处理，和原来的 SimpleVideoLoader 结合使用。
    或者在 Pipeline 中使用
    """

    def __init__(self,
                 intermediate_dir: str,
                 header_parsers: List[Dict[str, Any]],
                 decoder: Dict[str, Any],
                 over_written: bool = True,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.intermediate_dir = intermediate_dir
        self._header_parsers: List[ABCParser] = [
            build_from_cfg(
                header_parser_cfg,
                PARSER) for header_parser_cfg in header_parsers]
        self._decoder: ExtractToolWrapper = build_from_cfg(decoder, DECODER)
        self.over_written = over_written
        os.makedirs(self.intermediate_dir, exist_ok=True)

    def load(self, file) -> List[Dict[str, Any]]:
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
                logger.warning(
                    f"[Loader] Skipping cached result, output not found for: {file}.")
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
                # @20250731 只有 ExtractTool 正常运行、指定的 HeaderParser 都正常解析到了帧头才算是一次正确的解析
                h264_file_result["metainfo"]["is_parsed_success"] = len(parsed_headers) > 0 and all(
                    len(parsed_headers[k]) > 0 for k in parsed_headers)
                # @20250731 对于 ExtractTool 正常运行（有原始的 mp4 + 帧头 json 文件），但是帧头解析出错
                # 可以通过 ignore_error_when_parse_failed 参数来强制覆写 is_parsed_success，使其依然可以通过后面的感知增强/问题回归
                if self.ignore_error_when_parse_failed and not h264_file_result["metainfo"]["is_parsed_success"]:
                    h264_file_result["metainfo"]["is_parsed_success"] = True
            except json.JSONDecodeError as e:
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
        return [h264_file_result]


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
        intermediate_dir (str): Output directory to store intermediate results.
        over_written (bool): Over-written decode results.
    """

    def __init__(
        self,
        header_parsers: List[Dict[str, Any]],
        decoder: Dict[str, Any],
        intermediate_dir="/tmp/data_closing",
        over_written: bool = True,
    ) -> None:
        super().__init__()
        self.intermediate_dir = intermediate_dir
        self.over_written = over_written
        self._loader_instance = SimplePipelineLoader(
            intermediate_dir=intermediate_dir,
            header_parsers=header_parsers,
            decoder=decoder,
            over_written=over_written)

    def load(self, video_files) -> List[Dict[str, Any]]:
        # 3. Decode and parse headers
        results = []
        # TODO: 对于解码失败的情况如何处理？目前是依然传递给下游，下游需要检查 h264_result["is_success"] 是否为 True
        time_start = timer()
        for file in tqdm(video_files, desc="[Loader] Decoding..."):
            result = self._loader_instance.load(file)[0]
            results.append(result)
        logger.info(f"[Loader/Decode] Time cost: {round(timer() - time_start, 2)} s.")
        return results
