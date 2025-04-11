import json
import os
from cv2 import log
from loguru import logger
from typing import Any, Dict, List
from ..core.registry.registry import build_from_cfg
from .abc_loader import ABCLoader, PARSER, DECODER
from .decoder.extract_tool_wrapper import ExtractToolWrapper
from .parser.abc_parser import ABCParser
from ..registry import LOADER


@LOADER.register_module()
class SimpleVideoLoader(ABCLoader):
    def __init__(
            self,
            header_parsers,
            decoder,
            directory,
            intermediate_dir,
            enable_deduplicate=True,
            enable_validate=True) -> None:
        super().__init__()
        self.directory = directory
        self.intermediate_dir = intermediate_dir
        self.enable_deduplicate = enable_deduplicate
        self.enable_validate = enable_validate

        self._header_parsers: List[ABCParser] = [
            build_from_cfg(
                header_parser_cfg,
                PARSER) for header_parser_cfg in header_parsers]
        self._decoder: ExtractToolWrapper = build_from_cfg(decoder, DECODER)

    def load(self) -> List[Dict[str, Any]]:
        """
        从文件夹中查找 h264 视频，并解析头部信息和分离视频流数据.

        Returns:
            List[Dict[str, Any]]: key 为视频文件路径，value 为经过 parser 解析后的帧头数据
        """

        if not os.path.exists(self.intermediate_dir):
            os.makedirs(self.intermediate_dir)

        # 1. 递归查找 self.directory 下所有以 h264, h265 为扩展类型的文件
        logger.info(f"Searching for video files in {self.directory}")
        original_video_files = []
        for root, _, files in os.walk(self.directory):
            for file in files:
                if file.lower().endswith(('.h264', '.h265', ".264", ".265")):
                    original_video_files.append(os.path.abspath(os.path.join(root, file)))
        logger.info(f"Found {len(original_video_files)} video files")

        # 2. 对视频文件进行去重和验证
        video_files = self._dedup(
            original_video_files) if self.enable_deduplicate else original_video_files
        video_files = self._validate(video_files) if self.enable_validate else video_files
        logger.info(f"After deduplication and validation, {len(video_files)} video files remain")
        logger.info(f"The removed video files are: {set(original_video_files) - set(video_files)}")

        # 3. 对每个视频文件进行解码
        logger.info(f"Decoding h264 video files...")
        results = []
        # TODO: 对于解码失败的情况如何处理？目前是依然传递给下游，下游需要检查 h264_result["is_success"] 是否为 True
        for file in video_files:
            basename = os.path.splitext(os.path.basename(file))[0]
            base_dir = os.path.join(self.intermediate_dir, basename)

            output_mp4_path = f"{base_dir}.mp4"
            output_json_path = f"{base_dir}.json"
            decode_result = self._decoder.decode(file, output_mp4_path, output_json_path)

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
                    logger.error(f"Error decoding JSON from {output_json_path}")
                    h264_file_result["metainfo"]["is_parsed_success"] = False
                    json_data = {}
            else:
                logger.error(f"Error decoding video from {file}")
                h264_file_result["metainfo"]["is_parsed_success"] = False
                parsed_headers = {}
                json_data = {}
            h264_file_result["metainfo"]["video_file"] = output_mp4_path
            h264_file_result["metainfo"]["json_file"] = output_json_path
            h264_file_result["metainfo"]["raw_ai_info"] = json_data
            h264_file_result["parsed_headers"] = parsed_headers
            results.append(h264_file_result)
        return results

    def _dedup(self, video_files) -> List[str]:
        # TODO: 根据文件名去重？还是其他的 fastdup？
        return video_files

    def _validate(self, video_files) -> List[str]:
        # TODO: 如何验证有效性？
        return video_files
