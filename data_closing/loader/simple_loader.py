import json
import os

from typing import Any, Dict, List
from ..core.registry.registry import build_from_cfg
from .abc_loader import ABCLoader

from ..registry import LOADER
from .registry import PARSER, DECODER


@LOADER.register_module()
class SimpleVideoLoader(ABCLoader):
    def __init__(
            self,
            header_parser,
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

        self._header_parser = build_from_cfg(header_parser, PARSER)
        self._decoder = build_from_cfg(decoder, DECODER)

    def load(self) -> List[Dict[str, Any]]:
        """
        从文件夹中查找 h264 视频，并解析头部信息和分离视频流数据.

        Returns:
            List[Dict[str, Any]]: key 为视频文件路径，value 为经过 parser 解析后的帧头数据
        """
        # 递归查找 self.directory 下所有以 h264, h265 为扩展类型的文件
        video_files = []
        for root, _, files in os.walk(self.directory):
            for file in files:
                if file.lower().endswith(('.h264', '.h265', ".264", ".265")):
                    video_files.append(os.path.abspath(os.path.join(root, file)))

        results = []
        for file in video_files:
            basename = os.path.splitext(os.path.basename(file))[0]
            base_dir = os.path.join(self.intermediate_dir, basename)

            output_mp4_path = os.path.join(base_dir, 'output.mp4')
            output_json_path = os.path.join(base_dir, 'output.json')
            decode_result = self._decoder.decode(file, output_mp4_path, output_json_path)

            h264_result = {}
            if decode_result[0]:
                with open(output_json_path, 'r') as fp:
                    json_data: Dict[str, Any] = json.load(fp)
                json_data = self._header_parser.parse(json_data)
                h264_result["is_success"] = True
            else:
                json_data = {}
                h264_result["is_success"] = False
            h264_result["video_file"] = output_mp4_path
            h264_result["json_file"] = output_json_path
            h264_result["ai_data"] = json_data
        return results

    def _dedup(self):
        raise NotImplementedError

    def _validate(self):
        raise NotImplementedError
