from .abc_saver import ABCSaver
from ..registry import SAVER
from .. import const
import os
import shutil
import json


@SAVER.register_module()
class SimpleSaver(ABCSaver):
    def __init__(self, directory: str):
        self.directory = directory

    def save(self, data):
        if not os.path.exists(self.directory):
            os.makedirs(self.directory)
        for video_result in data:
            meta_info = video_result["metainfo"]
            parsed_headers = video_result["parsed_headers"]
            filter_results = video_result["filter_results"]
            mp4_path = meta_info["video_file"]
            # raw_json_path = meta_info["json_file"]

            fname = os.path.splitext(os.path.split(mp4_path)[-1])[0]
            dst_base = os.path.join(self.directory, fname)

            dst_mp4_path = f"{dst_base}.mp4"
            raw_json_path = f"{dst_base}.{const.FILE_SUFFIX_RAW}"
            dst_parsed_headers_path = f"{dst_base}.{const.FILE_SUFFIX_PARSED}"
            dst_filter_results = f"{dst_base}.{const.FILE_SUFFIX_FILTER}"

            shutil.move(mp4_path, dst_mp4_path)
            shutil.move(meta_info["json_file"], raw_json_path)
            with open(dst_parsed_headers_path, "w") as fp:
                json.dump(parsed_headers, fp, indent=2, ensure_ascii=False)
            with open(dst_filter_results, "w") as fp:
                json.dump(filter_results, fp, indent=2, ensure_ascii=False)
