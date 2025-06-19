from loguru import logger
from .abc_saver import ABCSaver
from ..registry import SAVER
from .. import const
import os
import shutil
import json
import numpy as np


def move_with_overwrite(
    src_path: str,
    dst_path: str,
    overwrite: bool = False
) -> None:
    if os.path.normpath(dst_path) == os.path.normpath(src_path):
        return
    if os.path.exists(dst_path) and not overwrite:
        logger.warning(
            f"[Saver] File already exists, skipping: {dst_path}, you can set overwrite=True to force overwrite."
        )
    else:
        shutil.move(src_path, dst_path)


def save_json_with_overwrite(
    dst_path: str,
    data: dict,
    overwrite: bool = False
) -> None:
    if os.path.exists(dst_path) and not overwrite:
        logger.warning(
            f"[Saver] File already exists, skipping: {dst_path}, you can set overwrite=True to force overwrite."
        )
    else:
        with open(dst_path, "w") as fp:
            # json.dump(data, fp, indent=2, ensure_ascii=False)
            json.dump(data, fp, ensure_ascii=False)


@SAVER.register_module()
class SimpleSaver(ABCSaver):
    def __init__(self, directory: str, overwrite: bool = False):
        self.directory = directory
        self.overwrite = overwrite

    def save(self, data):
        if not os.path.exists(self.directory):
            os.makedirs(self.directory)
        for video_result in data:
            meta_info = video_result["metainfo"]
            # 对于没有所需要保存的 keys 时跳过
            REQUEST_SAVE_HEADER_KEYS = ["parsed_headers", "extractor_results"]
            parsed_headers = {
                k: video_result[k] for k in REQUEST_SAVE_HEADER_KEYS if k in video_result
            }
            filter_results = video_result["filter_results"]
            mp4_path = meta_info["video_file"]
            # raw_json_path = meta_info["json_file"]

            fname = os.path.splitext(os.path.split(mp4_path)[-1])[0]
            dst_base = os.path.join(self.directory, fname)

            dst_mp4_path = f"{dst_base}.mp4"

            raw_json_path = f"{dst_base}.{const.FILE_SUFFIX_RAW}"
            dst_parsed_headers_path = f"{dst_base}.{const.FILE_SUFFIX_PARSED}"
            dst_filter_results = f"{dst_base}.{const.FILE_SUFFIX_FILTER}"

            move_with_overwrite(mp4_path, dst_mp4_path, self.overwrite)
            move_with_overwrite(meta_info["json_file"], raw_json_path, self.overwrite)

            save_json_with_overwrite(
                dst_parsed_headers_path, parsed_headers, self.overwrite
            )
            save_json_with_overwrite(
                dst_filter_results, filter_results, self.overwrite
            )

