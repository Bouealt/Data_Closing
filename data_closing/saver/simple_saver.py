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


def copy_with_overwrite(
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
        shutil.copy(src_path, dst_path)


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
    def __init__(
            self,
            directory: str,
            overwrite: bool = False,
            update_video=True,
            update_raw_json=True,
            update_parsed_json=True,
            update_filter_json=True):
        """保存 Loader、Extractor、Filter 的结果

        Args:
            directory (str): 保存的目的路径
            overwrite (bool, optional): 当保存路径已经有同名文件时是否进行覆盖. Defaults to False.
            update_video (bool, optional): 是否保存/移动 mp4 文件. Defaults to True.
            update_raw_json (bool, optional): 是否保存 raw 帧头文件. Defaults to True.
            update_parsed_json (bool, optional): 是否保存解析后的 json 文件（包含感知增强）. Defaults to True.
            update_filter_json (bool, optional): 是否保存问题回归的结果. Defaults to True.
        """
        self.directory = directory
        self.overwrite = overwrite
        self.update_video = update_video
        self.update_raw_json = update_raw_json
        self.update_parsed_json = update_parsed_json
        self.update_filter_json = update_filter_json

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
            filter_results = video_result.get("filter_results", {})
            mp4_path = meta_info["video_file"]
            # raw_json_path = meta_info["json_file"]

            fname = os.path.splitext(os.path.split(mp4_path)[-1])[0]
            dst_base = os.path.join(self.directory, fname)

            dst_mp4_path = f"{dst_base}.mp4"

            raw_json_path = f"{dst_base}.{const.FILE_SUFFIX_RAW}"
            dst_parsed_headers_path = f"{dst_base}.{const.FILE_SUFFIX_PARSED}"
            dst_filter_results = f"{dst_base}.{const.FILE_SUFFIX_FILTER}"

            # @20250624 video/raw_json 由原来的移动改变为拷贝，原因如下：
            # 1. 在启用 RawVideoLoader 后，并不会经过 ExtractTool 重新生成 mp4. 导致会将输入目录的视频移动到新的输出目录
            # 2. 在最外层通过 contextmanager 来删除临时目录的所有东西，这里不用“移动”来删除这些数据
            # 3. 在重复运行时，可以指定 update_ 前缀的参数跳过某些部分的更新。
            if self.update_video:
                copy_with_overwrite(mp4_path, dst_mp4_path, self.overwrite)
            if self.update_raw_json:
                copy_with_overwrite(meta_info["json_file"], raw_json_path, self.overwrite)
            if self.update_parsed_json:
                save_json_with_overwrite(
                    dst_parsed_headers_path, parsed_headers, self.overwrite
                )
            if self.update_filter_json:
                save_json_with_overwrite(
                    dst_filter_results, filter_results, self.overwrite
                )
