import copy
import functools
import os
import tqdm
import multiprocessing as mp
from loguru import logger
from typing import Any, Dict, Optional, List, Tuple

from .. import const
from .abc_runner import ABCRunner
from ..core.registry.registry import build_from_cfg
from ..extractor.abc_extractor import ABCExtractor
from ..loader.abc_loader import ABCLoader
from ..filters.abc_filter import ABCFilter
from ..saver.abc_saver import ABCSaver
from ..utils.common_io_utils import (
    calculate_file_hash,
    get_file_list,
    standardize_file_name
)

from ..registry import FILTER, LOADER, RUNNER, SAVER, EXTRACTOR


@RUNNER.register_module()
class SimpleRunner(ABCRunner):
    def __init__(
        self,
        directory,
        output_directory,
        intermediate_dir,
        enable_deduplicate=True,
        enable_validate=True,
        extensions: Tuple[str, ...] = ('.h264', '.h265', ".264", ".265"),
        resume: bool = False,
        *args,
        **kwargs,
    ) -> None:
        self.directory = directory
        self.output_directory = output_directory
        self.intermediate_dir = intermediate_dir
        self.enable_deduplicate = enable_deduplicate
        self.enable_validate = enable_validate
        self.extensions = extensions
        self.resume = resume

        self._workers = kwargs.get("workers", 1)
        self._config = kwargs

        self._loader: Optional[ABCLoader] = None
        self._extractors: Optional[List[ABCExtractor]] = None
        self._filters: Optional[List[ABCFilter]] = None
        self._saver: Optional[ABCSaver] = None
        self._is_setup = False

    def setup(self):
        super().setup()
        # 移除进程池的创建，因为 SimpleRunner 不使用多进程
        # self._worker_pool = mp.Pool(self._workers)
        self._is_setup = True

    def __del__(self):
        """析构函数，确保资源被正确清理"""
        try:
            if hasattr(self, '_worker_pool') and self._worker_pool is not None:
                self._worker_pool.close()
                self._worker_pool.join()
        except Exception as e:
            logger.warning(f"Error during worker pool cleanup: {e}")

    def cleanup(self):
        """显式清理资源"""
        try:
            if hasattr(self, '_worker_pool') and self._worker_pool is not None:
                self._worker_pool.close()
                self._worker_pool.join()
                self._worker_pool = None
        except Exception as e:
            logger.warning(f"Error during worker pool cleanup: {e}")

    @staticmethod
    def apply_filter(filter: ABCFilter, data: Dict[str, Any]) -> Dict[str, Any]:
        return filter.apply(data)

    def run(self):
        """
        运行数据处理流程.
        """
        assert self._is_setup, "Runner is not set up"
        assert self._loader is not None, "Loader is not initialized"
        assert self._filters is not None, "Filters are not initialized"
        assert self._saver is not None, "Saver is not initialized"

        video_files = self._get_file_list()
        results = self._loader.load(video_files)
        if self._extractors:
            for result in results:
                result["extractor_results"] = {}
                for extractor in self._extractors:
                    # FIXME: 这里是否真的需要使用 deepcopy？
                    extractor_result = extractor.apply(copy.deepcopy(result))
                    result["extractor_results"].update(**extractor_result)
        parsed_results = []
        # 在这里剔除掉没有解析成功的结果（包括读取失败、解析失败、没有感知增强的结果等）
        for result in results:
            if result["metainfo"]["is_parsed_success"] or (
                "extractor_results" in result and len(
                    result["extractor_results"]) > 0):
                parsed_results.append(result)
            else:
                file = result["metainfo"]["video_file"]
                logger.warning(
                    f"Video file {file} is not parsed or extracted successfully, skipping.")
        # 2. 对每个视频的帧头+MP4 数据进行过滤
        # 视频数据以文件路径的形式进行传递，需要的 Filter 自行进行解析
        all_filters_result = []
        for loader_result in parsed_results:
            partial_apply_filter = functools.partial(
                SimpleRunner.apply_filter, data=loader_result)  # type: ignore
            # filter_result_list = list(
            #     self._worker_pool.map(
            #         partial_apply_filter,  # type: ignore
            #         self._filters))
            filter_result_list = [partial_apply_filter(f) for f in self._filters]
            filter_results = {}
            for filter_result in filter_result_list:
                filter_results.update(filter_result)
            all_filters_result.append({
                **loader_result,
                "filter_results": filter_results
            })
        self._saver.save(all_filters_result)

    def _get_file_list(self) -> List[str]:
        # 1. Search for video files
        logger.info(f"Searching for video files in: {self.directory}")
        video_files, video_names = get_file_list(self.directory, self.extensions)
        logger.info(f"Found {len(video_files)} video files.")

        # 2. Deduplication and validation
        video_files = (
            self._dedup(video_files) if self.enable_deduplicate else video_files
        )
        video_files = (
            self._validate(video_files) if self.enable_validate else video_files
        )
        # 在启用 resume 的情况下，跳过已经完成的处理。即：
        # 1: 在 self.out_directory 下存在 f"视频文件名.{const.FILE_SUFFIX_VIDEO}"
        # 2: 在 self.out_directory 下存在 f"视频文件名.{const.FILE_SUFFIX_RAW}"
        # 3: 在 self.out_directory 下存在 f"视频文件名.{const.FILE_SUFFIX_PARSED}"
        # 4: 在 self.out_directory 下存在 f"视频文件名.{const.FILE_SUFFIX_FILTER}"
        #
        # 以上的条件如果有任意一个未满足，即需要处理该视频文件。
        if self.resume:
            video_files_to_process = []
            for file in video_files:
                # 服了。。。ExtractTool 输出的文件名居然是小写的
                basename = os.path.splitext(os.path.basename(file))[0].lower()
                _, basename = standardize_file_name(basename)
                if not os.path.exists(
                    os.path.join(self.output_directory, f"{basename}.{const.FILE_SUFFIX_VIDEO}")
                ) or not os.path.exists(
                    os.path.join(self.output_directory, f"{basename}.{const.FILE_SUFFIX_RAW}")
                ) or not os.path.exists(
                    os.path.join(self.output_directory, f"{basename}.{const.FILE_SUFFIX_PARSED}")
                ) or not os.path.exists(
                    os.path.join(self.output_directory, f"{basename}.{const.FILE_SUFFIX_FILTER}")
                ):
                    video_files_to_process.append(file)
            video_files = video_files_to_process
        logger.info(
            f"Remaining {len(video_files)} valid and unique video files."
        )
        return video_files

    def _validate_config(self):
        """
        验证配置文件的合法性.
        """
        logger.info("checking config")
        must_have_keys = [
            "loader",
            "filters",
            "saver",
            "loader.decoder",
            "loader.header_parsers",
        ]
        for key in must_have_keys:
            keys = key.split(".")
            config_section = self._config
            for sub_key in keys:
                if sub_key not in config_section:
                    raise ValueError(f"Missing required config key: {key}")
                config_section = config_section[sub_key]

    def _initialize_config(self):
        """
        初始化配置文件.
        """
        logger.info("initializing config")
        # 创建 loader
        if self._config is not None and "loader" not in self._config:
            raise ValueError("loader is not specified in config")
        else:
            logger.info("building loader")
            self._loader = build_from_cfg(self._config["loader"], LOADER)
            from ..loader.simple_loader import SimpleVideoLoader
            supported_loader_types = (
                SimpleVideoLoader,
            )
            if not isinstance(self._loader, supported_loader_types):
                raise ValueError(
                    f"{self._loader.__class__.__name__} currently only supports {[l.__name__ for l in supported_loader_types]}")

        if self._config is not None and "extractors" in self._config:
            logger.info("building extractors")
            extractor_cfgs = self._config["extractors"]
            if isinstance(extractor_cfgs, dict):
                self._extractors = [build_from_cfg(extractor_cfgs, EXTRACTOR)]
            else:
                self._extractors = [
                    build_from_cfg(extractor_cfg, EXTRACTOR)
                    for extractor_cfg in extractor_cfgs
                ]
        else:
            logger.info("No extractors specified in config")

        # 创建 filters
        if "filters" not in self._config:
            raise ValueError("filters is not specified in config")
        else:
            logger.info("building filters")
            filter_cfg = self._config["filters"]
            self._filters = (
                [build_from_cfg(filter_cfg, FILTER)]
                if isinstance(filter_cfg, dict)
                else [build_from_cfg(f, FILTER) for f in filter_cfg]
            )

        if "saver" not in self._config:
            raise ValueError("saver is not specified in config")
        else:
            logger.info("building saver")
            self._saver = build_from_cfg(self._config["saver"], SAVER)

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
        # FIXME: 这里提前对文件列表进行去重时会读取所有的文件，可能会非常缓慢，且是重复读取。
        seen_hashes = set()
        unique_files = []
        for file_path in tqdm.tqdm(video_files, desc="Deduplicating files", unit="file"):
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
