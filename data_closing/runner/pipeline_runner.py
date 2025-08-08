import os
import copy
import functools
import multiprocessing as mp
from typing import Any
from loguru import logger

import shutil
import gc
import torch

from .simple_runner import SimpleRunner
from ..registry import RUNNER, LOADER, EXTRACTOR, FILTER, SAVER, build_from_cfg
from ..core import utils


@RUNNER.register_module()
class PipelineRunner(SimpleRunner):
    def __init__(self, workers, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._workers = workers

    def setup(self):
        super().setup()
        # 不需要在 Runner 中使用下面这几个组件
        delattr(self, "_extractors")
        delattr(self, "_filters")
        delattr(self, "_saver")
        self._is_setup = True

    def run(self):
        video_files = self._get_file_list()

        global_idx = mp.Value("i", 0)
        global_locker = mp.Lock()

        with utils.nesting_tqdm(total=len(video_files),
                                desc="Processing videos") as pbar:
            # 在只设置使用 1 个进程的情况下，我们就不派生新的进程了，而是直接在当前进程中进行。主要是为了方便调试
            failed_files = []
            if self._workers == 1:
                _init_mp_vertical_pipeline(self._config, global_idx, global_locker)
                for i, file in enumerate(video_files):
                    result = _work_mp_vertical_pipeline(file)
                    pbar.update(1)
                    if result and not result[0]:
                        failed_files.append(result[1])
                # 清理单进程模式下的全局变量
                _cleanup_mp_vertical_pipeline()
            else:
                pool = None
                try:
                    pool = mp.Pool(
                        self._workers,
                        initializer=_init_mp_vertical_pipeline,
                        initargs=(self._config, global_idx, global_locker),
                    )
                    for i, result in enumerate(
                        pool.imap_unordered(
                            _work_mp_vertical_pipeline, video_files, chunksize=2)):
                        pbar.update(1)
                        if result and not result[0]:
                            failed_files.append(result[1])
                finally:
                    # 确保进程池被正确清理
                    if pool is not None:
                        try:
                            pool.close()
                            pool.join()
                        except Exception as e:
                            logger.warning(f"Error during pool cleanup: {e}")

        logger.info(f"{len(video_files)} in total, {len(failed_files)} failed.")
        if len(failed_files) > 0:
            logger.warning("failed files:")
            for f in failed_files:
                logger.warning(f"\t{f}")
        # release cpu,gpu,intermediate_dir
        if os.path.exists(self.intermediate_dir):
            shutil.rmtree(self.intermediate_dir)
            logger.info(f"Intermediate directory '{self.intermediate_dir}' has been removed.")

        gc.collect()
        logger.info("Garbage collection triggered for CPU memory.")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("PyTorch GPU cache has been cleared.")

    def _initialize_config(self):
        """
        模组初始化交给 VerticalPipeline 在另外一个进程进行
        VerticalParallelRunner 不需要引用任何模组
        """
        # 还是需要一个 Loader 来执行 dedup & validate
        if self._config is not None and "loader" not in self._config:
            raise ValueError("loader is not specified in config")
        else:
            logger.info("building loader")
            self._loader = build_from_cfg(self._config["loader"], LOADER)


class VerticalPipeline:
    def __init__(self, idx, cfg_dict) -> None:
        logger.info(f"initializing VerticalPipeline[{idx}]")
        # 创建 loader
        if cfg_dict is not None and "loader" not in cfg_dict:
            raise ValueError("loader is not specified in config")
        else:
            logger.info("building loader")
            loader_cfg = cfg_dict["loader"]
            self._loader = build_from_cfg(loader_cfg, LOADER)

        if cfg_dict is not None and "extractors" in cfg_dict:
            logger.info("building extractors")
            extractor_cfgs = cfg_dict["extractors"]
            if isinstance(extractor_cfgs, dict):
                self._extractors = [build_from_cfg(extractor_cfgs, EXTRACTOR)]
            else:
                self._extractors = [
                    build_from_cfg(extractor_cfg, EXTRACTOR) for extractor_cfg in extractor_cfgs
                ]
        else:
            logger.info("No extractors specified in config")
            self._extractors = None

        # 创建 filters
        if "filters" not in cfg_dict:
            raise ValueError("filters is not specified in config")
        else:
            logger.info("building filters")
            filter_cfg = cfg_dict["filters"]
            self._filters = (
                [build_from_cfg(filter_cfg, FILTER)]
                if isinstance(filter_cfg, dict)
                else [build_from_cfg(f, FILTER) for f in filter_cfg]
            )

        if "saver" not in cfg_dict:
            raise ValueError("saver is not specified in config")
        else:
            logger.info("building saver")
            self._saver = build_from_cfg(cfg_dict["saver"], SAVER)

    def __call__(self, file, *args: Any, **kwds: Any) -> Any:
        assert self._loader
        assert self._saver

        results = self._loader.load(file)
        # @20250620 我们要在 loader 之后检查 HeaderParser 是否都正常处理了。
        parsed_successfully = False
        if len(results) == 1 \
                and (res := results[0]) \
                and "parsed_headers" in res:
            parsed_successfully = True
        if not parsed_successfully:
            return False, file, "header parse failed"

        if self._extractors:
            for result in results:
                if "extractor_results" not in result:
                    result["extractor_results"] = {}
                for extractor in self._extractors:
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
                logger.warning(
                    f"Video file {file} is not parsed or extracted successfully, skipping.")
        all_filters_result = []
        for loader_result in parsed_results:
            partial_apply_filter = functools.partial(
                SimpleRunner.apply_filter, data=loader_result)  # type: ignore
            filter_result_list = [partial_apply_filter(f) for f in self._filters]
            filter_results = {}
            for filter_result in filter_result_list:
                filter_results.update(filter_result)
            if "filter_results" not in loader_result:
                loader_result["filter_results"] = {}
            loader_result["filter_results"].update(**filter_results)
            all_filters_result.append(loader_result)
        self._saver.save(all_filters_result)
        return True, file, ""


_mp_vertical_pipeline = None


def _init_mp_vertical_pipeline(cfg_dict, shared_idx, locker):
    """
    初始化用于每个进程的 VerticalPipeline
    """
    global _mp_vertical_pipeline
    if _mp_vertical_pipeline is None:
        logger.info(f"Initializing VerticalPipeline for PID[{mp.current_process().pid}]")
        with locker:
            idx = shared_idx.value
            shared_idx.value += 1
            _mp_vertical_pipeline = VerticalPipeline(idx, cfg_dict)


def _work_mp_vertical_pipeline(file):
    """
    处理每个视频文件
    """
    global _mp_vertical_pipeline
    if _mp_vertical_pipeline is None:
        raise ValueError("VerticalPipeline is not initialized")
    return _mp_vertical_pipeline(file)


def _cleanup_mp_vertical_pipeline():
    """
    清理全局的 VerticalPipeline 实例
    """
    global _mp_vertical_pipeline
    if _mp_vertical_pipeline is not None:
        try:
            # 清理 VerticalPipeline 中的资源
            if hasattr(_mp_vertical_pipeline, '_loader'):
                delattr(_mp_vertical_pipeline, '_loader')
            if hasattr(_mp_vertical_pipeline, '_extractors'):
                delattr(_mp_vertical_pipeline, '_extractors')
            if hasattr(_mp_vertical_pipeline, '_filters'):
                delattr(_mp_vertical_pipeline, '_filters')
            if hasattr(_mp_vertical_pipeline, '_saver'):
                delattr(_mp_vertical_pipeline, '_saver')
            _mp_vertical_pipeline = None
        except Exception as e:
            logger.warning(f"Error during VerticalPipeline cleanup: {e}")
