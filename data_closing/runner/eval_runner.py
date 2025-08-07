import os
import copy
import functools
import multiprocessing as mp
import shutil
import gc
from cv2 import accumulate
import torch

from typing import Any, List, Optional
from .pipeline_runner import PipelineRunner, SimpleRunner
from loguru import logger
from ..registry import RUNNER, LOADER, EXTRACTOR, EVALUATOR, ACCUMULATOR, SAVER, build_from_cfg
from ..core import utils

from ..eval.evaluator.abc_evaluator import ABCEvaluator
from ..eval.accumulator.abc_accumulator import ABCAccumulator
from ..saver.abc_saver import ABCSaver


@RUNNER.register_module()
class EvalRunner(PipelineRunner):
    def __init__(self, *args, **kwargs) -> None:
        # EvalRunner 不会用到 output_directory, 因此这里覆写掉配置文件中的参数。
        kwargs["output_directory"] = "/tmp"
        super().__init__(*args, **kwargs)
        self._accumulators: Optional[List[ABCAccumulator]] = None
        self._saver: Optional[ABCSaver] = None

    def setup(self):
        self._initialize_config()
        delattr(self, "_extractors")
        delattr(self, "_filters")
        self._is_setup = True

    def run(self):
        assert self._accumulators
        assert self._saver

        video_files = self._get_file_list()

        global_idx = mp.Value("i", 0)
        global_locker = mp.Lock()

        accumulate_data = []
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
                    elif result and result[0]:
                        output_eval = result[2]
                        accumulate_data.extend(output_eval)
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
                        elif result and result[0]:
                            output_eval = result[2]
                            accumulate_data.extend(output_eval)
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

        metrics_output = [accu.apply(accumulate_data) for accu in self._accumulators]

        self._saver.save(metrics_output)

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
        # 在 Runner 中初始化 accumulator 和 saver
        if self._config is None or "accumulators" not in self._config:
            raise ValueError("EvalRunner need a \"accumulator\" property")
        else:
            logger.info("building accumulator")
            accumulators_cfg = self._config["accumulators"]
            self._accumulators = [build_from_cfg(accumulators_cfg, ACCUMULATOR)] if isinstance(
                accumulators_cfg, dict) else [build_from_cfg(c, ACCUMULATOR) for c in accumulators_cfg]
        if self._config is None or "saver" not in self._config:
            raise ValueError("EvalRunner need a \"saver\" property")
        else:
            logger.info("building saver")
            saver_cfg = self._config["saver"]
            self._saver = build_from_cfg(saver_cfg, SAVER)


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

        # 创建 evaluators
        if "evaluators" not in cfg_dict:
            raise ValueError("evaluators is not specified in config")
        else:
            logger.info("building evaluators")
            evaluators_cfg = cfg_dict["evaluators"]
            self._evaluators = (
                [build_from_cfg(evaluators_cfg, EVALUATOR)]
                if isinstance(evaluators_cfg, dict)
                else [build_from_cfg(f, EVALUATOR) for f in evaluators_cfg]
            )

    def __call__(self, file, *args: Any, **kwds: Any) -> Any:
        assert self._loader
        assert self._evaluators

        results = self._loader.load(file)
        # @20250620 我们要在 loader 之后检查 HeaderParser 是否都正常处理了。
        parsed_successfully = False
        if len(results) == 1 \
                and (res := results[0]) \
                and "parsed_headers" in res \
                and (parsed_headers := res["parsed_headers"]) \
                and all([len(parsed_headers[name]) > 0 for name in parsed_headers]):
            parsed_successfully = True
        if not parsed_successfully:
            return False, file, "header parse failed"

        if self._extractors:
            for result in results:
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
        all_evaluators_result = []
        for loader_result in parsed_results:
            partial_apply_evaluator = functools.partial(
                SimpleRunner.apply_filter, data=loader_result)  # type: ignore
            evaluators_result_list = [partial_apply_evaluator(f) for f in self._evaluators]
            evaluators_results = {}
            for evaluators_result in evaluators_result_list:
                evaluators_results.update(evaluators_result)
            all_evaluators_result.append(evaluators_results)
        return True, file, all_evaluators_result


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
            if hasattr(_mp_vertical_pipeline, '_evaluators'):
                delattr(_mp_vertical_pipeline, '_evaluators')
            _mp_vertical_pipeline = None
        except Exception as e:
            logger.warning(f"Error during VerticalPipeline cleanup: {e}")
