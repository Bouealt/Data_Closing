import copy
import functools
from matplotlib.pylab import f
import yaml
import multiprocessing as mp
from loguru import logger
from typing import Any, Dict, Optional, List
from ..core.registry.registry import build_from_cfg
from .abc_runner import ABCRunner
from ..extractor.abc_extractor import ABCExtractor
from ..loader.abc_loader import ABCLoader
from ..filters.abc_filter import ABCFilter
from ..saver.abc_saver import ABCSaver

from ..registry import FILTER, LOADER, SAVER, EXTRACTOR


class SimpleRunner(ABCRunner):
    def __init__(self, config_path, **kwargs) -> None:
        self._config_path = config_path
        self._workers = kwargs.get("workers", 1)

        self._loader: Optional[ABCLoader] = None
        self._extractors: Optional[List[ABCExtractor]] = None
        self._filters: Optional[List[ABCFilter]] = None
        self._saver: Optional[ABCSaver] = None

        self._config: Dict = {}
        self._load_config()
        self._validate_config()
        self._initialize_config()

        self._worker_pool = mp.Pool(self._workers)

    @staticmethod
    def apply_filter(filter: ABCFilter, data: Dict[str, Any]) -> Dict[str, Any]:
        return filter.apply(data)

    def run(self):
        """
        运行数据处理流程.
        """
        logger.info("Running SimpleRunner")
        assert self._loader
        assert self._filters
        assert self._saver

        # 1. 从 h264 视频中解析出 json + mp4 数据
        # 并加载对应的 json 帧头数据
        results = self._loader.load()
        if self._extractors:
            for result in results:
                result["extractor_results"] = {}
                for extractor in self._extractors:
                    # FIXME: 这里是否真的需要使用 deepcopy？
                    extractor_result = extractor.apply(copy.deepcopy(result))
                    result["extractor_results"].update(**extractor_result)

        # 2. 对每个视频的帧头+MP4 数据进行过滤
        # 视频数据以文件路径的形式进行传递，需要的 Filter 自行进行解析
        all_filters_result = []
        for loader_result in results:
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

    def _load_config(self):
        """
        加载配置文件.
        """
        logger.info(f"Loading config from {self._config_path}")
        with open(self._config_path, "r") as fp:
            self._config = yaml.safe_load(fp)

    def _validate_config(self):
        """
        验证配置文件的合法性.
        """
        logger.info("checking config")
        must_have_keys = ["loader", "filters", "saver", "loader.decoder", "loader.header_parsers"]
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

        if self._config is not None and "extractors" in self._config:
            logger.info("building extractors")
            extractor_cfgs = self._config["extractors"]
            if isinstance(extractor_cfgs, dict):
                self._extractors = [build_from_cfg(extractor_cfgs, EXTRACTOR)]
            else:
                self._extractors = [
                    build_from_cfg(extractor_cfg, EXTRACTOR) for extractor_cfg in extractor_cfgs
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
