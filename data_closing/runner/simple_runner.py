import yaml
import multiprocessing as mp
from typing import Dict, Optional, List
from ..core.registry.registry import build_from_cfg
from .abc_runner import ABCRunner
from ..loader.abc_loader import ABCLoader
from ..filters.abc_filter import ABCFilter

from ..registry import FILTER, LOADER, SAVER


class SimpleRunner(ABCRunner):
    def __init__(self, config_path, **kwargs) -> None:
        self._config_path = config_path
        self._workers = kwargs.get("workers", 1)

        self._loader: Optional[ABCLoader] = None
        self._filters: Optional[List[ABCFilter]] = None
        self._saver = None

        self._config: Dict = {}
        self._load_config()
        self._validate_config()
        self._initialize_config()

        self._worker_pool = mp.Pool(self._workers)

    def run(self):
        print("Running SimpleRunner")
        assert self._loader
        assert self._filters
        results = self._loader.load()

        filters_result = []
        for loader_result in results:
            filter_result = list(
                self._worker_pool.map(
                    lambda f: f.apply(loader_result),
                    self._filters))

    def _load_config(self):
        with open(self._config_path, "r") as fp:
            self._config = yaml.safe_load(fp)

    def _validate_config(self):
        pass

    def _initialize_config(self):
        # 创建 loader
        if self._config is not None and "loader" not in self._config:
            raise ValueError("loader is not specified in config")
        else:
            self._loader = build_from_cfg(self._config["loader"], LOADER)

        # 创建 filters
        if "filters" not in self._config:
            raise ValueError("filters is not specified in config")
        else:
            filter_cfg = self._config["filters"]
            self._filters = (
                [build_from_cfg(filter_cfg, FILTER)]
                if isinstance(filter_cfg, dict)
                else [build_from_cfg(f, FILTER) for f in filter_cfg]
            )

        if "saver" not in self._config:
            raise ValueError("saver is not specified in config")
        else:
            self._saver = build_from_cfg(self._config["saver"], SAVER)
