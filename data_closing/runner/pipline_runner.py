import os
import yaml
import multiprocessing as mp
from loguru import logger
from typing import Dict, Optional, List

from ..runner.abc_runner import ABCRunner
from ..core.registry.registry import build_from_cfg
from ..loader.abc_loader import ABCLoader
from ..filters.abc_filter import ABCFilter
from ..saver.abc_saver import ABCSaver

from ..registry import FILTER, LOADER, SAVER
from ..config import init_configs


class PipelineRunner(ABCRunner):
    def __init__(self, config_path: str, **kwargs) -> None:
        self._config_path = config_path
        self._workers = kwargs.get("workers", 1)

        self._loader: Optional[ABCLoader] = None
        self._filters: Optional[List[ABCFilter]] = None
        self._saver: Optional[ABCSaver] = None

        # Load and initialize configuration
        self._load_config()
        self._validate_config()
        # self._config = init_configs(self._config, which_entry=True)
        self._initialize_config()

        self._worker_pool = mp.Pool(self._workers)

    def run(self) -> None:
        """
        Run the pipeline process.
        """
        logger.info("PipelineRunner started.")
        assert self._loader is not None, "Loader is not initialized"
        assert self._filters is not None, "Filters are not initialized"
        assert self._saver is not None, "Saver is not initialized"

        # Step 1: Load data from videos and headers
        results = self._loader.load()

        # Step 2: Apply filters on each result
        all_filter_results = []
        for loader_result in results:
            filter_result_list = list(
                self._worker_pool.map(
                    lambda f: f.apply(loader_result),
                    self._filters
                )
            )
            all_filter_results.append({
                "raw_info": loader_result,
                "filter_results": filter_result_list
            })

        # Step 3: Save results
        self._saver.save(all_filter_results)

    def _load_config(self) -> None:
        """
        Load YAML configuration from file.
        """
        logger.info(f"Loading configuration from: {self._config_path}")
        if not os.path.exists(self._config_path):
            raise FileNotFoundError(f"Config file not found: {self._config_path}")
        with open(self._config_path, "r") as fp:
            self._config = yaml.safe_load(fp)

    def _validate_config(self) -> None:
        """
        Validate required keys exist in configuration.
        """
        logger.info("Validating configuration.")
        required_keys = ["loader", "filters", "saver", "loader.decoder", "loader.header_parser"]
        for key in required_keys:
            keys = key.split(".")
            config_section = self._config
            for sub_key in keys:
                if sub_key not in config_section:
                    raise ValueError(f"Missing required config key: {key}")
                config_section = config_section[sub_key]

    def _initialize_config(self) -> None:
        """
        Build loader, filters, and saver based on the configuration.
        """
        logger.info("Initializing pipeline components from config.")

        # Initialize loader
        if "loader" not in self._config:
            raise ValueError("Missing 'loader' configuration.")
        logger.info("Building loader.")
        self._loader = build_from_cfg(self._config["loader"], LOADER)

        # Initialize filters
        if "filters" not in self._config:
            raise ValueError("Missing 'filters' configuration.")
        logger.info("Building filters.")
        filter_cfg = self._config["filters"]
        self._filters = (
            [build_from_cfg(filter_cfg, FILTER)]
            if isinstance(filter_cfg, dict)
            else [build_from_cfg(f, FILTER) for f in filter_cfg]
        )

        # Initialize saver
        if "saver" not in self._config:
            raise ValueError("Missing 'saver' configuration.")
        logger.info("Building saver.")
        self._saver = build_from_cfg(self._config["saver"], SAVER)
