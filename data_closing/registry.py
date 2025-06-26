from typing import Dict, Optional
from .core.registry import Registry
from .core.registry.registry import build_from_cfg

RUNNER = Registry("runner")
EXTRACTOR = Registry("extractor")
LOADER = Registry("loader")
FILTER = Registry("filter")
EVALUATOR = Registry("evaluator")
ACCUMULATOR = Registry("accumulator")
SAVER = Registry("saver")


def build_runner(cfg, default_args: Optional[Dict] = None):
    return build_from_cfg(cfg, RUNNER, default_args)
