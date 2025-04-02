from .core.registry import Registry

RUNNER = Registry("runner")
EXTRACTOR = Registry("extractor")
LOADER = Registry("loader")
FILTER = Registry("filter")
SAVER = Registry("saver")
