from .abc_loader import ABCLoader
from ..core.registry import LOADER


@LOADER.register_module()
class SimpleLoader(ABCLoader):
    pass
