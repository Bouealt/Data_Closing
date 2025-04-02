from typing import Any, Dict
from ..core.registry.registry import build_from_cfg
from .abc_loader import ABCLoader

from ..registry import LOADER
from .registry import PARSER


@LOADER.register_module()
class SimpleVideoLoader(ABCLoader):
    def __init__(
        self, directory, header_parser, enable_deduplicate=True, enable_validate=True
    ) -> None:
        super().__init__()
        self._header_parser = build_from_cfg(header_parser, PARSER)

    def load(self) -> Dict[str, Any]:
        raise NotImplementedError

    def _dedup(self):
        raise NotImplementedError

    def _validate(self):
        raise NotImplementedError
