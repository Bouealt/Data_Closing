from .abc_header_parser import ABCHeaderParser
from ..registry import PARSER


@PARSER.register_module()
class AEBHeaderParser(ABCHeaderParser):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def parse(self):
        raise NotImplementedError
