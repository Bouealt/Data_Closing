from .abc_parser import ABCParser
from ..registry import PARSER


@PARSER.register_module()
class AEBHeaderParser(ABCParser):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    def parse(self):
        raise NotImplementedError
