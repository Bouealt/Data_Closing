from .abc_parser import ABCParser
from ..abc_loader import PARSER


@PARSER.register_module()
class AEBHeaderParser(ABCParser):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    # TODO: 这里需要根据实际的 aeb 帧头数据进行解析
    def parse(self, raw_header_dict):
        return raw_header_dict
