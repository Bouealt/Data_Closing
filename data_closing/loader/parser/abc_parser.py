import abc
from typing import Dict


class ABCParser(abc.ABC):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    @abc.abstractmethod
    def parse(self, raw_header_dict: Dict) -> Dict:
        raise NotImplementedError
