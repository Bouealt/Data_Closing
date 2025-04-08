import abc
from typing import Dict


class ABCParser(abc.ABC):
    @abc.abstractmethod
    def parse(self, raw_header_dict: Dict) -> Dict:
        raise NotImplementedError
