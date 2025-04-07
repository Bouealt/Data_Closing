import abc
import re
from typing import Dict, Any


class ABCFilter(abc.ABC):
    @abc.abstractmethod
    def apply(self, data) -> Dict[str, Dict[str, Any]]:
        raise NotImplementedError


def camel_to_snake(name: str) -> str:
    return re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
