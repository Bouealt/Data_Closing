import abc
import re
from typing import Dict, Any


class ABCFilter(abc.ABC):
    @abc.abstractmethod
    def apply(self, data) -> Dict[str, Dict[str, Any]]:
        raise NotImplementedError
