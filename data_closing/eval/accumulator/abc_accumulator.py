import abc
from typing import Dict, Any, Optional, List
from loguru import logger

from ...core import utils


class ABCAccumulator(abc.ABC):
    def __init__(self, *args, **kwargs) -> None:
        pass

    @abc.abstractmethod
    def apply(self, data: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        pass
