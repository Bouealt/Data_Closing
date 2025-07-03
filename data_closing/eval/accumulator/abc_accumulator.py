import abc
from typing import Dict, Any, Optional, List
from loguru import logger

from ...core import utils


class ABCAccumulator(abc.ABC):
    def __init__(
            self,
            accumulator_key: Optional[str] = None,
            task_id: Optional[str] = None) -> None:
        self.accumulator_key = accumulator_key or utils.camel_to_snake(self.__class__.__name__)
        self.task_id: str | None = task_id

    @abc.abstractmethod
    def apply(self, data: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        pass
