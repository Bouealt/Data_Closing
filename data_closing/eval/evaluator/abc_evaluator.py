import abc
from typing import Dict, Any, Optional, List
from loguru import logger

from ...core import utils


class ABCEvaluator(abc.ABC):
    def __init__(self, evaluator_key: Optional[str] = None, task_id: Optional[str] = None) -> None:
        self.evaluator_key = evaluator_key or utils.camel_to_snake(self.__class__.__name__)
        self.task_id = task_id

    @abc.abstractmethod
    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        pass

    def print_init_info(self, exclude: Optional[List[str]] = None):
        """
        Prints/logs all public instance attributes on init.

        Args:
            exclude (list, optional): List of attribute names to skip.
        """
        exclude_set = set(exclude or [])
        exclude_set.update({"logger"})

        msg = [f"\n[Evaluator/{self.task_id or '-'}: {self.__class__.__name__}] initialized"]
        for attr, value in self.__dict__.items():
            if attr.startswith("_") or attr in exclude_set:
                continue
            msg.append(f"{attr:<18}: {value!r}")
        logger.info('\n' + '\n'.join(msg))
