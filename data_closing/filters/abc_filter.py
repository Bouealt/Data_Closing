import abc
from typing import Dict, Any, Optional, List
from loguru import logger
from ..core import utils

class ABCFilter(abc.ABC):
    """
    Abstract base class for all filter modules.

    Provides base initialization and logging for filter classes.
    All custom filters should inherit from this class and implement the `apply` method.

    Attributes:
        filter_key (str): Output dictionary key for the filter result.
        task_id (str): Task identifier (e.g., 'aeb', 'dms', etc.).
    """
    def __init__(self, filter_key: str = None, task_id: str = None):
        """
        Initializes the base filter.

        Args:
            filter_key (str, optional): Output dict key for the filter result. If None, uses class name in snake_case.
            task_id (str, optional): Task identifier. Default is None.
        """
        self.filter_key = filter_key or utils.camel_to_snake(self.__class__.__name__)
        self.task_id = task_id

    @abc.abstractmethod
    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        Apply filter logic on input data.

        Args:
            data (Dict[str, Any]): Input data dict, e.g., per-frame or per-video info.

        Returns:
            Dict[str, Dict[str, Any]]: Filter result, key is filter name, value is result dict.
        """
        raise NotImplementedError("apply() must be implemented by subclasses.")

    def print_init_info(self, exclude: Optional[List[str]] = None):
        """
        Prints/logs all public instance attributes on init.

        Args:
            exclude (list, optional): List of attribute names to skip.
        """
        exclude = set(exclude or [])
        exclude.update({"logger"})

        msg = [f"\n[Filter/{self.task_id or '-'}: {self.__class__.__name__}] initialized"]
        for attr, value in self.__dict__.items():
            if attr.startswith("_") or attr in exclude:
                continue
            msg.append(f"{attr:<18}: {value!r}")
        logger.info('\n' + '\n'.join(msg))