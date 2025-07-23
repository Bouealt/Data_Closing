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
        """生成最终的测评数据。
        需要以 3 层指点的方式进行输出待保存的 block

        Args:
            data (List[Dict[str, Any]]): 经由 Evaluators 获取的评测中间数据。

        Returns:
            Dict[str, Dict[str, Any]]: 交给 Saver 进行保存的数据
        Example:
            {
                "class_key": {
                    "accumulator_key": {
                        "eval_name": {
                            "title": "This is a title",
                            "description": "This is a desc",
                            "text": "this is **markdown** text"
                        },
                        "another_eval_name": {
                            "title": "This is another title",
                            "description": "This is another desc",
                            "text": "this is another **markdown** text"
                        },
                    }
                }
            }
        """
        pass
