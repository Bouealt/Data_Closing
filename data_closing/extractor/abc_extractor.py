import abc
from typing import Dict, Any, Optional, List
from loguru import logger
from ..core import utils


class ABCExtractor(abc.ABC):
    """
    Abstract base class for all extractor modules.

    Provides basic initialization, attribute logging, and frame index extraction
    for video-based data processing modules. All concrete extractors should inherit
    from this class and implement the `apply` method.

    Attributes:
        extractor_key (str): The unique key/name for this extractor module.
        task_id (str): Task identifier (e.g., 'aeb', 'dms', etc.).
        device (str): Device to run the extractor on (e.g., 'cuda:0', 'cpu').
        version (str): Optional version string for the extractor/module.
    """
    def __init__(self, 
                 extractor_key: str = None, 
                 task_id: str = None,
                 device: str = "cuda:0",
                 version: str = None):
        self.extractor_key = extractor_key or utils.camel_to_snake(self.__class__.__name__)
        self.task_id = task_id
        self.device = device
        self.version = version
        """
        Initializes the base extractor.

        Args:
            extractor_key (str, optional): Unique key for the extractor. If None, uses class name in lower case.
            task_id (str, optional): Task identifier. Default is None.
            device (str, optional): Computation device (e.g., 'cuda:0', 'cpu'). Defaults to "cuda:0".
            version (str, optional): Optional version string for the extractor. Defaults to None.
        """
    
    @abc.abstractmethod
    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Abstract method for feature extraction logic.

        Args:
            data (Dict[str, Any]): Input data dictionary (usually one video or one frame).

        Returns:
            Dict[str, Any]: Extracted result dictionary keyed by extractor_key.
        """
        raise NotImplementedError

    def extract_frame_indices(self, data) -> List[int]:
        """返回感知增强需要处理的 MP4 帧下标

        Args:
            data (dict): Loader 中输出的数据

        Returns:
            List[int]: 根据规则判断出需要感知增强处理的帧下标
        """
        raw_frames = data["metainfo"]["raw_ai_info"]["ai_info"]["frames"]

        # 同时满足 2 个条件，才能让感知增强可以处理这一帧：
        # 1. 该帧拥有有效的 frame_id，即大于等于 0
        # 2. 该帧拥有有效的帧头信息，即 infos 数组的长度大于 0
        expected_indices = [
            frame["frame_id"] for frame in raw_frames if frame.get(
                "frame_id", -1) > 0 and len(frame.get("infos", [])) > 0]  # -1 为无效的 pts
        return expected_indices
    
    def print_init_info(self, exclude: Optional[List[str]] = None):
        """
        Prints/logs all public instance attributes on init.

        Args:
            exclude (list, optional): List of attribute names to skip.
        """
        exclude = set(exclude or [])
        exclude.update({"logger"})

        msg = [f"\n[Extractor/{self.task_id or '-'}: {self.__class__.__name__}] initialized"]
        for attr, value in self.__dict__.items():
            if attr.startswith("_") or attr in exclude:
                continue
            msg.append(f"{attr:<18}: {value!r}")
        logger.info('\n' + '\n'.join(msg))
