import abc
import re
from typing import Dict, Any, List


class ABCExtractor(abc.ABC):
    @abc.abstractmethod
    def apply(self, data) -> Dict[str, Dict[str, Any]]:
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
