import abc
from typing import Dict, Any, List


class ABCLoader(abc.ABC):
    @abc.abstractmethod
    def load(self) -> List[Dict[str, Any]]:
        """读取视频，并返回解析后的帧头数据

        Returns:
            List[Dict[str, Any]]: 返回解析后的帧头数据+解码器
        """
        raise NotImplementedError

    @abc.abstractmethod
    def _dedup(self):
        """去重"""
        pass

    @abc.abstractmethod
    def _validate(self):
        """验证"""
        pass
