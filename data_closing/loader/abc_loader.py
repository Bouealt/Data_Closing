import abc
from typing import Dict, Any


class ABCLoader(abc.ABC):
    @abc.abstractmethod
    def load(self) -> Dict[str, Any]:
        """读取视频，并返回解析后的帧头数据

        Returns:
            Dict[str, Any]: 返回解析后的帧头数据+解码器
        """
        return {}

    @abc.abstractmethod
    def _dedup(self):
        """去重"""
        pass

    @abc.abstractmethod
    def _validate(self):
        """验证"""
        pass
