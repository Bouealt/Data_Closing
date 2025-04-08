import abc
from typing import Dict, Any, List
from ..core.registry import Registry

DECODER = Registry("decoder")
PARSER = Registry("parser")


class ABCLoader(abc.ABC):
    @abc.abstractmethod
    def load(self) -> List[Dict[str, Any]]:
        """读取视频，并返回解析后的帧头数据

        Returns:
            List[Dict[str, Any]]: 返回解析后的帧头数据+解码器
        """
        raise NotImplementedError

    @abc.abstractmethod
    def _dedup(self, video_files: List[str]) -> List[str]:
        """去重"""
        pass

    @abc.abstractmethod
    def _validate(self, video_files: List[str]) -> List[str]:
        """验证"""
        pass
