import abc
from typing import List


class ABCRunner(abc.ABC):
    def setup(self):
        self._validate_config()
        self._initialize_config()

    @abc.abstractmethod
    def run(self):
        pass

    @abc.abstractmethod
    def _validate_config(self):
        pass

    @abc.abstractmethod
    def _initialize_config(self):
        pass

    # @20250512 将数据去重和验证的功能从 Loader 中移动到 Runner
    @abc.abstractmethod
    def _dedup(self, video_files: List[str], *args, **kwargs) -> List[str]:
        """去重"""
        pass

    @abc.abstractmethod
    def _validate(self, video_files: List[str], *args, **kwargs) -> List[str]:
        """验证"""
        pass
