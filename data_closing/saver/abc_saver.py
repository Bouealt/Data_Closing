import abc


class ABCSaver(abc.ABC):
    @abc.abstractmethod
    def save(self, data):
        """保存数据"""
        raise NotImplementedError
