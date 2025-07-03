import abc


class ABCSaver(abc.ABC):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()

    @abc.abstractmethod
    def save(self, data):
        """保存数据"""
        raise NotImplementedError
