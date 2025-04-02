import abc


class ABCHeaderParser(abc.ABC):
    @abc.abstractmethod
    def parse(self):
        pass
