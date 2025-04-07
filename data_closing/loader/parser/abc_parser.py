import abc


class ABCParser(abc.ABC):
    @abc.abstractmethod
    def parse(self):
        pass
