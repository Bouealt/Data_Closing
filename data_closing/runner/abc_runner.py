import abc


class ABCRunner(abc.ABC):
    @abc.abstractmethod
    def run(self):
        pass

    @abc.abstractmethod
    def _load_config(self):
        pass

    @abc.abstractmethod
    def _validate_config(self):
        pass

    @abc.abstractmethod
    def _initialize_config(self):
        pass
