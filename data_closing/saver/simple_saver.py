from .abc_saver import ABCSaver
from ..registry import SAVER


@SAVER.register_module()
class SimpleSaver(ABCSaver):
    def __init__(self, directory: str):
        self.directory = directory

    def save(self, data):
        pass
