from ..registry import FILTER
from .abc_filter import ABCFilter, camel_to_snake


@FILTER.register_module()
class PedestrianCrossingFilter:
    def __init__(self, threshold=0.5, *args, **kwargs):
        self.threshold = threshold

    def apply(self, data):
        return {"filter_name": camel_to_snake(self.__class__.__name__), "data": data}
