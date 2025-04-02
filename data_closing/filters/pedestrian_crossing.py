from ..registry import FILTER


@FILTER.register_module()
class PedestrianCrossingFilter:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def apply(self, data):
        pass
