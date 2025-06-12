from collections import deque
from typing import Dict, Any

from ..registry import FILTER
from ..core import utils
from .abc_filter import ABCFilter
from data_closing.loader.parser import det_header_parser

@FILTER.register_module()
class PedestrianDensityFilter:
    """
    Pedestrian density monitoring filter.

    Args:
        density_threshold (int): Density threshold for triggering alerts
        num_frame_threshold (int): Frame count threshold for validation
        consecutive_frames (int): Counter for consecutive total alert frames

    Returns:
        string + bool

    """
    CLS_NAMES = ['person', 'pedestrian', 'bicyclist', 'motorcyclist']
    def __init__(self, density_threshold=20, num_frame_threshold=10):
        self.density_threshold = density_threshold
        self.num_frame_threshold = num_frame_threshold
        self.consecutive_frames = 0

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        parsed_headers = data["parsed_headers"]
        det_headers = parsed_headers.get("det_header_parser", None)
        have_dense_scene = False

        if det_headers is not None:
            for header in det_headers:
                current_count = 0
                for det_roi in header.get("det_roi", []):
                    cls_name = det_roi.get("cls_name", "").lower()
                    #TODO distance need to be parser
                    if cls_name in self.CLS_NAMES:
                        # and distance <= 60):
                        # and det_roi.get("distance", float('inf')) <= 60):
                        current_count  += 1
                if current_count >= self.density_threshold:
                    self.consecutive_frames += 1

                else:
                    self.consecutive_frames = 0

                have_dense_scene = self.consecutive_frames >= self.num_frame_threshold

                if have_dense_scene:
                    return {
                        utils.camel_to_snake(self.__class__.__name__): {
                            "is_dense_scenario": have_dense_scene
                        }
                    }
        return {
            utils.camel_to_snake(self.__class__.__name__): {
                "is_dense_scenario": have_dense_scene
            }
        }