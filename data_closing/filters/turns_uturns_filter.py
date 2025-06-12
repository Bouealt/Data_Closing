from matplotlib.pyplot import box
import numpy as np
import cv2
from typing import Any, AnyStr, Optional, Dict, List
from collections import defaultdict, deque

from data_closing.loader.parser import det_header_parser
from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils
from .object_tracker import SimpleSortTracker

#TODO turn right
@FILTER.register_module()
class TurnLeftFilter:
    """
    Left-turn and u-turn maneuver detection filter.

    Args:
        threshold (float): Detection confidence threshold
        tracker (SimpleSortTracker): Object tracker instance

    Returns:
        string + bool
    """
    CLS_NAMES = [
        'car_front',
    ]

    def __init__(self, threshold=0.5, *args, **kwargs):
        self.threshold = threshold
        self.tracker = SimpleSortTracker(max_age=10, n_init=3)

    def apply(self, data):
        have_car_turns = False
        steering_map = {}

        parsed_headers = data["parsed_headers"]
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get("det_header_parser", None)
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]

        if aeb_headers:
            for header in aeb_headers:
                frame_pts = header.get("frame_pts")
                angle = header["aeb_can_information"].get("steering_wheel_angle", 0)
                if frame_pts is not None:
                    steering_map[frame_pts] = angle
        steering_values = list(steering_map.values())
        avg_steering = np.mean(np.abs(steering_values))

        if det_headers is not None:
            car_front_trajectory = self._construct_car_front_trajectory(det_headers)
            for track_id, tracks in car_front_trajectory.items():
                center_point_trajectory = [
                    [t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks]
                center_point_trajectory = np.array(center_point_trajectory)
                x_coords = center_point_trajectory[:, 0]
                lateral_span = x_coords.ptp()
                is_large_lateral_move = lateral_span > video_width * 0.5
                start_x = x_coords[0]
                is_start_left = (video_width / 2) > start_x > (video_width / 4)

                end_x = x_coords[-1]
                is_end_right = (video_width * 1 / 2) < end_x < (video_width * 3 / 4)

                lateral_span = x_coords.ptp()
                is_avg_lateral_move = lateral_span > 200

                last_x = x_coords[-1]
                is_disappeared = (last_x < video_width * 0.05) or (last_x > video_width * 0.85)
                if (is_large_lateral_move and is_disappeared and avg_steering <= 10) or (is_start_left and is_end_right and is_avg_lateral_move and avg_steering <= 10):
                    have_car_turns = True
                    break

        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_car_turns_crossing": have_car_turns}}

    def _construct_car_front_trajectory(self, det_headers):
        car_front_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_car_front = []
            for det_roi in header["det_roi"]:
                if det_roi["cls_name"].lower() in self.CLS_NAMES:
                    current_frame_car_front.append(det_roi)
            current_tracks = self.tracker.update(current_frame_car_front)  # type: ignore
            for track in current_tracks:
                if track.get("track_id") is not None:
                    car_front_trajectory[track["track_id"]].append(track)
        return car_front_trajectory