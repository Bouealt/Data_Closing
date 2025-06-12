import numpy as np
from typing import Any, AnyStr, Optional, Dict, List
from collections import defaultdict, deque

from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils
from .object_tracker import SimpleSortTracker

@FILTER.register_module()
class CutinCutoutFilter:
    """
    CIPV cut-in/cut-out detection filter.

    Args:
        threshold (float): Detection confidence threshold
        tracker (SimpleSortTracker): Object tracker instance

    Returns:
        string + bool
    """
    CLS_NAMES = ['car',]
    def __init__(self, threshold=0.5, *args, **kwargs):
        self.threshold = threshold
        self.tracker = SimpleSortTracker(max_age=10, n_init=3)

    def apply(self, data):
        parsed_headers = data["parsed_headers"]
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get("det_header_parser", None)
        have_cut_out = False
        have_cut_in = False
        have_cutin_cutout = False
        steering_map = {}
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
            cipv_trajectory = self._construct_cipv_trajectory(det_headers)
            for track_id, tracks in cipv_trajectory.items():
                if len(tracks) < 2:
                    continue
                center_trajectory = np.array([
                    [t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks
                ])
                x_coords = center_trajectory[:, 0]

                left_threshold = video_width *2 / 5
                right_threshold = video_width * 3 / 5

                start_x = x_coords[0]
                is_start_mid = right_threshold > start_x > left_threshold
                end_x = x_coords[-1]
                is_end_mid = left_threshold < end_x < right_threshold
                is_end_right = right_threshold < end_x < video_width * 4 / 5
                is_end_left = video_width / 5 < end_x < left_threshold
                if (is_start_mid and is_end_right and avg_steering <= 5) or (is_start_mid and is_end_left and avg_steering <= 5):
                    have_cut_out = True
                if is_end_mid and not is_start_mid and avg_steering <= 10:
                    have_cut_in = True
                if have_cut_in or have_cut_out:
                    have_cutin_cutout =True
                    return {
                        utils.camel_to_snake(
                            self.__class__.__name__): {
                            "have_cutin_cutout": have_cutin_cutout}}
        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_cutin_cutout": have_cutin_cutout}}

    def _construct_cipv_trajectory(self, det_headers):
        person_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_pedestrian = []
            for det_roi in header["det_roi"]:
                if det_roi["cls_name"].lower() in self.CLS_NAMES:
                    current_frame_pedestrian.append(det_roi)
            current_tracks = self.tracker.update(current_frame_pedestrian)  # type: ignore
            for track in current_tracks:
                if track.get("track_id") is not None:
                    person_trajectory[track["track_id"]].append(track)
        return person_trajectory
