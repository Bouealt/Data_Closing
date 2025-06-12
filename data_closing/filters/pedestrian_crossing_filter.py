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

@FILTER.register_module()
class PedestrianCrossingFilter:
    """
    Pedestrian crossing detection filter.

    Args:
        threshold (float): Detection confidence threshold
        tracker (SimpleSortTracker): Object tracker instance

    Returns:
        string + bool

    Note:
        Class definitions include:
        1. Detection targets: 'person', 'motorcyclist', 'bicyclist'
        2. Distance estimation targets: 'pedestrian', 'motorcyclist', 'bicyclist'
    """
    CLS_NAMES = [
        # NOTE: Category definitions
        # 1. Detection target categories:
        #    (1) Used in visual detection and large-scale models: 'person', 'motorcyclist', 'bicyclist'
        #    (2) 'person' includes occluded cases labeled as 'person_o'
        #
        # 2. Range and speed estimation categories:
        #    (1) Applied in distance and velocity estimation modules: 'pedestrian', 'motorcyclist', 'bicyclist'
        #    (2) 'bicyclist' includes both bicyclists and tricyclists
        
        'person',
        'pedestrian',
        # 'bicyclist',
        # 'motorcyclist',
    ]
    def __init__(self, threshold=0.5, *args, **kwargs):
        self.threshold = threshold
        self.tracker = SimpleSortTracker(max_age=10, n_init=3)

    def apply(self, data):
        parsed_headers = data["parsed_headers"]
        det_headers = parsed_headers.get("det_header_parser", None)
        have_pedestrian_crossing = False
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]
        if det_headers is not None:
            person_trajectory = self._construct_person_trajectory(det_headers)
            for track_id, tracks in person_trajectory.items():
                center_point_trajectory = [
                    [t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks]
                center_point_trajectory = np.array(center_point_trajectory)
                crossing_left = np.logical_and(
                    0 < center_point_trajectory[:, 0], center_point_trajectory[:, 0] < (video_width / 4))
                crossing_right = np.logical_and(
                    (video_width / 4 * 3) < center_point_trajectory[:, 0], center_point_trajectory[:, 0] < video_width)
                is_crossing = np.any(np.logical_and(crossing_left.any(), crossing_right.any()))
                if is_crossing:
                    have_pedestrian_crossing = True
                    break
        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_pedestrian_crossing": have_pedestrian_crossing}}

    def _construct_person_trajectory(self, det_headers):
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
