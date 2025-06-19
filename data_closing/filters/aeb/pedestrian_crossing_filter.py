import numpy as np
from typing import Any, Optional, Dict, List
from collections import defaultdict

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ..common.object_tracker import SimpleSortTracker
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap

@FILTER.register_module()
class PedestrianCrossingFilter(ABCFilter):
    """
    Detects pedestrian (and rider) crossing events based on tracked object trajectories.

    This filter uses object tracking to determine if any pedestrian/rider traverses the
    frame horizontally, indicating a crossing behavior. Supports multiple detector sources,
    confidence threshold filtering, and customizable target class configuration.

    Ref:
        tracker (SimpleSortTracker): Object tracker instance
        https://github.com/nwojke/deep_sort/blob/master/deep_sort/tracker.py

    Returns:
        Output: {'pedestrian_crossing_filter': {'have_pedestrian_crossing': True}}

    Note:
        Class definitions include:
        1. Detection targets: 'person', 'motorcyclist', 'bicyclist'
        2. Distance estimation targets: 'pedestrian', 'motorcyclist', 'bicyclist'
    """
    DEFAULT_TARGET_CLASSES = (
        # NOTE: Category definitions
        # 1. Detection target categories:
        #    (1) Used in visual detection and large-scale models: 'person', 'motorcyclist', 'bicyclist'
        #    (2) 'person' includes occluded cases labeled as 'person_o'
        #
        # 2. Range and speed estimation categories:
        #    (1) Applied in distance and velocity estimation modules: 'pedestrian', 'motorcyclist', 'bicyclist'
        #    (2) 'bicyclist' includes both bicyclists and tricyclists

        'person',
    )
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("PedestrianCrossingFilter")

    def __init__(self, 
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser", 
                 iou_threshold: float = 0.50,
                 max_age: int = 10,
                 n_init: int = 3,
                 target_classes: Optional[List[str]] = None,
                 bbox_conf_threshold: float = 0.3,
                 *args, **kwargs):
        """
        Initializes the pedestrian crossing filter.

        Args:
            task_id (str, optional): Task identifier. Default is "aeb".
            filter_key (str, optional): Output dict key. Default uses DEFAULT_FILTER_KEY.
            model_source (str): Detector result key to use.
            iou_threshold (float): IoU threshold for the tracker.
            max_age (int): Tracker parameter, max frames to keep lost track.
            n_init (int): Tracker parameter, minimum confirmations before outputting track.
            target_classes (List[str], optional): List of pedestrian/rider class names.
            bbox_conf_threshold (float): Detection confidence threshold.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.tracker = SimpleSortTracker(
            max_age=max_age, n_init=n_init, iou_threshold=iou_threshold)
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__)
        self.classes_map = ClassesMap(task_id=task_id)
        self.bbox_conf_threshold = bbox_conf_threshold
        
        self.print_init_info()


    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Applies the pedestrian crossing filter to the input data.

        Args:
            data (Dict[str, Any]): Input dictionary containing parsed detector results
                and video metadata.

        Returns:
            Dict[str, Any]: Result in the form
                {'pedestrian_crossing_filter': {'have_pedestrian_crossing': bool}}
        """
        parsed_headers = data.get("parsed_headers", {})
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]

        # Select detection results by "model_source"
        det_headers = None
        if self.model_source in parsed_headers:
            det_headers = parsed_headers[self.model_source]
        elif "extractor_results" in data and self.model_source in data["extractor_results"]:
            det_headers = data["extractor_results"][self.model_source]

        have_pedestrian_crossing = False
        if det_headers is not None:
            person_trajectory = self._construct_person_trajectory(det_headers)
            for track_id, tracks in person_trajectory.items():
                center_point_trajectory = [
                    [t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks]
                center_point_trajectory = np.array(center_point_trajectory)
                # Check if trajectory has points in both the left and right quarters
                crossing_left = np.any(
                    (0 < center_point_trajectory[:, 0]) &
                    (center_point_trajectory[:, 0] < (video_width / 4))
                )
                crossing_right = np.any(
                    ((video_width / 4 * 3) < center_point_trajectory[:, 0]) &
                    (center_point_trajectory[:, 0] < video_width)
                )
                is_crossing = crossing_left and crossing_right
                if is_crossing:
                    have_pedestrian_crossing = True
                    break

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_pedestrian_crossing
            }
        }


    def _construct_person_trajectory(self, det_headers: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        """
        Builds trajectories of tracked pedestrian/rider objects across frames.

        Args:
            det_headers (List[Dict[str, Any]]): List of detection header dictionaries per frame.

        Returns:
            Dict[int, List[Dict[str, Any]]]: Mapping from track_id to list of detection dicts
                representing object trajectory.
        """
        person_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_pedestrian = [
                det_roi for det_roi in header.get("det_roi", [])
                if self.classes_map.map_class(det_roi["cls_name"]) in self.target_classes and
                   det_roi.get("score", 0) >= self.bbox_conf_threshold
            ]
            current_tracks = self.tracker.update(current_frame_pedestrian)
            for track in current_tracks:
                if track.get("track_id") is not None:
                    person_trajectory[track["track_id"]].append(track)
        return person_trajectory