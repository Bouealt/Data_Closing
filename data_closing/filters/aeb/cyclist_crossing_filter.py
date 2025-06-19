import numpy as np
from typing import Any, Optional, Dict, List
from collections import defaultdict

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...utils.classes_utils import validate_target_classes, ClassesMap
from ...core import utils
from ..common.object_tracker import SimpleSortTracker

@FILTER.register_module()
class CyclistCrossingFilter(ABCFilter):
    """
    Filter for detecting cyclist crossing events in video streams.

    This filter tracks detected bicyclists/motorcyclists and determines
    whether any tracked cyclist crosses the entire lane (i.e., their trajectory covers both the leftmost and rightmost quarters of the video frame, regardless of direction).


    Returns:
        Dict[str, Any]: Example:
            {
                'cyclist_crossing_filter': {
                    'have_cyclist_crossing': bool
                }
            }

    Notes:
        - Detection targets are typically: 'bicyclist', 'motorcyclist'.
        - A crossing event means at least one cyclist's trajectory covers both leftmost and rightmost quarters of the image width.
        - The filter works with either small model or large model detection results.
    Todo:
        - special setting, like size/location.
    """
    DEFAULT_TARGET_CLASSES = (
        'bicyclist',
        'motorcyclist',
        
        'tricyclist',
    )
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("CyclistCrossingFilter")
    

    def __init__(self, 
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser", 
                 iou_threshold: float = 0.3,
                 max_age: int = 10,
                 n_init: int = 3,
                 target_classes: Optional[List[str]] = None,
                 bbox_conf_threshold: float = 0.3,
                 *args, **kwargs):
        """
        Initializes the filter.

        Args:
            task_id (str, optional): Task identifier (e.g., 'aeb', 'dms'). Defaults to "aeb".
            filter_key (str, optional): Output dictionary key for filter results. If None, uses DEFAULT_FILTER_KEY.
            model_source (str, optional): Key for the detection results in input data. Defaults to "det_header_parser".
            iou_threshold (float, optional): IoU threshold for tracking and association. Defaults to 0.3.
            max_age (int, optional): Maximum number of missed frames before a track is deleted. Defaults to 10.
            n_init (int, optional): Number of consecutive detections needed to confirm a track. Defaults to 3.
            target_classes (List[str], optional): List of valid class names. Uses DEFAULT_TARGET_CLASSES if None.
            bbox_conf_threshold (float, optional): Minimum bounding box confidence threshold for filtering detections. Defaults to 0.3.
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
        Apply cyclist crossing detection to video frames.

        Args:
            data (Dict[str, Any]): Input dict containing detection results and metadata.

        Returns:
            Dict[str, Any]: Example:
                {
                    'cyclist_crossing_filter': {
                        'have_cyclist_crossing': bool
                    }
                }
        """
        parsed_headers = data.get("parsed_headers", {})
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]

        # Select detection results by source name
        det_headers = None
        if self.model_source in parsed_headers:
            det_headers = parsed_headers[self.model_source]
        elif "extractor_results" in data and self.model_source in data["extractor_results"]:
            det_headers = data["extractor_results"][self.model_source]

        have_cyclist_crossing = False
        if det_headers is not None:
            person_trajectory = self._construct_cyclist_trajectory(det_headers)
            for track_id, tracks in person_trajectory.items():
                center_point_trajectory = [[t["x"] + t["w"] / 2, t["y"] + t["h"] / 2] for t in tracks]
                center_point_trajectory = np.array(center_point_trajectory)
                crossing_left = np.logical_and(
                    0 < center_point_trajectory[:, 0], center_point_trajectory[:, 0] < (video_width / 4))
                crossing_right = np.logical_and(
                    (video_width / 4 * 3) < center_point_trajectory[:, 0], center_point_trajectory[:, 0] < video_width)
                is_crossing = np.any(np.logical_and(crossing_left.any(), crossing_right.any()))
                if is_crossing:
                    have_cyclist_crossing = True
                    break
        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                self.filter_key: have_cyclist_crossing}}


    def _construct_cyclist_trajectory(self, det_headers: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        """
        Track cyclist targets and build their trajectories.

        Args:
            det_headers (List[Dict[str, Any]]): List of per-frame detection headers.

        Returns:
            Dict[int, List[Dict[str, Any]]]: Mapping from track_id to target trajectory list.
        """
        cyclist_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_cyclist = [
                det_roi for det_roi in header.get("det_roi", [])
                if self.classes_map.map_class(det_roi["cls_name"]) in self.target_classes and
                   det_roi.get("score", 0) >= self.bbox_conf_threshold
            ]
            current_tracks = self.tracker.update(current_frame_cyclist)
            for track in current_tracks:
                if track.get("track_id") is not None:
                    cyclist_trajectory[track["track_id"]].append(track)
        return cyclist_trajectory
