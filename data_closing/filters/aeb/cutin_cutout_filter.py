import numpy as np
from typing import Any, AnyStr, Optional, Dict, List
from collections import defaultdict

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ..common.object_tracker import SimpleSortTracker
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap

@FILTER.register_module()
class CutinCutoutFilter(ABCFilter):
    """
     cut-in/cut-out detection filter.

    This filter detects whether a vehicle cuts in or cuts out in the driving scene
    by analyzing tracked object trajectories and steering angle information.

    Attributes:
        DEFAULT_FILTER_KEY (str): Default filter output key.
        DEFAULT_TARGET_CLASSES (tuple): Default valid detection class names.
    """
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("CutinCutoutFilter")
    DEFAULT_TARGET_CLASSES = (
        "car",
        "bus",
        "truck",
        "van",
        
        "person",
        "motorcyclist",
        "bicyclist",
        "tricyclist",
    )
    def __init__(self, 
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser", 
                 iou_threshold = 0.50,
                 max_age: int = 10,
                 n_init: int = 3,
                 target_classes: Optional[List[str]] = None,
                 *args, **kwargs):
        """
        Initializes the cut-in/cut-out filter.

        Args:
            task_id (str, optional): Task identifier. Defaults to "aeb".
            filter_key (str, optional): Output dict key. Uses DEFAULT_FILTER_KEY if None.
            model_source (str, optional): Key for detection results in input data. Defaults to "det_header_parser".
            iou_threshold (float, optional): IoU threshold for object tracker. Defaults to 0.3.
            max_age (int, optional): Maximum missed frames for tracker. Defaults to 10.
            n_init (int, optional): Minimum consecutive detections to confirm track. Defaults to 3.
            target_classes (List[str], optional): Valid class names for objects to track. Uses DEFAULT_TARGET_CLASSES if None.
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
        
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detects cut-in or cut-out vehicle scenarios based on tracked object trajectories.

        Args:
            data (Dict[str, Any]): Input dictionary containing detection and CAN-bus results.

        Returns:
            Dict[str, Any]: Example: {'cutin_cutout_filter': {'have_cutin_cutout': bool}}
                Where value is True if cut-in or cut-out detected, else False.
        """
        parsed_headers = data["parsed_headers"]
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get(self.model_source, None)
        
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
            trajectory = self._construct_trajectory(det_headers)
            for track_id, tracks in trajectory.items():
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
                    break
        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_cutin_cutout
            }
        }

    def _construct_trajectory(self, det_headers: List[Dict[str, Any]]) -> Dict[Any, List[Dict[str, Any]]]:
        """
        Construct object trajectories for tracked objects in the sequence.

        Args:
            det_headers (List[Dict[str, Any]]): List of frame-wise detection result dicts.

        Returns:
            Dict[Any, List[Dict[str, Any]]]: Mapping from track_id to a list of object dicts per track.
        """
        object_trajectory = defaultdict(list)
        for header in det_headers:
            current_frame_objects = []
            for det_roi in header.get("det_roi", []):
                if self.classes_map.map_class(det_roi["cls_name"]) in self.target_classes:
                    current_frame_objects.append(det_roi)
            current_tracks = self.tracker.update(current_frame_objects)  # type: ignore
            for track in current_tracks:
                if track.get("track_id") is not None:
                    object_trajectory[track["track_id"]].append(track)
        return object_trajectory