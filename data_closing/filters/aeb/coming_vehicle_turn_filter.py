from typing import Any, Optional, Dict, List
import numpy as np
from collections import defaultdict
from loguru import logger

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ..common.object_tracker import SimpleSortTracker
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap

@FILTER.register_module()
class ComingVehicleTurnFilter(ABCFilter):
    """
    Filter for detecting oncoming vehicle left-turn and U-turn maneuvers.

    This filter analyzes tracked vehicle trajectories and CAN information (steering angle)
    to determine whether an oncoming car performs a large lateral maneuver (left-turn or U-turn).

    Returns:
        Dict[str, Any]: Example: {'have_oncoming_vehicle_turn': bool}
        
    Todo:
        - Add right-turn detection logic.
    """
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("ComingVehicleTurnFilter")
    DEFAULT_TARGET_CLASSES = (
        "car_front",
        "big_car_front",
    )
    DEFAULT_MIN_LATERAL_RATIO = 0.5    # Minimum lateral movement ratio relative to frame width
    DEFAULT_MIN_PIXEL_SPAN = 200       # Minimum absolute pixel movement for U-turn detection
    DEFAULT_STEERING_THRESHOLD = 10    # Maximum steering angle (degrees) to exclude ego-vehicle turns

    def __init__(self,
                 task_id: str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser",
                 iou_threshold: float = 0.50,
                 max_age: int = 10,
                 n_init: int = 3,
                 target_classes: Optional[List[str]] = None,
                 min_lateral_ratio: float = 0.5,
                 min_pixel_span: float = 200,
                 steering_threshold: float = 10,
                 *args, **kwargs):
        """
        Initialize the filter and tracker, set detection and maneuver thresholds.

        Args:
            task_id (str, optional): Task identifier. Default is "aeb".
            filter_key (str, optional): Output dict key. Default uses DEFAULT_FILTER_KEY.
            model_source (str): Detector result source key, e.g., 'det_header_parser'.
            iou_threshold (float): IoU threshold for SORT tracker.
            max_age (int): Max age for tracker.
            n_init (int): Tracker min init frames.
            target_classes (List[str], optional): Vehicle classes considered for turn detection.
            min_lateral_ratio (float, optional): Minimal lateral movement (relative to width) for turn detection.
            min_pixel_span (float, optional): Minimal pixel movement for U-turn detection.
            steering_threshold (float, optional): Avg steering angle threshold to filter out ego-vehicle turns.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.tracker = SimpleSortTracker(
            max_age=max_age,
            n_init=n_init,
            iou_threshold=iou_threshold
        )
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__)
        self.classes_map = ClassesMap(task_id=task_id)
        self.min_lateral_ratio = (
            self.DEFAULT_MIN_LATERAL_RATIO if min_lateral_ratio is None else min_lateral_ratio
        )
        self.min_pixel_span = (
            self.DEFAULT_MIN_PIXEL_SPAN if min_pixel_span is None else min_pixel_span
        )
        self.steering_threshold = (
            self.DEFAULT_STEERING_THRESHOLD if steering_threshold is None else steering_threshold
        )  
        
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze detection and CAN info to determine if there is an oncoming vehicle turning or U-turning.

        Returns:
            Dict[str, Any]: Example: {'have_oncoming_vehicle_turn': bool}
        """
        have_coming_vehicle_turn = False
        steering_map = {}

        parsed_headers = data["parsed_headers"]
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get(self.model_source, None)
        video_width = data["metainfo"]["raw_ai_info"]["ai_info"]["width"]

        # Parse steering angle for each frame
        if aeb_headers:
            for header in aeb_headers:
                frame_pts = header.get("frame_pts")
                angle = header.get("aeb_can_information", {}).get("steering_wheel_angle", None)
                if frame_pts is not None and angle is not None:
                    steering_map[frame_pts] = angle
        steering_values = list(steering_map.values())
        has_steering = len(steering_values) > 0
        if not has_steering:
            logger.warning("Steering info is missing, degrade to pure trajectory judgment.")
        avg_steering = float(np.mean(np.abs(steering_values))) if has_steering else 0.0

        if det_headers is not None:
            car_front_trajectory = self._construct_vehicle_trajectory(det_headers)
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
                    have_coming_vehicle_turn = True
                    break

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_coming_vehicle_turn
            }
        }


    def _construct_vehicle_trajectory(self, det_headers: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
        """
        Track all target-class objects and build their trajectories across frames.

        Args:
            det_headers (List[Dict[str, Any]]): Detection results per frame.

        Returns:
            Dict[int, List[Dict[str, Any]]]: Mapping from track_id to per-frame track dicts.
        """
        vehicle_trajectory = defaultdict(list)
        for header in det_headers:
            frame_targets = [det_roi for det_roi in header.get("det_roi", [])
                             if self.classes_map.map_class(det_roi["cls_name"]) in self.target_classes]
            current_tracks = self.tracker.update(frame_targets)
            for track in current_tracks:
                if track.get("track_id") is not None:
                    vehicle_trajectory[track["track_id"]].append(track)
        return vehicle_trajectory