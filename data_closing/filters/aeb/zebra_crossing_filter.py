from typing import Any, Optional, Dict, List
from collections import defaultdict

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ..common.object_tracker import SimpleSortTracker
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap

@FILTER.register_module()
class ZebraCrossingFilter(ABCFilter):
    """
    Filter for detecting zebra crossing (crosswalk) scenes using tracked detection results.

    This filter tracks detected zebra crossings in video frames and determines whether a crossing scene exists
    by confirming persistent presence over a minimum number of frames.

    Returns:
        Dict[str, Any]: e.g., {'have_zebra_crossing': bool}, indicating whether a zebra crossing scene was detected.

    Notes:
        - Typical detection targets include: 'zebra_crossing', 'crossing'.
        - The filter uses a tracker (SORT/DeepSORT paradigm) to aggregate detections across frames and avoid false positives.
        - The zebra crossing scene is confirmed only if the tracked object is present for at least `min_frames`.
    """

    
    DEFAULT_TARGET_CLASSES = (
        "zebra_crossing",
    )
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("ZebraCrossingFilter")
    
    
    def __init__(self, 
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser", 
                 iou_threshold: float = 0.50,
                 max_age: int = 10,
                 n_init: int = 3,
                 target_classes: Optional[List[str]] = None,
                 bbox_conf_threshold: float = 0.3,
                 min_frames: int = 25,
                 *args, **kwargs):
        """
        Initializes the zero_crossing filter.

        Args:
            task_id (str, optional): Task identifier (e.g., 'aeb'). Defaults to "aeb".
            filter_key (str, optional): Output dict key for filter results. Uses DEFAULT_FILTER_KEY if None.
            model_source (str, optional): Key for detection results in input data. Defaults to "det_header_parser".
            iou_threshold (float, optional): IoU threshold for tracker data association. Defaults to 0.3.
            max_age (int, optional): Maximum allowed missed frames for a track before deletion. Defaults to 10.
            n_init (int, optional): Number of consecutive detections before track is confirmed. Defaults to 3.
            target_classes (List[str], optional): List of valid detection class names. Uses DEFAULT_TARGET_CLASSES if None.
            bbox_conf_threshold (float, optional): Minimum bounding box confidence for a detection to be used. Defaults to 0.3.
            min_frames (int, optional): Minimum consecutive abnormal frames required to trigger the filter. Defaults to 25.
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
        self.min_frames = min_frames


    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply zebra crossing detection to video frames.

        Args:
            data (Dict[str, Any]): Input dictionary containing detection results.

        Returns:
            Dict[str, Any]: Example: {'zebra_crossing_filter': {'have_zebra_crossing': bool}}
        """
        parsed_headers = data.get("parsed_headers", {})
        det_headers = None
        if self.model_source in parsed_headers:
            det_headers = parsed_headers[self.model_source]
        elif "extractor_results" in data and self.model_source in data["extractor_results"]:
            det_headers = data["extractor_results"][self.model_source]

        have_zebra_crossing = False
        if det_headers:
            zebra_tracks = self._construct_zebra_tracks(det_headers)
            # For each track, check persistence frame count
            for track_id, tracks in zebra_tracks.items():
                if len(tracks) >= self.min_frames:
                    have_zebra_crossing = True
                    break

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_zebra_crossing
            }
        }


    def _construct_zebra_tracks(
        self, det_headers: List[Dict[str, Any]]
    ) -> Dict[int, List[Dict[str, Any]]]:
        """
        Track zebra crossing targets and build their trajectories.

        Args:
            det_headers (List[Dict[str, Any]]): List of detection headers per frame.

        Returns:
            Dict[int, List[Dict[str, Any]]]: Mapping from track_id to per-frame zebra track dicts.
        """
        zebra_tracks = defaultdict(list)
        for header in det_headers:
            current_detections = [
                det_roi for det_roi in header.get("det_roi", [])
                if self.classes_map.map_class(det_roi.get("cls_name", "")) in self.target_classes and
                   det_roi.get("score", 0) >= self.bbox_conf_threshold
            ]
            current_tracks = self.tracker.update(current_detections)
            for track in current_tracks:
                if track.get("track_id") is not None:
                    zebra_tracks[track["track_id"]].append(track)
        return zebra_tracks