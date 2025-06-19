from typing import Any, Optional, Dict, List

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap

@FILTER.register_module()
class PedestrianDensityFilter(ABCFilter):
    """
    Detects dense pedestrian/cyclist (vulnerable road user, VRU) scenarios in driving scenes.

    This filter tracks the number of VRUs in each frame. If, for at least `min_frames` consecutive frames,
    the count exceeds `num_person`, the scenario is flagged as a dense region.

    Returns:
        Dict[str, Any]: Example: {'pedestrian_density_filter': {'have_pedestrian_density': bool}}
    
    Todo:
        - Filter by object distance and box area.
    """
    DEFAULT_TARGET_CLASSES = (
        'person',
        
        'bicyclist',
        'motorcyclist',
        'tricyclist',
    )
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("PedestrianDensityFilter")
    DEFAULT_MAX_DISTANCE = 60.0

    def __init__(self,
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "det_header_parser",
                 target_classes: Optional[List[str]] = None,
                 max_distance: float = -1.0,
                 num_person: int = 20,
                 min_frames: int = 5,
                 *args, **kwargs):
        """
        Initializes the pedestrian density filter.

        Args:
            task_id (str, optional): Task identifier. Defaults to "aeb".
            filter_key (str, optional): Output dict key for filter results. Uses DEFAULT_FILTER_KEY if None.
            model_source (str, optional): Key to detection results in input data. Defaults to "det_header_parser".
            target_classes (List[str], optional): List of valid VRU (vulnerable road user) class names. Uses DEFAULT_TARGET_CLASSES if None.
            max_distance (float, optional): Distance threshold to filter objects. If negative, uses DEFAULT_MAX_DISTANCE. Defaults to -1.0.
            num_person (int, optional): Minimum VRU count per frame to be considered dense. Defaults to 20.
            min_frames (int, optional): Minimum consecutive frames exceeding `num_person` required to trigger density flag. Defaults to 5.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.num_person = num_person
        self.min_frames = min_frames
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__)
        self.classes_map = ClassesMap(task_id=task_id)
        self.max_distance = self.DEFAULT_MAX_DISTANCE if max_distance < 0 else max_distance


    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply VRU density detection to input data.

        Args:
            data (Dict[str, Any]): Input with parsed detection results.

        Returns:
            Dict[str, Any]: {'pedestrian_density_filter': {'have_pedestrian_density': bool}}
        """
        parsed_headers = data.get("parsed_headers", {})
        det_headers = None
        if self.model_source in parsed_headers:
            det_headers = parsed_headers[self.model_source]
        elif "extractor_results" in data and self.model_source in data["extractor_results"]:
            det_headers = data["extractor_results"][self.model_source]
        else:
            det_headers = None

        have_pedestrian_density = False
        consecutive_frames = 0

        if det_headers is not None:
            for header in det_headers:
                current_count = 0
                for det_roi in header.get("det_roi", []):
                    cls_name = det_roi.get("cls_name", "").lower()
                    if self.classes_map.map_class(cls_name) not in self.target_classes:
                        continue
                    # TODO: Enable distance filter below if available in data
                    # distance = det_roi.get("distance", float("inf"))
                    # if distance > self.max_distance:
                    #     continue
                    current_count += 1

                if current_count >= self.num_person:
                    consecutive_frames += 1
                    if consecutive_frames >= self.min_frames:
                        have_pedestrian_density = True
                        break
                else:
                    consecutive_frames = 0

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_pedestrian_density
            }
        }
