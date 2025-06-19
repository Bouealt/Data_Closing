import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...core import utils
from ...utils.classes_utils import validate_target_classes, ClassesMap, classes_adjust_bbox_bottom_third

@FILTER.register_module()
class CipvConsistencyFilter(ABCFilter):
    """
    Filter for checking CIPV (Closest In Path Vehicle) consistency between board-level and large-model detections.

    This filter compares per-frame CIPV detection results and reports inconsistency if abnormal frames
    occur for more than the specified consecutive threshold.

    Returns:
        Dictionary containing filter results:
        {
            "cipv_consistency_filter": {
                "have_cipv_inconsistency": bool
            }
        }
    """
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("CipvConsistencyFilter")
    DEFAULT_TARGET_CLASSES = (
        "car",
        "bus",
        "truck",
        "van",
        
        "person",
        "motorcyclist",
        "bicyclist",
        "tricyclist",
        
        "car_reg",
        "car_front",
        "car_big_reg",
        "car_big_front",
        "tricycle_reg",
    )

    def __init__(self,
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "gdino_det_extractor",
                 target_classes: Optional[List[str]] = None,
                 iou_threshold = 0.50,
                 min_frames = 5,
                 adjust_bbox_bottom_third = True,
                 *args, **kwargs):
        """
        Initializes the CIPV consistency filter.

        Args:
            task_id (str, optional): Task identifier. Default is "aeb".
            filter_key (str, optional): Output dict key. Default uses DEFAULT_FILTER_KEY.
            model_source (str, optional): Key for large-model detection results.
            target_classes (List[str], optional): Valid CIPV class names. Uses DEFAULT_TARGET_CLASSES if None.
            iou_threshold (float, optional): IoU threshold for bounding box matching (0.0 to 1.0).
            min_frames (int, optional): Minimum consecutive abnormal frames to trigger inconsistency.
            adjust_bbox_bottom_third (bool, optional): Whether to adjust specified classes' bbox to bottom 1/3. Default is True.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__)
        self.classes_map = ClassesMap(task_id=task_id)
        self.iou_threshold = iou_threshold
        self.min_frames = min_frames
        self.adjust_bbox_bottom_third = adjust_bbox_bottom_third
        
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Detects CIPV inconsistencies in the video frames.

        Args:
            data: Input data dictionary containing:
                - parsed_headers: Board detection results from det_header_parser
                - extractor_results: Large model detection results under specified source key

        Returns:
            Dictionary containing filter results:
            {
                "cipv_consistency_filter": {
                    "have_cipv_inconsistency": bool
                }
            }
        """
        consecutive_abnormal = 0
        det_headers = data.get("parsed_headers", {}).get("det_header_parser", [])
        det_headers_lm = data.get("extractor_results", {}).get(self.model_source, [])
        n_frames = min(len(det_headers), len(det_headers_lm))

        for i in range(n_frames):
            plate_header = det_headers[i]
            lm_header = det_headers_lm[i]

            if self._check_abnormal(plate_header, lm_header):
                consecutive_abnormal += 1
                if consecutive_abnormal >= self.min_frames:
                    return {
                        utils.camel_to_snake(self.__class__.__name__): {
                            self.filter_key: True
                        }
                    }
            else:
                consecutive_abnormal = 0

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: False
            }
        }

    def _check_abnormal(self, plate_header: Dict, lm_header: Dict) -> bool:
        """Checks if current frame shows abnormal CIPV detection.

        Args:
            plate_header: Board detection header dictionary
            lm_header: Large model detection header dictionary

        Returns:
            True if abnormal CIPV detection is found, False otherwise
        """
        plate_boxes, plate_classes = self._extract_cipv_detections(plate_header)
        lm_boxes, lm_classes = self._extract_lm_detections(lm_header)

        # Vectorized IoU calculation for better performance
        if plate_boxes and lm_boxes:
            iou_matrix = self._calculate_iou_matrix(plate_boxes, lm_boxes)
            class_match = np.array(plate_classes)[:, None] == np.array(lm_classes)
            valid_matches = (iou_matrix >= self.iou_threshold) & class_match
            return not np.any(valid_matches.any(axis=1))

        return bool(plate_boxes)  # Abnormal if we have CIPV detections but no LM detections

    def _extract_cipv_detections(self, header: Dict) -> Tuple[List[List[float]], List[str]]:
        """Extracts CIPV detections from board detection header.
        
        Args:
            header: Board detection header dictionary
            
        Returns:
            Tuple of (bounding boxes, class names) for CIPV detections
        """
        boxes, classes = [], []
        for det_roi in header.get("det_roi", []):
            cls_name = det_roi.get("cls_name", "").lower()
            is_cipv = str(det_roi.get("is_cipv", "")).lower()
            if self.classes_map.map_class(cls_name) in self.target_classes and is_cipv == 'true':
                x, y, w, h = det_roi["x"], det_roi["y"], det_roi["w"], det_roi["h"]
                boxes.append([x, y, x + w, y + h])
                classes.append(cls_name)
        return boxes, classes

    def _extract_lm_detections(self, header: Dict) -> Tuple[List[List[float]], List[str]]:
        """Extracts relevant detections from large model header.
        
        Args:
            header: Large model detection header dictionary
            
        Returns:
            Tuple of (bounding boxes, class names) for target class detections
        """
        boxes, classes = [], []
        for det in header.get("det_roi", []):
            cls_name = det.get("cls_name", "").lower()
            if self.classes_map.map_class(cls_name) in self.target_classes:
                x, y, w, h = det["x"], det["y"], det["w"], det["h"]
                if self.adjust_bbox_bottom_third:
                    x, y, w, h = classes_adjust_bbox_bottom_third(cls_name, x, y, w, h)
                boxes.append([x, y, x + w, y + h])
                classes.append(cls_name)
        return boxes, classes

    @staticmethod
    def _calculate_iou_matrix(boxes1: List[List[float]], boxes2: List[List[float]]) -> np.ndarray:
        """Calculates IoU matrix between two sets of bounding boxes.
        
        Args:
            boxes1: First set of bounding boxes [N x 4]
            boxes2: Second set of bounding boxes [M x 4]
            
        Returns:
            IoU matrix of shape [N x M]
        """
        boxes1 = np.array(boxes1)
        boxes2 = np.array(boxes2)
        
        # Calculate intersection coordinates
        x1 = np.maximum(boxes1[:, 0, None], boxes2[:, 0])
        y1 = np.maximum(boxes1[:, 1, None], boxes2[:, 1])
        x2 = np.minimum(boxes1[:, 2, None], boxes2[:, 2])
        y2 = np.minimum(boxes1[:, 3, None], boxes2[:, 3])
        
        # Calculate areas
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
        area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
        
        # Calculate IoU
        union = area1[:, None] + area2 - inter
        return np.where(union > 0, inter / union, 0.0)