import os
import glob
import os
import cv2
from tqdm import tqdm
import json

from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils

import numpy as np

@FILTER.register_module()
class ErrorMatchFilter:
    """
    Error matching detection filter.

    Args:
        consecu_thre (int): Consecutive frame threshold
        total_thre (int): Total frame threshold
        CLASS_MAP (Dict): Class name mapping dictionary
        CLS_NAMES (List): List of valid class names

    Returns:
        string + bool
    """
    def __init__(self,
                 consecu_thre = 5,
                 total_thre = 25,
                 *args, **kwargs):

        self.consecu_thre = consecu_thre
        self.total_thre = total_thre
        self.CLASS_MAP = {
            'car': 'car',
            'bus': 'bus',
            'truck': 'truck',
            'pedestrian': 'person',
            'motorcyclist': 'motorcyclist',
            'bicyclist': 'bicyclist'
        }
        self.CLS_NAMES = list(self.CLASS_MAP.keys())

    def apply(self, data):
        consecutive_abnormal = 0
        total_abnormal = 0
        parsed_headers = data["parsed_headers"]
        det_headers = parsed_headers.get("det_header_parser", None)
        det_headers_lm = data["extractor_results"]["det_gdino_extractor"]

        for frame_idx, (plate_header, lm_header) in enumerate(zip(det_headers, det_headers_lm)):
            result = self.check_abnormal(plate_header, lm_header)
            if result:
                consecutive_abnormal += 1
                total_abnormal += 1
                if consecutive_abnormal >= self.consecu_thre or total_abnormal >= self.total_thre :
                    return {
                        utils.camel_to_snake(
                            self.__class__.__name__): {
                            "have_error_match": True}}
            else:
                consecutive_abnormal = 0

        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_error_match": False}}

    def check_abnormal(self, plate_header, lm_header):
        plate_boxes, plate_classes = [], []
        for det_roi in plate_header["det_roi"]:
            if (cls_name := det_roi["cls_name"].lower()) in self.CLS_NAMES:
                x = det_roi["x"]
                y = det_roi["y"]
                w = det_roi["w"]
                h = det_roi["h"]
                converted_bbox = [x, y, x + w, y + h]
                plate_boxes.append(converted_bbox)
                plate_classes.append(cls_name)

        platelm_boxes = []
        platelm_classes = []
        for det in lm_header["det_roi"]:
            if (mapped_cls := self.CLASS_MAP.get(det["clz_name"])) is not None:

                x = det["x"]
                y = det["y"]
                w = det["w"]
                h = det["h"]

                converted_bbox = [x, y, x + w, y + h]
                platelm_boxes.append(converted_bbox)
                platelm_classes.append(mapped_cls)

        abnormal = False
        for p_box, p_cls in zip(plate_boxes, plate_classes):
            match = False
            for m_box, m_cls in zip(platelm_boxes, platelm_classes):
                if p_cls == m_cls and self.calculate_iou(p_box, m_box) >= 0.5:
                    match = True
                    break
            if not match:
                abnormal = True
                return abnormal
        return abnormal

    def calculate_iou(self, box1, box2):
        """caculate bbox IOU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union != 0 else 0