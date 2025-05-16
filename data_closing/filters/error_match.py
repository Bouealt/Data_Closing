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
        self.consecutive_abnormal = 0
        self.total_abnormal = 0

    def apply(self, data):
        model_boxes = []
        model_classes = []
        metainfo = data["metainfo"]
        parsed_headers = data["parsed_headers"]
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser", None)
        det_headers = parsed_headers.get("det_header_parser", None)
        det_headers_lm = data["extractor_results"]["det_gdino_extractor"]
        have_error_match = False

        for frame_idx, (plate_header, lm_header) in enumerate(zip(det_headers, det_headers_lm)):
            result = self.check_abnormal(plate_header, lm_header)
            have_error_match = result

        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_error_match": have_error_match}}

    def check_abnormal(self, plate_header, lm_header):

        plate_boxes, plate_classes = [], []
        for det_roi in plate_header["det_roi"]:
            if (cls_name := det_roi["cls_name"].lower()) in self.CLS_NAMES:
                x = det_roi["x"]
                y = det_roi["y"]
                w = det_roi["w"]
                h = det_roi["h"]
                converted_bbox = [x, y, x + w, y + h]  # 转换为 x1, y1, x2, y2
                plate_boxes.append(converted_bbox)
                plate_classes.append(cls_name)

        platelm_boxes = []
        platelm_classes = []
        for det in lm_header["det_roi"]:
            if (mapped_cls := self.CLASS_MAP.get(det["clz_name"])) is not None:
                x = det_roi["x"]
                y = det_roi["y"]
                w = det_roi["w"]
                h = det_roi["h"]
                converted_bbox = [x, y, x + w, y + h]  # 转换为 x1, y1, x2, y2
                platelm_boxes.append(converted_bbox)
                platelm_classes.append(mapped_cls)

        # 检测未匹配的板端结果
        abnormal = False
        for p_box, p_cls in zip(plate_boxes, plate_classes):
            match = False
            for m_box, m_cls in zip(platelm_boxes, platelm_classes):
                if p_cls == m_cls and self.calculate_iou(p_box, m_box) >= 0.5:  # IoU阈值设为0.5
                    match = True
                    break
            if not match:
                abnormal = True
                break

        if abnormal:
            self.consecutive_abnormal += 1
            self.total_abnormal += 1

            if self.consecutive_abnormal >= self.consecu_thre or self.total_abnormal >= self.total_thre:
                return True
        else:
            self.consecutive_abnormal = 0

        return False


    def calculate_iou(self, box1, box2):
        """计算两个bbox的IOU（交并比）"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union != 0 else 0