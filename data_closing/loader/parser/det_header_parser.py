import re
import numpy as np
from typing import List, Dict, AnyStr, Tuple
from loguru import logger
from dataclasses import dataclass
from .abc_parser import ABCParser
from ..abc_loader import PARSER
from . import frame_types
from ...core import utils


@dataclass
class DETRoiRect:
    x: int
    y: int
    w: int
    h: int

    @staticmethod
    def from_dict(data: dict) -> 'DETRoiRect':
        return DETRoiRect(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class DETDetectRect:
    x: int
    y: int
    w: int
    h: int
    score: float
    cls_idx: int
    attr: int
    cls_name: str

    is_cipv: bool = False

    @staticmethod
    def from_dict(data: dict) -> 'DETDetectRect':
        return DETDetectRect(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@PARSER.register_module()
class DetHeaderParser(ABCParser):
    GROUP_ID = 32
    CIPV_GROUP_ID = 2  # CIPV 的文字信息储存在 group_id 为 2 的帧头中

    def __init__(
            self,
            classes: List[Dict],
            rect_text_offset_x=0,
            rect_text_offset_y=30,
            cipv_tolerance: float = 3,
            car_reg_match_threshold: float = 0.8,
            *args,
            **kwargs):
        """初始化 DetHeaderParser
        用于从 ExtractTool 输出的原始 json 帧头文件中解析出检测相关的目标

        Args:
            classes (List[Dict]): 类别列表，用于根据 index 转换为对应的类别文本
            rect_text_offset_x (int, optional): Text 和 Rect 的 x 轴偏移。（默认为 0）
            rect_text_offset_y (int, optional): Text 和 Rect 的 y 轴偏移。（默认为 30）
            cipv_tolerance (float, optional): CIPV 文本 xy 坐标和对应 ROI 左上角 xy 距离的容忍度距离，即距离小于该值为一个匹配对。（默认为 3）
            car_reg_match_threshold (float, optional): 车辆车头车尾匹配的阈值，即交集/车头尾 > 该阈值。（默认为 0.8）
        """
        super().__init__(*args, **kwargs)
        self._classes_parser = ClassesParser(classes)
        self._rect_text_offset_x = rect_text_offset_x
        self._rect_text_offset_y = rect_text_offset_y
        self._cipv_tolerance = cipv_tolerance
        self._car_reg_match_threshold = car_reg_match_threshold

    def parse(self, raw_header_dict: Dict) -> Dict:
        assert "ai_info" in raw_header_dict, "raw_header_dict must contain \"ai_info\" key"
        # 所有的 frames
        frames_dict = raw_header_dict["ai_info"]["frames"]
        # 提取出属于 AEB 的 frames
        det_frames = []
        for frame_dict in frames_dict:
            frame = frame_types.Frame.from_dict(frame_dict)
            current_group = None
            cipv_group = None
            for info in frame.infos:
                if info.group_id == self.GROUP_ID:
                    current_group = info
                elif info.group_id == self.CIPV_GROUP_ID:
                    cipv_group = info
            # GROUP_ID == 32 必须存在，但是 CIPV_GROUP_ID == 2 并不要求
            if current_group is not None:
                infos = [info for info in (current_group, cipv_group) if info is not None]
                frame.infos = infos
                det_frames.append(frame)
        det_parsed_frame_dict_list = []
        for det_frame in det_frames:
            det_parsed_frame_dict = self._parse_single_frame(det_frame)
            det_parsed_frame_dict["frame_id"] = det_frame.frame_id
            det_parsed_frame_dict["frame_pts"] = det_frame.frame_pts
            det_parsed_frame_dict["mp4_pts"] = det_frame.mp4_pts
            det_parsed_frame_dict_list.append(det_parsed_frame_dict)
        return {
            utils.camel_to_snake(self.__class__.__name__): det_parsed_frame_dict_list
        }

    def _parse_single_frame(self, frame: frame_types.Frame):
        det_info = [info for info in frame.infos if info.group_id == self.GROUP_ID][0]
        cipv_object_strs: List[Tuple[frame_types.Text, np.ndarray, Tuple[str, str]]] = []
        if len(frame.infos) == 2:
            cipv_info: frame_types.Info = [
                info for info in frame.infos if info.group_id == self.CIPV_GROUP_ID][0]
            for label_str in cipv_info.text:
                if "cipv" in label_str.t.lower():
                    # 重新迭代字符串，找到 CIPV 下方的额外的字符串用于类别判定
                    extra_strs = []
                    for extra_str in cipv_info.text:
                        if extra_str.x == label_str.x and extra_str.y > label_str.y:
                            extra_strs.append(extra_str)
                    cipv_components = label_str.t.split("/")
                    if len(extra_strs) > 0 and len(cipv_components) == 3:
                        # 具体匹配依赖的字段规则查看钉钉文档《公交AEB叠加说明》
                        extra_strs = sorted(extra_strs, key=lambda it: it.y)
                        type_name, attr_name = None, None
                        if extra_strs[0].t.upper().startswith("P"):  # 这是一个行人 CIPV
                            main_type, sub_type, _ = cipv_components
                            type_name = "person"
                            attr_name = self._classes_parser.cipv_person_mapper.get(
                                main_type, "none")
                        elif extra_strs[0].t.upper().startswith("V"):  # 这是一个车辆 CIPV
                            main_type, sub_type, _ = cipv_components
                            type_name = "car"
                            attr_name = self._classes_parser.cipv_car_mapper.get(sub_type, "none")
                        if type_name and attr_name:
                            cipv_object_strs.append((label_str, np.array(
                                [label_str.x, label_str.y], dtype=np.float32), (type_name, attr_name)))

        result_roi = []
        result_det_roi = []

        for rect in det_info.rect:
            if frame_types.GroupInfoColor(rect.c) == frame_types.GroupInfoColor.WHITE:
                result_roi.append(DETRoiRect(x=rect.x, y=rect.y,
                                             w=rect.w, h=rect.h))
            if frame_types.GroupInfoColor(rect.c) != frame_types.GroupInfoColor.BLUE:
                continue
            for text in det_info.text:
                if ((text.x + self._rect_text_offset_x)
                        == text.x) and ((rect.y + self._rect_text_offset_y) == text.y):
                    try:
                        text_split = re.findall(r"\d+\.?\d*", text.t)
                        cls_idx = int(text_split[0])
                        attr = int(text_split[1])
                        score = float(text_split[2])
                        class_name = self._classes_parser.get_attr_name(cls_idx, attr)
                        if class_name is None:
                            continue
                        is_cipv_object = False
                        rect_pt = np.array([rect.x, rect.y], dtype=np.float32)
                        for cipv_str, cipv_pt, (cipv_class_name,
                                                cipv_attr_name) in cipv_object_strs:
                            dist = np.linalg.norm(rect_pt - cipv_pt, ord=2)
                            if dist <= self._cipv_tolerance:
                                # 当位置满足要求之后，还需要进一步对类别进行匹配。
                                main_class_name = [
                                    clz for clz in self._classes_parser.classes if clz['cls_idx'] == cls_idx][0]["cls_name"]
                                if main_class_name == cipv_class_name:
                                    is_cipv_object = True
                                    break
                        result_det_roi.append(
                            DETDetectRect(x=rect.x, y=rect.y,
                                          w=rect.w, h=rect.h,
                                          score=score, cls_idx=cls_idx,
                                          attr=attr, cls_name=class_name, is_cipv=is_cipv_object))
                    except BaseException:
                        pass
        for roi in result_det_roi:
            is_cipv = roi.is_cipv
            cls_idx = roi.cls_idx
            main_cls_name = self._classes_parser.get_cls_name(cls_idx)  # cls_name 在这里为大类
            # 当 car（车辆）类型被标记为 CIPV 时，需要进一步将匹配的车头车尾也标记为 CIPV
            if main_cls_name == "car" and is_cipv:
                for reg_roi in result_det_roi:
                    is_reg_or_front = "reg" in reg_roi.cls_name or "front" in reg_roi.cls_name
                    if roi is not reg_roi and is_reg_or_front and not reg_roi.is_cipv:
                        car_bbox = [roi.x, roi.y, roi.w, roi.h]
                        other_bbox = [reg_roi.x, reg_roi.y, reg_roi.w, reg_roi.h]
                        intersection = bbox_intersect(car_bbox, other_bbox)
                        overlap_ratio = intersection / (reg_roi.w * reg_roi.h)
                        if overlap_ratio >= self._car_reg_match_threshold:
                            reg_roi.is_cipv = True
                            break

        return {"roi": [roi.to_dict() for roi in result_roi],
                "det_roi": [det_roi.to_dict() for det_roi in result_det_roi]}


class ClassesParser:
    def __init__(self, classes: List[Dict]):
        self._classes = classes
        # 钉钉文档《公交AEB叠加说明》中描述的对应关系
        self._cipv_person_mapper = {
            "P": "pedestrian",
            "M": "motorcyclist",
            "B": "bicyclist",
            "N": "none"
        }
        self._cipv_car_mapper = {
            "C": "car",
            "B": "bus",
            "T": "truck",
            "SR": "car_reg",
            "BR": "car_big_reg",
            "SF": "car_front",
            "BF": "car_big_front",
            "Nor": "none"
        }

    @property
    def classes(self):
        return self._classes

    @property
    def cipv_person_mapper(self):
        return self._cipv_person_mapper

    @property
    def cipv_car_mapper(self):
        return self._cipv_car_mapper

    def get_attr_name(self, cls_idx: int, attr_idx: int) -> str:
        for cls in self._classes:
            if cls['cls_idx'] == cls_idx:
                if 'attr' in cls:
                    for attr in cls['attr']:
                        if attr['attr_idx'] == attr_idx:
                            return attr['attr_name']
                return cls['cls_name']
        raise ValueError(f"Class with cls_idx {cls_idx} and attr_idx {attr_idx} not found.")

    def get_cls_name(self, cls_idx):
        for cls in self._classes:
            if cls['cls_idx'] == cls_idx:
                return cls['cls_name']
        raise ValueError(f"Class with cls_idx {cls_idx} not found.")


def bbox_intersect(bbox1, bbox2):
    """
    计算两个边界框的交集面积

    Args:
        bbox1: 第一个边界框，格式为 [x, y, w, h]
        bbox2: 第二个边界框，格式为 [x, y, w, h]

    Returns:
        float: 交集面积，如果没有交集则返回 0.0
    """
    # 输入验证
    if not isinstance(bbox1, (list, tuple, np.ndarray)) or len(bbox1) != 4:
        raise ValueError("bbox1 必须是包含4个元素的序列 [x, y, w, h]")

    if not isinstance(bbox2, (list, tuple, np.ndarray)) or len(bbox2) != 4:
        raise ValueError("bbox2 必须是包含4个元素的序列 [x, y, w, h]")

    # 解包边界框坐标
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # 类型转换确保数值计算
    x1, y1, w1, h1 = float(x1), float(y1), float(w1), float(h1)
    x2, y2, w2, h2 = float(x2), float(y2), float(w2), float(h2)

    # 验证边界框参数的有效性
    if w1 <= 0 or h1 <= 0 or w2 <= 0 or h2 <= 0:
        logger.warning("检测到无效的边界框尺寸，宽度或高度小于等于0")
        return 0.0

    # 计算边界框的右边界和下边界
    x1_right, y1_bottom = x1 + w1, y1 + h1
    x2_right, y2_bottom = x2 + w2, y2 + h2

    # 计算交集区域
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1_right, x2_right)
    y_bottom = min(y1_bottom, y2_bottom)

    # 检查是否有交集
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0

    # 计算交集面积
    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    return intersection_area


def bbox_iou(bbox1, bbox2):
    """
    计算两个边界框的 IoU (Intersection over Union)

    Args:
        bbox1: 第一个边界框，格式为 [x, y, w, h]
        bbox2: 第二个边界框，格式为 [x, y, w, h]

    Returns:
        float: IoU 值，范围 [0, 1]，如果没有交集则返回 0.0
    """
    # 计算交集面积
    intersection_area = bbox_intersect(bbox1, bbox2)

    if intersection_area == 0.0:
        return 0.0

    # 解包边界框坐标
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2

    # 类型转换确保数值计算
    x1, y1, w1, h1 = float(x1), float(y1), float(w1), float(h1)
    x2, y2, w2, h2 = float(x2), float(y2), float(w2), float(h2)

    # 计算两个边界框的面积
    area1 = w1 * h1
    area2 = w2 * h2

    # 计算并集面积
    union_area = area1 + area2 - intersection_area

    # 计算 IoU
    iou = intersection_area / union_area

    return iou
