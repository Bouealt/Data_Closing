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
            *args,
            **kwargs):
        """初始化 DetHeaderParser
        用于从 ExtractTool 输出的原始 json 帧头文件中解析出检测相关的目标

        Args:
            classes (List[Dict]): 类别列表，用于根据 index 转换为对应的类别文本
            rect_text_offset_x (int, optional): Text 和 Rect 的 x 轴偏移。（默认为 0）
            rect_text_offset_y (int, optional): Text 和 Rect 的 y 轴偏移。（默认为 30）
            cipv_tolerance (float, optional): CIPV 文本 xy 坐标和对应 ROI 左上角 xy 距离的容忍度距离，即距离小于该值为一个匹配对。（默认为 3）
        """
        super().__init__(*args, **kwargs)
        self._classes_parser = ClassesParser(classes)
        self._rect_text_offset_x = rect_text_offset_x
        self._rect_text_offset_y = rect_text_offset_y
        self._cipv_tolerance = cipv_tolerance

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
                        class_name = self._classes_parser.get_class_name(cls_idx, attr)
                        if class_name is None:
                            continue
                        is_cipv_object = False
                        rect_pt = np.array([rect.x, rect.y], dtype=np.float32)
                        # TODO: 是否还需要根据 CIPV 字符串的类别和 ROI 的类别进行匹配？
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
        return {"roi": [roi.to_dict() for roi in result_roi],
                "det_roi": [det_roi.to_dict() for det_roi in result_det_roi]}


class ClassesParser:
    def __init__(self, classes: List[Dict]):
        self._classes = classes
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

    def get_class_name(self, cls_idx: int, attr_idx: int) -> str:
        for cls in self._classes:
            if cls['cls_idx'] == cls_idx:
                if 'attr' in cls:
                    for attr in cls['attr']:
                        if attr['attr_idx'] == attr_idx:
                            return attr['attr_name']
                return cls['cls_name']
        raise ValueError(f"Class with cls_idx {cls_idx} and attr_idx {attr_idx} not found.")
