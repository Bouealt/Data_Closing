import re
from typing import List, Dict, AnyStr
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

    @staticmethod
    def from_dict(data: dict) -> 'DETDetectRect':
        return DETDetectRect(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@PARSER.register_module()
class DetHeaderParser(ABCParser):
    GROUP_ID = 32

    def __init__(
            self,
            classes: List[Dict],
            rect_text_offset_x=0,
            rect_text_offset_y=30,
            *args,
            **kwargs):
        super().__init__(*args, **kwargs)
        self._classes_parser = ClassesParser(classes)
        self._rect_text_offset_x = rect_text_offset_x
        self._rect_text_offset_y = rect_text_offset_y

    def parse(self, raw_header_dict: Dict) -> Dict:
        assert "ai_info" in raw_header_dict, "raw_header_dict must contain \"ai_info\" key"
        # 所有的 frames
        frames_dict = raw_header_dict["ai_info"]["frames"]
        # 提取出属于 AEB 的 frames
        det_frames = []
        for frame_dict in frames_dict:
            frame = frame_types.Frame.from_dict(frame_dict)
            frame.infos = [info for info in frame.infos if info.group_id == self.GROUP_ID]
            if len(frame.infos) > 0:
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
        if len(frame.infos) > 1:
            logger.warning(
                f"Frame {frame.frame_id} contains more than one AEB info, only the first one will be parsed")

        result_roi = []
        result_det_roi = []

        for rect in frame.infos[0].rect:
            if frame_types.GroupInfoColor(rect.c) == frame_types.GroupInfoColor.WHITE:
                result_roi.append(DETRoiRect(x=rect.x, y=rect.y,
                                             w=rect.w, h=rect.h))
            if frame_types.GroupInfoColor(rect.c) != frame_types.GroupInfoColor.BLUE:
                continue
            for text in frame.infos[0].text:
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
                        result_det_roi.append(
                            DETDetectRect(x=rect.x, y=rect.y,
                                          w=rect.w, h=rect.h,
                                          score=score, cls_idx=cls_idx,
                                          attr=attr, cls_name=class_name))
                    except BaseException:
                        pass
        return {"roi": [roi.to_dict() for roi in result_roi],
                "det_roi": [det_roi.to_dict() for det_roi in result_det_roi]}


class ClassesParser:
    def __init__(self, classes: List[Dict]):
        self._classes = classes

    def get_class_name(self, cls_idx: int, attr_idx: int) -> str:
        for cls in self._classes:
            if cls['cls_idx'] == cls_idx:
                if 'attr' in cls:
                    for attr in cls['attr']:
                        if attr['attr_idx'] == attr_idx:
                            return attr['attr_name']
                return cls['cls_name']
        raise ValueError(f"Class with cls_idx {cls_idx} and attr_idx {attr_idx} not found.")
