import json
from enum import Enum
from typing import List, Optional, AnyStr
from dataclasses import dataclass


class GroupInfoColor(Enum):
    # 帧头信息存储的颜色值
    RED = 0x0000FF
    YELLOW = 0xFFFF00
    BLUE = 0xFF0000
    WHITE = 0xFFFFFF
    BLACK = 0x000000
    GREEN = 0x00FF00


@dataclass
class Line:
    c: int
    x1: int
    x2: int
    y1: int
    y2: int

    @staticmethod
    def from_dict(data: dict) -> 'Line':
        return Line(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class Point:
    c: int
    x: int
    y: int

    @staticmethod
    def from_dict(data: dict) -> 'Point':
        return Point(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class Rect:
    c: int
    h: int
    w: int
    x: int
    y: int

    @staticmethod
    def from_dict(data: dict) -> 'Rect':
        return Rect(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class Text:
    t: str
    x: int
    y: int

    @staticmethod
    def from_dict(data: dict) -> 'Text':
        return Text(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class Info:
    dst_height: Optional[int]
    dst_width: Optional[int]
    group_id: int
    line: List[Line]
    point: List[Point]
    rect: List[Rect]
    text: List[Text]
    can: List[str]

    @staticmethod
    def from_dict(data: dict) -> 'Info':
        return Info(
            dst_height=data.get("dst_height", None),
            dst_width=data.get("dst_width", None),
            group_id=data["group_id"],
            line=[Line.from_dict(line) for line in data.get("line", [])],
            point=[Point.from_dict(point) for point in data.get("point", [])],
            rect=[Rect.from_dict(rect) for rect in data.get("rect", [])],
            text=[Text.from_dict(text) for text in data.get("text", [])],
            can=data.get("can", [])
        )

    def to_dict(self) -> dict:
        return {
            "dst_height": self.dst_height,
            "dst_width": self.dst_width,
            "group_id": self.group_id,
            "line": [line.to_dict() for line in self.line],
            "point": [point.to_dict() for point in self.point],
            "rect": [rect.to_dict() for rect in self.rect],
            "text": [text.to_dict() for text in self.text]
        }


@dataclass
class Frame:
    frame_id: int
    frame_pts: int
    infos: List[Info]
    mp4_pts: int

    @staticmethod
    def from_dict(data: dict) -> 'Frame':
        return Frame(
            frame_id=data["frame_id"],
            frame_pts=data["frame_pts"],
            infos=[Info.from_dict(info) for info in data.get("infos", [])],
            mp4_pts=data["mp4_pts"]
        )

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "frame_pts": self.frame_pts,
            "infos": [info.to_dict() for info in self.infos],
            "mp4_pts": self.mp4_pts
        }


@dataclass
class AIInfo:
    frames: List[Frame]
    video_id: int
    video_fmt: str
    video_name: str
    width: int
    height: int
    video_frame_num: int
    invalid_frame_num: int
    info_frame_num: int

    @staticmethod
    def from_dict(data: dict) -> 'AIInfo':
        return AIInfo(
            frames=[Frame.from_dict(frame) for frame in data.get("frames", [])],
            video_id=data["video_id"],
            video_fmt=data["video_fmt"],
            video_name=data["video_name"],
            width=data["width"],
            height=data["height"],
            video_frame_num=data["video_frame_num"],
            invalid_frame_num=data["invalid_frame_num"],
            info_frame_num=data["info_frame_num"]
        )

    def to_dict(self) -> dict:
        return {
            "frames": [frame.to_dict() for frame in self.frames],
            "video_id": self.video_id,
            "video_fmt": self.video_fmt,
            "video_name": self.video_name,
            "width": self.width,
            "height": self.height,
            "video_frame_num": self.video_frame_num,
            "invalid_frame_num": self.invalid_frame_num,
            "info_frame_num": self.info_frame_num
        }


@dataclass
class Root:
    ai_info: AIInfo
    version: str

    @staticmethod
    def from_dict(data: dict) -> 'Root':
        return Root(
            ai_info=AIInfo.from_dict(data["ai_info"]),
            version=data["version"]
        )

    def to_dict(self) -> dict:
        return {
            "ai_info": self.ai_info.to_dict(),
            "version": self.version
        }

# Example usage
# json_data = ... (load your JSON here)
# root = Root.from_dict(json_data)
# serialized = root.to_dict()
