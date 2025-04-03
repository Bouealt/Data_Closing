import ctypes
from dataclasses import dataclass
from math import inf

from optparse import Option
import os
import os.path as osp
from dataclasses import dataclass, field
import av
import io
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict
import ctypes
import numpy as np
import json
import datetime


class FrameHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("channel", ctypes.c_uint, 8),
        ("stream_type", ctypes.c_uint, 24),
        ("stream_len", ctypes.c_uint, 24),
        ("stream_exam", ctypes.c_uint, 8),
        ("extend_len", ctypes.c_uint, 24),
        ("extend_count", ctypes.c_uint, 8),
    ]


class ExtendHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("extend_type", ctypes.c_uint, 8),
        ("extend_len", ctypes.c_uint, 24),
    ]


class AIInfoMetaHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("ver", ctypes.c_uint32, 32),
        ("reserved1", ctypes.c_byte, 8),
        ("group_id", ctypes.c_uint32, 32),
        ("reserved2", ctypes.c_uint32, 32),
        ("width", ctypes.c_uint32, 32),
        ("height", ctypes.c_uint32, 32),
    ]


class AIInfoHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("reserve", ctypes.c_uint, 32),
        ("pts", ctypes.c_ulonglong, 64),
        ("info_len", ctypes.c_uint, 32),
    ]


class VideoInfo(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("width", ctypes.c_uint, 12),
        ("height", ctypes.c_uint, 12),
        ("fps", ctypes.c_uint, 8),
    ]


class RTCTime(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("year", ctypes.c_uint, 8),
        ("month", ctypes.c_uint, 8),
        ("day", ctypes.c_uint, 8),
        ("hour", ctypes.c_uint, 8),
        ("minute", ctypes.c_uint, 8),
        ("second", ctypes.c_uint, 8),
        ("millisecond", ctypes.c_uint, 10),
        ("week", ctypes.c_uint, 3),
        ("reserve", ctypes.c_uint, 2),
        ("milli_validate", ctypes.c_uint, 1),
    ]


class GPS(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("gps_status", ctypes.c_uint, 8),
        ("speed_unit", ctypes.c_uint, 8),
        ("speed", ctypes.c_uint, 16),
        ("latitude_degree", ctypes.c_uint, 8),
        ("latitude_cent", ctypes.c_uint, 8),
        ("longitude_degree", ctypes.c_uint, 8),
        ("longitude_cent", ctypes.c_uint, 8),
        ("latitude_second", ctypes.c_ulonglong, 64),
        ("longitude_second", ctypes.c_ulonglong, 64),
        ("gps_angle", ctypes.c_uint, 16),
        ("direction_latitude", ctypes.c_uint, 8),
        ("direction_longitude", ctypes.c_uint, 8),
        ("altitude", ctypes.c_int, 16),
        ("reserved", ctypes.c_uint, 16),
    ]


# 算法叠加的每帧数据
@dataclass
class AIFrameIndex:
    pts: int = 0
    group_id: int = 0
    width: int = 0
    height: int = 0
    data: Dict[str, List] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return dict(pts=int(self.pts), data=self.data)

    @classmethod
    def from_dict(cls, item):
        obj = cls()
        obj.pts = item["pts"]
        obj.data = item["data"]
        return obj


@dataclass
class GPSInfo:

    lng: float = 0
    lat: float = 0

    def to_dict(self) -> Dict:
        return {"lng": self.lng, "lat": self.lat}

    @classmethod
    def from_dict(cls, item):
        obj = cls()
        obj.lng = item["lng"]
        obj.lat = item["lat"]
        return obj


@dataclass
class FrameIndex:
    is_i_frame: bool = True
    frame_begin: int = 0
    frame_end: int = 0
    stream_begin: int = 0
    pts: Optional[int] = 0
    rtctime: Optional[datetime.datetime] = None
    width: int = 0
    height: int = 0
    fps: float = 0
    gps: Optional[GPSInfo] = None

    @property
    def frame_size(self):
        return self.frame_end - self.frame_begin

    @property
    def stream_size(self):
        return self.frame_begin - self.stream_begin

    def to_dict(self) -> Dict:
        return dict(
            is_i_frame=self.is_i_frame,
            frame_begin=self.frame_begin,
            frame_end=self.frame_end,
            stream_begin=self.stream_begin,
            pts=self.pts,
            width=self.width,
            height=self.height,
            fps=self.fps,
            rtctime=(
                None
                if self.rtctime is None
                else self.rtctime.strftime("%Y-%m-%d %H:%M:%S.%f")
            ),
            gps=(None if self.gps is None else self.gps.to_dict()),
        )

    @classmethod
    def from_dict(cls, item):
        obj = cls()
        obj.is_i_frame = item["I_FRAME"]
        obj.frame_begin = item["frame_begin"]
        obj.frame_end = item["frame_end"]
        obj.stream_begin = item["stream_begin"]
        obj.pts = item["pts"]
        obj.width = item["width"]
        obj.height = item["height"]
        obj.fps = item["fps"]
        obj.rtctime = (
            None
            if item["rtctime"] is None
            else datetime.datetime.fromisoformat(item["rtctime"])
        )
        obj.gps = None if item["gps"] is None else GPSInfo.from_dict(item["gps"])
        return obj
