import ctypes
from dataclasses import dataclass
from math import inf

import os
import os.path as osp
from dataclasses import dataclass, field
import av
import io
from typing import Dict, List, Tuple, Any, Union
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
class AIFrameData:

    pts: int = 0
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
