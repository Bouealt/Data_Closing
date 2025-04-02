import io
import os

import av
import cv2
import numpy as np
import itertools
import tqdm
import ctypes
from collections import namedtuple, defaultdict
from typing import BinaryIO, List

from . import header_types as headers


VideoFrameInfo = namedtuple(
    "VideoFrameInfo", field_names=["channel", "pts", "frame_type", "frame_pos"]
)
AIFrameInfo = namedtuple("AIFrameInfo", field_names=["channel", "pts", "ai_info"])


class H264Decoder:
    def __init__(self, file: str):
        self._file = file
        self._meta_info = []

        self._frame_info = []
        self._ai_info = []

        self.__analyze()

    def __analyze(self):
        with open(self._file, "rb") as fp:
            while True:
                # 移动指针到下一个帧头位置
                flag, _ = self.__move_to_frame_head(fp)
                if not flag:
                    break
                # 获取帧开始
                frame_head_offset = fp.tell()
                # 读取针头, 12字节
                frame_header = headers.FrameHeader.from_buffer(
                    bytearray(fp.read(ctypes.sizeof(headers.FrameHeader)))
                )
                # 读取扩展数据
                extend_data = fp.read(frame_header.extend_len)
                # 获取码流数据位置
                stream_data_offset = fp.tell()
                fp.seek(os.SEEK_CUR, frame_header.stream_len)
                frame_end_offset = fp.tell()
                ai_pts: int = -1
                frame_pts: int = -1
                width = 0
                height = 0
                fps = 0
                rtc_time = None
                frame_gps = None
                with io.BytesIO(extend_data) as extend_fp:
                    for _ in range(frame_header.extend_count):
                        # 扩展头
                        extent_header = headers.ExtendHeader.from_buffer(
                            bytearray(
                                extend_fp.read(ctypes.sizeof(headers.ExtendHeader))
                            )
                        )
                        extent_header.extend_len -= 4
                        extend_data_begin = extend_fp.tell()
                        if extent_header.extend_type == 1:
                            vinfo = headers.VideoInfo.from_buffer(
                                bytearray(
                                    extend_fp.read(ctypes.sizeof(headers.VideoInfo))
                                )
                            )
                            width = vinfo.width
                            height = vinfo.height
                            fps = vinfo.fps
                        # 2 为真实世界时间
                        elif extent_header.extend_type == 2:
                            rtc_time = headers.RTCTime.from_buffer(
                                bytearray(
                                    extend_fp.read(ctypes.sizeof(headers.RTCTime))
                                )
                            )
                        # 3 为帧pts时间戳
                        elif extent_header.extend_type == 3:
                            frame_pts = int.from_bytes(
                                extend_fp.read(extent_header.extend_len),
                                byteorder="little",
                                signed=False,
                            )
                        # 11 为GPS信息
                        elif extent_header.extend_type == 11:
                            frame_gps = headers.GPS.from_buffer(
                                bytearray(extend_fp.read(ctypes.sizeof(headers.GPS)))
                            )
                        elif extent_header.extend_type == 13:
                            info_header = headers.AIInfoHeader.from_buffer(
                                bytearray(
                                    extend_fp.read(ctypes.sizeof(headers.AIInfoHeader))
                                )
                            )
                            ai_pts = info_header.pts
                            # 一次性取出所有数据
                            with io.BytesIO(
                                extend_fp.read(info_header.info_len)
                            ) as info_fp:
                                all_ai_infos = self.__parse_ai_header(info_fp)
                                self._ai_info.append(
                                    {"ai_pts": ai_pts, "data": all_ai_infos}
                                )
                            # 丢弃尾部的垃圾数据
                            extend_data_end = extend_fp.tell()
                            dummy_extent_size = extent_header.extend_len - (
                                extend_data_end - extend_data_begin
                            )
                            if dummy_extent_size > 0:
                                extend_fp.seek(dummy_extent_size, io.SEEK_CUR)
                        else:
                            # 其他信息丢弃
                            extend_fp.read(extent_header.extend_len)

                stream_type = hex(frame_header.stream_type)
                if stream_type == "0x636432" or stream_type == "0x636433":
                    pass

    def __move_to_frame_head(self, fr: io.BufferedReader):
        # 移动流指针到下一个帧头位置
        offset = 0

        per = fr.read(1)  # 通道号
        cur = fr.read(1)
        net = fr.read(1)
        pos = fr.read(1)

        while True:
            if (
                (cur == b"2" or cur == b"3" or cur == b"4")
                and (net == b"d")
                and (pos == b"c")
            ):
                fr.seek(-4, 1)  # 往后回退4个字节
                return True, offset
            per = cur
            cur = net
            net = pos
            pos = fr.read(1)
            offset += 1
            if len(pos) == 0 and len(fr.read()) == 0:
                break

        return False, offset

    def __parse_ai_header(self, info_fp: io.BytesIO):
        all_ai_infos = defaultdict(list)
        # 前21个字节不重要，直接丢弃
        info_fp.read(21)
        while len(info_fp.read(1)) > 0:
            info_fp.seek(-1, io.SEEK_CUR)

            # AI 叠加信息类型: 1字节
            data_type = int.from_bytes(
                info_fp.read(1),
                byteorder="little",
                signed=False,
            )
            # AI 叠加信息个数: 1字节
            data_count = int.from_bytes(
                info_fp.read(1),
                byteorder="little",
                signed=False,
            )
            # AI 叠加信息总长度: 4字节
            data_len = int.from_bytes(
                info_fp.read(4),
                byteorder="little",
                signed=False,
            )

            info_data_begin = info_fp.tell()

            if data_len > 0:
                if data_type == 1:
                    # 点
                    # data_count个点, 每个点有x,y坐标交替存储, x和y各占2字节
                    xy_coords = []
                    for i in range(data_count):
                        x = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        xy_coords.append((x, y))
                    all_ai_infos["point"].extend(xy_coords)

                elif data_type == 2:
                    # 线
                    # data_count个线, 每个线有x1,y1,x2,y2坐标交替存储, x和y各占2字节
                    xy_coords = []
                    for i in range(data_count):
                        x1 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y1 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        x2 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y2 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        xy_coords.append((x1, y1, x2, y2))
                    all_ai_infos["line"].extend(xy_coords)

                elif data_type == 3:
                    # 框
                    # data_count个框, 每个线有x1,y1,x2,y2坐标, x和y各占2字节
                    xy_coords = []
                    for i in range(data_count):
                        x1 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y1 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        x2 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y2 = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        xy_coords.append((x1, y1, x2, y2))
                    all_ai_infos["rect"].extend(xy_coords)

                elif data_type == 4:
                    # 字符数据的排列:
                    # |--------- xy 坐标数组 -------|------ reserve -----|-- 实际的文本数据 --|
                    # |  2 * 2 * data_count Byte   |  data_count Byte  |       不定长      |
                    # 其中坐标数据类型为 uint16, 因此一个坐标使用两个 uint16, 即一个坐标占用 4 字节
                    # xy_coords = np.frombuffer(ai_info_raw[idx:idx + 2 * 2 * data_count],
                    #                        dtype=np.uint16).reshape(-1, 2)
                    xy_coords = []
                    for i in range(data_count):
                        x = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        y = int.from_bytes(
                            info_fp.read(2),
                            byteorder="little",
                            signed=False,
                        )
                        xy_coords.append((x, y))

                    # 丢弃 reserve
                    info_fp.read(data_count)

                    # 取出当前帧的所有字符串
                    all_strs = []
                    for j in range(data_count):
                        tmp = b""
                        while True:
                            x = info_fp.read(1)
                            if x == b"\x00" or len(x) == 0:
                                break
                            else:
                                tmp += x
                        all_strs.append(tmp.decode())
                    for (x, y), text in zip(xy_coords, all_strs):
                        all_ai_infos["string"].append((x, y, text))
                else:
                    pass

                # 接下来丢弃掉后面填充的数据
                info_data_end = info_fp.tell()
                dummy_data_size = data_len - (info_data_end - info_data_begin)
                info_fp.seek(dummy_data_size, io.SEEK_CUR)
        return all_ai_infos
