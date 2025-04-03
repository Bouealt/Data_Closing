import datetime
import io
import os

import av
import cv2
import numpy as np
import itertools
import tqdm
import ctypes
from collections import namedtuple, defaultdict
from typing import BinaryIO, List, Optional

from . import header_types as headers


class H264Decoder:
    def __init__(self, file: str):
        self._file = file
        self._meta_info = []

        self._stream_info = defaultdict(list)
        self._ai_info = defaultdict(list)

        self._analyze()
        self._channel_pairs = {
            c: align_single_channel_info(
                self._stream_info[c],
                self._ai_info[c]) for c in self._stream_info}

    def _analyze(self):
        with open(self._file, "rb") as fp:
            while True:
                # 移动指针到下一个帧头位置
                flag, _ = self._move_to_frame_head(fp)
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
                fp.seek(frame_header.stream_len, os.SEEK_CUR)
                frame_end_offset = fp.tell()
                frame_pts: Optional[int] = None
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
                            ai_pts: int = info_header.pts
                            # 一次性取出所有数据
                            with io.BytesIO(
                                extend_fp.read(info_header.info_len)
                            ) as info_fp:
                                ai_meta_header, all_ai_infos = self._parse_ai_header(info_fp)
                                self._ai_info[frame_header.channel].append(headers.AIFrameIndex(
                                    pts=ai_pts, group_id=ai_meta_header.group_id, width=ai_meta_header.width, height=ai_meta_header.height, data=all_ai_infos))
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

                stream_type: str = hex(frame_header.stream_type)
                if stream_type == "0x636432" or stream_type == "0x636433":
                    # 0x636432: cd2, 代表I帧
                    # 0x636433: cd3, 代表P帧
                    # 最开始的P帧不要
                    if (
                        len(self._stream_info[frame_header.channel]) > 0
                        or stream_type == "0x636432"
                    ):
                        if rtc_time is not None:
                            if 0 < rtc_time.year < 100:
                                year = 2000 + rtc_time.year
                            else:
                                year = rtc_time.year
                            rtctime = datetime.datetime(
                                year=year,
                                month=rtc_time.month,
                                day=rtc_time.day,
                                hour=rtc_time.hour,
                                minute=rtc_time.minute,
                                second=rtc_time.second
                            )
                        else:
                            rtctime = None
                        if frame_gps is not None:
                            gps = headers.GPSInfo(
                                lng=frame_gps.longitude_degree,
                                lat=frame_gps.latitude_degree,
                            )
                        else:
                            gps = None
                        self._stream_info[frame_header.channel].append(
                            headers.FrameIndex(
                                is_i_frame=(stream_type == "0x636432"),
                                frame_begin=frame_head_offset,
                                frame_end=frame_end_offset,
                                stream_begin=stream_data_offset,
                                pts=frame_pts,
                                rtctime=rtctime,
                                width=width,
                                height=height,
                                fps=fps,
                                gps=gps,
                            )
                        )

        # 对RTC时间戳进行修正和插值
        for channel in self._stream_info:
            channel_stream_infos = self._stream_info[channel]
            # 找到时间切换了的帧
            time_changed_fids: List[int] = []
            for i in range(len(channel_stream_infos)):
                if channel_stream_infos[i].rtctime is not None:
                    if (
                        len(time_changed_fids) == 0
                        or channel_stream_infos[i].rtctime
                        != channel_stream_infos[time_changed_fids[-1]].rtctime
                    ):
                        time_changed_fids.append(i)
            # 理论上第一个位置肯定是0
            if time_changed_fids[0] == 0:
                time_changed_fids[0] = -1
            else:
                time_changed_fids.insert(0, -1)
            # 插值
            for i in range(1, len(time_changed_fids)):

                start_fid = time_changed_fids[i - 1] + 1
                end_fid = time_changed_fids[i]
                end_time = channel_stream_infos[end_fid].rtctime
                span = int(1000 / channel_stream_infos[end_fid].fps)

                for j in range(start_fid, end_fid):
                    delta_milisecond = int((end_fid - j) * span)  # 毫秒
                    channel_stream_infos[j].rtctime = end_time - datetime.timedelta(
                        milliseconds=delta_milisecond
                    )

                if i == len(time_changed_fids) - 1:
                    for j in range(end_fid + 1, len(channel_stream_infos)):
                        delta_milisecond = int((j - end_fid) * span)  # 毫秒
                        channel_stream_infos[j].rtctime = end_time + datetime.timedelta(
                            milliseconds=delta_milisecond
                        )

    def _move_to_frame_head(self, fr: io.BufferedReader):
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

    def _parse_ai_header(self, info_fp: io.BytesIO):
        all_ai_infos = defaultdict(list)
        # 前21个字节不重要，直接丢弃
        ai_meta_header = headers.AIInfoMetaHeader()
        info_fp.readinto(ai_meta_header)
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
        return ai_meta_header, all_ai_infos


def align_single_channel_info(
    streams: List[headers.FrameIndex],
    infos: List[headers.AIFrameIndex],
    use_signal: bool = False,
):
    """
    将某通道的算法叠加和AI帧信息校准
    """
    assert isinstance(streams, list)
    assert isinstance(infos, list)

    # 全局Flag
    flags: List[int] = [-1 for _ in range(len(streams))]

    start_fid: int = 0
    for aid, info in enumerate(infos):
        # 如果这个ai帧小于视频帧或大于视频帧
        if info.pts < streams[0].pts or info.pts > streams[-1].pts:  # type: ignore
            continue
         # 找到离它最近的视频帧
        for idx in range(start_fid, len(flags)):
            if info.pts == streams[idx].pts:
                flags[idx] = aid
                start_fid = idx + 1
                break
            else:
                if info.pts > streams[idx].pts:  # type: ignore 如果AI帧还在视频帧之后
                    continue
                else:
                    left_dis = info.pts - streams[idx - 1].pts  # type: ignore
                    right_dis = streams[idx].pts - info.pts  # type: ignore
                    if left_dis < right_dis:
                        flags[idx - 1] = aid
                        start_fid = idx
                    else:
                        flags[idx] = aid
                        start_fid = idx + 1
                    break
    results = []
    for fid, aid in enumerate(flags):
        results.append((fid, aid))

    return results
