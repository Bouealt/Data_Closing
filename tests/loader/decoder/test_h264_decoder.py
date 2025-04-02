from data_closing.loader.decoder.h264_decoder import H264Decoder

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

# 帧头: 共12字节
# @dataclass
# class FrameHeader:

#     channel: int = 0
#     stream_type: str = ""
#     stream_len: int = 0
#     stream_exam: int = 0
#     extend_len: int = 0
#     extend_count: int = 0

#     @classmethod
#     def read_from_fp(cls, fp:io.BufferedReader):

#         header = cls()
#         # 通道号: 1字节
#         header.channel = int.from_bytes(fp.read(1), byteorder="little", signed=False)
#         # 帧类型: 3字节
#         header.stream_type = fp.read(3).decode()
#         # 码流数据长度: 3字节
#         header.stream_len = int.from_bytes(fp.read(3), byteorder="little", signed=False)
#         # 码流校验和: 1字节
#         header.stream_exam = int.from_bytes(fp.read(1), byteorder="little", signed=False)
#         # 扩展数据长度: 3字节
#         header.extend_len = int.from_bytes(fp.read(3), byteorder="little", signed=False)
#         # 扩展数据个数: 1字节
#         header.extend_count = int.from_bytes(fp.read(1), byteorder="little", signed=False)

#         return header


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


# 扩展信息头, 共4字节
# @dataclass
# class ExtendHeader:

#     extend_type: int = 0
#     extend_len: int = 0

#     @classmethod
#     def read_from_fp(cls, fp:io.BufferedReader):

#         header = cls()
#         # 扩展数据类型: 1字节
#         header.extend_type = int.from_bytes(fp.read(1), byteorder="little", signed=False)
#         # 扩展数据长度: 3字节 (包含了本扩展头，所以我减去头的长度)
#         header.extend_len = int.from_bytes(fp.read(3), byteorder="little", signed=False)
#         header.extend_len -= 4

#         return header


class ExtendHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("extend_type", ctypes.c_uint, 8),
        ("extend_len", ctypes.c_uint, 24),
    ]


# 算法叠加头
# @dataclass
# class AIInfoHeader:

#     reserve: bytes = b""
#     pts: int = 0
#     info_len: int = 0

#     @classmethod
#     def read_from_fp(cls, fp:io.BufferedReader):

#         header = cls()
#         # 保留字段: 4字节
#         header.reserve = fp.read(4)
#         # 算法时间戳: 8字节 (可能与当前码流帧的时间戳不相同)
#         header.pts = int.from_bytes(fp.read(8), byteorder="little", signed=False)
#         # 算法叠加信息长度: 4字节
#         header.info_len = int.from_bytes(fp.read(4), byteorder="little", signed=False)

#         return header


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


# 码流位置索引
@dataclass
class StreamFrameIndex:
    I_FRAME: bool = True
    frame_begin: int = 0
    frame_end: int = 0
    stream_begin: int = 0
    pts: int = 0
    rtctime: datetime.datetime = None
    width: int = 0
    height: int = 0
    fps: float = 0
    gps: GPSInfo = None

    @property
    def frame_size(self) -> int:
        return self.frame_end - self.frame_begin

    @property
    def stream_size(self) -> int:
        return self.frame_end - self.stream_begin

    def to_dict(self) -> Dict:
        return dict(
            I_FRAME=bool(self.I_FRAME),
            frame_begin=int(self.frame_begin),
            frame_end=int(self.frame_end),
            stream_begin=int(self.stream_begin),
            pts=int(self.pts),
            width=int(self.width),
            height=int(self.height),
            fps=int(self.fps),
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
        obj.I_FRAME = item["I_FRAME"]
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


class RM264Capture:

    SAVE_INDEX_INFO = True
    SHOW_LOAD_PROGRESS = False

    def __init__(self, filename: str):
        assert osp.isfile(filename), f"No such file: {filename}"
        if filename.endswith(".264"):
            self.__video_enc = "h264"
        elif filename.endswith(".265"):
            self.__video_enc = "hevc"
        else:
            raise ValueError("Unsupported videl format: ", osp.basename(filename))
        self.__filename = filename
        # 各通道的视频流信息
        self.__stream_infos: Dict[int, List[StreamFrameIndex]] = defaultdict(list)
        # 各通道的算法叠加信息
        self.__ai_infos: Dict[int, List[AIFrameData]] = defaultdict(list)
        # 解析视频
        self.__analyze_video()
        assert (
            len(self.__stream_infos.keys()) > 0
        ), f"No any data found in video file: {filename}"
        # 准确解码器
        self.__decoder_map: Dict[int, List] = {}
        for channel in self.__stream_infos.keys():
            self.__decoder_map[channel] = {
                "engine": av.CodecContext.create(self.__video_enc, "r"),  # 解码器
                "cur_fid": 0,  # 当前待解码帧
            }
        # 文件指针
        self.__read_fp = open(self.__filename, "rb")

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

    def __save_index_infos(self, filepath: str):

        outdir = osp.dirname(osp.abspath(filepath))
        os.makedirs(outdir, exist_ok=True)

        results = {"index": {}, "ai": {}}

        # 保存帧索引
        for channel in self.__stream_infos.keys():
            results["index"][channel] = []
            for fid, finfo in enumerate(self.__stream_infos[channel]):
                results["index"][channel].append(finfo.to_dict())

        # 保存AI索引
        for channel in self.__ai_infos.keys():
            results["ai"][channel] = []
            for aid, ainfo in enumerate(self.__ai_infos[channel]):
                results["ai"][channel].append(ainfo.to_dict())

        with open(filepath, "w", encoding="utf-8") as fw:
            json.dump(results, fw, ensure_ascii=False)

    def __load_index_infos(self, filepath: str):

        assert osp.isfile(filepath)

        with open(filepath, "r", encoding="utf-8") as fr:
            contents = json.load(fr)

        self.__stream_infos.clear()
        self.__ai_infos.clear()

        for channel in contents["index"].keys():
            self.__stream_infos[channel] = []
            for info in contents["index"][channel]:
                obj = StreamFrameIndex.from_dict(info)
                self.__stream_infos[channel].append(obj)

        for channel in contents["ai"].keys():
            self.__ai_infos[channel] = []
            for info in contents["ai"][channel]:
                obj = AIFrameData.from_dict(info)
                self.__ai_infos[channel].append(obj)

    def __analyze_video(self):

        # 尝试查找同名缓存
        index_file = self.__filename + ".index"

        need_analyze = True
        if osp.isfile(index_file):
            # 直接加载已经存在的index文件
            try:
                self.__load_index_infos(index_file)
            except Exception as e:
                print("读取索引文件失败, 重新解析")
                self.__stream_infos.clear()
                self.__ai_infos.clear()
            else:
                print("读取索引文件成功")
                need_analyze = False

        if need_analyze:

            file_size_B = osp.getsize(self.__filename)
            file_size_K = file_size_B / 1024
            file_size_M = file_size_K / 1024
            file_size_G = file_size_M / 1024
            if self.SHOW_LOAD_PROGRESS:
                print(
                    f"开始分析264视频, 总尺寸: {file_size_B}B, {file_size_K:.2f}K, {file_size_M:.2f}M, {file_size_G:.2f}G"
                )

            #
            with open(self.__filename, "rb") as fp:

                while True:

                    # 移动指针到下一个帧头位置
                    flag, _ = self.__move_to_frame_head(fp)
                    if not flag:
                        break

                    # 获取帧开始
                    frame_head_offset = fp.tell()
                    analyzing_parsent = frame_head_offset / file_size_B * 100

                    # if analyzing_parsent - last_print_persent
                    if self.SHOW_LOAD_PROGRESS:
                        print(
                            f"已分析 {frame_head_offset}, {analyzing_parsent:.2f}%    ",
                            end="\r",
                        )

                    # 读取针头, 12字节
                    frame_header = FrameHeader.from_buffer(
                        bytearray(fp.read(ctypes.sizeof(FrameHeader)))
                    )
                    # frame_header = FrameHeader.read_from_fp(fp)
                    # print(hex(frame_header.stream_type))
                    # exit(0)

                    # 读取扩展数据
                    extend_data = fp.read(frame_header.extend_len)

                    # 获取码流数据位置
                    stream_data_offset = fp.tell()

                    # 读取码流数据
                    stream_data = fp.read(frame_header.stream_len)
                    if len(stream_data) != frame_header.stream_len:  # 到达尾部
                        break

                    # 获取帧尾位置
                    frame_end_offset = fp.tell()

                    ### 解析叠加信息
                    all_ai_infos = defaultdict(list)
                    ai_pts: int = None
                    frame_pts: int = None
                    width = 0
                    height = 0
                    fps = 0
                    rtc_time = None
                    frame_gps = None

                    with io.BytesIO(extend_data) as extend_fp:

                        for _ in range(frame_header.extend_count):

                            # 扩展头
                            extent_header = ExtendHeader.from_buffer(
                                bytearray(extend_fp.read(ctypes.sizeof(ExtendHeader)))
                            )
                            extent_header.extend_len -= 4

                            # extent_header = ExtendHeader.read_from_fp(extend_fp)
                            # print(extent_header)
                            extend_data_begin = extend_fp.tell()

                            # print(extent_header.extend_type)

                            if extent_header.extend_type == 1:

                                vinfo = VideoInfo.from_buffer(
                                    bytearray(extend_fp.read(ctypes.sizeof(VideoInfo)))
                                )
                                width = vinfo.width
                                height = vinfo.height
                                fps = vinfo.fps
                                # print(width, height, fps)

                            # 2 为真实世界时间
                            elif extent_header.extend_type == 2:

                                rtc_time = RTCTime.from_buffer(
                                    bytearray(extend_fp.read(ctypes.sizeof(RTCTime)))
                                )

                            # 3 为帧pts时间戳
                            elif extent_header.extend_type == 3:

                                frame_pts = int.from_bytes(
                                    extend_fp.read(extent_header.extend_len),
                                    byteorder="little",
                                    signed=False,
                                )
                                # print("frame_pts: ", frame_pts)

                            # 11 为GPS信息
                            elif extent_header.extend_type == 11:

                                frame_gps = GPS.from_buffer(
                                    bytearray(extend_fp.read(ctypes.sizeof(GPS)))
                                )
                                # print("frame_gps: ", frame_gps.latitude_degree, frame_gps.latitude_cent, frame_gps.latitude_seond)
                                # print("frame_gps: ", frame_gps.longitude_degree, frame_gps.longitude_cent, frame_gps.longitude_seond)
                                # exit(0)

                            elif extent_header.extend_type == 13:

                                info_header = AIInfoHeader.from_buffer(
                                    bytearray(
                                        extend_fp.read(ctypes.sizeof(AIInfoHeader))
                                    )
                                )

                                # info_header = AIInfoHeader.read_from_fp(extend_fp)

                                ai_pts = info_header.pts

                                # 一次性取出所有数据
                                with io.BytesIO(
                                    extend_fp.read(info_header.info_len)
                                ) as info_fp:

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
                                                all_ai_infos["points"].extend(xy_coords)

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
                                                all_ai_infos["lines"].extend(xy_coords)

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
                                                all_ai_infos["rects"].extend(xy_coords)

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

                                                # 只提取 x 坐标等于一个固定值的字符串
                                                for (x, y), text in zip(
                                                    xy_coords, all_strs
                                                ):
                                                    all_ai_infos["strings"].append(
                                                        (x, y, text)
                                                    )

                                            else:
                                                pass

                                            # 接下来丢弃掉后面填充的数据
                                            info_data_end = info_fp.tell()
                                            dummy_data_size = data_len - (
                                                info_data_end - info_data_begin
                                            )
                                            info_fp.seek(dummy_data_size, io.SEEK_CUR)

                            else:

                                # 其他信息丢弃
                                extend_fp.read(extent_header.extend_len)

                            # 丢弃尾部的垃圾数据
                            extend_data_end = extend_fp.tell()
                            dummy_extent_size = extent_header.extend_len - (
                                extend_data_end - extend_data_begin
                            )
                            if dummy_extent_size > 0:
                                extend_fp.seek(dummy_extent_size, io.SEEK_CUR)

                    # 保存码流数据
                    stream_type = hex(frame_header.stream_type)
                    # print(stream_type, stream_type == "0x636432", stream_type == "0x636433")
                    # print(stream_type, type(stream_type))

                    if stream_type == "0x636432" or stream_type == "0x636433":
                        # 0x636432: cd2, 代表I帧
                        # 0x636433: cd3, 代表P帧
                        # 最开始的P帧不要
                        if len(self.__stream_infos[frame_header.channel]) > 0 or (
                            stream_type == "0x636432"
                        ):
                            # 计算时间戳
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
                                    second=rtc_time.second,
                                )

                            else:
                                rtctime = None
                            # GPS
                            if frame_gps is not None:
                                gps = GPSInfo(
                                    lng=frame_gps.longitude_degree,
                                    lat=frame_gps.latitude_degree,
                                )
                            else:
                                gps = None

                            self.__stream_infos[frame_header.channel].append(
                                StreamFrameIndex(
                                    pts=frame_pts,
                                    rtctime=rtctime,
                                    frame_begin=frame_head_offset,
                                    stream_begin=stream_data_offset,
                                    frame_end=frame_end_offset,
                                    I_FRAME=(stream_type == "0x636432"),
                                    width=width,
                                    height=height,
                                    fps=fps,
                                    gps=gps,
                                )
                            )

                    # 保存AI数据
                    if len(all_ai_infos) > 0:
                        self.__ai_infos[frame_header.channel].append(
                            AIFrameData(
                                pts=ai_pts,
                                data=all_ai_infos,
                            )
                        )

            if self.SHOW_LOAD_PROGRESS:
                print()

            # 对RTC时间戳进行修正和插值
            for channel in self.__stream_infos.keys():

                channel_stream_infos = self.__stream_infos[channel]

                # 找到时间切换了的帧
                time_changed_fids: List[int] = []
                for i in range(len(channel_stream_infos)):
                    if channel_stream_infos[i].rtctime is not None:
                        if (len(time_changed_fids) == 0) or (
                            channel_stream_infos[i].rtctime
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
                            channel_stream_infos[j].rtctime = (
                                end_time
                                + datetime.timedelta(milliseconds=delta_milisecond)
                            )

            # 保存索引信息
            if self.SAVE_INDEX_INFO:
                print("保存索引文件...")
                self.__save_index_infos(index_file)
            # print(f"Save file: {index_file}")

    def save_stream_infos(self, filepath: str):

        outdir = osp.dirname(osp.abspath(filepath))
        os.makedirs(outdir, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as fw:
            for channel in self.__stream_infos.keys():

                fw.write(f"[channel={channel}]\n")

                for fid, finfo in enumerate(self.__stream_infos[channel]):
                    formated_finfo = []

                    formated_finfo.append(f"fid={fid}")
                    formated_finfo.append(f"pts={finfo.pts}")
                    if finfo.I_FRAME:
                        formated_finfo.append(f"type=I")
                    else:
                        formated_finfo.append(f"type=P")
                    formated_finfo.append(f"frame_begin={finfo.frame_begin}")
                    formated_finfo.append(f"stream_begin={finfo.stream_begin}")
                    formated_finfo.append(f"frame_size={finfo.frame_size}")
                    formated_finfo.append(f"stream_size={finfo.stream_size}")
                    formated_finfo.append(
                        f"frame_end={finfo.frame_begin+finfo.frame_size}"
                    )
                    formated_finfo.append(f"width={finfo.width}")
                    formated_finfo.append(f"height={finfo.height}")
                    formated_finfo.append(f"fps={finfo.fps}")

                    fw.write(" " + ",".join(formated_finfo) + "\n")

    def save_ai_info(self, filepath: str):

        outdir = osp.dirname(osp.abspath(filepath))
        os.makedirs(outdir, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as fw:

            for channel in self.__ai_infos.keys():

                fw.write(f"[channel={channel}]\n")

                for aid, ainfo in enumerate(self.__ai_infos[channel]):

                    fw.write(f"\n")
                    fw.write(f" aid={aid}\n")
                    fw.write(f" pts={ainfo.pts}\n")
                    if "points" in ainfo.data.keys():
                        points = [f"({x},{y})" for x, y in ainfo.data["points"]]
                        fw.write(f" points={','.join(points)}\n")
                    if "lines" in ainfo.data.keys():
                        lines = [
                            f"({x1},{y1},{x2},{y2})"
                            for x1, y1, x2, y2 in ainfo.data["lines"]
                        ]
                        fw.write(f" lines={','.join(lines)}\n")
                    if "rects" in ainfo.data.keys():
                        rects = [
                            f"({x1},{y1},{x2},{y2})"
                            for x1, y1, x2, y2 in ainfo.data["rects"]
                        ]
                        fw.write(f" rects={','.join(rects)}\n")
                    if "strings" in ainfo.data.keys():
                        for x, y, text in ainfo.data["strings"]:
                            fw.write(f" string=({x},{y},{text})\n")

    @property
    def channels(self) -> List[int]:
        return list(self.__stream_infos.keys())

    def frames(self, channel: int = None) -> Union[int, None]:

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        return len(self.__stream_infos[channel])

    def fps(self, channel: int = None) -> Union[float, None]:

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        frame_infos = self.__stream_infos[channel]

        return frame_infos[0].fps

    def width(self, channel: int = None) -> Union[float, None]:

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        frame_infos = self.__stream_infos[channel]

        return frame_infos[0].width

    def height(self, channel: int = None) -> Union[float, None]:

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        frame_infos = self.__stream_infos[channel]

        return frame_infos[0].height

    def extract_fragment(
        self, begin: int, end: int, outdir: str, channel: int = None
    ) -> str:

        # assert filepath.endswith(".264")
        # filepath = self.__filename

        assert len(self.__stream_infos) > 0
        if channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        # outdir = osp.dirname(osp.abspath(filepath))
        os.makedirs(outdir, exist_ok=True)

        # 找到开始帧之前最小的关键帧
        new_begin = begin
        for fid in range(begin, -1, -1):
            frame_info = self.__stream_infos[channel][fid]
            new_begin = fid
            if frame_info.I_FRAME:
                break
        filename, suffix = osp.basename(self.__filename).rsplit(".", maxsplit=1)
        outfilepath = osp.join(
            outdir, f"{filename}-s{new_begin:07d}-e{end:07d}.{suffix}"
        )

        if not osp.isfile(outfilepath):
            # fr.seek(frame_datas[begin_frame].frame_pos[0], io.SEEK_SET) # 帧数据可能不连续, 所以每帧都seek一下
            # print("Total Start: ", frame_datas[begin_frame].frame_pos[0])
            # 写入新文件
            with open(self.__filename, "rb") as fr, open(outfilepath, "wb") as fw:
                for finfo in self.__stream_infos[channel][new_begin:end]:
                    fr.seek(finfo.frame_begin, io.SEEK_SET)
                    fw.write(fr.read(finfo.frame_size))

        return {"begin": new_begin, "end": end, "filepath": outfilepath}

    def set_pos(self, idx: int, channel: int = None) -> Union[int, None]:

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        # idx向前查找,找到最近的那一个I帧
        new_idx = idx
        for fid in range(idx, -1, -1):
            frame_info = self.__stream_infos[channel][fid]
            new_idx = fid
            if frame_info.I_FRAME:
                break

        # 重置解码器和缓存
        self.__decoder_map[channel]["engine"] = av.CodecContext.create(
            self.__video_enc, "r"
        )
        # self.__decoder_map[channel]["buffer"] = []
        self.__decoder_map[channel]["cur_fid"] = new_idx

        # 然后丢弃前几帧
        shift = max(0, idx - new_idx - 1)
        for i in range(shift):
            self.read(channel=channel)

    def read(self, channel: int = None) -> Tuple[bool, np.ndarray]:
        """
        ret: True读取成功, False读取失败(到达文件末尾)
        image: ndarray解码成功, None解码失败
        """
        if len(self.__stream_infos) == 0:
            assert channel is None
            return (False, None)

        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        fid = self.__decoder_map[channel]["cur_fid"]
        if fid == len(self.__stream_infos[channel]):
            return (False, None)

        finfo: StreamFrameIndex = self.__stream_infos[channel][fid]

        # seek 操作可能比较耗时
        cur = self.__read_fp.tell()
        shift = finfo.stream_begin - cur
        self.__read_fp.seek(shift, io.SEEK_CUR)
        # self.__read_fp.seek(finfo.stream_begin, io.SEEK_SET)
        raw_data = self.__read_fp.read(finfo.stream_size)  # 取出原始数据

        # 解码
        packets = self.__decoder_map[channel]["engine"].parse(raw_data)

        if len(packets) == 0:
            image = None
        else:
            avframes = self.__decoder_map[channel]["engine"].decode(packets[0])
            if len(avframes) == 0:
                image = None
            else:
                image = avframes[0].to_ndarray(format="bgr24")  # BGR
                image = image.astype("uint8")

        # 帧ID向后移动
        self.__decoder_map[channel]["cur_fid"] += 1

        return (True, image)

    def release(self):
        self.__read_fp.close()

    def index_infos(self, channel: int = None):

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        return self.__stream_infos[channel]

    def ai_infos(self, channel: int = None):

        if len(self.__stream_infos) == 0:
            assert channel is None
            return None
        elif channel is None:
            channel = self.channels[0]
        else:
            assert channel in self.__stream_infos.keys()

        return self.__ai_infos[channel]

    @property
    def file(self):
        return self.__filename


def test_basic_h264_decoder():
    file = "/workspaces/data_closing/data/demo/yueBCC2570_101000560942_30165_20250224180326_4_c84a9129e816823abfa0aad397cbce4b.264"
    RM264Capture.SHOW_LOAD_PROGRESS = True
    a = RM264Capture(file)


test_basic_h264_decoder()
