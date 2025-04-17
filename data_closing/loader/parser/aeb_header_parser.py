from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict
from loguru import logger

from . import frame_types
from .abc_parser import ABCParser
from ..abc_loader import PARSER
from ...core import utils


@dataclass
class AEBCameraExtrinsic:
    cam_h: float
    car_width: float
    left_margin: float
    cam2head_length: float
    pitch_radian: float
    yaw_radian: float

    @staticmethod
    def from_dict(data: dict) -> 'AEBCameraExtrinsic':
        return AEBCameraExtrinsic(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class AEBCanInformation:
    car_speed: float
    steering_wheel_angle: float

    @staticmethod
    def from_dict(data: dict) -> 'AEBCanInformation':
        return AEBCanInformation(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class AEBVanishPoint:
    x: int
    y: int

    @staticmethod
    def from_dict(data: dict) -> 'AEBVanishPoint':
        return AEBVanishPoint(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class AEBRadarPoint:
    id: int
    x: float
    y: float
    vx: float
    vy: float

    @staticmethod
    def from_dict(data: dict) -> 'AEBRadarPoint':
        return AEBRadarPoint(**data)

    def to_dict(self) -> dict:
        return self.__dict__


@PARSER.register_module()
class AebHeaderParser(ABCParser):
    GROUP_ID = 18

    def __init__(
            self,
            radartype=[
                2,
                10],
            start_x=9,
            start_y=90,
            interval_y=24,
            *args,
            **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.radartype = radartype
        self.start_x = start_x
        self.start_y = start_y
        self.interval_y = interval_y

    # TODO: 这里需要根据实际的 aeb 帧头数据进行解析
    def parse(self, raw_header_dict):
        assert "ai_info" in raw_header_dict, "raw_header_dict must contain \"ai_info\" key"
        # 所有的 frames
        frames_dict = raw_header_dict["ai_info"]["frames"]
        # 提取出属于 AEB 的 frames
        aeb_frames = []
        for frame_dict in frames_dict:
            frame = frame_types.Frame.from_dict(frame_dict)
            frame.infos = [info for info in frame.infos if info.group_id == self.GROUP_ID]
            if len(frame.infos) > 0:
                aeb_frames.append(frame)
        # 解析每一帧
        aeb_parsed_frame_dict_list = []
        for aeb_frame in aeb_frames:
            aeb_parsed_frame_dict = self._parse_single_frame(aeb_frame)
            aeb_parsed_frame_dict["frame_id"] = aeb_frame.frame_id
            aeb_parsed_frame_dict["frame_pts"] = aeb_frame.frame_pts
            aeb_parsed_frame_dict["mp4_pts"] = aeb_frame.mp4_pts
            aeb_parsed_frame_dict_list.append(aeb_parsed_frame_dict)
        return {
            utils.camel_to_snake(self.__class__.__name__): aeb_parsed_frame_dict_list
        }

    def _parse_single_frame(self, frame: frame_types.Frame):
        if len(frame.infos) > 1:
            logger.warning(
                f"Frame {frame.frame_id} contains more than one AEB info, only the first one will be parsed")
        mmRadarTpye = -1  # 毫米波雷达类型， 2：为彪雷达，3：大陆408雷达，10：大陆410雷达
        cam_h = 0
        car_width = 0
        left_margin = 0
        cam2head_length = 0
        pitch_radian = 0
        yaw_radian = 0

        car_speed = 80
        steering_wheel_angle = 0

        vanish_point_x = 0
        vanish_point_y = 0
        for text in frame.infos[0].text:
            # RT:10/4/4/10/0/0
            if 'RT:' in text.t and '/' in text.t:
                textList = text.t.split(':')
                tmpList = textList[1].split('/')
                mmRadarTpye = int(tmpList[0])
            elif 'H:' in text.t:
                textList = text.t.split(':')
                cam_h = float(textList[1][:-1])
            elif 'CW:' in text.t:
                textList = text.t.split(':')
                car_width = float(textList[1])
            elif 'LM:' in text.t:
                textList = text.t.split(':')
                left_margin = float(textList[1])
            elif 'HL:' in text.t:
                textList = text.t.split(':')
                cam2head_length = float(textList[1])
            elif 'Pt:' in text.t:
                textList = text.t.split(':')
                tmpList = textList[1].split('/')
                pitch_radian = float(tmpList[0])
            elif 'CYaw:' in text.t:
                textList = text.t.split(':')
                yaw_radian = float(textList[1])
            elif 'KM/H' in text.t:
                textList = text.t.split()
                car_speed = float(textList[0])
            elif "Ge:" in text.t:
                textList = text.t.split(':')
                tmpList = textList[1].split('/')
                steering_wheel_angle = float(tmpList[1])
            elif "LW:" in text.t:
                textList = text.t.split(':')
                tmpList = textList[1].split('/')
                vanish_point_x = int(tmpList[0])
                vanish_point_y = int(tmpList[1])

        aeb_camera_extrinsic = AEBCameraExtrinsic(
            cam_h, car_width, left_margin, cam2head_length, pitch_radian, yaw_radian)
        aeb_can_information = AEBCanInformation(car_speed, steering_wheel_angle)
        aeb_vanish_point = AEBVanishPoint(vanish_point_x, vanish_point_y)

        output: Dict[str, Any] = {
            "aeb_camera_extrinsic": aeb_camera_extrinsic.to_dict(),
            "aeb_can_information": aeb_can_information.to_dict(),
            "aeb_vanish_point": aeb_vanish_point.to_dict(),
        }
        if mmRadarTpye not in self.radartype:
            return output

        radar_points = []
        if mmRadarTpye == 10:
            for text in frame.infos[0].text:
                # id   X   Y   Vx   Vy   XAcc
                # 4 103.2 -8.7 -20.8 0.3 0.0
                # try:
                #     if text.x == self.start_x:
                #         if (text.y - self.start_y) % self.interval_y == 0  and  (text.y - self.start_y) >= 0:
                #             id, x, y, vx, vy, xacc = text.text.split()
                #             output.add(RadarPoint(int(id), float(x), float(y), float(vx), float(vy)))
                # except:
                #     pass
                # R:9 17.3 -8.8 -11.2 -0.5 -0.4 / 100 19 01110 0.1 0.2 0.1
                try:
                    if text.x == self.start_x:
                        if 'R:' in text.t:
                            textList = text.t.split(':')
                            tmpList = textList[1].split('/')
                            id, x, y, vx, vy, xacc = tmpList[0].split()
                            radar_points.append(AEBRadarPoint(
                                int(id),
                                float(x),
                                float(y),
                                float(vx),
                                float(vy)))
                        elif (text.y - self.start_y) % self.interval_y == 0 and (text.y - self.start_y) >= 0:
                            id, x, y, vx, vy, xacc = text.t.split()
                            radar_points.append(AEBRadarPoint(
                                int(id),
                                float(x),
                                float(y),
                                float(vx),
                                float(vy)))
                except BaseException:
                    pass
        elif mmRadarTpye == 2:
            for text in frame.infos[0].text:
                # id  Y  X  Meas Pob Vx Vy Dy
                try:
                    if text.x == self.start_x:
                        if (text.y - self.start_y) % self.interval_y == 0 and (text.y - self.start_y) >= 0:
                            id, y, x, meas, pob, vx, vy, dy = text.t.split()
                            radar_points.append(AEBRadarPoint(
                                int(id),
                                float(x),
                                float(y),
                                float(vx),
                                float(vy)))
                except BaseException:
                    pass
        output["radar_points"] = [radar_point.to_dict() for radar_point in radar_points]
        return output
