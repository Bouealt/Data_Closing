import json
import os
import tempfile
import re

from typing import List
from loguru import logger
from ..abc_loader import DECODER
from ...core.utils.shell import ShellCommandWrapper


@DECODER.register_module()
class ExtractToolWrapper:
    """
    解析出来的原始数据结构如下：
    | 字段路径                                      | 类型             | 必需 | 说明                             |
    |-----------------------------------------------|------------------|------|----------------------------------|
    | version                                       | string           | 是   | 数据结构版本                     |
    | ai_info                                       | object           | 是   | 储存视频分析相关信息             |
    | ai_info.video_id                              | integer          | 是   | 视频 ID                          |
    | ai_info.video_fmt                             | string           | 是   | 视频编码格式（如 h264）          |
    | ai_info.video_name                            | string           | 是   | 视频路径/文件名                  |
    | ai_info.width                                 | integer          | 是   | 视频帧宽度（像素）               |
    | ai_info.height                                | integer          | 是   | 视频帧高度（像素）               |
    | ai_info.video_frame_num                       | integer          | 是   | 总帧数                           |
    | ai_info.invalid_frame_num                     | integer          | 是   | 无效帧数                         |
    | ai_info.info_frame_num                        | integer          | 是   | 有 AI 信息的帧数量               |
    | ai_info.frames                                | array<object>    | 是   | 所有帧的 AI 信息数组             |
    | ai_info.frames[].frame_id                     | integer          | 是   | 帧编号                          |
    | ai_info.frames[].frame_pts                    | integer          | 是   | 帧的 PTS 值（时间戳）           |
    | ai_info.frames[].mp4_pts                      | integer          | 否   | 与 MP4 对应的 PTS（备用）       |
    | ai_info.frames[].infos                        | array<object>    | 是   | 当前帧的多个 AI 信息项          |
    | ai_info.frames[].infos[].dst_width            | integer          | 是   | 目标图像宽度（用于渲染）       |
    | ai_info.frames[].infos[].dst_height           | integer          | 是   | 目标图像高度                    |
    | ai_info.frames[].infos[].group_id             | integer          | 是   | 所属算法组编号                  |
    | ai_info.frames[].infos[].line                 | array<object>    | 否   | 线段绘制信息                    |
    | ai_info.frames[].infos[].line[].c             | integer          | 是   | 颜色（RGB整型？）                 |
    | ai_info.frames[].infos[].line[].x1            | integer          | 是   | 起点 X 坐标                     |
    | ai_info.frames[].infos[].line[].y1            | integer          | 是   | 起点 Y 坐标                     |
    | ai_info.frames[].infos[].line[].x2            | integer          | 是   | 终点 X 坐标                     |
    | ai_info.frames[].infos[].line[].y2            | integer          | 是   | 终点 Y 坐标                     |
    | ai_info.frames[].infos[].point                | array<object>    | 否   | 点信息（如标注位置）            |
    | ai_info.frames[].infos[].point[].c            | integer          | 是   | 点颜色                          |
    | ai_info.frames[].infos[].point[].x            | integer          | 是   | 点 X 坐标                       |
    | ai_info.frames[].infos[].point[].y            | integer          | 是   | 点 Y 坐标                       |
    | ai_info.frames[].infos[].rect                 | array<object>    | 否   | 矩形框信息（如检测框）          |
    | ai_info.frames[].infos[].rect[].c             | integer          | 是   | 矩形颜色                        |
    | ai_info.frames[].infos[].rect[].x             | integer          | 是   | 左上角 X 坐标                   |
    | ai_info.frames[].infos[].rect[].y             | integer          | 是   | 左上角 Y 坐标                   |
    | ai_info.frames[].infos[].rect[].w             | integer          | 是   | 宽度                            |
    | ai_info.frames[].infos[].rect[].h             | integer          | 是   | 高度                            |
    | ai_info.frames[].infos[].text                 | array<object>    | 否   | 文本信息（如标签、速度）        |
    | ai_info.frames[].infos[].text[].t             | string           | 是   | 文本内容                        |
    | ai_info.frames[].infos[].text[].x             | integer          | 是   | 文本 X 坐标                     |
    | ai_info.frames[].infos[].text[].y             | integer          | 是   | 文本 Y 坐标                     |
    """

    EXTRACTTOOL_NAME = "ExtractTool_20240724"

    def __init__(
            self,
            needMp4=True,
            needGroups=[],
            needCan=True,
            needAll=True,
            aseKey="",
            tmp_root=None) -> None:
        self.needMp4 = needMp4
        self.needGroups: List[int] = needGroups
        self.needCan = needCan
        self.needAll = needAll
        self.aseKey = aseKey
        self.tmp_root: str = tmp_root if tmp_root else tempfile.gettempdir()
        current_dir = os.path.abspath(os.path.dirname(__file__))
        run_file = os.path.join(
            current_dir,
            "..",
            "bin",
            self.__class__.EXTRACTTOOL_NAME,
            "run.sh")
        logger.trace(f"ExtractToolWrapper: {run_file}")
        self.extract_tool_wrapper = ShellCommandWrapper(run_file)

    def decode(self, input_h264_path: str, out_mp4_path: str, out_json_path: str):
        fname = os.path.splitext(os.path.basename(out_mp4_path))[0]
        tmp_dir = os.path.join(self.tmp_root, fname)
        os.makedirs(tmp_dir, exist_ok=True)

        # ExtractTool 需要的输入文件
        input_json_path = os.path.join(tmp_dir, "input.json")
        with open(input_json_path, "w") as f:
            input_config = {
                "needMp4": self.needMp4,
                "needGroups": self.needGroups,
                "needCan": self.needCan,
                "needAll": self.needAll,
                "mp4Path": out_mp4_path,
                "infoPath": out_json_path,
                "encryptInfo": {
                    "sn": "12345",
                    "encryptType": "AES",
                    "aesParam": {
                        "aesType": 256,
                        "aesKey": self.aseKey,
                    }
                }
            }
            logger.trace(
                f"input_h264_path={input_h264_path}, out_mp4_path={out_mp4_path}, out_json_path={out_json_path}, input_config={input_config}")
            json.dump(input_config, f, indent=4, ensure_ascii=False)
        is_success, result, stdout, stderr = self.extract_tool_wrapper.run_safe(
            args=[input_h264_path, input_json_path],
        )
        ret_status = True if (match := re.findall(r".*ret = (\d+).*", stdout)
                              ) and len(match) == 1 and match[0] == "1" else False
        is_success = is_success and ret_status
        return (out_mp4_path, out_json_path) if is_success else None
