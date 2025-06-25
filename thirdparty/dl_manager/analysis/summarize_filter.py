"""filter data sample
{
    'pedestrian_crossing_filter': {'have_pedestrian_crossing': False}, 
    'zebra_crossing_filter': {'zebra_crossing_scene': False}, 
    'pedestrian_density_filter': {'is_dense_scenario': False}, 
    'abnormal_scene_filter': {'have_abnormal_scene': False}, 
    'classify_scene_filter': {
        'street': 'city', 
        'day_night': 'night', 
        'weather_results': {'fog': 'False', 'rain': 'False', 'strongL': 'False', 'wet': 'False', 'snow': 'False'}, 
        'continuous_conditions': {'ramp': 'False', 'tunnel': 'False', 'station': 'False', 'rightT': 'False'}
    }, 
    'vlm_scene_filter': {
        'street': 'city road', 
        'time_of_day': 'night', 
        'weather': 'cloudy', 
        'lighting': 'low light', 
        'toll_booth': 'False', 
        'tunnel': 'False', 
        'bus_stop': 'False', 
        'construction_zone': 'False', 
        'overloaded_tricycle': 'False', 
        'construction_vehicle': 'False', 
        'blurred_video': 'False'
    }, 
    'turn_left_filter': {'have_car_turns_crossing': False}, 
    'error_match_filter': {'have_error_match': False}, 
    'cutin_cutout_filter': {'have_cutin_cutout': True}
}
"""

import sys
sys.path.append('/liuzhuo/reps/data_closing')
from collections import defaultdict, Counter, OrderedDict
from data_closing.utils.common_io_utils import get_file_list, load_json_cached
from loguru import logger
from tqdm import tqdm
import ast
import os
import shutil
from pathlib import Path
import copy

# 路径设置
# FILTER_PATH = "/defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250223-20250224"
# FILTER_PATH = "/defaultShare/data_closing/videos/dl_aebs/taix_aeb"
FILTER_PATH='/defaultShare/data_closing/videos/dl_aebs/taix_aeb/shenzheng_20250323-20250324'
# FILTER_PATH = "/defaultShare/data_closing/scenes/AITestPlatformData/ADAS/8mm-guo/FCW_output"
REQ_FILTER_KEYS = ["filters"]


# 优化后的 FILTER_NAMES_DOCS 结构, 按照实现顺序排列，最早实现最在底部
FILTER_NAMES_DOCS = OrderedDict({
    #####################第一批实现################################
    "pedestrian_crossing_filter.have_pedestrian_crossing": { # 行人/骑行者横穿
        "zh_name": "行人/骑行者横穿",
        "values": {
            "True": "行人/骑行者横穿",
            "False": "非行人/骑行者横穿景"
        },
        "support_day": "2025.04.20",
        "accuracy": 92.0, # 72/92.0%(2025.4.24)
        "note": "4例是由于车子自身转弯，而人未动，车子拍摄视角发生变化导致不是横穿场景。"
    },
    "zebra_crossing_filter.have_zebra_crossing": { # 斑马线场景
        "zh_name": "斑马线场景",
        "values": {
            "True": "斑马线场景",
            "False": "非斑马线场景"
        },
        "support_day": "2025.05.06",
        "accuracy": 75.0, # 72~78.5%(2025.5.6)
        "note": "失败案例分析：斑马线误检,大模型的检测效果会明显改善。"
    },
    "pedestrian_density_filter.have_pedestrian_density": { # 行人密集场景
        "zh_name": "行人密集场景",
        "values": {
            "True": "行人密集",
            "False": "正常"
        },
        "support_day": "2025.04.30",
        "accuracy": 99.0, # 基本符合当前筛选规则要求(2025.5.6)
        "note": "（1）有效场景分布：主要集中在公交站台、斑马线等红绿灯（最多）、客运站/地铁站/火车站/机场等出口位置、城中村、学校门口、商场门口等人员聚集地方。\n（2）失败案例分析：拍摄区域较大，检测到的"
    },


    #####################第二批实现################################
    # CNN分类器，吴俊提供
    "scene_cls_filter.have_scene_cls": { # 特殊场景
        "zh_name": "CNN识别：连续场景",
        "values": {
            "have_ramp": "匝道",
            "have_tunnel": "隧道",
            "have_bus_station": "公交站",
            "have_right_turn": "右转专用道",

        },
        "support_day": "2025.05.30",
        "accuracy": {
            "ramp": -1.0,
            "tunnel": 55.6,
            "station": -1.0,
            "rightT": -1.0
        },
        "note": ""
    },
    "classify_scene_filter.day_night.video_period": { # 时段
        "zh_name": "CNN识别：时段",
        "values": {
            "night": "夜晚",
            "day": "白天"
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "night": 99.2, #  251/99.2%
            "day": 99.6, # 744/99.6%
        },
        "note": ""
    },
    "classify_scene_filter.have_scene_cls.video_location": { # 街道类型
        "zh_name": "CNN识别：道路类型",
        "values": {
            "city": "城市道路",
            "highway": "高速道路",
            "country": "乡村道路",
            "gas": "加油站",
            "parking": "停车场",
            "underground_parking": "地下停车场"
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "city": -1.0,
            "highway": 56.4,
            "country": -1.0,
            "gas": -1.0,
            "parking": -1.0,
            "underground_parking": -1.0
        },
        "note": ""
    },

    "classify_scene_filter.have_scene_cls": { # 天气
        "zh_name": "CNN识别：天气",
        "values": {
            "have_foggy": "大雾",
            "have_rainy": "下雨",
            "have_strong_light": "强光",
            "have_wet_road": "湿地",
            "have_snowy": "雪地"
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "fog": -1.0,
            "rain": 17.2,
            "strongL": -1.0,
            "wet": -1.0,
            "snow": -1.0
        },
        "note": ""
    },

    "coming_vehicle_turn_filter.have_coming_vehicle_turn": { # 对向车转弯/掉头
        "zh_name": "对向车转弯/掉头",
        "values": {
            "True": "对向车转弯/掉头",
            "False": "无对向车转弯/掉头"
        },
        "support_day": "2025.05.30",
        "accuracy": 99.0, # 5/100%,
        "note": ""
    },

    # VLM识别，QWenVL2.5
    "vlm_scene_filter.have_scene_vlm.have_construction_vehicle": { # 异形车.工程车辆
        "zh_name": "VLM识别：异形车.工程车辆",
        "values": {
            "True": "有异形车.工程车辆",
            "False": "无异形车.工程车辆"
        },
        "support_day": "2025.05.30",
        "accuracy": 71.0, # 73/71%,
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.have_tollbooth": { # 收费站
        "zh_name": "VLM识别：收费站",
        "values": {
            "True": "收费站",
            "False": "不是收费站"
        },
        "support_day": "2025.05.30",
        "accuracy": 10.0, # 3/10%,
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.have_video_anomaly": { # 镜头遮挡或模糊
        "zh_name": "VLM识别：画面异常",
        "values": {
            "True": "异常",
            "False": "清晰"
        },
        "support_day": "2025.05.30",
        "accuracy": 99.0, # 5/100%
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.have_tunnel": { # 隧道
        "zh_name": "VLM识别：隧道",
        "values": {
            "True": "隧道",
            "False": "不是隧道"
        },
        "support_day": "2025.05.30",
        "accuracy": 6.0, # 7/6%
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.have_overloaded_vehicle": { # 载货三轮车
        "zh_name": "VLM识别：载货三轮车",
        "values": {
            "True": "有载货三轮车",
            "False": "无"
        },
        "support_day": "2025.05.30",
        "accuracy": 77.0, # 17/77%
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.video_weather": { # 天气
        "zh_name": "VLM识别：天气",
        "values": {
            "sunny": "晴天",
            "cloudy": "多云",
            "rainy": "雨天",
            "snowy": "雪天",
            "foggy": "雾天",
            "uncertain": "未知"
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "sunny": 91.25, # 167/91.25%
            "cloudy": 85.0, # 85%
            "rainy": 81.25, # 65/81.25%
            "foggy": -1.0,
            "uncertain": -1.0
        },
        "note": ""
    },
     "vlm_scene_filter.have_scene_vlm.video_illumination": { # 光照
        "zh_name": "VLM识别：光照",
        "values": {
            "low light": "暗光",
            "street lighting": "光照.街灯",
            "normal light": "光照.正常",
            "dazzling": "光照.刺眼",
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "low light": 94.0, # 215/94%, 基本都是昏暗环境的黑天、个别阴影、镜头遮挡
            "street lighting": 99.0, # 48/100%，都是黑天有街灯
            "normal light": 95.0,
            "dazzling": 83.0, # 5/83%
        },
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.video_location": { # 道路类型
        "zh_name": "VLM识别：道路类型",
        "values": {
            "city road": "城市道路",
            "highway": "高速",
            "urban road": "市区道路",
            "urban village road": "城中村",
            "uncertain": "未知",
        "note": ""
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "city road": 99.0, # 554/100%
            "highway": 89.0, # 25/89%
            "urban road": -1,
            "urban village road": -1,
            "uncertain": -1,
        },
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.video_period": { # 时段
        "zh_name": "VLM识别：时段",
        "values": {
            "night": "夜间",
            "noon": "正午",
            "dusk": "傍晚",
            "dawn": "清晨",
            "uncertain": "未知"
        },
        "support_day": "2025.05.30",
        "accuracy": {
            "night": 99.0, # 180/100%
            "noon": 95.0, # 515/95%
            "dusk": 90.0, # 220/90%
            "dawn": 99.0, # 10/100%
            "uncertain": -1
        },
        "note": ""
    },
    "vlm_scene_filter.have_scene_vlm.have_bus_station": { # 公交站台
        "zh_name": "VLM识别：公交站",
        "values": {
            "True": "公交站",
            "False": "不是公交站"
        },
        "support_day": "2025.05.30",
        "accuracy": 50, # 56/50%
        "note": "失败案例分析： 广告牌，人员密集误检"
    },

    #####################第三批实现################################
    "vlm_scene_filter.have_scene_vlm.have_construction_zone": { # 路边施工
        "zh_name": "VLM识别：施工区域",
        "values": {
            "True": "施工",
            "False": "非施工"
        },
        "support_day": "2025.06.03",
        "accuracy": -1, # 56/50%
        "note": ""
    },
    "object_consistency_filter.have_object_consistency": { # 行人/车辆误检
        "zh_name": "行人/车辆误检",
        "values": {
            "True": "行人/车辆误检",
            "False": "无误检"
        },
        "support_day": "2025.06.03",
        "accuracy": -1.0, # 待统计
        "note": ""
    },
    "occlusion_cls_filter.have_occlusion_cls": { # 画面异常
        "zh_name": "镜头遮挡",
        "values": {
            "True": "镜头遮挡",
            "False": "镜头正常"
        },
        "support_day": "2025.06.03",
        "accuracy": 99.0,
    },
    "cutin_cutout_filter.have_cutin_cutout": { # cut-in/cut-out
        "zh_name": "cut-in/cut-out",
        "values": {
            "True": "cut in/cut out",
            "False": "正常"
        },
        "support_day": "2025.06.03",
        "accuracy": -1.0, # 待统计
    },


})

# FILTER_SELECT = {
#     "vlm_scene_filter.toll_booth": "True",
#     "vlm_scene_filter.tunnel": "True",
#     # "vlm_scene_filter.bus_stop": "True",
#     "vlm_scene_filter.construction_zone": "True",
#     "vlm_scene_filter.overloaded_tricycle": "True",
#     "vlm_scene_filter.construction_vehicle": "True",
#     "vlm_scene_filter.blurred_video": "True",
#
#     "classify_scene_filter.continuous_conditions.ramp": "True",
#     "classify_scene_filter.continuous_conditions.tunnel": "True",
#     "classify_scene_filter.continuous_conditions.station": "True",
#     "classify_scene_filter.continuous_conditions.rightT": "True",
#     "classify_scene_filter.street": "country",
#     "classify_scene_filter.weather_results.fog": "True",
#     "classify_scene_filter.weather_results.rain": "True",
#     "classify_scene_filter.weather_results.strongL": "True",
#     "classify_scene_filter.weather_results.snow": "True",
#
#     "cutin_cutout_filter.have_cutin_cutout": "True",
#     "abnormal_scene_filter.have_abnormal_scene": "True",
# }
FILTER_SELECT = {
    # ------------------------------ 第一批实现 ------------------------------
    # 行人/骑行者横穿
    "pedestrian_crossing_filter.have_pedestrian_crossing": "True",
    # 斑马线场景
    "zebra_crossing_filter.have_zebra_crossing": "True",
    # 行人密集场景
    "pedestrian_density_filter.have_pedestrian_density": "True",

    # ------------------------------ 第二批实现 ------------------------------
    # CNN分类器：特殊场景
    "scene_cls_filter.have_scene_cls.have_ramp": "True",
    "scene_cls_filter.have_scene_cls.have_tunnel": "True",
    "scene_cls_filter.have_scene_cls.have_bus_station": "True",
    "scene_cls_filter.have_scene_cls.have_right_turn": "True",
    # CNN分类器：时段
    "scene_cls_filter.have_scene_cls.video_period": ["day", "night"],
    # CNN分类器：道路类型
    "scene_cls_filter.have_scene_cls.video_location": ['city', 'highway', 'parking', 'gas', 'country', 'underground_parking'],
    # CNN分类器：天气
    "scene_cls_filter.have_scene_cls.have_foggy": "True",
    "scene_cls_filter.have_scene_cls.have_rainy": "True",
    "scene_cls_filter.have_scene_cls.have_strong_light": "True",
    "scene_cls_filter.have_scene_cls.have_snowy": "True",
    # 对向车转弯/掉头
    "coming_vehicle_turn_filter.have_coming_vehicle_turn": "True",

    # VLM识别：工程车辆
    "scene_vlm_filter.have_scene_vlm.have_construction_vehicle": "True",
    # VLM识别：收费站
    "scene_vlm_filter.have_scene_vlm.have_tollbooth": "True",
    # VLM识别：画面异常
    "scene_vlm_filter.have_scene_vlm.have_video_anomaly": "True",
    # VLM识别：隧道
    "scene_vlm_filter.have_scene_vlm.have_tunnel": "True",
    # VLM识别：载货三轮车
    "scene_vlm_filter.have_scene_vlm.have_overloaded_vehicle": "True",
    # VLM识别：天气
    "scene_vlm_filter.have_scene_vlm.video_weather": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
    # VLM识别：光照
    "scene_vlm_filter.have_scene_vlm.video_illumination": ["dazzling", "low_light", "street_lighting", "normal_light"],
    # VLM识别：道路类型
    "scene_vlm_filter.have_scene_vlm.video_location": ["city", "highway", "country"],
    # VLM识别：时段
    "scene_vlm_filter.have_scene_vlm.video_period": ["dawn", "noon", "dusk", "night"],
    # VLM识别：公交站
    "scene_vlm_filter.have_scene_vlm.have_bus_station": "True",

    # ------------------------------ 第三批实现 ------------------------------
    # VLM识别：施工区域
    "scene_vlm_filter.have_scene_vlm.have_construction_zone": "True",

    # cut-in/cut-out
    "cutin_cutout_filter.have_cutin_cutout": "True",

    # ------------------------------ 其他字段 ------------------------------
    # 骑行者横穿
    "cyclist_crossing_filter.have_cyclist_crossing": "True",
    # 遮挡检测
    "occlusion_cls_filter.have_occlusion_cls": "True",
    # CIPV一致性
    "cipv_consistency_filter.have_cipv_consistency": "True",
    # 目标一致性
    "object_consistency_filter.have_object_consistency": "True"
}


# Step 1: 获取所有 json 路径
annos_path_list, annos_name_list = get_file_list(FILTER_PATH, [".json"])
filter_path_list = [
    path for path, name in zip(annos_path_list, annos_name_list)
    if any(req in name for req in REQ_FILTER_KEYS)
]

logger.info(f"total load {len(annos_name_list)} samples.")
logger.info(f"total load {len(filter_path_list)} filter.")

# Step 2: 累加字段值
scene_counter = defaultdict(Counter)
total = len(filter_path_list)

for path in tqdm(filter_path_list):
    data = load_json_cached(path)
    for scene_key, scene_value in data.items():
        if isinstance(scene_value, dict):
            for sub_key, sub_val in scene_value.items():
                full_key = f"{scene_key}.{sub_key}"
                if isinstance(sub_val, dict):
                    # 记录整组状态
                    scene_counter[full_key][str(sub_val)] += 1
                else:
                    scene_counter[full_key][str(sub_val)] += 1
        else:
            scene_counter[scene_key][str(scene_value)] += 1

# Step 3: 打印统计（支持嵌套字段值拆分）
def print_scene_summary(scene_counter, total, doc_map):
    print(f"\n=== Filter Scene Summary (with 中文标签), total {total} samples ===")
    for field in sorted(scene_counter.keys()):
        counter = scene_counter[field]
        doc_info = doc_map.get(field, {})
        zh_field = doc_info.get("zh_name", "未知字段")
        val_map = doc_info.get("values", {})
        support_day = doc_info.get("support_day", "-")
        accuracy_info = doc_info.get("accuracy", None)
        note = doc_info.get("note", "").strip()

        print(f"\n[场景回归] {field}")
        print(f"  中文名称: {zh_field}")
        print(f"  支持时间: {support_day}")
        if isinstance(accuracy_info, float):
            print(f"  筛选准确率: {accuracy_info:.1f}%")
        elif isinstance(accuracy_info, dict):
            print(f"  筛选准确率:")
            for k, v in accuracy_info.items():
                if v != -1:
                    zh = val_map.get(k, k)
                    print(f"    - {k} ({zh}): {v:.1f}%")
        if note:
            print(f"  备注: {note}")

        # 嵌套字典（如 classify_scene_filter.weather_results）
        if all(val.startswith("{") and val.endswith("}") for val in counter.keys()):
            merged_counter = Counter()
            for dict_str, count in counter.items():
                try:
                    value_dict = ast.literal_eval(dict_str)
                    for k, v in value_dict.items():
                        if v in [True, "True"]:
                            merged_counter[k] += count
                except Exception as e:
                    print(f"⚠️ 无法解析字典字符串：{dict_str} -> {e}")

            for sub_key, count in sorted(merged_counter.items(), key=lambda x: -x[1]):
                zh_val = val_map.get(sub_key, sub_key)
                percent = count / total * 100
                print(f"  - {sub_key:<12} ({zh_val:<10}) : {count:>5} samples ({percent:5.2f}%)")
        else:
            for val, count in sorted(counter.items(), key=lambda x: -x[1]):
                val_str = str(val)
                zh_val = val_map.get(val_str, val_str)
                percent = count / total * 100
                print(f"  - {val_str:<12} ({zh_val:<10}) : {count:>5} samples ({percent:5.2f}%)")


def generate_scene_markdown_summary(scene_counter, total, doc_map):
    md_lines = [f"# 场景回归结果统计\n\n总样本数：**{total}**\n"]

    for field in sorted(scene_counter.keys()):
        counter = scene_counter[field]
        doc_info = doc_map.get(field, {})
        zh_field = doc_info.get("zh_name", "未知字段")
        val_map = doc_info.get("values", {})
        support_day = doc_info.get("support_day", "-")
        accuracy_info = doc_info.get("accuracy", None)
        note = doc_info.get("note", "").strip()

        md_lines.append(f"## {field} ({zh_field})")
        md_lines.append(f"- 支持时间：`{support_day}`")

        # 输出准确率信息
        if isinstance(accuracy_info, float):
            md_lines.append(f"- 筛选准确率：**{accuracy_info:.1f}%**")
        elif isinstance(accuracy_info, dict):
            acc_list = [
                f"`{k}` ({val_map.get(k, k)}): {v:.1f}%" for k, v in accuracy_info.items() if v != -1
            ]
            if acc_list:
                md_lines.append("- 筛选准确率：<br>  " + "；<br>  ".join(acc_list))

        if note:
            md_lines.append(f"- 备注：{note}")

        # 表头
        md_lines.append(f"\n| 值 | 中文含义 | 样本数 | 占比 |")
        md_lines.append(f"|----|----------|--------|------|")

        # 是否为多标签结构
        if all(val.startswith("{") and val.endswith("}") for val in counter.keys()):
            merged_counter = Counter()
            for dict_str, count in counter.items():
                try:
                    value_dict = ast.literal_eval(dict_str)
                    for k, v in value_dict.items():
                        if v in [True, "True"]:
                            merged_counter[k] += count
                except:
                    continue

            for sub_key, count in sorted(merged_counter.items(), key=lambda x: -x[1]):
                zh_val = val_map.get(sub_key, sub_key)
                percent = count / total * 100
                md_lines.append(f"| `{sub_key}` | {zh_val} | {count} | {percent:.2f}% |")
        else:
            for val, count in sorted(counter.items(), key=lambda x: -x[1]):
                val_str = str(val)
                zh_val = val_map.get(val_str, val_str)
                percent = count / total * 100
                md_lines.append(f"| `{val_str}` | {zh_val} | {count} | {percent:.2f}% |")

        md_lines.append("")  # 分段换行

    return "\n".join(md_lines)


def select_and_copy_videos_by_filter(dst_dir, related_exts = [".mp4", ".parsed.json", ".raw.json", ".filters.json"], is_copy = False):
    """
    根据 FILTER_SELECT 中的字段值筛选对应的视频及其相关文件，拷贝到指定目录。
    """
    os.makedirs(dst_dir, exist_ok=True)
    matched_prefixes = defaultdict(list)

    for path in tqdm(filter_path_list, desc="筛选中"):
        data = load_json_cached(path)
        for key, status in FILTER_SELECT.items():
            parts = key.split(".")
            val = copy.deepcopy(data)
            satisfied = True
            try:
                for i, p in enumerate(parts):
                    val = val[p]

                # val 有两种可能：
                # 1. 是布尔值：直接判断
                # 2. 是字符串（如 'True'/'False'）：判断是否为 'True'
                # 3. 是嵌套字典（如 'tunnel': 'True'）：判断字典中最后一级 key 的值是否为 True
                if isinstance(val, dict):
                    # 处理 like：classify_scene_filter.continuous_conditions.tunnel
                    last_key = parts[-1]
                    final_val = val.get(last_key, "False")
                    if isinstance(status, list):
                        if final_val not in status:
                            satisfied = False
                    else:
                        if str(final_val) != status:
                            satisfied = False
                else:
                    if isinstance(status, list):
                        if val not in status:
                            satisfied = False
                    else:
                        if str(val) != status:
                            satisfied = False
            except Exception as e:
                logger.warning(f"字段解析失败: {key} @ {path} -> {e}")
                satisfied = False

            if satisfied:
                prefix = str(Path(path).with_suffix("")).replace(".filters", "")
                matched_prefixes[key].append(prefix)

    print(f"✅ 共满足筛选条件的样本数: {len(matched_prefixes)}")
    for key, prefixs in matched_prefixes.items():
        print(f"load {len(prefixs)} {key} from {len(filter_path_list)} samples.")

    # 拷贝相关文件
    # related_exts = [".mp4", ".parsed.json", ".raw.json", ".filters.json"]
    # related_exts = [".mp4"]
    if is_copy:
        for key, prefixes in matched_prefixes.items():
            # 创建字段级别的文件夹
            field_name = key.replace(".", "_")
            field_dir = os.path.join(dst_dir, field_name)
            os.makedirs(field_dir, exist_ok=True)

            # 记录每个文件的值（用于后续分类）
            file_to_value = {}

            for path in tqdm(prefixes, desc=f"解析 {key} 值"):
                data = load_json_cached(path + ".filters.json")
                val = data
                try:
                    for p in key.split("."):
                        val = val[p]
                    if isinstance(val, dict):
                        last_key = key.split(".")[-1]
                        final_val = val.get(last_key, "Unknown")
                    else:
                        final_val = val
                    file_to_value[path] = str(final_val)
                except Exception as e:
                    logger.warning(f"字段值提取失败: {key} @ {path} -> {e}")
                    file_to_value[path] = "Unknown"

            # 按具体值分类并拷贝
            grouped_prefixes = defaultdict(list)
            for prefix in prefixes:
                value = file_to_value.get(prefix, "Unknown")
                grouped_prefixes[value].append(prefix)

            for value, prefix_list in grouped_prefixes.items():
                # 创建子文件夹：如 video_location.country
                sub_dir = os.path.join(field_dir, f"{field_name}.{value}")
                os.makedirs(sub_dir, exist_ok=True)

                # 拷贝文件
                for prefix in tqdm(prefix_list, desc=f"复制 {value} 类文件"):
                    for ext in related_exts:
                        src_path = prefix + ext
                        if os.path.exists(src_path):
                            dst_path = os.path.join(sub_dir, os.path.basename(src_path))
                            shutil.copy2(src_path, dst_path)

                print(f"✅ 已完成拷贝，输出目录: {sub_dir}")

            # dst_path_root = os.path.join(dst_dir, f"{key}_{len(prefixs)}")
            # os.makedirs(dst_path_root, exist_ok=True)
            # for prefix in tqdm(prefixs, desc="copy files..."):
            #     for ext in related_exts:
            #         src_path = prefix + ext
            #         if os.path.exists(src_path):
            #             dst_path = os.path.join(dst_path_root, os.path.basename(src_path))
            #             shutil.copy2(src_path, dst_path)
            #
            # print(f"✅ 已完成拷贝，输出目录: {dst_path_root}")
    return matched_prefixes


# 打印结果
# print_scene_summary(scene_counter, total, FILTER_NAMES_DOCS)

md_lines = generate_scene_markdown_summary(scene_counter, total, FILTER_NAMES_DOCS)
print(md_lines)
select_and_copy_videos_by_filter(
    dst_dir="/defaultShare/data_closing/scenes/AITestPlatformData/ADAS/shenzheng_20250323-20250324_filters",
    related_exts = [".mp4", ".filters.json"],
    is_copy = True
)