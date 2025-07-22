"""
# xxx.filters.json as follow:
{
    "KEY": {
        "VALUE": RESULTS
    }
}

{
    "pedestrian_crossing_filter": {
        "have_pedestrian_crossing": false
    },
    "cyclist_crossing_filter": {
        "have_cyclist_crossing": false
    },
    "zebra_crossing_filter": {
        "have_zebra_crossing": false
    },
    "pedestrian_density_filter": {
        "have_pedestrian_density": false
    },
    "coming_vehicle_turn_filter": {
        "have_coming_vehicle_turn": false
    },
    "occlusion_cls_filter": {
        "have_occlusion_cls": false
    },
    "scene_cls_filter": {
        "have_scene_cls": {
            "video_location": "unknown",
            "video_period": "night",
            "have_foggy": false,
            "have_rainy": false,
            "have_strong_light": false,
            "have_wet_road": false,
            "have_snowy": false,
            "have_ramp": false,
            "have_tunnel": false,
            "have_right_turn": false,
            "have_bus_station": false
        }
    },
    "scene_vlm_filter": {
        "have_scene_vlm": {
            "video_location": "city road",
            "video_period": "night",
            "video_weather": "cloudy",
            "video_illumination": "low light",
            "have_tollbooth": false,
            "have_tunnel": false,
            "have_bus_station": true,
            "have_construction_zone": false,
            "have_overloaded_vehicle": false,
            "have_construction_vehicle": false,
            "have_video_anomaly": false
        }
    },
    "cipv_consistency_filter": {
        "have_cipv_consistency": false
    },
    "object_consistency_filter": {
        "have_object_consistency": true
    },
    "cutin_cutout_filter": {
        "have_cutin_cutout": false
    }
}
"""
import os
from loguru import logger
from data_closing.utils.common_io_utils import get_file_list, load_json_cached
from tqdm import tqdm
from collections import defaultdict, OrderedDict
import copy

# Required file suffixes for video annotation and filters
_DC_REQUIRED_SUFFIXES = (
    ".parsed.json",
    ".raw.json",
    ".filters.json",
)
# Suffix for video files
_DC_VIDEO_SUFFIXES = (".mp4",)
# Which annotation files are filters
_DC_REQ_FILTER_KEYS = (".filters.json",)
# Video root directory
_DC_VIDEO_ROOT = "/defaultShare/data_closing/videos/dl_aebs/taix_aeb"
# Dataset names to process
_DC_DATASET_NAMES = (
    "shenzheng_20250223-20250224",
    "shenzheng_20250302-20250303",
    "shenzheng_20250309-20250310",
    "shenzheng_20250316-20250317",
    "shenzheng_20250323-20250324",
    "shenzheng_20250403-20250404",
    "shenzheng_20250409-20250410",
    # "shenzheng_20250409-20250410_old",
    "shenzheng_20250417-20250418",
    "shenzheng_20250425-20250426",
    # "shenzheng_20250425-20250426_old",
    "shenzheng_20250503-20250504",
    "shenzheng_20250508-20250509",
    "shenzheng_20250515-20250516",
    "shenzheng_20250522-20250523",
)
_DC_UNKNOWN_NAME = ("unknown", "uncertain", False)
# _DC_UNKNOWN_NAME = (False, )
_DC_FILTER_NAMES = {
    # first support filters, 2025.05.06
    "pedestrian_crossing_filter.have_pedestrian_crossing": {
        "zh_name": "行人横穿",
        "accuracy": 0.92,
        "support_day": "2025.04.20",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },
    "cyclist_crossing_filter.have_cyclist_crossing": {
        "zh_name": "骑行者横穿",
        "accuracy": 0.96,
        "support_day": "2025.04.20",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },
    "zebra_crossing_filter.have_zebra_crossing": {
        "zh_name": "斑马线场景",
        "accuracy": 0.92,
        "support_day": "2025.05.06",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },
    "pedestrian_density_filter.have_pedestrian_density": {
        "zh_name": "行人密度场景",
        "accuracy": 0.90,
        "support_day": "2025.04.30",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },

    # second support filters, 2025.06.04
    "coming_vehicle_turn_filter.have_coming_vehicle_turn": {
        "zh_name": "对向车转弯/掉头",
        "accuracy": 0.90,
        "support_day": "2025.06.03",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },
    "occlusion_cls_filter.have_occlusion_cls": {
        "zh_name": "AEB镜头遮挡",
        "accuracy": 0.90,
        "support_day": "2025.06.03",
        "values": [True, False, "unknown"],
        "zh_values": ["正例", "负例", "未知"],
    },
    "scene_cls_filter.have_scene_cls.video_location": {
        "zh_name": "路段",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown", "city", "highway", "parking", "gas", "country", "underground_parking"],
        "zh_values": ["未知", "城市道路", "高速道路", "停车场", "加油站", "乡村道路", "地下停车场"],
    },
    "scene_cls_filter.have_scene_cls.video_period": {
        "zh_name": "时段",
        "accuracy": 0.99,
        "support_day": "2025.06.03",
        "values": ["unknown", "day", "night"],
        "zh_values": ["未知", "白天", "夜晚"],
    },
    "scene_cls_filter.have_scene_cls.have_foggy": {
        "zh_name": "有雾",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_rainy": {
        "zh_name": "有雨",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_strong_light": {
        "zh_name": "强光",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_wet_road": {
        "zh_name": "湿路",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_snowy": {
        "zh_name": "有雪",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_ramp": {
        "zh_name": "坡道",
        "accuracy": 0.0,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_cls_filter.have_scene_cls.have_tunnel": {
        "zh_name": "隧道",
        "accuracy": 0.909,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },

    # VLM models
    "scene_vlm_filter.have_scene_vlm.video_location": {
        "zh_name": "路段",
        "accuracy": 0.90,
        "support_day": "2025.06.30",
        "values": ["unknown", "city", "highway", "country"],
        "zh_values": ["未知","城市道路", "高速道路", "乡村道路"],
    },
    "scene_vlm_filter.have_scene_vlm.video_period": {
        "zh_name": "时段",
        "accuracy": 0.99,
        "support_day": "2025.06.30",
        "values": ["unknown", "day", "night"],
        "zh_values": ["未知", "白天", "夜晚"]
    },
    "scene_vlm_filter.have_scene_vlm.video_weather": {
        "zh_name": "天气",
        "accuracy": 0.90,
        "support_day": "2025.06.30",
        "values": ["unknown", "cloudy", "rainy", "snowy", "foggy"],
        "zh_values": ["未知", "多云", "雨天", "雪天", "雾天"],
    },
    "scene_vlm_filter.have_scene_vlm.video_illumination": {
        "zh_name": "光照条件",
        "accuracy": 0.90,
        "support_day": "2025.06.03",
        "values": ["unknown", "dazzling", "low_light", "street_lighting", "normal_light"],
        "zh_values": ["未知", "强光", "弱光", "街灯", "正常"],
    },
    "scene_vlm_filter.have_scene_vlm.have_tollbooth": {
        "zh_name": "收费站",
        "accuracy": 0.08,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_vlm_filter.have_scene_vlm.have_tunnel": {
        "zh_name": "隧道",
        "accuracy": 0.06,
        "support_day": "2025.06.03",
        "values": ["unknown",True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_vlm_filter.have_scene_vlm.have_bus_station": {
        "zh_name": "公交站",
        "accuracy": 0.50,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_vlm_filter.have_scene_vlm.have_construction_zone": {
        "zh_name": "施工区域",
        "accuracy": 0.08,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
        
    },
    "scene_vlm_filter.have_scene_vlm.have_overloaded_vehicle": {
        "zh_name": "载货三轮车",
        "accuracy": 0.7685,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_vlm_filter.have_scene_vlm.have_construction_vehicle": {
        "zh_name": "异形车",
        "accuracy": 0.71,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "scene_vlm_filter.have_scene_vlm.have_video_anomaly": {
        "zh_name": "视频异常",
        "accuracy": 0.99,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "cipv_consistency_filter.have_cipv_consistency": {
        "zh_name": "CIPV不一致",
        "accuracy": 0.0,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "object_consistency_filter.have_object_consistency": {
        "zh_name": "行人车辆误漏检",
        "accuracy": 0.0,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
    "cutin_cutout_filter.have_cutin_cutout": {
        "zh_name": "Cut-in/Cut-out",
        "accuracy": 0.50,
        "support_day": "2025.06.30",
        "values": ["unknown", True, False],
        "zh_values": ["未知","正例", "负例"],
    },
}


def generate_qualified_videos():
    """Collects filter annotation file paths from target directories.

    Returns:
        List[str]: List of filter annotation file paths.
    """
    dir_paths = [os.path.join(_DC_VIDEO_ROOT, item) for item in _DC_DATASET_NAMES]
    annos_path_list, annos_name_list = get_file_list(dir_paths, [".json"])
    filter_path_list = [
        path for path, name in zip(annos_path_list, annos_name_list)
        if any(req in name for req in _DC_REQ_FILTER_KEYS)
    ]
    logger.info(f"total load {len(annos_path_list)} samples.")
    logger.info(f"total load {len(filter_path_list)} filter.")
    return filter_path_list


def generate_qualified_filters(accuracy_threshold=0.75):
    """
    Filter _DC_FILTER_NAMES by accuracy threshold.

    Args:
        accuracy_threshold (float): The minimum accuracy to keep a filter field. Should be in [0, 1].

    Returns:
        dict: Filtered filter names dict, only including filters whose 'accuracy' >= accuracy_threshold.

    Note:
        - If 'accuracy' is None or missing, the filter will be ignored.
        - Will log a warning for each removed filter field.
    """
    filter_names = {}
    for filter_name, filter_value in _DC_FILTER_NAMES.items():
        acc = filter_value.get('accuracy')
        # Skip if accuracy is not valid float
        if acc is None or not isinstance(acc, (int, float)):
            continue
        if acc < accuracy_threshold:
            logger.warning(
                f"Remove filter: {filter_name} with accuracy: {acc}"
            )
            continue
        filter_names[filter_name] = filter_value
    return filter_names


def collect_filter_stats(filter_path_list, dc_names):
    """Collects statistics of filter results for defined fields.

    Args:
        filter_path_list (List[str]): List of filter annotation file paths.
        dc_names (dict): Field definition with zh_name, values etc.

    Returns:
        Dict: Nested dict, stats[filter_name][result_value] = count
    """
    stats = defaultdict(lambda: defaultdict(int))
    total_files = len(filter_path_list)

    for path in tqdm(filter_path_list, desc="Processing filters"):
        filter_data = load_json_cached(path)
        for filter_key, filter_value in filter_data.items():
            # Drill down to value dict (support nested), flatten to all leaf fields
            for sub_key, sub_value in filter_value.items():
                if isinstance(sub_value, dict):
                    for sub_sub_key, sub_sub_value in sub_value.items():
                        filter_name = f"{filter_key}.{sub_key}.{sub_sub_key}"
                        if filter_name not in dc_names:
                            continue
                        stats[filter_name][sub_sub_value] += 1
                else:
                    filter_name = f"{filter_key}.{sub_key}"
                    if filter_name not in dc_names:
                        continue
                    stats[filter_name][sub_value] += 1

    return stats, total_files


def sort_filters_by_accuracy(filter_names, reverse=True):
    """
    Sorts the filter dictionary by accuracy.

    Args:
        filter_names (dict): The original filter dict.
        reverse (bool): True for descending, False for ascending.

    Returns:
        OrderedDict: Filters sorted by accuracy.
    """
    sorted_items = sorted(
        filter_names.items(),
        key=lambda x: x[1].get('accuracy', 0.0),
        reverse=reverse
    )
    return OrderedDict(sorted_items)


def print_stats_markdown(stats, total_files, dc_names):
    """
    Print filter statistics as a Markdown table.

    Each row displays filter field, scene, accuracy, support day, and detailed stats for both raw value and zh_name.

    Args:
        stats (dict): 
            A nested dictionary with structure stats[filter_field][value] = count.
        total_files (int): 
            Total number of processed filter json files.
        dc_names (dict): 
            Field definitions, each containing 'zh_name', 'accuracy', 'support_day', 'values', and optional 'zh_values'.

    Example:
        | 名字 | 场景 | 准确率 | 支持时间 | 筛选结果<br>数量/占比 | 筛选结果(中文)<br>数量/占比 |
        |------|------|--------|----------|-----------------------|----------------------------|
        | scene_vlm_filter | 路段 | 90.00%  | 2025.06.30 | city: 10/100(10.00%)<br>highway: 20/100(20.00%) | 城市: 10/100(10.00%)<br>高速: 20/100(20.00%) |

    Notes:
        - Always prints all configured values, even if count is 0.
        - If 'zh_values' is not configured, fallback to str(value).
        - The denominator is sum of non-unknown values; falls back to total_files if all counts are zero.
    """
    print("-")
    print(f"总视频数: {total_files}")
    print(f"| 名字 | 场景 | 准确率 | 筛选结果<br>数量/占比 | 筛选结果(中文)<br>数量/占比 |")
    print("|---|---|---|---|---|")

    for field, info in dc_names.items():
        zh_name = info.get("zh_name", "")
        accuracy = info.get("accuracy", "")
        values = info.get("values", [])
        zh_values = info.get("zh_values", [])

        # Use English value if zh_values not provided
        if not zh_values or len(zh_values) != len(values):
            zh_values = [str(v) for v in values]

        # Mapping for value to Chinese label
        value_to_zh = {k: v for k, v in zip(values, zh_values)}
        value_stats = stats.get(field, {})
        show_values = [v for v in values if v not in _DC_UNKNOWN_NAME]

        stats_text = []
        zh_stats_text = []

        # Only count non-unknown values for denominator
        total_valid = sum(value_stats.get(v, 0) for v in show_values)
        total = total_valid if total_valid else total_files

        for v in show_values:
            count = value_stats.get(v, 0)
            ratio = (count / total * 100) if total else 0
            ratio_str = f"{ratio:.2f}%"
            value_str = v if not isinstance(v, bool) else str(v)
            stats_text.append(f"{value_str}: {count}/{total}({ratio_str})")
            zh_v = value_to_zh.get(v, str(v))
            zh_stats_text.append(f"{zh_v}: {count}/{total}({ratio_str})")

        stats_cell = "<br>".join(stats_text) if stats_text else "-"
        zh_stats_cell = "<br>".join(zh_stats_text) if zh_stats_text else "-"

        percent_accuracy = (
            f"{accuracy * 100:.2f}%" if isinstance(accuracy, (float, int)) else accuracy
        )

        print(
            f"| {field.split('.')[0]} | {zh_name} | {percent_accuracy} | {stats_cell} | {zh_stats_cell} |"
        )


def main():
    """Main function for filter result statistics and output."""
    filter_path_list = generate_qualified_videos()
    # filter_names = generate_qualified_filters()
    filter_names = copy.deepcopy(_DC_FILTER_NAMES)
    stats, total_files = collect_filter_stats(filter_path_list, filter_names)
    sorted_filters = sort_filters_by_accuracy(filter_names)
    print_stats_markdown(stats, total_files, sorted_filters)


if __name__ == '__main__':
    main()