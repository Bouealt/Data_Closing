"""
视频筛选和复制工具

根据预定义的过滤条件筛选视频文件并复制到指定目录。

filter data sample:
{
    'pedestrian_crossing_filter': {'have_pedestrian_crossing': False}, 
    'zebra_crossing_filter': {'zebra_crossing_scene': False}, 
    'pedestrian_density_filter': {'is_dense_scenario': False}, 
    'abnormal_scene_filter': {'have_abnormal_scene': False}, 
    'scene_cls_filter': {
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

import os
import shutil
import argparse
from collections import defaultdict, Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import copy

from data_closing.utils.common_io_utils import get_file_list, load_json_cached
from loguru import logger
from tqdm import tqdm
import json5 as json

class VideoFilterProcessor:
    """视频筛选处理器"""
    
    def __init__(self, filter_path: str, rule_filter_names_docs_path: str = None):
        """
        初始化处理器
        
        Args:
            filter_path: 包含filters.json文件的根目录路径
            rule_filter_names_docs_path: 包含summary的规则文档路径
        """
        self.filter_path = filter_path
        self.req_filter_keys = ["filters"]
        self.filter_path_list = []
        self.scene_counter = defaultdict(Counter)
        
        # 优化后的 RULE_FILTER_NAMES_DOCS 结构, 按照实现顺序排列，最早实现最在底部
        if rule_filter_names_docs_path is not None:
            try:
                with open(rule_filter_names_docs_path, 'r') as file:
                    self.rule_filter_names_docs = OrderedDict(json.load(file))
            except FileNotFoundError:
                raise FileNotFoundError("{} file not found".format(rule_filter_names_docs_path))
            except json.JSONDecodeError:
                raise json.JSONDecodeError("{} file format error".format(rule_filter_names_docs_path))
        else:
            self.rule_filter_names_docs = OrderedDict({
                # first support filters, 2025.05.06
                "pedestrian_crossing_filter.have_pedestrian_crossing": {
                    "zh_name": "行人横穿",
                    "accuracy": 0.92,
                    "support_day": "2025.04.20",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["行人横穿场景"],
                },
                "cyclist_crossing_filter.have_cyclist_crossing": {
                    "zh_name": "骑行者横穿",
                    "accuracy": 0.96,
                    "support_day": "2025.04.20",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["骑行者横穿场景"],
                },
                "zebra_crossing_filter.have_zebra_crossing": {
                    "zh_name": "斑马线场景",
                    "accuracy": 0.92,
                    "support_day": "2025.05.06",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["斑马线场景"],
                },
                "pedestrian_density_filter.have_pedestrian_density": {
                    "zh_name": "行人密度场景",
                    "accuracy": 0.90,
                    "support_day": "2025.04.30",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["行人密度场景"],
                },

                # second support filters, 2025.06.04
                "coming_vehicle_turn_filter.have_coming_vehicle_turn": {
                    "zh_name": "对向车转弯/掉头",
                    "accuracy": 0.90,
                    "support_day": "2025.06.03",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["对向车转弯/掉头场景"],
                },
                # 检出率极低
                "occlusion_cls_filter.have_occlusion_cls": {
                    "zh_name": "AEB镜头遮挡",
                    "accuracy": 0.90,
                    "support_day": "2025.06.03",
                    "values": [True, False, "unknown"],
                    "zh_values": ["正例", "负例", "未知"],
                    "select_values": [True],
                    "zh_select_values": ["画面异常"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.video_location": {
                    "zh_name": "路段",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", "city", "highway", "parking", "gas", "country", "underground_parking"],
                    "zh_values": ["未知", "城市道路", "高速道路", "停车场", "加油站", "乡村道路", "地下停车场"],
                    # "select_values": ["parking", "gas", "underground_parking"],
                    # "zh_select_values": ["小模型_路段/停车场", "小模型_路段/加油站", "小模型_路段/地下停车场"],
                },
                # 检出率不错
                "scene_cls_filter.have_scene_cls.video_period": {
                    "zh_name": "时段",
                    "accuracy": 0.99,
                    "support_day": "2025.06.03",
                    "values": ["unknown", "day", "night"],
                    "zh_values": ["未知", "白天", "夜晚"],
                    # "select_values": ["day", "night"],
                    # "zh_select_values": ["小模型_时段/白天", "小模型_时段/夜晚"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_foggy": {
                    "zh_name": "有雾",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_天气/雾天"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_rainy": {
                    "zh_name": "有雨",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_天气/雨天"],
                },
                # 误检太多
                "scene_cls_filter.have_scene_cls.have_strong_light": {
                    "zh_name": "强光",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_光照条件/强光"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_wet_road": {
                    "zh_name": "湿路",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_天气/湿路"],
                },
                "scene_cls_filter.have_scene_cls.have_snowy": {
                    "zh_name": "有雪",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_天气/雪天"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_ramp": {
                    "zh_name": "坡道",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_路段/坡道"],
                },
                "scene_cls_filter.have_scene_cls.have_tunnel": {
                    "zh_name": "隧道",
                    "accuracy": 0.909,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["路段/隧道"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_right_turn": {
                    "zh_name": "右转道",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_路段/右转道"],
                },
                # 检出率几乎为0
                "scene_cls_filter.have_scene_cls.have_bus_station": {
                    "zh_name": "公交站",
                    "accuracy": 0.0,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["小模型_路段/公交站"],
                },

                # VLM models
                "scene_vlm_filter.have_scene_vlm.video_location": {
                    "zh_name": "路段",
                    "accuracy": 0.90,
                    "support_day": "2025.06.30",
                    "values": ["unknown", "city_road", "highway", "urban_road", "urban_village_road"],
                    "zh_values": ["未知", "城市道路", "高速道路", "乡村道路", "乡村道路"],
                    "select_values": ["city_road", "highway", "urban_road", "urban_village_road"],
                    "zh_select_values": ["路段/城市道路", "路段/高速道路", "路段/乡村道路", "路段/乡村道路"],
                },
                "scene_vlm_filter.have_scene_vlm.video_period": {
                    "zh_name": "时段",
                    "accuracy": 0.99,
                    "support_day": "2025.06.30",
                    "values": ["unknown", "noon", "night", "dawn", "dusk"],
                    "zh_values": ["未知", "白天", "夜晚", "黎明", "黄昏"],
                    "select_values": ["noon", "night", "dawn", "dusk"],
                    "zh_select_values": ["时段/白天", "时段/夜晚", "时段/黎明或黄昏", "时段/黎明或黄昏"],
                },
                "scene_vlm_filter.have_scene_vlm.video_weather": {
                    "zh_name": "天气",
                    "accuracy": 0.90,
                    "support_day": "2025.06.30",
                    "values": ["unknown", "sunny", "cloudy", "rainy", "snowy", "foggy"],
                    "zh_values": ["未知", "晴天", "多云", "雨天", "雪天", "雾天"],
                    "select_values": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
                    "zh_select_values": ["天气/晴天", "天气/晴天", "天气/雨天", "天气/雪天", "天气/雾天"],
                },
                # 剔除正常光照样本
                "scene_vlm_filter.have_scene_vlm.video_illumination": {
                    "zh_name": "光照条件",
                    "accuracy": 0.90,
                    "support_day": "2025.06.03",
                    "values": ["unknown", "dazzling", "low_light", "street_lighting", "normal_light"],
                    "zh_values": ["未知", "强光", "弱光", "街灯", "正常"],
                    # "select_values": ["dazzling", "low_light", "street_lighting", "normal_light"],
                    # "zh_select_values": ["光照条件/强光", "光照条件/弱光", "光照条件/街灯", "光照条件/正常"],
                    "select_values": ["dazzling", "low_light", "street_lighting"],
                    "zh_select_values": ["光照条件/强光", "光照条件/弱光", "光照条件/街灯"],
                },
                "scene_vlm_filter.have_scene_vlm.have_tollbooth": {
                    "zh_name": "收费站",
                    "accuracy": 0.08,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["路段/收费站场景"],
                },
                "scene_vlm_filter.have_scene_vlm.have_tunnel": {
                    "zh_name": "隧道",
                    "accuracy": 0.50,
                    "support_day": "2025.06.03",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["路段/隧道"],
                },
                # 误报较多
                "scene_vlm_filter.have_scene_vlm.have_bus_station": {
                    "zh_name": "公交站",
                    "accuracy": 0.50,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["路段/公交站"],
                },
                # 效果太差，误报较多
                "scene_vlm_filter.have_scene_vlm.have_construction_zone": {
                    "zh_name": "施工区域",
                    "accuracy": 0.08,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["路段/施工区域"],
                },
                "scene_vlm_filter.have_scene_vlm.have_overloaded_vehicle": {
                    "zh_name": "载货三轮车",
                    "accuracy": 0.7685,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["载货三轮车"],
                },
                "scene_vlm_filter.have_scene_vlm.have_construction_vehicle": {
                    "zh_name": "异形车或工程车辆",
                    "accuracy": 0.71,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["异形车或工程车辆"],
                },
                "scene_vlm_filter.have_scene_vlm.have_video_anomaly": {
                    "zh_name": "视频异常",
                    "accuracy": 0.99,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["画面异常"],
                },
                "cipv_consistency_filter.have_cipv_consistency": {
                    "zh_name": "CIPV不一致",
                    "accuracy": 0.0,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["CIPV不一致场景"],
                },
                "object_consistency_filter.have_object_consistency": {
                    "zh_name": "行人车辆误漏检",
                    "accuracy": 0.0,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    # "select_values": [True],
                    # "zh_select_values": ["行人车辆误漏检场景"],
                },
                "cutin_cutout_filter.have_cutin_cutout": {
                    "zh_name": "Cut-in/Cut-out",
                    "accuracy": 0.50,
                    "support_day": "2025.06.30",
                    "values": ["unknown", True, False],
                    "zh_values": ["未知", "正例", "负例"],
                    "select_values": [True],
                    "zh_select_values": ["切入切出场景"],
                },
            })
        
        self._load_filter_files()
        self._analyze_data()
    
    def _load_filter_files(self):
        """加载所有filter文件"""
        try:
            annos_path_list, annos_name_list = get_file_list(self.filter_path, [".json"])
            self.filter_path_list = [
                path for path, name in zip(annos_path_list, annos_name_list)
                if any(req in name for req in self.req_filter_keys)
            ]
            
            logger.info(f"总共加载 {len(annos_name_list)} 个样本文件")
            logger.info(f"总共加载 {len(self.filter_path_list)} 个filter文件")
            
        except Exception as e:
            logger.error(f"加载filter文件失败: {e}")
            raise
    
    def _analyze_data(self):
        """分析数据分布"""
        logger.info("开始分析数据分布...")
        
        for path in tqdm(self.filter_path_list, desc="分析数据"):
            try:
                data = load_json_cached(path)
                for scene_key, scene_value in data.items():
                    if isinstance(scene_value, dict):
                        for sub_key, sub_val in scene_value.items(): # a.b
                            full_key = f"{scene_key}.{sub_key}"
                            if isinstance(sub_val, dict): # a.b.c
                                # 记录整组状态
                                for sub_sub_key, sub_sub_val in sub_val.items():
                                    sub_full_key = f"{full_key}.{sub_sub_key}"
                                    # NOTE: process string like "city road" to "city_road"
                                    self.scene_counter[sub_full_key][str(sub_sub_val).replace(" ", "_").lower()] += 1
                            else:
                                self.scene_counter[full_key][str(sub_val).lower()] += 1
                    else:
                        self.scene_counter[scene_key][str(scene_value).lower()] += 1
                        
            except Exception as e:
                logger.warning(f"处理文件 {path} 时出错: {e}")
                continue
        
        logger.info(f"数据分析完成，共 {len(self.scene_counter)} 个规则")
        logger.info(self.scene_counter)
    
    def _get_nested_value(self, data: Dict, key_path: str) -> Any:
        """
        根据点分隔的键路径获取嵌套字典中的值
        
        Args:
            data: 数据字典
            key_path: 点分隔的键路径，如 "a.b.c"
            
        Returns:
            对应的值
        """
        parts = key_path.split(".")
        val = data
        
        try:
            for part in parts:
                val = val[part]
            return val
        except (KeyError, TypeError):
            return None
    
    def select_and_copy_videos_by_filter(
        self, 
        dst_dir: str, 
        related_exts: List[str] = None, 
        is_copy: bool = False
    ) -> Dict[str, List[Dict[str, str]]]:
        """
        根据过滤条件筛选视频并复制到指定目录
        
        Args:
            dst_dir: 目标目录
            related_exts: 相关文件扩展名列表
            is_copy: 是否执行复制操作
            
        Returns:
            匹配的文件信息字典
        """
        if related_exts is None:
            related_exts = [".mp4", ".parsed.json", ".raw.json", ".filters.json"]
            
        os.makedirs(dst_dir, exist_ok=True)
        matched_files = defaultdict(list)
        
        logger.info("开始筛选视频文件...")
        
        for path in tqdm(self.filter_path_list, desc="筛选视频"):
            try:
                data = load_json_cached(path)
                
                for key, status in self.rule_filter_names_docs.items():
                    select_values = [str(s).replace(" ", "_").lower() for s in status.get("select_values", [])]
                    zh_select_values = [str(s).replace(" ", "_").lower() for s in status.get("zh_select_values", [])]
                    
                    # 跳过没有设置筛选值的规则
                    if not select_values:
                        continue
                    
                    # 获取对应的值
                    val = self._get_nested_value(data, key)
                    if val is None:
                        continue
                    
                    val = str(val).replace(" ", "_").lower()
                    # 检查是否匹配筛选条件
                    if val in select_values:
                        select_idx = select_values.index(val)
                        
                        # 构建源文件路径
                        src_base_path = path.replace(".filters.json", "")
                        
                        # 构建目标路径
                        if zh_select_values and select_idx < len(zh_select_values):
                            category_name = zh_select_values[select_idx]
                        else:
                            category_name = f"{key}_{val}"
                            logger.error(f"category_name: {category_name}")
                        
                        # 为每个相关文件扩展名创建复制任务
                        for ext in related_exts:
                            src_file_path = f"{src_base_path}{ext}"
                            if os.path.exists(src_file_path):
                                dst_file_path = os.path.join(
                                    dst_dir, 
                                    category_name, 
                                    os.path.basename(src_file_path)
                                )
                                
                                matched_files[key].append({
                                    "src_path": src_file_path,
                                    "dst_path": dst_file_path,
                                    "category": category_name,
                                    "ext": ext
                                })
                                
            except Exception as e:
                logger.warning(f"处理文件 {path} 时出错: {e}")
                continue
        
        # 输出统计信息
        logger.info(f"共满足筛选条件的规则数量: {len(matched_files)}")
        for key, files in matched_files.items():
            logger.info(f"规则 '{key}' 匹配到 {len(files)} 个文件")
        
        # 执行复制操作
        if is_copy:
            self._copy_matched_files(matched_files)
        
        return matched_files
    
    def _copy_matched_files(self, matched_files: Dict[str, List[Dict[str, str]]]):
        """
        复制匹配的文件
        
        Args:
            matched_files: 匹配的文件信息
        """
        logger.info("开始复制文件...")
        
        total_copied = 0
        for key, files in matched_files.items():
            logger.info(f"正在复制规则 '{key}' 的 {len(files)} 个文件...")
            
            for file_info in tqdm(files, desc=f"复制 {key}"):
                try:
                    src_path = file_info["src_path"]
                    dst_path = file_info["dst_path"]
                    
                    # 确保目标目录存在
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                    
                    # 复制文件
                    shutil.copy2(src_path, dst_path)
                    total_copied += 1
                    
                except Exception as e:
                    logger.error(f"复制文件失败 {src_path} -> {dst_path}: {e}")
                    continue
        
        logger.info(f"出率几乎为0复制完成，总共复制了 {total_copied} 个文件")
    
    def print_statistics(self):
        """打印数据统计信息"""
        logger.info("=== 数据统计信息 ===")
        for key, counter in self.scene_counter.items():
            total = sum(counter.values())
            logger.info(f"\n{key}:")
            for value, count in counter.most_common():
                percentage = (count / total) * 100 if total > 0 else 0
                logger.info(f"  {value}: {count} ({percentage:.2f}%)")


def main():
    """主函数"""
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(
        description="视频筛选和复制工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基本用法
  python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output
  
  # 只筛选不复制
  python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --no-copy
  
  # 指定文件扩展名
  python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --exts .mp4 .filters.json
  
  # 只显示统计信息
  python summarize_videos_by_filters.py --input /path/to/videos --stats-only
  
  # 详细日志
  python summarize_videos_by_filters.py --input /path/to/videos --output /path/to/output --verbose
        """
    )
    
    # 必需参数
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="包含filters.json文件的输入目录路径"
    )
    
    parser.add_argument(
        "--output", "-o", 
        type=str,
        help="输出目录路径（如果不指定，则只进行统计）"
    )
    
    # 可选参数
    parser.add_argument(
        "--exts",
        nargs="+",
        default=[".mp4"],
        help="要复制的文件扩展名列表（默认: .mp4）"
    )
    
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="只筛选不复制文件"
    )
    
    parser.add_argument(
        "--stats-only",
        action="store_true", 
        help="只显示统计信息，不进行筛选和复制"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细日志信息"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="日志级别（默认: INFO）"
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 设置日志级别
    logger.remove()
    log_level = "DEBUG" if args.verbose else args.log_level
    logger.add(
        lambda msg: print(msg, end=""),
        level=log_level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    )
    
    # 验证输入路径
    if not os.path.exists(args.input):
        logger.error(f"输入路径不存在: {args.input}")
        return 1
    
    if not os.path.isdir(args.input):
        logger.error(f"输入路径不是目录: {args.input}")
        return 1
    
    # 验证输出路径（如果指定了）
    if args.output:
        if not args.no_copy and not args.stats_only:
            # 确保输出目录存在
            os.makedirs(args.output, exist_ok=True)
            logger.info(f"输出目录: {args.output}")
    
    try:
        # 创建处理器
        logger.info(f"开始处理，输入目录: {args.input}")
        processor = VideoFilterProcessor(args.input)
        
        # 显示统计信息
        if args.stats_only:
            logger.info("=== 数据统计信息 ===")
            processor.print_statistics()
            return 0
        
        # 筛选并复制视频
        if args.output and not args.no_copy:
            logger.info("开始筛选和复制视频文件...")
            matched_files = processor.select_and_copy_videos_by_filter(
                dst_dir=args.output,
                related_exts=args.exts,
                is_copy=True
            )
            
            # 显示结果统计
            total_files = sum(len(files) for files in matched_files.values())
            logger.info(f"出率几乎为0处理完成！总共复制了 {total_files} 个文件")
            
        elif args.output and args.no_copy:
            logger.info("开始筛选视频文件（不复制）...")
            matched_files = processor.select_and_copy_videos_by_filter(
                dst_dir=args.output,
                related_exts=args.exts,
                is_copy=False
            )
            
            # 显示筛选结果
            total_files = sum(len(files) for files in matched_files.values())
            logger.info(f"出率几乎为0筛选完成！共找到 {total_files} 个匹配文件")
            
        else:
            # 只显示统计信息
            logger.info("=== 数据统计信息 ===")
            processor.print_statistics()
        
        return 0
        
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        return 1
    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}")
        if args.verbose:
            import traceback
            logger.error(traceback.format_exc())
        return 1


if __name__ == "__main__":
    exit(main())
