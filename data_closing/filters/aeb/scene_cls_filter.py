import numpy as np
from typing import Any, Optional, Dict, List

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...core import utils
from ...utils.classes_utils import validate_target_classes


@FILTER.register_module()
class SceneClsFilter(ABCFilter):
    """
    AEB Scene classification filter.

    Returns:
        Dict[str, Dict[str, Any]]: Structured output; all unknown/missing if input invalid.
        
    Notes: CNN scene cls model
        1.Train Dataset:
            1) 时段
                time [536761, 98273] 635034->白天/晚上
            2) 道路
                street [64990, 67262] 132252->负样本/正样本
                fog [613403, 22209] 635612->负样本/正样本
                rain [440066, 45724] 485790->负样本/正样本            
                强光: strong_light [414371, 8179] 422550->负样本/正样本
                wet_ground [405568, 194489] 600057->负样本/正样本
                snow_ground [635942, 17245] 653187->负样本/正样本
                上下坡: ramp [91804, 1672] 93476->负样本/正样本
                隧道: tunnel [353158, 9616] 362774->负样本/正样本
                right_turn [79233, 737] 79970->负样本/正样本
                站台: station [104592, 1226] 105818->负样本/正样本
                
        2.Tag Infos:
            1) Define:
                # 场景类型(闭环字段): 不区分先后顺序
                # 闭环标准化字段列表
                # 闭环标准化字段中文释义
                # 原始模型输出或字段列表
            
            2) Tags:
                # 道路类型(video_location), 不分先后顺序
                # [city, highway, parking, gas, country, underground_parking]
                # [城市, 高速, 停车场, 加油站, 乡村, 地下停车场]
                # [city, highway, parking, gas, country, underground_parking] + "unknown"
                
                # 时段类型(video_period), 不分先后顺序
                # [day, night] + "unknown"
                # [白天， 夜晚]
                # day_night, time [536761, 98273] 635034->白天/晚上
                
                # 天气类型(video_weather), 不分先后顺序, 多个结果独立存在
                # [foggy, rainy, strong_light, wet_road, snowy]
                # [雾天， 雨天, 强光, 湿地, 雪天]
                
                # 其他特殊类型, 多个结果独立存在
                # [ramp, tunnel, right_turn, bus_station]
                # [匝道, 隧道, 右转专用道, 公交站台]
                # [ramp, tunnel, rightT, station]
            
            3 Rule:
                # 视频路段, softmax结果, 视频所有帧结果得分超过 0.6且占比超过视频总帧数一半
                # 时段路段, sigmoid结果, 视频所有帧结果得分超过 0.6且占比超过视频总帧数一半
                # 天气类型(foggy, rainy, wet_road, snowy), sigmoid结果, 视频所有帧结果得分超过 0.6且占比超过视频总帧数一半
                # 天气类型(strong_light), 连续5帧结果得分超过 0.6
                # 其他特殊类型(ramp, tunnel, right_turn, bus_station), 连续5帧结果得分超过 0.6
    """
    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("SceneClsFilter")
    DEFAULT_TARGET_CLASSES = (
        # softmax output
        "video_location",               # 道路类型标签: ['city', 'highway', 'parking', 'gas', 'country', 'underground_parking']
        
        # sigmoid output, 相当于softmax
        "video_period",                 # 时段标签: [day, night]
        
        # 天气标签: [foggy, rainy, strong_light, wet_road, snowy]
        "have_foggy",
        "have_rainy",
        "have_strong_light",
        "have_wet_road",
        "have_snowy",
        
        # 特殊路段标签: [ramp, tunnel, right_turn, bus_station]
        "have_ramp",
        "have_tunnel",
        "have_right_turn",
        "have_bus_station",
    )
    DEFAULT_MAP_NAMES = {
        "fog": "have_foggy",
        "rain": "have_rainy",
        "strongL": "have_strong_light",
        "wet": "have_wet_road",
        "snow": "have_snowy",
        
        "ramp": "have_ramp",
        "tunnel": "have_tunnel",
        "rightT": "have_right_turn",
        "station": "have_bus_station",
    }
    DEFAULT_UNKNOWN_VALUE = "unknown"
    
    # softmax output
    STREET_NAMES = ('city', 'highway', 'parking', 'gas', 'country', 'underground_parking',)
    # sigmoid output
    # SCENE_NAMES = ('day_night', 'fog', 'rain', 'strongL', 'wet', 'snow', 'ramp', 'tunnel', 'rightT', 'station')
    WEATHER_BINARY = ['fog', 'rain', 'wet', 'snow']
    WEATHER_BINARY_INDICES = [1, 2, 4, 5]    
    STRONG_LIGHT_IDX = 3
    CONTINUOUS_NAMES = ['ramp', 'tunnel', 'rightT', 'station']
    CONTINUOUS_INDICES = [6, 7, 8, 9]

    def __init__(self,
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "scene_cls_extractor",
                 target_classes: Optional[List[str]] = None,
                 unknown_value: Optional[str] = None,
                 score_threshold: float = 0.7,
                 min_frames: int = 20,
                 *args, **kwargs):
        """
        Initializes the scene classification filter.

        Args:
            task_id (str, optional): Task identifier. Defaults to "aeb".
            filter_key (str, optional): Output dict key for filter results. Uses DEFAULT_FILTER_KEY if None.
            model_source (str, optional): Key for scene classification results in input data. Defaults to "scene_cls_extractor".
            target_classes (List[str], optional): List of valid class names. Uses DEFAULT_TARGET_CLASSES if None.
            unknown_value (str, optional): Value to use when no valid class is found. Uses DEFAULT_UNKNOWN_VALUE if None.
            score_threshold (float, optional): Score threshold for positive classification. Defaults to 0.6.
            min_frames (int, optional): Minimum consecutive frames required to confirm a class. Defaults to 5.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__)
        self.unknown_value = unknown_value if unknown_value is not None else self.DEFAULT_UNKNOWN_VALUE
        self.score_threshold = score_threshold
        self.min_frames = min_frames
        
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        """
        Aggregates frame-wise scene classification results.

        Args:
            data (Dict[str, Any]): Must contain key 'extractor_results' -> 'scene_cls_extractor',
                each item is [frame_id, street_dict, scene_dict].
        Returns:
            Dict[str, Dict[str, Any]]: Structured result.
        """
        street_probs_list: List[Any] = []
        scene_probs_list: List[Any] = []

        for item in data.get("extractor_results", {}).get(self.model_source, []):
            scene_probs = item.get('pred_scores')[0]
            street_probs = item.get('pred_scores')[1]
            if street_probs is not None and scene_probs is not None:
                street_probs_list.append(street_probs)
                scene_probs_list.append(scene_probs)

        if not street_probs_list or not scene_probs_list:
            return {
                utils.camel_to_snake(self.__class__.__name__): {
                    self.filter_key: {k: self.unknown_value for k in self.target_classes}
                }
            }

        street_probs = np.asarray(street_probs_list)
        scene_probs = np.asarray(scene_probs_list)
        n_frames = len(street_probs) # shape(frame_length, scene_length)

        # --- video_location ---
        # The softmax score is greater than 0.6 and its proportion exceeds half of the total number of frames.
        location_valid = (street_probs > self.score_threshold)
        location_votes = np.argmax(street_probs)
        best_count = 0
        best_idx = -1
        for idx, name in enumerate(self.STREET_NAMES):
            valid_idx = (location_votes == idx) & (location_valid[:, idx])
            count = np.sum(valid_idx)
            if count > n_frames / 2 and count > best_count:
                best_count = count
                best_idx = idx
        if best_idx >= 0:
            mapped_location = self.STREET_NAMES[best_idx]
        else:
            mapped_location = self.unknown_value

        # --- video_period ---
        """
        If the proportion of frames where the sigmoid output is greater than 0.6 exceeds half, the result is "night";
        if not, the result is "day";
        otherwise, the result is "unknown".
        """
        night_frames = np.sum(scene_probs[:, 0] > self.score_threshold)
        if night_frames > n_frames / 2:
            mapped_period = "night"
        elif (n_frames - night_frames) > n_frames / 2:
            mapped_period = "day"
        else:
            mapped_period = self.unknown_value
            
        # --- weather binary (foggy, rainy, wet_road, snowy) ---
        weather_results = {}
        for name, idx in zip(self.WEATHER_BINARY, self.WEATHER_BINARY_INDICES):
            count = np.sum(scene_probs[:, idx] > self.score_threshold)
            mapped_key = self.DEFAULT_MAP_NAMES[name]
            weather_results[mapped_key] = bool(count > n_frames / 2)

        # --- strong_light 5 consecutive frames > 0.6 ---
        strongL_vals = (scene_probs[:, self.STRONG_LIGHT_IDX] > self.score_threshold).astype(int)
        weather_results[self.DEFAULT_MAP_NAMES['strongL']] = self._has_continuous(strongL_vals, self.min_frames)

        # --- continuous conditions (ramp, tunnel, right_turn, bus_station): 5 consecutive frames > 0.6 ---
        for name, idx in zip(self.CONTINUOUS_NAMES, self.CONTINUOUS_INDICES):
            vals = (scene_probs[:, idx] > self.score_threshold).astype(int)
            mapped_key = self.DEFAULT_MAP_NAMES[name]
            weather_results[mapped_key] = self._has_continuous(vals, self.min_frames)

        scene_output = {
            "video_location": mapped_location,
            "video_period": mapped_period,
            **weather_results,
        }
        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: {k: scene_output.get(k, self.unknown_value) for k in self.target_classes}
            }
        }

    @staticmethod
    def _has_continuous(arr: np.ndarray, min_len: int) -> bool:
        """Determine whether the array has a sequence of at least `min_len` consecutive ones"""
        count = 0
        for v in arr:
            if v:
                count += 1
                if count >= min_len:
                    return True
            else:
                count = 0
        return False
