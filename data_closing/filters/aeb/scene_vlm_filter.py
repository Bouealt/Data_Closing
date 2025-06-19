from typing import Dict, List, Optional, Any
from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...core import utils
from ...utils.classes_utils import validate_target_classes

@FILTER.register_module()
class SceneVlmFilter(ABCFilter):
    """
    Vision-language model based scene detection filter.

    This filter parses the output of a vision-language model (VLM) to extract structured scene information,
    such as weather, illumination, road type, and presence of specific objects or events.

    Returns:
        Dict[str, Dict[str, Any]]: Example:
            {
                'vlm_scene_filter': {
                    "video_location": "city",
                    "video_period": "night",
                    "video_weather": "cloudy",
                    ...
                }
            }
    """

    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("SceneVlmFilter")
    DEFAULT_TARGET_CLASSES = (
        "video_location",               # 道路类型标签：[city, highway, country]
        "video_period",                 # 时段标签：[dawn, noon, dusk, night]
        "video_weather",                # 天气标签：[sunny, cloudy, rainy, snowy, foggy]
        "video_illumination",           # 光照条件标签：[dazzling, low_light, street_lighting, normal_light]
        "have_tollbooth",               # 是否有收费站：[True, False]
        "have_tunnel",                  # 是否有隧道：[True, False]
        "have_bus_station",             # 是否有公交站：[True, False]
        "have_construction_zone",       # 是否存在施工区域：[True, False]
        "have_overloaded_vehicle",      # 是否存在载货三轮车或超载车辆：[True, False]
        "have_construction_vehicle",    # 是否存在工程车辆：[True, False]
        "have_video_anomaly",           # 是否视频异常（如模糊）：[True, False]
    )
    DEFAULT_UNKNOWN_VALUE = "unknown"

    def __init__(self,
                 task_id : str = "aeb",
                 filter_key: Optional[str] = None,
                 model_source: str = "qwen_vlm_extractor",
                 target_classes: Optional[List[str]] = None,
                 unknown_value: Optional[str] = None,
                 *args, **kwargs):
        """
        Initialize VlmSceneFilter.

        Args:
            task_id (str, optional): Task identifier. Default is "aeb".
            filter_key (str, optional): Output dict key. Default uses DEFAULT_FILTER_KEY.
            model_source (str): Key for VLM extraction result in data dict.
            target_classes (List[str], optional): Scene categories to extract (default: all).
            unknown_value (str, optional): The string used for unknown/uncertain values.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.target_classes = validate_target_classes(
            target_classes, self.DEFAULT_TARGET_CLASSES, logger_tag=self.__class__.__name__
        )
        self.unknown_value = unknown_value if unknown_value is not None else self.DEFAULT_UNKNOWN_VALUE
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse VLM results and extract structured scene info.

        Args:
            data (Dict[str, Any]): Input dict containing VLM output.

        Returns:
            Dict[str, Dict[str, Any]]: Scene info dict with normalized keys and values.
        """
        results = data["extractor_results"].get(self.model_source, [])
        parsed_results = self.parse_all_questions(results)
    
        # Compose results by self.target_classes to ensure output keys match config (no extra keys)
        scene_output = {
            "video_location": parsed_results.get("road_type", self.unknown_value),
            "video_period": parsed_results.get("time_of_day", self.unknown_value),
            "video_weather": parsed_results.get("weather", self.unknown_value),
            "video_illumination": parsed_results.get("lighting", self.unknown_value),
            "have_tollbooth": parsed_results.get("toll_booth", self.unknown_value),
            "have_tunnel": parsed_results.get("tunnel", self.unknown_value),
            "have_bus_station": parsed_results.get("bus_stop", self.unknown_value),
            "have_construction_zone": parsed_results.get("construction_zone", self.unknown_value),
            "have_overloaded_vehicle": parsed_results.get("overloaded_tricycle", self.unknown_value),
            "have_construction_vehicle": parsed_results.get("construction_vehicle", self.unknown_value),
            "have_video_anomaly": parsed_results.get("blurred_video", self.unknown_value)
        }

        # Output required filed key
        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: {
                    k: v for k, v in scene_output.items() if k in self.target_classes
                }
            }
        }

    def parse_all_questions(self, raw_outputs: List[List[str]]) -> Dict[str, str]:
        """
        Parse and aggregate all VLM model questions' output.

        Args:
            raw_outputs (List[List[str]]): Nested list of answers, one per question.

        Returns:
            Dict[str, str]: Aggregated scene attributes.
        """
        results = {}
        # robust: handle empty or incomplete input gracefully
        if not raw_outputs or len(raw_outputs) < 6:
            return results

        results.update(self.parse_question_1(raw_outputs[0][0]))
        results.update(self.parse_question_2(raw_outputs[1][0]))
        results.update(self.parse_question_3(raw_outputs[2][0]))
        results.update(self.parse_question_4(raw_outputs[3][0]))
        results.update(self.parse_question_5(raw_outputs[4][0]))
        results.update(self.parse_question_6(raw_outputs[5][0]))
        return results

    def parse_question_1(self, text: str) -> Dict[str, str]:
        """Parse construction zone presence (bool)"""
        return {"construction_zone": self.parse_bool(text)}

    def parse_question_2(self, text: str) -> Dict[str, str]:
        """Parse toll booth, tunnel, bus stop presence (bools)"""
        lines = [item.strip() for item in text.replace('\n', ',').split(',') if item.strip()]
        # Expected order: toll_booth, tunnel, bus_stop
        keys = ["toll_booth", "tunnel", "bus_stop"]
        return {k: self.parse_bool(lines[i]) if i < len(lines) else self.unknown_value for i, k in enumerate(keys)}

    def parse_question_3(self, text: str) -> Dict[str, str]:
        """Parse construction vehicle presence (bool)"""
        return {"construction_vehicle": self.parse_bool(text)}

    def parse_question_4(self, text: str) -> Dict[str, str]:
        """Parse overloaded tricycle presence (bool)"""
        return {"overloaded_tricycle": self.parse_bool(text)}

    def parse_question_5(self, text: str) -> Dict[str, str]:
        """Parse weather, lighting, road condition, road type, time of day (category)"""
        lines = [item.strip() for item in text.replace('\n', ',').split(',') if item.strip()]
        options = [
            ["sunny", "cloudy", "rainy", "snowy", "foggy"],  # weather
            ["dazzling", "low light", "street lighting", "normal light"],  # lighting
            ["dry road", "wet road", "snow paved road"],  # road condition
            ["city road", "highway", "urban road", "urban village road"],  # road type
            ["dawn", "noon", "dusk", "night"]  # time of day
        ]
        keys = ["weather", "lighting", "road_condition", "road_type", "time_of_day"]
        return {
            k: self.parse_category(lines[i], options[i]) if i < len(lines) else self.unknown_value
            for i, k in enumerate(keys)
        }

    def parse_question_6(self, text: str) -> Dict[str, str]:
        """Parse video anomaly presence (bool)"""
        return {"blurred_video": self.parse_bool(text)}

    def parse_bool(self, text: str) -> str:
        """
        Parse a boolean response from text.

        Args:
            text (str): Response string.

        Returns:
            str: "True", "False", or unknown_value if unrecognized.
        """
        text_lower = text.strip().lower()
        if "true" in text_lower:
            return True
        elif "false" in text_lower:
            return False
        return self.unknown_value

    def parse_category(self, text: str, options: List[str]) -> str:
        """
        Parse categorical response from text, matching against known options.

        Args:
            text (str): Response string.
            options (List[str]): Valid category options.

        Returns:
            str: The matched category string or unknown_value if not matched.
        """
        text_lower = text.strip().lower()
        for option in options:
            if option.lower() in text_lower:
                return option
        return self.unknown_value
