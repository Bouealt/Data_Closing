import random
import sys
import cv2
import numpy as np
import tqdm
from typing import Dict, List, Optional, Any

import os
import argparse
import torch
import time
import copy
import torch.nn as nn

from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils


@FILTER.register_module()
class VlmSceneFilter:
    def __init__(self,
                 *args, **kwargs):
        self.scenes = ['toll booth', 'tunnel', 'construction zone', 'loaded tricycles', 'bus stops']
        

    def apply(self, data):
        results = data["extractor_results"]["det_vlm_extractor"]
        

        parsed_results = self.parse_all_groups(results)

        class_name = utils.camel_to_snake(self.__class__.__name__)

        return {
            class_name: {
                "street": parsed_results.get("road_type", "uncertain"),
                "time_of_day": parsed_results.get("time_of_day", "uncertain"),
                "weather": parsed_results.get("weather", "uncertain"),
                "lighting": parsed_results.get("lighting", "uncertain"),
                "toll_booth": parsed_results.get("toll_booth", "uncertain"),
                "tunnel": parsed_results.get("tunnel", "uncertain"),
                "bus_stop": parsed_results.get("bus_stop", "uncertain"),
                "construction_zone": parsed_results.get("construction_zone", "uncertain"),
                "loaded_tricycles": parsed_results.get("loaded_tricycles", "uncertain"),
                "alien_vehicle": parsed_results.get("alien_vehicle", "uncertain")
            }
        }

    def parse_all_groups(self, raw_outputs: List[List[str]]) -> Dict[str, str]:
        results = {}

        # Group 1: toll booth, tunnel
        group1 = raw_outputs[0][0]
        results.update(self.parse_group1(group1))

        # Group 2: weather, lighting, road type, time
        group2 = raw_outputs[1][0]
        results.update(self.parse_group2(group2))

        # Group 3: bus stop
        group3 = raw_outputs[2][0]
        results.update(self.parse_group3(group3))

        # Group 4: construction zone, loaded tricycles
        group4 = raw_outputs[3][0]
        results.update(self.parse_group4(group4))

        return results

    def parse_group1(self, text: str) -> Dict[str, str]:
        lines = text.split('\n')
        return {
            "toll_booth": self.parse_bool(lines[0]),
            "tunnel": self.parse_bool(lines[1]),
            "alien_vehicle": self.parse_category(lines[2],["Van", "Pickup", "Truck", "Trailer", "Construction Vehicle", "Emergency Vehicle", "Tanker", "Garbage Truck" , "False"])
        }

    def parse_group3(self, text: str) -> Dict[str, str]:
        lines = text.split('\n')
        return {
            "weather": self.parse_category(lines[0], ["sunny", "cloudy", "rainy", "snowy", "foggy"]),
            "lighting": self.parse_category(lines[1], ["strong backlighting", "low light", "street light", "oncoming headlights"]),
            "road_type": self.parse_category(lines[2], ["dry road", "wet road", "snow paved road", "city road", "highway", "urban road", "urban village road"]),
            "time_of_day": self.parse_category(lines[3], ["dawn", "noon", "dusk", "night"])
        }

    def parse_group4(self, text: str) -> Dict[str, str]:
        return {
            "bus_stop": self.parse_bool(text)
        }

    def parse_group2(self, text: str) -> Dict[str, str]:
        lines = text.split('\n')
        return {
            "construction_zone": self.parse_bool(lines[0]),
            "loaded_tricycles": self.parse_bool(lines[1])
        }

    def parse_bool(self, text: str) -> str:
        """
        从文本中提取布尔值：True / False / uncertain
        """
        if 'True' in text:
            return 'True'
        elif 'False' in text:
            return 'False'
        else:
            return 'uncertain'

    def parse_category(self, text: str, options: List[str]) -> str:
        """
        从文本中提取类别，若匹配不到则返回 'uncertain'
        """
        text_lower = text.lower()
        for option in options:
            if option.lower() in text_lower:
                return option
        return 'uncertain'