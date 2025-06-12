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
    """
    Vision-language model based scene detection filter.

    Args:
        scenes (List): Supported scene categories for detection

    Returns:
        string + bool
    """
    def __init__(self, *args, **kwargs):
        self.scenes = ['toll booth', 'tunnel', 'construction zone', 'overloaded tricycle', 'bus stop',
                       'construction vehicle']

    def apply(self, data):
        results = data["extractor_results"]["det_vlm_extractor"]
        parsed_results = self.parse_all_questions(results)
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
                "overloaded_tricycle": parsed_results.get("overloaded_tricycle", "uncertain"),
                "construction_vehicle": parsed_results.get("construction_vehicle", "uncertain"),
                "blurred_video": parsed_results.get("blurred_video", "uncertain")
            }
        }

    def parse_all_questions(self, raw_outputs: List[List[str]]) -> Dict[str, str]:
        results = {}

        results.update(self.parse_question_1(raw_outputs[0][0]))
        results.update(self.parse_question_2(raw_outputs[1][0]))
        results.update(self.parse_question_3(raw_outputs[2][0]))
        results.update(self.parse_question_4(raw_outputs[3][0]))
        results.update(self.parse_question_5(raw_outputs[4][0]))
        results.update(self.parse_question_6(raw_outputs[5][0]))


        return results

    def parse_question_0(self, text: str) -> Dict[str, str]:
        return {
            "type": self.parse_category(text, ["A", "B", "C", "D", "E"]),}

    def parse_question_1(self, text: str) -> Dict[str, str]:
        return {"construction_zone": self.parse_bool(text)}

    def parse_question_2(self, text: str) -> Dict[str, str]:
        lines = text.split('\n')
        try:
            self.parse_bool(lines[2])
        except:
            lines = text.split(',')
        return {
            "toll_booth": self.parse_bool(lines[0]),
            "tunnel": self.parse_bool(lines[1]),
            "bus_stop": self.parse_bool(lines[2])
        }

    def parse_question_3(self, text: str) -> Dict[str, str]:
        return {"construction_vehicle": self.parse_bool(text)}

    def parse_question_4(self, text: str) -> Dict[str, str]:
        return {"overloaded_tricycle": self.parse_bool(text)}

    def parse_question_5(self, text: str) -> Dict[str, str]:
        lines = text.split('\n')
        try:
            self.parse_bool(lines[4])
        except:
            lines = text.split(',')
        return {
            "weather": self.parse_category(lines[0], ["sunny", "cloudy", "rainy", "snowy", "foggy"]),
            "lighting": self.parse_category(lines[1], ["dazzling", "low light", "street lighting", "normal light"]),
            "road_condition": self.parse_category(lines[2], ["dry road", "wet road", "snow paved road"]),
            "road_type": self.parse_category(lines[3], [ "city road", "highway", "urban road", "urban village road"]),
            "time_of_day": self.parse_category(lines[4], ["dawn", "noon", "dusk", "night"])
        }

    def parse_question_6(self, text: str) -> Dict[str, str]:
        return {"blurred_video": self.parse_bool(text)}

    def parse_bool(self, text: str) -> str:
        """Parse True/False responses"""
        if 'True' in text:
            return 'True'
        elif 'False' in text:
            return 'False'
        else:
            return 'uncertain'

    def parse_category(self, text: str, options: List[str]) -> str:
        """Parse categorical responses with case-insensitive matching"""
        if not text or text.strip().lower() == "uncertain":
            return "Uncertain"

        text_lower = text.lower()
        for option in options:
            if option.lower() in text_lower:
                return option
        return "Uncertain"