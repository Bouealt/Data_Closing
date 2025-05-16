import random
import sys
import cv2
import numpy as np
import tqdm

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
class ClassifySceneFilter:
    def __init__(self,
                 *args, **kwargs):
        self.street_names = ['city', 'highway', 'parking', 'gas', 'country', 'underground_parking']
        self.scene_names = ['day_night', 'fog', 'rain', 'strongL', 'wet', 'snow', 'ramp', 'tunnel', 'rightT', 'station']


    def apply(self, data):
        street_probs_list = []
        scene_probs_list = []
        scene_cnn_results = data["extractor_results"]["det_scene_extractor"]
        for idx, item in enumerate(scene_cnn_results):
            street_probs = item[1].get('street_results')
            street_probs_list.append(street_probs)
            scene_probs = item[2].get('scene_results')
            scene_probs_list.append(scene_probs)

        # 转换为 numpy 数组
        scene_probs = np.array(scene_probs_list)
        street_probs = np.array(street_probs_list)

        # 1. 处理 street 类别：取平均后最大值作为最终类别
        street_avg = np.mean(street_probs, axis=0)
        street_final_idx = np.argmax(street_avg)
        street_final_name = self.street_names[street_final_idx]

        # 2. 处理 day_night：平均 > 0.5 → 夜晚，否则 → 白天
        day_night_avg = np.mean(scene_probs[:, 0])
        day_night_label = "night" if day_night_avg > 0.5 else "day"

        # 3. 处理 fog, rain, strongL, wet, snow：平均 > 0.6 → 存在
        weather_conditions = ['fog', 'rain', 'strongL', 'wet', 'snow']
        weather_indices = [1, 2, 3, 4, 5]
        weather_results = {}
        for name, idx in zip(weather_conditions, weather_indices):
            avg = np.mean(scene_probs[:, idx])
            weather_results[name] = "True" if avg > 0.6 else "False"

        # 4. 处理 ramp, tunnel, station, rightT：连续5帧 > 0.6 → 存在
        continuous_conditions = ['ramp', 'tunnel', 'station', 'rightT']
        continuous_indices = [6, 7, 8, 9]
        continuous_results = {}

        for name, idx in zip(continuous_conditions, continuous_indices):
            exists = False
            count = 0
            for prob in scene_probs[:, idx]:
                if prob > 0.5:
                    count += 1
                    if count >= 1:
                        exists = True
                        break
                else:
                    count = 0
            continuous_results[name] = "True" if exists else "False"

        class_name = utils.camel_to_snake(self.__class__.__name__)

        return {
            class_name: {
                "street": street_final_name,
                "day_night": day_night_label,
                "weather_results": weather_results,
                "continuous_conditions": continuous_results
            }
        }

