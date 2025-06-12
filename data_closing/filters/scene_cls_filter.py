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
    """
    Scene classification filter.

    Args:
        street_names (List): Valid street type categories
        scene_names (List): Valid scene type categories

    Returns:
        string + bool
    """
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

        scene_probs = np.array(scene_probs_list)
        street_probs = np.array(street_probs_list)

        street_avg = np.mean(street_probs, axis=0)
        street_final_idx = np.argmax(street_avg)
        street_final_name = self.street_names[street_final_idx]

        day_night_avg = np.mean(scene_probs[:, 0])
        day_night_label = "night" if day_night_avg > 0.5 else "day"

        weather_conditions = ['fog', 'rain', 'strongL', 'wet', 'snow']
        weather_indices = [1, 2, 3, 4, 5]
        weather_results = {}
        for name, idx in zip(weather_conditions, weather_indices):
            avg = np.mean(scene_probs[:, idx])
            weather_results[name] = "True" if avg > 0.6 else "False"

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

