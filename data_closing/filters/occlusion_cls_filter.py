import os
import glob
import os
import cv2
from tqdm import tqdm
import json

from ..registry import FILTER
from .abc_filter import ABCFilter
from ..core import utils
from filterpy.kalman import KalmanFilter
import numpy as np


@FILTER.register_module()
class AbnormalSceneFilter:
    """
    Occlusion scene detection filter.

    Attributes:
        neg_thr (float): Threshold
        abnormal_count_thre (int): Abnormal frame count threshold

    Returns:
        string + bool
    """
    def __init__(self, neg_thr=0.70,
                 abnormal_count_thre = 20,
                 *args, **kwargs):

        self.neg_thr = neg_thr
        self.abnormal_count_thre = abnormal_count_thre

    def apply(self, data):
        abnormal_count = 0
        have_abnormal_scene = False
        scene_abnormal_list = []
        scene_cnn_results = data["extractor_results"]["det_abnormal_extractor"]
        for idx, item in enumerate(scene_cnn_results):
            scene_probs = item.get('abnormal_scene_results')
            scene_abnormal_list.append(scene_probs)
        scene_probs = np.array(scene_abnormal_list)
        for scene in scene_probs:
            if scene >self.neg_thr:
                abnormal_count += 1

        if abnormal_count > self.abnormal_count_thre:
            have_abnormal_scene = True

        return {
            utils.camel_to_snake(
                self.__class__.__name__): {
                "have_abnormal_scene": have_abnormal_scene}}
