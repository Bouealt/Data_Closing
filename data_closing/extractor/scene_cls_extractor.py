import os
import cv2
import tqdm
import torch
import numpy as np
from typing import Dict, List, Optional, Any

from .scene_cls_model.Classify_nets import ClassifyNet_brach1
from .abc_extractor import ABCExtractor
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger


@EXTRACTOR.register_module()
class DetSceneExtractor(ABCExtractor):
    """
    Scene classification feature extractor for traffic scenarios.

    Args:
        checkpoint_path (str): Path to scene classification model weights
        device (str): Computation device (CPU/GPU)
        
    Returns:
        List: model results
    """
    def __init__(
        self,
        checkpoint_path: str = '/defaultShare/data_closing/models/recognizer/adas_scene_v1.0_classify_v1.0.pth',
        device: str = "cuda:0",
        **kwargs
    ) -> None:

        self.version_name = 'scene_20240509'
        self.street_names = ['city', 'highway', 'parking', 'gas', 'country', 'underground_parking']
        self.scene_names = ['day_night', 'fog', 'rain', 'strongL', 'wet', 'snow', 'ramp', 'tunnel', 'rightT', 'station']
        self._checkpoint_path = checkpoint_path
        self._device: str = device
        self.small_model = ClassifyNet_brach1(base_channel=20, num_classes_scene=len(self.scene_names),
                                         num_classes_street=len(self.street_names), is_train=True)
        self.small_model.load_state_dict(torch.load(self._checkpoint_path , map_location='cpu'))
        self.small_model.cuda().eval()
        self.small_insize_w, self.small_insize_h = 144, 96

    def apply(self, data):
        video_path = data["metainfo"]["video_file"]
        vc = cv2.VideoCapture(video_path)
        frames_count = vc.get(cv2.CAP_PROP_FRAME_COUNT)
        video_frame_res_lst = []
        results = []
        for i in tqdm.tqdm(range(int(frames_count))):
            try:
                ret, frame = vc.read()
            except:
                continue
            if not ret:
                continue

            pred_scene_small, pred_street_small = self._infer_model(self.small_model, frame, self.small_insize_w, self.small_insize_h)
            video_frame_res_lst.append({"frame_id":i, "street_results": pred_street_small[0],  "scene_results": pred_scene_small[0]})
        vc.release()
        results.append(video_frame_res_lst)
        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _infer_model(self, in_model, frame, in_w, in_h):
        mean = (117, 117, 117)
        input = cv2.resize(frame, (in_w, in_h))
        input = input.astype(np.float32)
        input -= mean
        input = input.transpose(2, 0, 1)
        input = torch.from_numpy(input)
        input = input.unsqueeze(0)
        input = input.cuda()

        with torch.no_grad():
            pred_scene, pred_street = in_model(input)
            scene_np = np.round(pred_scene.cpu().numpy(), 2)
            street_np = np.round(pred_street.cpu().numpy(), 2)
        return scene_np.tolist(), street_np.tolist()