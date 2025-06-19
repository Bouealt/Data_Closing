import cv2
from typing import Dict, List, Any, Optional
from loguru import logger

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

from .occlusion_cls_model.model import BaiduNetOcc, Resize, Compose, ToTensor
from ..abc_extractor import ABCExtractor
from ...core import utils
from ...registry import EXTRACTOR

@EXTRACTOR.register_module()
class OcclusionClsExtractor(ABCExtractor):
    """
    Occlusion classification extractor for AEB forward-facing camera scenes.

    This extractor determines whether the camera view is occluded by elements such as:
    - fog
    - dirt
    - water stains
    - physical covers (e.g., stickers, bags)

    It is primarily used for:
    - Filtering abnormal video frames during preprocessing
    - Triggering alerts or early warnings in downstream driving systems

    Notes:
        class_idx = 0 → Camera is not occluded
        class_idx = 1 → Camera is occluded
    """
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda:0",
        version: str = "",
        task_id: str = "aeb",
        extractor_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Initializes the AEBS lane segmentation extractor.

        Args:
            checkpoint_path (str): Path to the lane segmentation model weights.
            device (str, optional): Computation device to use (e.g., "cuda:0", "cpu"). Defaults to "cuda:0".
            version (str, optional): Optional version string for the model or extractor. Defaults to "".
            task_id (str, optional): Task identifier (e.g., "aeb"). Defaults to "aeb".
            extractor_key (str, optional): Output key for extractor results. If None, will be auto-generated.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(
            extractor_key=extractor_key, 
            task_id=task_id,
            device=device,
            version=version)
        
        """
        Initializes the occlusion classification extractor.

        Args:
            checkpoint_path (str): Path to the occlusion classification model weights.
            device (str, optional): Computation device (e.g., "cuda:0", "cpu"). Defaults to "cuda:0".
            version (str, optional): Optional version string for the extractor. Defaults to "".
            task_id (str, optional): Task identifier (e.g., "aeb"). Defaults to "aeb".
            extractor_key (str, optional): Output key for extractor results. If None, auto-generated.
            **kwargs: Additional keyword arguments.
        """
                
        self._checkpoint_path = checkpoint_path
        # Load pretrained occlusion detection model        
        self._model = BaiduNetOcc(num_classes=2, training=False)
        self._model.load_state_dict(torch.load(self._checkpoint_path, map_location='cpu')['net'])
        self._model.to(self.device).eval()
        self._output_names = ["non_occ_prob", "occ_prob"]

        # Define preprocessing
        self._resize = Resize((128, 128))
        self.transform_to_net = Compose(ToTensor())
        
        self.print_init_info(exclude=["_model", "transform_to_net"])

    def apply(self, data: Dict) -> Dict:
        """
        Applies occlusion classification to a video.

        Args:
            data (Dict): Input data dictionary. Must contain 'metainfo' with key 'video_file'.

        Returns:
            Dict: Dictionary with extractor key and list of frame-wise classification results.
                  Format: {extractor_key: List[Dict]}
        """
        video_path = data["metainfo"]["video_file"]
        results = self._inference_video(video_path)
        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _inference_video(self, video_path: str) -> List[Dict[str, Any]]:
        """
        Performs frame-wise occlusion classification on a video file.

        Args:
            video_path (str): Path to the input video file.

        Returns:
            List[Dict[str, Any]]: List of results per frame, each dict includes:
                - pred_scores (np.ndarray): Raw model output for both classes [non_occluded, occluded].
                - pred_label (int): Predicted class index (0: non-occluded, 1: occluded).
                - pred_score (float): Confidence of the predicted class.
                - pred_class (str): Predicted class name ("non_occ_prob" or "occ_prob").
                - output_names (List[str]): Names of output classes.
                - frame_id (int): Frame index.
                - version (str): Model version string.
        """
        frame_id = 0
        results = []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"[{self.extractor_key}] Failed to open video: {video_path}")
            return results

        with torch.no_grad():
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                resized = self._resize({'img': frame})['img']
                tensor = self.transform_to_net(resized).unsqueeze(0).to(self.device)

                pred_scores = self._model(tensor)
                pred_scores = F.softmax(pred_scores, dim=1).cpu().numpy()[0]
                
                pred_score = round(float(np.max(pred_scores)), 3)
                pred_label = int(np.argmax(pred_scores))
                # just one branch
                results.append({
                    'pred_scores': [round(float(item), 3) for item in pred_scores],
                    'pred_label': pred_label,
                    'pred_score': pred_score,
                    'pred_class': self._output_names[pred_label],
                    
                    'output_names': self._output_names,
                    'frame_id': frame_id,
                    'version': self.version,
                })
                frame_id += 1

        cap.release()
        return results
