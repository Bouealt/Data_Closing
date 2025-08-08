import cv2
import tqdm
import torch
import numpy as np
from typing import Dict, Optional
from loguru import logger

from .scene_cls_model.model import ClassifyNet_brach1
from ..abc_extractor import ABCExtractor
from ...core import utils
from ...registry import EXTRACTOR


@EXTRACTOR.register_module()
class SceneClsExtractor(ABCExtractor):
    """
    Scene classification feature extractor for traffic scenarios (AEB perspective).

    This extractor performs dual-branch classification to identify:
    - Street type (e.g., 'city', 'highway', 'parking', 'gas', 'country', 'underground_parking')
    - Scene attributes (e.g., 'day_night', 'fog', 'rain', 'strongL', 'wet', 'snow', 'ramp', 'tunnel', 'rightT', 'station')

    It is used to enhance perception context in autonomous driving systems,
    and assists downstream modules like routing, behavior prediction, or safety control.

    Attributes:
        street_names (List[str]): List of street environment category names.
        scene_names (List[str]): List of scene condition category names.
        small_model (nn.Module): Loaded dual-branch classification model.
        small_insize_w (int): Model input width.
        small_insize_h (int): Model input height.
        _checkpoint_path (str): Path to the checkpoint file.

    Returns:
        List[Dict[str, Any]]: Classification results per frame.
    """
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda:0",
        version: str = "",
        task_id: str = "",
        extractor_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Initializes the scene classification extractor.

        Args:
            checkpoint_path (str): Path to the model checkpoint file.
            device (str, optional): Device for model inference (e.g., 'cuda:0', 'cpu'). Defaults to "cuda:0".
            version (str, optional): Version identifier for the extractor. Defaults to "".
            task_id (str, optional): Task identifier string. Defaults to "".
            extractor_key (str, optional): Key for the result dict. Defaults to None.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(
            extractor_key=extractor_key, 
            task_id=task_id,
            device=device,
            version=version)

        self.street_names = ['city', 'highway', 'parking', 'gas', 'country', 'underground_parking'] # softmax
        self.scene_names = ['day_night', 'fog', 'rain', 'strongL', 'wet', 'snow', 'ramp', 'tunnel', 'rightT', 'station'] # sigmoid
        self._checkpoint_path = checkpoint_path
        self.small_model = ClassifyNet_brach1(base_channel=20, num_classes_scene=len(self.scene_names),
                                         num_classes_street=len(self.street_names), is_train=True)
        self.small_model.load_state_dict(torch.load(self._checkpoint_path , map_location='cpu'))
        self.small_model.cuda().eval()
        self.small_insize_w, self.small_insize_h = 144, 96
        
        self.print_init_info(exclude=[
            "small_model"
        ])

    def apply(self, data: Dict) -> Dict:
        """
        Runs the scene and street type classifier on a video.

        Args:
            data (Dict): Input data dict. Must include:
                - metainfo['video_file']: Video file path.

        Returns:
            Dict: Output dict, where key is the extractor name, value is a list of per-frame classification results.
                  Format:
                  {
                      "scene_cls_extractor": [
                          [
                              {
                                  "pred_scores": [scene_probs, street_probs],  # List[List[float]]
                                  "pred_label": ["street", "scene"],          # List[str]
                                  "pred_score": [-1, -1],                     # List[float], placeholder
                                  "pred_class": ["", ""],                     # List[str], placeholder
                                  "output_names": [street_names, scene_names],# List[List[str]]
                                  "frame_id": int,
                                  "version": str,
                              },
                              ...
                          ]
                      ]
                  }
        """

        video_path = data["metainfo"]["video_file"]

        expected_indices = sorted(self.extract_frame_indices(data))
        if not expected_indices:
            logger.error(f"[{self.extractor_key}] Failed to parse expected_indices")
            return {utils.camel_to_snake(self.__class__.__name__): []}

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"[{self.extractor_key}] Failed to open video file: {video_path}")
            return {utils.camel_to_snake(self.__class__.__name__): []}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected_indices[-1] >= total_frames:
            logger.error(f"[{self.extractor_key}] Frame index exceeds total frame count")
            cap.release()
            return {utils.camel_to_snake(self.__class__.__name__): []}

        idx = 0
        ptr = 0

        results = []
        with utils.nesting_tqdm(desc=f"[{self.__class__.__name__}] Processing frames", total=total_frames) as pbar:
            while cap.grab():
                if ptr >= len(expected_indices):
                    break
                if idx == expected_indices[ptr]:
                    ret, frame = cap.read()
                    if ret:
                        pred_scene_small, pred_street_small = self._infer_model(self.small_model, frame, self.small_insize_w, self.small_insize_h)
                        pred_scene_small = [round(float(pred_score), 3) for pred_score in pred_scene_small[0]]
                        pred_street_small = [round(float(pred_score), 3) for pred_score in pred_street_small[0]]
                        results.append({
                            "pred_scores": [pred_scene_small, pred_street_small],
                            'pred_label': ["scene", "street"],
                            'pred_score': [-1, -1],
                            'pred_class': ["", ""],
                            'output_names': [self.scene_names, self.street_names],

                            "frame_id": idx,
                            "version": self.version,
                        })
                        ptr += 1
                pbar.update(1)
                idx += 1
        cap.release()
        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _infer_model(self, in_model, frame, in_w, in_h):
        """
        Performs forward pass on a single frame and returns predicted probabilities.

        Args:
            in_model (nn.Module): Dual-branch classification model.
            frame (np.ndarray): Input frame in BGR format (H, W, 3).
            in_w (int): Width for model input.
            in_h (int): Height for model input.

        Returns:
            Tuple[List[float], List[float]]: scene_probs, street_probs for the frame.
        """
        mean = (117, 117, 117)
        input = cv2.resize(frame, (in_w, in_h))
        input = input.astype(np.float32)
        input -= mean
        input = input.transpose(2, 0, 1)
        input = torch.from_numpy(input)
        input = input.unsqueeze(0)
        input = input.cuda()

        with torch.no_grad():
            pred_scene, pred_street = in_model(input) # sigmoid, softmax
        return pred_scene.cpu().numpy().tolist(), pred_street.cpu().numpy().tolist()