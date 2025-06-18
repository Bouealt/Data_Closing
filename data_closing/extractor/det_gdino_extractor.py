import os
import cv2
import numpy as np
from typing import Dict, List, Optional, Any
from mmdet.apis import DetInferencerADAS as DetInference

from .abc_extractor import ABCExtractor
from ..utils.classes_utils import ClassesParser, classes_to_prompt, prompt_to_classes
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger



@EXTRACTOR.register_module()
class DetGdinoExtractor(ABCExtractor):
    """
    Object detection feature extractor based on GDINO model.

    Args:
        config_path (str): Path to model configuration file
        checkpoint_path (str): Path to pre-trained model weights
        prompt (str): Text prompt for detection guidance
        classes (List[Dict]): List of target detection classes
        pref_score_thr (float): Confidence threshold for preferred classes
        device (str): Computation device (CPU/GPU)

    Returns:
            List: det_roi_results
    """
    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        prompt: str,
        classes: List[Dict],
        pref_score_thr: float = 0.3,
        device: str = "cuda:0",
        **kwargs
    ) -> None:

        self._config_path = config_path
        self._checkpoint_path = checkpoint_path
        self._device: str = device
        self._pref_score_thr = pref_score_thr
        self._classes = ClassesParser(classes)


        # Convert prompt to class list and validate
        self._all_classes = prompt_to_classes(prompt)  # [{'cls_idx': 0, 'cls_name': 'car'}, ...]
        defined_class_names = {cls['cls_name'] for cls in self._all_classes}
        missing = [cls['cls_name'] for cls in classes if cls['cls_name'] not in defined_class_names]
        if missing:
            raise ValueError(
                f"[Extractor/det_gdino] The following class names in prompt are not defined in classes: {missing}")

        # Build class parser and final prompt
        self._prompt = classes_to_prompt(classes)

        # Initialize inference model
        log_level = os.environ.get("LOGURU_LEVEL", "").lower()
        self._inference = DetInference(
            model=self._config_path,
            weights=self._checkpoint_path,
            device=self._device,
            show_progress=(log_level == "trace" or log_level == "debug"),
        )
        logger.info(f"[Extractor/det_gdino] prompt: {self._prompt}")

    def apply(self, data: Dict) -> Dict:
        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]
        parsed_headers = data.get("parsed_headers", {})
        expected_indices = self.extract_frame_indices(data)
        expected_indices = sorted(expected_indices)


        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            logger.error(f"[Extractor/det_gdino] Failed to open video file: {video_file}")
            return {"det_gdino": []}
        cap_total_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected_indices[-1] >= cap_total_frame_count:
            logger.error(
                f"[Extractor/det_gdino] max frame index from raw json file is greater than mp4 file, maybe something wrong occurs")
            return {"det_gdino": []}
        idx = 0
        results = []
        with utils.nesting_tqdm(desc=f"[{self.__class__.__name__}] processing",
                                total=cap_total_frame_count) as pbar:
            while cap.grab():
                if len(expected_indices) == 0:
                    break
                if expected_indices[0] == idx:
                    if (ret := cap.retrieve()) and ret[0]:
                        frame = ret[1]
                        frame_result = self._infer(frame)
                        results.append({
                            "det_roi": frame_result,
                            "frame_id": idx
                        })
                    expected_indices.pop(0)
                pbar.update(1)
                idx += 1

        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _infer(self, img: np.ndarray):
        """
        Args:
            img (np.ndarray): cv2 [H, W, C]

        Returns:
            List:
        """
        texts = tuple([s.strip() for s in self._prompt.strip(".").split(".")])
        input_dict = {
            "text": texts,
            "img": img,
            "custom_entities": False
        }
        chunked_data = self._inference._get_chunk_data([input_dict], 1)
        ori_imgs, data = self._inference.collate_fn(next(chunked_data))
        preds = self._inference.forward(data)
        pred = preds[0]
        results_dict = {'predictions': [], 'visualization': []}
        bboxes = pred.pred_instances.bboxes.cpu().numpy()
        scores = pred.pred_instances.scores.cpu().numpy()
        label_names = pred.pred_instances.label_names
        valid_index = scores > self._pref_score_thr
        bboxes = bboxes[valid_index]
        # transform xywh
        bboxes[:, [2, 3]] = bboxes[:, [2, 3]] - bboxes[:, [0, 1]]
        scores = scores[valid_index]
        label_names: List[str] = [label_names[i]
                                  for i, is_valid in enumerate(valid_index) if is_valid]
        label_idx = pred.pred_instances.labels.cpu().numpy()[valid_index]
        det_roi_results = []
        for bbox, score, label_name, label_idx in zip(bboxes, scores, label_names, label_idx):
            # .parsed_headers.det_header_parser same output
            det_roi_results.append({
                "x": int(bbox[0]),
                "y": int(bbox[1]),
                "w": int(bbox[2]),
                "h": int(bbox[3]),
                "score": float(score),
                "clz_idx": int(label_idx),
                "clz_name": label_name,
                "attr": 0
            })
        return det_roi_results
