import os
import cv2
import numpy as np
from typing import Dict, List, Optional
from loguru import logger

# gdino infer
from mmdet.apis import DetInferencerADAS as DetInference

from ..abc_extractor import ABCExtractor
from ...registry import EXTRACTOR
from ...utils.classes_utils import classes_to_prompt, prompt_to_classes, clean_label_name, adjust_bbox_bottom_third
from ...core import utils



@EXTRACTOR.register_module()
class GdinoDetExtractor(ABCExtractor):
    """
    GDINO-based object detection extractor.

    This extractor loads a GDINO detector model and performs per-frame inference on videos,
    returning a list of detection results for selected frames.

    Attributes:
        _config_path (str): Path to the model config file.
        _checkpoint_path (str): Path to the model checkpoint.
        _bbox_conf_threshold (float): Score threshold for filtering predictions.
        _all_classes (List[Dict]): All classes as parsed from the detection prompt.
        _prompt (str): Category prompt string for inference.
        prompt_texts (Tuple[str, ...]): Tuple of prompt strings per class.
        label_map (Dict[str, str]): Cleaned label name → original label name mapping.
        _inference (DetInferencerADAS): Underlying MMDetection inference object.
    """
    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        prompt: str,
        classes: List[Dict],
        bbox_conf_threshold: float = 0.3,
        device: str = "cuda:0",
        version: str = "",
        task_id: str = "",
        extractor_key: Optional[str] = None,
        **kwargs
    ) -> None:
        """
        Initializes the GDINO object detection extractor.

        Args:
            config_path (str): Path to the model config file (.py).
            checkpoint_path (str): Path to the model checkpoint file (.pth).
            prompt (str): Category prompt string; selects the subset of categories for detection.
            classes (List[Dict]): List of class dicts (each must have 'cls_idx' and 'cls_name').
            bbox_conf_threshold (float, optional): Detection confidence threshold. Defaults to 0.3.
            device (str, optional): Device on which to run the model (e.g., 'cuda:0'). Defaults to "cuda:0".
            version (str, optional): Optional version string. Defaults to "".
            task_id (str, optional): Task identifier string. Defaults to "".
            extractor_key (str, optional): Optional extractor result dict key.
            **kwargs: Additional keyword arguments.
        
        Raises:
            ValueError: If the prompt contains class names not defined in `classes`.
        """
        super().__init__(
            extractor_key=extractor_key, 
            task_id=task_id,
            device=device,
            version=version)

        self._config_path = config_path
        self._checkpoint_path = checkpoint_path
        self._bbox_conf_threshold = bbox_conf_threshold

        # Validate class consistency between prompt and full classes
        self._all_classes = prompt_to_classes(prompt)  # [{'cls_idx': 0, 'cls_name': 'car'}, ...]
        defined_class_names = {cls['cls_name'] for cls in self._all_classes}
        missing = [cls['cls_name'] for cls in classes if cls['cls_name'] not in defined_class_names]
        if missing:
            raise ValueError(
                f"[{self.extractor_key}] The following class names in prompt are not defined in classes: {missing}")


        # Generate prompt string and prompt_texts used for inference
        self._prompt = classes_to_prompt(classes)
        self.prompt_texts = tuple([s.strip() for s in self._prompt.strip(".").split(" . ")])

        # Create label map to recover original label names from cleaned names (e.g., car_big_reg <-> car big reg)
        self.label_map = {
            clean_label_name(label): label for label in self.prompt_texts
        }
        
        # Setting 
        self.adjust_bbox_bottom_third = kwargs.get("adjust_bbox_bottom_third", False)
        
        
        log_level = os.environ.get("LOGURU_LEVEL", "").lower()
        self._inference = DetInference(
            model=self._config_path,
            weights=self._checkpoint_path,
            device=self.device,
            show_progress=(log_level == "trace" or log_level == "debug"),
        )
        self.print_init_info()

    def apply(self, data: Dict) -> Dict:
        """
        Applies GDINO detector to selected frames in a video.

        Args:
            data (Dict): Input data dictionary. Must contain:
                - metainfo['video_file']: Path to the video file.
                - metainfo['raw_ai_info']: Frame metadata for frame selection.

        Returns:
            Dict: Output dictionary of the form:
                {extractor_key: List[Dict]}
            Where the value is a list of detection result dicts (one per processed frame).

        Raises:
            KeyError: If video file cannot be found in the input data.
            ValueError: If expected frame indices are out of video frame bounds.
        """

        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]

        expected_indices = sorted(self.extract_frame_indices(data))
        if len(expected_indices) < 1:
            logger.error(f"[{self.extractor_key}] Failed to parse expected_indices: {len(expected_indices)}")
            return {self.extractor_key: []}

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            logger.error(f"[{self.extractor_key}] Failed to open video file: {video_file}")
            return {self.extractor_key: []}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if expected_indices[-1] >= total_frames:
            logger.error(
                f"[{self.extractor_key}] max frame index from raw json file exceeds total frame count in video."
            )
            cap.release()
            return {self.extractor_key: []}
        
        idx = 0
        ptr = 0
        results = []

        with utils.nesting_tqdm(desc=f"[{self.__class__.__name__}] processing", total=total_frames) as pbar:
            while cap.grab():
                if ptr >= len(expected_indices):
                    break
                if expected_indices[ptr] == idx:
                    ret, frame = cap.retrieve()
                    if ret:
                        frame_result = self._infer(frame)
                        results.append({
                            "frame_id": idx,
                            "det_roi": frame_result,
                            # NOTE: add version information
                            "version": self.version
                        })
                    ptr += 1
                pbar.update(1)
                idx += 1

        cap.release()
        return {
            self.extractor_key: results
        }


    def _infer(self, img: np.ndarray):
        """
        Performs GDINO detection inference on a single image.

        Args:
            img (np.ndarray): Input image (height, width, 3) in BGR format.

        Returns:
            List[Dict[str, Any]]: List of detection result dicts, each with keys:
                - x (int): Top-left x coordinate of the bounding box.
                - y (int): Top-left y coordinate of the bounding box.
                - w (int): Width of the bounding box.
                - h (int): Height of the bounding box.
                - score (float): Confidence score for the detection.
                - cls_idx (int): Class index.
                - cls_name (str): Class name (original).
                - attr (int): Reserved for attributes (default: 0).
        """
        input_dict = {
            "text": self.prompt_texts,
            "img": img,
            "custom_entities": False
        }
        
        # Parsed data by mmdetection raw api        
        chunked_data = self._inference._get_chunk_data([input_dict], 1)
        _, data = self._inference.collate_fn(next(chunked_data))
        preds = self._inference.forward(data)
        # NOTE: just frame by frame infer
        pred = preds[0]

        bboxes = pred.pred_instances.bboxes.cpu().numpy()
        scores = pred.pred_instances.scores.cpu().numpy()
        label_names = pred.pred_instances.label_names
        labels = pred.pred_instances.labels.cpu().numpy()

        valid_mask = scores > self._bbox_conf_threshold
        bboxes = bboxes[valid_mask]
        scores = scores[valid_mask]
        labels = labels[valid_mask]
        label_names = [label_names[i] for i in np.where(valid_mask)[0]]

        # Convert from (x1, y1, x2, y2) → (x, y, w, h)
        bboxes[:, [2, 3]] -= bboxes[:, [0, 1]]
        
        det_roi_results = []
        for bbox, score, label_name, label_idx in zip(bboxes, scores, label_names, labels):
            # NOTE: The output format is consistent with .parsed_headers.det_header_parser
            # Mapping explanation: DONE(keep consistent)
            #   - board model:     cls_idx, cls_name
            #   - GDINO model:     clz_idx, clz_name-> cls_idx, cls_idx
            x, y, w, h = bbox
            if self.adjust_bbox_bottom_third:
                x, y, w, h = adjust_bbox_bottom_third(
                    cls_name=self.label_map.get(label_name, label_name),
                    x=x, y=y, w=w, h=h
                )
            det_roi_results.append({
                "x": int(x),                                            # Top-left x-coordinate of the bounding box
                "y": int(y),                                            # Top-left y-coordinate of the bounding box
                "w": int(w),                                            # Width of the bounding box
                "h": int(h),                                            # Height of the bounding box
                "score": round(float(score), 3),                        # Confidence score of the detection
                "cls_idx": int(label_idx),                              # Category index (class ID)
                "cls_name": self.label_map.get(label_name, label_name), # fallback to raw label
                "attr": 0                                               # Reserved field for additional attributes (default: 0)
            })
        return det_roi_results