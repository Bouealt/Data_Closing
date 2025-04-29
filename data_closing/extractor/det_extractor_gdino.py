import os
import cv2
import numpy as np
from typing import Dict, List, Optional, Any
from mmdet.apis import DetInferencerADAS as DetInference

from .abc_extractor import ABCExtractor
from ..utils.classes_utils import ClassesParser, classes_to_prompt, prompt_to_classes
from ..utils.mm_utils import load_video
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger


@EXTRACTOR.register_module()
class DetGdinoExtractor(ABCExtractor):
    LOAD_FUNC = load_video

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
        """
        Apply GDINO extraction on the input data.

        Args:
            data (Dict): Input data including metainfo and parsed headers.

        Returns:
            Dict: Detection result wrapped with extractor name.
        """
        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]
        parsed_headers = data.get("parsed_headers", {})
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser")
        det_headers = parsed_headers.get("det_header_parser")
        # logger.info(metainfo)

        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            logger.error(f"[Extractor/det_gdino] Failed to open video file: {video_file}")
            return {"det_gdino": []}

        idx = 0
        results = []
        while (ret := cap.read()) and ret[0]:
            frame = ret[1]
            frame_result = self._infer(frame)
            results.append({
                "det_roi": frame_result,
                "frame_id": idx
            })
            idx += 1

        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }

    def _infer(self, img: np.ndarray):
        """处理当帧图片

        Args:
            img (np.ndarray): cv2 读取的图片 [H, W, C]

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
        # 转换成 xywh 格式
        bboxes[:, [2, 3]] = bboxes[:, [2, 3]] - bboxes[:, [0, 1]]
        scores = scores[valid_index]
        label_names: List[str] = [label_names[i]
                                  for i, is_valid in enumerate(valid_index) if is_valid]
        label_idx = pred.pred_instances.labels.cpu().numpy()[valid_index]
        det_roi_results = []
        for bbox, score, label_name, label_idx in zip(bboxes, scores, label_names, label_idx):
            # 和 .parsed_headers.det_header_parser 尽量一致的输出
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


@EXTRACTOR.register_module()
class DetGDINOVPTExtractor(ABCExtractor):
    LOAD_FUNC = load_video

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
        # self._inference = DetInference(
        #     model=self._config_path,
        #     weights=self._checkpoint_path,
        #     device=self._device,
        #     show_progress=(log_level == "trace" or log_level == "debug"),
        # )

        logger.info(f"[Extractor/det_gdino] prompt: {self._prompt}")

    def apply(self, data):
        """
        Apply GDINO extraction on the input data.

        Args:
            data (Dict): Input data including metainfo and parsed headers.

        Returns:
            Dict: Detection result wrapped with extractor name.
        """
        logger.error('xxxxxxxxxxxxxxxxxx')
        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]
        parsed_headers = data.get("parsed_headers", {})
        aeb_headers: Optional[List[Dict[str, Any]]] = parsed_headers.get("aeb_header_parser")
        det_headers = parsed_headers.get("det_header_parser")
        logger.info(metainfo)

        # Placeholder for processing logic
        have_cyclist_crossing = False  # TODO: inference + logic

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                "det_gdino": have_cyclist_crossing
            }
        }

    def _infer(self) -> List:
        raise NotImplementedError
