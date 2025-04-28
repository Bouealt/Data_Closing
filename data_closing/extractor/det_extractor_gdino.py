import os
from typing import Dict, List, Optional, Any
from mmdet.apis import DetInferencerADAS as DetInference

from .abc_extractor import ABCExtractor
from ..utils.classes_utils import ClassesParser, classes_to_prompt, prompt_to_classes
from ..utils.mm_utils import load_video
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger


@EXTRACTOR.register_module()
class DetGDINOExtractor(ABCExtractor):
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
            raise ValueError(f"[Extractor/det_gdino] The following class names in prompt are not defined in classes: {missing}")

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
            raise ValueError(f"[Extractor/det_gdino] The following class names in prompt are not defined in classes: {missing}")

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