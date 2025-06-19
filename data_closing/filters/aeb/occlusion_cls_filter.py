from typing import Any, Dict, Optional, List
import numpy as np

from ...registry import FILTER
from ..abc_filter import ABCFilter
from ...core import utils


@FILTER.register_module()
class OcclusionClsFilter(ABCFilter):
    """
    Detects abnormal (occlusion) scenes based on frame-level abnormality probability.

    This filter aggregates per-frame abnormal probability outputs and triggers a video-level
    abnormal flag if the number of abnormal frames exceeds a given threshold.

    Returns:
        {"occlusion_cls_filter": {"have_occlusion_cls": True}}
    """

    DEFAULT_FILTER_KEY = utils.filter_class_to_snake_key("OcclusionClsFilter")

    def __init__(
        self,
        task_id : str = "aeb",
        filter_key: Optional[str] = None,
        model_source: str = "occlusion_cls_extractor",
        min_frames: int = 20,
        occ_threshold: float = 0.70,
        *args,
        **kwargs
    ):
        """
        Initializes the scene abnormality filter.

        Args:
            task_id (str, optional): Task identifier. Defaults to "aeb".
            filter_key (str, optional): Output key for the result dict. If None, uses DEFAULT_FILTER_KEY.
            model_source (str, optional): Key for the abnormal extractor results. Defaults to "occlusion_cls_extractor".
            min_frames (int, optional): Minimal count of abnormal frames required to trigger a scene-level abnormal flag. Defaults to 20.
            occ_threshold (float, optional): Probability threshold for considering a frame as abnormal. Defaults to 0.70.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.
        """
        super().__init__(filter_key=filter_key or self.DEFAULT_FILTER_KEY, task_id=task_id)
        self.model_source = model_source
        self.occ_threshold = occ_threshold
        self.min_frames = min_frames
        
        self.print_init_info()

    def apply(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Applies the abnormal scene filter to the input data.

        Args:
            data (Dict[str, Any]): Input dict containing extractor results.

        Returns:
            Dict[str, Any]: Example: {'abnormal_scene_filter': {'have_abnormal_scene': bool}}
        """
        extractor_results = data.get("extractor_results", {})
        scene_cnn_results = extractor_results.get(self.model_source, None)

        abnormal_count = 0

        # Handle extractor absence gracefully
        if not scene_cnn_results:
            return {
                utils.camel_to_snake(self.__class__.__name__): {
                    self.filter_key: False
                }
            }

        # Parse abnormal probabilities (list of dict or float)
        scene_abnormal_list: List[float] = []
        for idx, item in enumerate(scene_cnn_results):
            if isinstance(item, dict):
                scene_prob = item.get('pred_scores', None)
                if scene_prob is not None:
                    scene_abnormal_list.append(float(scene_prob[1]))
            elif isinstance(item, (float, int)):
                scene_abnormal_list.append(float(item))

        # Vectorized abnormal frame counting
        scene_probs = np.array(scene_abnormal_list)
        abnormal_count = int(np.sum(scene_probs > self.occ_threshold))
        have_abnormal_scene = abnormal_count >= self.min_frames

        return {
            utils.camel_to_snake(self.__class__.__name__): {
                self.filter_key: have_abnormal_scene
            }
        }
