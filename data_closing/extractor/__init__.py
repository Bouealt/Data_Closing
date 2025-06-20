# --- Common modules ---
from .common.qwen_vlm_extractor import QwenVlmExtractor
from .common.gdino_det_extractor import GdinoDetExtractor

# --- AEB modules ---
from .aeb.occlusion_cls_extractor import OcclusionClsExtractor
from .aeb.scene_cls_extractor import SceneClsExtractor
from .aeb.lane_seg_extractor import LaneSegExtractor
from .aeb.lane_ensemble_extractor import LaneEnsembleExtractor

# --- BSD modules ---
# (TODO: add BSD modules)

# --- DMS modules ---
# (TODO: add DMS modules)

# --- other modules ---
# (TODO: other extractor)

__all__ = [
    # Common modules
    "QwenVlmExtractor",         # QWen2.0 Vision-language model-based scene analyzer
    "GdinoDetExtractor",        # GDINO detection inference
    
    # AEB modules    
    "OcclusionClsExtractor",    # Occlusion classifier (camera blocked)
    "SceneClsExtractor",        # Scene classification
    "LaneEnsembleExtractor"     # Inter cost: 20minutes/video (Not recommended)
    "LaneSegExtractor",         # Lane segmentation (Not implemented)

    # BSD / DMS / Other: to be extended
]
