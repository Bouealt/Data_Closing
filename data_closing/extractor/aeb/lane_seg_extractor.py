from typing import Dict, Optional

from ..abc_extractor import ABCExtractor
from ...core import utils
from ...registry import EXTRACTOR

@EXTRACTOR.register_module()
class LaneSegExtractor(ABCExtractor):
    """
    AEBS Lane Seg Model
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
        
        self._checkpoint_path = checkpoint_path
        
        self.print_init_info()
        
        
    def apply(self, data: Dict) -> Dict:
        """
        Applies lane segmentation extraction to the given video data.

        Args:
            data (Dict): Input data dictionary. Must contain 'metainfo' with key 'video_file'.

        Returns:
            Dict: Dictionary containing segmentation results, formatted as:
                {
                    "lane_seg_extractor": results
                }
            Where 'results' is the output list for the processed video.
        """
        video_path = data["metainfo"]["video_file"]
        results = [{
            "frame_id": -1,
            "seg": {},
            "version": self.version
        }]
        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }
