import re
import torch
from typing import Dict, List, Optional
from loguru import logger

# QWenVL
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
# TODO: QWenVL pathed, reduce input frames, just single thread
from qwen_vl_utils.vision_process import (
    round_by_factor,
    ceil_by_factor,
    floor_by_factor,
    
    FRAME_FACTOR,
    FPS,
    FPS_MIN_FRAMES,
    FPS_MAX_FRAMES
)

from ..abc_extractor import ABCExtractor
from ...registry import EXTRACTOR
from ...core import utils


def make_patched_smart_nframes(use_reduce_frames, cap_frames=375):
    """
    Create a patched smart_nframes function with reduction strategy baked in.

    Args:
        use_reduce_frames (str): Frame reduction strategy, e.g., 'origin', 'reduce:0.5', 'reduce:0.15'.
        cap_frames (int): Upper cap for total_frames, e.g., 375.

    Returns:
        function: Patched smart_nframes function with fixed reduction strategy.
    """
    def patched_smart_nframes(
        ele: dict,
        total_frames: int,
        video_fps: float,
        FPS_MAX_FRAMES: int = FPS_MAX_FRAMES,
        FPS_MIN_FRAMES: int = FPS_MIN_FRAMES,
        FPS: float = FPS,
    ) -> int:
        """
        Compute the number of frames for video model input, supporting reduction.

        Args:
            ele (dict): Video config, supports only one of `fps` or `nframes`.
            total_frames (int): Video total frame count.
            video_fps (float): Video fps.
            FPS_MAX_FRAMES (int): Max frame count for fps mode.
            FPS_MIN_FRAMES (int): Min frame count for fps mode.
            FPS (float): Default fps.

        Returns:
            int: Frame count for model input.

        Raises:
            ValueError: If computed frame count is out of allowed range or strategy not supported.
        """
        reduction = None
        if use_reduce_frames in (None, "origin", "reduce:1.0"):
            reduction = None
        else:
            m = re.match(r"reduce:([0-9.]+)", str(use_reduce_frames))
            if m:
                factor = float(m.group(1))
                if factor >= 1.0:
                    reduction = None
                else:
                    reduction = factor
            else:
                raise ValueError(f"[QwenVL] Unsupported use_reduce_frames: {use_reduce_frames}")
            
        # --------- Nframes computation ----------
        if "nframes" in ele:
            nframes_raw = ele["nframes"]
            nframes = nframes_raw
            if reduction is not None:
                nframes = max(FRAME_FACTOR, int(nframes * reduction))
                logger.warning(
                    f"[QwenVL][patched_smart_nframes] nframes reduction: original={nframes_raw}, reduction={reduction}, result={nframes}"
                )
                nframes = min(nframes, cap_frames)
        else:
            fps = ele.get("fps", FPS)
            min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
            cap_total_frames = min(cap_frames, total_frames)
            logger.warning(
                f"[QwenVL][cap_total_frames] nframes reduction: original={total_frames}, reduction={cap_total_frames}"
            )
            max_frames_inner = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, cap_total_frames)), FRAME_FACTOR)
            nframes_raw = cap_total_frames / video_fps * fps
            nframes = nframes_raw
            if reduction is not None:
                nframes = nframes * reduction
                logger.warning(
                    f"[QwenVL][patched_smart_nframes] nframes reduction: original={nframes_raw}, reduction={reduction}, result={nframes}"
                )
            if nframes > cap_total_frames:
                logger.warning(f"[QwenVL][patched_smart_nframes] nframes[{nframes}] > cap_total_frames[{cap_total_frames}]")
            # Ensure bounds: [min_frames, max_frames_inner, cap_total_frames]
            nframes = min(max(nframes, min_frames), max_frames_inner, cap_total_frames)
            nframes = floor_by_factor(nframes, FRAME_FACTOR)
            nframes = max(FRAME_FACTOR, nframes)  # ensure lower bound

        if not (FRAME_FACTOR <= nframes <= total_frames):
            raise ValueError(
                f"nframes should be in [{FRAME_FACTOR}, {total_frames}], but got {nframes}."
            )
        return int(nframes)

    return patched_smart_nframes


@EXTRACTOR.register_module()
class QwenVlmExtractor(ABCExtractor):
    """Vision–language scene extractor powered by **Qwen2-VL-7B-Instruct**.

    The extractor feeds each instruction in *instructions* to the model
    alongside a down-sampled representation of the full video and returns the
    generated answers.

    Parameters
    ----------
    instructions : list[str] | None, optional
        List of instruction strings. *None* defaults to
        :pyattr:`DEFAULT_INSTRUCTIONS`.
    checkpoint_path : str, optional
        Local path or HF hub identifier of the Qwen2-VL model weights.
        Defaults to ``"./Qwen/Qwen2-VL-7B-Instruct"``.
    device : str, optional
        Device spec (e.g. ``"cuda:0"``). Defaults to first CUDA device.
    version : str, optional
        Optional version tag for logging. If empty, the basename of
        *checkpoint_path* is used.
    **kwargs
        Forwarded to :class:`ABCExtractor`.

    Returns
    -------
    Dict[str, list[str]]
        Mapping from extractor name to a list containing one answer per
        instruction group.
    """
    def __init__(
            self,
            # text: list = ["I have nine questions below, please just pick the answer in brackets after each question to output, 1. Is there a toll booth in the video (True toll booth, False toll booth)? 2. Is there a tunnel in the video (True tunnel, False tunnel)? 3. What is the weather like in the video (sunny, cloudy, rainy, snowy, foggy)? 4. What are the lighting conditions (strong backlighting, low light, street light, oncoming headlights)? 5. What are the road types and conditions (dry road, wet road, snow paved road, city road, highway, urban road, urban village road)?6. What is the approximate time of day in the video (dawn, noon, dusk, night, Uncertain)?7. Are there bus stops in the video (True bus stops, False bus stops)?8. Is there a construction zone in the video (True construction zone, False construction zone)?9. Is there a Loaded tricycles (True loaded tricycles, False loaded tricycles)"],
            text: List[str] = [
                (
                    "I have nine questions below, please just pick the answer in brackets after each question to output, "
                    "1. Is there a toll booth in the video (True toll booth, False toll booth)? "
                    "2. Is there a tunnel in the video (True tunnel, False tunnel)? "
                    "3. What is the weather like in the video (sunny, cloudy, rainy, snowy, foggy)? "
                    "4. What are the lighting conditions (strong backlighting, low light, street light, oncoming headlights)? "
                    "5. What are the road types and conditions (dry road, wet road, snow paved road, city road, highway, urban road, urban village road)? "
                    "6. What is the approximate time of day in the video (dawn, noon, dusk, night, Uncertain)? "
                    "7. Are there bus stops in the video (True bus stops, False bus stops)? "
                    "8. Is there a construction zone in the video (True construction zone, False construction zone)? "
                    "9. Is there a Loaded tricycles (True loaded tricycles, False loaded tricycles))"
                )
            ],
            checkpoint_path: str = "./Qwen/Qwen2-VL-7B-Instruct",
            device: str = "cuda:0",
            version: str = "",
            task_id: str = "aeb",
            extractor_key: Optional[str] = None,
            **kwargs):
        
        super().__init__(
            extractor_key=extractor_key, 
            task_id=task_id,
            device=device,
            version=version)
        
        self._checkpoint_path = checkpoint_path
        self._text = text
        self.min_pixels = 256 * 28 * 28
        self.max_pixels = 1280 * 28 * 28
        
        # NOTE: Setting defined imp to save GPU memory
        # Use extractor-specific reduction strategy (thread/process safe)
        self.reduce_frames = kwargs.get("reduce_frames", "origin")
        self.cap_frames = kwargs.get("cap_frames", 375)
        if self.reduce_frames:
            # NOTE: monkey-patch need to remove `self`
            import qwen_vl_utils.vision_process as vision_module
            vision_module.smart_nframes = make_patched_smart_nframes(self.reduce_frames, self.cap_frames)
        
        self.processor = AutoProcessor.from_pretrained(checkpoint_path, min_pixels=self.min_pixels,
                                                       max_pixels=self.max_pixels)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint_path, torch_dtype=torch.float16, device_map="auto"
        )
        
        self.print_init_info(exclude=[
            "processor",
            "model"
        ])

    def apply(self, data: Dict) -> Dict:
        """
        Apply VLM extraction on the input data.

        Args:
            data (Dict): Input data including metainfo and parsed headers.

        Returns:
            Dict: Detection result wrapped with extractor name.
        """
        metainfo = data["metainfo"]
        video_file = metainfo["video_file"]
        results = []
        question_groups = self._text
        for group_text in question_groups:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": video_file,
                            "max_pixels":  630*480,
                            "fps": 1/2,
                        },
                        {"type": "text", "text": group_text},
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            # Inference: Generation of the output
            generated_ids = self.model.generate(**inputs, max_new_tokens=128)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            results.append(output_text)

        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }