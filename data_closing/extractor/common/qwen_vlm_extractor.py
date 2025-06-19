import os
import torch
from typing import Dict, List, Optional

# QWenVL
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from ..abc_extractor import ABCExtractor
from ...registry import EXTRACTOR
from ...core import utils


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