# import os
# import cv2
# import torch
# import numpy as np
# from typing import Dict, List, Optional, Any
# from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
# from qwen_vl_utils import process_vision_info
# from peft import PeftModel, LoraConfig, TaskType
# 
# from .abc_extractor import ABCExtractor
# from ..utils.mm_utils import load_video
# from ..core import utils
# from ..registry import EXTRACTOR
# 
# from loguru import logger
# 
# @EXTRACTOR.register_module()
# class DetVlmExtractor(ABCExtractor):
#     LOAD_FUNC = load_video
# 
#     def __init__(
#         self,
#         text: str = "I have nine questions below, please just pick the answer in brackets after each question to output, 1. Is there a toll booth in the video (toll booth, no toll booth)? 2. Is there a tunnel in the video (tunnel, no tunnel)? 3. What is the weather like in the video (sunny, cloudy, rainy, snowy, foggy, Uncertain)? 4. What are the lighting conditions (strong backlighting, low light, street light, oncoming headlights)? 5. What are the road types and conditions (dry road, wet road, snow paved road, city road, highway, urban road, urban village road)?6. What is the approximate time of day in the video (dawn, noon, dusk, night, Uncertain)?7. Are there bus stops in the video (bus stops, no bus stops)?8. Is there a construction zone in the video (construction zone, no construction zone)?9. Is there a Loaded tricycles (with loaded tricycles, without loaded tricycles)",
#         checkpoint_path: str = "./Qwen/Qwen2-VL-7B-Instruct",
#         device: str = "cuda:0",
#         **kwargs
#     ) -> None:
#         self.version_name = 'vlm_20250514'
#         self._checkpoint_path = checkpoint_path
#         self._device: str = device
#         self._text = text
#         min_pixels = 256 * 28 * 28
#         max_pixels = 1280 * 28 * 28
#         self.processor = AutoProcessor.from_pretrained(checkpoint_path, min_pixels=min_pixels,
#                                                   max_pixels=max_pixels)
#         self.model = Qwen2VLForConditionalGeneration.from_pretrained(
#             checkpoint_path, torch_dtype=torch.float16, device_map="balanced"
#         )
# 
#         
#     def apply(self, data: Dict) -> Dict:
#         """
#         Apply VLM extraction on the input data.
# 
#         Args:
#             data (Dict): Input data including metainfo and parsed headers.
# 
#         Returns:
#             Dict: Detection result wrapped with extractor name.
#         """
#         metainfo = data["metainfo"]
#         video_file = metainfo["video_file"]
#         results = []
#         messages = [
#             {
#                 "role": "user",
#                 "content": [
#                     {
#                         "type": "video",
#                         "video": video_file,
#                         "max_pixels": 540 * 760,
#                         "fps": 0.5,
#                     },
#                     {"type": "text",
#                      "text": self._text },
#                 ],
#             }
#         ]
# 
#         text = self.processor.apply_chat_template(
#             messages, tokenize=False, add_generation_prompt=True
#         )
# 
#         image_inputs, video_inputs = process_vision_info(messages)
#         inputs = self.processor(
#             text=[text],
#             images=image_inputs,
#             videos=video_inputs,
#             padding=True,
#             return_tensors="pt",
#         )
# 
#         inputs = inputs.to("cuda")
# 
#         # Inference: Generation of the output
#         generated_ids = self.model.generate(**inputs, max_new_tokens=128)
#         generated_ids_trimmed = [
#             out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
#         ]
#         output_text = self.processor.batch_decode(
#             generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
#         )
#         results.append(output_text)
#         return {
#             utils.camel_to_snake(self.__class__.__name__): results
#         }
import os
import cv2
import torch
import numpy as np
from typing import Dict, List, Optional, Any
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel, LoraConfig, TaskType

from .abc_extractor import ABCExtractor
from ..utils.mm_utils import load_video
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger

@EXTRACTOR.register_module()
class DetVlmExtractor(ABCExtractor):
    LOAD_FUNC = load_video

    def __init__(
            self,
            text: list = ["I have nine questions below, please just pick the answer in brackets after each question to output, 1. Is there a toll booth in the video (True toll booth, False toll booth)? 2. Is there a tunnel in the video (True tunnel, False tunnel)? 3. What is the weather like in the video (sunny, cloudy, rainy, snowy, foggy)? 4. What are the lighting conditions (strong backlighting, low light, street light, oncoming headlights)? 5. What are the road types and conditions (dry road, wet road, snow paved road, city road, highway, urban road, urban village road)?6. What is the approximate time of day in the video (dawn, noon, dusk, night, Uncertain)?7. Are there bus stops in the video (True bus stops, False bus stops)?8. Is there a construction zone in the video (True construction zone, False construction zone)?9. Is there a Loaded tricycles (True loaded tricycles, False loaded tricycles)"],
            checkpoint_path: str = "./Qwen/Qwen2-VL-7B-Instruct",
            device: str = "cuda:0",
            **kwargs
    ) -> None:
        self.version_name = 'vlm_20250514'
        self._checkpoint_path = checkpoint_path
        self._device: str = device
        self._text = text
        min_pixels = 256 * 28 * 28
        max_pixels = 1280 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(checkpoint_path, min_pixels=min_pixels,
                                                       max_pixels=max_pixels)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            checkpoint_path, torch_dtype=torch.float16, device_map="balanced"
        )#.to(torch.float32)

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
