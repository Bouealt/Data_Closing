# CLasses utils

import re
from typing import List, Dict, AnyStr
from loguru import logger

class ClassesParser:
    def __init__(self, classes: List[Dict]):
        self._classes = classes

    def get_class_name(self, cls_idx: int, attr_idx: int) -> str:
        for cls in self._classes:
            if cls['cls_idx'] == cls_idx:
                if 'attr' in cls:
                    for attr in cls['attr']:
                        if attr['attr_idx'] == attr_idx:
                            return attr['attr_name']
                return cls['cls_name']
        raise ValueError(f"Class with cls_idx {cls_idx} and attr_idx {attr_idx} not found.")


def classes_to_prompt(classes: List[Dict]) -> str:
    """
    Convert class list to a prompt string.

    Args:
        classes (List[Dict]): List of class dictionaries with 'cls_name' keys.

    Returns:
        str: Prompt string combining class names.
    """
    prompt = ""
    for class_item in classes:
        cls_name = class_item["cls_name"]
        prompt += f"{cls_name} . "
    return prompt.strip()


def prompt_to_classes(prompt: str) -> List[Dict]:
    """
    Convert a prompt string back to a list of class dictionaries.

    Args:
        prompt (str): Prompt string, e.g. "car . bus . truck ."

    Returns:
        List[Dict]: List of class dicts with 'cls_idx' and 'cls_name'.
    """
    class_names = [cls.strip() for cls in prompt.strip().split('.') if cls.strip()]
    return [{"cls_idx": idx, "cls_name": name} for idx, name in enumerate(class_names)]
