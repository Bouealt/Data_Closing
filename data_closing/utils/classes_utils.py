"""
classes_utils.py
===============

Utility functions and classes for handling object class information, prompts, label mapping,
and bounding box adjustments in detection/classification pipelines.

This module provides helpers to:
    - Parse and convert between class lists and prompt strings.
    - Clean and normalize label names for robust comparison.
    - Validate and filter target class names against allowed sets.
    - Adjust bounding boxes for specific categories (e.g., use bottom 1/3).
    - Maintain flexible class mappings for multiple task domains (AEB, DMS, etc.).

Classes:
    - ClassesParser: Parses class and attribute indices to class/attribute names.
    - ClassesMap: Provides class name normalization and mapping across tasks.

Functions:
    - classes_to_prompt: Convert class list to a prompt string.
    - prompt_to_classes: Parse prompt string back to class dicts.
    - clean_label_name: Clean and normalize a label name for comparison.
    - validate_target_classes: Validate/filter class names against defaults.
    - adjust_bbox_bottom_third: Adjusts box to bottom third for specified categories.

Typical usage example:
    >>> from classes_utils import classes_to_prompt, ClassesMap
    >>> prompt = classes_to_prompt([{"cls_idx": 0, "cls_name": "car"}])
    >>> mapper = ClassesMap(task_id='aeb')
    >>> norm_name = mapper.map_class('car reg')
"""

import re
from typing import List, Dict, Union, Tuple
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


def clean_label_name(name: str) -> str:
    """
    Clean and normalize a label name by removing parentheses and replacing underscores.

    This function is used to preprocess class label names output by detection models,
    such as GDINO, to ensure consistent formatting for comparison and mapping.

    Processing steps:
        1. Remove any substrings within parentheses (e.g., 'car(big)' -> 'car').
        2. Replace all underscores '_' with spaces.
        3. Remove any duplicate spaces (e.g., 'car  reg' -> 'car reg').

    Args:
        name (str): The original label name to be cleaned.

    Returns:
        str: The cleaned label name.
    """
    name = re.sub(r'\(.*\)', '', name)
    name = re.sub(r'_', ' ', name)
    name = re.sub(r'  ', ' ', name)
    return name


def validate_target_classes(target_classes, default_classes, logger_tag=""):
    """
    Validate and filter target_classes, removing unsupported values and issuing warnings if needed.

    Args:
        target_classes (list or None): List of user-specified class names, or None to use all defaults.
        default_classes (list or tuple): Supported class names.
        logger_tag (str): Tag or class name to use in warning messages.

    Returns:
        list: List of valid class names present in default_classes.

    Raises:
        None. Issues a logger.warning if unsupported class names are provided.
    """
    if target_classes is None:
        return list(default_classes)
    default_set = set(default_classes)
    valid_classes = [cls for cls in target_classes if cls in default_set]
    invalid_classes = [cls for cls in target_classes if cls not in default_set]
    if invalid_classes:
        logger.warning(
            f"{logger_tag} Some target_classes are not recognized and will be ignored: {invalid_classes}. "
            f"Supported classes are: {list(default_classes)}"
        )
    return valid_classes


def adjust_bbox_bottom_third(
    cls_name: str, 
    x: Union[int, float], 
    y: Union[int, float], 
    w: Union[int, float], 
    h: Union[int, float]
) -> Tuple[Union[int, float], Union[int, float], Union[int, float], Union[int, float]]:
    """
    Adjusts the detection bounding box to match the bottom 1/3 region used on the device for specific classes.

    This function is designed to align the detection results from a large model with the actual
    cropping behavior on the edge device, which uses only the bottom one-third of the original box
    for certain object categories.

    Args:
        cls_name (str): The class name of the detected object.
        x (float or int): X-coordinate of the top-left corner of the bounding box.
        y (float or int): Y-coordinate of the top-left corner of the bounding box.
        w (float or int): Width of the bounding box.
        h (float or int): Height of the bounding box.

    Returns:
        tuple: A tuple containing the adjusted bounding box coordinates and dimensions (x, y, w, h).
            - x (float or int): Unchanged.
            - y (float): Updated to be the top of the bottom 1/3 section, i.e., y + (2/3) * h.
            - w (float or int): Unchanged.
            - h (float): Set to 1/3 of the original height.

    Note:
        AEB Board detection model: Only the following classes are adjusted:
        http://192.168.80.89/rm_ai_group5/data_closing/issues/4
        ['car_front', 'car_big_front', 'car_reg', 'car_big_reg', 'tricycle_reg']
        For all other classes, the original bounding box is returned unchanged.
    """
    target_classes = {
        'car_front', 'car_big_front', 'car_reg', 'car_big_reg', 'tricycle_reg'
    }

    
    cls_key = cls_name.lower().replace(" ", "_")
    if cls_key in target_classes:
        new_y = y + (2.0 / 3.0) * h
        new_h = h / 3.0
        return type(x)(x), type(y)(new_y), type(w)(w), type(h)(new_h)
    
    return x, y, w, h


class ClassesMap:
    """
    Class name mapping utility supporting multiple tasks.

    Provides class name normalization based on the specified task_id,
    supporting default mappings for different tasks such as 'aeb' and 'dms'.

    Attributes:
        task_id (str): The task identifier ('aeb', 'dms', etc.).
        _map_class (dict): The class mapping dictionary for the current task.

    Example:
        >>> mapper = ClassesMap(task_id='aeb')
        >>> mapper.map_class('car reg')
        'car_reg'
        >>> dms_mapper = ClassesMap(task_id='dms')
        >>> dms_mapper.map_class('eye_close')
        'fatigue'
    """

    # Default mappings for supported tasks
    DEFAULT_MAPS = {
        "aeb": {
            # 2025.06.30 add
            "pedestrian": "person",
            "person_o": "person",
            "car reg": "car_reg",
            "car big reg": "car_big_reg",
            "car front": "car_front",
            "car big front": "car_big_front",
            "tricycle reg": "tricycle_reg",
            "zebra crossing": "zebra_crossing",
            
            # 2025.07.09 add
            "van reg": "van_reg",
            "van front": "van_front",
            "tricycle reg": "tricycle_reg",
            "two wheeler": "two_wheeler",
            "light_share0": "traffic_light",
            "light_share": "traffic_light",
            
            "sign_upspeed_round": "traffic_sign",
            "sign_upspeed_square": "traffic_sign",
            "sign_stop": "traffic_sign",
            "sign_height": "traffic_sign",
            "sign_indicate": "traffic_sign",
            
            "trafficlight": "traffic_light",
            "trafficsign": "traffic_sign",
            
            "licence": "license"
        },
        "dms": {
            "face": "face",
            "hand": "hand",
            "head": "head",
            "body": "body",
            
        },
        "dsc": {
            # TODO
        },
        "bsd": {
            # TODO  
        }
    }

    def __init__(self, task_id: str = "aeb", custom_map: dict = None):
        """
        Initializes ClassesMap for a specific task.

        Args:
            task_id (str): The task type, e.g., 'aeb', 'dms'. Defaults to 'aeb'.
            custom_map (dict, optional): Custom mapping to override or add to the default.
        """
        self.task_id = task_id.lower()
        if task_id in self.DEFAULT_MAPS:
            self._map_classes = self.DEFAULT_MAPS[task_id].copy()
        else:
            self._map_classes = {}

        if custom_map:
            self._map_classes.update(custom_map)

    def map_class(self, class_name: str) -> str:
        """
        Maps an input class name to its normalized version.

        Args:
            class_name (str): The input class name.

        Returns:
            str: The normalized class name. If not found, returns the original name.
        """
        return self._map_classes.get(class_name.lower(), class_name)

    def add_mapping(self, original_name: str, target_name: str) -> None:
        """
        Adds or updates a mapping from an original class name to a target name.

        Args:
            original_name (str): The original class name.
            target_name (str): The normalized target class name.
        """
        self._map_classes[original_name] = target_name

    def map_classes(self, class_names: list) -> list:
        """
        Batch maps a list of class names to their normalized versions.

        Args:
            class_names (list): List of input class names.

        Returns:
            list: List of normalized class names.
        """
        return [self._map_classes(name) for name in class_names]
