#!/usr/bin/env python
# -*- coding: utf-8 -*-

# ------------------------------------------------------------------------------
# Copyright (c) IO utils. All rights reserved streamax.
# Licensed under the MIT License.
# Created by whongcv(whongcv@gmail.com)
# common_io_utils.py: Common IO general process methods
# ------------------------------------------------------------------------------

import os
import json
import pickle
import hashlib
import pinyin
import xml.etree.ElementTree as ET
from typing import List, Tuple, Union, Optional
from omegaconf import ListConfig
from functools import lru_cache
from loguru import logger


def load_xml(file_path: str) -> Optional[ET.Element]:
    """
    Load and parse an XML file.

    Args:
        file_path (str): Path to the XML file.

    Returns:
        Optional[ET.Element]: Parsed XML root element or None if parsing fails.
    """
    try:
        tree = ET.parse(file_path)
        return tree.getroot()
    except ET.ParseError as e:
        logger.error(f"Failed to parse XML file {file_path}: {e}")
        return None


def load_json(file_path: str) -> dict:
    """
    Load data from a JSON file.

    Args:
        file_path (str): Path to the JSON file.

    Returns:
        dict: Parsed JSON data.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_json(file_path: str, data: dict) -> None:
    """
    Save data to a JSON file.

    Args:
        file_path (str): Path to save the JSON file.
        data (dict): Data to be saved in JSON format.
    """
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


@lru_cache(maxsize=None)
def load_json_cached(file_path: str) -> Optional[dict]:
    """
    Load data from a JSON file with caching support.

    Args:
        file_path (str): Path to the JSON file.

    Returns:
        Optional[dict]: Parsed JSON data or None on failure.
    """
    try:
        return load_json(file_path)
    except Exception as e:
        logger.error(f"Error loading JSON file {file_path}: {e}")
        return None


def load_pickle(file_path: str) -> object:
    """
    Load a serialized object from a pickle file.

    Args:
        file_path (str): Path to the pickle file.

    Returns:
        object: Deserialized Python object.
    """
    with open(file_path, 'rb') as f:
        return pickle.load(f)


def save_pickle(file_path: str, data: object) -> None:
    """
    Save a Python object to a pickle file.

    Args:
        file_path (str): Path to save the pickle file.
        data (object): Python object to serialize.
    """
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)


def load_aitxt(file_path: str) -> List[str]:
    """
    Load lines from an AITXT file.

    Args:
        file_path (str): Path to the AITXT file.

    Returns:
        List[str]: List of stripped text lines.
    """
    with open(file_path, "r", encoding='gbk') as f:
        return [line.strip() for line in f]


def get_file_list(dir_paths: Union[str, List[str]], extensions: Union[str,
                  List[str], Tuple[str, ...]]) -> Tuple[List[str], List[str]]:
    """
    Retrieve file paths and names with specified extensions from directories.

    Args:
        dir_paths (Union[str, List[str]]): Single or multiple root directories.
        extensions (Union[str, List[str]]): File extensions to include.

    Returns:
        Tuple[List[str], List[str]]: List of file paths and corresponding file names.
    """
    if isinstance(dir_paths, ListConfig):
        dir_paths = list(dir_paths)
    if isinstance(dir_paths, str):
        dir_paths = [dir_paths]
    if isinstance(extensions, str):
        extensions = [extensions]

    extensions = [ext.lower() for ext in extensions]

    file_paths, file_names = [], []
    for dir_path in dir_paths:
        if not os.path.isdir(dir_path):
            logger.warning(f"Invalid directory: {dir_path}")
            continue
        for root, _, files in os.walk(dir_path, topdown=False):
            for name in files:
                _, ext = os.path.splitext(name)
                if ext.lower() in extensions:
                    full_path = os.path.join(root, name)
                    file_paths.append(full_path)
                    file_names.append(name)

    return file_paths, file_names


def standardize_file_name(file_name: str) -> Tuple[bool, str]:
    """
    Standardize file name by replacing special and Chinese characters.

    Args:
        file_name (str): Original file name.

    Returns:
        Tuple[bool, str]: Tuple indicating if file name is legal, and standardized name.
    """
    special_chars = "@:.,/=%：，。、"
    remove_chars = "()（） "
    char_replacements = {
        "(": 'elp', ")": 'erp', "（": 'clp', "）": 'crp', " ": 'sp'
    }

    standardized_name = ""
    is_legal = True
    for ch in file_name:
        if '\u4e00' <= ch <= '\u9fff':
            is_legal = False
            standardized_name += pinyin.get(ch, format="strip", delimiter="")
        elif ch in remove_chars:
            is_legal = False
            standardized_name += char_replacements.get(ch, '')
        elif ch in special_chars:
            is_legal = False
            standardized_name += "-"
        else:
            standardized_name += ch

    return is_legal, standardized_name.lower()


def calculate_file_hash(file_path: str,
                        hash_algorithm: str = 'md5',
                        buffer_size: int = 8192 * 10) -> str:
    """
    Compute hash of a file using specified algorithm.

    Args:
        file_path (str): Path to the file.
        hash_algorithm (str): Hash function name (e.g., 'md5', 'sha256').
        buffer_size (int): Size of chunks to read for hashing.

    Returns:
        str: Hex digest of the file hash.
    """
    try:
        hash_func = hashlib.new(hash_algorithm)
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(buffer_size), b''):
                hash_func.update(chunk)
        return hash_func.hexdigest()
    except Exception as e:
        logger.error(f"Failed to calculate hash for {file_path}: {e}")
        return ""
