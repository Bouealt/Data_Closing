import copy
import json
import os
import shutil
import tempfile
from argparse import ArgumentError
from typing import Dict, List, Optional, Union

import yaml
from jsonargparse import (
    ActionConfigFile,
    ArgumentParser,
    Namespace,
    dict_to_namespace,
    namespace_to_dict,
)
from jsonargparse._typehints import ActionTypeHint
from jsonargparse.typing import ClosedUnitInterval, NonNegativeInt, PositiveInt
from loguru import logger


# Global configuration and parser variables
global_cfg: Optional[Namespace] = None
global_parser: Optional[ArgumentParser] = None


def init_configs(args: Optional[List[str]] = None, which_entry: object = None) -> Namespace:
    """
    Initialize the jsonargparse parser and parse configs from one of the following sources:
      1. POSIX-style command line arguments;
      2. Configuration files in YAML (and JSON/Jsonnet supersets);
      3. Environment variables;
      4. Hard-coded defaults.
      
    Args:
        args: List of parameters, e.g., ['--config', 'cfg.yaml']. If None, sys.argv is used.
        which_entry: An optional identifier to indicate which entry to initialize (e.g., extractor or filters).
        
    Returns:
        A Namespace object containing the parsed configuration.
    """
    global global_parser, global_cfg

    parser = ArgumentParser(default_env=True, default_config_files=None)

    # Required but mutually exclusive argument group
    required_group = parser.add_mutually_exclusive_group(required=True)
    required_group.add_argument(
        '--config',
        action=ActionConfigFile,
        help='Path to a data closing basic configuration file.'
    )

    parser.add_argument(
        "--workers", "-w", type=int, default=4, help="Number of workers"
    )

    # Use provided args; if None, default to sys.argv
    parsed_cfg = parser.parse_args(args) if args is not None else parser.parse_args()

    # Update global variables
    global_parser = parser
    global_cfg = parsed_cfg

    return parsed_cfg


def display_config(cfg: Namespace) -> None:
    """
    Display the configuration in a table format for easy debugging and inspection.
    
    Args:
        cfg: The configuration Namespace object.
    """
    import pprint
    from tabulate import tabulate

    table_header = ['key', 'values']
    # Build a table with each key and its formatted value
    config_table = [(k, pprint.pformat(v, compact=True)) for k, v in cfg.items()]
    table = tabulate(config_table, headers=table_header, tablefmt='fancy_grid')
    logger.info("Configuration table:")
    print(table)


def export_config(
    cfg: Namespace,
    path: str,
    format: str = 'yaml',
    skip_none: bool = True,
    skip_check: bool = True,
    overwrite: bool = False,
    multifile: bool = True
) -> None:
    """
    Save the configuration object to a file. Supports multiple output formats (yaml, json, etc.)
    and optionally skips entries with None values.
    
    Args:
        cfg: The configuration Namespace object to save.
        path: The target file path for saving the configuration.
        format: The format to output ('yaml', 'json', 'json_indented', 'parser_mode').
        skip_none: Whether to exclude entries whose value is None.
        skip_check: Whether to skip the parser check.
        overwrite: Whether to overwrite an existing file.
        multifile: Whether to save multiple config files based on the __path__ metadata.
    """
    cfg_to_export = cfg.clone()
    global global_parser

    if not global_parser:
        init_configs()  # Ensure the custom type parser is initialized

    if isinstance(cfg_to_export, Namespace):
        cfg_to_export = namespace_to_dict(cfg_to_export)
    
    global_parser.save(
        cfg=cfg_to_export,
        path=path,
        format=format,
        skip_none=skip_none,
        skip_check=skip_check,
        overwrite=overwrite,
        multifile=multifile,
    )

    logger.info(f"Saved the configuration in {path}")


def merge_config(ori_cfg: Namespace, new_cfg: Union[Namespace, Dict]) -> Namespace:
    """
    Merge the new configuration into the original configuration using a recursive approach.
    For duplicate keys:
      - If both values are dictionaries, merge them recursively.
      - Otherwise, the value from new_cfg overwrites the one in ori_cfg.
      
    Args:
        ori_cfg: The original configuration Namespace.
        new_cfg: The new configuration to merge, either as a Namespace or dict.
        
    Returns:
        A Namespace object representing the merged configuration.
    """
    # Convert configurations to dictionaries for merging
    ori_dict = namespace_to_dict(ori_cfg) if isinstance(ori_cfg, Namespace) else copy.deepcopy(ori_cfg)
    new_dict = namespace_to_dict(new_cfg) if isinstance(new_cfg, Namespace) else copy.deepcopy(new_cfg)

    def deep_merge(d1: Dict, d2: Dict) -> Dict:
        """Recursively merge two dictionaries, with values in d2 taking precedence over d1."""
        result = copy.deepcopy(d1)
        for key, value in d2.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    merged_dict = deep_merge(ori_dict, new_dict)
    return dict_to_namespace(merged_dict)


def get_init_configs(cfg: Union[Namespace, Dict]) -> Namespace:
    """
    Initialize data processing task configurations (data-closing) based on the provided configuration.
    The configuration is written to a temporary file, then read back using init_configs.
    
    Args:
        cfg: The configuration object, either as a Namespace or dict.
        
    Returns:
        The initialized configuration as a Namespace object.
    """
    # If the input is a Namespace, convert it to a dictionary
    if isinstance(cfg, Namespace):
        cfg = namespace_to_dict(cfg)
        
    # Create a unique temporary config file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as temp_file:
        json.dump(cfg, temp_file)
        temp_file_path = temp_file.name

    inited_dc_cfg = init_configs(['--config', temp_file_path])
    # Clean up the temporary file
    try:
        os.remove(temp_file_path)
    except Exception as e:
        logger.warning(f"Unable to remove temporary config file {temp_file_path}: {e}")
    return inited_dc_cfg


def config_backup(cfg: Namespace) -> None:
    """
    If the configuration includes a config file (cfg.config), back up that file into the work directory.
    
    Args:
        cfg: The configuration Namespace, which should include a 'config' (a list) and a 'work_dir' attribute.
    """
    if not cfg.config:
        return

    cfg_path = cfg.config[0].absolute
    work_dir = cfg.work_dir
    target_path = os.path.join(work_dir, os.path.basename(cfg_path))

    logger.info(f"Backing up the input config file [{cfg_path}] into the work_dir [{work_dir}]")
    if not os.path.exists(target_path):
        shutil.copyfile(cfg_path, target_path)
