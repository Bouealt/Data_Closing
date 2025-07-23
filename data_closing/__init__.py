"""modules example
extractor/project_name/{model_info}_{task_id}_{module_name}.py
e.g.: extractor/aeb/occlusion_cls_extractor.py

"""


from .const import DEFAULT_LOGS
from .version import __version__
from .utils.availability_utils import _is_package_available
from .runner import SimpleRunner, RawVideoRunner
from . import extractor, loader, runner, filters, saver, eval
import os
import subprocess
import sys
import datetime
import getpass
import socket
import platform
from typing import Any
from functools import lru_cache
from loguru import logger


# Configure logger: Only INFO level will be shown until a specific setup_logger is called.
logger.remove()
logger.add(sys.stderr, level="INFO")


def _cuda_device_count() -> int:
    """
    Determines the number of available CUDA devices.

    The function first checks if the 'torch' package is available. If it is, then it uses
    torch.cuda.device_count() to determine the number of GPUs. If not, it falls back to using
    nvidia-smi. In the case where the environment variable CUDA_VISIBLE_DEVICES is set while
    torch is unavailable, a warning is logged to indicate that this variable is being ignored.

    Returns:
        int: The number of detected CUDA devices. Returns 0 if no devices are found or on error.
    """
    _torch_available = _is_package_available('torch')

    if _torch_available:
        import torch
        return torch.cuda.device_count()

    try:
        nvidia_smi_output = subprocess.check_output(['nvidia-smi', '-L'],
                                                    text=True)
        all_devices = nvidia_smi_output.strip().split('\n')

        cuda_visible_devices = os.getenv('CUDA_VISIBLE_DEVICES')
        if cuda_visible_devices is not None:
            logger.warning(
                'CUDA_VISIBLE_DEVICES is ignored when torch is unavailable. '
                'All detected GPUs will be used.')

        return len(all_devices)
    except Exception:
        # nvidia-smi not found or other error
        return 0


_CUDA_DEVICE_COUNT = _cuda_device_count()


@lru_cache(maxsize=1)
def cuda_device_count() -> int:
    """
    Returns the number of CUDA devices available. The result is cached to avoid
    repeated calls to the underlying detection logic.

    Returns:
        int: Cached count of CUDA devices.
    """
    return _CUDA_DEVICE_COUNT


def _record_usage():
    """
    Record data_closing usage information into a log file under ~/.tmp/data_closing directory.
    This includes timestamp, user, hostname, platform, and version information.
    """
    try:
        username = getpass.getuser()
        hostname = socket.gethostname()
        platform_info = platform.platform()
        # timestamp = datetime.datetime.now().isoformat()
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        record = (
            f"[{timestamp}] data_closing used by {username}@{hostname} "
            f"on {platform_info}, version {__version__}\n"
        )

        # Define log directory and file path
        log_dir = os.path.expanduser(DEFAULT_LOGS)
        os.makedirs(log_dir, exist_ok=True)
        record_path = os.path.join(log_dir, "data_closing_usage.log")
        logger.warning(f"{__version__}: Writing data_closing usage record to {record_path}")

        with open(record_path, "a", encoding="utf-8") as f:
            f.write(record)

    except Exception as e:
        record = None
        logger.warning(f"Failed to record data_closing usage: {e}")

    return record


logger.info(f"[data_closing] data closing version: {__version__}.")
logger.info(f"[data_closing] available gpu number: {_CUDA_DEVICE_COUNT}.")
logger.info(f"[data_closing] usage record log: {_record_usage()}.")
