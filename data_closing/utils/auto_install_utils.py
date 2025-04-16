import os
import subprocess
import sys

from loguru import logger

from data_closing.utils.auto_install_mapping import MODULE_TO_PKGS
from data_closing.utils.availability_utils import _torch_check_and_set


def _is_module_installed(module_name):
    if module_name in MODULE_TO_PKGS:
        pkgs = MODULE_TO_PKGS[module_name]
    else:
        pkgs = [module_name]
    for pkg in pkgs:
        if not _is_package_installed(pkg):
            return False
    return True


def _is_package_installed(package_name):
    if '@' in package_name:
        package_name = package_name.split('@')[0]
    if '[' in package_name:
        package_name = package_name.split('[')[0]
    try:
        subprocess.check_output(
            [sys.executable, '-m', 'pip', 'show', '-q', package_name],
            stderr=subprocess.STDOUT)
        return True
    except subprocess.CalledProcessError:
        return False
