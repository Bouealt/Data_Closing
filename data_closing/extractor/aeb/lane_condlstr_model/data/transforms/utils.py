import re
import torch
import numpy as np
from torch import Tensor
from typing import Optional, List
from collections import defaultdict


np_str_obj_array_pattern = re.compile(r'[SaUO]')

def is_list_of(obj, target_type):
    return isinstance(obj, list) and all(isinstance(element, target_type) for element in obj)




def to_tensor(data):
    """Convert objects of various python types to :obj:`torch.Tensor`.

    Supported types are: :class:`numpy.ndarray`, :class:`torch.Tensor`,
    :class:`Sequence`, :class:`int` and :class:`float`.

    Args:
        data (torch.Tensor | numpy.ndarray | Sequence | int | float): Data to
            be converted.
    """

    if isinstance(data, torch.Tensor):
        return data
    elif isinstance(data, np.ndarray):
        return torch.from_numpy(data)
    # elif isinstance(data, Sequence) and not isinstance(data, str):
    #     return torch.tensor(data)
    elif isinstance(data, int):
        return torch.LongTensor([data])
    elif isinstance(data, float):
        return torch.FloatTensor([data])
    elif isinstance(data, (list, tuple)):
        return [to_tensor(x) for x in data]
    elif isinstance(data, dict):
        return {k: to_tensor(v) for k, v in data.items()}
    else:
        return data
        # raise TypeError(f'type {type(data)} cannot be converted to tensor.')


def to_device(data, device='cuda', non_blocking=True):
    device = torch.device(device)
    if isinstance(data, torch.Tensor):
        data = data.to(device=device, non_blocking=non_blocking)
    elif isinstance(data, (list, tuple)):
        data = [to_device(x, device=device, non_blocking=non_blocking) for x in data]
    elif isinstance(data, dict):
        data = {k: to_device(v, device=device, non_blocking=non_blocking) for k, v in data.items()}
    return data


def _max_by_axis(the_list):
    # type: (List[List[int]]) -> List[int]
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


def nested_tensor_from_tensor_list(tensor_list: List[Tensor]):
    # if torchvision._is_tracing():
    #     # nested_tensor_from_tensor_list() does not export well to ONNX
    #     # call _onnx_nested_tensor_from_tensor_list() instead
    #     return _onnx_nested_tensor_from_tensor_list(tensor_list)
    max_size = _max_by_axis([list(img.shape) for img in tensor_list])
    batch_shape = [len(tensor_list)] + max_size
    dtype = tensor_list[0].dtype
    device = tensor_list[0].device
    tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
    for i, img in enumerate(tensor_list):
        if len(img.shape) == 1:
            tensor[i, ..., :img.shape[-1]].copy_(img)
        else:
            tensor[i, ..., :img.shape[-2], :img.shape[-1]].copy_(img)
    return tensor


def collate_fn(data_list):
    result = defaultdict(list)
    for data in data_list:
        for key, value in data.items():
            result[key].append(value)
    return result


def collate_fn_padded(data_list, keys=['img', 'img_mask']):
    result = defaultdict(list)
    for data in data_list:
        for key, value in data.items():
            result[key].append(value)
    for key in result:
        if key not in keys:
            continue
        # result[key] = torch.stack(result[key], dim=0)
        result[key] = nested_tensor_from_tensor_list(result[key])
    return result
