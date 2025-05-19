import os
import cv2
import numpy as np
from typing import Dict, List, Optional, Any

from .abc_extractor import ABCExtractor
from ..utils.mm_utils import load_video
from ..core import utils
from ..registry import EXTRACTOR

from loguru import logger
import torch
import torch.nn as nn
import torch.nn.functional as F
from concurrent import futures
from torchvision import transforms

@EXTRACTOR.register_module()
class DetAbnormalExtractor(ABCExtractor):
    LOAD_FUNC = load_video

    def __init__(
        self,
        checkpoint_path: str= "/liuzhuo/reps/models/recognizer_occlusion_aebs_exp0412.pth",
        device: str = "cuda:0",
        **kwargs
    ) -> None:
        self._checkpoint_path = checkpoint_path
        self._device: str = device
        self.net = BaiduNetOcc(num_classes=2, training=False)
        self.net.load_state_dict(torch.load(self._checkpoint_path, map_location='cpu')['net'])
        self.net.to(self._device).eval()

    def apply(self, data):
        video_path = data["metainfo"]["video_file"]
        results = self.inference_video(video_path, self._device, self.net)

        return {
            utils.camel_to_snake(self.__class__.__name__): results
        }


    def inference_video(self, video_path, device, net):
        frame_img = 0
        video_frame_res_lst = []
        cap = cv2.VideoCapture(video_path)

        transform_img = Resize((128, 128))

        transform_to_net = transforms.Compose([
            transforms.ToTensor(),  # 直接使用官方实现的转换
        ])

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 预处理部分
            img = transform_img({'img': img})['img']  # 确保输入输出为字典
            x = transform_to_net(img).unsqueeze(0).to(device)  # 直接调用转换流程

            with torch.no_grad():
                pred = net(x)
                pred = F.softmax(pred, dim=1).cpu().numpy()
            video_frame_res_lst.append(
                {"frame_id": frame_img,  "abnormal_scene_results": round(float(pred[0][0]), 2)})
            frame_img += 1
        cap.release()

        return video_frame_res_lst


class ResidualBlock(nn.Module):
    def __init__(self, inchannel, outchannel, stride=1):
        super(ResidualBlock, self).__init__()
        self.left = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(outchannel),
            nn.ReLU(inplace=True),
            nn.Conv2d(outchannel, outchannel, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(outchannel)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or inchannel != outchannel:
            self.shortcut = nn.Sequential(
                nn.Conv2d(inchannel, outchannel, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(outchannel)
            )

    def forward(self, x):
        out = self.left(x)
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ConvBN(nn.Module):
    def __init__(self, c_in, c_out):
        super(ConvBN, self).__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(c_out)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Residual(nn.Module):
    def __init__(self, c_in, c_out):
        super(Residual, self).__init__()
        self.pre = ConvBN(c_in, c_out)
        self.conv_bn1 = ConvBN(c_out, c_out)
        self.conv_bn2 = ConvBN(c_out, c_out)

    def forward(self, x):
        x = self.pre(x)
        x = F.max_pool2d(x, 2)
        return self.conv_bn2(self.conv_bn1(x)) + x


class BaiduNet(nn.Module):
    def __init__(self, num_classes=3, training=True):
        super(BaiduNet, self).__init__()
        # inchannels = [64, 128, 256]
        # inchannels = [32, 64, 128]
        inchannels = [16, 32, 64]
        self.training = training
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, inchannels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inchannels[0]),
            nn.ReLU(),
        )
        self.maxpooling1 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))

        self.layer1 = Residual(inchannels[0], inchannels[1])
        self.layer2 = Residual(inchannels[1], inchannels[2])
        self.maxpooling2 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))
        self.dropout = nn.Sequential(
            nn.Dropout(p=0.3)
        )
        self.fc = nn.Linear(inchannels[2] * 3 * 6, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.maxpooling1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.maxpooling2(out)
        if self.training:
            out = self.dropout(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class BaiduNetOcc(nn.Module):
    def __init__(self, num_classes=3, training=True):
        super(BaiduNetOcc, self).__init__()
        # inchannels = [64, 128, 256]
        # inchannels = [32, 64, 128]
        inchannels = [16, 32, 32, 64]
        self.training = training
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, inchannels[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(inchannels[0]),
            nn.ReLU(),
        )
        self.maxpooling1 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))

        self.layer1 = Residual(inchannels[0], inchannels[1])
        self.layer2 = Residual(inchannels[1], inchannels[2])
        self.layer3 = Residual(inchannels[2], inchannels[3])
        self.maxpooling2 = nn.Sequential(nn.MaxPool2d(kernel_size=2, stride=2))
        self.dropout = nn.Sequential(
            nn.Dropout(p=0.3)
        )
        self.fc = nn.Linear(inchannels[3] * 4 * 4, num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.maxpooling1(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.maxpooling2(out)
        if self.training:
            out = self.dropout(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class CustomTransform:
    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    def __str__(self):
        return self.__class__.__name__

    def __eq__(self, name):
        return str(self) == name

    def __iter__(self):
        def iter_fn():
            for t in [self]:
                yield t

        return iter_fn()

    def __contains__(self, name):
        for t in self.__iter__():
            if isinstance(t, Compose):
                if name in t:
                    return True
            elif name == t:
                return True
        return False


class Compose(CustomTransform):
    """
    All transform in Compose should be able to accept two non None variable, img and boxes
    """

    def __init__(self, *transforms):
        self.transforms = [*transforms]

    def __call__(self, sample):
        for t in self.transforms:
            sample = t(sample)
        return sample

    def __iter__(self):
        return iter(self.transforms)

    def modules(self):
        yield self
        for t in self.transforms:
            if isinstance(t, Compose):
                for _t in t.modules():
                    yield _t
            else:
                yield t

class Resize(CustomTransform):
    def __init__(self, size):
        if isinstance(size, int):
            size = (size, size)
        self.size = size  # (W, H)

    def __call__(self, sample):
        # 兼容字典和纯图像输入
        if isinstance(sample, dict):
            img = sample.get('img')
            is_dict = True
        else:
            img = sample
            is_dict = False

        # 调整图像尺寸
        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)

        # 返回与输入一致的类型
        if is_dict:
            _sample = sample.copy()
            _sample['img'] = img
            return _sample
        else:
            return img

    def reset_size(self, size):
        if isinstance(size, int):
            size = (size, size)
        self.size = size

class ToTensor(CustomTransform):
    def __init__(self, dtype=torch.float):
        self.dtype = dtype

    def __call__(self, sample):
        # 兼容字典和纯图像输入
        if isinstance(sample, dict):
            img = sample.get('img')
            is_dict = True
        else:
            img = sample
            is_dict = False

        # 转换为张量
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).type(self.dtype) / 1.

        # 返回与输入一致的类型
        if is_dict:
            _sample = sample.copy()
            _sample['img'] = img
            return _sample
        else:
            return img