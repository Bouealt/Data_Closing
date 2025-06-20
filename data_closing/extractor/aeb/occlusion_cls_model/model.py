import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------- Occlusion Detection Model --------------------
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
        if isinstance(sample, dict):
            img = sample.get('img')
            is_dict = True
        else:
            img = sample
            is_dict = False

        img = cv2.resize(img, self.size, interpolation=cv2.INTER_LINEAR)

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
        if isinstance(sample, dict):
            img = sample.get('img')
            is_dict = True
        else:
            img = sample
            is_dict = False

        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).type(self.dtype) / 1.

        if is_dict:
            _sample = sample.copy()
            _sample['img'] = img
            return _sample
        else:
            return img
