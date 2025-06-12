import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class ClassifyNet_brach1(nn.Module):
    version= "adas_scene_v1.0_classify_v1.0"
    def __init__(self, base_channel= 16, num_classes_scene=10, num_classes_street=6, is_train=False):

        super(ClassifyNet_brach1, self).__init__()

        self.is_train = is_train
        self.base_channel = base_channel
        self.num_classes_scene = num_classes_scene
        self.num_classes_street = num_classes_street
        self.conv1 = nn.Conv2d(3,self.base_channel,kernel_size=3,stride=2,padding=1)
        self.norm1 = nn.BatchNorm2d(self.base_channel)
        self.Relu1 = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(self.base_channel,self.base_channel*2,kernel_size=3,stride=1,padding=1)
        self.norm2 = nn.BatchNorm2d(self.base_channel*2)
        self.Relu2 = nn.ReLU(inplace=True)

        self.conv3 = nn.Conv2d(self.base_channel*2,self.base_channel*2,kernel_size=3,stride=2,padding=1)
        self.norm3 = nn.BatchNorm2d(self.base_channel*2)
        self.Relu3 = nn.ReLU(inplace=True)

        self.conv4 = nn.Conv2d(self.base_channel*2,self.base_channel*4,kernel_size=3,stride=1,padding=1)
        self.norm4 = nn.BatchNorm2d(self.base_channel*4)
        self.Relu4 = nn.ReLU(inplace=True)

        self.conv5 = nn.Conv2d(self.base_channel*4,self.base_channel*4,kernel_size=3,stride=2,padding=1)
        self.norm5 = nn.BatchNorm2d(self.base_channel*4)
        self.Relu5 = nn.ReLU(inplace=True)

        self.conv6 = nn.Conv2d(self.base_channel*4,self.base_channel*4,kernel_size=3,stride=1,padding=1)
        self.norm6 = nn.BatchNorm2d(self.base_channel*4)
        self.Relu6 = nn.ReLU(inplace=True)

        self.conv7 = nn.Conv2d(self.base_channel*4,self.base_channel*8,kernel_size=3,stride=2,padding=1)
        self.norm7 = nn.BatchNorm2d(self.base_channel*8)
        self.Relu7 = nn.ReLU(inplace=True)

        self.conv8 = nn.Conv2d(base_channel*8,base_channel*8,kernel_size=3,stride=1,padding=1)
        self.norm8 = nn.BatchNorm2d(base_channel*8)
        self.Relu8 = nn.ReLU(inplace=True)

        self.conv9 = nn.Conv2d(base_channel*8,base_channel*16,kernel_size=3,stride=2,padding=1)
        self.norm9 = nn.BatchNorm2d(base_channel*16)
        self.Relu9 = nn.ReLU(inplace=True)

        self.conv10 = nn.Conv2d(base_channel * 16, base_channel * 32, kernel_size=3, stride=2, padding=1)
        self.norm10 = nn.BatchNorm2d(base_channel * 32)
        self.Relu10 = nn.ReLU(inplace=True)

        self.gap11 = nn.AdaptiveAvgPool2d(1)#nn.AdaptiveAvgPool2d(1)
        self.ful12 = nn.Linear(base_channel * 32, self.num_classes_scene)
        self.ful13 = nn.Linear(base_channel * 32, self.num_classes_street)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.Relu1(x)
        #print('x1',x.shape)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.Relu2(x)
        #print('x2',x.shape)
        x = self.conv3(x)
        x = self.norm3(x)
        x = self.Relu3(x)
        #print('x3',x.shape)
        x = self.conv4(x)
        x = self.norm4(x)
        x = self.Relu4(x)
        #print('x4',x.shape)
        x = self.conv5(x)
        x = self.norm5(x)
        x = self.Relu5(x)
        #print('x5',x.shape)
        x = self.conv6(x)
        x = self.norm6(x)
        x = self.Relu6(x)
        #print('x6',x.shape)
        x = self.conv7(x)
        x = self.norm7(x)
        x = self.Relu7(x)
        #print('x7',x.shape)

        x = self.conv8(x)
        x = self.norm8(x)
        x = self.Relu8(x)

        x = self.conv9(x)
        x = self.norm9(x)
        x = self.Relu9(x)

        x = self.conv10(x)
        x = self.norm10(x)
        x = self.Relu10(x)
        # print('x10',x.shape)
        x = self.gap11(x)
        #x = x.view(x.size(0),-1)torch.Size([1, 2048])
        # print('xgap8',x.shape)
        x = x.view(x.size(0), -1)
        x1 = self.ful12(x)
        x2 = self.ful13(x)
        x1 = torch.sigmoid(x1)
        x2 = F.softmax(x2, dim=1)

        return x1, x2

