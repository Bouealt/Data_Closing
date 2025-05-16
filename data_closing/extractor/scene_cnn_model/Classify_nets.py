import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
    
class ClassifyNet(nn.Module):

    def __init__(self, base_channel= 16, num_classes = 5, is_train=False):

        super(ClassifyNet, self).__init__()
        self.is_train = is_train
        self.base_channel = base_channel
        self.num_classes = num_classes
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

        self.conv_u = nn.Conv2d(self.base_channel*8,self.base_channel*16,kernel_size=3,stride=1,padding=1)
        self.norm_u = nn.BatchNorm2d(self.base_channel*16)
        self.Relu_u = nn.ReLU(inplace=True)

        self.conv_d = nn.Conv2d(self.base_channel*8,self.base_channel*16,kernel_size=3,stride=1,padding=1)
        self.norm_d = nn.BatchNorm2d(self.base_channel*16)
        self.Relu_d = nn.ReLU(inplace=True)

        self.gap_u = nn.AdaptiveAvgPool2d(1)
        self.gap_d = nn.AdaptiveAvgPool2d(1)

        self.ful_u = nn.Linear(self.base_channel*16, 7)  
        self.ful_d = nn.Linear(self.base_channel*16, 6)  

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
        x_u = self.conv_u(x)
        x_u = self.norm_u(x_u)
        x_u = self.Relu_u(x_u)
        #print('x8',x.shape)
        x_d = self.conv_d(x)
        x_d = self.norm_d(x_d)
        x_d = self.Relu_d(x_d)
        #print('x9',x.shape)
        x_u = self.gap_u(x_u)
        x_d = self.gap_d(x_d)
        #print('xgap8',x.shape)
        #x = x.view(x.size(0),-1)torch.Size([1, 2048])
        x_u = x_u.view(x_u.size(0), -1)
        x_d = x_d.view(x_d.size(0), -1)

        u = self.ful_u(x_u)
        d = self.ful_d(x_d)

        if self.is_train is False:
            u = F.softmax(u, dim=1)
            d = F.softmax(d, dim=1)

        return u, d



class ClassifyNet_brach1(nn.Module):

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

class ClassifyNet_brach2(nn.Module):

    def __init__(self, base_channel= 16, num_classes_scene=5, num_classes_street=5, is_train=False):

        super(ClassifyNet_brach2, self).__init__()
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

        self.gap8 = nn.AdaptiveAvgPool2d(1)#nn.AdaptiveAvgPool2d(1)
        self.ful9 = nn.Linear(base_channel * 16, self.num_classes_scene)
        self.ful10 = nn.Linear(base_channel * 16, self.num_classes_street)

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
        # print('x9',x.shape)
        x = self.gap8(x)
        #x = x.view(x.size(0),-1)torch.Size([1, 2048])
        # print('xgap8',x.shape)
        x = x.view(x.size(0), -1)
        x1 = self.ful9(x)
        x2 = self.ful10(x)
        # x1 = torch.sigmoid(x1)
        x2 = F.softmax(x2, dim=1)

        return x1, x2

class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.PReLU()#nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channel, channel // reduction, bias=False)
        self.fc2 = nn.Linear(channel // reduction, channel, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y1 = self.avg_pool(x).view(b,c)
        y2 =(self.fc1(y1))
        y2 =self.relu(y2)
        y3 = self.fc2(y2)
        y = self.sigmoid(y3).view(b, c, 1, 1)

        return x * y.expand_as(x)

class SEClassify(nn.Module):

    def __init__(self, is_train= False, base_channels = 16, use_cuda=True):
        super(SEClassify, self).__init__()
        self.is_train = is_train
        self.base_channels = base_channels
        self.conv1_1 = BasicConv(3,self.base_channels,kernel_size=3,stride=2,padding=1,bias=False)
        self.conv1_2 = BasicConv(self.base_channels,self.base_channels,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv1_3 = BasicConv(self.base_channels,self.base_channels,kernel_size=3,stride=1,padding=1,bias=False)
        self.se1_3 = SELayer(self.base_channels,4)


        self.conv2_1 = BasicConv(self.base_channels,self.base_channels*2,kernel_size=3,stride=2,padding=1,bias=False)
        self.conv2_2 = BasicConv(self.base_channels*2,self.base_channels*2,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv2_3 = BasicConv(self.base_channels*2,self.base_channels*2,kernel_size=3,stride=1,padding=1,bias=False)
        self.se2_3 = SELayer(self.base_channels*2,8)


        self.conv2_4 = BasicConv(self.base_channels*2,self.base_channels*2,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv2_5 = BasicConv(self.base_channels*2,self.base_channels*2,kernel_size=3,stride=1,padding=1,bias=False)
        self.se2_5 = SELayer(self.base_channels*2,8)


        self.conv3_1 = BasicConv(self.base_channels*2,self.base_channels*4,kernel_size=3,stride=2,padding=1,bias=False)
        self.conv3_2 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv3_3 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.se3_3 = SELayer(self.base_channels*4,16)


        self.conv3_4 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv3_5 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.se3_5 = SELayer(self.base_channels*4,16)


        self.conv3_6 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv3_7 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.se3_7 = SELayer(self.base_channels*4,16)


        self.conv3_8 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv3_9 = BasicConv(self.base_channels*4,self.base_channels*4,kernel_size=3,stride=1,padding=1,bias=False)
        self.se3_9 = SELayer(self.base_channels*4,16)


        self.conv4_1 = BasicConv(self.base_channels*4,self.base_channels*8,kernel_size=3,stride=2,padding=1,bias=False)
        self.conv4_2 = BasicConv(self.base_channels*8,self.base_channels*8,kernel_size=3,stride=1,padding=1,bias=False)
        self.conv4_3 = BasicConv(self.base_channels*8,self.base_channels*8,kernel_size=3,stride=1,padding=1,bias=False)
        self.se4_3 = SELayer(self.base_channels*8,32)

        self.ful5 = nn.Linear(self.base_channels*8*3*3, self.base_channels*8)
        self.ful6_1 = nn.Linear(self.base_channels*8,4)
        self.ful6_2 = nn.Linear(self.base_channels*8,5)

    def Eltwise(self,x,y):
        out = x + y
        return out

    def forward(self,x):

        x1_1 = self.conv1_1(x)
        x1_2 = self.conv1_2(x1_1)
        x1_3 = self.conv1_3(x1_2)
        x1_3_se =self.se1_3(x1_3)
        res1_3 = self.Eltwise(x1_1, x1_3_se)


        x2_1 = self.conv2_1(res1_3)
        x2_2 = self.conv2_2(x2_1)
        x2_3 = self.conv2_3(x2_2)
        x2_3_se = self.se2_3(x2_3)
        res2_3 = self.Eltwise(x2_1, x2_3_se)


        x2_4 = self.conv2_4(res2_3)
        x2_5 = self.conv2_5(x2_4)
        x2_5_se = self.se2_5(x2_5)
        res2_5 = self.Eltwise(res2_3,x2_5_se)

        x3_1 = self.conv3_1(res2_5)
        x3_2 = self.conv3_2(x3_1)
        x3_3 = self.conv3_3(x3_2)
        x3_3_se = self.se3_3(x3_3)
        res3_3 = self.Eltwise(x3_1, x3_3_se)

        x3_4 = self.conv3_4(res3_3)
        x3_5 = self.conv3_5(x3_4)
        x3_5_se = self.se3_5(x3_5)
        res3_5 = self.Eltwise(res3_3,x3_5_se)


        x3_6 = self.conv3_6(res3_5)
        x3_7 = self.conv3_7(x3_6)
        x3_7_se = self.se3_7(x3_7)
        res3_7 = self.Eltwise(res3_5,x3_7_se)


        x3_8 = self.conv3_8(res3_7)
        x3_9 = self.conv3_9(x3_8)
        x3_9_se = self.se3_9(x3_9)
        res3_9 = self.Eltwise(res3_7,x3_9_se)


        x4_1 = self.conv4_1(res3_9)
        x4_2 = self.conv4_2(x4_1)
        x4_3 = self.conv4_3(x4_2)
        x4_3_se = self.se4_3(x4_3)
        res4_3 = self.Eltwise(x4_1, x4_3_se)


        x4 = res4_3.view(res4_3.size(0),-1)
        x5 = self.ful5(x4)

        x6 = self.ful6_1(x5)
        x7 = self.ful6_2(x5)
        if self.is_train is False:
            x7 = F.softmax(x7, dim=1)
        return x6, x7