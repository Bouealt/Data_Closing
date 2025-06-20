import torch.nn as nn
import torch
import torch.nn.functional as F

class InitialBlock(nn.Module):
    """The initial block is composed of two branches:
    1. a main branch which performs a regular convolution with stride 2;
    2. an extension branch which performs max-pooling.
    Doing both operations in parallel and concatenating their results
    allows for efficient downsampling and expansion. The main branch
    outputs 13 feature maps while the extension branch outputs 3, for a
    total of 16 feature maps after concatenation.
    Keyword arguments:
    - in_channels (int): the number of input channels.
    - out_channels (int): the number output channels.
    - kernel_size (int, optional): the kernel size of the filters used in
    the convolution layer. Default: 3.
    - padding (int, optional): zero-padding added to both sides of the
    input. Default: 0.
    - bias (bool, optional): Adds a learnable bias to the output if
    ``True``. Default: False.
    - relu (bool, optional): When ``True`` ReLU is used as the activation
    function; otherwise, PReLU is used. Default: True.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 padding=0,
                 bias=False,
                 relu=True):
        super().__init__()

        if relu:
            activation = nn.ReLU()
        else:
            activation = nn.PReLU()

        # Main branch - As stated above the number of output channels for this
        # branch is the total minus 3, since the remaining channels come from
        # the extension branch
        self.main_branch = nn.Conv2d(
            in_channels,
            out_channels - 3,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=bias)

        # Extension branch
        self.ext_branch = nn.MaxPool2d(kernel_size=2, stride=2, ceil_mode=True)

        # Initialize batch normalization to be used after concatenation
        self.batch_norm = nn.BatchNorm2d(out_channels)

        # PReLU layer to apply after concatenating the branches
        self.out_prelu = activation

    def forward(self, x):
        main = self.main_branch(x)
        self.feature = main
        ext = self.ext_branch(x)
        # self.feature = ext
        # Concatenate branches
        out = torch.cat((main, ext), 1)

        # Apply batch normalization
        out = self.batch_norm(out)

        return self.out_prelu(out)

class RegularBottleneck(nn.Module):
    """Regular bottlenecks are the main building block of ENet.
    Main branch:
    1. Shortcut connection.
    Extension branch:
    1. 1x1 convolution which decreases the number of channels by
    ``internal_ratio``, also called a projection;
    2. regular, dilated or asymmetric convolution;
    3. 1x1 convolution which increases the number of channels back to
    ``channels``, also called an expansion;
    4. dropout as a regularizer.
    Keyword arguments:
    - channels (int): the number of input and output channels.
    - internal_ratio (int, optional): a scale factor applied to
    ``channels`` used to compute the number of
    channels after the projection. eg. given ``channels`` equal to 128 and
    internal_ratio equal to 2 the number of channels after the projection
    is 64. Default: 4.
    - kernel_size (int, optional): the kernel size of the filters used in
    the convolution layer described above in item 2 of the extension
    branch. Default: 3.
    - padding (int, optional): zero-padding added to both sides of the
    input. Default: 0.
    - dilation (int, optional): spacing between kernel elements for the
    convolution described in item 2 of the extension branch. Default: 1.
    asymmetric (bool, optional): flags if the convolution described in
    item 2 of the extension branch is asymmetric or not. Default: False.
    - dropout_prob (float, optional): probability of an element to be
    zeroed. Default: 0 (no dropout).
    - bias (bool, optional): Adds a learnable bias to the output if
    ``True``. Default: False.
    - relu (bool, optional): When ``True`` ReLU is used as the activation
    function; otherwise, PReLU is used. Default: True.
    """

    def __init__(self,
                 channels,
                 internal_ratio=2,
                 kernel_size=3,
                 padding=0,
                 dilation=1,
                 asymmetric=False,
                 dropout_prob=0,
                 bias=False,
                 relu=True):
        super().__init__()

        # Check in the internal_scale parameter is within the expected range
        # [1, channels]
        if internal_ratio <= 1 or internal_ratio > channels:
            raise RuntimeError("Value out of range. Expected value in the "
                               "interval [1, {0}], got internal_scale={1}."
                               .format(channels, internal_ratio))

        internal_channels = channels // internal_ratio

        if relu:
            activation = nn.ReLU()
        else:
            activation = nn.PReLU()

        # Main branch - shortcut connection

        # Extension branch - 1x1 convolution, followed by a regular, dilated or
        # asymmetric convolution, followed by another 1x1 convolution, and,
        # finally, a regularizer (spatial dropout). Number of channels is constant.

        # 1x1 projection convolution
        self.ext_conv1 = nn.Sequential(
            nn.Conv2d(
                channels,
                internal_channels,
                kernel_size=1,
                stride=1,
                bias=bias), nn.BatchNorm2d(internal_channels), activation)

        # If the convolution is asymmetric we split the main convolution in
        # two. Eg. for a 5x5 asymmetric convolution we have two convolution:
        # the first is 5x1 and the second is 1x5.
        if asymmetric:
            self.ext_conv2 = nn.Sequential(
                nn.Conv2d(
                    internal_channels,
                    internal_channels,
                    kernel_size=(kernel_size, 1),
                    stride=1,
                    padding=(padding, 0),
                    dilation=dilation,
                    bias=bias), nn.BatchNorm2d(internal_channels), activation,
                nn.Conv2d(
                    internal_channels,
                    internal_channels,
                    kernel_size=(1, kernel_size),
                    stride=1,
                    padding=(0, padding),
                    dilation=dilation,
                    bias=bias), nn.BatchNorm2d(internal_channels), activation)
        else:
            self.ext_conv2 = nn.Sequential(
                nn.Conv2d(
                    internal_channels,
                    internal_channels,
                    kernel_size=kernel_size,
                    stride=1,
                    padding=padding,
                    dilation=dilation,
                    bias=bias), nn.BatchNorm2d(internal_channels), activation)

        # 1x1 expansion convolution
        self.ext_conv3 = nn.Sequential(
            nn.Conv2d(
                internal_channels,
                channels,
                kernel_size=1,
                stride=1,
                bias=bias), nn.BatchNorm2d(channels))

        # self.ext_regul = nn.Dropout2d(p=dropout_prob)

        # PReLU layer to apply after adding the branches
        self.out_prelu = activation

    def forward(self, x):
        # Main branch shortcut
        main = x

        # Extension branch
        ext = self.ext_conv1(x)
        ext = self.ext_conv2(ext)
        ext = self.ext_conv3(ext)
        # ext = self.ext_regul(ext)

        # Add main and extension branches
        out = main + ext

        return self.out_prelu(out)

class DownsamplingBottleneck(nn.Module):
    """Downsampling bottlenecks further downsample the feature map size.
    Main branch:
    1. max pooling with stride 2; indices are saved to be used for
    unpooling later.
    Extension branch:
    1. 2x2 convolution with stride 2 that decreases the number of channels
    by ``internal_ratio``, also called a projection;
    2. regular convolution (by default, 3x3);
    3. 1x1 convolution which increases the number of channels to
    ``out_channels``, also called an expansion;
    4. dropout as a regularizer.
    Keyword arguments:
    - in_channels (int): the number of input channels.
    - out_channels (int): the number of output channels.
    - internal_ratio (int, optional): a scale factor applied to ``channels``
    used to compute the number of channels after the projection. eg. given
    ``channels`` equal to 128 and internal_ratio equal to 2 the number of
    channels after the projection is 64. Default: 4.
    - kernel_size (int, optional): the kernel size of the filters used in
    the convolution layer described above in item 2 of the extension branch.
    Default: 3.
    - padding (int, optional): zero-padding added to both sides of the
    input. Default: 0.
    - dilation (int, optional): spacing between kernel elements for the
    convolution described in item 2 of the extension branch. Default: 1.
    - asymmetric (bool, optional): flags if the convolution described in
    item 2 of the extension branch is asymmetric or not. Default: False.
    - return_indices (bool, optional):  if ``True``, will return the max
    indices along with the outputs. Useful when unpooling later.
    - dropout_prob (float, optional): probability of an element to be
    zeroed. Default: 0 (no dropout).
    - bias (bool, optional): Adds a learnable bias to the output if
    ``True``. Default: False.
    - relu (bool, optional): When ``True`` ReLU is used as the activation
    function; otherwise, PReLU is used. Default: True.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 internal_ratio=2,
                 kernel_size=3,
                 padding=0,
                 return_indices=False,
                 dropout_prob=0,
                 bias=False,
                 relu=True):
        super().__init__()

        # Store parameters that are needed later
        self.return_indices = return_indices

        # Check in the internal_scale parameter is within the expected range
        # [1, channels]
        if internal_ratio < 1 or internal_ratio > in_channels:
            raise RuntimeError("Value out of range. Expected value in the "
                               "interval [1, {0}], got internal_scale={1}. "
                               .format(in_channels, internal_ratio))

        internal_channels = in_channels // internal_ratio
        # internal_channels = out_channels // internal_ratio

        if relu:
            activation = nn.ReLU()
        else:
            activation = nn.PReLU()

        # Main branch - max pooling followed by feature map (channels) padding
        self.main_max1 = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
            ceil_mode=True,
            return_indices=return_indices)

        # Extension branch - 2x2 convolution, followed by a regular, dilated or
        # asymmetric convolution, followed by another 1x1 convolution. Number
        # of channels is doubled.

        # 2x2 projection convolution with stride 2
        self.ext_conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                internal_channels,
                kernel_size=2,
                stride=2,
                bias=bias), nn.BatchNorm2d(internal_channels), activation)

        # Convolution
        self.ext_conv2 = nn.Sequential(
            nn.Conv2d(
                internal_channels,
                internal_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
                bias=bias), nn.BatchNorm2d(internal_channels), activation)

        # 1x1 expansion convolution
        self.ext_conv3 = nn.Sequential(
            nn.Conv2d(
                internal_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                bias=bias), nn.BatchNorm2d(out_channels))

        # 1x1 expansion convolution
        self.ext_conv4 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                bias=bias), nn.BatchNorm2d(out_channels), activation)

        # self.ext_regul = nn.Dropout2d(p=dropout_prob)

        # PReLU layer to apply after concatenating the branches
        self.out_prelu = activation

    def forward(self, x):
        # Main branch shortcut
        if self.return_indices:
            main, max_indices = self.main_max1(x)
        else:
            main = self.main_max1(x)

        main = self.ext_conv4(main)

        # Extension branch
        ext = self.ext_conv1(x)
        ext = self.ext_conv2(ext)
        ext = self.ext_conv3(ext)
        # ext = self.ext_regul(ext)

        # Main branch channel padding
        n, ch_ext, h, w = ext.size()
        ch_main = main.size()[1]
        # padding = torch.zeros(n, ch_ext - ch_main, h, w)

        # Before concatenating, check if main is on the CPU or GPU and
        # convert padding accordingly
        # if main.is_cuda:
        #    padding = padding.cuda()

        # Concatenate
        # main = torch.cat((main, padding), 1)

        # main = self.ext_conv4(main)

        # Add main and extension branches
        out = main + ext

        return self.out_prelu(out), max_indices

class UpsamplingBottleneck(nn.Module):
    """The upsampling bottlenecks upsample the feature map resolution using max
    pooling indices stored from the corresponding downsampling bottleneck.
    Main branch:
    1. 1x1 convolution with stride 1 that decreases the number of channels by
    ``internal_ratio``, also called a projection;
    2. max unpool layer using the max pool indices from the corresponding
    downsampling max pool layer.
    Extension branch:
    1. 1x1 convolution with stride 1 that decreases the number of channels by
    ``internal_ratio``, also called a projection;
    2. transposed convolution (by default, 3x3);
    3. 1x1 convolution which increases the number of channels to
    ``out_channels``, also called an expansion;
    4. dropout as a regularizer.
    Keyword arguments:
    - in_channels (int): the number of input channels.
    - out_channels (int): the number of output channels.
    - internal_ratio (int, optional): a scale factor applied to ``in_channels``
     used to compute the number of channels after the projection. eg. given
     ``in_channels`` equal to 128 and ``internal_ratio`` equal to 2 the number
     of channels after the projection is 64. Default: 4.
    - kernel_size (int, optional): the kernel size of the filters used in the
    convolution layer described above in item 2 of the extension branch.
    Default: 3.
    - padding (int, optional): zero-padding added to both sides of the input.
    Default: 0.
    - dropout_prob (float, optional): probability of an element to be zeroed.
    Default: 0 (no dropout).
    - bias (bool, optional): Adds a learnable bias to the output if ``True``.
    Default: False.
    - relu (bool, optional): When ``True`` ReLU is used as the activation
    function; otherwise, PReLU is used. Default: True.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 internal_ratio=2,
                 kernel_size=3,
                 padding=0,
                 dropout_prob=0,
                 bias=False,
                 relu=True
                 ):
        super().__init__()

        # Check in the internal_scale parameter is within the expected range
        # [1, channels]
        if internal_ratio < 1 or internal_ratio > in_channels:
            raise RuntimeError("Value out of range. Expected value in the "
                               "interval [1, {0}], got internal_scale={1}. "
                               .format(in_channels, internal_ratio))

        internal_channels = in_channels // internal_ratio

        if relu:
            activation = nn.ReLU()
        else:
            activation = nn.PReLU()

        # Main branch - max pooling followed by feature map (channels) padding
        self.main_conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(out_channels))

        # Remember that the stride is the same as the kernel_size, just like
        # the max pooling layers
        self.main_unpool1 = nn.MaxUnpool2d(kernel_size=2, stride=2)

        # Extension branch - 1x1 convolution, followed by a regular, dilated or
        # asymmetric convolution, followed by another 1x1 convolution. Number
        # of channels is doubled.

        # 1x1 projection convolution with stride 1
        self.ext_conv1 = nn.Sequential(
            nn.Conv2d(
                in_channels, internal_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(internal_channels), activation)

        # Transposed convolution
        self.ext_conv2 = nn.Sequential(
            nn.ConvTranspose2d(
                internal_channels,
                internal_channels,
                kernel_size=2,  # 3kernel_size
                stride=2,
                padding=0,  # padding
                output_padding=0,  # 1
                bias=bias), nn.BatchNorm2d(internal_channels), activation)

        # 1x1 expansion convolution
        self.ext_conv3 = nn.Sequential(
            nn.Conv2d(
                internal_channels, out_channels, kernel_size=1, bias=bias),
            nn.BatchNorm2d(out_channels))

        # PReLU layer to apply after concatenating the branches
        self.out_prelu = activation

    def forward(self, x, max_indices):
        # Main branch shortcut
        # main = self.main_conv1(x)
        main = self.main_conv1(x)
        main = self.main_unpool1(main, max_indices)
        # Extension branch
        ext = self.ext_conv1(x)
        ext = self.ext_conv2(ext)
        ext = self.ext_conv3(ext)
        # ext = self.ext_regul(ext)

        # Add main and extension branches
        out = main + ext

        return self.out_prelu(out)

class BasicConv(nn.Module):

    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x
class BasicRFB_HZ_NOSCALE(nn.Module):

    def __init__(self, in_planes, out_planes, stride=1, scale = 0.1, visual = 1):
        super(BasicRFB_HZ_NOSCALE, self).__init__()
        self.scale = scale
        self.out_channels = out_planes
        inter_planes = in_planes // 8
        self.branch0 = nn.Sequential(
                BasicConv(in_planes, 2*inter_planes, kernel_size=1, stride=stride),
                BasicConv(2*inter_planes, 2*inter_planes, kernel_size=3, stride=1, padding=visual, dilation=visual, relu=False)
                )
        self.branch1 = nn.Sequential(
                BasicConv(in_planes, inter_planes, kernel_size=1, stride=1),
                BasicConv(inter_planes, 2*inter_planes, kernel_size=(3,3), stride=stride, padding=(1,1)),
                BasicConv(2*inter_planes, 2*inter_planes, kernel_size=3, stride=1, padding=2, dilation=2, relu=False)
                )
        self.branch2 = nn.Sequential(
                BasicConv(in_planes, inter_planes, kernel_size=1, stride=1),
                BasicConv(inter_planes, (inter_planes//2)*3, kernel_size=3, stride=1, padding=1),
                BasicConv((inter_planes//2)*3, 2*inter_planes, kernel_size=3, stride=stride, padding=1),
                BasicConv(2*inter_planes, 2*inter_planes, kernel_size=3, stride=1, padding=4, dilation=4, relu=False)
                )

        self.ConvLinear = BasicConv(6*inter_planes, out_planes, kernel_size=1, stride=1, relu=False)
        self.shortcut = BasicConv(in_planes, out_planes, kernel_size=1, stride=stride, relu=False)
        self.relu = nn.ReLU(inplace=False)

    def forward(self,x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)

        out = torch.cat((x0,x1,x2),1)
        out = self.ConvLinear(out)
        short = self.shortcut(x)
        out = out + short
        out = self.relu(out)

        return out

class LANENET_HORIZON_V3_JPF2_RFB_DEC_EXIST(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_HORIZON_V3_JPF2_RFB_DEC_EXIST, self).__init__()
        self.input_size = input_size    # w, h
        self.scale_background = 0.35
        self.scale_seg = 1.0
        self.scale_exist = 0.06
        self.scale_sad = 0.1

        self.sad = sad

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        self.rfb = BasicRFB_HZ_NOSCALE(128, 128)

        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, 5, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.fc_input_feature = 16 * int(self.input_size[0] / 64) * int(self.input_size[1] / 64)  # default: 256x192

        self.layer2 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.layer4 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_feature, 4),
            nn.Sigmoid()
        )

        # self.focalloss = FocalLoss(gamma=1, alpha=0.25)
        self.ce_loss = nn.CrossEntropyLoss(weight=torch.tensor([self.scale_background, 1, 1, 1, 1]))
        # self.ce_loss = OhemCELoss(weights=torch.tensor([self.scale_background, 1, 1, 1, 1]))
        self.bce_loss = nn.BCELoss()

    # def at_gen(self, x1, x2):
    #     # G^2_sum
    #     sps = SpatialSoftmax(device=x1.device)
    #
    #     if x1.size() != x2.size():
    #         x1 = torch.sum(x1 * x1, dim=1)
    #         x1 = sps(x1)
    #         x2 = torch.sum(x2 * x2, dim=1, keepdim=True)
    #         x2 = torch.squeeze(self.at_gen_upsample(x2), dim=1)
    #         x2 = sps(x2)
    #     else:
    #         x1 = torch.sum(x1 * x1, dim=1)
    #         x1 = sps(x1)
    #         x2 = torch.sum(x2 * x2, dim=1)
    #         x2 = sps(x2)
    #
    #     loss = self.at_gen_l2_loss(x1, x2)
    #     return loss

    def forward(self, img, seg_gt=None, exist_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3_1 = self.regular3_4(x)

        x_3 = self.rfb(x_3_1)

        x_4 = self.deconv0(x_3)

        x_2 = self.lateral_2(x_2)
        x_5 = torch.cat([x_4, x_2], 1)
        x_6 = self.up_conv1(x_5)
        x_7 = self.deconv1(x_6)

        x_1 = self.lateral_1(x_1)
        x_8 = torch.cat([x_7, x_1], 1)
        x_9 = self.up_conv2(x_8)
        x_10 = self.deconv2(x_9)

        seg_pred = self.deconv3(x_10)

        x = self.layer2(x_3_1)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(-1, self.fc_input_feature)
        exist_pred = self.fc(x)

        if seg_gt is not None and exist_gt is not None:
            loss_seg = self.ce_loss(seg_pred, seg_gt)
            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss = loss_seg * self.scale_seg + loss_exist * self.scale_exist
        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, loss_seg, loss_exist, loss

class LANENET_HORIZON_V3_JPF2_RFB64_DEC_EXIST(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_HORIZON_V3_JPF2_RFB64_DEC_EXIST, self).__init__()
        self.input_size = input_size    # w, h
        self.scale_background = 0.35
        self.scale_seg = 1.0
        self.scale_exist = 0.06
        self.scale_sad = 0.1

        self.sad = sad

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        self.rfb = BasicRFB_HZ_NOSCALE(128, 64)

        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, 5, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.fc_input_feature = 16 * int(self.input_size[0] / 64) * int(self.input_size[1] / 64)  # default: 256x192

        self.layer2 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.layer4 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.fc = nn.Sequential(
            nn.Linear(self.fc_input_feature, 4),
            nn.Sigmoid()
        )

        # self.focalloss = FocalLoss(gamma=1, alpha=0.25)
        self.ce_loss = nn.CrossEntropyLoss(weight=torch.tensor([self.scale_background, 1, 1, 1, 1]))
        # self.ce_loss = OhemCELoss(weights=torch.tensor([self.scale_background, 1, 1, 1, 1]))
        self.bce_loss = nn.BCELoss()

    # def at_gen(self, x1, x2):
    #     # G^2_sum
    #     sps = SpatialSoftmax(device=x1.device)
    #
    #     if x1.size() != x2.size():
    #         x1 = torch.sum(x1 * x1, dim=1)
    #         x1 = sps(x1)
    #         x2 = torch.sum(x2 * x2, dim=1, keepdim=True)
    #         x2 = torch.squeeze(self.at_gen_upsample(x2), dim=1)
    #         x2 = sps(x2)
    #     else:
    #         x1 = torch.sum(x1 * x1, dim=1)
    #         x1 = sps(x1)
    #         x2 = torch.sum(x2 * x2, dim=1)
    #         x2 = sps(x2)
    #
    #     loss = self.at_gen_l2_loss(x1, x2)
    #     return loss

    def forward(self, img, seg_gt=None, exist_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3_1 = self.regular3_4(x)

        x_3 = self.rfb(x_3_1)

        x_4 = self.deconv0(x_3)

        x_2 = self.lateral_2(x_2)
        x_5 = torch.cat([x_4, x_2], 1)
        x_6 = self.up_conv1(x_5)
        x_7 = self.deconv1(x_6)

        x_1 = self.lateral_1(x_1)
        x_8 = torch.cat([x_7, x_1], 1)
        x_9 = self.up_conv2(x_8)
        x_10 = self.deconv2(x_9)

        seg_pred = self.deconv3(x_10)

        x = self.layer2(x_3_1)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(-1, self.fc_input_feature)
        exist_pred = self.fc(x)

        if seg_gt is not None and exist_gt is not None:
            loss_seg = self.ce_loss(seg_pred, seg_gt)
            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss = loss_seg * self.scale_seg + loss_exist * self.scale_exist
        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, loss_seg, loss_exist, loss

class LANENET_C40A_SEG(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A_SEG, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        # self.lane_num_type_color = 4
        self.seg_dim = 6+1 # 8+1
        # self.type_dim = 7+1
        # self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        self.rfb = BasicRFB_HZ_NOSCALE(128, 128)

        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.fc_input_feature = 16 * int(self.input_size[0] / 64) * int(self.input_size[1] / 64)  # default: 256x128

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.lane_num_exist),
            nn.Sigmoid()
        )

        # define loss scale
        self.scale_background = 0.35
        self.scale_center_lane = 3.0
        self.scale_stop_lane = 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.01
        self.scale_void = 0.5
        self.scale_lane_type = 0.075
        self.scale_lane_color = 0.075
        self.scale_vp = 20.0

        # self.ce_loss = nn.CrossEntropyLoss(weight=torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                 self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge]))
        self.ce_loss = nn.CrossEntropyLoss(weight=torch.tensor([self.scale_background, 1, 1, 1, 1,
                                                                self.scale_stop_lane, self.scale_center_lane]))
        # self.ce_loss = OhemCELoss(weights=torch.tensor([self.scale_background, 1, 1, 1, 1]))

        self.bce_loss = nn.BCELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        x_3_rfb = self.rfb(x_3)

        # Seg
        x_4 = self.deconv0(x_3_rfb)
        x_2 = self.lateral_2(x_2)
        x_4 = torch.cat([x_4, x_2], 1)
        x_4 = self.up_conv1(x_4)

        x_5 = self.deconv1(x_4)
        x_1 = self.lateral_1(x_1)
        x_5 = torch.cat([x_5, x_1], 1)
        x_5 = self.up_conv2(x_5)
        x_6 = self.deconv2(x_5)

        seg_pred = self.deconv3(x_6)


        # Exist
        x_e = self.exist_layer1(x_3)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)


        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # top loss
            top_loss_scale = 0.25
            crop_height = img.size(2) // 4
            crop_pred = seg_pred[:, :, 0:crop_height, :]
            crop_gt = seg_gt[:, 0:crop_height, :]
            loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)

            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, loss_seg, loss_exist, loss

class OhemCELoss(nn.Module):

    def __init__(self, weights, thresh=0.7, ignore_lb=255):
        super(OhemCELoss, self).__init__()
        self.thresh = -torch.log(torch.tensor(thresh, requires_grad=False, dtype=torch.float)).cuda(device=torch.device('cuda:0'))
        self.ignore_lb = ignore_lb
        self.criteria = nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_lb, reduction='none')

    def forward(self, logits, labels):
        n_min = labels[labels != self.ignore_lb].numel() // 16
        loss = self.criteria(logits, labels).view(-1)
        loss_hard = loss[loss > self.thresh]
        if loss_hard.numel() < n_min:
            loss_hard, _ = loss.topk(n_min)
        return torch.mean(loss_hard)

class LANENET_C40A(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1#
        self.type_dim = 9+1
        self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        self.rfb = BasicRFB_HZ_NOSCALE(128, 128)

        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.fc_input_feature = 16 * int(self.input_size[0] / 64) * int(self.input_size[1] / 64)  # default: 256x128

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, 2),
            nn.Sigmoid()
        )

        # # vanish point reg
        #
        # self.vp_layer1 = RegularBottleneck(128, padding=1, relu=True)
        #
        # self.vp_layer2 = nn.Sequential(
        #     nn.AvgPool2d(2, 2),
        # )
        #
        #
        # self.vp_layer3 = nn.Sequential(
        #     nn.Conv2d(128, 32, 3, 1, 1),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU()
        # )
        # self.vp_layer4 = nn.Sequential(
        #     nn.Linear(4 * 8 * 32, 32),
        #     nn.ReLU(),
        #     nn.Linear(32, 2),
        #     nn.Sigmoid()
        # )

        # define loss scale
        self.scale_background = 0.35
        self.scale_center_lane = 3.0
        self.scale_stop_lane = 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.01
        self.scale_void = 0.5
        self.scale_lane_type = 0.01 #0.075
        self.scale_lane_color = 0.01 #0.075
        self.scale_vp = 0.01 # 2.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)
        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        self.ce_loss = OhemCELoss(weights=weight_seg)
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        x_3_rfb = self.rfb(x_3)

        # Seg
        x_4 = self.deconv0(x_3_rfb)
        x_2 = self.lateral_2(x_2)
        x_4 = torch.cat([x_4, x_2], 1)
        x_4 = self.up_conv1(x_4)

        x_5 = self.deconv1(x_4)
        x_1 = self.lateral_1(x_1)
        x_5 = torch.cat([x_5, x_1], 1)
        x_5 = self.up_conv2(x_5)
        x_6 = self.deconv2(x_5)

        seg_pred = self.deconv3(x_6)


        # Exist
        x_e = self.exist_layer1(x_3)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_3)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_3)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_3)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # loss_rmi = self.rmi_loss(seg_pred, seg_gt)
            # loss_seg = loss_rmi

            # # top loss
            # top_loss_scale = 1.0 # 0.25
            # crop_height = img.size(2) // 4
            # crop_pred = seg_pred[:, :, 0:crop_height, :]
            # crop_gt = seg_gt[:, 0:crop_height, :]
            # loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            # loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss_type = self.ce_loss_type(type_pred, type_gt)
            loss_color = self.ce_loss_color(color_pred, color_gt)
            loss_vp = self.l2_loss(vp_pred, vp_gt)
            # loss_vp = vp_loss(vp_pred, vp_gt)
            # loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            # loss = loss_seg
            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                   loss_color * self.scale_lane_color + loss_vp * self.scale_vp

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss

class LANENET_C40A_OS8(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A_OS8, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1#
        self.type_dim = 9+1
        self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=2, padding=2, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        self.rfb = BasicRFB_HZ_NOSCALE(128, 128)

        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # self.lateral_1 = nn.Sequential(
        #     nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        # )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # self.up_conv2 = nn.Sequential(
        #     nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU(),
        #     nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU()
        # )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.fc_input_feature = 16 * int(self.input_size[0] / 64) * int(self.input_size[1] / 64)  # default: 256x128

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, 2),
            nn.Sigmoid()
        )

        # # vanish point reg
        #
        # self.vp_layer1 = RegularBottleneck(128, padding=1, relu=True)
        #
        # self.vp_layer2 = nn.Sequential(
        #     nn.AvgPool2d(2, 2),
        # )
        #
        #
        # self.vp_layer3 = nn.Sequential(
        #     nn.Conv2d(128, 32, 3, 1, 1),
        #     nn.BatchNorm2d(32),
        #     nn.ReLU()
        # )
        # self.vp_layer4 = nn.Sequential(
        #     nn.Linear(4 * 8 * 32, 32),
        #     nn.ReLU(),
        #     nn.Linear(32, 2),
        #     nn.Sigmoid()
        # )

        # define loss scale
        self.scale_background = 0.4
        self.scale_center_lane = 3.5 # 3.0
        self.scale_stop_lane = 2.0 # 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.06
        self.scale_void = 0.5
        self.scale_lane_type = 0.05 # 0.075
        self.scale_lane_color = 0.05 # 0.075
        self.scale_vp = 2.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)
        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        # self.ce_loss = OhemCELoss(weights=weight_seg)
        self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        x_3_rfb = self.rfb(x_3)

        # Seg
        x_4 = self.deconv0(x_3_rfb)
        x_2 = self.lateral_2(x_2)
        x_4 = torch.cat([x_4, x_2], 1)
        x_4 = self.up_conv1(x_4)

        x_5 = self.deconv1(x_4)
        # x_1 = self.lateral_1(x_1)
        # x_5 = torch.cat([x_5, x_1], 1)
        # x_5 = self.up_conv2(x_5)
        x_6 = self.deconv2(x_5)

        seg_pred = self.deconv3(x_6)


        # Exist
        x_e = self.exist_layer1(x_3)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_3)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_3)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_3)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # loss_rmi = self.rmi_loss(seg_pred, seg_gt)
            # loss_seg = loss_rmi

            # # top loss
            # top_loss_scale = 0.25
            # crop_height = img.size(2) // 4
            # crop_pred = seg_pred[:, :, 0:crop_height, :]
            # crop_gt = seg_gt[:, 0:crop_height, :]
            # loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            # loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss_type = self.ce_loss_type(type_pred, type_gt)
            loss_color = self.ce_loss_color(color_pred, color_gt)
            loss_vp = self.l2_loss(vp_pred, vp_gt)
            # loss_vp = vp_loss(vp_pred, vp_gt)
            # loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)

            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                   loss_color * self.scale_lane_color + loss_vp * self.scale_vp

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss

class LANENET_C40A_OS8_NEW128(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A_OS8_NEW128, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1 #
        self.type_dim = 9+1
        self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        # self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
        #                                             relu=True)

        self.downsample3_0 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True),
            # nn.Conv2d(64, 128, kernel_size=1, bias=True),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.enc_chn = 128
        # self.downsample3_0 = nn.Sequential(
        #     nn.Conv2d(64, 128, kernel_size=1, stride=1, bias=True),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU()
        # )
        # self.regular3_1 = RegularBottleneck(self.enc_chn, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        # self.regular3_2 = RegularBottleneck(self.enc_chn, dilation=4, padding=4, dropout_prob=0.1, relu=True)

        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)

        # self.rfb = BasicRFB_HZ_NOSCALE(self.enc_chn, self.enc_chn)
        # self.spp = SPP(128, 128)

        self.lateral_0 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(self.enc_chn, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )


        self.up_conv0 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.branch_chn = 16
        self.fc_input_feature = self.branch_chn * int(self.input_size[0] / 32) * int(
            self.input_size[1] / 32)  # default: 256x128

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, 2),
            nn.Sigmoid()
        )
        # define loss scale
        self.scale_background = 0.4
        self.scale_center_lane = 3.0 # 3.0
        self.scale_stop_lane = 2.0 # 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.1
        self.scale_void = 0.5
        self.scale_lane_type = 0.075 # 0.075
        self.scale_lane_color = 0.075 # 0.075
        self.scale_vp = 1.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        self.ce_loss = OhemCELoss(weights=weight_seg)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x_2 = self.regular2_4(x)

        # Stage 3 - Encoder
        x = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        # x_3 = x
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        # x_3_rfb = self.rfb(x_3)
        x_3_rfb = x_3
        # x_3_rfb = self.spp(x_3)

        # Seg
        x_4 = self.deconv0(x_3_rfb)
        x_1 = self.lateral_0(x_1)
        x_4 = torch.cat([x_4, x_1], 1)
        x_4 = self.up_conv0(x_4)

        x_5 = self.deconv1(x_4)

        seg_pred = self.deconv2(x_5)

        # Exist
        x_e = self.exist_layer1(x_3)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_3)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_3)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_3)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        # # *************** ONNX convert ***************
        # seg_pred = torch.argmax(seg_pred, dim=1, keepdim=True).float()
        # type_pred = torch.softmax(type_pred, 1).view(-1, 36)  # 4*9
        # color_pred = torch.softmax(color_pred, 1).view(-1, 12)  # 4*3
        #
        # return exist_pred, seg_pred, type_pred, color_pred, vp_pred

        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # loss_rmi = self.rmi_loss(seg_pred, seg_gt)
            # loss_seg = loss_rmi

            # # top loss
            # top_loss_scale = 0.25
            # crop_height = img.size(2) // 3
            # crop_pred = seg_pred[:, :, 0:crop_height, :]
            # crop_gt = seg_gt[:, 0:crop_height, :]
            # loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            # loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss_type = self.ce_loss_type(type_pred, type_gt)
            loss_color = self.ce_loss_color(color_pred, color_gt)
            loss_vp = self.l2_loss(vp_pred, vp_gt)
            # loss_vp = vp_loss(vp_pred, vp_gt)
            # loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)

            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                   loss_color * self.scale_lane_color + loss_vp * self.scale_vp
            # loss = loss_seg

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss
        # return seg_pred, exist_pred, vp_pred, type_pred, color_pred, \
        #        loss_seg, loss_exist, loss_vp, loss_type, loss_color, loss

class LANENET_C40A_OS8_NEW128_BLOCK463(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A_OS8_NEW128_BLOCK463, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1 #
        self.type_dim = 9+1
        self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_3 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_4 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_3 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_4 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_5 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_6 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        # self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
        #                                             relu=True)

        self.downsample3_0 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=True),
            # nn.Conv2d(64, 128, kernel_size=1, bias=True),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.enc_chn = 128
        # self.downsample3_0 = nn.Sequential(
        #     nn.Conv2d(64, 128, kernel_size=1, stride=1, bias=True),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU()
        # )
        # self.regular3_1 = RegularBottleneck(self.enc_chn, dilation=4, padding=4, dropout_prob=0.1, relu=True)
        # self.regular3_2 = RegularBottleneck(self.enc_chn, dilation=4, padding=4, dropout_prob=0.1, relu=True)

        self.regular3_1 = RegularBottleneck(128, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # self.rfb = BasicRFB_HZ_NOSCALE(self.enc_chn, self.enc_chn)
        # self.spp = SPP(128, 128)

        self.lateral_0 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )

        # deconv0
        self.deconv0 = nn.Sequential(
            nn.ConvTranspose2d(self.enc_chn, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )


        self.up_conv0 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv2
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(32, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(32, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.branch_chn = 16
        self.fc_input_feature = self.branch_chn * int(self.input_size[0] / 32) * int(
            self.input_size[1] / 32)  # default: 256x128

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, 2),
            nn.Sigmoid()
        )
        # define loss scale
        self.scale_background = 0.4
        self.scale_center_lane = 3.0 # 3.0
        self.scale_stop_lane = 2.0 # 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.1
        self.scale_void = 0.5
        self.scale_lane_type = 0.075 # 0.075
        self.scale_lane_color = 0.075 # 0.075
        self.scale_vp = 1.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        self.ce_loss = OhemCELoss(weights=weight_seg)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x = self.regular1_2(x)
        x = self.regular1_3(x)
        x_1 = self.regular1_4(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x = self.regular2_2(x)
        x = self.regular2_3(x)
        x = self.regular2_4(x)
        x = self.regular2_5(x)
        x_2 = self.regular2_6(x)

        # Stage 3 - Encoder
        x = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        # x_3 = x
        x_3 = self.regular3_3(x)

        # x_3_rfb = self.rfb(x_3)
        x_3_rfb = x_3
        # x_3_rfb = self.spp(x_3)

        # Seg
        x_4 = self.deconv0(x_3_rfb)
        x_1 = self.lateral_0(x_1)
        x_4 = torch.cat([x_4, x_1], 1)
        x_4 = self.up_conv0(x_4)

        x_5 = self.deconv1(x_4)

        seg_pred = self.deconv2(x_5)

        # Exist
        x_e = self.exist_layer1(x_3)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_3)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_3)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_3)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        # # *************** ONNX convert ***************
        # seg_pred = torch.argmax(seg_pred, dim=1, keepdim=True).float()
        # type_pred = torch.softmax(type_pred, 1).view(-1, 36)  # 4*9
        # color_pred = torch.softmax(color_pred, 1).view(-1, 12)  # 4*3
        #
        # return exist_pred, seg_pred, type_pred, color_pred, vp_pred

        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # loss_rmi = self.rmi_loss(seg_pred, seg_gt)
            # loss_seg = loss_rmi

            # # top loss
            # top_loss_scale = 0.25
            # crop_height = img.size(2) // 3
            # crop_pred = seg_pred[:, :, 0:crop_height, :]
            # crop_gt = seg_gt[:, 0:crop_height, :]
            # loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            # loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss_type = self.ce_loss_type(type_pred, type_gt)
            loss_color = self.ce_loss_color(color_pred, color_gt)
            loss_vp = self.l2_loss(vp_pred, vp_gt)
            # loss_vp = vp_loss(vp_pred, vp_gt)
            # loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)

            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                   loss_color * self.scale_lane_color + loss_vp * self.scale_vp
            # loss = loss_seg

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss
        # return seg_pred, exist_pred, vp_pred, type_pred, color_pred, \
        #        loss_seg, loss_exist, loss_vp, loss_type, loss_color, loss

def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p
class Conv(nn.Module):
    # Standard convolution
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU() # nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    def forward_fuse(self, x):
        return self.act(self.conv(x))

class SPP(nn.Module):
    # Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729
    def __init__(self, c1, c2, k=(3, 5)):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        x = self.cv1(x)
        x = self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))
        return x
class LANENET_C40A_OS8_NEW128_BLOCK2244(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False
    ):
        super(LANENET_C40A_OS8_NEW128_BLOCK2244, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1 #
        self.type_dim = 9+1
        self.color_dim = 3+1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        ir = 2
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 4 - Encoder
        self.downsample4_0 = DownsamplingBottleneck(128, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular4_1 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_2 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_3 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_4 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        self.enc_chn = 128


        # self.rfb = BasicRFB_HZ_NOSCALE(self.enc_chn, self.enc_chn)
        self.spp = SPP(128, 128)

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(self.enc_chn, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv3
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.lateral_3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.up_conv3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # deconv4
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(16, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.branch_chn = 16
        self.fc_input_feature = self.branch_chn * int(self.input_size[0] / 128) * int(
            self.input_size[1] / 128)  # default: 512x256

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, 2),
            nn.Sigmoid()
        )
        # define loss scale
        self.scale_background = 0.4
        self.scale_center_lane = 3.0 # 3.0
        self.scale_stop_lane = 2.0 # 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.1
        self.scale_void = 0.5
        self.scale_lane_type = 0.075 # 0.075
        self.scale_lane_color = 0.075 # 0.075
        self.scale_vp = 1.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        self.ce_loss = OhemCELoss(weights=weight_seg)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()
        # self.l2_loss = OhemL2Loss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x_1 = self.regular1_2(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x_2 = self.regular2_2(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        # Stage 4 - Encoder
        x, max_indices4_0 = self.downsample4_0(x_3)
        x = self.regular4_1(x)
        x = self.regular4_2(x)
        x = self.regular4_3(x)
        x_4 = self.regular4_4(x)

        x_spp = self.spp(x_4)

        # Decoder1
        x_d1 = self.deconv1(x_spp)
        x_l1 = self.lateral_1(x_3)
        x_c1 = torch.cat([x_d1, x_l1], 1)
        x_u1 = self.up_conv1(x_c1)
        # Decoder2
        x_d2 = self.deconv2(x_u1)
        x_l2 = self.lateral_2(x_2)
        x_c2 = torch.cat([x_d2, x_l2], 1)
        x_u2 = self.up_conv2(x_c2)
        # Decoder3
        x_d3 = self.deconv3(x_u2)
        x_l3 = self.lateral_3(x_1)
        x_c3 = torch.cat([x_d3, x_l3], 1)
        x_u3 = self.up_conv3(x_c3)

        seg_pred = self.deconv4(x_u3)

        # Exist
        x_e = self.exist_layer1(x_4)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_4)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_4)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_4)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        # # *************** ONNX convert ***************
        # seg_pred = torch.argmax(seg_pred, dim=1, keepdim=True).float()
        # type_pred = torch.softmax(type_pred, 1).view(-1, 36)  # 4*9
        # color_pred = torch.softmax(color_pred, 1).view(-1, 12)  # 4*3
        #
        return seg_pred, type_pred, color_pred, vp_pred

        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:
            seg_gt = F.interpolate(seg_gt.type(torch.float).unsqueeze(1), scale_factor=(0.5, 0.5), mode='nearest').type(
                torch.long).squeeze(1)  # resize
            loss_seg = self.ce_loss(seg_pred, seg_gt)
            # loss_rmi = self.rmi_loss(seg_pred, seg_gt)
            # loss_seg = loss_rmi

            # # top loss
            # top_loss_scale = 0.25
            # crop_height = img.size(2) // 3
            # crop_pred = seg_pred[:, :, 0:crop_height, :]
            # crop_gt = seg_gt[:, 0:crop_height, :]
            # loss_seg_top = self.ce_loss(crop_pred, crop_gt)
            # loss_seg = loss_seg + top_loss_scale * loss_seg_top

            loss_exist = self.bce_loss(exist_pred, exist_gt)
            loss_type = self.ce_loss_type(type_pred, type_gt)
            loss_color = self.ce_loss_color(color_pred, color_gt)
            loss_vp = self.l2_loss(vp_pred, vp_gt)
            # loss_vp = vp_loss(vp_pred, vp_gt)
            # loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)

            loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                   loss_color * self.scale_lane_color + loss_vp * self.scale_vp
            # loss = loss_seg
            # loss = loss_vp * self.scale_vp

        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss
        # return seg_pred, exist_pred, vp_pred, type_pred, color_pred, \
        #        loss_seg, loss_exist, loss_vp, loss_type, loss_color, loss

class LANENET_C40A_OS8_NEW128_BLOCK2244_WITHROADEDGE_DECODER(nn.Module):
    def __init__(
            self,
            input_size,
            num_classes=5,
            ms_ks=9,
            sad=False,
            pretrained=True,
            encoder_relu=False,
    ):
        super(LANENET_C40A_OS8_NEW128_BLOCK2244_WITHROADEDGE_DECODER, self).__init__()
        self.input_size = input_size    # w, h
        # self.lane_num = 8
        self.lane_num_exist = 5
        self.lane_num_type_color = 4

        self.seg_dim = 6+1 # 8+1 #
        self.type_dim = 9+1
        self.color_dim = 3+1
        self.roadedge_dim = 2 + 1

        self.initial_block = InitialBlock(3, 16, padding=1, relu=True)

        # Stage 1 - Encoder
        self.downsample1_0 = DownsamplingBottleneck(16, 32, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular1_1 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular1_2 = RegularBottleneck(32, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 2 - Encoder
        self.downsample2_0 = DownsamplingBottleneck(32, 64, padding=1, return_indices=True, dropout_prob=0.1, relu=True)
        self.regular2_1 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular2_2 = RegularBottleneck(64, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 3 - Encoder
        ir = 2
        self.downsample3_0 = DownsamplingBottleneck(64, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular3_1 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_2 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_3 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular3_4 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        # Stage 4 - Encoder
        self.downsample4_0 = DownsamplingBottleneck(128, 128, padding=1, return_indices=True, dropout_prob=0.1,
                                                    relu=True)
        self.regular4_1 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_2 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_3 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)
        self.regular4_4 = RegularBottleneck(128, internal_ratio=ir, dilation=1, padding=1, dropout_prob=0.1, relu=True)

        self.enc_chn = 128


        # self.rfb = BasicRFB_HZ_NOSCALE(self.enc_chn, self.enc_chn)
        self.spp = SPP(128, 128)

        # deconv1
        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(self.enc_chn, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.lateral_1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.up_conv1 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv2
        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.lateral_2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.up_conv2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv3
        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.lateral_3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.up_conv3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # deconv4
        self.deconv4 = nn.Sequential(
            nn.ConvTranspose2d(16, self.seg_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        # Decoder for road edge
        # deconv1
        self.deconv1_roadedge = nn.Sequential(
            nn.ConvTranspose2d(self.enc_chn, 64, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.lateral_1_roadedge = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.up_conv1_roadedge = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        # deconv2
        self.deconv2_roadedge = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.lateral_2_roadedge = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.up_conv2_roadedge = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # deconv3
        self.deconv3_roadedge = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2, padding=0, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )
        self.lateral_3_roadedge = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.up_conv3_roadedge = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1, stride=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # deconv4
        self.deconv4_roadedge = nn.Sequential(
            nn.ConvTranspose2d(16, self.roadedge_dim, kernel_size=2, stride=2, padding=0, bias=True)
        )

        self.branch_chn = 16
        self.fc_input_feature = self.branch_chn * int(self.input_size[0] / 128) * int(
            self.input_size[1] / 128)  # default: 512x256

        # Exist branch
        self.exist_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.exist_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )

        self.exist_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )

        self.exist_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, self.lane_num_exist),
            nn.Sigmoid()
        )

        # Lane type branch
        self.type_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.type_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.type_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.type_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.type_dim - 1) * self.lane_num_type_color),
        )

        # Lane color branch
        self.color_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.color_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.color_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.color_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, (self.color_dim - 1) * self.lane_num_type_color),
        )

        # Vanish point branch
        self.vp_layer1 = nn.Sequential(
            nn.Conv2d(self.enc_chn, 32, kernel_size=1, bias=True),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        self.vp_layer2 = nn.Sequential(
            nn.Conv2d(32, self.branch_chn, kernel_size=3, stride=2, padding=1, bias=True),
            nn.BatchNorm2d(self.branch_chn),
            nn.ReLU()
        )
        self.vp_layer3 = nn.Sequential(
            nn.AvgPool2d(2, 2),
        )
        self.vp_layer4 = nn.Sequential(
            nn.Linear(self.fc_input_feature, self.enc_chn),
            nn.ReLU(),
            nn.Linear(self.enc_chn, 2),
            nn.Sigmoid()
        )
        # define loss scale
        self.scale_background = 0.4
        self.scale_center_lane = 3.0 # 3.0
        self.scale_stop_lane = 2.0 # 1.5
        self.scale_road_edge = 1.5
        self.scale_seg = 1.0

        self.scale_lane_exist = 0.1
        self.scale_void = 0.5
        self.scale_lane_type = 0.075 # 0.075
        self.scale_lane_color = 0.075 # 0.075
        self.scale_vp = 1.0 # 20.0

        # weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
        #                            self.scale_stop_lane, self.scale_center_lane, self.scale_road_edge, self.scale_road_edge])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        weight_seg = torch.tensor([self.scale_background, 1, 1, 1, 1,
                                   self.scale_stop_lane, self.scale_center_lane])
        # self.ce_loss = nn.CrossEntropyLoss(weight=weight_seg)

        self.ce_loss = OhemCELoss(weights=weight_seg)
        # weight_roadedge = torch.tensor([self.scale_background / 2.0, 1, 1])
        weight_roadedge = torch.tensor([0.4, 1, 1])
        self.roadedge_ce_loss = OhemCELoss(weights=weight_roadedge)

        # from utils import rmi_loss
        # self.rmi_loss = rmi_loss.RMILoss(num_classes=9)

        self.bce_loss = nn.BCELoss()

        # lane type loss
        weight_cls = torch.tensor([self.scale_void, 1, 1, 1, 1, 1, 1, 1, 1])
        self.ce_loss_type = nn.CrossEntropyLoss(weight=weight_cls, ignore_index=9)

        # lane color loss
        weight_col = torch.tensor([self.scale_void, 1, 1])
        self.ce_loss_color = nn.CrossEntropyLoss(weight=weight_col, ignore_index=3)

        # vanish point
        self.l2_loss = nn.MSELoss()


    def forward(self, img, seg_gt=None, exist_gt=None, type_gt=None, color_gt=None, vp_gt=None, datasetIndex=None):
        x_0 = self.initial_block(img)

        # Stage 1 - Encoder
        x, max_indices1_0 = self.downsample1_0(x_0)
        x = self.regular1_1(x)
        x_1 = self.regular1_2(x)

        # Stage 2 - Encoder
        x, max_indices2_0 = self.downsample2_0(x_1)
        x = self.regular2_1(x)
        x_2 = self.regular2_2(x)

        # Stage 3 - Encoder
        x, max_indices3_0 = self.downsample3_0(x_2)
        x = self.regular3_1(x)
        x = self.regular3_2(x)
        x = self.regular3_3(x)
        x_3 = self.regular3_4(x)

        # Stage 4 - Encoder
        x, max_indices4_0 = self.downsample4_0(x_3)
        x = self.regular4_1(x)
        x = self.regular4_2(x)
        x = self.regular4_3(x)
        x_4 = self.regular4_4(x)

        x_spp = self.spp(x_4)

        # Decoder1
        x_d1 = self.deconv1(x_spp)
        x_l1 = self.lateral_1(x_3)
        x_c1 = torch.cat([x_d1, x_l1], 1)
        x_u1 = self.up_conv1(x_c1)
        # Decoder2
        x_d2 = self.deconv2(x_u1)
        x_l2 = self.lateral_2(x_2)
        x_c2 = torch.cat([x_d2, x_l2], 1)
        x_u2 = self.up_conv2(x_c2)
        # Decoder3
        x_d3 = self.deconv3(x_u2)
        x_l3 = self.lateral_3(x_1)
        x_c3 = torch.cat([x_d3, x_l3], 1)
        x_u3 = self.up_conv3(x_c3)

        seg_pred = self.deconv4(x_u3)

        # Roadedge Decoder
        x_d1_roadedge = self.deconv1_roadedge(x_spp)
        x_l1_roadedge = self.lateral_1_roadedge(x_3)
        x_c1_roadedge = torch.cat([x_d1_roadedge, x_l1_roadedge], 1)
        x_u1_roadedge = self.up_conv1_roadedge(x_c1_roadedge)
        # Decoder2
        x_d2_roadedge = self.deconv2_roadedge(x_u1_roadedge)
        x_l2_roadedge = self.lateral_2_roadedge(x_2)
        x_c2_roadedge = torch.cat([x_d2_roadedge, x_l2_roadedge], 1)
        x_u2_roadedge = self.up_conv2_roadedge(x_c2_roadedge)
        # Decoder3
        x_d3_roadedge = self.deconv3_roadedge(x_u2_roadedge)
        x_l3_roadedge = self.lateral_3_roadedge(x_1)
        x_c3_roadedge = torch.cat([x_d3_roadedge, x_l3_roadedge], 1)
        x_u3_roadedge = self.up_conv3_roadedge(x_c3_roadedge)

        roadedge_pred = self.deconv4_roadedge(x_u3_roadedge)

        # Exist
        x_e = self.exist_layer1(x_4)
        x_e = self.exist_layer2(x_e)
        x_e = self.exist_layer3(x_e)
        x_e = x_e.view(-1, self.fc_input_feature)
        exist_pred = self.exist_layer4(x_e)

        # Type
        x_t = self.type_layer1(x_4)
        x_t = self.type_layer2(x_t)
        x_t = self.type_layer3(x_t)
        x_t = x_t.view(-1, self.fc_input_feature)
        x_t = self.type_layer4(x_t)
        type_pred = x_t.view(-1, self.type_dim - 1, self.lane_num_type_color)

        # Color
        x_c = self.color_layer1(x_4)
        x_c = self.color_layer2(x_c)
        x_c = self.color_layer3(x_c)
        x_c = x_c.view(-1, self.fc_input_feature)
        x_c = self.color_layer4(x_c)
        color_pred = x_c.view(-1, self.color_dim - 1, self.lane_num_type_color)

        # Vp
        x_vp = self.vp_layer1(x_4)
        x_vp = self.vp_layer2(x_vp)
        x_vp = self.vp_layer3(x_vp)
        x_vp = x_vp.view(-1, self.fc_input_feature)
        vp_pred = self.vp_layer4(x_vp)

        # # *************** ONNX convert ***************
        # seg_pred = torch.argmax(seg_pred, dim=1, keepdim=True).float()
        # type_pred = torch.softmax(type_pred, 1).view(-1, 36)  # 4*9
        # color_pred = torch.softmax(color_pred, 1).view(-1, 12)  # 4*3
        #
        # return exist_pred, seg_pred, type_pred, color_pred, vp_pred
        return seg_pred, type_pred, color_pred, vp_pred, roadedge_pred
        def vp_loss(vp_pred, vp_gt):
            """
            The l2 loss that could filter some outliers(e.g. vanish point:[0.0, 0.0])
            """

            l2_loss = nn.MSELoss(reduce=False)
            loss = l2_loss(vp_pred, vp_gt)

            keep_index = vp_gt > 0.001

            keep_loss = loss[keep_index]

            loss_mean = torch.mean(keep_loss)

            return loss_mean

        if seg_gt is not None and exist_gt is not None and \
                type_gt is not None and color_gt is not None and vp_gt is not None:

            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

            # dataset 1 loss
            dataset1_index = torch.where(datasetIndex == 1)[0]
            if dataset1_index.shape[0] > 0:
                seg_gt = F.interpolate(seg_gt.type(torch.float).unsqueeze(1), scale_factor=(0.5, 0.5),
                                       mode='nearest').type(torch.long).squeeze(1)  # resize
                loss_seg = self.ce_loss(seg_pred, seg_gt)
                loss_exist = self.bce_loss(exist_pred, exist_gt)
                loss_type = self.ce_loss_type(type_pred, type_gt)
                loss_color = self.ce_loss_color(color_pred, color_gt)
                loss_vp = self.l2_loss(vp_pred, vp_gt)
                # loss = loss_seg * self.scale_seg + loss_exist * self.scale_lane_exist + loss_type * self.scale_lane_type + \
                #        loss_color * self.scale_lane_color + loss_vp * self.scale_vp
                loss = loss_seg + loss_exist + loss_type + loss_color + loss_vp # 1.0

            # dataset 2 loss for roadedge
            w_dataset2 = 1.0 # 0.5 # 0.1 # 0.2 # 0.5 # 1.0 # 3.0 # 2.0 1.0
            dataset2_index = torch.where(datasetIndex == 2)[0]
            if dataset2_index.shape[0] > 0:
                seg_gt = F.interpolate(seg_gt.type(torch.float).unsqueeze(1), scale_factor=(0.5, 0.5),
                                       mode='nearest').type(torch.long).squeeze(1)  # resize
                loss_dataset2 = self.roadedge_ce_loss(roadedge_pred, seg_gt)
                loss += loss_dataset2 * w_dataset2
        else:
            loss_seg = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_exist = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_type = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_color = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss_vp = torch.tensor(0, dtype=img.dtype, device=img.device)
            loss = torch.tensor(0, dtype=img.dtype, device=img.device)

        return seg_pred, roadedge_pred, exist_pred, type_pred, color_pred, vp_pred, \
               loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss
        # return roadedge_pred, exist_pred, type_pred, color_pred, vp_pred, \
        #        loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss
        # return seg_pred, exist_pred, type_pred, color_pred, vp_pred, \
        #        loss_seg, loss_exist, loss_type, loss_color, loss_vp, loss

if __name__ == '__main__':
    imh, imw = 256, 512 # 192, 384 # 128, 256 #
    input = torch.Tensor(1, 3, imh, imw)    # NCHW

    # net = LANENET_HORIZON_V3_JPF2_RFB_DEC_EXIST([imw, imh])           # Seg -- folps:250.269824M, params: 0.521864M
    # net = LANENET_HORIZON_V3_JPF2_RFB64_DEC_EXIST([imw, imh])           # Seg -- folps:240.01344M, params: 0.490888M

    # net = LANENET_C40A([imw, imh])
    # net = LANENET_C40A_OS8([imw, imh])
    # net = LANENET_C40A_OS8_NEW128([imw, imh])   # Seg -- folps:350.053248M, params: 0.706685M
    # net = LANENET_C40A_OS8_NEW128_512([imw, imh])   # Seg -- folps:1174.059904M, params: 1.488925M  Seg -- folps:293.520256M, params: 0.702493M
    # net = LANENET_C40A_OS8_NEW128_512_NOSKIP([imw, imh])  # Seg -- folps:822.5248M, params: 1.365373M   Seg -- folps:287.92512M, params: 0.595709M

    # net = LANENET_C40A_OS8_STDCLIGHT([imw, imh])    # Seg -- folps:513.833856M, params: 1.130005M   Seg -- folps:287.701888M, params: 1.125813M  Seg -- folps:324.459392M, params: 1.143761M
    # net = LANENET_C40A_OS8_STDC([imw, imh])         # Seg -- folps:920.33728M, params: 1.273837M    Seg -- folps:591.18272M, params: 1.257069M

    # Seg -- folps:266.491904M, params: 0.513016M
    # Seg -- folps:267.178624M, params: 0.522896M (+ exist)
    # Seg -- folps:267.871488M, params: 0.538968M (+ exist + type)
    # Seg -- folps:268.560256M, params: 0.550912M  (+ exist + type + color)
    # Seg -- folps:269.246208M, params: 0.560018M  (+ exist + type + color + vp)

    # Seg -- folps:1043.150336M, params: 0.576365M [256x512]

    # net = LANENET_C40A_SEG([imw, imh])

    # seg_gt = torch.ones(1, imh, imw).type(torch.long)
    # exist_gt = torch.Tensor([1, 1, 1, 1])
    # out_x_8 = net(input, seg_gt, exist_gt)[0]
    # print(out_x_8.size())

    # net = LANENET_C40A_V2([imw, imh])
    # # Seg -- folps:665.718144M, params: 0.577069M [256x512]

    # net = LANENET_C40A_OS8_RES18([imw, imh])

    # net = LANENET_C40A_OS8_NEW128_BLOCK463([imw, imh])  # Seg -- folps:336.42176M, params: 0.680061M
    net = LANENET_C40A_OS8_NEW128_BLOCK2244([imw, imh]) # Seg -- folps:96.805376M, params: 0.519069M    # Seg -- folps:387.200384M, params: 0.568221M  Seg -- folps:479.278464M, params: 0.855965M
    # net = LANENET_C40A_MOBILENETV2_CH160([imw, imh])    # Seg -- folps:823.752064M, params: 1.539319M
    from thop import profile
    flops, params = profile(net, inputs=(input,))
    print('Seg -- folps:' + str(flops / 10 ** 6) + 'M, params: ' + str(params / 10 ** 6) + 'M')