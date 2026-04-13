import torch.nn as nn
import math

from .modules import TernarizeConv2d, TernarizeLinear

__all__ = ['lenet5_ternary']


def init_model(model):
    for m in model.modules():
        if isinstance(m, (TernarizeConv2d, TernarizeLinear)):
            # He 初始化，对低精度网络更稳定
            nn.init.kaiming_normal_(m.weight, mode='fan_out')
        elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.weight.data.fill_(1.0)
            m.bias.data.zero_()


class LeNet5_Ternary(nn.Module):
    def __init__(self, num_classes=10):
        super(LeNet5_Ternary, self).__init__()

        # ======================
        # C1
        # ======================
        self.conv1 = TernarizeConv2d(
            1, 6, kernel_size=5, stride=1, padding=0, bias=False
        )
        self.bn1 = nn.BatchNorm2d(6)
        self.act1 = nn.Hardtanh(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # ======================
        # C2
        # ======================
        self.conv2 = TernarizeConv2d(
            6, 16, kernel_size=5, stride=1, padding=0, bias=False
        )
        self.bn2 = nn.BatchNorm2d(16)
        self.act2 = nn.Hardtanh(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # ======================
        # FC Layers
        # ======================
        # feature map: 16 x 5 x 5 = 400
        self.fc1 = TernarizeLinear(16 * 5 * 5, 120, bias=False)
        self.bn3 = nn.BatchNorm1d(120)
        self.act3 = nn.Hardtanh(inplace=True)

        self.fc2 = TernarizeLinear(120, 84, bias=False)
        self.bn4 = nn.BatchNorm1d(84)
        self.act4 = nn.Hardtanh(inplace=True)

        # ⚠ 输出层：保持 FP32（稳定 & 论文常规）
        self.fc3 = nn.Linear(84, num_classes, bias=True)

        init_model(self)

    def forward(self, x):
        # C1
        x = self.pool1(self.act1(self.bn1(self.conv1(x))))
        # C2
        x = self.pool2(self.act2(self.bn2(self.conv2(x))))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC
        x = self.act3(self.bn3(self.fc1(x)))
        x = self.act4(self.bn4(self.fc2(x)))
        x = self.fc3(x)

        return x


def lenet5_ternary(**kwargs):
    num_classes = kwargs.get('num_classes', 10)
    return LeNet5_Ternary(num_classes=num_classes)
