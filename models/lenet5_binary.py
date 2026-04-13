import math

import torch.nn as nn

from .modules import BinarizeConv2d, BinarizeLinear

__all__ = ["lenet5_binary"]


def init_model(model):
    for module in model.modules():
        if isinstance(module, BinarizeConv2d):
            n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            module.weight.data.normal_(0, math.sqrt(2.0 / n))
        elif isinstance(module, BinarizeLinear):
            n = module.weight.size(1)
            module.weight.data.normal_(0, math.sqrt(2.0 / n))
        elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            module.weight.data.fill_(1)
            module.bias.data.zero_()


class LeNet5_Binary(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.returns_log_probs = True

        self.conv1 = BinarizeConv2d(1, 6, kernel_size=5, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(6)
        self.tanh1 = nn.Hardtanh(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = BinarizeConv2d(6, 16, kernel_size=5, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(16)
        self.tanh2 = nn.Hardtanh(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.fc1 = BinarizeLinear(16 * 5 * 5, 120, bias=False)
        self.bn3 = nn.BatchNorm1d(120)
        self.tanh3 = nn.Hardtanh(inplace=True)

        self.fc2 = BinarizeLinear(120, 84, bias=False)
        self.bn4 = nn.BatchNorm1d(84)
        self.tanh4 = nn.Hardtanh(inplace=True)

        self.fc3 = BinarizeLinear(84, num_classes, bias=False)
        self.bn5 = nn.BatchNorm1d(num_classes)
        self.logsoftmax = nn.LogSoftmax(dim=1)

        init_model(self)
        self.regime = {
            0: {"optimizer": "Adam", "lr": 5e-3},
            20: {"lr": 1e-3},
            40: {"lr": 5e-4},
            60: {"lr": 1e-4},
            80: {"lr": 1e-5},
        }

    def forward(self, x):
        x = self.pool1(self.tanh1(self.bn1(self.conv1(x))))
        x = self.pool2(self.tanh2(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = self.tanh3(self.bn3(self.fc1(x)))
        x = self.tanh4(self.bn4(self.fc2(x)))
        x = self.fc3(x)
        x = self.bn5(x)
        return self.logsoftmax(x)


def lenet5_binary(**kwargs):
    return LeNet5_Binary(num_classes=kwargs.get("num_classes", 10))
