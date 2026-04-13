import math

import torch.nn as nn

from .modules import TernarizeConv2d, TernarizeLinear

__all__ = ["resnet_ternary"]


def ternary_conv3x3(in_planes, out_planes, stride=1):
    return TernarizeConv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def init_model(model):
    for module in model.modules():
        if isinstance(module, TernarizeConv2d):
            n = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
            module.weight.data.normal_(0, math.sqrt(2.0 / n))
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1)
            module.bias.data.zero_()


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None, do_bntan=True):
        super().__init__()
        self.conv1 = ternary_conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.tanh1 = nn.Hardtanh(inplace=True)
        self.conv2 = ternary_conv3x3(planes, planes)
        self.tanh2 = nn.Hardtanh(inplace=True)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.do_bntan = do_bntan

    def forward(self, x):
        residual = x.clone()

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.tanh1(out)
        out = self.conv2(out)

        if self.downsample is not None:
            residual = self.downsample(residual)

        out += residual
        if self.do_bntan:
            out = self.bn2(out)
            out = self.tanh2(out)
        return out


class ResNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Declare module attributes in base class so static analyzers
        # (Pylance/Pyright) can resolve members used in forward().
        self.conv1 = nn.Identity()
        self.maxpool = nn.Identity()
        self.bn1 = nn.Identity()
        self.tanh1 = nn.Identity()
        self.layer1 = nn.Identity()
        self.layer2 = nn.Identity()
        self.layer3 = nn.Identity()
        self.layer4 = nn.Identity()
        self.avgpool = nn.Identity()
        self.bn2 = nn.Identity()
        self.tanh2 = nn.Identity()
        self.fc = nn.Identity()
        self.bn3 = nn.Identity()
        self.logsoftmax = nn.Identity()

    def _make_layer(self, block, planes, blocks, stride=1, do_bntan=True):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                TernarizeConv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks - 1):
            layers.append(block(self.inplanes, planes))
        layers.append(block(self.inplanes, planes, do_bntan=do_bntan))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.bn1(x)
        x = self.tanh1(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.bn2(x)
        x = self.tanh2(x)
        x = self.fc(x)
        x = self.bn3(x)
        return self.logsoftmax(x)


class ResNet_cifar10(ResNet):
    def __init__(self, num_classes=10, block=BasicBlock, depth=18):
        super().__init__()
        self.returns_log_probs = True
        self.inflate = 5
        self.inplanes = 16 * self.inflate
        n = int((depth - 2) / 6)

        self.conv1 = TernarizeConv2d(
            3,
            16 * self.inflate,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.maxpool = nn.Identity()
        self.bn1 = nn.BatchNorm2d(16 * self.inflate)
        self.tanh1 = nn.Hardtanh(inplace=True)
        self.tanh2 = nn.Hardtanh(inplace=True)
        self.layer1 = self._make_layer(block, 16 * self.inflate, n)
        self.layer2 = self._make_layer(block, 32 * self.inflate, n, stride=2)
        self.layer3 = self._make_layer(block, 64 * self.inflate, n, stride=2, do_bntan=False)
        self.layer4 = nn.Identity()
        self.avgpool = nn.AvgPool2d(8)
        self.bn2 = nn.BatchNorm1d(64 * self.inflate)
        self.bn3 = nn.BatchNorm1d(10)
        self.logsoftmax = nn.LogSoftmax(dim=1)
        self.fc = TernarizeLinear(64 * self.inflate, num_classes)

        init_model(self)
        self.regime = {
            0: {"optimizer": "Adam", "lr": 5e-3},
            101: {"lr": 1e-3},
            142: {"lr": 5e-4},
            184: {"lr": 1e-4},
            220: {"lr": 1e-5},
        }


def resnet_ternary(**kwargs):
    num_classes, depth, dataset = map(kwargs.get, ["num_classes", "depth", "dataset"])
    if dataset == "cifar10":
        return ResNet_cifar10(
            num_classes=num_classes or 10,
            block=BasicBlock,
            depth=depth or 18,
        )
    raise ValueError("resnet_ternary currently supports only CIFAR10.")
