import torch.nn as nn

from .modules import TernarizeLinear

__all__ = ['mnist_mlp_ternary']


class MnistMLPTernary(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.returns_log_probs = True
        self.infl_ratio = 1
        self.fc1 = TernarizeLinear(784, 2048 * self.infl_ratio)
        self.bn1 = nn.BatchNorm1d(2048 * self.infl_ratio)
        self.act1 = nn.Hardtanh()
        self.fc2 = TernarizeLinear(2048 * self.infl_ratio, 2048 * self.infl_ratio)
        self.bn2 = nn.BatchNorm1d(2048 * self.infl_ratio)
        self.act2 = nn.Hardtanh()
        self.fc3 = TernarizeLinear(2048 * self.infl_ratio, 2048 * self.infl_ratio)
        self.bn3 = nn.BatchNorm1d(2048 * self.infl_ratio)
        self.act3 = nn.Hardtanh()
        self.drop = nn.Dropout(0.5)
        self.fc4 = nn.Linear(2048 * self.infl_ratio, num_classes)
        self.logsoftmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.act1(self.bn1(self.fc1(x)))
        x = self.act2(self.bn2(self.fc2(x)))
        x = self.act3(self.bn3(self.drop(self.fc3(x))))
        x = self.fc4(x)
        return self.logsoftmax(x)


def mnist_mlp_ternary(**kwargs):
    return MnistMLPTernary(num_classes=kwargs.get('num_classes', 10))
