# 量化技术详解 - modules.py

## 概述

`modules.py`包含了低精度神经网络的核心量化机制实现，包括：
- **二进制化（Binarization）**：权重和激活量化到±1
- **三进制化（Ternarization）**：权重量化到{-1, 0, +1}
- **自定义层**：BinarizeLinear、BinarizeConv2d、TernarizeLinear、TernarizeConv2d

---

## 核心概念

### 逐层量化流程

```
FP32权重/激活 → 量化 → {±1}或{-1,0,+1} → 计算 → 梯度反传
```

### 前向传播（Forward）

各量化方法都遵循三个步骤：

1. **缩放**：计算缩放因子s（通常为绝对值最大值）
2. **量化**：应用符号函数或阈值
3. **恢复**：乘以缩放因子恢复数值范围

### 反向传播（Backward）

使用**直通估计（Straight-Through Estimator, STE）**：
- 量化函数不可导 → 前向用量化，反向直接传梯度
- 简化实现，训练相对稳定

---

## 类和函数详解

### 1. `Binarize`类 - 权重和激活二进制化

#### 类定义
```python
class Binarize(InplaceFunction):
    @staticmethod
    def forward(ctx, input, quant_mode="det", allow_scale=False, inplace=False)
```

#### 参数说明

| 参数 | 类型 | 说明 | 有效值 |
|------|------|------|--------|
| input | Tensor | 输入张量 | 任意形状 |
| quant_mode | str | 量化模式 | "det"确定性、"sto"随机性 |
| allow_scale | bool | 是否学习缩放因子 | True/False |
| inplace | bool | 原地操作（节省内存） | True/False |

#### 前向过程（deterministic模式）

```python
# 计算缩放因子
scale = output.abs().max() if allow_scale else 1

# 归一化 → 符号 → 恢复
output = output.div(scale).sign().mul(scale)
```

**示例**：
```python
输入: [-0.8, 0.3, -1.2, 0.5]
scale = 1.2
归一化: [-0.667, 0.25, -1.0, 0.417]
符号: [-1, +1, -1, +1]
恢复: [-1.2, +1.2, -1.2, +1.2]
```

#### 前向过程（stochastic模式）

```python
# 添加均匀噪声后再量化
noise = torch.rand_like(output).add(-0.5)  # [-0.5, 0.5)之间
output = output.div(scale).add_(1).div_(2)  # 映射到[0,1]
output = output.add_(noise).clamp_(0,1).round()  # 噪声量化
output = output.mul_(2).add_(-1).mul(scale)  # 恢复到{-1,+1}
```

**作用**：增加训练随机性，可能提高泛化能力

#### 使用场景

```python
# 权重量化
weight_b = binarized(weight, quant_mode="det")

# 激活量化（通常用stochastic）
activation_b = binarized(activation, quant_mode="sto")
```

---

### 2. `binarized()`函数 - 便利封装

```python
def binarized(input, quant_mode="det"):
    return Binarize.apply(input, quant_mode)
```

简化对`Binarize`类的调用。

---

### 3. `Quantize`类 - 通用多bit量化

#### 用途

将权重/激活量化到指定的bit数（如4bit、8bit）。

#### 前向过程

```python
# 计算缩放因子
scale = (2**numBits - 1) / (output.max() - output.min())

# 缩放和截断
output = output.mul(scale).clamp(-2**(numBits-1)+1, 2**(numBits-1))

# 四舍五入和恢复
if quant_mode == "det":
    output = output.round().div(scale)
else:
    output = output.round().add(torch.rand_like(output).add(-0.5)).div(scale)
```

#### 参数

| 参数 | 含义 |
|------|------|
| numBits | 量化位数（4、8等） |
| quant_mode | 确定性或随机量化 |

#### 示例

```python
# 4bit量化
logits = quantize(model_output, quant_mode="det", numBits=4)
```

---

### 4. `Ternarize`类 - 三进制量化

#### 量化值

权重被量化到 **{-1, 0, +1}** 三个离散值。

#### 前向过程（确定性）

```python
# 计算阈值：0.7倍的平均绝对值
abs_val = output.abs()
delta = 0.7 * abs_val.mean()

# 创建掩码
mask_zero = abs_val.lt(delta)  # 绝对值小于delta的位置

# 应用掩码
output_sign = output.sign()  # {-1, 0, +1}（0不变）
output = output_sign.masked_fill(mask_zero, 0)  # 小值设为0
```

#### 示例

```
权重原值: [-1.2, -0.3, 0.1, 0.8, 1.5]
绝对值: [1.2, 0.3, 0.1, 0.8, 1.5]
平均值: 0.76
delta: 0.7 * 0.76 = 0.532

应用阈值:
- |-1.2| = 1.2 > 0.532 → -1
- |-0.3| = 0.3 < 0.532 → 0
- |0.1| = 0.1 < 0.532 → 0
- |0.8| = 0.8 > 0.532 → +1
- |1.5| = 1.5 > 0.532 → +1

量化结果: [-1, 0, 0, +1, +1]
```

#### 关键参数解析

- **0.7系数**：经验值，来自论文。作用是保留约30%的权重为0

#### 反向传播

```python
def backward(ctx, grad_output):
    return grad_output, None, None  # 直通估计
```

---

### 5. `ternarized()`函数 - 三进制化便利函数

```python
def ternarized(input, quant_mode="det"):
    return Ternarize.apply(input, quant_mode)
```

---

### 6. `HingeLoss`类 - Hinge损失函数

#### 用途

二进制网络训练中的替代损失函数（可选）。

#### 定义

```python
class HingeLoss(nn.Module):
    def hinge_loss(self, input, target):
        # Hinge: max(0, margin - y*f(x))
        output = self.margin - input.mul(target)
        output[output.le(0)] = 0  # 截断负值
        return output.mean()
```

其中：
- `margin = 1.0`：分类间隔
- `input`：模型输出（应为±1）
- `target`：转换的标签（-1或+1）

#### 优势

- 对二进制网络更合适（相比CrossEntropyLoss）
- 直接优化二进制输出的间隔

#### 使用示例

```python
criterion = HingeLoss()
# 标签转换：0→-1, 1→+1
target_ternary = 2 * target - 1
loss = criterion(output, target_ternary)
```

---

### 7. `BinarizeLinear`类 - 二进制全连接层

#### 继承关系
```
nn.Linear → BinarizeLinear
```

#### 前向过程

```python
def forward(self, input):
    # 输入量化（第一层跳过）
    input_b = input if input.size(1) == 784 else binarized(input)
    
    # 权重量化
    weight_b = binarized(self.weight)
    
    # 线性计算（使用量化权重）
    out = nn.functional.linear(input_b, weight_b)
    
    # 偏置处理
    if self.bias is not None:
        self.bias.org = self.bias.data.clone()  # 保存原始值
        out += self.bias.view(1, -1).expand_as(out)
    
    return out
```

#### 特点

- **第一层跳过量化**：输入大小为784时（MNIST展平），跳过输入量化
  - 原因：保护网络入口精度
- **权重量化**：所有权重都二进制化
- **偏置保持FP32**：未量化的偏置项
- **bias.org存储**：用于调试或分析

#### 各个大小的输入

- 输入大小784 → MNIST图像（28×28）→ 不量化
- 其他大小 → 中间层 → 量化

---

### 8. `BinarizeConv2d`类 - 二进制卷积层

#### 继承关系
```
nn.Conv2d → BinarizeConv2d
```

#### 前向过程

```python
def forward(self, input):
    # 输入量化（第一层跳过）
    input_b = input if input.size(1) == 3 else binarized(input)
    
    # 权重量化
    weight_b = binarized(self.weight)
    
    # 卷积计算
    out = nn.functional.conv2d(
        input_b, weight_b, None,
        self.stride, self.padding, self.dilation, self.groups
    )
    
    # 偏置处理
    if self.bias is not None:
        self.bias.org = self.bias.data.clone()
        out += self.bias.view(1, -1, 1, 1).expand_as(out)
    
    return out
```

#### 特点

- **第一层跳过量化**：输入通道为3时（RGB图像），跳过输入量化
- **权重量化**：所有卷积权重二进制化
- **偏置FP32**：未量化的偏置项

---

### 9. `TernarizeLinear`类 - 三进制全连接层

#### 前向过程

```python
def forward(self, input):
    # 权重通过运行时量化（支持FeFeT硬件变异）
    weight_b = quantize_weight(self.weight, self.runtime_name)
    
    # 线性计算
    out = nn.functional.linear(input, weight_b)
    
    # 偏置处理
    if self.bias is not None:
        self.bias.org = self.bias.data.clone()
        out += self.bias.view(1, -1).expand_as(out)
    
    return out
```

#### 与BinarizeLinear的区别

|  | Binary | Ternary |
|----|--------|---------|
| 量化函数 | `binarized()` | `quantize_weight()` |
| 支持硬件变异 | 否 | 是（FeFeT） |
| 运行时名称 | 无 | 有（用于FeFeT） |
| 量化值 | {-1,+1} | {-1,0,+1} |

#### 运行时名称设置

```python
layer = TernarizeLinear(10, 20)
layer.set_runtime_name("fc1")  # 用于FeFeT定位
```

---

### 10. `TernarizeConv2d`类 - 三进制卷积层

#### 前向过程

类似TernarizeLinear，使用`quantize_weight()`进行量化。

---

## 常见使用模式

### 模式1：构建二进制网络层序列

```python
import torch.nn as nn
from models.modules import BinarizeConv2d, BinarizeLinear

class MyBinaryNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = BinarizeConv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.fc = BinarizeLinear(64 * 8 * 8, 10)
        
    def forward(self, x):
        x = self.bn1(self.conv1(x))
        x = x.view(x.size(0), -1)
        return self.fc(x)
```

### 模式2：混合精度网络（输出层FP32）

```python
class HybridNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.ternary_layers = nn.Sequential(
            TernarizeConv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            TernarizeConv2d(64, 128, 3, padding=1),
        )
        # 输出层保持FP32以提高精度
        self.fc = nn.Linear(128 * 8 * 8, 10)
        
    def forward(self, x):
        x = self.ternary_layers(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)
```

### 模式3：使用Hinge损失训练

```python
from models.modules import HingeLoss

criterion = HingeLoss()
for inputs, targets in dataloader:
    outputs = model(inputs)  # 输出应为±1
    
    # 转换标签为±1
    targets_signed = 2 * targets - 1
    
    loss = criterion(outputs, targets_signed)
    loss.backward()
    optimizer.step()
```

---

## 性能考虑

### 内存节省

| 精度 | 每参数字节数 | 相对节省 |
|------|-------------|---------|
| FP32 | 4 bytes | 基准 |
| Binary | 0.125 bytes | 97% |
| Ternary | ~0.2 bytes | 95% |
| 4bit Int | 0.5 bytes | 87.5% |

### 计算加速

- **二进制运算**：可用XNOR+popcount实现
- **三进制运算**：仍需乘法，但系数为{-1,0,+1}
- **实际加速**：取决于硬件支持

---

## 调试技巧

### 检查量化结果

```python
from models.modules import binarized, ternarized

weight = torch.randn(64, 3)
bw = binarized(weight)

# 检查是否真的只有±1
unique_vals = torch.unique(bw)
print(f"Binary weight unique values: {unique_vals}")  # [-1., 1.]

tw = ternarized(weight)
unique_vals = torch.unique(tw)
print(f"Ternary weight unique values: {unique_vals}")  # [-1., 0., 1.]
```

### 监控量化统计

```python
def analyze_quantization(tensor):
    """分析量化前后的统计信息"""
    print(f"Original: min={tensor.min():.4f}, max={tensor.max():.4f}, mean={tensor.mean():.4f}")
    
    binary = binarized(tensor)
    print(f"Binary: unique={torch.unique(binary)}, sparsity={0}")
    
    ternary = ternarized(tensor)
    zero_ratio = (ternary == 0).float().mean()
    print(f"Ternary: unique={torch.unique(ternary)}, sparsity={zero_ratio:.2%}")

weight = torch.randn(100, 100)
analyze_quantization(weight)
```

---

## 参考文献

1. **二进制神经网络**：Courbariaux et al., "Binarized Neural Networks," NIPS 2016
2. **三进制网络**：Zhou et al., "Ternary Weight Networks," NIPS 2016
3. **直通估计**：BengioY et al., "Estimating or Propagating Gradients Through Stochastic Neurons," 2013

---

**相关文件**：
- `models/lenet5_binary.py` - 二进制LeNet5实现
- `models/lenet5_ternary.py` - 三进制LeNet5实现
- `runner/training.py` - 完整训练流程
