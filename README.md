# TernaryNet PyTorch - 二进制与三进制神经网络实现

## 项目概述

本项目实现了二进制神经网络（Binary Neural Networks, BNN）和三进制神经网络（Ternary Neural Networks, TNN）的PyTorch版本，支持在MNIST和CIFAR10数据集上进行模型训练和评估。项目特点包括：

- **量化技术**：完整的二进制和三进制权重量化实现
- **多种网络架构**：LeNet5、MLP、ResNet等
- **灵活的运行时配置**：支持阈值、激活函数、硬件变异等配置
- **生产级代码**：完整的训练、评估、日志和检查点保存功能

---

## 项目结构

```
.
├── models/                  # 神经网络模型定义
│   ├── modules.py          # 核心量化模块和层定义
│   ├── lenet5_binary.py    # LeNet5二进制版本
│   ├── lenet5_ternary.py   # LeNet5三进制版本
│   ├── mnist_mlp_binary.py # MLP二进制版本
│   ├── mnist_mlp_ternary.py# MLP三进制版本
│   ├── resnet_binary.py    # ResNet二进制版本
│   ├── resnet_ternary.py   # ResNet三进制版本
│   └── fefet_runtime.py    # FeFeT运行时支持（用于硬件模拟）
│
├── runner/                  # 训练和评估框架
│   ├── cli.py              # 命令行接口和参数定义
│   ├── training.py         # 训练和评估主函数
│   ├── datasets.py         # 数据集加载和预处理
│   ├── io.py               # I/O操作（日志、检查点、JSON）
│   ├── runtime.py          # 运行时配置和硬件变异管理
│   ├── task_specs.py       # 任务定义（模型、数据集组合）
│   ├── training_*.py       # 各任务的训练脚本
│   └── test_*.py           # 各任务的测试脚本
│
├── data/                    # 数据集存储目录（自动创建）
├── results/                 # 训练结果输出目录
│
└── README.md               # 本文档
```

---

## 核心模块详解

### 1. `models/modules.py` - 量化核心模块

**功能**：定义二进制化、三进制化和量化的核心操作。

#### 关键类和函数：

| 名称 | 功能 | 用途 |
|------|------|------|
| `Binarize` | 将权重/激活二进制化 | BNN中的权重/激活量化 |
| `Ternarize` | 将权重三进制化（-1,0,+1） | TNN中的权重量化 |
| `Quantize` | 均匀量化到指定bit数 | 一般量化操作 |
| `BinarizeLinear` | 二进制全连接层 | 替代nn.Linear |
| `BinarizeConv2d` | 二进制卷积层 | 替代nn.Conv2d |
| `TernarizeLinear` | 三进制全连接层 | 替代nn.Linear |
| `TernarizeConv2d` | 三进制卷积层 | 替代nn.Conv2d |
| `HingeLoss` | Hinge损失函数 | 二进制网络训练（可选） |

**量化方法**：
- **Binarize**：权重 → sign(权重)，激活 → {-1, +1}
- **Ternarize**：权重 → {-1, 0, +1}，基于0.7倍平均值的阈值
- **前向传播**：应用量化
- **反向传播**：直接传递梯度（直通估计）

---

### 2. `models/lenet5_binary.py` - LeNet5二进制版本

**功能**：LeNet5经典卷积网络的二进制实现。

#### 网络架构：
```
输入(1, 32, 32)
  ↓
BinarizeConv2d(1→6, 5×5) + BatchNorm + Hardtanh + MaxPool
  ↓
BinarizeConv2d(6→16, 5×5) + BatchNorm + Hardtanh + MaxPool
  ↓
展平 → BinarizeLinear(400→120) + BatchNorm + Hardtanh
  ↓
BinarizeLinear(120→84) + BatchNorm + Hardtanh
  ↓
BinarizeLinear(84→10) + BatchNorm + LogSoftmax
  ↓
输出(10)
```

#### 特点：
- **所有层都二进制化**（除输出前的LogSoftmax）
- **自适应学习率**：通过`regime`参数在不同epoch调整LR
- **He初始化**：权重使用特殊的正态分布初始化

#### 参数说明：
```python
LeNet5_Binary(num_classes=10)
```

---

### 3. `models/lenet5_ternary.py` - LeNet5三进制版本

**功能**：LeNet5的三进制实现，权重为{-1, 0, +1}。

#### 网络架构：
```
输入(1, 32, 32)
  ↓
TernarizeConv2d(1→6) + BatchNorm + Hardtanh + MaxPool
  ↓
TernarizeConv2d(6→16) + BatchNorm + Hardtanh + MaxPool
  ↓
展平 → TernarizeLinear(400→120) + BatchNorm + Hardtanh
  ↓
TernarizeLinear(120→84) + BatchNorm + Hardtanh
  ↓
Linear(84→10, FP32)  # 输出层保持FP32以稳定训练
  ↓
输出(10)
```

#### 主要改进：
- **输出层为FP32**：论文建议保持高精度
- **He初始化**：Kaiming初始化对低精度网络更稳定
- **三进制权重**：自动通过`quantize_weight()`函数量化

#### 与Binary版本的对比：
| 特性 | Binary | Ternary |
|------|--------|---------|
| 权重值 | {-1, +1} | {-1, 0, +1} |
| 存储密度 | 更小 | 略大 |
| 精度 | 通常较低 | 通常较高 |
| 计算复杂度 | 最低 | 低 |

---

### 4. `runner/training.py` - 训练和评估框架

**功能**：完整的训练、评估循环和工具函数。

#### 核心函数：

##### `train(task, args)` - 训练函数
```python
train(task, args) → output_dir
```
- **输入**：任务规范(TaskSpec)、命令行参数
- **返回**：结果保存目录
- **功能**：完整的epoch循环，包括训练、验证、检查点保存

##### `evaluate(task, args)` - 评估函数
```python
evaluate(task, args) → output_dir
```
- **输入**：任务规范、命令行参数（需要--checkpoint）
- **功能**：加载预训练模型，在测试集上评估

##### `run_epoch(loader, model, criterion, optimizer, device, training, args)` - 单个epoch执行
- **training=True**：执行反向传播，更新权重
- **training=False**：仅前向传播，计算指标

##### `AverageMeter` - 指标平均器
```python
meter = AverageMeter()
meter.update(value)  # 添加新值
print(meter.avg)     # 获取平均值
```

#### 输出说明：
```
results/
└── {task_name}/
    ├── {run_name}/           # 特定运行
    │   ├── train.log        # 训练日志
    │   ├── metrics.csv      # epoch指标
    │   ├── args.json        # 保存的参数
    │   ├── runtime.json     # 运行时配置
    │   ├── checkpoint_last.pth   # 最后检查点
    │   ├── checkpoint_best.pth   # 最佳检查点
    │   └── ternary_stats_epoch_*.json  # 三进制统计
    └── evaluation/          # 评估结果
```

---

### 5. `runner/cli.py` - 命令行接口

**功能**：定义所有命令行参数和任务执行入口。

#### 参数分类：

| 参数组 | 参数名 | 含义 | 默认值 |
|--------|--------|------|--------|
| **路径** | --data-root | 数据集存储目录 | data |
| | --results-root | 结果存储目录 | results |
| | --output-dir | 自定义输出目录 | "" |
| **训练** | --run-name | 运行名称（自动生成时间戳） | "" |
| | --epochs | 训练epoch数 | 0（使用任务默认） |
| | --batch-size | 批大小 | 0（使用任务默认） |
| | --optimizer | 优化器选择 | "" |
| | --lr | 学习率 | None |
| | --momentum | SGD动量 | 0.9 |
| | --weight-decay | L2正则化 | 1e-4 |
| **硬件** | --device | 设备选择 | auto |
| | --num-workers | 数据加载线程 | 0 |
| **量化** | --disable-quantization | 禁用量化（调试用） | False |
| | --threshold-mode | 阈值模式 | symmetric |
| | --high-threshold | 高阈值 | 0.05 |
| | --low-threshold | 低阈值 | -0.05 |
| | --activation-enable | 启用电压激活（FeFeT） | False |
| **硬件变异** | --d2d | Device-to-Device变异 | 0.0 |
| | --c2c | Cycle-to-Cycle变异 | 0.0 |
| | --endurance | 耐久性衰减 | 0.0 |
| | --retention | 保持时间衰减 | 0.0 |
| | --variation-phase | 变异作用阶段 | test |
| **其他** | --seed | 随机种子 | 7 |
| | --print-freq | 日志打印频率 | 50 |

#### 使用示例：
```bash
# 默认参数训练
python -m runner.train_mnist_lenet5_binary

# 自定义参数
python -m runner.train_mnist_lenet5_binary --epochs 100 --batch-size 32 --lr 0.01

# 测试
python -m runner.test_mnist_lenet5_binary --checkpoint results/mnist_lenet5_binary/20250412_120000/checkpoint_best.pth
```

---

### 6. `runner/datasets.py` - 数据集管理

**功能**：数据集加载、预处理和数据加载器创建。

#### 支持的数据集：

| 数据集 | 输入大小 | 归一化参数 | 增强 |
|--------|---------|-----------|------|
| MNIST | 28×28或32×32 | μ=0.5, σ=0.5 | 训练时可随机裁剪 |
| CIFAR10 | 32×32 | μ=[0.49,0.48,0.44], σ=[0.20,0.20,0.20] | 随机裁剪、水平翻转 |

#### 关键函数：

```python
# 构建数据加载器
train_loader, test_loader = create_loaders(task, args)

# 手动构建数据集
dataset = build_dataset(task, training=True, data_root="data")

# 构建预处理
transforms = build_transforms(task, training=True)
```

---

### 7. `runner/io.py` - I/O工具

**功能**：日志、检查点和JSON保存。

#### 关键类和函数：

```python
# 设置日志（同时输出到文件和终端）
setup_logging(Path("output.log"))

# 指标日志记录
metrics = MetricsLogger(Path("metrics.csv"))
metrics.add(epoch=1, loss=0.5, accuracy=0.95)
metrics.save()

# 保存检查点
checkpoint = {
    "epoch": 1,
    "state_dict": model.state_dict(),
    "optimizer": optimizer.state_dict(),
}
save_checkpoint(checkpoint, Path("results"), is_best=True)

# 保存JSON
write_json(Path("config.json"), {"lr": 0.01, "epochs": 100})
```

---

### 8. `runner/runtime.py` - 运行时配置和硬件变异

**功能**：管理量化参数、阈值和硬件变异模拟。

#### 核心变量：

```python
_runtime  # 全局运行时配置字典
_stats    # 统计信息（用于三进制网络分析）
```

#### 关键函数：

| 函数 | 功能 |
|------|------|
| `reset_runtime()` | 重置为默认配置 |
| `configure_runtime(config)` | 设置自定义配置 |
| `get_runtime()` | 获取当前配置副本 |
| `set_runtime_phase(phase)` | 设置运行阶段（train/test） |
| `assign_runtime_names(model)` | 为层分配运行时标识 |
| `resolve_thresholds(weight, layer_name)` | 获取层的量化阈值 |

#### 硬件变异模拟：

支持模拟FeFeT（铁电晶体管）存储器的变异：
- **D2D（Device-to-Device）**：不同器件间的变异
- **C2C（Cycle-to-Cycle）**：循环间的变异
- **Endurance**：写入耐久性衰减
- **Retention**：保持时间衰减

---

### 9. `runner/task_specs.py` - 任务定义

**功能**：定义数据集、模型、超参数的组合。

#### 预定义任务：

| 任务名 | 数据集 | 模型 | 量化 | Epoch | BatchSize |
|--------|--------|------|------|-------|-----------|
| mnist_mlp_binary | MNIST | MLP | Binary | 50 | 64 |
| mnist_lenet5_binary | MNIST | LeNet5 | Binary | 50 | 64 |
| mnist_mlp_ternary | MNIST | MLP | Ternary | 50 | 64 |
| mnist_lenet5_ternary | MNIST | LeNet5 | Ternary | 50 | 64 |
| cifar10_resnet_binary | CIFAR10 | ResNet-18 | Binary | 240 | 128 |
| cifar10_resnet_ternary | CIFAR10 | ResNet-18 | Ternary | 240 | 128 |

#### 任务定义结构：
```python
@dataclass
class TaskSpec:
    name: str                  # 任务标识
    dataset: str              # 数据集名称
    model_name: str           # 模型工厂函数名
    quantization: str         # 量化类型
    input_size: int           # 输入尺寸
    num_classes: int          # 分类数
    batch_size: int           # 默认批大小
    epochs: int               # 默认epoch数
    model_kwargs: dict        # 模型构造参数
```

---

## 运行方式

### 环境设置

```bash
# 安装依赖
pip install torch torchvision pandas numpy

# 或使用conda（推荐）
conda install pytorch torchvision -c pytorch
pip install pandas numpy
```

### 训练

#### 方式1：使用预定义脚本（推荐）
```bash
# 训练MNIST LeNet5二进制网络
python -m runner.train_mnist_lenet5_binary

# 训练MNIST LeNet5三进制网络
python -m runner.train_mnist_lenet5_ternary

# 训练CIFAR10 ResNet二进制网络
python -m runner.train_cifar10_resnet_binary

# 训练CIFAR10 ResNet三进制网络
python -m runner.train_cifar10_resnet_ternary
```

#### 方式2：使用命令行接口（灵活参数）
```bash
# 自定义参数训练MNIST LeNet5 TNN
python -m runner.script_entry train mnist_lenet5_ternary \
    --epochs 2 \
    --batch-size 32 \
    --lr 0.01 \
    --device cuda \
    --run-name my_experiment

# 启用硬件变异
python -m runner.script_entry train mnist_lenet5_ternary \
    --d2d 0.1 \
    --c2c 0.05 \
    --variation-phase both
```

### 评估/测试

```bash
# 测试已训练的模型
python -m runner.test_mnist_lenet5_ternary \
    --checkpoint results/mnist_lenet5_ternary/20250412_150000/checkpoint_best.pth

# 或使用CLI
python -m runner.script_entry test mnist_lenet5_ternary \
    --checkpoint results/mnist_lenet5_ternary/20250412_150000/checkpoint_best.pth \
    --device cuda
```

### 输出文件

训练完成后，结果保存在 `results/{task_name}/{run_name}/` 目录：

```
results/mnist_lenet5_ternary/20250412_150000/
├── train.log                    # 训练日志
├── test.log                     # 测试日志
├── metrics.csv                  # 每个epoch的指标
├── args.json                    # 保存的超参数
├── runtime.json                 # 运行时量化配置
├── checkpoint_last.pth          # 最后一个检查点
├── checkpoint_best.pth          # 最佳检查点（Top1最高）
└── ternary_stats_epoch_*.json   # 三进制量化统计（仅TNN）
```

---

## 代码修改建议

### 1. **量化方法改进**（modules.py）

#### 当前问题：
- Ternarize使用固定系数0.7，可能不适合所有数据
- 缺少学习的阈值参数

#### 建议方案：
```python
class LearnableThresholdTernarize(InplaceFunction):
    """支持学习的阈值参数"""
    def __init__(self, threshold=0.7):
        self.threshold = nn.Parameter(torch.tensor(threshold))
```

### 2. **网络架构改进**

#### 当前问题：
- 输出层在Binary中也被量化，影响精度
- MLP网络定义不够灵活

#### 建议方案：
```python
# 所有网络都采用FP32输出层策略（已在Ternary中实现）
class BinarizeLinearLastLayer(nn.Linear):
    """二进制除最后一层"""
    def forward(self, input):
        input_b = binarized(input)
        # weight保持FP32
        return nn.functional.linear(input_b, self.weight, self.bias)
```

### 3. **训练稳定性改进**（training.py）

#### 当前问题：
- 缺少梯度裁剪
- 缺少学习率预热

#### 建议方案：
```python
# 在run_epoch中添加梯度裁剪
if training:
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

# 实现learning rate warmup
def get_warmup_lr(epoch, warmup_epochs, base_lr):
    if epoch < warmup_epochs:
        return base_lr * (epoch / warmup_epochs)
    return base_lr
```

### 4. **硬件变异模拟增强**（runtime.py）

#### 当前问题：
- 变异模拟可能过于简化
- 缺少层级细粒度控制

#### 建议方案：
```python
# 支持按层设置不同变异参数
"layer_variations": {
    "conv1": {"d2d": 0.05},
    "fc3": {"d2d": 0.1}
}
```

### 5. **数据集增强**（datasets.py）

#### 当前问题：
- 数据增强有限（除CIFAR10外）
- 缺少CIFAR100等新数据集

#### 建议方案：
```python
def _mnist_transforms_advanced(input_size: int, training: bool):
    """增强版MNIST预处理"""
    steps = []
    if training:
        steps.extend([
            transforms.RandomAffine(degrees=5, translate=(0.1, 0.1)),
            transforms.RandomRotation(5),
        ])
    # ... 其他预处理
```

### 6. **实验跟踪和可视化**

#### 建议添加：
- **TensorBoard集成**：实时监控训练过程
- **Weights & Biases**：云端实验管理
- **结果对比脚本**：自动生成性能对比表格

```python
# 添加TensorBoard支持
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir)
writer.add_scalar('loss/train', loss, epoch)
writer.add_histogram('weights/conv1', model.conv1.weight, epoch)
```

### 7. **模型压缩和部署**

#### 建议增强：
- **模型剪枝**：删除不重要的低权重
- **ONNX导出**：跨平台部署
- **量化感知训练（QAT）**：更好的精度

```python
# 导出ONNX
torch.onnx.export(model, dummy_input, "model.onnx")

# 权重剪枝
import torch.nn.utils.prune as prune
prune.l1_unstructured(model.conv1, name='weight', amount=0.2)
```

### 8. **代码风格和文档改进**

#### 当前问题：
- 部分函数缺少docstring
- 魔法数字（0.7, 0.5等）未说明来源

#### 建议方案：
```python
def ternarized(input, quant_mode="det"):
    """
    将输入三进制化为{-1, 0, +1}。
    
    Args:
        input: 输入张量
        quant_mode: 量化模式 ("det"确定性, "sto"随机性)
        
    Returns:
        三进制化后的张量
        
    References:
        - Li et al., "Ternary Weight Networks", NIPS 2016
        - Threshold = 0.7 * mean(|weights|) based on empirical study
    """
    return Ternarize.apply(input, quant_mode)
```

### 9. **性能优化**

#### 建议方向：
- **使用混合精度训练**：加速训练同时保持精度
- **分布式训练**：支持多GPU/多机训练
- **模型加载优化**：使用torch.jit提高推理速度

```python
# 混合精度训练
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)
```

### 10. **实验管理和复现**

#### 建议改进：
```python
# 保存完整的运行配置（已部分实现）
# - 模型网络结构快照
# - 完整的代码版本(git commit)
# - 依赖版本信息

import subprocess
git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
write_json(output_dir / "git_commit.json", {"commit": git_commit})
```

---

## 快速入门示例

### 示例1：训练MNIST LeNet5二进制网络

```bash
# 训练
python -m runner.train_mnist_lenet5_binary --epochs 50 --device cuda

# 查看结果
cat results/mnist_lenet5_binary/*/metrics.csv

# 评估最佳模型
python -m runner.test_mnist_lenet5_binary \
    --checkpoint results/mnist_lenet5_binary/*/checkpoint_best.pth
```

### 示例2：比较Binary vs Ternary

```bash
# 训练两个版本
python -m runner.train_mnist_lenet5_binary --run-name binary_test
python -m runner.train_mnist_lenet5_ternary --run-name ternary_test

# 对比精度
python -c "
import pandas as pd
binary = pd.read_csv('results/mnist_lenet5_binary/binary_test/metrics.csv')
ternary = pd.read_csv('results/mnist_lenet5_ternary/ternary_test/metrics.csv')
print('Binary最终精度:', binary['test_top1'].iloc[-1])
print('Ternary最终精度:', ternary['test_top1'].iloc[-1])
"
```

### 示例3：硬件变异评估

```bash
# 测试在变异条件下的鲁棒性
python -m runner.script_entry test mnist_lenet5_ternary \
    --checkpoint results/mnist_lenet5_ternary/*/checkpoint_best.pth \
    --d2d 0.1 \
    --c2c 0.05 \
    --endurance 0.02 \
    --variation-phase test
```

---

## 常见问题

### Q1: CUDA内存不足
```bash
# 减小批大小
python -m runner.train_mnist_lenet5_ternary --batch-size 32

# 或使用CPU
python -m runner.train_mnist_lenet5_ternary --device cpu
```

### Q2: 训练精度不高
- 增加epoch数：`--epochs 100`
- 调整学习率：`--lr 0.01`
- 检查数据增强是否过度
- 对于BNN，可尝试使用HingeLoss

### Q3: 如何自定义网络?
编辑`models/`中的文件，参考LeNet5的实现，替换层定义即可。

---

## 参考文献

1. M. Courbariaux et al., "Binarized Neural Networks," 2016
2. Y. Zhou et al., "Ternary Weight Networks," NIPS 2016
3. B. Zhuang et al., "Structured Binary Neural Networks," ECCV 2020

---

**最后更新**: 2025年4月12日  
**维护者**: Mar-xk
