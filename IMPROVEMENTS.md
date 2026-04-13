# 代码改进建议和快速参考

## 目录
1. [代码质量改进](#代码质量改进)
2. [性能优化机会](#性能优化机会)
3. [功能扩展建议](#功能扩展建议)
4. [快速命令参考](#快速命令参考)
5. [项目结构优化](#项目结构优化)

---

## 代码质量改进

### 1. 添加类型标注

**现状**：部分函数缺少类型提示

**改进示例**：

```python
# modules.py - 改进前
def binarized(input, quant_mode="det"):
    return Binarize.apply(input, quant_mode)

# 改进后
from typing import Literal
import torch

def binarized(
    input: torch.Tensor,
    quant_mode: Literal["det", "sto"] = "det"
) -> torch.Tensor:
    """将输入二进制化为±1。
    
    Args:
        input: 输入张量，任意形状
        quant_mode: 量化模式
            - "det": 确定性量化
            - "sto": 随机性量化（仅前向）
    
    Returns:
        二进制化的张量，值为{-1, +1}
    """
    return Binarize.apply(input, quant_mode)
```

**优势**：
- IDE自动补全
- 运行前类型检查（使用mypy）
- 代码可维护性提高

### 2. 增加单元测试

**新增文件**: `tests/test_modules.py`

```python
import unittest
import torch
from models.modules import binarized, ternarized, BinarizeLinear

class TestQuantization(unittest.TestCase):
    
    def test_binarized_output_range(self):
        """测试二进制化输出范围"""
        x = torch.randn(10, 10)
        y = binarized(x)
        unique_vals = torch.unique(y)
        expected = torch.tensor([-1., 1.])
        self.assertTrue(torch.allclose(torch.sort(unique_vals)[0], 
                                       torch.sort(expected)[0]))
    
    def test_ternarized_output_range(self):
        """测试三进制化输出范围"""
        x = torch.randn(10, 10)
        y = ternarized(x)
        unique_vals = torch.unique(y).sort()[0]
        self.assertTrue(len(unique_vals) <= 3)
        self.assertTrue(all(v in [-1., 0., 1.] for v in unique_vals))
    
    def test_binarize_linear_forward(self):
        """测试二进制线性层前向传播"""
        layer = BinarizeLinear(10, 5)
        x = torch.randn(2, 10)
        y = layer(x)
        self.assertEqual(y.shape, (2, 5))
    
    def test_gradient_flow(self):
        """测试梯度反向传播"""
        x = torch.randn(2, 10, requires_grad=True)
        y = binarized(x)
        loss = y.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

if __name__ == '__main__':
    unittest.main()
```

**运行测试**：
```bash
python -m pytest tests/ -v
```

### 3. 改进日志和调试

**现状**：日志信息有限

**改进方案**：

```python
# runner/training.py 中修改 run_epoch 函数
import logging
from datetime import datetime

def run_epoch(loader, model, criterion, optimizer, device, training, args):
    """执行单个epoch，包括详细日志"""
    
    if training:
        model.train()
        set_runtime_phase("train")
        logger = logging.getLogger(__name__)
        phase = "TRAIN"
    else:
        model.eval()
        set_runtime_phase("test")
        logger = logging.getLogger(__name__)
        phase = "EVAL"
    
    losses = AverageMeter()
    top1 = AverageMeter()
    
    # 开始时间
    start_time = datetime.now()
    
    for batch_idx, (inputs, targets) in enumerate(loader, start=1):
        if max_batches and batch_idx > max_batches:
            break
        
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        
        with torch.set_grad_enabled(training):
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            if training:
                optimizer.zero_grad()
                loss.backward()
                
                # 梯度统计（调试用）
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=float('inf')
                )
                
                optimizer.step()
        
        prec1, _ = accuracy(outputs.detach(), targets, topk=(1, 1))
        losses.update(loss.item(), inputs.size(0))
        top1.update(prec1.item(), inputs.size(0))
        
        # 定期输出详细信息
        if batch_idx % args.print_freq == 0:
            elapsed = (datetime.now() - start_time).total_seconds() / batch_idx
            eta = elapsed * (len(loader) - batch_idx)
            
            logger.info(
                f"{phase} [{batch_idx:4d}/{len(loader):4d}] | "
                f"Loss {losses.avg:7.4f} | "
                f"Acc@1 {top1.avg:6.2f}% | "
                f"Grad Norm {grad_norm:.4f} | "
                f"LR {optimizer.param_groups[0]['lr']:.2e} | "
                f"ETA {int(eta)//60}m {int(eta)%60}s"
            )
    
    elapsed = ((datetime.now() - start_time).total_seconds())
    logger.info(f"{phase} epoch completed in {int(elapsed)//60}m {int(elapsed)%60}s")
    
    return {"loss": losses.avg, "top1": top1.avg, "top5": top5.avg}
```

### 4. 配置管理改进

**现状**：参数处理分散在cli.py中

**改进方案**：创建配置类

```python
# runner/config.py
from dataclasses import dataclass, asdict
from typing import Optional

@dataclass
class TrainingConfig:
    """训练配置数据类"""
    # 数据
    data_root: str = "data"
    results_root: str = "results"
    
    # 训练
    epochs: int = 100
    batch_size: int = 64
    optimizer: str = "Adam"
    lr: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 1e-4
    
    # 硬件
    device: str = "auto"
    num_workers: int = 0
    
    # 量化
    disable_quantization: bool = False
    threshold_mode: str = "symmetric"
    high_threshold: float = 0.05
    low_threshold: float = -0.05
    
    # 其他
    seed: int = 7
    print_freq: int = 50
    
    def to_dict(self):
        """转为字典"""
        return asdict(self)
    
    @classmethod
    def from_args(cls, args):
        """from argparse.Namespace创建"""
        return cls(**vars(args))
```

---

## 性能优化机会

### 1. 混合精度训练

**现状**：全F32训练

**改进**：使用自动混合精度(AMP)加速

```python
# runner/training.py
from torch.cuda.amp import autocast, GradScaler

def build_training_context(device):
    """构建训练上下文"""
    if device == "cuda":
        scaler = GradScaler()
        context = autocast
        return scaler, context
    return None, lambda: torch.enable_grad()

# 在run_epoch中使用
def run_epoch(...):
    scaler, autocast_ctx = build_training_context(device)
    
    for batch in loader:
        if scaler:  # CUDA + AMP
            with autocast_ctx():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:  # CPU或禁用AMP
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
```

**性能提升**：
- 内存使用减少30-50%
- 训练速度提升20-40%
- 精度无损

### 2. 分布式训练支持

**改进**：支持多GPU训练

```python
# runner/training.py
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

def setup_distributed(rank, world_size):
    """初始化分布式"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def prepare_model_for_ddp(model, device):
    """包装模型用于DDP"""
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        model = DistributedDataParallel(model)
    return model

# 启动方式
# python -m torch.distributed.launch --nproc_per_node=2 train.py
```

### 3. 动态量化阈值

**改进**：使用可学习的量化阈值

```python
# models/modules.py
class LearnableThresholdTernarize(InplaceFunction):
    """支持学习的阈值三进制化"""
    
    @staticmethod
    def forward(ctx, input, threshold, quant_mode="det"):
        output = input.clone()
        mask_zero = output.abs() < threshold
        output = output.sign()
        output[mask_zero] = 0
        return output

class AdaptiveTernarizeLinear(nn.Linear):
    """自适应阈值三进制线性层"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 初始阈值为权重平均绝对值的0.7倍
        init_threshold = 0.7 * self.weight.abs().mean()
        self.threshold = nn.Parameter(torch.tensor(init_threshold))
    
    def forward(self, input):
        # 阈值在[0, 1]范围内
        threshold = torch.clamp(self.threshold, 0, 1)
        weight_ternary = LearnableThresholdTernarize.apply(
            self.weight, threshold
        )
        return nn.functional.linear(input, weight_ternary, self.bias)
```

---

## 功能扩展建议

### 1. 添加更多数据集支持

```python
# runner/datasets.py
def build_dataset(task, training: bool, data_root: str):
    """支持更多数据集"""
    root = Path(data_root)
    transform = build_transforms(task, training)
    
    dataset_map = {
        "mnist": lambda: datasets.MNIST(root, train=training, 
                                        transform=transform, download=True),
        "cifar10": lambda: datasets.CIFAR10(root, train=training,
                                           transform=transform, download=True),
        "cifar100": lambda: datasets.CIFAR100(root, train=training,
                                             transform=transform, download=True),
        "imagenet": lambda: datasets.ImageNet(root, split="train" if training 
                                              else "val", transform=transform),
    }
    
    if task.dataset not in dataset_map:
        raise ValueError(f"Unsupported dataset: {task.dataset}")
    
    return dataset_map[task.dataset]()
```

### 2. 实验跟踪集成

```python
# runner/training.py
def setup_experiment_tracking(output_dir, use_tensorboard=True, use_wandb=False):
    """设置实验跟踪"""
    
    trackers = {}
    
    if use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        tracker = SummaryWriter(output_dir / "tensorboard")
        trackers["tensorboard"] = tracker
        logging.info(f"TensorBoard: tensorboard --logdir {output_dir}/tensorboard")
    
    if use_wandb:
        import wandb
        wandb.init(project="ternarynet", dir=output_dir)
        trackers["wandb"] = wandb
        logging.info("Weights & Biases initialized")
    
    return trackers

# 在epoch循环中使用
def train(task, args):
    ...
    trackers = setup_experiment_tracking(output_dir)
    
    for epoch in range(args.epochs):
        train_metrics = run_epoch(...)
        
        # 记录到TensorBoard
        if "tensorboard" in trackers:
            writer = trackers["tensorboard"]
            writer.add_scalar('loss/train', train_metrics['loss'], epoch)
            writer.add_scalar('accuracy/train', train_metrics['top1'], epoch)
            writer.add_histogram('weights/conv1', model.conv1.weight, epoch)
        
        # 记录到W&B
        if "wandb" in trackers:
            trackers["wandb"].log({
                "train_loss": train_metrics['loss'],
                "train_acc": train_metrics['top1'],
            }, step=epoch)
```

### 3. 模型导出为ONNX

```python
# runner/export.py
import torch.onnx

def export_to_onnx(model, input_shape, output_path):
    """导出模型为ONNX格式"""
    
    dummy_input = torch.randn(*input_shape)
    
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=['input'],
        output_names=['output'],
        opset_version=11,
        do_constant_folding=True,
        verbose=True,
    )
    
    print(f"Model exported to {output_path}")
    
    # 验证ONNX模型
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model verified")

# 使用
export_to_onnx(model, (1, 1, 32, 32), "model.onnx")
```

### 4. 添加剪枝支持

```python
# runner/pruning.py
import torch.nn.utils.prune as prune

def prune_model(model, amount=0.2):
    """对模型进行剪枝"""
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.l1_unstructured(module, name='weight', amount=amount)
            logging.info(f"Pruned {name}: removed {amount*100:.1f}% of weights")
    
    # 永久化剪枝
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            prune.remove(module, 'weight')
    
    return model

# 统计参数量
def count_parameters(model, include_nonzero_only=False):
    """计算模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    if include_nonzero_only:
        # 只计算非零参数（剪枝后）
        total = sum((p != 0).sum().item() for p in model.parameters())
    
    return total, trainable
```

---

## 快速命令参考

### 训练命令模板

```bash
# 基本训练
python -m runner.train_TASK --epochs EPOCH --batch-size BS --device cuda

# 快速调试
python -m runner.train_TASK --epochs 3 --max-train-batches 50 --device cuda

# 长期训练（CIFAR10）
python -m runner.train_cifar10_resnet_ternary \
    --epochs 240 \
    --batch-size 128 \
    --optimizer SGD \
    --lr 0.1 \
    --momentum 0.9 \
    --weight-decay 1e-4 \
    --device cuda \
    --run-name resnet18_ternary

# 测试
python -m runner.test_TASK --checkpoint PATH_TO_CKPT --device cuda
```

### 任务列表

```
mnist_mlp_binary      - MNIST MLP二进制
mnist_mlp_ternary     - MNIST MLP三进制
mnist_lenet5_binary   - MNIST LeNet5二进制
mnist_lenet5_ternary  - MNIST LeNet5三进制
cifar10_resnet_binary - CIFAR10 ResNet18二进制
cifar10_resnet_ternary- CIFAR10 ResNet18三进制
```

### 常用参数组合

```bash
# 快速原型（1分钟内）
--epochs 2 --batch-size 128 --max-train-batches 10

# 快速验证（10分钟）
--epochs 5 --batch-size 64

# 标准训练（MNIST，30分钟）
--epochs 50 --batch-size 64 --optimizer Adam --lr 0.001

# 完整训练（CIFAR10，2小时+）
--epochs 240 --batch-size 128 --optimizer SGD --lr 0.1

# 硬件鲁棒性评估
--d2d 0.1 --c2c 0.05 --endurance 0.02 --variation-phase both
```

---

## 项目结构优化

### 推荐的改进结构

```
TernaryNet.pytorch-master/
├── models/
│   ├── __init__.py
│   ├── modules.py              # 核心量化模块
│   ├── architectures/          # ✨ 新增：网络架构
│   │   ├── lenet5.py
│   │   ├── mlp.py
│   │   └── resnet.py
│   ├── quantized/              # ✨ 新增：量化层分类
│   │   ├── binary.py
│   │   └── ternary.py
│   └── factory.py              # ✨ 新增：模型工厂类
│
├── runner/
│   ├── __init__.py
│   ├── cli.py                  # CLI入口
│   ├── config.py               # ✨ 新增：配置管理
│   ├── datasets.py
│   ├── io.py
│   ├── training.py
│   ├── runtime.py
│   ├── task_specs.py
│   ├── export.py               # ✨ 新增：模型导出
│   ├── pruning.py              # ✨ 新增：剪枝工具
│   └── scripts/                # ✨ 新增：实用脚本
│       ├── compare.py
│       ├── plot.py
│       └── grid_search.py
│
├── tests/                      # ✨ 新增：测试套件
│   ├── test_modules.py
│   ├── test_training.py
│   └── test_datasets.py
│
├── scripts/                    # ✨ 新增：常用脚本
│   ├── quick_verify.sh
│   ├── compare_architectures.sh
│   └── grid_search.sh
│
├── docs/                       # ✨ 新增：文档
│   ├── API.md
│   ├── ARCHITECTURE.md
│   └── EXAMPLES.md
│
├── data/                       # 数据集目录
├── results/                    # 训练结果
│
├── README.md                   # 主文档
├── MODULES_GUIDE.md            # 模块指南
├── RUNNING_AND_OPTIMIZATION.md # 运行指南
├── IMPROVEMENTS.md             # 本文档
└── requirements.txt            # ✨ 新增：依赖列表
```

### 新增文件：requirements.txt

```
torch>=1.9.0
torchvision>=0.10.0
pandas>=1.3.0
numpy>=1.20.0
matplotlib>=3.4.0
tensorboard>=2.6.0
onnx>=1.10.0
onnxruntime>=1.10.0
```

---

## 代码风格规范

### Python风格检查

```bash
# 安装工具
pip install flake8 black isort

# 格式化代码
black runner/ models/

# 检查导入
isort runner/ models/

# 风格检查
flake8 runner/ models/ --max-line-length=100
```

### Pre-commit钩子

```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 22.10.0
    hooks:
      - id: black
  
  - repo: https://github.com/PyCQA/isort
    rev: 5.10.1
    hooks:
      - id: isort
  
  - repo: https://github.com/PyCQA/flake8
    rev: 4.0.1
    hooks:
      - id: flake8
```

---

## 总结

### 优先级排序（从高到低）

1. **高优先级** - 立即实施
   - [ ] 添加类型标注
   - [ ] 添加单元测试
   - [ ] C2C配置改进

2. **中优先级** - 近期实施（1-2周）
   - [ ] 混合精度训练
   - [ ] 改进日志系统
   - [ ] 添加TensorBoard

3. **低优先级** - 可选/长期
   - [ ] 分布式训练
   - [ ] ONNX导出
   - [ ] 模型剪枝

---

**最后更新**：2025年4月12日
