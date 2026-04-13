# 运行指南和优化建议

## 快速启动

### 最小化配置运行

```bash
# 1. 安装环境
pip install torch torchvision pandas numpy

# 2. 运行最简单的任务（MNIST + LeNet5二进制）
cd TernaryNet.pytorch-master
python -m runner.train_mnist_lenet5_binary

# 3. 评估模型
python -m runner.test_mnist_lenet5_binary --checkpoint results/mnist_lenet5_binary/*/checkpoint_best.pth
```

---

## 参数详解和常用组合

### 完整参数列表

#### 数据和路径相关
```bash
--data-root data              # 数据集存储路径
--results-root results        # 结果存储路径
--output-dir custom_dir       # 自定义输出目录
--run-name exp_001           # 实验名称（用于结果目录）
```

#### 计算相关
```bash
--device auto                # 设备选择：auto/cpu/cuda
--num-workers 0              # 数据加载线程数（0=禁用）
```

#### 训练超参数
```bash
--epochs 100                 # 训练轮数
--batch-size 64              # 批大小
--optimizer Adam             # 优化器：SGD/Adam/AdamW/RMSprop
--lr 0.01                    # 学习率
--momentum 0.9               # SGD动量
--weight-decay 1e-4          # L2正则化
--seed 7                     # 随机种子
```

#### 量化相关
```bash
--disable-quantization       # 禁用量化（调试用）
--threshold-mode symmetric   # 阈值模式：symmetric/mean/manual
--high-threshold 0.05        # 高阈值
--low-threshold -0.05        # 低阈值
--activation-enable          # 启用电压激活（FeFeT专用）
```

#### 硬件变异（模拟FeFeT存储器）
```bash
--d2d 0.1                    # Device-to-Device变异幅度
--c2c 0.05                   # Cycle-to-Cycle变异幅度
--endurance 0.02             # 写入耐久性衰减
--retention 0.01             # 数据保持时间衰减
--variation-phase both       # 变异作用时期：train/test/both
```

#### 调试相关
```bash
--print-freq 50              # 日志打印频率（多少batch打印一次）
--max-train-batches 0        # 最大训练批数（0=全部）
--max-test-batches 0         # 最大测试批数（0=全部）
```

### 常用参数组合

#### 组合1：快速实验（用于调试）
```bash
python -m runner.train_mnist_lenet5_ternary \
    --epochs 5 \
    --batch-size 128 \
    --max-train-batches 100 \
    --device cuda \
    --print-freq 10 \
    --run-name quick_debug
```

#### 组合2：标准训练
```bash
python -m runner.train_mnist_lenet5_ternary \
    --epochs 50 \
    --batch-size 64 \
    --optimizer Adam \
    --lr 0.001 \
    --device cuda \
    --run-name standard_run
```

#### 组合3：CPU训练（无GPU）
```bash
python -m runner.train_mnist_mlp_binary \
    --epochs 50 \
    --batch-size 32 \
    --device cpu \
    --num-workers 0 \
    --run-name cpu_training
```

#### 组合4：硬件鲁棒性评估
```bash
# 先训练
python -m runner.train_mnist_lenet5_ternary --epochs 50 --run-name robust_eval

# 再在变异条件下测试
python -m runner.script_entry test mnist_lenet5_ternary \
    --checkpoint results/mnist_lenet5_ternary/robust_eval/checkpoint_best.pth \
    --d2d 0.1 \
    --c2c 0.05 \
    --variation-phase test
```

#### 组合5：不同优化器对比
```bash
# SGD
python -m runner.train_mnist_lenet5_ternary \
    --optimizer SGD --lr 0.01 --momentum 0.9 --run-name sgd_run

# Adam
python -m runner.train_mnist_lenet5_ternary \
    --optimizer Adam --lr 0.001 --run-name adam_run

# AdamW（带权重衰减）
python -m runner.train_mnist_lenet5_ternary \
    --optimizer AdamW --lr 0.001 --weight-decay 1e-4 --run-name adamw_run
```

---

## 实验工作流

### 工作流1：新模型快速验证

```bash
#!/bin/bash
# scripts/quick_verify.sh

MODEL="mnist_lenet5_ternary"
RESULTS="results/quick_verify"

# 1. 快速训练（小规模）
echo "Step 1: Quick training..."
python -m runner.train_${MODEL} \
    --epochs 3 \
    --batch-size 64 \
    --max-train-batches 50 \
    --output-dir ${RESULTS}/train \
    --device cuda

# 2. 评估
echo "Step 2: Evaluation..."
CKPT="${RESULTS}/train/checkpoint_best.pth"
python -m runner.test_${MODEL} \
    --checkpoint $CKPT \
    --output-dir ${RESULTS}/test

# 3. 输出结果
echo "Step 3: Results..."
cat ${RESULTS}/test/test_summary.json | python -m json.tool
```

### 工作流2：系统化对比实验

```bash
#!/bin/bash
# scripts/compare_architectures.sh

EPOCHS=50
RESULT_BASE="results/arch_comparison"

for TASK in "mnist_mlp_binary" "mnist_lenet5_binary" "cifar10_resnet_binary"; do
    echo "Training $TASK..."
    python -m runner.train_${TASK} \
        --epochs $EPOCHS \
        --output-dir ${RESULT_BASE}/${TASK} \
        --run-name main
done

echo "Comparison complete. Check: $RESULT_BASE"
```

### 工作流3：超参数网格搜索

```bash
#!/bin/bash
# scripts/grid_search.sh

for lr in 0.001 0.01 0.1; do
    for bs in 32 64 128; do
        echo "Testing lr=$lr, batch_size=$bs"
        python -m runner.train_mnist_lenet5_ternary \
            --lr $lr \
            --batch-size $bs \
            --epochs 20 \
            --run-name lr${lr}_bs${bs} \
            --device cuda
    done
done

# 统计结果
python -c "
import os
import json

for root, dirs, files in os.walk('results/mnist_lenet5_ternary'):
    if 'test_summary.json' in files:
        with open(os.path.join(root, 'test_summary.json')) as f:
            data = json.load(f)
            print(f'{root}: acc={data[\"metrics\"][\"top1\"]:.2f}%')
"
```

---

## 性能优化建议

### 1. 内存优化

#### 问题：GPU内存不足
```bash
# 解决方案1：减小批大小
python -m runner.train_mnist_lenet5_ternary --batch-size 32

# 解决方案2：减少工作线程
python -m runner.train_mnist_lenet5_ternary --num-workers 0

# 解决方案3：启用梯度累积（需修改training.py）
```

#### 优化建议：
```python
# 修改 runner/training.py 中的 run_epoch 函数
ACCUMULATION_STEPS = 4

if training:
    loss = loss / ACCUMULATION_STEPS  # 归一化损失
    loss.backward()
    
    if batch_idx % ACCUMULATION_STEPS == 0:
        optimizer.step()
        optimizer.zero_grad()
```

### 2. 训练速度优化

#### 建议1：使用混合精度训练
```python
# 修改 runner/training.py
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(inputs)
    loss = criterion(outputs, targets)

loss.backward()
scaler.step(optimizer)
scaler.update()

# 预期加速：1.5-2倍，精度无损
```

#### 建议2：使用多进程数据加载
```bash
# 启用多worker加载（需要更多CPU资源）
python -m runner.train_mnist_lenet5_ternary --num-workers 4 --device cuda
```

#### 建议3：pin memory加速数据传输
```python
# 已在 runner/datasets.py 中实现
pin_memory = args.device.startswith("cuda")
DataLoader(..., pin_memory=pin_memory)
```

### 3. 收敛速度优化

#### 学习率调度建议
```python
# 修改 runner/training.py 中的 build_optimizer 函数
# 添加学习率预热和衰减

def get_lr_schedule(optimizer, epoch, total_epochs):
    """Cosine Annealing with warmup"""
    warmup_epochs = 5
    
    if epoch < warmup_epochs:
        lr = base_lr * (epoch / warmup_epochs)
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        lr = base_lr * (1 + math.cos(math.pi * progress)) / 2
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
```

#### 批归一化优化
```python
# 在 LeNet5_Ternary 中已使用
# 关键：每层卷积后都添加 BatchNorm2d
self.conv1 = TernarizeConv2d(...)
self.bn1 = nn.BatchNorm2d(...)  # 必须！
```

---

## 常见问题和解决方案

### Q1: 训练精度不高（准确率<90%）

**诊断步骤**：

1. **检查数据加载**
```python
# 验证datasets中的预处理
from runner.datasets import build_dataset
dataset = build_dataset(task, training=True, data_root="data")
print(f"Dataset size: {len(dataset)}")
img, label = dataset[0]
print(f"Image shape: {img.shape}, Label: {label}")
```

2. **检查模型前向传播**
```python
import torch
from models import lenet5_ternary

model = lenet5_ternary()
dummy_input = torch.randn(1, 1, 32, 32)
output = model(dummy_input)
print(f"Output shape: {output.shape}")
```

3. **检查量化**
```python
from models.modules import ternarized

w = model.conv1.weight
w_ternary = ternarized(w)
unique_vals = torch.unique(w_ternary)
print(f"Ternary weight values: {unique_vals}")
```

4. **解决方案**：
   - 增加训练轮数（--epochs 100）
   - 调整学习率（--lr 0.01）
   - 检查是否误用了--disable-quantization
   - 尝试不同的优化器

### Q2: 训练速度很慢

**检查清单**：

```bash
# 1. 检查是否使用GPU
python -c "import torch; print(torch.cuda.is_available())"

# 2. 监控GPU使用
nvidia-smi -l 1  # 每秒刷新

# 3. 使用性能分析
python -m cProfile -s cumtime runner/train_mnist_lenet5_ternary > profile.txt
```

**优化建议**：
- 启用CUDA：--device cuda
- 增加batch size（内存允许）
- 禁用num-workers：--num-workers 0
- 减少max-train-batches测试快速训练

### Q3: 模型不收敛（loss不下降）

**检查清单**：

```python
# 1. 检查学习率是否过大
print(f"Learning rate: {optimizer.param_groups[0]['lr']}")

# 2. 检查梯度是否为NaN
for name, param in model.named_parameters():
    if param.grad is not None and torch.isnan(param.grad).any():
        print(f"NaN gradient in {name}")

# 3. 检查损失函数
output = model(dummy_input)
loss = criterion(output, dummy_target)
print(f"Loss type: {loss.dtype}, value: {loss.item()}")
```

**解决方案**：
- 降低学习率（--lr 0.001）
- 添加梯度裁剪（见前面的优化建议）
- 检查数据标准化是否正确
- 尝试使用Adam优化器：--optimizer Adam

### Q4: CUDA内存溢出 (Out of Memory)

```bash
# 快速解决方案
python -m runner.train_mnist_lenet5_ternary \
    --batch-size 16 \        # 减半
    --num-workers 0 \        # 禁用多进程
    --device cuda

# 或使用CPU
python -m runner.train_mnist_lenet5_ternary --device cpu
```

### Q5: 结果无法复现

**保证复现性的步骤**：

```python
# runner/training.py 已实现，确保：
1. set_seed(args.seed)  # 设置随机种子
2. torch.backends.cudnn.deterministic = True  # CUDA确定性
3. torch.backends.cudnn.benchmark = False     # 禁用算法自适应

# 运行时保存配置
# - args.json: 所有参数
# - runtime.json: 运行时配置
# - git commit: 代码版本
```

使用相同参数重新运行应该得到相同结果。

---

## 结果分析脚本

### 脚本1：简单精度对比

```python
# scripts/compare_accuracy.py
import json
import pandas as pd
from pathlib import Path

results_dir = Path("results")
models = ["mnist_lenet5_binary", "mnist_lenet5_ternary"]

results = []
for model in models:
    summary_file = results_dir / model / "evaluation" / "test_summary.json"
    if summary_file.exists():
        with open(summary_file) as f:
            data = json.load(f)
            results.append({
                "Model": model,
                "Top1 Accuracy": data["metrics"]["top1"],
                "Top5 Accuracy": data["metrics"]["top5"],
                "Loss": data["metrics"]["loss"]
            })

df = pd.DataFrame(results)
print(df.to_string(index=False))
df.to_csv("comparison.csv", index=False)
```

### 脚本2：绘制训练曲线

```python
# scripts/plot_training.py
import matplotlib.pyplot as plt
import pandas as pd

metrics = pd.read_csv("results/mnist_lenet5_ternary/my_run/metrics.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 损失曲线
axes[0].plot(metrics["epoch"], metrics["train_loss"], label="Train")
axes[0].plot(metrics["epoch"], metrics["test_loss"], label="Test")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()
axes[0].grid(True)

# 精度曲线
axes[1].plot(metrics["epoch"], metrics["train_top1"], label="Train")
axes[1].plot(metrics["epoch"], metrics["test_top1"], label="Test")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Top1 Accuracy (%)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("training_curves.png")
print("Saved to training_curves.png")
```

### 脚本3：硬件变异敏感性分析

```python
# scripts/robustness_analysis.py
import json
from pathlib import Path
import pandas as pd

checkpoint = "results/mnist_lenet5_ternary/*/checkpoint_best.pth"
variations = [
    {"d2d": 0.0, "c2c": 0.0},
    {"d2d": 0.1, "c2c": 0.0},
    {"d2d": 0.0, "c2c": 0.05},
    {"d2d": 0.1, "c2c": 0.05},
    {"d2d": 0.1, "c2c": 0.05, "endurance": 0.02},
]

results = []
for var in variations:
    args = f"--checkpoint {checkpoint}"
    for k, v in var.items():
        args += f" --{k} {v}"
    
    print(f"Testing with: {var}")
    # 调用测试脚本...
    # 收集结果

# 分析结果
print("\nRobustness Summary:")
for result in results:
    print(f"{result['config']}: acc={result['acc']:.2f}%")
```

---

## 扩展阅读

### 推荐阅读顺序
1. README.md - 项目概述
2. MODULES_GUIDE.md - 核心模块细节
3. 本文档 - 运行和优化
4. runner/*.py 源代码 - 实现细节

### 论文参考
- Courbariaux et al., "Binarized Neural Networks," NIPS 2016
- Zhou et al., "Ternary Weight Networks," NIPS 2016
- Mohammad Rastegari et al., "XNOR-Net," ECCV 2016

### 相关项目
- PyTorch官方文档：https://pytorch.org/docs
- 量化学习资源：https://github.com/topics/neural-network-quantization

---

**更新日期**: 2025年4月12日  
**作者**: Claude Code助手
