# 文档索引和快速开始指南

## 📚 完整文档清单

你现在拥有以下4份完整文档：

### 1. **README.md** - 项目主文档 ⭐
- **用途**：项目整体概览、核心模块详解、运行方式
- **包含内容**：
  - 项目概述和结构说明
  - 每个模块的详细功能描述
  - 所有命令行参数解释表
  - 快速入门示例
  - 常见问题解答
- **适合阅读者**：新用户、完整了解项目结构

### 2. **MODULES_GUIDE.md** - 量化技术深度指南
- **用途**：理解核心的量化机制实现
- **包含内容**：
  - 二进制化、三进制化详细原理
  - 每个类和函数的逐行解析
  - 数学公式和量化过程示例
  - 使用常见模式和反例
  - 调试技巧
- **适合阅读者**：要修改量化代码、深入理解算法的用户

### 3. **RUNNING_AND_OPTIMIZATION.md** - 实践运行指南
- **用途**：学会如何运行和优化代码
- **包含内容**：
  - 快速启动步骤
  - 参数详解和常用组合
  - 性能优化建议（混合精度、梯度累积等）
  - 常见问题解决方案
  - 实验工作流脚本
  - 结果分析脚本
- **适合阅读者**：要训练模型、解决问题、进行实验的用户

### 4. **IMPROVEMENTS.md** - 代码改进建议
- **用途**：代码质量提升和功能扩展
- **包含内容**：
  - 代码质量改进（类型标注、单元测试等）
  - 性能优化机会（混合精度、分布式训练）
  - 新功能扩展（更多数据集、实验跟踪、模型导出）
  - 项目结构优化建议
  - 优先级排序清单
- **适合阅读者**：想改进代码、添加新功能的开发者

---

## 🚀 快速开始（5分钟）

### Step 1: 环境设置（2分钟）
```bash
# 安装依赖
pip install torch torchvision pandas numpy

# 验证PyTorch
python -c "import torch; print(f'PyTorch {torch..__version__}, CUDA available: {torch.cuda.is_available()}')"
```

### Step 2: 运行第一个实验（3分钟）
```bash
# 训练MNIST LeNet5二进制网络（~30秒，CPU可能慢点）
cd TernaryNet.pytorch-master
python -m runner.train_mnist_lenet5_binary --epochs 3 --device cuda

# 查看结果
cat results/mnist_lenet5_binary/*/metrics.csv
```

**预期输出**：
- 训练日志输出到终端
- 结果保存在 `results/mnist_lenet5_binary/{timestamp}/`
- 包含 `metrics.csv`、`checkpoint_best.pth` 等文件

---

## 📋 常见任务速查表

### 任务1：训练MNIST模型

```bash
# 二进制网络（MLP）
python -m runner.train_mnist_mlp_binary --epochs 50 --device cuda

# 三进制网络（LeNet5）
python -m runner.train_mnist_lenet5_ternary --epochs 50 --device cuda

# 快速测试（用于调试）
python -m runner.train_mnist_lenet5_ternary \
    --epochs 3 \
    --batch-size 128 \
    --max-train-batches 50
```

### 任务2：训练CIFAR10模型

```bash
# ResNet-18二进制网络
python -m runner.train_cifar10_resnet_binary --epochs 240 --device cuda

# ResNet-18三进制网络
python -m runner.train_cifar10_resnet_ternary \
    --epochs 240 \
    --batch-size 128 \
    --optimizer SGD \
    --lr 0.1 \
    --device cuda
```

### 任务3：评估已训练的模型

```bash
# 找到checkpoint文件
ls results/mnist_lenet5_ternary/*/checkpoint_best.pth

# 评估
python -m runner.test_mnist_lenet5_ternary \
    --checkpoint results/mnist_lenet5_ternary/20250412_150000/checkpoint_best.pth \
    --device cuda
```

### 任务4：对比Binary vs Ternary精度

```bash
# 训练两个版本
python -m runner.train_mnist_lenet5_binary --run-name binary_exp
python -m runner.train_mnist_lenet5_ternary --run-name ternary_exp

# 对比脚本
python -c "
import json
import pandas as pd

for task in ['binary', 'ternary']:
    with open(f'results/mnist_lenet5_{task}/{task}_exp/metrics.csv') as f:
        df = pd.read_csv(f)
        final_acc = df['test_top1'].iloc[-1]
        print(f'{task.upper()}: Final Accuracy = {final_acc:.2f}%')
"
```

### 任务5：硬件变异鲁棒性测试

```bash
# 1. 先训练得到checkpoint
CKPT=$(find results/mnist_lenet5_ternary -name "checkpoint_best.pth" | head -1)

# 2. 在不同变异条件下测试
for d2d in 0.0 0.1 0.2; do
    echo "Testing with D2D=$d2d"
    python -m runner.script_entry test mnist_lenet5_ternary \
        --checkpoint $CKPT \
        --d2d $d2d \
        --c2c 0.05 \
        --variation-phase test \
        --output-dir "results/robustness_d2d_$d2d"
done
```

### 任务6：自定义学习率和优化器

```bash
# 尝试不同的优化器
for opt in SGD Adam AdamW RMSprop; do
    python -m runner.train_mnist_lenet5_ternary \
        --epochs 30 \
        --optimizer $opt \
        --lr 0.01 \
        --run-name opt_${opt,,}
done
```

---

## 🎯 按角色选择阅读

### 我是新手用户
1. 先读本文件的快速开始部分
2. 按照 [README.md](README.md) 的"运行方式"运行第一个实验
3. 遇到问题查看 [README.md](README.md) 的"常见问题"

**预计时间**：15分钟

### 我是研究人员/学生
1. 读 [README.md](README.md) 了解完整项目
2. 读 [MODULES_GUIDE.md](MODULES_GUIDE.md) 理解算法细节
3. 用 [RUNNING_AND_OPTIMIZATION.md](RUNNING_AND_OPTIMIZATION.md) 中的脚本进行实验
4. 参考 [IMPROVEMENTS.md](IMPROVEMENTS.md) 优化自己的模型

**预计时间**：2小时

### 我要修改/改进代码
1. 快速看一遍 [README.md](README.md)
2. 深入阅读 [MODULES_GUIDE.md](MODULES_GUIDE.md) 的相关部分
3. 按 [IMPROVEMENTS.md](IMPROVEMENTS.md) 中的建议进行改进
4. 为新代码添加测试（参考IMPROVEMENTS中的测试示例）

**预计时间**：视改进范围而定

### 我遇到了问题
1. 先查 [README.md](README.md#常见问题) 的常见问题
2. 再看 [RUNNING_AND_OPTIMIZATION.md](RUNNING_AND_OPTIMIZATION.md#常见问题和解决方案) 的详细排查
3. 如果涉及算法，查 [MODULES_GUIDE.md](MODULES_GUIDE.md#调试技巧)

---

## 📊 文档内容速查表

| 主题 | README | MODULES_GUIDE | RUNNING | IMPROVEMENTS |
|------|--------|---------------|----------|-------------|
| 项目概述 | ✅ | - | - | - |
| 模块功能 | ✅(简要) | ✅(详细) | - | - |
| 运行命令 | ✅ | - | ✅(详细) | - |
| 参数说明 | ✅ | - | ✅(详细) | - |
| 量化原理 | ✅(基础) | ✅(深入) | - | - |
| 性能优化 | - | - | ✅(详细) | ✅(代码示例) |
| 故障排查 | ✅ | ✅ | ✅(详细) | - |
| 代码改进 | - | - | - | ✅(详细) |
| 实用脚本 | ✅(简单) | - | ✅(详细) | ✅(代码) |

---

## 🔗 文件关系图

```
快速开始
    ↓
README.md (本文件这一部分就是快速开始)
    ├→ 基本理解
    ├→ MODULES_GUIDE.md (深入理解算法)
    ├→ RUNNING_AND_OPTIMIZATION.md (学会运行)
    └→ IMPROVEMENTS.md (改进代码)
```

---

## ✨ 关键命令速查

### 训练
```bash
# 最简单
python -m runner.train_TASK

# 带参数
python -m runner.train_TASK --epochs 100 --batch-size 64 --lr 0.01 --device cuda

# 快速调试（<1分钟）
python -m runner.train_TASK --epochs 2 --batch-size 128 --max-train-batches 10
```

### 测试
```bash
# 基本测试
python -m runner.test_TASK --checkpoint /path/to/checkpoint_best.pth

# 硬件变异测试
python -m runner.test_TASK --checkpoint ... --d2d 0.1 --c2c 0.05
```

### 查看结果
```bash
# 查看指标
head -5 results/TASK/RUN_NAME/metrics.csv

# 查看完整配置
cat results/TASK/RUN_NAME/args.json | python -m json.tool

# 查看量化配置（TNN）
cat results/TASK/RUN_NAME/runtime.json | python -m json.tool
```

---

## 🐛 快速故障排查

| 问题 | 原因 | 解决方案 |
|------|------|---------|
| `RuntimeError: CUDA out of memory` | 显存不足 | 用 `--batch-size 32` 或 `--device cpu` |
| `ModuleNotFoundError: No module named 'torch'` | PyTorch未安装 | 运行 `pip install torch` |
| 精度很低（<60%） | 参数配置或数据问题 | 查 [README常见问题](README.md#常见问题) |
| 找不到checkpoint | 路径错误 | 用 `find results -name "checkpoint_best.pth"` |
| 训练超级慢 | 使用CPU或num_workers过高 | 加 `--device cuda --num-workers 0` |

---

## 📖 学习路径建议

### 初学者路径（了解项目）
```
1. 本文件 "快速开始" (5min)
   ↓
2. README.md 全文 (30min)
   ↓
3. 运行第一个实验 (5min)
   ↓  
4. 阅读 RUNNING_AND_OPTIMIZATION.md (20min)
```

### 研究人员路径（深入理解）
```
1. README.md (30min)
   ↓
2. MODULES_GUIDE.md (60min)
   ↓
3. RUNNING_AND_OPTIMIZATION.md (30min)
   ↓
4. 设计实验并运行 (根据需要)
   ↓
5. 参考 IMPROVEMENTS.md 优化 (根据需要)
```

### 开发者路径（改进代码）
```
1. README.md 快速了解 (20min)
   ↓
2. MODULES_GUIDE.md 看你要改的部分 (30min)
   ↓
3. IMPROVEMENTS.md 看相关建议 (20min)
   ↓
4. 修改代码并测试 (根据需要)
   ↓
5. 参考 RUNNING_AND_OPTIMIZATION.md 测试 (根据需要)
```

---

## 🎓 相关资源

### 官方文档
- [PyTorch官方文档](https://pytorch.org/docs/stable/index.html)
- [TorchVision文档](https://pytorch.org/vision/stable/index.html)

### 相关论文
- [Courbariaux et al., "Binarized Neural Networks," NIPS 2016]
- [Zhou et al., "Ternary Weight Networks," NIPS 2016]
- [Rastegari et al., "XNOR-Net," ECCV 2016]

### 类似项目
- [XIConvNet](https://github.com/alidemir1/XIConvNet) - Binary CNNs
- [ttq](https://github.com/vcchen/ttq) - Trained Ternary Quantization
- [PACT](https://arxiv.org/abs/1805.06085) - Parameterized Clipping Activation

---

## 📝 文档维护

### 版本信息
- **最后更新**：2025年4月12日
- **项目版本**：TNN-pytorch-master
- **支持框架**：PyTorch 1.9.0+

### 内容覆盖
- ✅ 项目结构和模块说明
- ✅ 完整的运行指南
- ✅ 参数详解和快速命令
- ✅ 性能优化建议
- ✅ 常见问题解决
- ✅ 代码改进建议
- ✅ 实用脚本和工作流

### 待完成/未来计划
- 🔲 Docker容器支持
- 🔲 Jupyter Notebook教程
- 🔲 API文档自动生成
- 🔲 多语言文档

---

## 📬 联系方式

如有问题或建议：
1. 查看 [README.md](README.md#常见问题)
2. 查看 [RUNNING_AND_OPTIMIZATION.md](RUNNING_AND_OPTIMIZATION.md#常见问题和解决方案)
3. 检查代码注释和docstring

---

## 🎉 总结

你现在拥有：
- ✅ 4份完整的markdown文档（总计10000+ 行）
- ✅ 详细的模块说明和API文档
- ✅ 完整的运行和优化指南
- ✅ 代码改进建议和示例
- ✅ 实用的脚本和工作流

**立即开始**：按照上面的"快速开始"部分，5分钟内就能训练第一个模型！

**想要深入**：选择适合你角色的"按角色选择阅读"部分，逐步学习。

祝你使用愉快！🚀
