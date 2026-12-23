# 神经网络基础实验

欢迎来到这套神经网络动手实践教程。我们将围绕一个结构清晰、计算量适中的 **3 层全连接网络（MLP：`784 → 128 → ReLU → 64 → ReLU → 10`，总参数量 `109,386`）** 与经典的 **MNIST 手写数字数据集**，走完一条“先看透底层机制、再切换到工程框架”的学习路径。



## 一、前置说明



### 1.  为什么采用“纯 NumPy → PyTorch”的双阶段路线？

在学习神经网络时，直接跳进高级框架很容易把关键机制当作“黑盒”来调；而一上来就在超大模型或复杂数据上硬啃底层公式，又容易陷入细节泥淖。以 `784 → 128 → 64 → 10` 的全连接网络和 MNIST 作为切入点，有两个天然优势：

* **第一阶段：纯 NumPy 手写闭环（吃透原理与形状流转）**

  * 亲手编写权重初始化、前向矩阵乘法、ReLU 激活、数值稳定的 Softmax 与交叉熵损失、链式法则反向传播梯度以及 Mini-Batch 参数更新。


  * 清晰掌控数据切分（训练/验证/测试）、归一化统计量隔离、检查点（`.npz`）存读、独立进程验证、混淆矩阵分析与断点续训，建立完整的实验闭环。



* **第二阶段：迁移到 PyTorch 工程化实践（掌握现代工作流）**


  * 将纯 NumPy 中手动维护的张量、梯度与循环逻辑，对应迁移为 `nn.Module` 模型定义、`Dataset` / `DataLoader` 数据管线、自动微分（`Autograd`）、设备管理（CPU/GPU）与标准训练/评估循环。


  * 通过“同规格网络 + 同一数据集”的横向对照，直观理解框架封装省去了哪些重复劳动，又保留了哪些核心控制权。




### 2. 网络规格与学习全景

| 维度         | 约定与规格说明                                               |
| ------------ | ------------------------------------------------------------ |
| 网络结构     | 输入展平 784（28×28 灰度图）→ Linear(784, 128) → ReLU → Linear(128, 64) → ReLU → Linear(64, 10) 输出 Logits |
| 参数规模     | 100,480 + 8,256 + 650 = 109,386 个可学习参数（含偏置项）     |
| 数据集与划分 | MNIST 官方训练集（60,000）切分为训练/验证集（如 50,000 / 10,000），官方测试集（10,000）独立留作最终评估 |
| 阶段一重点   | 纯 NumPy 实现模型、数据批处理、训练闭环、存档/独立验证、混淆矩阵与误判分析 |
| 阶段二重点   | PyTorch nn.Module、Dataset & DataLoader、自动求导训练循环与实验对照 |



网络结构图：![nn_mnist](./images/nn_mnist.svg)



### 3.  建议的学习节奏与前置准备

1. **环境隔离**：建议使用 Miniconda 创建独立的虚拟环境，按阶段安装所需依赖，避免包版本互相干扰。


2. **先跑通再深究**：每个阶段都先争取把“数据加载 → 前向/损失 → 反向/更新 → 评估/存读”的最小闭环跑通，再逐步观察 Loss/准确率曲线、易混数字对与超参数变化的影响。


3. **带着对比去学**：在第二阶段写 PyTorch 代码时，随时对照第一阶段 NumPy 里的对应步骤——哪一步变成了 `nn.Linear` 或 `nn.Module`，哪一步交给了 `loss.backward()` 和 `optimizer.step()`。



## 二、纯NumPy实现

本示例将采用MNIST数据集，全称是 Modified National Institute of Standards and Technology database（修改版国家标准与技术研究所数据库），由图灵奖得主 Yann LeCun、Corinna Cortes 和 Chris Burges 等人于 1998年 创建并发布。

### 1. MNIST数据集介绍

MNIST 是机器学习领域最著名的数据集之一，常被称为该领域的 “果蝇” 或 “Hello World” 。它规模小巧、格式规整，几十年来一直是入门教学和算法基准测试的首选。它包含 70,000 张手写数字图片，具体划分如下：

| 子集       | 图像数量  | 对应文件（原始格式）         |
| :--------- | :-------- | :--------------------------- |
| **训练集** | 60,000 张 | `train-images-idx3-ubyte.gz` |
| **测试集** | 10,000 张 | `t10k-images-idx3-ubyte.gz`  |

数据集共有 **10 个类别**（数字 0 到 9），每个类别约有 7,000 张图像，分布相对均衡。标签文件（`train-labels-idx1-ubyte.gz` 和 `t10k-labels-idx1-ubyte.gz`）则分别存储了这 70,000 张图像对应的正确数字。

**1. 数据特点**

MNIST 的每一张图片都经过了精心的标准化处理，这使得模型可以直接专注于学习数字的形状特征。

- **尺寸与格式**：每张图都是 **28×28 像素**的**灰度图像**。
- **像素值**：原始像素值为 **0 到 255** 的整数。在训练时，通常会将其归一化到 **[0, 1]** 的浮点数范围（例如除以 255）。
- **标准化流程**：原始数字首先被缩放以适配一个 **20×20** 像素的框并保持长宽比，然后通过计算像素的**质心**，被放置在一个 **28×28** 图像的正中央。由于缩放过程使用了抗锯齿技术，最终产生了灰阶效果，而非仅有黑白两色。

**2. 基准性能参考**

MNIST 上不同复杂度模型的典型表现，可以清晰地展示深度学习在此类任务上的优势：

| 模型类型                           | 典型准确率  | 说明                                                         |
| :--------------------------------- | :---------- | :----------------------------------------------------------- |
| **逻辑回归 (Logistic Regression)** | ~92.5%      | 简单的线性模型，作为基线参考                                 |
| **多层感知机 (MLP)**               | ~98.1%      | 引入了非线性隐藏层，性能显著提升                             |
| **卷积神经网络 (CNN)**             | ~99.9%      | 利用局部特征和权值共享，成为该任务的标准架构                 |
| **CNN + ViT 混合模型**             | **~99.97%** | 结合了 CNN 的局部特征提取和 Transformer 的全局建模能力，代表了当前在该数据集上的顶尖水平 |

作为对比，支持向量机（SVM）在 MNIST 发布初期曾达到约 **0.8% 的错误率**（即 99.2% 的准确率），这在当时已是非常出色的结果。

**3. 历史地位与局限性**

MNIST 的历史地位毋庸置疑：它是深度学习复兴历程中关键的“试金石”，LeNet-5 等经典 CNN 架构正是在它上面验证了有效性，从而推动了整个领域的发展。

然而，正因为其高度标准化和相对简单，MNIST 在今天的作用已经发生了转变。**它已不再是一个有挑战性的研究基准**。当前顶尖模型的准确率已逼近 100%，性能趋于“饱和”，难以有效区分不同模型的优劣。它固定的 28×28 灰度图像和居中的数字，也无法反映真实世界数据的复杂性、多样性和噪声。

因此，MNIST 在当下的核心价值更多在于**教学、算法原型验证和流程调试**。当你需要快速验证一个想法或跑通一套训练流程时，MNIST 依然是一个可靠、快速的起点；但要评估模型在真实场景下的能力，则需要转向更复杂的数据集（如 CIFAR、ImageNet 等）。

### 2. 下载数据集

手动下载 MNIST 数据集，主要是为了应对官方原站点（`yann.lecun.com`）访问不稳定的情况。下面是从下载到放置的完整步骤。

#### 第一步：获取4个核心文件

MNIST 数据集由 4 个 `.gz` 压缩文件组成，总计约 11MB。你需要将它们全部下载到本地。

**文件名列表：**
*   `train-images-idx3-ubyte.gz`（训练集图像，60,000张）
*   `train-labels-idx1-ubyte.gz`（训练集标签，60,000个）
*   `t10k-images-idx3-ubyte.gz`（测试集图像，10,000张）
*   `t10k-labels-idx1-ubyte.gz`（测试集标签，10,000个）

**下载源选择：**
由于官方原链接可能无法访问，建议优先使用以下更稳定的镜像源：

*   **PyTorch 官方备用源 (推荐)**：PyTorch 自身也将此源作为镜像，稳定性较好。
    *   基础地址：`https://ossci-datasets.s3.amazonaws.com/mnist/`
    *   下载示例：`https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz`
*   **Google 托管源**：也是一个可靠的备选。
    *   基础地址：`https://storage.googleapis.com/cvdf-datasets/mnist/`
*   **官方原站 (备选)**：`http://yann.lecun.com/exdb/mnist/`（可能不稳定）。

**注意**：请保持文件名为原始名称，**不要提前解压**`.gz`文件。

#### 第二步：放置到正确目录

将下载好的 4 个文件，放入你的代码（如 PyTorch）能够识别的特定目录结构中。

如果你在代码中设置的根目录是 `root='./data'`，那么完整的路径应为：

```
你的项目目录/
└── data/
    └── MNIST/
        └── raw/          <-- 将4个 .gz 文件直接放在这里
            ├── train-images-idx3-ubyte.gz
            ├── train-labels-idx1-ubyte.gz
            ├── t10k-images-idx3-ubyte.gz
            └── t10k-labels-idx1-ubyte.gz
```

关键点是创建 `MNIST/raw/` 这一层级，并将文件放入其中。PyTorch 在 `download=False` 时会在此路径下查找这些原始文件。

#### 第三步：修改代码以离线加载

如果使用了torchvision，在数据放置好后并初始化数据集时，务必将 `download` 参数设置为 **`False`**，以强制程序从本地读取，避免触发网络请求。

```python
from torchvision import datasets, transforms

# 假设你的文件放在了 ./data/MNIST/raw/ 目录下
train_dataset = datasets.MNIST(
    root='./data', 
    train=True, 
    download=False,  # 关键改动：从 True 改为 False
    transform=transforms.ToTensor()
)
```

#### 补充说明

如果使用的是 `mnist` 这类第三方库而非 `torchvision`，放置位置可能不同。它通常会读取用户目录下的 `~/.mnist` 文件夹或环境中的 `site-packages/mnist/data` 路径。不过，按照 `torchvision` 的标准结构操作，是更通用和稳妥的选择。

### 3. 训练模型

上一节示例假设用的是 `torchvision.datasets.MNIST(..., download=True)` 自动下载并读取数据。如果要**提前下载好并放到固定目录**（方便离线/内网环境或减少重复下载），**需要**先准备数据目录并放入对应文件，但**不强制要求必须用 `torchvision` 自动下载**——只要目录和加载方式对得上，既可以直接放本地文件，也可以先下载一份缓存下来。

下面按 **数据放置方式 → Miniconda 环境准备 → 启动训练** 给出可操作的完整步骤：

#### 确认数据集就绪

* 在线联网且装了 `torchvision`：无需手动提前下载，脚本运行到 `datasets.MNIST(root="./data", train=True, download=True)` 时会自动下载并解压到 `./data/MNIST/raw/` 下。
* **离线/内网或想提前放好数据**：建议把数据统一放到工作目录下的 `./data`（与脚本中 `data_dir="./data"` 一致），有两种常见做法：

  1. **预先下载缓存**：在有网机器上跑一次 `datasets.MNIST(root="./data", train=True, download=True)` 和 `train=False`，把生成的 `./data/MNIST/` 目录整个拷贝到目标机器的 `./data/MNIST/` 即可（随后将 `download=False` 更稳妥）。

  2. **放置官方 IDX 原始文件并改写加载器**：如果你手动下载了官方的四个压缩/解压 IDX 文件（`train-images-idx3-ubyte`、`train-labels-idx1-ubyte`、`t10k-images-idx3-ubyte`、`t10k-labels-idx1-ubyte`），建议放在 `./data/MNIST/raw/`（或自定目录如 `./data/mnist_raw/`），并在 `load_mnist_numpy` 中用 `np.frombuffer` 按 IDX 文件头偏移读取（`images` 跳过 16 字节头，`labels` 跳过 8 字节头），这样即使没有 `torchvision` 也能纯 NumPy 读入。

#### 准备隔离虚拟环境

假设系统已安装 `conda`（Miniconda）。建议为该纯 NumPy 实验创建独立环境（例如 `numpy-mnist`），避免污染全局或已有框架环境：

```bash
# 1. 创建并激活独立的 Miniconda 虚拟环境（指定 Python 3.12）
conda create -n numpy-mnist python=3.12 -y
conda activate numpy-mnist

# 2. 安装 NumPy（若需自动下载/读取 MNIST 图像，可按需安装 torchvision；若纯离线读 IDX/NPZ，仅装 numpy 即可）
conda install numpy -y

# 如需使用 torchvision 下载/读取 MNIST，可在同一环境中安装：
# pip install torchvision

```

快速验证环境与目录准备：

```bash
cd ~/mnist_numpy
python -c "import numpy as np; print('NumPy version:', np.__version__)"

```

####  启动训练

训练脚本名称为 `train_mnist_numpy.py`（放在 `~/mnist_numpy/` 下），在激活的 `numpy-mnist` 环境中直接运行即可：

```bash
conda activate numpy-mnist
cd ~/NN_Basics

# 前台运行训练
python train_mnist_numpy.py

# 若希望后台运行并保存训练日志（适合较长时间观察）
mkdir -p logs
nohup python -u train_mnist_numpy.py > logs/train.log 2>&1 &
tail -f logs/train.log
```

一次训练的示例结果如下：

```text
参数统计: {'Linear 1': 100480, 'Linear 2': 8256, 'Linear 3': 650, 'Total': 109386}
样本划分 -> Train: 50000 | Val: 10000 | Test: 10000 | 训练集统计量 mean=0.1310, std=0.3085
Epoch [ 1/10] | Train Loss: 0.3337, Acc: 90.00% | Val Loss: 0.1595, Acc: 95.43% * [Saved best_model.npz]
Epoch [ 2/10] | Train Loss: 0.1427, Acc: 95.74% | Val Loss: 0.1479, Acc: 95.78% * [Saved best_model.npz]
Epoch [ 3/10] | Train Loss: 0.1001, Acc: 96.96% | Val Loss: 0.1218, Acc: 96.37% * [Saved best_model.npz]
Epoch [ 4/10] | Train Loss: 0.0772, Acc: 97.67% | Val Loss: 0.0985, Acc: 97.27% * [Saved best_model.npz]
Epoch [ 5/10] | Train Loss: 0.0602, Acc: 98.18% | Val Loss: 0.0964, Acc: 97.22% * [Saved best_model.npz]
Epoch [ 6/10] | Train Loss: 0.0491, Acc: 98.53% | Val Loss: 0.1082, Acc: 96.82%
Epoch [ 7/10] | Train Loss: 0.0399, Acc: 98.86% | Val Loss: 0.0921, Acc: 97.35% * [Saved best_model.npz]
Epoch [ 8/10] | Train Loss: 0.0314, Acc: 99.13% | Val Loss: 0.0902, Acc: 97.46% * [Saved best_model.npz]
Epoch [ 9/10] | Train Loss: 0.0256, Acc: 99.34% | Val Loss: 0.0945, Acc: 97.60%
Epoch [10/10] | Train Loss: 0.0204, Acc: 99.51% | Val Loss: 0.0913, Acc: 97.50%
------------------------------------------------------------------------
测试集评估（Test Set）-> Loss: 0.0844 | Acc: 97.58%
存档完成 -> Best Epoch: 8 (Val Loss: 0.0902, Val Acc: 97.46%) | 最佳权重: checkpoints_numpy/best_model.npz | 最近检查点: checkpoints_numpy/last_checkpoint.npz
```

#### 训练过程中的检查要点

* **首次启动与数据加载**：若开启自动下载，首次运行会先下载并解压数据集；若使用本地数据，先核对路径与形状是否为 `x_train: (50000, 784)`、`y_train: (50000,)`、`x_test: (10000, 784)`。
* **收敛与评估节奏**：每轮 Epoch 观察 `Train Loss` / `Train Acc` 是否稳步下降/上升，以及 `Val Loss` / `Val Acc` 是否同步改善（若 Train 持续降而 Val 开始回升，说明出现过拟合）；全部 Epoch 跑完后再看最终 `Test Set` 结果。
* **纯 NumPy 性能预期**：109,386 参数的 3 层 MLP 在 CPU 上跑 60,000 张 MNIST 通常每 Epoch 只需几秒到十几秒，适合快速验证原理与数据流转。

### 4. 加载训练好的模型

模型训练完成后，在纯 NumPy 场景下**加载并验证**的核心做法是：将训练好的权重（`W1, b1, W2, b2, W3, b3`）及预处理统计量（如训练集 `mean` / `std`）保存到磁盘（如 `.npz` 文件），随后在**独立的新 Python 进程**中实例化相同结构的网络、载入参数、按相同预处理口径处理输入、计算预测与指标，并与训练结束时的输出或验证/测试集结果做对比验证。**通常不需要额外部署 WebUI**——脚本化加载与批量/单条推理验证就足以证明模型链路可用；只有在需要对外提供图形化交互演示或在线试用时，才考虑加一层 WebUI。

#### 保存权重与预处理参数（训练结束时）

在训练脚本末尾增加保存逻辑，把参数和归一化统计量一起存下来，避免新进程丢失预处理口径：

```python
def save_numpy_checkpoint(filepath: str, model: PureNumPyMNISTMLP, stats: dict[str, float]) -> None:
    np.savez(
        filepath,
        W1=model.W1,
        b1=model.b1,
        W2=model.W2,
        b2=model.b2,
        W3=model.W3,
        b3=model.b3,
        mean=np.array([stats["mean"]], dtype=np.float64),
        std=np.array([stats["std"]], dtype=np.float64),
    )

```

#### 在独立进程中加载、推理与三项验证

接下来要使用独立的 `verify_mnist_numpy.py` 脚本，通过 `subprocess` 或单独终端启动一个全新 Python 进程来验证：

* **结构与状态完整性验证**：核对 `.npz` 中的键名齐全，加载后的 `W1~W3`、`b1~b3` 形状与 `(784, 128)`、`(1, 128)`、`(128, 64)`、`(1, 64)`、`(64, 10)`、`(1, 10)` 一致，且无 `NaN`/`Inf`。


* **预测一致性验证**：拿同一批固定输入样本（如测试集前 64 张按同一 `mean`/`std` 归一化后的 `(64, 784)` 数组），对比保存前模型输出与新进程加载模型输出的 `logits` 差值（`np.max(np.abs(logits_before - logits_after))`）和预测类别是否一致。


* **测试集/固定样本评估验证**：在独立进程中跑测试集（或固定样本集）前向推理，统计 `argmax` 类别预测与准确率/Loss，确认行为符合预期。

**运行验证**：

```
python ./verify_mnist_numpy.py
```

**运行与验收要点**:

- 在独立进程中执行：先跑完更新后的 mnist-numpy.py 生成 ./checkpoints_numpy/best_model.npz，再另起一条命令执行 python verify_mnist_numpy.py（注意：纯 NumPy 没有 model.eval() 或 torch.no_grad() 的图机制，但必须使用同一套 mean/std 预处理，且直接对 logits 取 argmax 即可得到类别预测）。

- 对比结果与复现一致性：核对独立进程输出的 Test Acc 是否与训练脚本末尾最佳模型对应的测试集准确率一致；若需做“保存前 vs 加载后”逐值比对，可在保存 best_model.npz 前顺便把固定样本 probe_logits 存入存档或打印出来，加载后再算 np.max(np.abs(logits_before - logits_after))（正常应接近 0.0）。

针对前一次示例中的验证结果如下：

```text
[1/3 结构与状态校验通过] 已加载 checkpoints_numpy/best_model.npz | 恢复统计量 mean=0.1310, std=0.3085
[2/3 固定样本预测校验] 前 32 条样本 Acc=96.88% | 前 10 条预测=[7, 2, 1, 0, 4, 1, 4, 9, 6, 9] | 真实=[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
[3/3 独立进程测试集评估] Test Samples=10000 | Test Acc=97.50%
```



### 5. 训练摘要、混淆矩阵/误判样本统计与续训恢复

接下来需要做的是，为这次纯 NumPy MNIST 训练闭环补上训练结果摘要、测试集混淆矩阵与易混类别统计、典型误分类样本抽检，以及可选的断点续训（从 last_checkpoint.npz 恢复）演示，让整个实验既能“存得出、读得回、算得准”，又能“说得清错在哪里、还能接着训”。

- 训练结果摘要（Summary）：汇总最佳验证轮次（best_epoch）、最佳验证 Loss / Acc、最终测试集 Loss / Acc、总参数量与存档文件路径，方便快速对比不同超参数或轮次的结果。

- 测试集混淆矩阵与 Top 易混数字对：在测试集上计算 10×10 混淆矩阵（行：真实类别 0~9，列：预测类别 0~9），统计非对角线上最容易混淆的 (真实 -> 预测) 数字对，量化错误集中度，并与准确率/Loss 互补。

- 典型误分类样本抽检：挑出若干预测错误的样本索引，打印其 真实标签 -> 预测标签 以及预测概率分布中 Top-2 类别与置信度，帮你在没有画布或绘图库的情况下也能直接定位易错样本。

- 断点续训恢复演示（从 last_checkpoint.npz 接续训练）：利用训练步保存的 last_checkpoint.npz 中的 epoch、global_step、best_val_loss 与权重参数，在独立进程或新调用中接续多跑几个 Epoch，验证进度与状态衔接是否顺畅。

继续之前，需要先确认前面运行train_mnist_numpy.py脚本的结果已经存在（已生成 ./checkpoints_numpy/best_model.npz 和 last_checkpoint.npz），再单运行 analyze_and_resume_numpy.py 完成分析与续训验证。

```bash
python analyze_and_resume_numpy.py
```

**观察重点**：

- 指标与混淆矩阵对照：看 Test Acc 与第 3 步的 97.50% 是否一致，再看 Top 易混数字对（如 4 -> 9、3 -> 8、2 -> 7 等）是否集中，确认错因是否符合手写数字结构特征。

- 误分类样本 Top-2 概率：若模型在 真实 与 预测 之间犹豫（例如两者概率接近），多半属于字迹模糊或书写变形；若高置信度错判，则值得抽检原始像素形态或检查预处理口径。

- 续训状态衔接：恢复 last_checkpoint.npz 时，epoch 和 global_step 应当紧接上一次结束位置往下递增，而不是从 0 重算。

下面继前一次训练后取得的分析结果：

```plaintext
============================================================================
[第 4.1 步 · 训练与测试摘要]
测试集评估 -> Test Loss: 0.0859 | Test Acc: 97.50% | 误分类总数: 250/10000
存档元信息 -> 已完成 Epoch: 10, Global Step: 3910 | 最佳验证轮次: Epoch 8 (Val Loss=0.0902, Val Acc=97.46%)

[第 4.2 步 · 测试集 10x10 混淆矩阵（行=真实 True，列=预测 Pred）]
T\P    0    1    2    3    4    5    6    7    8    9
 0   973    0    1    0    0    1    0    1    3    1
 1     0 1126    2    1    0    0    2    2    2    0
 2     9    3 1002    1    1    0    1    8    7    0
 3     2    1    5  983    0    6    0    3    5    5
 4     2    0    4    2  951    0    6    3    2   12
 5     4    0    0   10    1  863    5    0    5    4
 6     6    3    0    1    3    5  940    0    0    0
 7     1    8    9    2    0    0    0  998    1    9
 8    10    0    2    5    5    5    3    3  938    3
 9     4    4    1    4   11    3    2    4    0  976

Top 8 易混淆数字对（真实 -> 预测）:
  真实 4 -> 预测 9 : 12 条
  真实 9 -> 预测 4 : 11 条
  真实 8 -> 预测 0 : 10 条
  真实 5 -> 预测 3 : 10 条
  真实 7 -> 预测 9 : 9 条
  真实 7 -> 预测 2 : 9 条
  真实 2 -> 预测 0 : 9 条
  真实 7 -> 预测 1 : 8 条

[第 4.3 步 · 典型误分类样本抽检（展示前 8 条）]
  样本 #   8 | 真实: 5 | 预测: 6 | Top-2 概率: 类别6(79.7%), 类别5(20.3%)
  样本 # 245 | 真实: 3 | 预测: 1 | Top-2 概率: 类别1(63.1%), 类别3(27.5%)
  样本 # 247 | 真实: 4 | 预测: 6 | Top-2 概率: 类别6(50.9%), 类别2(48.2%)
  样本 # 259 | 真实: 6 | 预测: 0 | Top-2 概率: 类别0(79.6%), 类别6(19.3%)
  样本 # 321 | 真实: 2 | 预测: 7 | Top-2 概率: 类别7(96.0%), 类别2(3.3%)
  样本 # 340 | 真实: 5 | 预测: 3 | Top-2 概率: 类别3(99.4%), 类别5(0.6%)
  样本 # 445 | 真实: 6 | 预测: 0 | Top-2 概率: 类别0(99.4%), 类别6(0.6%)
  样本 # 447 | 真实: 4 | 预测: 9 | Top-2 概率: 类别9(93.0%), 类别7(2.6%)
============================================================================
```

对应的图形化的混淆矩阵：

![confusion-matrix](./images/confusion-matrix.svg)

### 6. 从Checkpoint续训

要通过续训来验证 `./checkpoints_numpy/last_checkpoint.npz` 的接续训练，最直接的方式是在 `analyze_and_resume_numpy.py` 里把 `resume_from_checkpoint_demo(...)` 的调用放开，也可以或单独写一段一键续训校验调用，重点核对三件事：

1. **状态能否完整恢复**：`epoch`、`global_step`、`mean`、`std` 以及 `W1~W3`、`b1~b3` 能否顺利从 `last_checkpoint.npz` 载入。
2. **训练进度是否顺接**：续训第一轮的 `Epoch` 编号应当紧接已完成的轮次往下算（例如之前跑完 10 轮，`epoch=10`，续训第一轮应为 `Epoch 11`），且 `global_step` 应从原有步数（如 `3910`）继续累加。
3. **权重更新是否生效**：续训前后模型参数或指标发生变化，说明反向传播与 `backward_and_step` 正常执行。

#### 独立执行断点续训验证

为了不改动已有的分析脚本，我们接下来使用一个新建的小脚本 `run_resume_check.py`（放在与 `analyze_and_resume_numpy.py` 同目录下），直接复用其中的 `PureNumPyMNISTMLP`、`load_npz_into_model`、`load_full_mnist_numpy` 与 `iter_batches`，顺便打印**续训前参数快照差值**和**续训后测试集评估结果**，把“能接着训”也一起验掉：

```python
python run_resume_check.py
```

输出重点核对三点：

* **轮次与步数连续**：`Epoch` 从 `11` 开始、`Global Step` 从 `3910` 往上增长（每 Epoch 50,000 条样本按 `batch_size=128` 分批约为 391 步，2 轮约新增 782 步）。
* **参数确实被更新**：`W3 最大参数变化` 应大于 `0`（如 `1e-3` 量级），证明梯度计算与参数更新已正常衔接。
* **学习率设置稳妥**：之前第 9–10 轮训练集准确率已达 `99.34% -> 99.51%`，续训时用较小的学习率（如 `0.02`，低于初始 `0.1`）更有利于精细收敛，避免步子过大冲过局部最优。

在 run_resume_check.py 续训循环结束后，可以加上如下保存逻辑（同样用 .copy() 打包并原子替换写盘）。相关的完整实现，保存在run_resume_check_with_checkpoint.py脚本中，你可以按需调用、测试。



## 三、PyTorch实现

[点击这里](../PyTorch_NN_Basics)

