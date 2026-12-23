# 基于PyTorch的神经网络基础实验

接续之前[基于NumPy的神经网络基础实验](../NN_Basics)中的实验，接下来将其实现从纯手写NumPy的形式转为基于PyTorch框架的实现。

## 三、基于PyTorch的实现

本示仍将采用MNIST数据集，并假设数据集保存于当前目录的data目录下，请自行复制数据集至当前目录，否则请修改脚本的引用位置。整体的环境及依赖如下图所示。

![environment](./images/environment.svg)

脚本中显式写了自适应设备选择，有无GPU均可执行：

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

- **无 GPU（纯 CPU）时**：脚本会自动回退到 `cpu` 运行，完整执行 10 个 Epoch 训练、验证、双轨存档与测试集评估（对于 10.9 万参数的 3 层 MLP，纯 CPU 跑 10 轮通常也只需十几秒到数十秒）。

  **有 GPU（如 RTX 3090 / 4080 / 4090）时**：脚本会自动把模型与每个 Batch 的张量搬运到 `cuda`，并开启 `pin_memory=True` 与 `non_blocking=True` 异步主机到设备传输，显著缩短单轮训练耗时。

若是在在 Linux / Windows 物理机或容器中使用 NVIDIA GPU 运行该脚本，需要上下两层软件栈配合（缺一不可）：

1. **宿主机内核与驱动层（系统级，不可仅靠 `pip` 安装）**
   - **NVIDIA 显卡驱动（NVIDIA Driver）与内核模块（`nvidia.ko`、`nvidia_uvm.ko`）**：负责识别物理 GPU、管理设备节点（`/dev/nvidia*`）并向上提供驱动接口，可通过 `nvidia-smi` 验证。
   - *（若在 Docker / Kubernetes 中运行）*：还需宿主机安装 **NVIDIA Container Toolkit**（及 K8s 侧的 NVIDIA Device Plugin），把 GPU 设备和驱动库挂载进容器。
2. **Python 环境内的 CUDA 加速版 PyTorch 生态（用户态，可通过 `pip` / `conda` 安装）**
   - **CUDA 版 `torch` 与 `torchvision`**：安装官方带 CUDA 标记的 wheel（如 `cu124`）时，`pip` 会自动拉取用户态 GPU 计算与运行时子包（无需在系统里手动装完整版 CUDA Toolkit 也能跑通脚本）：
     - **`nvidia-cuda-runtime-cu12`**：CUDA 运行时环境与上下文/显存调度接口。
     - **`nvidia-cublas-cu12` / `nvidia-cudnn-cu12`**：线性层矩阵乘法（GEMM）与神经网络算子加速库（本脚本 3 层 `nn.Linear` 的核心算力来源）。
     - **`nvidia-curand-cu12` / `nvidia-nccl-cu12` / `triton`**：GPU 随机数生成、通信原语与底层内核编译支持。

### 准备隔离虚拟环境

假设系统已安装 `conda`（Miniconda）。建议为该基于PyTorch的实验创建独立环境（例如 `numpy-pytorch`），避免污染全局或已有框架环境：

```bash
# 1. 创建并激活独立的 Miniconda 虚拟环境（指定 Python 3.12）
conda create -n pytorch-mnist python=3.12 -y
conda activate pytorch-mnist

# 2. 安装 NumPy（若需自动下载/读取 MNIST 图像，可按需安装 torchvision）
pip install torch torchvision
```



快速验证环境与目录准备：

```bash
cd ~/PyTorch_NN_Basics
python -c "import torch, torchvision; print('torch:', torch.__version__, '| torchvision:', torchvision.__version__, '| cuda:', torch.cuda.is_available())"
```

上面的命令结果可能显示为如下内容，它显示了两个包的版本，以及是否支持GPU。

```
torch: 2.15.0+cu132 | torchvision: 0.29.2+cu132 | cuda: True
```



###  启动训练

训练脚本名称为 `train_mnist_numpy.py`（放在 `~/PyTorch_NN_Basics/` 下），它是一份单文件、自包含的 PyTorch MNIST 训练闭环脚本，按职责可划分为 **5 个核心模块**（外加脚本入口）。

#### 脚本整体架构概览

![train_scipt](./images/train_scipt.svg)

整个脚本围绕“**离线优先加载数据 → 搭建 3 层 MLP → 批量训练与验证 → 双轨原子存盘**”串联成闭环，既对齐了此前纯 NumPy 版本的切分与归一化约定，也接入了 `torchvision`、`nn.Module`、`DataLoader` 与 `torch.save` 的标准工程工作流。

| 模块序号与名称            | 核心函数 / 类                                                | 主要职责                                                     |
| ------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **1. 数据加载与预处理**   | `_has_local_mnist`、`load_mnist_pytorch`                     | 检查本地数据并决定是否联网下载，完成展平、缩放、切分与防泄漏标准化 |
| **2. 模型定义**           | `PyTorchMNISTMLP`                                            | 实现 `784 -> 128 -> ReLU -> 64 -> ReLU -> 10`（共 `109,386` 参数）与推理接口 |
| **3. 评估与原子存档工具** | `evaluate_pytorch_model`、`save_pt_atomic`、`build_model_state_dict_cpu` | 计算无偏 Loss/准确率，并以“写临时文件再替换”与 CPU 深拷贝保障存档安全 |
| **4. 训练与评估闭环**     | `train_mnist_pytorch`                                        | 驱动设备初始化、`DataLoader` 组批、单步五步优化、双轨保存与最终测试集评估 |
| **5. 脚本入口**           | `if __name__ == "__main__":`                                 | 准备数据目录并按默认超参数启动 10 轮训练                     |

#### 各模块功能详解

**1. MNIST 数据加载与预处理模块**

* **`_has_local_mnist(data_dir)`**：检测 `data_dir/MNIST/raw/` 下是否已具备四个官方 IDX 文件（支持 `.gz` 或解压形态），或 `data_dir/MNIST/processed/` 下是否已有 `training.pt` 与 `test.pt` 缓存，从而决定 `download` 开关。
* **`load_mnist_pytorch(data_dir, val_size, normalize_stats)`**：
* 本地已有数据时以 `download=False` 离线读取，否则自动回退为 `download=True` 通过 `torchvision.datasets.MNIST` 获取数据。
* 将 `28×28` 灰度图展平为 `[N, 784]` 的 `float32` 张量并缩放到 `[0, 1]`，标签转为 `[N, 1]` 维度的 `int64` 整数（`0~9`）。
* 从 `60,000` 条官方训练集中按固定边界划出后 `val_size`（默认 `10,000`）作为验证集，`10,000` 条官方测试集单独保留。
* 仅用训练集（`x_train`）计算 `mean` 与 `std`（含 `std > 1e-8` 除零保护），再统一应用到训练集、验证集与测试集，避免统计量泄漏，并返回 `stats` 字典供后续评估与续训复用。

**2. 模型定义模块（`PyTorchMNISTMLP`）**

* **网络结构与参数规模**：继承 `nn.Module`，定义 `fc1(784, 128) -> relu1() -> fc2(128, 64) -> relu2() -> fc3(64, 10)`，总参数量为 `109,386`（`100,480 + 8,256 + 650`），输出未归一化的 `[B, 10]` Logits（不提前接 Softmax）。

  ![pytorch-mlp](./images/pytorch-mlp.svg)

* **`reset_parameters(seed)`**：使用独立 `torch.Generator` 按各层 `fan_in` 执行 He 正态初始化并将偏置置零，对齐纯 NumPy 版本的初始化设定。

* **`count_params()`**：逐层统计 `Linear 1`、`Linear 2`、`Linear 3` 与 `Total` 参数数量，便于核对网络规格。

* **`forward(x)` 与 `predict(x, device)`**：forward` 负责前向张量流转；`predict` 使用 `@torch.no_grad()` 自动切 `eval()` 模式、对齐设备并返回 `[N,]` 预测类别索引。

**3. 评估与原子存档工具模块**

* **`evaluate_pytorch_model(model, loader, criterion, device)`**：使用 `@torch.no_grad()` 与 `model.eval()` 遍历验证集或测试集，按样本数加权累计平均交叉熵 Loss 与整体准确率，避免按 Batch 简单平均带来的误差。
* **`save_pt_atomic(filepath, payload)`**：先写入同目录临时文件 `.{filepath.name}.tmp`，再调用 `.replace(filepath)` 原子替换目标文件，防止训练中断或写盘异常导致检查点损坏。
* **`build_model_state_dict_cpu(model)`**：将 `model.state_dict()` 各张量 `.detach().cpu().clone()`，既统一转为独立 CPU 副本，又避免后续训练原地修改张量污染已有快照。

**4. 训练与评估闭环模块（`train_mnist_pytorch`）**

* **运行时与数据流准备**：设置随机种子与 `device`（优先 `cuda`，按需开启 `pin_memory`），用 `TensorDataset` + `DataLoader` 包装训练/验证/测试集（训练集 `shuffle=True` 并绑定独立 `Generator`，验证/测试集 `shuffle=False`）。
* **优化器与双轨存档初始化**：装配 `nn.CrossEntropyLoss()` 与 `torch.optim.SGD(model.parameters(), lr=lr)`，准备 `best_model.pt` 与 `last_checkpoint.pt` 路径及 `best_val_loss`、`best_val_acc`、`best_epoch`、`global_step` 追踪变量。
* **训练循环与“五步闭环”**：每轮 `model.train()` 下逐 Batch 搬运数据并执行 `optimizer.zero_grad(set_to_none=True)` → `model(bx)` → `criterion(logits, by)` → `loss.backward()` → `optimizer.step()`，同时累计训练 Loss、准确率与 `global_step`。
* **轮末验证与双轨落盘**：每轮结束后评估验证集；若 `val_loss < best_val_loss` 则更新最佳记录并原子保存 `best_model.pt`（含 `model_state_dict`、`stats` 与验证指标），同时每轮均原子保存 `last_checkpoint.pt`（额外附带 `optimizer_state_dict`、`epoch`、`global_step`、`seed` 等续训状态）。
* **最终测试集评估**：全部 `epochs`（默认 `10`）结束后，在测试集上做一次汇总评估并打印最佳存档摘要。

**5. 脚本入口模块**

* 在 `if __name__ == "__main__":` 中确保 `./data` 目录存在，并调用 `train_mnist_pytorch(...)` 以默认配置（`epochs=10`、`batch_size=128`、`lr=0.1`、`val_size=10_000`、`normalize_stats=True`、`seed=42`）启动训练。

#### 运行训练脚本

若要运行脚本在激活的 `pytorch-mnist` 环境中直接运行即可：

```bash
conda activate pytorch-mnist
cd ~/PyTorch_NN_Basics

# 前台运行训练
python train_mnist_pytorch.py

# 若希望后台运行并保存训练日志（适合较长时间观察）
mkdir -p logs
nohup python -u train_mnist_pytorch.py > logs/train_pytorch.log 2>&1 &
tail -f logs/train_pytorch.log
```

一次训练的示例结果如下：

```
运行设备: cuda | 参数统计: {'Linear 1': 100480, 'Linear 2': 8256, 'Linear 3': 650, 'Total': 109386}
样本划分 -> Train: 50000 | Val: 10000 | Test: 10000 | 训练集统计量 mean=0.1310, std=0.3085
Epoch [ 1/10] | Train Loss: 0.3189, Acc: 90.25% | Val Loss: 0.1737, Acc: 95.17% * [Saved best_model.pt]
Epoch [ 2/10] | Train Loss: 0.1378, Acc: 95.91% | Val Loss: 0.1833, Acc: 94.66%
Epoch [ 3/10] | Train Loss: 0.0984, Acc: 96.99% | Val Loss: 0.1065, Acc: 96.88% * [Saved best_model.pt]
Epoch [ 4/10] | Train Loss: 0.0746, Acc: 97.83% | Val Loss: 0.1040, Acc: 97.01% * [Saved best_model.pt]
Epoch [ 5/10] | Train Loss: 0.0594, Acc: 98.19% | Val Loss: 0.0985, Acc: 96.98% * [Saved best_model.pt]
Epoch [ 6/10] | Train Loss: 0.0487, Acc: 98.55% | Val Loss: 0.0916, Acc: 97.29% * [Saved best_model.pt]
Epoch [ 7/10] | Train Loss: 0.0395, Acc: 98.86% | Val Loss: 0.0877, Acc: 97.35% * [Saved best_model.pt]
Epoch [ 8/10] | Train Loss: 0.0314, Acc: 99.14% | Val Loss: 0.0876, Acc: 97.53% * [Saved best_model.pt]
Epoch [ 9/10] | Train Loss: 0.0258, Acc: 99.32% | Val Loss: 0.0922, Acc: 97.45%
Epoch [10/10] | Train Loss: 0.0211, Acc: 99.50% | Val Loss: 0.0911, Acc: 97.60%
------------------------------------------------------------------------
测试集评估（Test Set）-> Loss: 0.0799 | Acc: 97.46%
存档完成 -> Best Epoch: 8 (Val Loss: 0.0876, Val Acc: 97.53%) | 最佳权重: checkpoints_pytorch/best_model.pt | 最近检查点: checkpoints_pytorch/last_checkpoint.pt
```

PyTorch 训练启动后，重点盯住**数据与设备状态、指标收敛与泛化趋势、显存与算力水位、以及 Checkpoint 落盘与磁盘空间**。

上面这组 `cuda` 训练结果看起来，整体运行非常健康：

* **收敛与泛化正常**：`Train Loss` 从 `0.3189` 稳步降到 `0.0211`（`Train Acc` 达 `99.50%`），`Val Loss` 整体下行并在第 8 轮触及最低 `0.0876`（`Val Acc` 为 `97.53%`），最终测试集 `Acc` 为 `97.46%`、`Loss` 为 `0.0799`，没有出现发散、NaN 或严重过拟合。


* **最佳模型与末轮表现略有差异**：第 8 轮保存了 `best_model.pt`（`Val Loss: 0.0876`），第 10 轮 `Val Acc` 略升至 `97.60%` 但 `Val Loss` 为 `0.0911`，这正是“按验证集 Loss 择优保存 `best_model.pt`、每轮保存 `last_checkpoint.pt`”双轨策略的典型体现。

**训练启动后重点注意事项**主要有如下几点：

* **指标与泛化监控**

  * 结合 `Train Loss` 与 `Val Loss` 判断拟合状态：两者同步下降说明正常学习；若 `Train Loss` 持续走低而 `Val Loss` 连续回升，说明出现过拟合苗头。
  
  
    * 单个 Batch 的 Loss 会波动，重点看每个 Epoch 汇总后的平均值，并严格区分训练集指标与验证集/测试集指标。
  
  
    * 评估准确率（Accuracy）等指标时按全量样本汇总计算，切忌直接把各 Batch 的指标简单求平均。
  
* **GPU 显存与算力利用率**


    * 留意显存占用是否平稳、有无逼近上限或触发 `OutOfMemoryError`（OOM）的迹象。


    * 若 GPU 利用率偏低或单步耗时忽快忽慢，往往与数据读取/搬运、Batch 切分或宿主机 I/O 有关。


* **日志留存与实验可复现**

  * 保留每次运行的超参数（如学习率、Batch Size、Epoch 数）、随机种子、数据划分与归一化统计量（如你的 `mean=0.1310, std=0.3085`），方便后续做单变量对比。

* **Checkpoint 与磁盘空间治理**


    * 确认 `best_model.pt` 与 `last_checkpoint.pt` 均正常生成且未被中断写坏，同时注意控制 Checkpoint 数量，避免多轮实验占满磁盘。


    * 训练完成后，建议在独立进程中加载 `best_model.pt` 切 `eval()` 模式做一次推理验收。



#### 同NumPy实现的区别

**1. 模型定义：`__init__` 里的手工簿记 → 声明式搭积木**

NumPy 版要自己创建并管理 6 个 ndarray、写 He 初始化公式、前向里手工索引。PyTorch 版：

```python
self.fc1 = nn.Linear(784, 128)
self.relu1 = nn.ReLU()
```

存储、形状、参数登记一次完成，`forward` 只剩三行组合逻辑。`count_params` 也从手写 `W.size + b.size` 变成 `sum(p.numel() for p in ...)`。值得注意的是它**保留了 `reset_parameters` 手写 He 初始化**——为了和 NumPy 版严格对齐，实际上用默认初始化即可，这属于有意控制变量。

**2. 损失函数：手写数值稳定 softmax+交叉熵 → 一行 `nn.CrossEntropyLoss()`**

NumPy 版的 `softmax_cross_entropy` 有 13 行：max 平移、exp、归一化、clip 防 log(0)、softmax 梯度推导（`probs - onehot`）。PyTorch 版一行声明，融合实现数值稳定，且梯度也无需你推导——它作为 autograd 图的一个节点参与反向。

**3. 反向传播：手推链式法则 → `loss.backward()`**

这是差异最悬殊的部分。NumPy 的 `backward_and_step` 有 20 多行：逐层转置矩阵乘、ReLU 掩码 `(z > 0)`、每层的 dW/db 累加。PyTorch 版这个函数**整个消失了**，训练循环里是标准的四步：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(bx)
loss = criterion(logits, by)
loss.backward()
optimizer.step()
```

梯度自动流入每个参数的 `.grad`，转置方向、链式次序、批归一化（loss 默认 mean）全部内化。`self.cache` 那种手工缓存中间激活的簿记结构也随之消失。

**4. 优化器：内嵌 SGD 更新 → `torch.optim.SGD`**

NumPy 版把更新规则硬编码在反向函数尾部（`W3 -= lr * dW3` × 6 行）；PyTorch 版一行声明，且 `optimizer.state_dict()` 让优化器状态可以随 checkpoint 一起保存——NumPy 版只有参数，SGD 恰好无状态所以看不出差别，换 Adam 就会立刻暴露这个差距。

**5. 数据管线：`iter_batches` 生成器 → `DataLoader`**

NumPy 版手写了 shuffle 生成器（`gen.permutation`）和切片循环；PyTorch 版用 `TensorDataset` + `DataLoader` 声明式完成 shuffle（带独立 seed 的 generator）、batch、并预留了 `pin_memory` / `non_blocking` 的 GPU 传输加速通道。

**6. 评估与推理：无防护 → `model.eval()` + `@torch.no_grad()`**

NumPy 版评估时照常算梯度（白算，且污染不了什么因为根本没有图）；PyTorch 版用 `model.eval()` 切换模式、`@torch.no_grad()` 切断图构建——这是结构性支持，前面第七页对照表里“评估/推理”那行的 △ 含义正在于此。

**7. 设备：CPU 钉死 → 一行上 GPU**

`device = torch.device("cuda" if available else "cpu")` + `model.to(device)` + `bx.to(device)`，同一份代码自动获得 GPU 加速。NumPy 版没有这个概念。

**8. 存档：手工打包字典 → `state_dict`**

NumPy 版要逐个 `model.W1.copy()` 组装 payload；PyTorch 版 `model.state_dict()` 一条命令导出全部参数（`detach().cpu().clone()` 替代显式 copy 防引用污染），且 key 命名规范（`fc1.weight`），与模型结构解耦。

**9. 一个反向观察：什么没有被简化？**

这两份代码对照也能清楚看到 PyTorch 的边界——正好印证前面的讨论：**训练循环骨架（epochs/batches、指标累计、best/last 双轨逻辑）一行没少**，仍是手写。数据加载函数也只是换了 API，流程复杂度相当。再往上消灭这部分，才是 Lightning/HF Trainer 的地盘。



### 独立推理评估

前面的模型训练并保存完成后，可以对其进行推理和评估。相关代码保存于独立的 PyTorch 推理与评估脚本（`eval_best_model_pytorch.py`）中，可用于在新的 Python 进程中加载前面训练生成的 `checkpoints_pytorch/best_model.pt`，完成权重校验、固定样本预测与测试集独立评估。

该脚本会从 `best_model.pt` 中读取 `model_state_dict` 与训练时保存的预处理统计量 `stats`（`mean`、`std`），切换 `model.eval()` 并在 `torch.no_grad()` 下执行前向推理。

```bash
python eval_best_model_pytorch.py
```

**验收核对点**

* **严格复用训练统计量**：输入张量先缩放到 `[0, 1]`，再用 `best_model.pt` 中保存的 `mean` 与 `std` 做标准化，保证与训练预处理口径一致。
* **评估模式与无梯度上下文**：加载后显式调用 `model.eval()` 并在 `@torch.no_grad()` 下执行推理，避免建立反向传播计算图与冗余显存占用。
* **指标对比**：核对独立进程输出的 `Test Loss` 与 `Test Acc` 是否与训练结束时的测试集评估结果一致。

一次评估的结果如下：

```
 python eval_best_model_pytorch.py 
[1/3 权重加载校验通过] 设备=cuda | 文件=./checkpoints_pytorch/best_model.pt | 存档 Epoch=8 (Val Loss=0.0876, Val Acc=97.53%) | 统计量 mean=0.1310, std=0.3085
[2/3 固定样本推理] 前 16 条 Acc=100.00% | 预测=[7, 2, 1, 0, 4, 1, 4, 9, 5, 9] | 真实=[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    前 3 条最高置信度: #0(pred=7, conf=99.9%), #1(pred=2, conf=99.9%), #2(pred=1, conf=98.3%)
[3/3 独立测试集评估] 样本数=10000 | Test Loss=0.0833 | Test Acc=97.47%
```

这次在全新 Python 进程中跑完 `python eval_best_model_pytorch.py` 的结果非常扎实，说明之前训练保存的 `./checkpoints_pytorch/best_model.pt` **完整可用、权重未损坏、预处理与推理链路一致，且泛化表现稳健**。下面按四个维度解读这次评估输出：

**1. 权重加载与状态完整性（`[1/3]`）**

* **加载校验通过**：`best_model.pt` 成功载入 `cuda`，对应训练阶段选出的最佳轮次 **Epoch 8**（存档记录的 `Val Loss=0.0876`、`Val Acc=97.53%`）。


* **预处理统计量一致**：正确恢复了训练时基于训练集计算并保存的 `mean=0.1310`、`std=0.3085`，确保测试集输入经过完全相同的标准化缩放，避免推理口径偏移。

**2. 固定样本抽检表现（`[2/3]`）**

* **前 16 条全对（`100.00%`）**：前 10 条预测 `[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]` 与真实标签完全吻合。
* **置信度合理**：前 3 条预测置信度分别为 `99.9%`、`99.9%`、`98.3%`，说明模型对书写规范、特征清晰的样例具备明确判别力。

**3. 全量测试集评估与指标对比（`[3/3]`）**

* **测试集表现**：在封存的 `10,000` 条独立测试集上取得 **`Test Loss=0.0833`**、**`Test Acc=97.47%`**。
* **与训练末段结果交叉印证**：
* 之前训练结束时报告的测试集结果为 `Loss: 0.0799 | Acc: 97.46%`；本次加载 `best_model.pt` 独立评估得到 `Test Loss: 0.0833 | Test Acc: 97.47%`，两者准确率基本持平（约 `97.5%` 水准），说明“第 8 轮按验证集 Loss 择优保存的 `best_model.pt`”在未见测试集上具备稳定泛化能力，没有出现严重的末轮过拟合退化。


* 这次 `Test Loss`（`0.0833`）甚至略低于验证集最佳 Loss（`0.0876`），属于同分布抽样下的正常波动范围，侧面印证数据划分与归一化没有明显泄漏或偏差。



### 误分类与混淆分析

独立的 **PyTorch 误分类与混淆矩阵分析脚本**保存于`error_analysis_pytorch.py`中，它会直接加载前面训练得到的 `./checkpoints_pytorch/best_model.pt`，在独立推理模式下对 `10,000` 条官方 MNIST 测试集做全面统计：输出整体准确率/损失、10 x 10 混淆矩阵、每类召回率与精确率、Top 易混淆数字对，以及典型误分类样本的 Top-2 预测概率与置信度分桶分析。

```bash
python error_analysis_pytorch.py
```

**分析时重点看什么**

* **对角线 vs 非对角线**：主对角线看各类召回率（Recall），非对角线看哪些数字对（如 `4 -> 9`、`9 -> 4`、`5 -> 3`、`7 -> 2/9`）出现频次最高，判断是单向偏误还是双向混淆。
* **误分类置信度分桶**：如果“低置信度（`<50%`）”或“Top-2 概率接近”占比较高，说明模型在模糊边界上犹豫；如果“高置信度（`>=80%`）”误判偏多，则往往对应笔画变形、连笔或书写风格差异较大的样本。

一次混淆分析的运行结果如下：

```
==============================================================================
[1/4 测试集全局摘要]
设备=cuda | 存档 Epoch=8 | 统计量 mean=0.1310, std=0.3085
样本总数=10000 | 正确=9747 | 误分类=253 (2.53%) | Test Loss=0.0833 | Test Acc=97.47%

[2/4 测试集 10x10 混淆矩阵（行=真实 True，列=预测 Pred）]
T\P    0    1    2    3    4    5    6    7    8    9 |  Recall
 0   973    1    1    0    1    1    1    1    1    0 | 99.29%
 1     1 1121    5    1    0    1    2    1    3    0 | 98.77%
 2    10    0 1002    5    3    0    0    6    6    0 | 97.09%
 3     0    0    4  994    0    3    0    3    5    1 | 98.42%
 4     3    0    3    1  960    0    3    4    1    7 | 97.76%
 5     8    0    1    9    1  857    7    2    5    2 | 96.08%
 6     7    2    0    1    7    4  932    0    5    0 | 97.29%
 7     0    3    5    2    1    0    0 1010    2    5 | 98.25%
 8     5    0    3    9    3    4    4    1  943    2 | 96.82%
 9     5    4    0    7   15    7    0   10    6  955 | 94.65%
各类精确率 Precision -> 0:96.1% | 1:99.1% | 2:97.9% | 3:96.6% | 4:96.9% | 5:97.7% | 6:98.2% | 7:97.3% | 8:96.5% | 9:98.3%

[3/4 Top 8 易混淆数字对（真实 True -> 预测 Pred）]
  #1 真实 9 -> 预测 4 : 15 条（占全部误分类  5.9%）
  #2 真实 9 -> 预测 7 : 10 条（占全部误分类  4.0%）
  #3 真实 2 -> 预测 0 : 10 条（占全部误分类  4.0%）
  #4 真实 8 -> 预测 3 :  9 条（占全部误分类  3.6%）
  #5 真实 5 -> 预测 3 :  9 条（占全部误分类  3.6%）
  #6 真实 5 -> 预测 0 :  8 条（占全部误分类  3.2%）
  #7 真实 9 -> 预测 5 :  7 条（占全部误分类  2.8%）
  #8 真实 9 -> 预测 3 :  7 条（占全部误分类  2.8%）

[4/4 误分类置信度分桶与典型样本抽检]
  误分类预测置信度分布 -> 高置信度(>=80%): 103 条 | 中等置信度(50%~80%): 124 条 | 低置信度(<50%): 26 条
  前 10 条误分类样本明细:
    样本 # 151 | 真实: 9 (真值概率 0.2%) -> 预测: 8 | Top-2: 类别8(98.8%), 类别5(0.9%)
    样本 # 241 | 真实: 9 (真值概率 36.6%) -> 预测: 8 | Top-2: 类别8(58.7%), 类别9(36.6%)
    样本 # 247 | 真实: 4 (真值概率 2.5%) -> 预测: 6 | Top-2: 类别6(67.1%), 类别2(30.0%)
    样本 # 259 | 真实: 6 (真值概率 0.6%) -> 预测: 0 | Top-2: 类别0(99.3%), 类别6(0.6%)
    样本 # 321 | 真实: 2 (真值概率 19.3%) -> 预测: 7 | Top-2: 类别7(78.5%), 类别2(19.3%)
    样本 # 445 | 真实: 6 (真值概率 0.1%) -> 预测: 0 | Top-2: 类别0(99.8%), 类别6(0.1%)
    样本 # 448 | 真实: 9 (真值概率 12.8%) -> 预测: 8 | Top-2: 类别8(49.3%), 类别3(37.8%)
    样本 # 449 | 真实: 3 (真值概率 49.5%) -> 预测: 5 | Top-2: 类别5(50.5%), 类别3(49.5%)
    样本 # 495 | 真实: 8 (真值概率 6.0%) -> 预测: 2 | Top-2: 类别2(55.9%), 类别0(37.8%)
    样本 # 582 | 真实: 8 (真值概率 1.3%) -> 预测: 2 | Top-2: 类别2(96.7%), 类别1(1.9%)
==============================================================================
```

#### 混淆与误分类结果深度分析

这次 PyTorch 版 `784 -> 128 -> 64 -> 10` MLP 在 `10,000` 条封存测试集上共命中 **`9,747` 条**、误分类 **`253` 条**（`Test Acc = 97.47%`，`Test Loss = 0.0833`）。从混淆矩阵和置信度分桶来看，有四个典型特征：

**主对角线高度集中，验证标签与评估链路完全健康**

* 0~9 十个类别的召回率（Recall）均在 `94.6% ~ 99.3%` 之间，精确率（Precision）均在 `96.1% ~ 99.1%` 之间。
* 其中结构最简单、笔画区分度最高的 **数字 `0`（Recall `99.29%`）** 与 **数字 `1`（Recall `98.77%`、Precision `99.1%`）** 表现最稳，没有出现任何整行或整列的标签错位现象。

**数字 `9` 是最主要的召回短板，且呈明显单向扩散**


* 数字 `9` 的召回率在十类中最低（`94.65%`，共漏判 `54` 条），但它的精确率高达 `98.3%`。这意味着模型**很少把别的数字误认成 `9`（例如仅 7 条 `4 -> 9`），却较容易把手写的 `9` 看成其他数字**。
* 仅 Top 8 易混淆对中，真实值为 `9` 就占了 4 席：

  * `9 -> 4`（`15` 条，占全部分类错误的 `5.9%`）：顶部圆环未封口或折角偏平；
  * `9 -> 7`（`10` 条，占 `4.0%`）：上部圆圈较小、竖撇较斜；
  * `9 -> 5`（`7` 条）与 `9 -> 3`（`7` 条）：底部或中部弧线弯曲变形。


**拓扑环路与弧线相近引起的局部混淆**


* **半环与开口弧线混淆**：`8 -> 3`（`9` 条）、`5 -> 3`（`9` 条），当 `8` 的左侧闭合较弱或 `5` 的顶部横笔连写时，全连接层容易将其归入 `3`。
* **闭合轮廓混淆**：`2 -> 0`（`10` 条）、`5 -> 0`（`8` 条），常见于圆润连笔、底部横折收尾回勾的写法。

**置信度分层与典型错误样本诊断**


* **边界犹豫型（占 `59.3%`）**：中等置信度（`50%~80%`）`124` 条 + 低置信度（`<50%`）`26` 条，共 `150` 条。例如样本 `#449`（真实 `3` 概率 `49.5%` vs 预测 `5` 概率 `50.5%`）、样本 `#241`（真实 `9` 概率 `36.6%` vs 预测 `8` 概率 `58.7%`），属于两类形态的骑墙地带。
* **高置信度误判型（`>=80%`，共 `103` 条）**：如样本 `#259`、`#445`（真实 `6` 被以 `99.3%` / `99.8%` 判为 `0`，多因 `6` 的上挑竖柄过短、整体呈闭合椭圆）和样本 `#151`（真实 `9` 被以 `98.8%` 判为 `8`）。这类样本即便在展平全连接网络中也很难靠微调学习率消除，引入保留 2D 空间局部特征的卷积层（CNN）或轻量数据增强（轻微旋转/平移）会更有针对性。

#### 对应测试集混淆矩阵 SVG 矢量图

![confusion-matrix](./images/confusion-matrix.svg)





### 基于Checkpoint续训

完整的 PyTorch 断点续训脚本保存于`resume_train_pytorch.py`文件中，可用于从前面训练生成的 `./checkpoints_pytorch/last_checkpoint.pt` 恢复 **模型权重（`model_state_dict`）** 与 **优化器状态（`optimizer_state_dict`）**，顺接之前的 `epoch` 与 `global_step` 继续训练，并支持原子保存新的检查点与更新最优模型。脚本的关键点有如下两项：

* **严格状态衔接**：读取 `last_checkpoint.pt` 中的 `model_state_dict`、`optimizer_state_dict`、`epoch`、`global_step`、`best_val_loss`、`best_val_acc` 与 `stats`（`mean`、`std`），从 `start_epoch = saved_epoch + 1` 开始继续训练（例如之前跑完 10 轮，续训第一轮为 `Epoch 11`）。
* **参数更新与存档保护**：默认将总目标轮次 `target_epochs` 设为 `12`（即在原 10 轮基础上追加 2 轮），续训学习率建议设为较小的 `0.02` 便于精细收敛；同时默认另存为 `resumed_checkpoint.pt`（并可按需同步更新 `best_model.pt` / `last_checkpoint.pt`），避免覆盖原始 `last_checkpoint.pt`。

运行如下命令即可进行续训。

```bash
python resume_train_pytorch.py
```

运行后重点核对三点即可：**Epoch 从 `11` 顺接到 `12`、`global_step` 从 `3910` 继续累加到 `4692`，以及 **`fc3.weight` 最大变化大于 `0**` 且 `resumed_checkpoint.pt` 正常落盘。下面是一次续训后结果：

```
[断点续训启动] 设备=cuda | 来源=checkpoints_pytorch/last_checkpoint.pt | 已完成 Epoch 10 (Global Step 3910) -> 从 Epoch 11 训至 Epoch 12 (lr=0.02)
预处理统计量 mean=0.1310, std=0.3085
Epoch [11/12] | Train Loss: 0.0129, Acc: 99.81% | Val Loss: 0.0830, Acc: 97.77% | Step: 4301 * [Updated best_model.pt]
Epoch [12/12] | Train Loss: 0.0115, Acc: 99.85% | Val Loss: 0.0834, Acc: 97.82% | Step: 4692
------------------------------------------------------------------------------
[续训完成校验] fc3.weight 最大变化=1.27e-02 | 续训后 Test Loss=0.0743 | Test Acc=97.77%
[已保存续训快照] ./checkpoints_pytorch/resumed_checkpoint.pt (epoch=12, global_step=4692)
```

这次从 `checkpoints_pytorch/last_checkpoint.pt`（已完成 10 轮、`Global Step 3910`）恢复模型权重与优化器状态，以 `lr=0.02` 续训 2 轮（`Epoch 11 -> 12`）的结果非常正向：**训练更充分、验证集与测试集表现均有进一步提升，且恢复与参数更新校验完全通过**。

若后续想把 `target_epochs` 调到更大（比如 `15` 或 `20`）再接着从 `resumed_checkpoint.pt` 跑，只需把 `ckpt_path` 指向 `resumed_checkpoint.pt` 即可。

#### 关键指标变化对照（续训前 vs 续训后）

| **观察项**               | **初始 10 轮（lr=0.1）**                                     | **续训 Epoch 11（lr=0.02）**                                 | **续训 Epoch 12（lr=0.02）**                                 | **变化与评价**                                               |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **进度（Epoch / Step）** | `Epoch 10` / `Step 3910`                                     | `Epoch 11` / `Step 4301`                                     | `Epoch 12` / `Step 4692`                                     | 顺接 `3910` 步推进 `+782` 步（每轮 `391` 步），进度连续无重置 |
| **训练集指标**           | `Train Loss: 0.0211`  `Train Acc: 99.50%`                    | `Train Loss: 0.0129`  `Train Acc: 99.81%`                    | `Train Loss: 0.0115`  `Train Acc: 99.85%`                    | 训练集 Loss 进一步下降，准确率爬升至 `99.85%`                |
| **验证集指标**           | `Val Loss: 0.0911`  `Val Acc: 97.60%`  *(最佳在 Epoch 8: Loss 0.0876 / Acc 97.53%)* | `Val Loss: 0.0830`  `Val Acc: 97.77%`  *（刷新最佳验证损失并更新 `best_model.pt`）* | `Val Loss: 0.0834`  `Val Acc: 97.82%`  *（验证准确率再创高）* | `Val Loss` 从 `0.0911` 降至 `0.0830~0.0834`，`Val Acc` 提升至 `97.82%` |
| **测试集指标**           | `Test Loss: 0.0799`  `Test Acc: 97.46%`                      | —                                                            | `Test Loss: 0.0743`  `Test Acc: 97.77%`                      | 测试准确率提升 **+0.31 个百分点**，测试 Loss 下降 **0.0056** |

#### 结果深度解读

1. **小学习率精细微调发挥了作用** 初始 10 轮使用 `lr=0.1` 时，模型在第 8 轮达到 `Val Loss=0.0876` 后，第 9～10 轮步子略偏大，验证集 Loss 略有抬升（`0.0922`、`0.0911`）。续训时把学习率降到 `0.02`，相当于在接近收敛谷底时缩小步长做精细调整，第 11 轮 immediately 将 `Val Loss` 压低到 `0.0830` 并触发更新 `best_model.pt`。
2. **泛化同步受益，未出现过拟合恶化** 很多模型在训练准确率逼近 `99.8%+` 时会出现“训练集继续变好、验证/测试集变差”的过拟合；但这次续训后，`Val Acc` 升至 `97.82%`、`Test Acc` 也同步从 `97.46%` 升至 `97.77%`（`Test Loss` 降至 `0.0743`），说明这两轮微调把部分原本处于决策边界附近的样本拉到了正确一侧。
3. **权重更新与存档状态校验健康** `fc3.weight 最大变化=1.27e-02` 明确证实模型参数与优化器状态恢复后确实执行了有效梯度更新；最终快照已安全落盘至 `./checkpoints_pytorch/resumed_checkpoint.pt`（`epoch=12, global_step=4692`），既保留了原始 `last_checkpoint.pt` 锚点，又为后续继续续训留好了新起点。



#### 续训结果评估

可以直接复用前面的独立评估脚本 `eval_best_model_pytorch.py`，因为前一节的续训脚本（`resume_train_pytorch.py`）已经在第 11 轮验证损失改善（`Val Loss: 0.0830`）时，用原子写盘自动刷新了 `./checkpoints_pytorch/best_model.pt`。因此，直接在终端运行下面这条命令，即可在全新 Python 进程中加载更新后的 `best_model.pt` 完成复核：

```
python eval_best_model_pytorch.py
```

运行后把新的输出与续训前的评估结果对照一下即可：

| **对比项**                     | **续训前（原 Epoch 8 快照）**              | **续训后预期（更新后的 Epoch 11 快照）**                     |
| ------------------------------ | ------------------------------------------ | ------------------------------------------------------------ |
| **存档轮次（`Epoch`）**        | `8`（`Val Loss=0.0876`, `Val Acc=97.53%`） | **`11`**（`Val Loss=0.0830`, `Val Acc=97.77%`）              |
| **预处理统计量**               | `mean=0.1310, std=0.3085`                  | `mean=0.1310, std=0.3085`（保持一致）                        |
| **测试集准确率（`Test Acc`）** | `97.47%`（`Test Loss=0.0833`）             | 预计提升至约 **`97.7%+`**（`Test Loss` 降至约 **`0.074`** 左右） |

一次续训的评估结果如下：

```
[1/3 权重加载校验通过] 设备=cuda | 文件=./checkpoints_pytorch/best_model.pt | 存档 Epoch=11 (Val Loss=0.0830, Val Acc=97.77%) | 统计量 mean=0.1310, std=0.3085
[2/3 固定样本推理] 前 16 条 Acc=100.00% | 预测=[7, 2, 1, 0, 4, 1, 4, 9, 5, 9] | 真实=[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
    前 3 条最高置信度: #0(pred=7, conf=100.0%), #1(pred=2, conf=100.0%), #2(pred=1, conf=99.7%)
[3/3 独立测试集评估] 样本数=10000 | Test Loss=0.0729 | Test Acc=97.82%
```

这次在全新进程中加载续训更新后的 `./checkpoints_pytorch/best_model.pt`（对应 **Epoch 11**）进行独立评估，结果非常扎实：**验证集最优快照的提升成功传递到了独立测试集，整体泛化性能进一步变好**。

**关键指标对比**（续训前 vs 续训后）

| **评估维度**                 | **续训前（原 Epoch 8 快照）**                            | **续训后（更新后的 Epoch 11 快照）**                         | **变化与评价**                                               |
| ---------------------------- | -------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **存档轮次与验证指标**       | `Epoch 8`  `Val Loss = 0.0876` / `Val Acc = 97.53%`      | **`Epoch 11`**  `Val Loss = 0.0830` / `Val Acc = 97.77%`     | 验证 Loss 降低 `0.0046`，验证准确率提升 **+0.24 个百分点**   |
| **预处理统计量**             | `mean = 0.1310`, `std = 0.3085`                          | `mean = 0.1310`, `std = 0.3085`                              | 保持严格一致，推理预处理无偏差                               |
| **固定样本抽检（前 16 条）** | `100.00%`（前 3 条最高置信度 `99.9%`、`99.9%`、`98.3%`） | **`100.00%`**（前 3 条最高置信度 **`100.0%`**、**`100.0%`**、**`99.7%`**） | 预测结果完全一致，且高置信度样本的概率分布更集中、更果断     |
| **全量测试集（10,000 条）**  | `Test Loss = 0.0833` / `Test Acc = 97.47%`               | **`Test Loss = 0.0729`** / **`Test Acc = 97.82%`**           | 测试 Loss 下降 **0.0104**，测试准确率提升 **+0.35 个百分点**（约多答对 `35` 道题） |

**核心结论**

- **最佳模型快照已正确更新并生效**：续训阶段第 11 轮刷新了 `best_model.pt`（`Epoch 11`），独立评估脚本准确载入了这一最新最佳权重，而不是误读旧的 Epoch 8 快照或最后一轮未刷新的状态。
- **小学习率续训带来真实泛化增益**：在 `lr=0.02` 精细微调后，`Test Acc` 从 `97.47%` 提升至 `97.82%`，`Test Loss` 从 `0.0833` 降至 `0.0729`；与之前续训结束时（Epoch 12）的测试结果（`Test Loss=0.0743`, `Test Acc=97.77%`）相比，`Epoch 11` 的 `best_model.pt` 在测试集上同样表现更优，印证了“按验证集 Loss 择优保存 `best_model`”的策略有效。
- **模型置信度进一步校准**：固定样本前 3 条的最高预测置信度升至 `100.0%`、`100.0%`、`99.7%`，说明经过低学习率微调后，模型对清晰样本的决策边界更清晰。

目前这个纯全连接 `784 -> 128 -> 64 -> 10` MLP 在 MNIST 测试集上已达到约 `97.8%` 的稳定水平。

### TensorBoard

**TensorBoard** 是深度学习与机器学习训练过程中最常用、轻量且本地化友好的可视化工具之一，通常作为 PyTorch 自带的 `torch.utils.tensorboard.SummaryWriter` 使用，用于把训练与评估期间产生的指标、分布和结构信息写入事件文件，并在本地 Web UI 中实时或事后查看。

####  核心定位与适用场景

* **核心定位**：把零散的终端日志与数值输出变成带统一时间轴（`Step` / `Epoch`）的可视化面板，帮助观察收敛节奏、对比实验、发现过拟合/震荡，以及关联训练效率与资源状态。


* **典型优势**：


  * **本地/离线/内网友好**：只需在本地目录生成事件文件并启动 Web 服务即可查看，不依赖外部云端账号，非常适合单机实验、Linux 远程机器或内网隔离环境。


  * **接入成本低**：几行 `SummaryWriter` 代码即可接入现有训练循环，适合快速建立基线监控与断点续训曲线衔接。



* **局限与补充**：更侧重单次或本地事件目录下的曲线与面板查看；在多团队协作、跨机集中归档或大规模超参数对比场景下，常会搭配 **Weights & Biases（W&B）** 或 **MLflow** 使用，同时结合 `nvidia-smi`、DCGM / Prometheus + Grafana 或 PyTorch Profiler 观测更底层的硬件与算子瓶颈。



####  常见面板与记录内容

| **常用面板 / 接口**                | **常见记录内容**                                             | **工程用途**                                                 |
| ---------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **`SCALARS`（`add_scalar`）**      | `train/loss`、`val/loss`、`val/acc`、学习率 `lr`、吞吐量、显存峰值等 | 观察优化收敛、对比 Train/Val 趋势、核对学习率调度、评估效率与显存水位 |
| **`HISTOGRAMS` / `DISTRIBUTIONS`** | 权重或梯度分布随步数/轮次的变化                              | 辅助观察数值分布是否异常、发散或退化                         |
| **`IMAGES` / `TEXT`**              | 样本或误分类样例、超参数/续训配置快照                        | 结合数值指标做样例抽检与实验配置留痕                         |
| **`GRAPHS`（`add_graph`）**        | 模型计算图结构                                               | 直观核对网络层连接与张量流转方向                             |

#### 基本使用流程

1. **在训练脚本中写入事件日志**：初始化 `SummaryWriter(log_dir=...)`，在训练/验证循环中按步或按轮记录标量等指标，并在结束时调用 `close()`（续训时复用同一日志目录并延续 `global_step` / `epoch`，可让曲线顺接）。

2. **启动 TensorBoard 服务**：在对应环境终端中执行：

   ```
   tensorboard --logdir ./runs --port 6006
   ```

3. **在浏览器查看与对比**：打开 `http://localhost:6006`（远程机器可通过 SSH 端口转发或在可信内网指定 `--host` 访问），在 `SCALARS` 中勾选不同 Run 或平滑度观察趋势。

   ```bash
   tensorboard --logdir ./runs --host 0.0.0.0 --port 6006
   ```

![TensorBoard](./images/TensorBoard.png)

### 后续建议

- **若已满足当前阶段目标**：可以直接用独立评估脚本加载更新后的 `./checkpoints_pytorch/best_model.pt` 做一次最终验收，固定好当前基线结果。
- **若想继续往更高准确率推进**：3 层全连接 MLP 在 MNIST 上通常在 `97.5% ~ 98.3%` 附近趋于饱和；若想迈向 `99%+`，更有效的是引入二维空间结构（如 `Conv2d`）或轻量数据增强，而不是无限制拉长纯全连接层的 Epoch。

