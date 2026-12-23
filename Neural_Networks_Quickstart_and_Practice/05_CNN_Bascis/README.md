# CNN快速入门与实践

本示例中的 CNN 训练脚本已经打通了“从数据预处理、模型定义、训练循环、评估到原子落盘”的最小闭环。它是一套面向 2D 空间网格数据的完整训练、评估与检查点存档闭环。它的核心功能可以概括为以下几个方面：

* **离线/自动加载与无泄漏预处理**：检查本地是否已有 MNIST 原始 IDX 或已处理缓存，缺失时自动下载；保留 `(N, 1, 28, 28)` 四维空间张量（而非拍平为一维向量）并缩放到 `[0, 1]`，按固定边界切分训练集、验证集与测试集，且仅用训练集统计 `mean` 和 `std` 再应用到各集合，避免数据泄漏。
* **二维卷积特征提取与分类建模**：定义 `PyTorchMNISTCNN`，依次通过两段 `Conv2d(3×3, padding=1) + ReLU + MaxPool2d(2)` 将特征图从 `[B, 1, 28, 28]` 逐步下采样为 `[B, 64, 7, 7]`，再经 `Flatten`（`3,136` 维）与两层全连接头（`3136 -> 128 -> ReLU -> 10`）输出未归一化的 `[B, 10]` Logits（共 `421,642` 个参数），并提供 He 正态初始化、参数统计与免 Softmax 的 `predict` 推理方法。
* **规范评估与原子化双轨存档**：在 `model.eval()` 与 `@torch.no_grad()` 下按样本加权汇总交叉熵 Loss 与准确率；通过“临时文件写入 + 原子替换”和 CPU 独立克隆防止写盘中断或后续原地训练污染存档，分别维护最优验证表现的 `best_model.pt` 与可恢复训练进度的 `last_checkpoint.pt`。
* **可复现训练闭环与最终验收**：固定随机种子并自动选择 `cuda` 或 `cpu`，通过独立 `Generator` 控制训练集打乱与 `DataLoader` 组批，执行“梯度清零 → 前向 → 交叉熵 Loss → 反向传播 → 优化器更新”的 Epoch/Batch 循环，并在训练结束后在独立测试集上完成最终评估。



<img src="./images/CNN.jpeg" alt="CNN" style="zoom:40%;" />



## 训练脚本解析

下面对 **PyTorch CNN + MNIST 训练脚本**（`load_mnist_cnn_pytorch`、`PyTorchMNISTCNN`、`evaluate_pytorch_model`、`save_pt_atomic`、`build_model_state_dict_cpu`、`train_mnist_cnn_pytorch`）做一次结构化解析。



### 一、 整体模块划分与职责

脚本按数据、模型、评估与存盘、训练闭环四个相对独立的层次组织：

* **1. 数据加载与预处理（`load_mnist_cnn_pytorch`）**：检测本地缓存或自动下载 MNIST，保留 `[N, 1, 28, 28]` 空间网格，切分训练/验证/测试集并仅用训练集拟合标准化统计量。
* **2. 网络结构定义（`PyTorchMNISTCNN`）**：定义两段“卷积 + ReLU + 最大池化”特征提取器与两层全连接分类头，实现自定义初始化、参数统计、前向计算与推理预测。
* **3. 评估与原子存档工具（`evaluate_pytorch_model`、`save_pt_atomic`、`build_model_state_dict_cpu`）**：在推理模式（`eval()` + `torch.no_grad()`）下计算 Loss 与准确率，并通过“临时文件写入 + 原子替换”和 CPU 独立拷贝保护检查点文件。
* **4. 训练与评估闭环（`train_mnist_cnn_pytorch`）**：串联种子固定、设备选择、`DataLoader` 组批、反向传播与参数更新、最优/最新存档及最终测试集评估。



### 二、 数据流与预处理细节

* **保留 2D 空间结构**：不同于展平为 `(N, 784)` 的 MLP，这里通过 `unsqueeze(1)` 将 `uint8` 图像整理为 `(N, 1, 28, 28)` 的 `float32` 张量并缩放到 `[0, 1]`，保留单通道灰度图的空间邻近关系。
* **防泄漏标准化**：从官方 60,000 条训练样本末尾划出 `val_size`（默认 `10,000`）作为验证集，官方 10,000 条测试集单独保留；`mean` 与 `std` 仅在 `x_train` 上统计，再统一应用到 `x_train`、`x_val`、`x_test`。
* **组批与采样控制**：`train_loader` 使用独立 `torch.Generator` 控制 `shuffle=True` 以保证可复现的随机打乱，`val_loader` 与 `test_loader` 固定 `shuffle=False` 保证评估稳定，并在 CUDA 可用时启用 `pin_memory`。



### 三、 CNN 架构、形状流转与参数账本

模型输入为 `[B, 1, 28, 28]`，依次经过特征金字塔下采样与全连接映射，最终输出未归一化的 `[B, 10]` Logits（不经过 Softmax，直接配合 `nn.CrossEntropyLoss`）：

| 层 / 阶段           | 算子配置                                   | 输入形状          | 输出形状          | 参数量计算                              | 参数量      |
| ------------------- | ------------------------------------------ | ----------------- | ----------------- | --------------------------------------- | ----------- |
| **Conv 1**          | `Conv2d(1, 32, kernel_size=3, padding=1)`  | `[B, 1, 28, 28]`  | `[B, 32, 28, 28]` | $32 \times (1 \times 3 \times 3) + 32$  | `320`       |
| **ReLU 1 + Pool 1** | `ReLU()` → `MaxPool2d(2, stride=2)`        | `[B, 32, 28, 28]` | `[B, 32, 14, 14]` | 激活与池化无参数                        | `0`         |
| **Conv 2**          | `Conv2d(32, 64, kernel_size=3, padding=1)` | `[B, 32, 14, 14]` | `[B, 64, 14, 14]` | $64 \times (32 \times 3 \times 3) + 64$ | `18,496`    |
| **ReLU 2 + Pool 2** | `ReLU()` → `MaxPool2d(2, stride=2)`        | `[B, 64, 14, 14]` | `[B, 64, 7, 7]`   | 激活与池化无参数                        | `0`         |
| **Flatten**         | `Flatten()`                                | `[B, 64, 7, 7]`   | `[B, 3136]`       | $64 \times 7 \times 7 = 3136$           | `0`         |
| **FC 1 + ReLU 3**   | `Linear(3136, 128)` → `ReLU()`             | `[B, 3136]`       | `[B, 128]`        | $3136 \times 128 + 128$                 | `401,536`   |
| **FC 2（输出）**    | `Linear(128, 10)`                          | `[B, 128]`        | `[B, 10]`         | $128 \times 10 + 10$                    | `1,290`     |
| **合计**            | —                                          | `[B, 1, 28, 28]`  | `[B, 10]`         | $320 + 18,496 + 401,536 + 1,290$        | **421,642** |

* **初始化策略**：`reset_parameters` 对 `conv1`（`fan_in = 9`）、`conv2`（`fan_in = 288`）、`fc1`（`fan_in = 3136`）均采用 $\mathcal{N}(0, \sqrt{2 / \text{fan\_in}})$ 的 He 正态初始化，偏置全部置零；`fc2` 权重采用小方差正态初始化 `0.01`，偏置同样置零。
* **参数分布特点**：卷积层仅占 `18,816` 个参数，绝大部分参数（`402,826`，约 `95.5%`）集中在 `3136 -> 128` 的全连接层；同时无论 Batch Size `B` 如何变化，模型参数量始终不变。



### 四、 训练闭环、评估与存档机制

* **标准 PyTorch 训练步骤**：每个 Epoch 切回 `model.train()`，遍历 `train_loader` 后执行 `optimizer.zero_grad(set_to_none=True)` → 前向算 `logits` → `criterion(logits, by)` 求交叉熵 Loss → `loss.backward()` 反向传播 → `optimizer.step()` 更新参数。
* **双检查点与防损坏写入**：
* 每轮在验证集评估后，若当前 `val_loss < best_val_loss`，则把独立拷贝到 CPU 的 `model_state_dict` 连同 `stats`、轮次与验证指标写入 `best_model.pt`。
* 每轮末尾还会更新 `last_checkpoint.pt`，额外保存 `optimizer_state_dict`、`global_step`、`best_epoch` 与 `seed`，便于后续恢复训练。
* `save_pt_atomic` 先写隐藏临时文件 `.xxx.tmp` 再调用 `Path.replace()` 覆盖目标文件，避免中途断电或中断产生半截损坏文件。


* **最终测试集评估**：训练循环结束后，在 `test_loader` 上运行 `evaluate_pytorch_model` 输出最终 Test Loss 与 Test Acc，并汇总最佳验证轮次与两个存档路径。



## CNN训练实践

如果基于本示例中的脚本开展训练实践，相关的关键步骤与注意事项梳理如下。



### 一、 实践的关键步骤

* **1. 环境、数据与空间形状预检**
* 确认运行环境、CUDA/设备可用性与磁盘空间，准备好 `./data` 目录（本地已有 IDX/缓存则离线加载，否则自动下载）。
* 核对输入张量形状为 `[B, 1, 28, 28]`（`float32`）、标签为 `[B,]`（`int64`，`0~9`），确认训练/验证/测试集切分边界与仅基于训练集计算 `mean/std` 的标准化逻辑无误。


* **2. 模型结构、初始化与参数自检**
* 实例化 `PyTorchMNISTCNN(seed=seed)` 并迁移到目标设备（`cuda` 或 `cpu`），核对 `count_params()` 输出（卷积层与全连接分类头参数分布）及前向输出 Logits 形状 `[B, 10]`。
* 在正式长跑前先做小步冒烟观察（如首轮/前几个 Batch 的 Loss 是否为有限值并正常下降）。


* **3. 跑通“训练 + 验证 + 双轨存档”闭环**
* 在外层 `Epoch` 与内层 `Batch` 循环中，训练阶段调用 `model.train()` 并严格执行“梯度清零 → 前向算 Logits → `CrossEntropyLoss` → 反向传播 → 优化器更新”。
* 每轮结束后切 `model.eval()` 并在 `@torch.no_grad()` 下评估验证集 Loss 与准确率；按需更新最优存档 `best_model.pt` 并每轮刷新续训存档 `last_checkpoint.pt`。


* **4. 测试集终验与独立恢复抽检**
* 全部 Epoch 结束后在独立 `test_loader` 上做一次测试集评估，核对最终 Test Loss 与 Test Acc。
* 建议另起新进程加载 `best_model.pt` 与保存的 `stats`（`mean`/`std`）执行推理验证，确认存档可完整恢复且预测结果一致。





### 二、 需要注意的关键事项

* **切勿把 CNN 输入拍平为 784**
  * `PyTorchMNISTCNN` 依赖二维空间邻域特征与池化下采样，输入必须保持 `[B, 1, 28, 28]`；若误传 `[B, 784]`，`Conv2d` 会直接报维度不匹配错误。



* **严格守住数据划分与归一化边界**

  * `mean` 和 `std` 只能从 `x_train` 计算，再复用至 `x_val`、`x_test` 以及后续推理/续训；验证集与测试集保持 `shuffle=False`，避免数据泄漏与评估波动。



* **正确理解指标统计与最优模型选择**


  * Loss 与 Accuracy 应按样本数加权汇总（而非简单对各 Batch 指标求平均）；若出现 Train Loss 持续下降而 Val Loss 回升，说明开始过拟合。


  * `best_model.pt` 按最低 `val_loss` 保存，末轮 Epoch 的准确率或 Loss 未必高于最佳轮次，验收时应明确使用的是哪份权重。



* **设备一致、模式切换与写盘安全**


  * 模型、每个 Batch 的 `bx`/`by` 需放在同一 `device`；评估与推理务必切 `model.eval()` 并关闭梯度（`@torch.no_grad()`）。


  * 存档时通过 CPU 独立克隆防止后续原地训练修改污染快照，通过临时文件原子替换降低中断写盘损坏的风险，并注意控制 Checkpoint 数量以免占满磁盘。



* **单变量对照调优**

  * 调整学习率 `lr`、`batch_size`、`epochs` 或 `seed` 时，建议每次只改一个变量并保留日志记录，便于归因变化来自哪个改动。




## 推理与评估

相关的内容在脚本eval_and_analyze_cnn_pytorch.py中，训练后一次评估与分析的结果如下图所示。

<img src="./images/CNN_eval.jpeg" alt="CNN_eval" style="zoom:35%;" />

