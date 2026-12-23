# 极简NN进阶实践



## 四维扩展实践

这四个脚本把最初的 **脚本 1**（单特征 `x`、单单元、逐样本立即更新、拟合直线 $y = wx + b$）按 **“特征维度 → 宽与输出层 → 批更新机制 → 网络深度”** 串联成一条层进式的演进链路：既让每一步只聚焦一个新维度，又保持了“无外部依赖、手写前向与反向/更新”的极简透明度。



### 一、 演进总览：四个阶段各自迈出了哪一步？

* **第一阶段：特征维度扩展（1D 输入 → 4D 输入，仍为单单元直接输出）**

  * 把单个 `w` 扩成 `w1, w2, w3, w4`，每条样本前向做 4 项加权求和加偏置 `b`，反向按各自特征 `x1..x4` 分流计算梯度并立即更新。

  * **核心收获**：看到输入维度增加时，单步计算只是多出几路特征乘积与对应的参数更新，训练的“单样本立即改参”节拍未变。

    <img src="./images/stage01.jpeg" alt="stage01" style="zoom:30%;" />



* **第二阶段：加宽至 3 个隐藏神经元 + 接入 1 个线性输出层（结构从单层变为双层）**


  * 隐藏层扩展为 3 个带 ReLU 门控的并行神经元（`W1` 为 `4×3`、`b1` 长度 `3`），其输出再经 1 个线性输出单元（权重 `v` 长度 `3`、偏置 `c`）汇总为标量预测 `p`。

  * **核心收获**：首次同时体验“同层加宽”与“增加输出层带来的两层串联”，反向传播也随之从单步求导变成“先算输出层误差，再乘权重与 ReLU 导数门控 `dh1` 回传至 `W1, b1`”。

    <img src="./images/extensions_stage02.jpeg" alt="extensions_stage02" style="zoom:30%;" />



* **第三阶段：更新机制从逐样本扩展为按批次（固定 `batch_size = 2`）**


  * 保持“4 输入 → 3 隐层单元 + 1 输出单元”结构不变，但内层不再每读 1 条样本就立刻改参，而是按每批 2 条样本切片，先累加批内各样本的梯度贡献，批末除以实际批大小 `b_len` 求均值后再统一更新参数。

  * **核心收获**：把“单条样本的瞬时梯度”升级为“批内多样本的平均梯度”，直观建立 `epoch`、`batch` 与 `global_step` 的对应关系（4 条样本每轮 2 个 Step）。

    <img src="./images/extensions_stage03.jpeg" alt="extensions_stage03" style="zoom:30%;" />



* **第四阶段：网络继续加深（再加第 2 个隐藏层，保持 `batch_size = 2`）**


  * 在批训练基础上，于第 1 隐藏层（3 单元）与输出层（1 单元）之间插入第 2 个带 ReLU 的隐藏层（2 单元），形成“4 → 3 → 2 → 1”的三层结构，并用 `forward_one` 缓存中间激活与导数门控供反向逐层回传。

  * **核心收获**：看到“加深”是在单条样本内部按层序先后接力推进（前向 `层1 → 层2 → 输出`，反向 `输出 → 层2 → 层1`），层数增加主要带来顺序计算步骤与总乘加量的增长，而非无休止地把循环往更深处套娃。

    <img src="./images/extensions_stage04.jpeg" alt="extensions_stage04" style="zoom:30%;" />




### 二、 层进式对比：什么在变，什么始终没变？

| 对比维度         | 阶段一（4D 特征）        | 阶段二（3 隐层 + 1 输出）    | 阶段三（`batch_size = 2`） | 阶段四（再加第 2 隐层）                 |
| ---------------- | ------------------------ | ---------------------------- | -------------------------- | --------------------------------------- |
| **核心新增维度** | 输入特征从 1 维扩至 4 维 | 隐层 3 神经元 + 独立输出层   | 批内梯度累加与批平均更新   | 隐层数增至 2 层（4→3→2→1）              |
| **参数更新时机** | 每 1 条样本立即更新      | 每 1 条样本立即更新          | 每 `2` 条样本批末平均更新  | 每 `2` 条样本批末平均更新               |
| **前向计算特点** | 单步线性加权求和         | 隐层 ReLU → 输出层线性       | 同左，但逐条过批内样本     | 隐层1 ReLU → 隐层2 ReLU → 输出          |
| **反向传播特点** | 单层误差直接乘各 `x_i`   | 输出误差经 `v` 与 `dh1` 回传 | 批内累加梯度再除 `b_len`   | 误差从输出层经 `W2, dh2` 再传 `W1, dh1` |

* **始终没变的主线**：四份脚本都围绕“前向算预测 → 算误差与梯度 → 沿负梯度方向按 `lr` 改参”展开，且都用纯 Python 列表与标量把每一步计算摊开，便于对照后续切换到矩阵化或深度学习框架时到底省掉了哪些手写细节。



## 阶段四脚本解析

下面提供针对 **“阶段四（4 ➔ 3 ➔ 2 ➔ 1 深度 MLP，固定 `batch_size = 2`）”** 脚本的深入剖析：



### 一、 阶段四：网络架构与参数总览

阶段四在前三个阶段的基础上，将网络拓展为包含 **2 个带 ReLU 激活的隐藏层 + 1 个线性输出层** 的三层前馈神经网络（4 ➔ 3 ➔ 2 ➔ 1）。

其拓扑规格与参数规模如下表所示：

| 层级与名称               | 输入维度     | 输出维度     | 权重矩阵形状                                   | 偏置向量形状                                   | 激活函数      | 参数计算（W + b）      |
| ------------------------ | ------------ | ------------ | ---------------------------------------------- | ---------------------------------------------- | ------------- | ---------------------- |
| **第一隐藏层 (Layer 1)** | $d_0 = 4$    | $d_1 = 3$    | $\mathbf{W}^{(1)} \in \mathbb{R}^{4 \times 3}$ | $\mathbf{b}^{(1)} \in \mathbb{R}^{1 \times 3}$ | $\text{ReLU}$ | $4 \times 3 + 3 = 15$  |
| **第二隐藏层 (Layer 2)** | $d_1 = 3$    | $d_2 = 2$    | $\mathbf{W}^{(2)} \in \mathbb{R}^{3 \times 2}$ | $\mathbf{b}^{(2)} \in \mathbb{R}^{1 \times 2}$ | $\text{ReLU}$ | $3 \times 2 + 2 = 8$   |
| **输出层 (Output)**      | $d_2 = 2$    | $d_3 = 1$    | $\mathbf{v} \in \mathbb{R}^{2 \times 1}$       | $c \in \mathbb{R}^{1 \times 1}$                | 无（线性）    | $2 \times 1 + 1 = 3$   |
| **总计**                 | **4 维输入** | **1 维标量** | —                                              | —                                              | —             | **共 26 个可学习参数** |



### 二、 核心机制：四阶段链式前向与反向传播计算

在固定批次大小 $B = 2$（行向量约定）下，前向与反向传播在各层之间的流动规律如下：

#### 1. 前向传播（Forward Pass）

设输入批次 $\mathbf{X} \in \mathbb{R}^{B \times 4}$：

* **第一隐藏层**：

$$\mathbf{Z}^{(1)} = \mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)} \quad \in \mathbb{R}^{B \times 3}$$


$$\mathbf{H}^{(1)} = \max(0, \mathbf{Z}^{(1)}) \quad \in \mathbb{R}^{B \times 3}$$


* **第二隐藏层**：

$$\mathbf{Z}^{(2)} = \mathbf{H}^{(1)}\mathbf{W}^{(2)} + \mathbf{b}^{(2)} \quad \in \mathbb{R}^{B \times 2}$$


$$\mathbf{H}^{(2)} = \max(0, \mathbf{Z}^{(2)}) \quad \in \mathbb{R}^{B \times 2}$$


* **输出层**：

$$\mathbf{P} = \mathbf{H}^{(2)}\mathbf{v} + c \quad \in \mathbb{R}^{B \times 1}$$



#### 2. 反向传播与梯度计算（Backpropagation）

设标量损失 $\mathcal{L} = \frac{1}{B} \sum_{b=1}^{B} (p_b - y_b)^2$。反向传播自右向左逐层求导：

##### ① 输出层反向：

* 输出端误差梯度：$\mathrm{d}\mathbf{P} = 2.0 \cdot (\mathbf{P} - \mathbf{Y}) \in \mathbb{R}^{B \times 1}$。
* 参数梯度：

$$\mathrm{d}\mathbf{v} = (\mathbf{H}^{(2)})^T @ \mathrm{d}\mathbf{P} \quad \in \mathbb{R}^{2 \times 1}$$


$$\mathrm{d}c = \sum_{b=1}^{B} \mathrm{d}\mathbf{P}_b \quad \in \mathbb{R}^{1 \times 1}$$


* 传向第二隐藏层的激活梯度：

$$\mathrm{d}\mathbf{H}^{(2)} = \mathrm{d}\mathbf{P} @ \mathbf{v}^T \quad \in \mathbb{R}^{B \times 2}$$



##### ② 第二隐藏层反向：

* 穿过 ReLU2 导数门控（$\mathbf{Z}^{(2)} > 0$）：

$$\mathrm{d}\mathbf{Z}^{(2)} = \mathrm{d}\mathbf{H}^{(2)} \odot \mathbb{I}(\mathbf{Z}^{(2)} > 0) \quad \in \mathbb{R}^{B \times 2}$$


* 参数梯度：

$$\mathrm{d}\mathbf{W}^{(2)} = (\mathbf{H}^{(1)})^T @ \mathrm{d}\mathbf{Z}^{(2)} \quad \in \mathbb{R}^{3 \times 2}$$


$$\mathrm{d}\mathbf{b}^{(2)} = \text{sum}(\mathrm{d}\mathbf{Z}^{(2)}, \text{axis}=0) \quad \in \mathbb{R}^{1 \times 2}$$


* 传向第一隐藏层的激活梯度：

$$\mathrm{d}\mathbf{H}^{(1)} = \mathrm{d}\mathbf{Z}^{(2)} @ (\mathbf{W}^{(2)})^T \quad \in \mathbb{R}^{B \times 3}$$



##### ③ 第一隐藏层反向：

* 穿过 ReLU1 导数门控（$\mathbf{Z}^{(1)} > 0$）：

$$\mathrm{d}\mathbf{Z}^{(1)} = \mathrm{d}\mathbf{H}^{(1)} \odot \mathbb{I}(\mathbf{Z}^{(1)} > 0) \quad \in \mathbb{R}^{B \times 3}$$


* 参数梯度：

$$\mathrm{d}\mathbf{W}^{(1)} = \mathbf{X}^T @ \mathrm{d}\mathbf{Z}^{(1)} \quad \in \mathbb{R}^{4 \times 3}$$


$$\mathrm{d}\mathbf{b}^{(1)} = \text{sum}(\mathrm{d}\mathbf{Z}^{(1)}, \text{axis}=0) \quad \in \mathbb{R}^{1 \times 3}$$





### 三、 关键工程实现点

1. **缓存（Cache）设计**：
在前向传播函数 `forward_one` 中，不仅返回最终预测 `p`，还将 `(xs, z1, h1, dh1, z2, h2, dh2)` 统一打包缓存。反向传播时，直接逆序读取对应的缓存数据参与计算。
2. **批梯度累加与平均**：
每一批（$B = 2$）独立累加各个样本的梯度，在批次结束时乘以 $\frac{1}{B}$（即除以 `b_len`），防止梯度受批次大小波动干扰，保证 SGD 更新方向平稳。
3. **参数统一更新**：
在每批迭代末尾（`batch_size = 2` 时，每轮包含 2 个 Step），所有参数同时执行更新：

$$\theta \leftarrow \theta - \eta \cdot \frac{1}{B} \sum_{b=1}^B \nabla_\theta \mathcal{L}_b$$



代码通过 `W1`, `b1`, `W2`, `b2`, `v`, `c` 的原位更新，展现了标准批训练参数更新的时间节奏。



## 阶段四脚本的NumPy改写

> 原有的批内逐样本、逐神经元、逐特征维度的嵌套循环都被折叠进了 @ 矩阵乘法、ReLU 数组掩码以及 .T @ ... / np.sum(..., axis=0, keepdims=True) 归约中。

这段 NumPy 脚本，实现了将 **4 → 3 → 2 → 1 三层全连接 ReLU 网络（固定 `batch_size = 2`）** 从“纯标量/列表逐层逐样本手推”改写为 **NumPy 矩阵化与数组归约计算** 的精简训练闭环。它把原本嵌套在批内的逐样本、逐神经元与逐特征维度循环，收拢进了矩阵乘法 `@`、逐元素数组运算以及 `axis=0` 求和归约中。



### 一、 目标函数、数据集与参数初始化

```python
def target_y(X):
    # X: (N, 4) -> h1: (N, 3) -> h2: (N, 2) -> y: (N, 1)
    h1_a = np.maximum(0.0, X[:, 0] + X[:, 1] - 0.5)
    h1_b = np.maximum(0.0, X[:, 2] - X[:, 3])
    h1_c = np.maximum(0.0, 2.0 * X[:, 0] - X[:, 2] + 0.5)
    h2_a = np.maximum(0.0, h1_a + h1_b)
    h2_b = np.maximum(0.0, h1_c - 0.5 * h1_b)
    return (1.5 * h2_a + 2.0 * h2_b + 0.5)[:, None]

```

* **构造监督标签**：`target_y(X)` 用分段线性与 `np.maximum(0.0, ...)`（即 ReLU）组合出两级中间特征 `h1_a/b/c` 与 `h2_a/b`，再线性组合成形状 `(N, 1)` 的目标列向量 `Y`，最后一维通过 `[:, None]` 显式保留二维列向量形状，避免后续与预测矩阵 `(B, 1)` 相减时触发意外广播。


* **参数矩阵形状设计**：
* `W1` 形状 `(4, 3)`、`b1` 形状 `(1, 3)`：接收 4 维输入，输出 3 维隐藏特征。


* `W2` 形状 `(3, 2)`、`b2` 形状 `(1, 2)`：接收 3 维特征，输出 2 维隐藏特征。


* `v` 形状 `(2, 1)`、`c` 形状 `(1, 1)`：接收 2 维特征，输出 1 维标量预测。


* **随机数生成器与超参数**：使用 `np.random.default_rng(42)` 控制每轮样本打乱顺序，设置 `batch_size = 2`、`lr = 0.01`、`epochs = 60`、`global_step = 0`。



### 二、 矩阵化前向传播与中间缓存

```python
def forward(xb):
    z1 = xb @ W1 + b1          # (B, 3)
    h1 = np.maximum(0.0, z1)
    z2 = h1 @ W2 + b2          # (B, 2)
    h2 = np.maximum(0.0, z2)
    p = h2 @ v + c             # (B, 1)
    return p, (xb, z1, h1, z2, h2)

```

* **用矩阵乘法折叠维度循环**：`xb @ W1 + b1` 一次完成批次 `B` 条样本、4 个输入特征与 3 个神经元的乘加运算，`b1` 的 `(1, 3)` 形状会沿批次维 `B` 自动广播。


* **顺序接力与状态缓存**：依次计算第 1 隐层 `(z1, h1)`、第 2 隐层 `(z2, h2)` 与输出层 `p`，并将反向传播所需的 `(xb, z1, h1, z2, h2)` 一并返回，供当前批次梯度计算复用。



### 三、 训练循环、批梯度归约与参数更新

```python
for epoch in range(1, epochs + 1):
    idx = rng.permutation(len(X))
    Xs, Ys = X[idx], Y[idx]

    for start in range(0, len(Xs), batch_size):
        global_step += 1
        xb = Xs[start : start + batch_size]
        yb = Ys[start : start + batch_size]
        bs = xb.shape[0]

        p, (x_in, z1, h1, z2, h2) = forward(xb)

        # 批平均 MSE 损失 L = mean((p - yb)^2) 对应的反向传播
        dp = (2.0 / bs) * (p - yb)                  # (B, 1)
        gv = h2.T @ dp                              # (2, 1)
        gc = np.sum(dp, axis=0, keepdims=True)      # (1, 1)

        dz2 = (dp @ v.T) * (z2 > 0.0)               # (B, 2)
        gW2 = h1.T @ dz2                            # (3, 2)
        gb2 = np.sum(dz2, axis=0, keepdims=True)    # (1, 2)

        dz1 = (dz2 @ W2.T) * (z1 > 0.0)             # (B, 3)
        gW1 = x_in.T @ dz1                          # (4, 3)
        gb1 = np.sum(dz1, axis=0, keepdims=True)    # (1, 3)

        W1 -= lr * gW1
        b1 -= lr * gb1
        W2 -= lr * gW2
        b2 -= lr * gb2
        v -= lr * gv
        c -= lr * gc

```

* **外层轮次与批切片**：每个 `epoch` 先用 `rng.permutation` 打乱样本索引再按 `batch_size = 2` 切片；4 条样本每轮走 2 个 Batch（`global_step` 每次加 1，60 轮共 120 步）。


* **链式法则与批次维归约**：
* 损失定义为批内均方误差 $L = \frac{1}{\text{bs}} \sum (p - y_b)^2$，因此输出端误差梯度为 `dp = (2.0 / bs) * (p - yb)`，后续权重与偏置梯度已包含批平均因子。


* 权重梯度通过“上一层激活转置 `@` 本层预激活梯度”直接求得（如 `h2.T @ dp`、`h1.T @ dz2`、`x_in.T @ dz1`），省去了批内逐样本累加循环。


* 偏置梯度通过 `np.sum(..., axis=0, keepdims=True)` 沿批次维度求和归约，并保持 `(1, out_dim)` 形状与偏置参数对齐。


* ReLU 导数门控用布尔掩码 `(z2 > 0.0)` 与 `(z1 > 0.0)` 逐元素相乘实现，同时乘以对应层权重转置（`v.T`、`W2.T`）逐层向前传播敏感度。


* **批末统一更新**：算完本批全部梯度后，按 `lr` 原地更新 `W1, b1, W2, b2, v, c`，保证批内各样本使用的是同一组参数。



### 四、 阶段性全量 Loss 评估

```python
    if epoch in (1, 20, 40, 60):
        loss = float(np.mean((forward(X)[0] - Y) ** 2))
        print(f"ep={epoch:2d} step={global_step:3d} | loss={loss:.4f} | c={c[0, 0]:.3f}")

```

* 在第 `1、20、40、60` 轮结束时，用当前全量样本 `X` 做一次前向计算并求全局均方误差 `loss`，连同当前轮次、累计步数与输出偏置标量 `c[0, 0]` 打印出来，直观观察网络随迭代推进的收敛趋势。



## 阶段四脚本的PyTorch改写

PyTorch 极简脚本把 **阶段四（4 → 3 → 2 → 1 深度 MLP，固定 `batch_size = 2`）** 改写成了标准的 **PyTorch 模块化 + 自动求导 + `DataLoader` 批训练** 实现。下面按模块与执行顺序做解析：



### 一、 目标函数、张量数据与 `DataLoader` 组批

```python
def target_y(x: torch.Tensor) -> torch.Tensor:
    h1_a = torch.relu(x[:, 0] + x[:, 1] - 0.5)
    h1_b = torch.relu(x[:, 2] - x[:, 3])
    h1_c = torch.relu(2.0 * x[:, 0] - x[:, 2] + 0.5)
    h2_a = torch.relu(h1_a + h1_b)
    h2_b = torch.relu(h1_c - 0.5 * h1_b)
    return (1.5 * h2_a + 2.0 * h2_b + 0.5).unsqueeze(1)

X = torch.tensor([
    [1.0, 0.5, 2.0, 1.0],
    [0.0, 1.0, 1.0, 2.0],
    [2.0, 0.0, 1.0, 0.0],
    [0.5, 1.5, 2.0, 0.5],
], dtype=torch.float32)
Y = target_y(X)
...
loader = DataLoader(TensorDataset(X, Y), batch_size=2, shuffle=True)

```

* **张量构造与形状对齐**：使用 `torch.relu` 构造非线性组合目标，并通过 `.unsqueeze(1)` 将输出变成 `[4, 1]` 列向量，与网络最终输出形状保持一致。
* **`TensorDataset` + `DataLoader**`：把特征矩阵 `X` 与标签 `Y` 打包成数据集，按 `batch_size=2` 切分批次，并在每个 Epoch 开启 `shuffle=True` 打乱喂入顺序，省去了手写索引置换与批切片循环。



### 二、 `DeepMLP` 模型定义与参数初始化

```python
class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 3),
            nn.ReLU(),
            nn.Linear(3, 2),
            nn.ReLU(),
            nn.Linear(2, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, 0.2)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

```

* **`nn.Module` 与 `nn.Sequential**`：继承 `nn.Module` 并调用 `super().__init__()` 后，将 `4 -> 3 -> ReLU -> 2 -> ReLU -> 1` 串联进 `self.net`，各层 `nn.Linear` 的权重与偏置会自动注册并默认开启 `requires_grad=True`。


* **统一初始化与纯净前向**：遍历 `self.modules()` 找出所有 `nn.Linear` 层设置初始权重与零偏置；`forward` 只负责张量前向流转 `[B, 4] -> [B, 3] -> [B, 2] -> [B, 1]`，不掺杂损失计算或参数更新逻辑。



### 三、 设备/优化器装配与“单步五步闭环”

```python
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
...
for epoch in range(1, epochs + 1):
    model.train()
    for bx, by in loader:
        global_step += 1
        bx, by = bx.to(device), by.to(device)

        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

```

* **设备与三大组件就位**：固定随机种子，自动选择 `cuda` 或 `cpu`，将 `model` 搬运至目标设备后，再绑定 `model.parameters()` 初始化 `SGD` 优化器与 `MSELoss` 损失函数。


* **严格五步更新**：每轮先调 `model.train()`，再对每个 Batch 将 `bx, by` 搬运到同一设备，并按顺序执行：
1. `optimizer.zero_grad()`：清空上一批累积的梯度；


2. `model(bx)`：前向传播计算预测值并动态构建计算图；


3. `criterion(..., by)`：计算批次标量 MSE 损失 `loss`；


4. `loss.backward()`：由 Autograd 自动逆向求导并把梯度写入各参数 `.grad`（无需再手写 `dp`、`dz2`、`dz1`、`gW1` 等逐层链式公式与缓存）；


5. `optimizer.step()`：按学习率 `lr=0.01` 更新所有可学习参数。





### 四、 轮末评估模式切换与阶段性日志

```python
    if epoch in (1, 20, 40, 60):
        model.eval()
        with torch.no_grad():
            full_loss = criterion(model(X.to(device)), Y.to(device)).item()
            last_bias = model.net[-1].bias.item()
        print(f"ep={epoch:2d} step={global_step:3d} | loss={full_loss:.4f} | c={last_bias:.3f}")

```

* 在第 `1、20、40、60` 轮结束时，先调用 `model.eval()` 切到评估模式，再在 `with torch.no_grad():` 上下文内关闭梯度建图计算全量样本的 `full_loss`，并用 `.item()` 取出 Python 标量打印（输出层偏置通过 `model.net[-1].bias.item()` 读取）。



## 演进总结

下面按 **“纯标量/列表手推（阶段一至阶段四）” → “NumPy 矩阵化（阶段四）” → “PyTorch 工程化（阶段四）”** 三个层次，对前面讨论的脚本演进做一次层次式总结：



### 第一层：纯标量/列表手推（阶段一 → 阶段四）—— 逐维展开，看清“每一步是怎么算出来的”

这一层完全用纯 Python 标量与嵌套列表写明前向、反向传播和参数更新，重点在于**把抽象的维度扩展与链式求导摊开成显式计算**，而非追求运行速度：

* **阶段一：特征维度扩展（4D 输入 → 单神经元直接输出）**
* 将单个权重 `w` 扩展为 `w1, w2, w3, w4`（偏置仍为 `b`），逐样本计算加权和并按各自特征乘以误差梯度立即更新。
* **核心认知**：输入特征变多时，单步乘加与梯度分流项增加，但“单样本立即改参”的迭代节拍未变。


* **阶段二：加宽至 3 个隐藏神经元 + 接入 1 个线性输出层（4 → 3 → 1，逐样本更新）**
* 隐藏层扩展为 3 个带 ReLU 的神经元（`W1` 为 `4×3`、`b1` 长度 `3`），再接 1 个线性输出神经元（权重 `v`、偏置 `c`）。
* **核心认知**：结构从单层变为两层串联，反向传播随之从单步求导变成“输出层误差先经权重 `v` 与 ReLU 导数门控 `dh1` 回传，再求 `W1, b1` 梯度”。


* **阶段三：扩展为按批次训练（固定 `batch_size = 2`，4 → 3 → 1）**
* 保持“4 输入 → 3 隐层单元 + 1 输出单元”结构，但不再每读 1 条样本就立刻改参，而是按每批 2 条样本累加梯度、批末除以实际批大小求均值后再统一更新。
* **核心认知**：把“单条样本瞬时梯度”升级为“批内平均梯度”，建立 `epoch`、批次与 `global_step` 的对应关系（4 条样本每轮 2 个 Step）。


* **阶段四：进一步扩展网络层数（4 → 3 → 2 → 1 深度 MLP，固定 `batch_size = 2`）**
* 在批训练基础上插入第 2 个带 ReLU 的隐藏层（2 单元），并用 `forward_one` 缓存中间激活与导数门控供反向逐层逆向回传。
* **核心认知**：加深在样本计算内部体现为**按层序先后接力**（前向 `隐层1 → 隐层2 → 输出`，反向 `输出 → 隐层2 → 隐层1`），层数增加主要带来顺序计算步骤与总乘加量的增长，而非无休止地加深循环套娃。



### 第二层：NumPy 矩阵化（阶段四）—— 折叠维度循环，但仍需“手推公式”

将阶段四（4 → 3 → 2 → 1，`batch_size = 2`）切到 NumPy 后，计算范式从“列表/标量逐元素循环”升级为“二维数组矩阵乘法、广播与归约”：

* **前向维度折叠**：`xb @ W1 + b1` 与 `h1 @ W2 + b2` 一次性完成批次 `B`、上一层维度与当前层神经元的乘加，`b1` / `b2` 沿批次维自动广播，`np.maximum(0.0, z)` 整批完成 ReLU 激活，省去批内逐样本、逐神经元与逐特征的内层循环。


* **反向矩阵与归约汇总**：权重梯度通过转置矩阵乘法（如 `h2.T @ dp`、`h1.T @ dz2`、`x_in.T @ dz1`）合并批内贡献并消去批次维 `B`；偏置梯度通过 `np.sum(..., axis=0, keepdims=True)` 沿批次轴求和归约；ReLU 导数门控通过布尔掩码（`z2 > 0.0`、`z1 > 0.0`）逐元素调制。


* **能力与边界**：循环层数大幅收拢，但 **NumPy 没有自动微分**，链式法则的梯度公式、中间缓存与形状对齐仍需自己推导并手写。



### 第三层：PyTorch 工程化（阶段四）—— 接管自动求导与训练样板，聚焦模型与数据

将阶段四进一步切到 PyTorch 后，不仅保留了张量与矩阵计算底座，还把求导、模块管理与批处理喂数交给了框架标准组件：

* **模块化建模与参数管理**：通过 `nn.Module` 与 `nn.Sequential` 搭出 `4 → 3 → ReLU → 2 → ReLU → 1` 结构，自动注册各层权重与偏置，并统一提供 `.to(device)`、`.train()` / `.eval()` 模式切换与参数访问。


* **数据管线与单步五步闭环**：由 `TensorDataset` + `DataLoader(..., batch_size=2, shuffle=True)` 接管组批与打乱，内层按 `optimizer.zero_grad()` → 前向算 `loss` → `loss.backward()` → `optimizer.step()` 执行训练，评估时配合 `model.eval()` 与 `with torch.no_grad():` 跳过梯度建图。


* **核心跃迁**：不再手写逐层缓存、反向梯度公式与手动梯度累加/求均，`loss.backward()` 会沿动态计算图自动求导并填入 `.grad`，让开发者把精力集中在网络结构、数据质量与训练策略上。



### 三层演进对照小结

* **纯标量/列表手推**：把每一步乘加与偏导拆开看清，代价是随维度与层数增加出现大量显式循环与缓存维护。
* **NumPy 矩阵化**：用 `@`、广播与 `axis=0` 归约吸收 `B/H/D` 维度循环，但反向梯度公式仍需手推。


* **PyTorch 框架化**：在张量矩阵运算之上叠加 Autograd 自动反传、`nn.Module` 与 `DataLoader`，把手推求导与部分样板循环交给框架接管。
