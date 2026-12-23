# RNN快速入门与实践



在学习或验证 RNN（及 LSTM / GRU）时，**极简任务**通常选择规模小、顺序结构明显、能在几秒到十几秒内跑通“前向递推 → 损失 → BPTT 反传 → 参数更新”的序列任务。

**1. 通常极简的 RNN 任务有哪些？**

| **极简任务类型**                                   | **任务形态**                    | **为什么适合做“极简 RNN 试跑”**                              |
| -------------------------------------------------- | ------------------------------- | ------------------------------------------------------------ |
| **1. 字符级 / 词元级下一个词预测（玩具语言模型）** | Many-to-Many / 逐词预测         | 构造几句极短文本或小词表（如几个中文字或英文字母），按时间步读入 `x_t`、更新 `h_t` 并预测下一个 token，能最直观看到“隐状态记住上文”与参数共享。 |
| **2. 序列模式识别 / 规律判断**                     | Many-to-One（取末步状态 `h_T`） | 比如判断一段极短数字/符号序列是否满足某条顺序规则、累计和是否超过阈值，或做简单情感/类别二分类；短序列不易被长程衰减干扰，方便先看通闭环。 |
| **3. 极简一维时序预测（如正弦波/滑动窗口）**       | Many-to-One 或逐步预测          | 用一段短窗口连续数值预测下一个值，输入维度小（如 `d_in=1`），能清楚观察时间步递推、梯度裁剪与训练曲线变化。 |
| **4. 极短序列的序列标注或微型 Seq2Seq**            | Many-to-Many / Encoder-Decoder  | 用 3~6 个 token 的迷你样本跑通编码器状态传递与解码输出，适合验证维度对齐（批次、时间步、隐藏维度）和掩码/边界处理。 |



**2. 极简 RNN 实践的推荐起步节奏**

1. **先用超短序列 + 极小维度跑通闭环**：确认 `[B, T, d_in]` 或逐时间步切片形状正确，前向能算出 `h_t` 与 `loss`，反向传播（BPTT）能正常更新共享权重且不出现梯度爆炸/消失。
2. **再逐步加难度**：先验证短序列能降 loss，再适度拉长序列或换用 **LSTM / GRU**，对比门控机制与长程依赖差异。



本示例中，RNN/LSTM相关的脚本支持贪心解码和温度采样。在 RNN 语言模型（或任何自回归模型）中，解码是指：每一步根据当前隐藏状态输出词表上的分数（logits），再从中选择下一个词，并把选出的词作为下一步输入。贪心解码和温度采样是两种常见的选词策略。

- 贪心解码：每步都选当前最可能的词，稳定但容易保守和重复；

- 温度采样：按温度调节后的概率分布随机选词，低温接近贪心，高温更随机多样。温度只改变解码时的采样分布，不改变 RNN 模型本身学到的参数。



## train_char_rnn_greedy.py

示例脚本是一份**自包含的 PyTorch 中文字符级 RNN（Many-to-One 滑动窗口预测）训练与贪心续写脚本**。下面按功能模块拆解它的工作流程与关键细节。

<img src="./images/RNN_Greedy.jpeg" alt="RNN_Greedy" style="zoom:35%;" />

### 1. 整体模块结构

| 阶段 / 模块              | 核心逻辑                                                     | 作用                                                         |
| ------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **1. 语料与字符级词表**  | `corpus` → 去重排序 `chars` → `stoi` / `itos`                | 把原始中文文本映射为离散整数 ID，词表大小 `vocab_size` 自动由去重字符数决定 |
| **2. 滑动窗口样本构造**  | `seq_len = 8`，逐位切分 `ids[i : i+8]` 与 `ids[i+8]`         | 生成 `[N, 8]` 的输入序列 `x_data` 与 `[N]` 的下一字符标签 `y_data`，并用 `DataLoader` 组批打乱 |
| **3. 极简 RNN 模型定义** | `CharRNN`（`Embedding` → `nn.RNN` → `Linear`）               | 将字符 ID 转成稠密向量，沿时间步递推隐状态，并用末步输出预测下一字符 Logits |
| **4. 训练闭环**          | `zero_grad` → `model(bx)` → `CrossEntropyLoss` → `backward` → `step` | 驱动前向算损、BPTT 反传与参数更新，按轮打印平均 Loss         |
| **5. 贪心续写推理**      | `generate_text`（`@torch.no_grad()` + `model.eval()` + `argmax`） | 维持固定长度 `seq_len` 的滑动窗口，逐步预测并拼接下一个字符  |



### 2. 核心细节与张量流转

* **样本构造与维度**：语料长度为 `L`，窗口为 `seq_len = 8` 时，共切出 `L - 8` 条样本；`x_data` 形状为 `[N, 8]`，`y_data` 形状为 `[N]`（单标签多分类目标，直接对接 `nn.CrossEntropyLoss()`）。
* **`nn.RNN(..., batch_first=True)` 的前向流转**：
1. `self.embedding(x)`：将 `[B, T]` 映射为 `[B, T, E]`（此处 `E = 32`）。
2. `self.rnn(emb)`：输出 `out` 形状为 `[B, T, H]`（`H = 64`），包含每个时间步的隐状态输出；末步 `out[:, -1, :]` 形状为 `[B, H]`，代表读完当前窗口后的状态摘要。
3. `self.fc(out[:, -1, :])`：将 `[B, H]` 投影到 `[B, vocab_size]` 的原始 Logits（训练时不手动加 Softmax）。



### 3. 推理与小语料试跑的边界点

* **短提示词左侧补 `0`**：`generate_text` 里若 `len(window) < seq_len`，会在左侧补 `0` 凑满 `8` 个 token；同时未见字符会通过 `stoi.get(ch, 0)` 兜底映射到索引 `0`。
* **单段短语料易过拟合**：因为只有一段几百字以内的文本做滑动窗口，训练轮数较多时模型会倾向于记忆局部字符转移与原句片段；用于验证 RNN 维度衔接与训练闭环非常直观，但若要泛化续写需要更多语料。



## 字符序列的处理步骤

在前面几份中文字符级 RNN / LSTM 脚本中，原始文本在真正进入循环层（`nn.RNN` / `nn.LSTM`）做时间步递推之前，经历了一套从文本数字化 → 序列样本切分 → 组批加载 → 向量嵌入（Embedding）的完整前置处理链路。

<img src="./images/tokenization_and_embedding.jpeg" alt="tokenization_and_embedding" style="zoom:35%;" />

下面按先后顺序对这些步骤作统一拆解。



### 1. 文本切分与词表映射（Text → Token IDs）

神经网络无法直接计算原始字符串，需要先确定切分粒度并建立离散整数映射：

- **粒度选择**：在前面的字符级脚本中，采用的是最轻量的**单字符粒度**（中文汉字、英文字符、数字与标点各算一个最小单元）。
- **构建词表（`stoi` / `itos` 与 `vocab_size`）**：对语料去重并建立字符到整数索引的映射字典 `stoi`（以及反向查表 `itos`），词表大小 `vocab_size` 由去重后的字符总数自动决定。
- **转为长整型索引序列（`ids`）**：将整段语料按原顺序映射为 `torch.long` 一维张量，使后续索引操作与 `nn.Embedding` / `CrossEntropyLoss` 的类型要求保持一致。



### 2. 滑动窗口样本构造（序列切分与目标对齐）

为了让网络学习“给定前文预测下一个字符”的顺序依赖，脚本采用了定长滑动窗口（`seq_len = 8`）构造样本对：

- **输入与目标错位对齐**：从索引 `i = 0` 开始，取长度为 `seq_len` 的连续片段 `ids[i : i + seq_len]` 作为输入序列 `x`，紧随其后的单个字符 `ids[i + seq_len]` 作为监督标签 `y`。
- **样本数量与张量形状**：若语料总长度为 `L`，共可切分出 `N = L - seq_len` 条重叠样本；堆叠后得到 `x_data`（形状 `[N, T]`，这里 `T = 8`）与 `y_data`（形状 `[N]`），属于典型的 **Many-to-One** 下一词元预测构造方式。
- **推理阶段的窗口对齐**：在 `generate_text` 续写时，同样维护长度不超过 `seq_len` 的最新上下文窗口；若提示词较短不足 `seq_len`，则在左侧补 `0` 凑齐定长，遇到未见字符时通过 `stoi.get(ch, 0)` 兜底映射。



### 3. 数据集封装与组批加载（`TensorDataset` + `DataLoader`）

切分出张量样本后，通过 PyTorch 标准数据管道完成组批与迭代供给：

- **`TensorDataset(x_data, y_data)`**：将特征序列张量与标签张量按第一维（样本维 `N`）绑定，支持按索引取出成对样本 `(x_i, y_i)`。
- **`DataLoader(..., batch_size=16, shuffle=True)`**：
  - **按批打包**：将多条样本拼成批次张量（如 `[B, T]` 与 `[B]`），兼顾计算吞吐与梯度更新平稳性；
  - **样本级打乱（`shuffle=True`）**：每个 Epoch 打乱不同滑动窗口样本之间的喂入顺序，但**每条窗口样本内部的时间步先后顺序保持不变**，既打破批次固定顺序偏置，又不破坏局部时序因果；
  - **设备迁移**：训练循环中将批次张量 `.to(device)` 搬运至目标计算设备（CPU 或 GPU）。



### 4. 词嵌入映射（`nn.Embedding`：离散 ID → 稠密向量）

离散的整数 Token ID 本身只代表编号，不具备连续语义/特征空间结构，因此在送入 `nn.RNN` 或 `nn.LSTM` 前，会经过嵌入层映射：

- **查表升维**：`self.embedding = nn.Embedding(vocab_size, embed_dim)`（如 `embed_dim = 32`）维护一张可学习的权重表，将 `[B, T]` 的整数索引映射为 `[B, T, E]` 的稠密浮点数向量序列（`E` 即嵌入维度）。
- **端到端可学习**：该嵌入表随模型前向与反向传播一起更新，使相似上下文中出现的字符逐步形成更便于循环层递推的特征表示。



### 5. 统一串联概览

整条前置流水线可以概括为：**原始语料 → 字符词表与整数 ID 序列（`[L]`） → 滑动窗口样本对（`[N, T]` 与 `[N]`） → `TensorDataset` / `DataLoader` 组批打乱（`[B, T]`） → `nn.Embedding` 稠密向量化（`[B, T, E]`） → 送入 `nn.RNN` / `nn.LSTM` 沿时间步递推**。



## train_char_rnn_temp_sampling.py

RNN两个版本的脚本，主体训练闭环与 `CharRNN` 网络结构完全一致，差异就在于最后续写推理时“如何从最后一个时间步的 `logits` 挑选下一个字符 ID”——前一版是贪心解码（`argmax`），这一版支持在贪心与温度采样（`temperature` + `softmax` + `multinomial`）之间切换。

<img src="./images/RNN_temperature.jpeg" alt="RNN_temperature" style="zoom:35%;" />

下面对支持温度采样脚本中的 `generate_text` 函数进行逐行解析。



### 1.  函数签名与推理模式准备

```python
@torch.no_grad()
def generate_text(
    model: nn.Module,
    prompt: str,
    max_new_tokens: int = 28,
    temperature: float | None = None,
) -> str:
    model.eval()
    cur_ids = [stoi.get(ch, 0) for ch in prompt]

```

- **`@torch.no_grad()` 与 `model.eval()`**：续写推理不需要反向传播求导，关闭梯度记录可减少内存与计算开销；`model.eval()` 切换到评估模式（对含 `Dropout` / `BatchNorm` 的模型尤为重要，当前极简 `CharRNN` 中也保持规范写法）。

- **`temperature: float | None = None`**：默认 `None` 表示走贪心路径，与前一版行为保持一致；传入正浮点数（如 `0.3`、`0.8`、`1.5`）时启用温度采样。

- **`cur_ids` 初始化**：把 `prompt` 逐字映射为词表索引；若遇到词表外字符，通过 `stoi.get(ch, 0)` 兜底映射到索引 `0`。



### 2. 滑动窗口构造与前向计算

```python
    for _ in range(max_new_tokens):
        window = cur_ids[-seq_len:]
        if len(window) < seq_len:
            window = [0] * (seq_len - len(window)) + window
        inp = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(inp)  # [1, V]

```

* **定长窗口截取与左侧补零**：每次取 `cur_ids` 末尾最多 `seq_len` 个字符作为当前上下文窗口；若提示词长度不足 `seq_len`，则在左侧补 `0` 凑齐长度为 `seq_len` 的输入。
* **组装批次与前向推理**：包装成形状 `[1, seq_len]` 的张量送到 `device`，经 `model(inp)` 得到当前窗口下一个字符的原始未归一化得分 `logits`（形状 `[1, V]`，`V` 为词表大小）。



### 3. 贪心 vs. 温度采样分支

```python
        if temperature is None or temperature <= 0:
            next_id = int(torch.argmax(logits, dim=-1).item())
        else:
            scaled_logits = logits / temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        cur_ids.append(next_id)
    return "".join(itos[i] for i in cur_ids)

```

* **贪心分支（`temperature is None or temperature <= 0`）**：直接取 `logits` 最后一个维度最大值对应的索引（`argmax`），每次都选当下得分最高的字符，结果确定但容易重复或走入固定路径。
* **温度缩放（`scaled_logits = logits / temperature`）**：
* 当 `temperature < 1`（如 `0.3`）时，除以较小的数会放大原本 `logits` 之间的差距，分布变得更尖锐，采样更倾向于高分字符；
* 当 `temperature > 1`（如 `1.5`）时，除以较大的数会缩小分差，分布变得更平缓，低分字符被抽中的机会增加，多样性上升但更容易出现生硬或错字组合。


* **概率归一化与多项式抽样（`softmax` + `multinomial`）**：先把缩放后的 `logits` 转成和为 `1` 的概率分布 `probs`，再用 `torch.multinomial(..., num_samples=1)` 按概率随机抽取 1 个字符 ID，追加进 `cur_ids` 参与下一步滑动窗口预测，最后拼接成完整字符串返回。



### 4. 小语料下的额外留意点

由于当前训练语料只有短短一段“马哥教育”简介，即使打开温度采样（尤其是 `temperature` 偏低时），模型仍高度受限于训练语料中的局部字符搭配；若后续换更大语料或调大 `hidden_dim`，温度对续写风格的影响会更明显。



## train_char_lstm_sampling.py

该示例中的脚本（`CharLSTM` 字符级 LSTM + 温度采样续写脚本，名为 `train_char_lstm_temp_sampling.py`）在数据准备、滑动窗口构建、训练闭环以及贪心/温度采样解码逻辑上与前面的 `CharRNN` 脚本保持一致，**核心改动是将循环层从 `nn.RNN` 替换为 `nn.LSTM`**。

<img src="./images/LSTM_temperature.jpeg" alt="LSTM_temperature" style="zoom:35%;" />

下面先完整介绍 LSTM 脚本的结构与执行流程，再重点拆解它与前面 `nn.RNN` 实现方式的区别。



### 1.  LSTM 脚本整体介绍

该脚本是一份**自包含的 PyTorch 中文字符级 LSTM 滑动窗口预测与多温度续写脚本**，分为五个部分：

1. **语料与字符词表**：使用“马哥教育”简介文本，去重排序构建 `stoi` / `itos` 映射与 `vocab_size`，并将字符序列转为 `int64` 张量 `ids`。
2. **滑动窗口样本构造**：以 `seq_len = 8` 切分出输入序列 `x_data`（形状 `[N, 8]`）和紧随其后的目标字符 `y_data`（形状 `[N]`），通过 `DataLoader` 按批（`batch_size=16`）打乱喂入。
3. **模型定义（`CharLSTM`）**：由 `nn.Embedding(vocab_size, 32)`、`nn.LSTM(32, 64, batch_first=True)` 与 `nn.Linear(64, vocab_size)` 组成；前向时取最后一个时间步输出 `out[:, -1, :]` 做 Many-to-One 下一字符预测。
4. **训练闭环**：采用 `CrossEntropyLoss` 与 `Adam(lr=1e-2)` 训练 120 轮，按轮次打印平均 Loss。
5. **续写与温度对比**：`generate_text` 在滑动窗口上逐步推理，`temperature` 为 `None` 或 `<= 0` 时走贪心 `argmax`，为正数时先缩放 `logits / temperature`，再经 `softmax` 与 `multinomial` 抽样；最后对比 `None`、`0.3`、`0.8`、`1.5` 下的续写表现。



### 2. 与前面 `nn.RNN` 实现方式的核心区别

| **对比维度**         | **前面 CharRNN（nn.RNN）**                                   | **前一节 CharLSTM（nn.LSTM）**                               | **工程与原理影响**                                           |
| -------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **核心层模块**       | `self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)` | `self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)` | 内部从单隐状态递推升级为门控细胞状态 + 隐状态递推            |
| **层返回值结构**     | 返回 `(out, h_n)`，其中 `out` 为 `[B, T, H]`、`h_n` 为 `[1, B, H]` | 返回 `(out, (h_n, c_n))`，其中 `out` 为 `[B, T, H]`，隐状态与细胞状态打包为元组 | 虽然本脚本只取 `out[:, -1, :]` 接全连接层，但需知 `LSTM` 多出一个细胞状态 `c_n` |
| **记忆与梯度机制**   | 单一隐状态 $\mathbf{h}_t$ 经线性变换 + `tanh` 逐步更新，长链回传易衰减或覆盖 | 引入遗忘门、输入门、输出门与细胞状态 $\mathbf{c}_t$，通过门控调节保留与遗忘 | 门控机制显式控制信息留存与梯度流通，更利于记住稍远或较复杂的短语搭配 |
| **参数量与计算开销** | 仅输入到隐状态与隐状态到隐状态两组核心投影及偏置             | 遗忘门、输入门、候选细胞态、输出门四组门控投影，同维度下参数量约为基础 RNN 的 4 倍左右 | 在当前几十到几百字的小语料、120 轮训练下，参数更多、拟合与记忆能力更强，单步计算略重 |



### 3. 补充说明：哪些地方“没有变”？

- **输入输出接口与维度流转一致**：输入 `[B, T]` → `Embedding` 得到 `[B, T, E]` → 循环层输出 `out` 仍为 `[B, T, H]` → 末步切片 `out[:, -1, :]`（`[B, H]`）→ `nn.Linear` 输出 `[B, V]`，损失函数与优化器也完全不变。
- **温度采样与小语料特性不变**：解码阶段的 `logits / temperature`、`softmax`、`multinomial` 逻辑与前面一致；由于语料仍为单段短文本，高轮次下依然存在较明显的语料记忆倾向。



## train_char_birnn_temp_sampling.py

该示例是使用了双向 RNN（BRNN）网络结构的脚本，相较于前面的RNN脚本，其核心改动集中在 `CharBiRNN` 模型定义上：通过开启 `bidirectional=True` 组建双向循环层，并将全连接分类层的输入维度翻倍以承接拼接后的特征。

<img src="./images/BiRNN_temperature.jpeg" alt="BiRNN_temperature" style="zoom:35%;" />

### 1.  BRNN 相关代码解析

```python
class CharBiRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # bidirectional=True 时，out 的最后一维为前向 + 反向拼接，维度为 2 * hidden_dim
        self.rnn = nn.RNN(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)            # [B, T, E]
        out, _ = self.rnn(emb)             # [B, T, 2*H]
        logits = self.fc(out[:, -1, :])    # [B, V]
        return logits
```

- **循环层配置（`bidirectional=True`）**：PyTorch 会在内部同时维护两条时间步推进路径——一条从 `t=1` 到 `T` 正向扫描，另一条从 `t=T` 到 `1` 反向扫描，各自使用独立的循环权重参数。
- **拼接后的序列输出（`out` 形状 `[B, T, 2\*H]`）**：`batch_first=True` 保持 `[Batch, Time, Feature]` 布局；在双向模式下，每个时间步 `t` 对应的最后一个维度都会把“正向隐状态（维度 `H`）”与“反向隐状态（维度 `H`）”拼接在一起，总宽度变为 `2 * hidden_dim`（即 `128`）。
- **分类头输入维度调整（`nn.Linear(hidden_dim \* 2, vocab_size)`）**：因为 `out[:, -1, :]` 取出的末步特征形状是 `[B, 2*H]`，全连接层必须把输入特征数设为 `hidden_dim * 2`，才能将拼接特征映射到词表大小的 `logits`（`[B, V]`）。
- **推理端窗口与温度采样复用**：`generate_text` 仍按 `seq_len = 8` 滑动窗口取末步输出 `out[:, -1, :]`，并在其后执行贪心 `argmax` 或 `logits / temperature` → `softmax` → `multinomial` 采样，解码接口无需改动。



### 2. 双向 RNN（BRNN）与单向 RNN 的核心不同

- **上下文视角与信息来源**
  - 单向 RNN 在时刻 `t` 的状态只依赖 `1 .. t` 的历史前缀，天然贴合“从左到右逐步读入并预测下一个词”的因果顺序。
  - 双向 RNN 在整个 `seq_len` 窗口内同时融合正向与反向两个方向的状态表示，每个位置都能看到窗口内前后两侧的语境线索（在整段序列编码、序列标注等任务中尤为常见）。
- **张量维度与全连接层衔接**
  - 单向 RNN 的 `out` 形状为 `[B, T, H]`，`nn.Linear` 输入为 `hidden_dim`。
  - 双向 RNN 的 `out` 形状为 `[B, T, 2*H]`，`nn.Linear` 输入需翻倍为 `hidden_dim * 2`；隐状态 `h_n` 的第 0 维方向数也从 `1` 变为 `2`（前向末步与反向末步）。
- **参数量与计算开销**
  - 双向 RNN 相当于在内部并行跑了正、反两路循环计算，循环层权重规模约为同维单向 RNN 的两倍，前向与 BPTT 反向传播的计算量也相应增加。
- **自回归续写时的注意事项**
  - 虽然双向 RNN 可以对当前 `seq_len` 窗口做双向编码，但在“逐字续写下一个字符”的自回归场景下，生成第 `t+1` 个字符时依然只能使用截至当前已生成的上下文窗口，无法提前看到尚未生成的未来字符。



## Encoder-Decoder

朴素 Encoder-Decoder（无 Attention 的基础 Seq2Seq）**主要用于**“输入序列与输出序列长度可以不同、且语序或元素未必一一对应”的序列映射任务场景。它把整段源序列编码压缩成单一固定上下文向量 $\mathbf{c}$ 后，再交由解码器逐步生成目标序列。

### 1. 典型应用场景

- **机器翻译**：将源语言句子映射为长度、词序或语态未必相同的目标语言句子。
- **文本摘要 / 精炼改写**：把较长的段落、日志或文本提炼压缩为长度更短、要点更集中的输出序列。
- **问答生成与多步序列生成**：根据输入问题、上下文或历史观测序列，逐步生成长度不固定的回答或目标序列。
- **短句/轻量序列变换任务**：在输入序列较短、句式相对规整、长程细节依赖较弱的轻量场景中，单一上下文向量更容易承载核心语义。

### 2. 适用边界与工程局限

- **适合短序列与轻量验证**：当序列较短、结构简单时，朴素 Encoder-Decoder 能够清晰体现“先编码汇总、再逐步解码”的双阶段分工，非常适合作为教学入门或基线对照。
- **长序列容易出现“信息压缩瓶颈”**：一旦输入变长、信息量大或跨语序对齐复杂，把整段语义硬塞进固定维度的向量 $\mathbf{c}$ 中会导致早期或局部细节丢失，解码器也无法在每一步按需回看源序列的不同位置。因此，在长文本翻译、长摘要等更复杂的序列任务中，通常会在其上引入 **Attention（注意力机制）**，或进一步演进到 **Transformer** 架构。



## train_rnn_seq2seq_summary.py

该示例脚本的核心在于把“读入整段源文本”与“逐步生成精炼摘要/改写序列”拆成了独立的编码器（Encoder）**与**解码器（Decoder）两个阶段，并通过一个固定维度的上下文向量完成信息交接。

<img src="./images/Naive_Encoder_Decoder.jpeg" alt="Naive_Encoder_Decoder" style="zoom:40%;" />

下面先拆解脚本中 Encoder-Decoder 相关代码，再对比它与前面单循环层 RNN 脚本的不同之处。



### 一、 Encoder-Decoder 相关代码解析

#### 1. 序列边界与补齐准备（`<pad>`、`<bos>`、`<eos>`）

```python
BOS = "<bos>"
EOS = "<eos>"
PAD = "<pad>"
```

- **目标序列错位构造**：`encode_tgt_in` 在目标句开头拼接 `<bos>` 作为解码起步信号，`encode_tgt_out` 在目标句末尾拼接 `<eos>` 作为停止生成信号；训练时让 `tgt_in` 对应预测 `tgt_out`。
- **长度对齐与损失屏蔽**：由于不同样本的源句或精炼摘要长度不同，脚本用 `<pad>` 补齐到 `max_src_len` / `max_tgt_len`，并在损失函数中传入 `CrossEntropyLoss(ignore_index=pad_id)`，避免填充位参与梯度更新。

#### 2. 编码器与上下文向量交接（`encode`）

```python
self.encoder_rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
self.enc_to_dec = nn.Linear(hidden_dim, hidden_dim)

def encode(self, src_x: torch.Tensor) -> torch.Tensor:
    src_emb = self.embedding(src_x)
    _, enc_h_n = self.encoder_rnn(src_emb)
    dec_h0 = torch.tanh(self.enc_to_dec(enc_h_n))
    return dec_h0
```

- **整段编码与状态压缩**：`encoder_rnn` 沿源序列时间步推进，读完整段输入后产出末步隐状态 `enc_h_n`（形状 `[1, B, H]`）。
- **映射为解码器初态**：通过线性层 `self.enc_to_dec` 与 `torch.tanh` 变换得到 `dec_h0`（`[1, B, H]`），作为解码器起步时的隐状态摘要。

#### 3. 解码器逐步生成与自回归推理（`forward` 与 `summarize_or_rewrite`）

```python
self.decoder_rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
self.out_proj = nn.Linear(hidden_dim, vocab_size)

def forward(self, src_x: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
    dec_h0 = self.encode(src_x)
    tgt_emb = self.embedding(tgt_in)
    dec_out, _ = self.decoder_rnn(tgt_emb, dec_h0)
    logits = self.out_proj(dec_out)
    return logits
```

- **训练阶段（Teacher Forcing）**：解码器接收 `dec_h0` 作为初始隐状态和 `tgt_in` 的嵌入序列，每个时间步都输出词表大小的 `logits`（`[B, T_y, V]`），与 `tgt_out` 逐位对齐算交叉熵。
- **推理阶段（`summarize_or_rewrite`）**：先调用 `encode(src_x)` 拿到 `dec_h`，再从 `cur_token = [[bos_id]]` 开始循环调用 `decoder_rnn(emb, dec_h)`，每次用当前步输出 `out[:, -1, :]` 预测下一个词元并更新 `dec_h` 与 `cur_token`，直到预测出 `<eos>` 或达到 `max_steps`。



### 二、 与前面 RNN 脚本的核心不同之处

| **对比维度**           | **前面单循环层 RNN 脚本（CharRNN / CharBiRNN）**             | **前一节 RNNEncoderDecoder 精炼改写脚本**                    |
| ---------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **网络结构分工**       | 只有**一套**循环层直接处理输入序列并预测紧随其后的下一个字符 | 由 **Encoder RNN + Decoder RNN** 两套循环层组成，分别负责“理解源序列”与“生成目标序列” |
| **输入与输出长度关系** | 定长窗口 `[B, T]` 预测单个下一字符 `[B, V]`（Many-to-One 滑动窗口续写） | 源序列 `[B, S]` 可映射为长度不同的目标序列 `[B, T_y, V]`，并由 `<bos>` / `<eos>` 控制起止 |
| **信息传递方式**       | 同一序列内部沿时间步递推，取末步 `out[:, -1, :]` 映射为词表 Logits | Encoder 读完源序列后通过 `enc_h_n` → `dec_h0` 交接上下文向量，Decoder 再自回归吐词（无 Attention 回看源各步） |
| **数据与损失计算**     | 整段语料滑窗切分，每条样本标签为单个字符 ID，`CrossEntropyLoss` 直接算 `[B, V]` | 平行样本对 `(src, tgt)` 需 `<pad>` 对齐与 `<bos>`/`<eos>` 包装，训练时对目标序列各步展平算损并 `ignore_index=pad_id` |



> 朴素架构的边界：在前一节的 `RNNEncoderDecoder` 中，Decoder 生成每个字时只依赖自身的隐状态递推与上一步词元，**不再直接读取源序列各位置的原始输入或中间隐状态**；因此当输入句子变长或改写细节较多时，单一固定向量 `dec_h0` 容易出现信息压缩瓶颈。

