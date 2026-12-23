# 注意力机制

**注意力机制（Attention Mechanism）本质上是一种可微分的“按需软检索与动态加权聚合”计算范式**：它让模型在处理序列或跨模态信息时，不再死守单一的静态摘要，而是根据当前查询动态计算相关性权重，从候选记忆中挑出最相关的片段进行加权汇总。

<img src="./images/About_Attention.jpeg" alt="About_Attention" style="zoom:43%;" />





## 概念介绍

### 1. 核心逻辑：从“死记硬背”到“按需查表”

- **早期瓶颈**：朴素 Seq2Seq 试图把整段输入压缩进一个固定维度的上下文向量 $`\mathbf{c}`$ ，长句或复杂对齐时极易丢失细节。
- **注意力解法**：保留源端或上下文各位置的状态序列，在每一步生成时按当前需求动态打分、归一化并加权求和，得到随步变化的上下文向量 $`\mathbf{c}_t`$。
- **Q / K / V 视角**：把查询（Query，当前想找什么）、键（Key，各位置暴露的索引特征）与值（Value，各位置承载的内容）拆开，通过相似度匹配完成软对齐。

### 2. 关键分类与演进脉络

| **维度 / 形态**     | **代表机制**                                         | **核心特征**                                                 | **主要代价 / 关注点**                             |
| ------------------- | ---------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------- |
| **早期对齐注意力**  | Bahdanau（加性）、Luong（点积/双线性/拼接）          | 挂在 RNN Encoder-Decoder 之间，解码步内动态对齐源端状态      | 仍受循环时间步串行限制，并行度有限                |
| **Self-Attention**  | Transformer 多头自注意力                             | Q、K、V 同源，序列内任意位置直连、并行计算（常配掩码与位置编码） | 复杂度随长度呈 $`O(n^2)`$ 增长，推理需管理 KV Cache |
| **Cross-Attention** | Encoder-Decoder 跨端注意力                           | Q 来自目标/当前端，K、V 来自源端或外部记忆库，支持跨序列/跨模态对齐 | 需维护源端记忆缓存与跨端掩码对齐                  |
| **现代高效变体**    | MQA / GQA / MLA、FlashAttention、滑窗/稀疏与混合架构 | 压缩 KV 头或低秩缓存、硬件分块算子、局部或线性化近似         | 在长上下文吞吐、显存占用与表达力之间做工程折中    |



### 3. 朴素 Encoder-Decoder 架构的局限性

朴素 Encoder-Decoder（无 Attention 的基础 Seq2Seq）的核心做法是：**Encoder 读完整段源序列后，将其信息压缩进一个固定维度的上下文向量 $`\mathbf{c}`$**（常见取末端隐状态或经映射/拼接传递），随后 **Decoder 仅凭 $`\mathbf{c}`$ 与自身逐步递推的隐状态及历史输出，自回归生成目标序列**。这种结构在短序列、轻量任务上可行，但面对复杂与长序列任务时存在明显局限：



- **单一固定向量的“信息压缩瓶颈”**：无论输入是 10 个词还是几百个词，都要塞进容量固定的向量 $`\mathbf{c}`$ 中；序列变长时，早期或局部细节容易在反复循环更新中被挤压、冲刷或丢失。
- **缺乏按需回看与跨语序动态对齐的能力**：解码器每一步只能面对同一份静态摘要 $`\mathbf{c}`$，无法根据当前正在生成的目标词元“回头”聚焦源句中真正对应的词或短语，在语序差异大（如定语/状语位置调整、长距离跳跃）时对齐吃力。
- **长距离梯度传播链条过长**：误差信号若要回溯到早期源端词元，往往需要穿过较长的循环状态递推路径，长程依赖建模难度增大。
- **时间步串行推进导致并行度受限**：编码器与解码器若基于 RNN / LSTM / GRU 逐词递推，序列步间存在顺序依赖，长序列训练时难以像纯并行矩阵运算那样充分展开。

### 4. 注意力是如何解决这些局限的？

Bahdanau 注意力与 Luong 两者的共同突破在于：**不再把整段源句压死在末端单一向量 $`\mathbf{c}`$ 里，而是保留编码器各时间步的隐状态序列，让解码器在生成目标词元时按需打分、Softmax 归一化出对齐权重，并动态加权聚合出当前步的上下文向量 $`\mathbf{c}_t`$**。这样，早期与局部信息不再被“一次性丢弃”，而是可以按当前生成需求被动态检索和融合。



在此基础上，两者又各自走了不同的工程与机制路径：



#### Bahdanau 注意力（2014，加性注意力 / Additive Attention）

- **先对齐、再更新当前解码状态**：在解码器更新当前步隐状态 $`\mathbf{s}_t`$ **之前**，先用上一时刻解码状态 $`\mathbf{s}_{t-1}`$ 与编码器各位置隐状态 $`\mathbf{h}_i`$ 计算匹配度，得到当前步动态上下文 $`\mathbf{c}_t = \sum_i \alpha_{t,i}\mathbf{h}_i`$，再将其送入解码器更新出 $`\mathbf{s}_t`$。
- **加性打分网络**：通过投影矩阵、$`\tanh`$ 非线性激活与打分向量内积计算对齐得分 $`e_{t,i} = \mathbf{v}_a^{\top}\tanh(\mathbf{W}_a\mathbf{s}_{t-1} + \mathbf{U}_a\mathbf{h}_i)`$，适配不同维度状态交互并支持跨语序软对齐。

#### Luong 注意力（2015，乘性/点积注意力为主）

- **先更新当前解码状态、再对齐并合成 $`\tilde{\mathbf{h}}_t`$**：解码器先推进得到当前步隐状态 $`\mathbf{h}_t`$（或记作 $`\mathbf{s}_t`$），再与编码器各状态 $`\bar{\mathbf{h}}_s`$ 计算对齐得分与 $`\mathbf{c}_t`$，最后将 $`\mathbf{c}_t`$ 与 $`\mathbf{h}_t`$ 融合生成显式的注意力隐藏状态 $`\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_c[\mathbf{c}_t;\mathbf{h}_t])`$ 用于词表预测，使模块时序更紧凑。
- **更贴近矩阵乘的打分与局部窗口拓展**：提供 **Dot**（$`\mathbf{h}_t^{\top}\bar{\mathbf{h}}_s`$）、**General**（$`\mathbf{h}_t^{\top}\mathbf{W}_a\bar{\mathbf{h}}_s`$）与 **Concat** 等打分方式，提升点积/双线性计算的紧凑性；同时提出 **Global Attention** 与 **Local Attention**（围绕对齐中心 $`p_t`$ 在局部窗口 $`[p_t-D, p_t+D]`$ 内计算），尝试在长序列场景下降低全量打分开销。

| **维度**           | **朴素 Encoder-Decoder**                | **Bahdanau 注意力**                                          | **Luong 注意力**                                             |
| ------------------ | --------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **源端信息利用**   | 仅靠末端单一固定向量 $`\mathbf{c}`$       | 保留编码器各步状态，每步动态聚合 $`\mathbf{c}_t`$              | 保留编码器各步状态，每步动态聚合 $`\mathbf{c}_t`$              |
| **对齐与状态时序** | 无对齐；解码器步步依赖静态 $`\mathbf{c}`$ | 先用 $`\mathbf{s}_{t-1}`$ 算 $`\mathbf{c}_t`$，再更新 $`\mathbf{s}_t`$ | 先更新 $`\mathbf{h}_t`$，再打分算 $`\mathbf{c}_t`$ 并拼出 $`\tilde{\mathbf{h}}_t`$ |
| **典型打分方式**   | 无                                      | 加性 MLP（$`\mathbf{v}_a^{\top}\tanh(\mathbf{W}_a\mathbf{s}_{t-1}+\mathbf{U}_a\mathbf{h}_i)`$） | Dot、General、Concat                                         |
| **长序列扩展**     | 瓶颈明显                                | 以全局软对齐为主                                             | 明确区分 Global 与窗口化 Local Attention                     |

### 5. 局限性

Bahdanau 和 Luong 注意力**彻底或显著缓解了“单一固定上下文向量 $`\mathbf{c}`$ 的信息压缩瓶颈”以及“解码器无法按需动态对齐源序列”的问题**，但它们并没有把序列建模的所有痛点一劳永逸地解决，反而带来了新的权衡与局限：



1. **底层循环链条依然存在，并行度与长程路径仍受限**：两者本质上仍挂在 RNN / LSTM 等循环编解码器之上，时间步之间的顺序递推依然限制了长序列训练时的并行计算效率。
2. **全局对齐与长上下文仍面临算力、显存与注意力分散问题**：全序列注意力随长度增长会带来二次方级别的交互与计算开销；而 Luong 的 **Local Attention** 虽然用局部窗口控制了计算量，但在出现明显**跨语序长距离跳跃**时，若窗口中心 $`p_t`$ 预测不准或窗口过窄，仍可能漏掉远端关键对齐位置。
3. **注意力权重并非绝对因果解释，且后续架构仍在持续演进**：注意力权重反映的是加权分配比例而非绝对因果归因；随后 Transformer 用自注意力摆脱循环、直接在序列内部做并行交互，而现代超长上下文建模在位置编码与注意力机制上也仍在持续迭代（如远距离衰减/高频混叠与长上下文扩展等问题仍需专门应对）。



## 示例脚本

### train_rnn_bahdanau_summary.py

<img src="./images/Bahdanau_Attention.jpeg" alt="Bahdanau_Attention" style="zoom:43%;" />

下面结合示例中的 **Bahdanau 注意力 RNN Encoder-Decoder 脚本** 与此前 **朴素 RNN Encoder-Decoder 脚本**，按代码段落逐段解析两者的核心差异。

#### 1.  模型结构与注意力模块定义段

- **朴素 Encoder-Decoder**：只有 `encoder_rnn`、`enc_to_dec`、`decoder_rnn` 与 `out_proj`，解码器循环层的输入维度只需 `embed_dim`，输出投影层直接接 `hidden_dim`。
- **Bahdanau 脚本**：
  - 新增独立模块 `BahdanauAttention`，用 `W_a`、`U_a`、`v_a` 实现加性打分 $`e_{t,i} = \mathbf{v}_a^{\top}\tanh(\mathbf{W}_a\mathbf{s}_{t-1} + \mathbf{U}_a\mathbf{h}_i)`$，Softmax 归一化后用 `torch.bmm` 加权聚合出 `context`（$`\mathbf{c}_t`$）。
  - `decoder_rnn` 的输入维度改为 `embed_dim + hidden_dim`，因为每一步要把当前词元嵌入与动态上下文向量 `context_t` 拼接后送入解码器；`out_proj` 输入维度也改为 `hidden_dim * 2`，用于融合解码器输出特征与当步上下文 `context_t`。

#### 2. 编码器 `encode` 方法段

- **朴素 Encoder-Decoder**：`encode(src_x)` 仅返回映射后的解码器初始隐状态 `dec_h0`（`[1, B, H]`），编码器中间与各时间步的隐状态序列不会被解码器直接检索。
- **Bahdanau 脚本**：`encode(src_x)` 保留 `enc_outputs, enc_h_n = self.encoder_rnn(src_emb)` 的全量时间步输出 `enc_outputs`（`[B, S, H]`），与 `dec_h0` 一同返回，作为解码器每步动态对齐的源端状态库。

#### 3. 训练前向 `forward` 方法段

- **朴素 Encoder-Decoder**：拿到 `dec_h0` 后，可直接整段调用 `self.decoder_rnn(tgt_emb, dec_h0)` 一次性推进所有目标时间步，再经 `out_proj` 得到 `[B, T_y, V]` 的 `logits`。
- **Bahdanau 脚本**：
  - 先生成源端有效位置掩码 `src_valid_mask = src_x != pad_id`，防止源端 `<pad>` 在注意力打分中获得有效权重。
  - 将整段前向改为按目标时间步 `for t in range(tgt_emb.size(1))` 显式循环：先用**更新前**的解码隐状态 `dec_h_prev = dec_h.squeeze(0)`（$`\mathbf{s}_{t-1}`$）调用 `self.attention` 算出 `context_t`（$`\mathbf{c}_t`$），再拼接 `[tok_emb_t, context_t]` 送入 `decoder_rnn` 更新出当前步状态 `dec_out_t` 与 `dec_h`，最后拼接 `[dec_out_t.squeeze(1), context_t]` 投影出 `logits_t` 并 `torch.stack` 拼回 `[B, T_y, V]`。

#### 4. 自回归推理 `summarize_or_rewrite` 段

- **朴素 Encoder-Decoder**：解码循环中每步仅把上一步预测词元的嵌入与当前隐状态 `dec_h` 喂入 `decoder_rnn`，用 `out[:, -1, :]` 投影预测下一个字符。
- **Bahdanau 脚本**：解码循环中每步同样先用当前解码状态 `dec_h.squeeze(0)` 与 `enc_outputs`、`src_valid_mask` 算当步 `context_t`，再把当前词元嵌入与 `context_t` 拼接送入 `decoder_rnn`，最后融合 `dec_out` 与 `context_t` 预测下一个词元，直到遇到 `<eos>` 或达到 `max_steps`。

#### 5. 数据准备与训练主循环段

- **基本保持一致**：平行样本构造、`<pad>` / `<bos>` / `<eos>` 词表与序列对齐、`DataLoader` 组批、`CrossEntropyLoss(ignore_index=pad_id)` 以及 `Adam(lr=1e-2)` 训练步数（260 轮）均延续了上一版脚本的整体框架，只是模型参数量因引入加性注意力投影矩阵和拼接维度扩大而有所增加。



### train_rnn_luong_summary.py

下面针对使用 Luong 全局注意力（Dot 打分 + 后置合成 $`\tilde{\mathbf{h}}_t`$）的 `RNNEncoderDecoder` 脚本，先拆解其中与注意力机制相关的代码实现，再对比它与原有朴素 `Encoder-Decoder` 架构的不同之处。

<img src="./images/Luong_Attention.jpeg" alt="Luong_Attention" style="zoom:38%;" />

#### 1. 编码器保留全量序列状态（`encode`）

```python
def encode(self, src_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # src_x: [B, S] -> enc_outputs: [B, S, H], enc_h_n: [1, B, H]
    src_emb = self.embedding(src_x)
    enc_outputs, enc_h_n = self.encoder_rnn(src_emb)
    # 压缩为上下文向量并初始化解码器隐状态: [1, B, H]
    dec_h0 = torch.tanh(self.enc_to_dec(enc_h_n))
    return dec_h0, enc_outputs
```

- **保留各时间步特征而非仅留末步**：`self.encoder_rnn(src_emb)` 返回的 `enc_outputs` 形状为 `[B, S, H]`，保存了源序列每个位置 $`s \in [0, S-1]`$ 的隐状态，作为解码器后续动态检索的“记忆库”。
- **仍保留 `dec_h0` 作为解码起步状态**：原脚本的 `enc_to_dec` 映射得以保留，用于初始化解码器初始隐状态 `dec_h`。

#### 2. 有效位置掩码与单步 Luong 计算（`_luong_step` 与 `attn_combine`）

```python
self.attn_combine = nn.Linear(hidden_dim * 2, hidden_dim)
```

```python
def _luong_step(
    self,
    dec_h_t: torch.Tensor,
    enc_outputs: torch.Tensor,
    src_valid_mask: torch.Tensor,
) -> torch.Tensor:
    # dec_h_t: [B, 1, H], enc_outputs: [B, S, H], src_valid_mask: [B, S]
    # 1. Dot 打分: [B, 1, H] x [B, H, S] -> [B, 1, S]
    scores = torch.bmm(dec_h_t, enc_outputs.transpose(1, 2))
    scores = scores.masked_fill(~src_valid_mask.unsqueeze(1), float("-inf"))
    # 2. Softmax 归一化得到对齐权重: [B, 1, S]
    attn_weights = torch.softmax(scores, dim=-1)
    # 3. 加权求和得到上下文向量 c_t: [B, 1, H]
    context = torch.bmm(attn_weights, enc_outputs)
    # 4. 拼接 [c_t; h_t] 并合成 \tilde{h}_t: [B, 1, H]
    attn_hidden = torch.tanh(self.attn_combine(torch.cat([context, dec_h_t], dim=-1)))
    return attn_hidden
```

- **Luong 时序特点（先算 `dec_out_t`，再对齐）**：在 `forward` 与 `summarize_or_rewrite` 中，先执行 `dec_out_t, dec_h = self.decoder_rnn(...)` 拿到当前步解码器隐状态（`[B, 1, H]`），再把它作为查询传入 `_luong_step`。
- **Dot 打分与 `<pad>` 屏蔽**：通过 `torch.bmm(dec_h_t, enc_outputs.transpose(1, 2))` 计算当前解码状态与源端各位置的内积得分（`[B, 1, S]`），随后用 `src_valid_mask = src_x != pad_id` 将源端填充位设为 `-inf`，使 Softmax 后这些位置的注意力权重为 `0`。
- **上下文聚合与后置融合 $`\tilde{\mathbf{h}}_t`$**：用 `attn_weights` 对 `enc_outputs` 加权求和得到当前步动态上下文 `context`（即 $`\mathbf{c}_t`$），再与 `dec_h_t`（即 $`\mathbf{h}_t`$）拼接后经过 `self.attn_combine` 与 `torch.tanh`，得到 $`\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_c[\mathbf{c}_t; \mathbf{h}_t])`$ 送入 `self.out_proj` 预测下一个字符。

#### 3. 训练与推理循环的逐时间步推进（`forward` 与 `summarize_or_rewrite`）

- **训练阶段**：由于每个目标时间步 $`t`$ 都需要用当步刚算出的 `dec_out_t` 去和整段 `enc_outputs` 做点积打分并生成当步上下文，因此 `forward` 中把原本整段 `self.decoder_rnn(tgt_emb, dec_h0)` 改成了沿时间维 `for t in range(tgt_emb.size(1))` 逐步推进并收集 `attn_hiddens`。
- **推理阶段**：`summarize_or_rewrite` 在每一步自回归解码时，先拿 `out`（当前步隐状态）与 `enc_outputs`、`src_valid_mask` 算一次 `attn_out`，再用 `attn_out[:, -1, :]` 预测下一个字符 ID。

#### 4. 与原有朴素 Encoder-Decoder 架构的不同之处

| **对比维度**           | **原有朴素 Encoder-Decoder**                                 | **加入 Luong 注意力后的架构**                                |
| ---------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **编码器信息出口**     | `encode` 仅返回映射后的末端上下文初态 `dec_h0`（`[1, B, H]`），中间时间步状态不被解码器使用 | `encode` 除返回 `dec_h0` 外，还返回全部源端隐状态 `enc_outputs`（`[B, S, H]`）供每步检索 |
| **解码每步上下文来源** | 解码器仅靠自身递推隐状态与上一字符嵌入生成，整段生成期间没有按需对齐的动态 $`\mathbf{c}_t`$ | 解码器每一步都会根据当前隐状态 `dec_out_t` 动态打分、归一化并聚合出当步上下文 `context`（$`\mathbf{c}_t`$） |
| **无效源端位置处理**   | 源端 `<pad>` 只影响编码器循环步数/末端状态，解码步内无显式对齐掩码 | 显式构造 `src_valid_mask` 屏蔽源端 `<pad>` 得分，防止填充位干扰注意力权重 |
| **分类头输入特征**     | `out_proj` 直接接收 `decoder_rnn` 的原始输出 `dec_out` / `out[:, -1, :]` | `out_proj` 接收经 `attn_combine` 融合 `[context; dec_h_t]` 并 `tanh` 激活后的 `attn_hidden`（$`\tilde{\mathbf{h}}_t`$） |
| **解码前向计算粒度**   | 训练时 `forward` 可直接整段调用 `self.decoder_rnn(tgt_emb, dec_h0)` 一次性算完所有时间步 | 训练时需按时间步 `t` 逐步推进 `decoder_rnn` 并调用 `_luong_step` 现算每步注意力，时间步间循环调用次数增加 |

需要说明的是，虽然这版脚本已经让解码器具备了每步动态“回看”源序列的能力，但编码器与解码器底层依然是串行推进的 `nn.RNN`。



## Luong注意力

在 Luong 等人（2015）提出的注意力机制中，通常把**对齐范围与机制**分为 **Global** 与 **Local** 两大类（其中 Local 又分为单调中心与预测中心两种确定方式），把**对齐打分计算方式**分为 **Dot、General、Concat** 三种。



### 1. Luong 注意力有几种实现机制？

按**检索范围与对齐中心定位机制**，主要分为 **2 大机制（共 3 种常见对齐方式）**：

<img src="./images/Luong_Global_Local_Attention.jpeg" alt="Luong_Global_Local_Attention" style="zoom:43%;" />

1. Global Attention
   - **做法**：解码器先更新当前步隐状态 $`\mathbf{h}_t`$，随后与编码器**全部 $`S`$ 个源端位置**的隐状态 $`\{\bar{\mathbf{h}}_1, \dots, \bar{\mathbf{h}}_S\}`$ 计算相关性得分，经 Softmax 归一化后加权求和得到上下文向量 $`\mathbf{c}_t`$。
   - **特点**：视野完整、无遗漏，适合短句或存在明显跨语序长距离跳跃的场景；但序列变长时计算与显存开销随长度增长较大。
2. Local Attention
   - **做法**：不扫描全部 $`S`$ 个位置，而是先确定一个对齐中心位置 $`p_t`$，仅在半窗宽为 $`D`$ 的局部窗口 $`[p_t - D, p_t + D]`$ 内计算注意力（窗口长度最多为 $`2D+1`$），并常结合以 $`p_t`$ 为中心的高斯权重对窗口内得分/权重做调制。
   - **中心 $`p_t`$ 的两种常见确定方式**：
     - 单调对齐 ：直接令 $`p_t = t`$（假设源句与目标句对齐位置大致单调推进）。
     - 预测对齐 ：通过网络预测对齐中心 $`p_t = S \cdot \sigma\!\left(\mathbf{v}_p^{\top}\tanh(\mathbf{W}_p \mathbf{h}_t)\right)`$，使窗口中心能随当前解码状态动态调整。
   - **特点**：显著降低长序列全局对齐的计算量，但若跨语序跳跃超出窗口且 $`p_t`$ 定位不准，可能漏掉关键对齐词。

> **补充机制特征**：无论是 Global 还是 Local，Luong 注意力在解码步内都遵循“先更新 $`\mathbf{h}_t \to`$ 再打分算 $`\mathbf{c}_t \to`$ 最后拼接合成显式注意力隐藏状态 $`\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_c[\mathbf{c}_t; \mathbf{h}_t])`$”的流程，并在部分变体中结合 input-feeding 延续历史对齐信息。



### 2. Luong 注意力有几种计算方式？

在算出对齐权重 $`\alpha_{t,s}`$ 与上下文向量 $`\mathbf{c}_t = \sum_s \alpha_{t,s}\bar{\mathbf{h}}_s`$ 之前，Luong 针对**打分函数 $`\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s)`$** 给出了 **3 种核心计算方式**：



| **打分计算方式** | **公式**                                                     | **参数与非线性**                                    | **维度要求与计算特点**                                       |
| ---------------- | ------------------------------------------------------------ | --------------------------------------------------- | ------------------------------------------------------------ |
| 1. 点积          | $`\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) = \mathbf{h}_t^{\top}\bar{\mathbf{h}}_s`$ | 无额外打分参数，无 $`\tanh`$                          | 要求 $`\mathbf{h}_t`$ 与 $`\bar{\mathbf{h}}_s`$ 维度相同；直接内积，最轻量、最贴近矩阵乘 |
| 2. 通用 / 双线性 | $`\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) = \mathbf{h}_t^{\top}\mathbf{W}_a\bar{\mathbf{h}}_s`$ | 含可学习矩阵 $`\mathbf{W}_a`$，无 $`\tanh`$             | 可连接不同维度或学习线性映射；计算紧凑，利于批量矩阵乘法     |
| 3. 拼接 / 加性   | $`\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s) = \mathbf{v}_a^{\top}\tanh\!\left(\mathbf{W}_a[\mathbf{h}_t;\bar{\mathbf{h}}_s]\right)`$ | 含 $`\mathbf{W}_a`$、$`\mathbf{v}_a`$ 与 $`\tanh`$ 非线性 | 拼接后经非线性变换打分，表达灵活，但算子开销高于 Dot / General |

得到各候选位置的打分后，后续步骤统一为：

1. **归一化**：$`\alpha_{t,s} = \dfrac{\exp(\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_s))}{\sum_{s'} \exp(\operatorname{score}(\mathbf{h}_t, \bar{\mathbf{h}}_{s'}))}`$
2. **加权聚合**：$`\mathbf{c}_t = \sum_s \alpha_{t,s}\bar{\mathbf{h}}_s`$
3. **状态融合**：$`\tilde{\mathbf{h}}_t = \tanh\!\left(\mathbf{W}_c[\mathbf{c}_t; \mathbf{h}_t]\right)`$



### 3. 对齐方式与打分方式的组合

**从组合数学上看，3 种对齐方式（Global、Local-m 单调局部、Local-p 预测局部）与 3 种打分计算方式（Dot、General、Concat）确实能交叉出 $`3 \times 3 = 9`$ 种理论组合，但实际工程与论文实践中并不是“9 种平分秋色”，而是高度集中在少数主流搭配上。**



#### 9种可用组合

- **对齐范围与中心定位（3 种）**：
  1. **Global**（全局全序列对齐）
  2. **Local-m**（单调对齐局部窗口，$`p_t = t`$）
  3. **Local-p**（预测对齐局部窗口，$`p_t = S \cdot \sigma(\mathbf{v}_p^{\top}\tanh(\mathbf{W}_p\mathbf{h}_t))`$）
- **打分计算方式（3 种）**：
  1. **Dot**（$`\mathbf{h}_t^{\top}\bar{\mathbf{h}}_s`$）
  2. **General**（$`\mathbf{h}_t^{\top}\mathbf{W}_a\bar{\mathbf{h}}_s`$）
  3. **Concat**（$`\mathbf{v}_a^{\top}\tanh(\mathbf{W}_a[\mathbf{h}_t;\bar{\mathbf{h}}_s])`$）

在 Luong 等人（2015）的原始实验与后续 Seq2Seq 工程中，并不是把 9 种全部作为常规标配推广，而是围绕**对齐稳健性**与**矩阵计算效率**做了筛选。

#### 哪几种是主流？

1. **最主流的对齐范围：Global Attention（全局注意力）**
   - **为什么最主流**：无需额外预测窗口中心 $`p_t`$，也不会因为语序倒装或长距离跳跃（如主谓宾错位、状语前置/后置）而把关键源词关在局部窗口 $`[p_t - D, p_t + D]`$ 外面；在常规短中句或跨语序任务上更稳健、实现也最直接。
   - **Local-p vs. Local-m**：局部注意力主要作为长序列降开销的补充方案出现；其中 **Local-p** 比硬性假设 $`p_t = t`$ 的 **Local-m** 更有灵活性，但依赖中心预测的准确性，不如 Global 通用。
2. **最主流的打分计算方式：Dot 与 General**
   - **Dot（点积）**：当编码器与解码器隐状态维度一致时，直接内积 $`\mathbf{h}_t^{\top}\bar{\mathbf{h}}_s`$，无额外打分参数、计算最轻量、最贴近矩阵乘法，也是最常被当作“Luong 乘性/点积注意力”代表写法的一种。
   - **General（双线性）**：引入矩阵 $`\mathbf{W}_a`$ 计算 $`\mathbf{h}_t^{\top}\mathbf{W}_a\bar{\mathbf{h}}_s`$，在维度不一致或需要跨空间线性映射时非常实用，同样保持了纯矩阵乘的紧凑性。
   - **Concat** 虽在论文中并列给出，但由于要拼接后过线性层与 $`\tanh`$，算子相对更重，在追求乘性注意力效率的场景中通常不如 Dot / General 常用。
3. **实战中最常见的“黄金组合”**
   - **Global + Dot** 与 **Global + General** 是最典型、最主流的落地组合（兼顾全序列对齐容错性与矩阵计算紧凑性）；局部窗口则更多作为长句效率优化的针对性补充，而非默认首选。

#### 9 种交叉组合速览表

| **对齐方式 \ 打分方式**         | **Dot（点积）**                             | **General（双线性）**                     | **Concat（拼接前馈）**                             |
| ------------------------------- | ------------------------------------------- | ----------------------------------------- | -------------------------------------------------- |
| **Global（全局全序列）**        | **主流主力**：轻量紧凑、全量对齐无死角      | **主流主力**：支持跨维度/映射，矩阵乘友好 | 可用但较重：非线性表达强，算子开销高于 Dot/General |
| **Local-p（预测中心窗口）**     | 窗口化探索：降长句开销，依赖 $`p_t`$ 预测准度 | 窗口化探索：兼顾映射与局部窗口            | 较少默认用：窗口内再套非线性打分，复杂度偏高       |
| **Local-m（单调中心 $`p_t=t`$）** | 仅限强单调对齐场景，跨语序跳跃易丢对齐      | 仅限强单调对齐场景，实用边界较窄          | 最少使用：强单调假设与重打分组合性价比低           |
