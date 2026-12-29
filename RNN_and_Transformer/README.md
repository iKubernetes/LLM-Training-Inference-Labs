# NLP 模型架构演进与语言建模实践

本示例使用的模型演进（教学）路线图。

```mermaid
flowchart TD
    A[RNN] --> B[LSTM]
    A --> C[GRU]
    B --> D[BiLSTM]
    C --> E[BiGRU]
    A --> F[BiRNN]

    D --> G[Encoder-Decoder]
    E --> G
    F --> G

    G --> H[Encoder-Decoder + Bahdanau Attention]
    G --> I[Encoder-Decoder + Luong Attention]

    H --> J[Transformer Encoder-Decoder]
    I --> J

    J --> K[Encoder-Only]
    J --> L[Decoder-Only]

    style A fill:#dbeafe,stroke:#2563eb
    style G fill:#fef3c7,stroke:#d97706
    style H fill:#fce7f3,stroke:#db2777
    style I fill:#fce7f3,stroke:#db2777
    style J fill:#dcfce7,stroke:#16a34a
    style L fill:#ede9fe,stroke:#7c3aed
```

但需要注意，这只是一条**教学上的认知演进路线**，而非严格的技术发明时间线。事实上，并非所有模型都能直接放在同一个训练任务中进行公平比较。

| 模型                        | 文本分类 | 下一个 Token 预测 | 机器翻译     | 双向上下文理解   |
| --------------------------- | -------- | ----------------- | ------------ | ---------------- |
| RNN                         | ✓        | ✓                 | 可作为组件   | —                |
| LSTM                        | ✓        | ✓                 | 可作为组件   | —                |
| GRU                         | ✓        | ✓                 | 可作为组件   | —                |
| BiRNN                       | ✓        | 不宜直接使用      | 可作为编码器 | ✓                |
| BiLSTM                      | ✓        | 不宜直接使用      | 可作为编码器 | ✓                |
| BiGRU                       | ✓        | 不宜直接使用      | 可作为编码器 | ✓                |
| Encoder-Decoder             | 可改造   | 条件生成          | ✓            | 取决于编码器     |
| Encoder-Decoder + Attention | 可改造   | 条件生成          | ✓            | 取决于编码器     |
| Transformer Encoder-Decoder | 可改造   | 条件生成          | ✓            | ✓，编码器侧      |
| Transformer Encoder-Only    | ✓        | 不宜直接使用      | 可作为编码器 | ✓                |
| Transformer Decoder-Only    | ✓        | ✓                 | ✓            | 通常为因果上下文 |

尤其是 BiLSTM，如果直接用于标准的下一个 Token 预测任务，反向网络可能提前看到需要预测的答案，造成数据泄漏。因此，不能简单地设计一个任务，然后将所有模型依次替换，最后根据 Accuracy 排名。**更科学的方式是设计多条相互关联、各自具有可比性的实验主线。**

## 四大系列实验

整个项目可以围绕四种核心能力展开。

| 实验系列 | 核心任务           | 主要验证能力       | 教学目的                       |
| -------- | ------------------ | ------------------ | ------------------------------ |
| Series A | 序列记忆与长期依赖 | 信息记忆           | 为什么需要 LSTM/GRU            |
| Series B | 文本分类与语义理解 | 上下文理解         | 为什么需要双向网络             |
| Series C | 机器翻译与序列生成 | 序列转换、动态对齐 | 为什么需要注意力和 Transformer |
| Series D | 自回归语言建模     | 文本生成           | 为什么走向 Decoder-Only        |

表中四个系列之间具有明显的递进关系，具体如下图。

```mermaid
flowchart TD
    A["Series A<br/>序列记忆实验"]
    B["Series B<br/>文本理解实验"]
    C["Series C<br/>序列到序列实验"]
    D["Series D<br/>生成式语言模型实验"]

    A -->|"如何记住更远的信息？"| B
    B -->|"如何理解完整上下文？"| C
    C -->|"如何建立输入输出之间的关联？"| D

    A --- A1["RNN / LSTM / GRU"]
    B --- B1["BiRNN / BiLSTM / BiGRU<br/>Transformer Encoder"]
    C --- C1["Seq2Seq / Attention<br/>Transformer Encoder-Decoder"]
    D --- D1["RNN-LM / LSTM-LM / GRU-LM<br/>Transformer Decoder-Only"]

    style A fill:#dbeafe,stroke:#2563eb
    style B fill:#ccfbf1,stroke:#0d9488
    style C fill:#fef3c7,stroke:#d97706
    style D fill:#ede9fe,stroke:#7c3aed
```

如果将前面的 CNN 猫狗分类实验视为一次视觉模型架构演进实践，那么这里也同样可以将其视为一次完整的语言模型架构演进实践。

## Series A：从 RNN 到 LSTM/GRU

### 1. 实验目标

这一阶段暂时不需要真实自然语言语料。我们可先通过人工构造的序列，即可直观地观察以下问题。

- RNN 是否具有记忆能力？
- RNN 能够记住多远的信息？
- 序列变长后，为什么训练会变得困难？
- LSTM 的门控机制究竟改善了什么？
- GRU 能否用更少的参数取得相近的效果？
- 梯度裁剪能够解决哪些问题，又有哪些问题无法解决？

这是整个项目中非常重要的一组实验，因为真实自然语言存在大量干扰因素，很难单独验证长期依赖能力。

### 2. 实验数据集

可自行生成一个 **首字符记忆任务（First Token Recall）**。例如：

```
输入序列                         目标

A 7 2 5 8 3 1 ?                  A
B 4 8 1 2 9 6 ?                  B
C 3 1 8 7 4 2 ?                  C
D 9 6 2 1 3 8 ?                  D
```

其中：

- 第一个 Token 为需要记住的信息。
- 中间全部为随机干扰 Token。
- 最后的 `?` 表示要求模型给出答案。
- 标签为第一个 Token。
- 首字符从 10 个类别中均匀采样，随机猜测准确率为 10%。

然后，进一步不断增加序列长度，例如：

```
Length = 8
A 7 2 5 8 3 1 ?

Length = 16
A 7 2 5 8 3 1 4 6 2 9 5 3 7 8 ?

Length = 32
A ................................ ?

Length = 64
A ................................................................ ?

Length = 128
A ........................................................................ ?

Length = 256
A ........................................................................ ?
```

这就是一个非常干净的长期依赖能力验证任务。

### 3. 参与实验的网络结构

#### Experiment A01：Vanilla RNN

```mermaid
flowchart LR
    X1["A"] --> H1["RNN"]
    X2["7"] --> H2["RNN"]
    X3["2"] --> H3["RNN"]
    X4["..."] --> H4["RNN"]
    X5["?"] --> H5["RNN"]

    H1 --> H2 --> H3 --> H4 --> H5
    H5 --> FC["Linear"]
    FC --> Y["预测 A"]

    style H1 fill:#dbeafe
    style H2 fill:#dbeafe
    style H3 fill:#dbeafe
    style H4 fill:#dbeafe
    style H5 fill:#dbeafe
```

#### Experiment A02：LSTM

```mermaid
flowchart LR
    X1["A"] --> H1["LSTM"]
    X2["7"] --> H2["LSTM"]
    X3["2"] --> H3["LSTM"]
    X4["..."] --> H4["LSTM"]
    X5["?"] --> H5["LSTM"]

    H1 -->|"h₁"| H2
    H2 -->|"h₂"| H3
    H3 -->|"h₃"| H4
    H4 -->|"h₄"| H5

    H1 -->|"c₁"| H2
    H2 -->|"c₂"| H3
    H3 -->|"c₃"| H4
    H4 -->|"c₄"| H5

    H5 --> FC["Linear"]
    FC --> Y["预测 A"]

    style H1 fill:#dcfce7
    style H2 fill:#dcfce7
    style H3 fill:#dcfce7
    style H4 fill:#dcfce7
    style H5 fill:#dcfce7
```



#### Experiment A03：GRU

使用更新门和重置门进行信息控制，与 LSTM 进行效果、参数量和计算开销的对比。

### 4. 建议的统一参数

| 参数          | RNN          | LSTM         | GRU          |
| ------------- | ------------ | ------------ | ------------ |
| Embedding Dim | 32           | 32           | 32           |
| Hidden Size   | 64           | 64           | 64           |
| Num Layers    | 1            | 1            | 1            |
| Batch Size    | 128          | 128          | 128          |
| Learning Rate | 0.001        | 0.001        | 0.001        |
| Optimizer     | Adam         | Adam         | Adam         |
| Loss          | CrossEntropy | CrossEntropy | CrossEntropy |
| Epochs        | 20           | 20           | 20           |
| Gradient Clip | 1.0          | 1.0          | 1.0          |
| 训练样本数    | 20,000       | 20,000       | 20,000       |

每种模型分别在长度为 8、16、32、64、128、256 的序列上进行训练和测试，总计为18组基础实验。

### 5. 实验结果展示

建议自动生成如下结果表。

| 序列长度 | RNN Accuracy | LSTM Accuracy | GRU Accuracy |
| -------- | ------------ | ------------- | ------------ |
| 8        | 待实测       | 待实测        | 待实测       |
| 16       | 待实测       | 待实测        | 待实测       |
| 32       | 待实测       | 待实测        | 待实测       |
| 64       | 待实测       | 待实测        | 待实测       |
| 128      | 待实测       | 待实测        | 待实测       |
| 256      | 待实测       | 待实测        | 待实测       |

同时自动绘制：

- Accuracy vs. Sequence Length
- Loss vs. Epoch
- Gradient Norm vs. Time Step
- Training Time vs. Sequence Length
- GPU Memory vs. Sequence Length
- Parameter Count vs. Accuracy

这里尤其值得展示的是不同时间步隐藏状态的梯度。

```math
\left\lVert \frac{\partial \mathcal{L}}{\partial h_t} \right\rVert_2
```

它可以帮助我们观察最终的损失信号能否有效地传播至较早的时间步。

### 6. 本阶段预期形成的认知

> 循环结构赋予模型处理序列的能力，门控结构改善了模型选择、保留和遗忘信息的能力，但并未彻底解决长期依赖问题。

## Series B：从单向网络到双向网络

### 1. 实验目标

Series A 解决了信息能保留多远的问题。Series B中，我们开始研究另一个问题，也就是**一个位置的语义，是否同时受到其前文和后文的影响？**例如：

```
这部电影刚开始看起来非常无聊，
但是后半段的剧情实在太精彩了。
```

以及：

```
这部电影刚开始看起来非常精彩，
但是后半段的剧情实在太无聊了。
```

在文本分类任务中，可以使用完整句子，因此适合引入双向网络。

### 2. 推荐的数据集

| 数据集        | 语言 | 任务           | 推荐程度 |
| ------------- | ---- | -------------- | -------- |
| ChnSentiCorp  | 中文 | 情感二分类     | ★★★★★    |
| IMDB          | 英文 | 电影评论二分类 | ★★★★★    |
| SST-2         | 英文 | 情感二分类     | ★★★★     |
| AG News       | 英文 | 新闻四分类     | ★★★★     |
| THUCNews 子集 | 中文 | 新闻多分类     | ★★★★     |

建议主实验使用 ChnSentiCorp，扩展实验使用 IMDB。这样也可以将此前学习的猫狗二分类自然迁移到文本二分类。

| 对比维度 | 猫狗分类          | 文本情感分类            |
| -------- | ----------------- | ----------------------- |
| 原始数据 | 图片              | 文本                    |
| 预处理   | Resize、Normalize | Tokenization、Padding   |
| 输入表示 | 像素张量          | Token ID                |
| 特征表示 | CNN 特征图        | Embedding、Hidden State |
| 特征提取 | CNN               | RNN/LSTM/GRU            |
| 分类头   | Linear            | Linear                  |
| 损失函数 | CrossEntropyLoss  | CrossEntropyLoss        |
| 评估指标 | Accuracy、F1      | Accuracy、F1            |

### 3. 实验演进顺序

| 编号 | 实验名称                     | 核心变化               |
| ---- | ---------------------------- | ---------------------- |
| B00  | TF-IDF + Logistic Regression | 传统机器学习基线       |
| B01  | Embedding + Mean Pooling     | 忽略词序的神经网络基线 |
| B02  | RNN                          | 引入顺序信息           |
| B03  | LSTM                         | 引入长期记忆           |
| B04  | GRU                          | 简化门控机制           |
| B05  | BiRNN                        | 引入双向上下文         |
| B06  | BiLSTM                       | 双向长期记忆           |
| B07  | BiGRU                        | 双向门控网络           |
| B08  | BiLSTM + Attention Pooling   | 动态选择重要信息       |
| B09  | Transformer Encoder          | 全局自注意力建模       |

其中，B09 可以在学完 Transformer 后再回来补做。

### 4. 单向与双向网络结构对比

#### 单向 LSTM

```mermaid
flowchart LR
    X1["马哥"] --> A["LSTM"]
    X2["出品"] --> B["LSTM"]
    X3["必属"] --> C["LSTM"]
    X4["精品"] --> D["LSTM"]

    A --> B --> C --> D
    D --> E["Linear"]
    E --> F["情感分类"]
```

#### 双向 LSTM

```mermaid
flowchart TB
    subgraph Forward["前向 LSTM"]
        direction LR
        F1["h₁ →"] --> F2["h₂ →"] --> F3["h₃ →"] --> F4["h₄ →"]
    end

    subgraph Input["输入序列"]
        direction LR
        X1["马哥"]
        X2["出品"]
        X3["必属"]
        X4["精品"]
    end

    subgraph Backward["反向 LSTM"]
        direction RL
        B4["← h₄"] --> B3["← h₃"] --> B2["← h₂"] --> B1["← h₁"]
    end

    X1 --> F1
    X2 --> F2
    X3 --> F3
    X4 --> F4

    X1 --> B1
    X2 --> B2
    X3 --> B3
    X4 --> B4

    F4 --> C["Concat"]
    B1 --> C
    C --> D["Linear"]
    D --> E["情感分类"]

    style C fill:#fef3c7
    style E fill:#dcfce7
```



### 5. 建议的训练参数

| 参数                | 建议值                         |
| ------------------- | ------------------------------ |
| Tokenizer           | 中文字符级，后续扩展为子词级   |
| Vocabulary Size     | 由训练集构建，设置上限         |
| Max Sequence Length | 256                            |
| Embedding Dim       | 128                            |
| Hidden Size         | 128                            |
| Num Layers          | 1                              |
| Dropout             | 0.3，应用于 Embedding 或分类头 |
| Batch Size          | 64                             |
| Epochs              | 10                             |
| Optimizer           | AdamW                          |
| Learning Rate       | 0.001                          |
| Early Stopping      | Patience = 3                   |

### 6. 如何证明双向网络的价值？

仅通过情感分类，未必能明确地证明双向网络更好。因为单向 LSTM 在读取完整句子后，其最终隐藏状态也有机会包含整个句子的信息。所以，可以在这一系列中额外增加一个非常有教学价值的任务，那就是序列标注。

### 7. Series B-Extra：序列标注

使用命名实体识别（NER）或专门构造的上下文消歧任务。例如：

```
苹果发布了新款手机。
苹果富含多种维生素。
```

对应的标注可以是：

| Token | 句子一 | 句子二 |
| ----- | ------ | ------ |
| 苹    | B-ORG  | O      |
| 果    | I-ORG  | O      |

对于严格的单向网络，在处理到“苹果”时，两句话的可见前缀完全一致，无法依赖后文进行区分。双向网络则可以利用后续的“发布了新款手机”和“富含多种维生素”。这比单纯比较情感分类准确率更能够揭示双向网络的价值。

### 8. 本阶段预期形成的认知

> 当任务允许访问完整输入序列时，双向网络能够使每个位置的表示同时包含前文和后文的信息，从而改善上下文相关的语义理解。

## Series C：从 Encoder-Decoder 到 Transformer

这是整个项目中**最值得投入精力建设的一组实验**，它能够完整地串联此前讨论过的 Seq2Seq、Bahdanau Attention、Luong Attention 和标准 Transformer。

### 1. 实验目标

统一使用机器翻译任务，逐步改变网络架构。例如：

```
Source:
马哥出品，必属精品。

Target:
From MageEdu, Excellence Guaranteed.
```

让模型学习条件概率 $P(Y\mid X)$。按概率链式法则展开可得

```math
P(Y\mid X) = \prod_{t=1}^{T_y} P(y_t\mid y_{1:t-1},X)
```

其中，$y_{1:t-1}$ 表示第 $t$ 步之前的全部目标 Token。当 $t=1$ 时，目标前缀为空。所有模型都围绕同一个条件生成目标展开。

### 2. 推荐的数据集

| 数据集                   | 特点               | 用途           |
| ------------------------ | ------------------ | -------------- |
| 自行生成的数字翻译数据集 | 规则明确、训练快速 | 原理验证       |
| 自行生成的日期转换数据集 | 存在重排和格式转换 | 对齐机制验证   |
| Multi30k 德英平行语料    | 规模较小           | 经典翻译教学   |
| OPUS 中英平行语料子集    | 真实语言环境       | 中文教学主实验 |
| Tatoeba 中英平行语料     | 短句为主           | 快速训练与演示 |
| WMT 中英语料子集         | 复杂度较高         | 进阶实验       |

建议这一系列采用两级实验数据集。

#### 第一级：合成数据集

例如数字翻译与顺序重排。

```
三 五 八 二
three five eight two

六 一 九 四
six one nine four

七 二 五 三
three five two seven
```

其中正序翻译和逆序翻译应作为独立任务，或者在输入中增加任务标识。

也可以采用日期格式转换：

```
2026年12月29日
December 29, 2026

2025年03月18日
March 18, 2025
```

这种任务具有以下优势：

- 可以自动生成大量数据。
- 不需要人工标注。
- 可以自由控制输入序列长度。
- 可以精确验证输出是否完全正确。
- 可以直观展示 Attention 的对齐关系。
- 可以缩短训练时间。

#### 第二级：真实中英机器翻译数据集

建议初期选取经过清洗的 50,000～100,000 组中英平行句对，统一存储为 JSONL 格式。

```
{"src":"马哥出品，必属精品。","tgt":"From MageEdu, Excellence Guaranteed."}
{"src":"我喜欢学习人工智能。","tgt":"I like studying artificial intelligence."}
{"src":"今天天气很好。","tgt":"The weather is nice today."}
```

固定训练集、验证集和测试集，并让所有参与比较的模型共享。

### 3. 完整的架构演进实验

| 编号 | Encoder     | Decoder     | Attention     | 核心验证问题          |
| ---- | ----------- | ----------- | ------------- | --------------------- |
| C01  | RNN         | RNN         | 无            | 最小 Seq2Seq 能否工作 |
| C02  | GRU         | GRU         | 无            | 门控机制的价值        |
| C03  | LSTM        | LSTM        | 无            | 长期记忆的价值        |
| C04  | BiLSTM      | LSTM        | 无            | 双向编码的价值        |
| C05  | BiLSTM      | LSTM        | Bahdanau      | 动态上下文的价值      |
| C06  | BiLSTM      | LSTM        | Luong Dot     | 点积注意力            |
| C07  | BiLSTM      | LSTM        | Luong General | 可学习的乘性打分      |
| C08  | Transformer | Transformer | Multi-Head    | 自注意力与并行计算    |

还可以增加一个 C09，使用更深或更宽的 Transformer，观察模型规模变化带来的影响。

### 4. Experiment C01～C04：朴素 Encoder-Decoder

```mermaid
flowchart TD
    subgraph EN["Encoder"]
        direction LR
        A["马哥"] --> B["出品"] --> C["必属"] --> D["精品"]
    end

    D --> V["固定长度上下文向量 c"]

    subgraph DE["Decoder"]
        direction LR
        E["From"] --> F["MageEdu"] --> G["Excellence"] --> H["Guaranteed"]
    end

    V --> E

    style EN fill:#eff6ff,stroke:#2563eb
    style DE fill:#f0fdf4,stroke:#16a34a
    style V fill:#fee2e2,stroke:#dc2626
```

这一阶段重点验证固定长度上下文向量的信息瓶颈。建议将测试集按源序列长度分桶。

| 源序列长度 | RNN Seq2Seq | GRU Seq2Seq | LSTM Seq2Seq | BiLSTM Seq2Seq |
| ---------- | ----------- | ----------- | ------------ | -------------- |
| 1～10      | 待实测      | 待实测      | 待实测       | 待实测         |
| 11～20     | 待实测      | 待实测      | 待实测       | 待实测         |
| 21～30     | 待实测      | 待实测      | 待实测       | 待实测         |
| 31～40     | 待实测      | 待实测      | 待实测       | 待实测         |
| 41～50     | 待实测      | 待实测      | 待实测       | 待实测         |

通过观察不同长度下的翻译效果，引出下面的问题：

**如果输入序列越来越长，仅靠一个固定长度的向量，是否足以保留全部翻译所需的信息？**

### 5. Experiment C05：Bahdanau Attention

保留 Encoder 每个时间步的隐藏状态。

```math
H=(h_1,h_2,\ldots,h_{T_x})
```

Decoder 在生成每个目标 Token 时，重新计算当前所需要的上下文向量。

```math
e_{t,i} = v_a^\top \tanh(W_ss_{t-1}+W_hh_i)
```

```math
\alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{j=1}^{T_x}\exp(e_{t,j})}
```

```math
c_t=\sum_i\alpha_{t,i}h_i
```

```mermaid
flowchart TD
    subgraph EN["Encoder 隐藏状态"]
        direction LR
        H1["h₁<br/>马哥"]
        H2["h₂<br/>出品"]
        H3["h₃<br/>必属"]
        H4["h₄<br/>精品"]
    end

    H1 --> ATT
    H2 --> ATT
    H3 --> ATT
    H4 --> ATT

    S["上一时刻 Decoder 状态"] --> ATT["Bahdanau Attention"]

    ATT --> W["Softmax 注意力权重"]
    W --> C["动态上下文向量 cₜ"]
    C --> D["Decoder"]
    S --> D
    D --> Y["当前目标 Token"]

    style ATT fill:#fef3c7,stroke:#d97706
    style C fill:#dcfce7,stroke:#16a34a
```

此时，实验中最有价值的输出之一就是注意力热力图。以下为说明机制的示意权重，并非实际训练结果。

| 目标 \ 源  | 马哥     | 出品     | 必属     | 精品     |
| ---------- | -------- | -------- | -------- | -------- |
| From       | 0.15     | **0.70** | 0.10     | 0.05     |
| MageEdu    | **0.85** | 0.10     | 0.03     | 0.02     |
| Excellence | 0.02     | 0.03     | 0.10     | **0.85** |
| Guaranteed | 0.03     | 0.07     | **0.75** | 0.15     |

通过实际训练得到的注意力矩阵，学员可以观察：

- 生成不同目标 Token 时，源序列的权重如何变化。
- 模型如何处理不同语言之间的词序差异。
- 长句翻译中是否存在信息遗漏。
- 是否出现重复翻译和对齐异常。

需要提醒学员，注意力权重可以辅助观察模型的信息聚合行为，但不能直接视为模型作出预测的完整因果解释。

### 6. Experiment C06～C07：Luong Attention

在相同的编码器和解码器基础上，对比不同的注意力打分函数。

| 注意力机制    | 打分函数                   | 特点             |
| ------------- | -------------------------- | ---------------- |
| Bahdanau      | vᵀ tanh(Wₛ s + Wₕ h) | 加性注意力       |
| Luong Dot     | sᵀ h               | 直接点积         |
| Luong General | sᵀ W h              | 可学习的线性变换 |
| Luong Concat  | vᵀ tanh(W[s; h])    | 拼接后非线性变换 |

四种打分函数的完整公式如下，其中 $s$ 表示解码器查询状态，$h$ 表示编码器隐藏状态。

```math
\begin{aligned}
\text{Bahdanau}\quad & v^\top\tanh(W_ss+W_hh) \\
\text{Luong Dot}\quad & s^\top h \\
\text{Luong General}\quad & s^\top Wh \\
\text{Luong Concat}\quad & v^\top\tanh(W[s;h])
\end{aligned}
```

这里建议设计两种实验模式：

- **经典架构模式**，分别实现 Bahdanau 和 Luong 的典型计算流程。
- **控制变量模式**，固定查询状态的来源、上下文注入位置和其他结构，仅替换打分函数。

因为经典 Bahdanau 和 Luong 之间的差异还包括计算时机和上下文向量的使用方式。

同时，使用双向编码器时，需要处理 Encoder 输出维度与 Decoder 隐藏状态维度不一致的问题，尤其是 Luong Dot。

### 7. Experiment C08：Transformer Encoder-Decoder

```mermaid
flowchart TD
    X["源序列"] --> XE["Embedding + Position"]

    subgraph EN["Transformer Encoder × N"]
        E1["Multi-Head Self-Attention"]
        E2["Add & Norm"]
        E3["Feed Forward Network"]
        E4["Add & Norm"]

        E1 --> E2 --> E3 --> E4
    end

    XE --> E1

    Y["右移后的目标序列"] --> YE["Embedding + Position"]

    subgraph DE["Transformer Decoder × N"]
        D1["Masked Multi-Head Self-Attention"]
        D2["Add & Norm"]
        D3["Cross-Attention"]
        D4["Add & Norm"]
        D5["Feed Forward Network"]
        D6["Add & Norm"]

        D1 --> D2 --> D3 --> D4 --> D5 --> D6
    end

    YE --> D1
    E4 -->|"Key / Value"| D3

    D6 --> FC["Linear"]
    FC --> OUT["目标词表 Logits"]

    style EN fill:#eff6ff,stroke:#2563eb
    style DE fill:#f0fdf4,stroke:#16a34a
    style D3 fill:#fef3c7,stroke:#d97706
```



建议使用一个小型 Transformer，从零开始训练。

| 参数                | 建议值          |
| ------------------- | --------------- |
| d_model             | 256             |
| nhead               | 4               |
| Encoder Layers      | 3               |
| Decoder Layers      | 3               |
| FFN Dimension       | 1024            |
| Dropout             | 0.1             |
| Max Sequence Length | 128             |
| Batch Size          | 64              |
| Optimizer           | AdamW           |
| Peak Learning Rate  | 0.0003          |
| Warmup              | 总训练步数的 5% |
| Label Smoothing     | 0.1             |
| Epochs              | 20～30          |

这些参数作为初始配置，后续根据验证集表现调整。这一阶段重点比较两个维度。

**第一，模型效果**

- 翻译是否准确。
- 是否能够更好地处理长句。
- 是否出现重复生成。
- 是否出现信息遗漏。
- 是否能够处理较复杂的词序变化。

**第二，计算效率**

- 每个 Epoch 的训练时间。
- 每秒处理的 Token 数。
- GPU 利用率。
- 峰值显存占用。
- 不同序列长度下的吞吐变化。



## Series D：从 RNN Language Model 到 Decoder-Only

前面三个系列分别研究了记忆、理解和条件生成。这一阶段正式进入现代大语言模型最重要的基础训练任务——**自回归语言建模（Autoregressive Language Modeling）**。

### 1. 统一训练任务

让所有参与实验的模型完成下一个 Token 预测。以字符级切分为例：

```
原始语料：

马哥出品，必属精品。
```

构造训练样本：

```
Input:
<BOS> 马 哥 出 品 ， 必 属 精 品 。

Target:
马 哥 出 品 ， 必 属 精 品 。 <EOS>
```

用 $x_{1:t-1}$ 表示前 $t-1$ 个 Token，约定 $t=1$ 时前缀为空。所有模型学习相同的目标：

```math
P(x_1,x_2,\ldots,x_T) = \prod_{t=1}^{T} P(x_t\mid x_{1:t-1})
```

损失函数：

```math
\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t\mid x_{1:t-1})
```

### 2. 实验演进

| 编号 | 模型                     | 核心机制                     |
| ---- | ------------------------ | ---------------------------- |
| D00  | Bigram Language Model    | 基于相邻 Token 的统计依赖    |
| D01  | N-gram Language Model    | 固定长度上下文               |
| D02  | MLP Language Model       | 固定窗口神经语言模型         |
| D03  | RNN Language Model       | 递归隐藏状态                 |
| D04  | LSTM Language Model      | 门控长期记忆                 |
| D05  | GRU Language Model       | 简化门控记忆                 |
| D06  | Transformer Decoder-Only | 因果自注意力                 |
| D07  | MiniGPT                  | 多层、多头、小规模生成式模型 |
| D08  | 现代化 MiniGPT           | RoPE、RMSNorm、SwiGLU 等     |

其中 D06 和 D07 本质上属于同一架构家族，一个用于展示最小机制，一个用于验证模型扩展。

### 3. 推荐的数据集

| 数据集               | 语言       | 实验用途           |
| -------------------- | ---------- | ------------------ |
| Tiny Shakespeare     | 英文       | 最小语言模型训练   |
| WikiText-2           | 英文       | 标准小规模语言建模 |
| TinyStories 子集     | 英文       | 观察生成连贯性     |
| 中文唐诗语料         | 中文       | 字符级生成         |
| 中文维基百科清洗子集 | 中文       | 通用中文语言建模   |
| Linux/SRE 技术语料   | 中文及英文 | 领域语言建模扩展   |

根据课程的最终目标，我们还会增加一套 **Linux/SRE 领域语言模型实验**。例如使用自有或获得授权的以下语料：

- Linux 技术文档。
- Nginx 配置说明。
- Kubernetes 技术文档。
- MySQL 运维手册。
- Redis 运维手册。
- Prometheus 告警规则说明。
- 运维故障处理 Runbook。
- 脱敏后的运维日志与故障报告。

这样可帮助我们观察一个小型语言模型能否逐渐学会技术语料中的表达形式、常见术语和局部关联。例如：

```
Prompt:
当 Nginx 返回 502 错误时，首先应该检查

Generated:
......
```

这也可以为后续领域继续预训练、SFT 和 AgenticOps 课程建立联系。不过，从零训练的小模型可能只能学到文体和局部统计规律，不能将其生成的故障处理建议直接视为可靠的运维知识。

### 4. Decoder-Only 模型结构

```mermaid
flowchart TD
    A["Token IDs"] --> B["Token Embedding"]
    B --> C["位置表示"]

    subgraph BLOCK["Decoder Block × N"]
        D["LayerNorm"]
        E["Causal Multi-Head Self-Attention"]
        F["Residual Add"]
        G["LayerNorm"]
        H["Feed Forward Network"]
        I["Residual Add"]

        D --> E --> F --> G --> H --> I
        F --> I
    end

    C --> D
    C --> F

    I --> J["Final LayerNorm"]
    J --> K["LM Head"]
    K --> L["Vocabulary Logits"]
    L --> M["Next Token Prediction"]

    style BLOCK fill:#eff6ff,stroke:#2563eb
    style E fill:#fef3c7,stroke:#d97706
    style M fill:#dcfce7,stroke:#16a34a
```



### 5. 三个规模的 MiniGPT

| 参数            | MiniGPT-Tiny | MiniGPT-Small | MiniGPT-Medium |
| --------------- | ------------ | ------------- | -------------- |
| Vocabulary Size | 8,000        | 8,000         | 8,000          |
| Context Length  | 128          | 256           | 512            |
| d_model         | 128          | 256           | 512            |
| Attention Heads | 4            | 4             | 8              |
| Layers          | 2            | 4             | 8              |
| FFN Dimension   | 512          | 1024          | 2048           |
| 参数量约        | 1.44M        | 5.28M         | 29.6M          |
| 用途            | 原理验证     | 课堂主实验    | 进阶实验       |

参数量按标准两层 FFN、可学习绝对位置嵌入、输入输出权重共享进行近似估算。这一系列还能进一步回答：

- 模型参数量增加，效果是否一定更好？
- 训练数据量不足时，大模型会出现什么现象？
- 上下文窗口扩大后，模型是否真的能够利用更远的信息？
- 显存占用和计算量如何随模型规模变化？
- 为什么训练可以并行，而自回归生成仍然需要逐步进行？

## 如何设计科学、可信的评估体系？

这是整个项目能否成功的关键。我们可以将评价指标分为五个维度。

### 1. 模型效果

| 任务         | 核心指标           | 辅助指标                      |
| ------------ | ------------------ | ----------------------------- |
| 序列记忆     | Accuracy           | Exact Match                   |
| 文本分类     | Accuracy、Macro-F1 | Precision、Recall             |
| 命名实体识别 | Entity-level F1    | Precision、Recall             |
| 合成序列转换 | Exact Match        | Token Accuracy                |
| 机器翻译     | BLEU、chrF         | 长度比、遗漏率                |
| 语言建模     | Perplexity         | Cross-Entropy、Top-k Accuracy |

尤其要注意，语言模型并不适合仅依赖 Accuracy 评价。

困惑度（Perplexity，PPL）为：

```math
\mathrm{PPL} = \exp\left( -\frac{1}{N} \sum_{t=1}^{N} \ln P_\theta(x_t\mid x_{1:t-1}) \right)
```

在相同测试语料、相同 Tokenizer 和相同评估协议下，通常 PPL 越低越好。不同 Tokenizer 下的 PPL 不宜直接比较。

### 2. 长距离依赖能力

建议专门输出序列长度分桶报告。

| Model       | 1～16 | 17～32 | 33～64 | 65～128 | 129～256 |
| ----------- | ----- | ------ | ------ | ------- | -------- |
| RNN         | —     | —      | —      | —       | —        |
| LSTM        | —     | —      | —      | —       | —        |
| GRU         | —     | —      | —      | —       | —        |
| Transformer | —     | —      | —      | —       | —        |

这张表往往比单一的总体平均分更有价值。

### 3. 计算效率

| 指标                | 含义                  |
| ------------------- | --------------------- |
| Parameters          | 模型参数量            |
| Model Size          | 模型权重文件大小      |
| Training Time       | 总训练耗时            |
| Time per Epoch      | 单轮训练耗时          |
| Samples/s           | 每秒处理样本数        |
| Tokens/s            | 每秒处理有效 Token 数 |
| Peak GPU Memory     | 峰值显存              |
| GPU Utilization     | GPU 利用率            |
| Inference Latency   | 推理延迟              |
| Generation Tokens/s | 自回归生成速度        |

### 4. 训练稳定性

- Training Loss。
- Validation Loss。
- 梯度范数。
- 梯度消失情况。
- 梯度爆炸情况。
- 梯度裁剪的触发频率。
- 收敛所需步数。
- 不同随机种子下的结果波动。
- 过拟合程度。

### 5. 定性分析

同一组测试样本必须让不同模型分别进行推理。例如机器翻译实验，自动生成如下对比报告。

| 项目         | 内容                                 |
| ------------ | ------------------------------------ |
| Source       | 马哥出品，必属精品。                 |
| Reference    | From MageEdu, Excellence Guaranteed. |
| RNN Seq2Seq  | 实际模型输出                         |
| LSTM Seq2Seq | 实际模型输出                         |
| Bahdanau     | 实际模型输出                         |
| Luong        | 实际模型输出                         |
| Transformer  | 实际模型输出                         |

语言模型则使用同一组 Prompt，对比不同模型生成的文本。这些输出必须来自真实训练后的模型，不能预先编写符合预期的生成结果。



## 如何保证不同模型之间的公平性？

这一点非常容易被忽略。例如，假设输入维度和隐藏层维度均为 128，按照 PyTorch 单层循环网络默认包含两组偏置的配置计算，不含 Embedding 和输出层。

| 模型   | 循环层参数量 | 相对 RNN |
| ------ | ------------ | -------- |
| RNN    | 33,024       | 1 倍     |
| GRU    | 99,072       | 3 倍     |
| LSTM   | 132,096      | 4 倍     |
| BiRNN  | 66,048       | 2 倍     |
| BiGRU  | 198,144      | 6 倍     |
| BiLSTM | 264,192      | 8 倍     |

因此，即便所有模型使用相同的 Hidden Size，模型容量也存在显著差异。建议提供三种独立的比较模式。

### 模式一：相同结构维度

```
comparison_mode: same_dimensions

embedding_dim: 128
hidden_size: 128
num_layers: 1
```

用于观察在相同隐藏层宽度下，不同架构的效果与开销。

### 模式二：相近参数规模

```
comparison_mode: matched_parameters

target_parameters: 1000000
tolerance: 0.05
```

通过调整隐藏层维度和层数，使各模型总参数量尽量接近。

适合研究架构本身的参数利用效率。

### 模式三：相同计算预算

```
comparison_mode: fixed_budget

max_training_minutes: 30
```

在同一硬件和相同训练时间下，比较各模型最终取得的效果。

这种模式对 AI Infra 和工程实践尤其有意义。

此外，还需要统一以下条件：

| 控制变量       | 要求           |
| -------------- | -------------- |
| 数据集         | 相同           |
| 数据划分       | 相同           |
| Tokenizer      | 同一任务内相同 |
| 数据清洗       | 相同           |
| 测试样本       | 相同           |
| 随机种子       | 至少 3 组      |
| 评估方式       | 相同           |
| 解码策略       | 相同           |
| 硬件环境       | 相同           |
| 超参数调优预算 | 尽量相同       |

不同架构允许采用各自适合的学习率和优化策略，同时记录完整配置。

最终报告建议给出均值和标准差：

```math
\text{Score}=\mu\pm\sigma
```

这样才能避免将某一次随机初始化带来的优势误判为架构优势。
