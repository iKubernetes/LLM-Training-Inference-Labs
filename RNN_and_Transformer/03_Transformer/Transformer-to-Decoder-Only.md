# 从标准 Transformer 到 Decoder-Only

标准 Transformer 已经通过 Encoder–Decoder 架构解决了序列到序列（Seq2Seq）的转换问题。为什么后来的 GPT、LLaMA、Qwen、DeepSeek 等大语言模型，普遍采用 Decoder-Only 架构？去掉整个 Encoder 和 Cross-Attention 之后，模型如何理解输入，完成翻译、推理、编程和问答？

要理解这个问题，需要从模型架构、学习目标、训练数据、任务统一、规模扩展和推理工程六个方面来分析。

**当自然语言处理的目标从完成特定的序列转换任务，逐渐扩展到学习通用的语言概率分布时，Decoder-Only 架构与自回归语言建模目标之间表现出了很好的适配性。** 不过，标准 Transformer 的发展并非只有 Decoder-Only 这一条路线。

## 一、Transformer 架构的三条演进路线

2017 年，Google 团队在 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 中提出了标准 Transformer 架构，其最初的主要应用场景是机器翻译。此后，围绕 Transformer 的编码器和解码器，逐渐形成了三条主要的技术路线。

```mermaid
flowchart TD
    A["2017 · Transformer<br/>Encoder–Decoder"]
    A --> B["Encoder-Only<br/>仅编码器架构"]
    A --> C["Encoder–Decoder<br/>编码器与解码器架构"]
    A --> D["Decoder-Only<br/>仅解码器架构"]
    B --> B1["BERT · 2018"]
    B1 --> B2["RoBERTa"] --> B3["DeBERTa"]
    C --> C1["T5 · 2019"]
    C1 --> C2["BART / mT5"] --> C3["FLAN-T5"]
    D --> D1["GPT-1 · 2018"]
    D1 --> D2["GPT-2 · 2019"] --> D3["GPT-3 · 2020"]
    D3 --> D4["LLaMA / Qwen / DeepSeek"]
    B3 --> E["语言理解与表示学习"]
    C3 --> F["条件生成与序列转换"]
    D4 --> G["通用自回归语言建模"]
    style A fill:#dbeafe,stroke:#2563eb,color:#111827
    style B fill:#dcfce7,stroke:#16a34a,color:#111827
    style C fill:#fef3c7,stroke:#d97706,color:#111827
    style D fill:#ede9fe,stroke:#7c3aed,color:#111827
```

图中表示技术路线及代表性模型，不表示各模型之间存在严格的直接继承关系。

| 对比维度 | Encoder-Only | Encoder–Decoder | Decoder-Only |
|---|---|---|---|
| 典型代表 | BERT | T5、BART | GPT、LLaMA、Qwen |
| 编码器 | 有 | 有 | 无独立编码器 |
| 解码器 | 无 | 有 | 有，经过结构调整 |
| 双向自注意力 | 有 | 编码器中有 | 标准因果版本没有 |
| 因果自注意力 | 通常没有 | 解码器中有 | 有 |
| 交叉注意力 | 无 | 有 | 通常没有 |
| 典型预训练目标 | MLM | 去噪重建、条件生成 | CLM |
| 核心能力倾向 | 上下文表示学习 | 序列转换 | 自回归生成 |
| 典型应用 | 分类、检索、向量表示 | 翻译、摘要、文本转换 | 对话、生成、编程、推理 |

- **MLM**（Masked Language Modeling）指掩码语言建模。
- **CLM**（Causal Language Modeling）指因果语言建模。
- **Seq2Seq**（Sequence-to-Sequence）指序列到序列。

这些是各架构的典型用途，并不严格限定其能力边界。

## 二、标准 Transformer 为什么需要 Encoder 和 Decoder？

要理解为什么能够去掉 Encoder，首先得回顾 Encoder 原来承担了什么职责。仍然使用前面教程中的翻译示例。

| 类型 | 内容 |
|---|---|
| 源序列 X | 马哥出品，必属精品。 |
| 目标序列 Y | MageEdu guarantees quality. |

### 2.1 Encoder 负责源序列的上下文编码

Encoder 接收中文原文，经过多层双向自注意力和前馈网络，得到源序列的上下文化表示。

$$
H=\mathrm{Encoder}(X)
$$

假设源序列长度为 $S$，隐藏维度为 $D$，则忽略 Batch 维度后，有

$$
H\in\mathbb{R}^{S\times D}
$$

每一个源 Token 都有机会读取其他所有有效源 Token 的信息。

### 2.2 Decoder 负责目标序列的条件生成

Decoder 在生成每一个目标 Token 时，需要使用目标序列前缀和 Encoder 提供的源序列表示。因此，标准 Decoder 的每一层都安排了两次注意力计算。

| 注意力机制 | 读取对象 | 解决的问题 |
|---|---|---|
| Masked Self-Attention | 目标序列前缀 | 此前已经生成了什么？ |
| Cross-Attention | Encoder 输出 | 原文提供了哪些相关信息？ |

```mermaid
flowchart BT
    subgraph ENC["Encoder"]
        A["马哥出品，必属精品。"] --> B["Embedding + Position"]
        B --> C["双向自注意力"] --> D["FFN"]
        D --> E["源序列上下文表示 H"]
    end
    subgraph DEC["Decoder"]
        F["BOS MageEdu guarantees"] --> G["Embedding + Position"]
        G --> H["因果自注意力"] --> I["交叉注意力"]
        I --> J["FFN"] --> K["Linear + Softmax"] --> L["quality"]
    end
    E -->|"提供 K、V 的输入"| I
    style E fill:#dcfce7,stroke:#16a34a,color:#111827
    style H fill:#dbeafe,stroke:#2563eb,color:#111827
    style I fill:#fef3c7,stroke:#d97706,color:#111827
    style L fill:#ede9fe,stroke:#7c3aed,color:#111827
```

为突出主要路径，图中省略了残差连接、LayerNorm 和多层堆叠。训练时，目标前缀可由参考译文构造；推理时，前缀来自已经生成的词元。

从数学上看，这个模型学习的是给定源序列 $X$ 时，目标序列 $Y$ 的条件概率分布。下文用 $y_{1:t-1}$ 表示第 t 个词元之前的前缀。

$$
P(Y\mid X)=\prod_{t=1}^{T}P(y_t\mid y_{1:t-1},X)
$$

例如，预测 quality 时需要计算

$$
P(\text{quality}\mid\text{MageEdu guarantees},X)
$$

**既然生成一个目标 Token 时，既需要原文，又需要已经生成的译文，能不能将这两部分信息直接放在同一个序列中，让一次自注意力计算同时读取它们？**

## 三、第一次重大简化：将两个序列合并为一个序列

在标准 Transformer 中，源序列和目标序列分别从两个不同的输入入口进入模型。

```mermaid
flowchart LR
    A["源序列 X"] --> B["Encoder"]
    C["目标序列前缀"] --> D["Decoder"]
    B -->|"Cross-Attention"| D
    D --> E["预测下一个目标 Token"]
```

### 3.1 将输入与输出组织为连续文本

可以把翻译任务写成一段连续文本。

```text
请将下列中文翻译成英文：
马哥出品，必属精品。
英文翻译：
MageEdu guarantees quality.
```

也可以使用特殊 Token 标记不同区域。

```text
<BOS> 马哥出品，必属精品。 <SEP> MageEdu guarantees quality. <EOS>
```

经过分词以后，假设得到如下序列。

| 位置 | Token | 所属区域 |
|---:|---|---|
| 0 | `<BOS>` | 开始标记 |
| 1 | 马哥 | 输入 |
| 2 | 出品 | 输入 |
| 3 | ， | 输入 |
| 4 | 必属 | 输入 |
| 5 | 精品 | 输入 |
| 6 | 。 | 输入 |
| 7 | `<SEP>` | 分隔标记 |
| 8 | MageEdu | 输出 |
| 9 | guarantees | 输出 |
| 10 | quality | 输出 |
| 11 | . | 输出 |
| 12 | `<EOS>` | 结束标记 |

这里的特殊 Token 及切分结果仅用于教学，实际模型可以采用不同的对话模板和分词方式。假设当前需要预测 `quality`，模型已经获得的前缀为

```text
<BOS> 马哥 出品 ， 必属 精品 。 <SEP> MageEdu guarantees
```

这个前缀中已经同时包含了完整的中文原文、已经生成的英文译文以及输入与输出的边界信息。位置 9 的隐藏状态可以通过因果自注意力读取位置 0 到 9 的信息，再通过词表投影预测位置 10 的词元。

### 3.2 交叉注意力的职责被统一到自注意力中

```mermaid
flowchart TD
    subgraph A["标准 Encoder–Decoder"]
        A1["中文原文"] --> A2["Encoder"]
        A3["英文前缀"] --> A4["因果自注意力"]
        A2 -->|"K、V"| A5["交叉注意力"]
        A4 -->|"Q"| A5
        A5 --> A6["预测 quality"]
    end
    subgraph B["Decoder-Only"]
        B1["中文原文 + 分隔符 + 英文前缀"]
        B1 --> B2["统一的因果自注意力"]
        B2 --> B3["预测 quality"]
    end
    style A5 fill:#fef3c7,stroke:#d97706,color:#111827
    style B2 fill:#dcfce7,stroke:#16a34a,color:#111827
```

| 所需信息 | Encoder–Decoder | Decoder-Only |
|---|---|---|
| 原文信息 | Cross-Attention | Causal Self-Attention |
| 译文前缀 | Masked Self-Attention | Causal Self-Attention |
| 输入与输出边界 | 独立的网络结构 | 序列格式、特殊 Token 或自然语言 |
| 原文和译文的信息交互 | 跨网络交互 | 同一序列内部交互 |

**Decoder-Only 将原本分布在两种注意力模块中的信息访问需求，统一到了同一种因果自注意力机制中。** 这属于功能上的统一，两种架构的具体计算过程、信息可见范围及表示能力并不完全等价。

## 四、第二次重大简化：Encoder 为什么可以被去掉？

> Encoder 原本负责理解输入，现在将 Encoder 去掉了，谁来理解用户的问题？

Decoder-Only 中的 Transformer Block 本身就具备构建上下文化表示的能力。要理解这一点，需要重新观察 Encoder 与 Decoder 的内部结构。

### 4.1 Encoder 和 Decoder 本来就非常相似

```mermaid
flowchart BT
    subgraph A["Encoder Block"]
        A1["输入"] --> A2["双向 Self-Attention"]
        A2 --> A3["Add & Norm"] --> A4["FFN"] --> A5["Add & Norm"]
    end
    subgraph B["标准 Decoder Block"]
        B1["输入"] --> B2["因果 Self-Attention"]
        B2 --> B3["Add & Norm"] --> B4["Cross-Attention"]
        B4 --> B5["Add & Norm"] --> B6["FFN"] --> B7["Add & Norm"]
    end
    subgraph C["Decoder-Only Block"]
        C1["输入"] --> C2["因果 Self-Attention"]
        C2 --> C3["Add & Norm"] --> C4["FFN"] --> C5["Add & Norm"]
    end
    style A2 fill:#dbeafe,stroke:#2563eb,color:#111827
    style B4 fill:#fee2e2,stroke:#dc2626,color:#111827
    style C2 fill:#dcfce7,stroke:#16a34a,color:#111827
```

这里采用原始 Transformer 的 Post-LN 形式，以便排除其他结构改进带来的干扰。去掉 Cross-Attention 后，Decoder-Only Block 与 Encoder Block 的基本组成已经非常接近。

| 组件 | Encoder | 标准 Decoder | Decoder-Only |
|---|:---:|:---:|:---:|
| Token Embedding（模型入口） | ✓ | ✓ | ✓ |
| 位置信息 | ✓ | ✓ | ✓ |
| Self-Attention | ✓ | ✓ | ✓ |
| 双向可见 | ✓ | — | — |
| 因果约束 | — | ✓ | ✓ |
| Cross-Attention | — | ✓ | — |
| FFN | ✓ | ✓ | ✓ |
| Residual Connection | ✓ | ✓ | ✓ |
| Normalization | ✓ | ✓ | ✓ |

从基本构件来看，Decoder-Only 同样具有特征提取、上下文信息聚合、非线性特征变换、多层次表示学习和长距离依赖建模能力。Encoder 这一独立组件消失了，但输入信息的编码与表示学习过程仍然存在。

### 4.2 Decoder-Only 如何理解输入序列？

仍然以“马哥｜出品｜，｜必属｜精品｜。”为例。下表中行是查询位置，列是可被读取的键位置，✓ 表示允许访问。

**Encoder 的双向自注意力**

| Query / Key | 马哥 | 出品 | ， | 必属 | 精品 | 。 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 马哥 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 出品 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ， | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 必属 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 精品 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 。 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Decoder-Only 的因果自注意力**

| Query / Key | 马哥 | 出品 | ， | 必属 | 精品 | 。 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 马哥 | ✓ | — | — | — | — | — |
| 出品 | ✓ | ✓ | — | — | — | — |
| ， | ✓ | ✓ | ✓ | — | — | — |
| 必属 | ✓ | ✓ | ✓ | ✓ | — | — |
| 精品 | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| 。 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

Encoder 中每个位置都可以融合完整输入序列的信息。Decoder-Only 中每个位置只能融合当前位置及其左侧的信息。

但是，当 Decoder-Only 处理完整个输入序列后，最后一个位置已经可以访问所有输入 Token。当模型开始生成回答时，每个新增的输出位置也都可以访问完整的输入前缀。

```mermaid
flowchart BT
    A["马哥"] --> G["分隔符位置的隐藏状态"]
    B["出品"] --> G
    C["，"] --> G
    D["必属"] --> G
    E["精品"] --> G
    F["。"] --> G
    G --> H["词表投影"] --> I["预测 MageEdu"]
    style G fill:#dbeafe,stroke:#2563eb,color:#111827
    style I fill:#dcfce7,stroke:#16a34a,color:#111827
```

因此，对于**读取完整输入后再生成回答**的任务，因果自注意力提供了完成任务所需的信息访问路径。图中只画出了来自原文的路径，省略了起始标记与分隔符自身的贡献。

这并不意味着因果编码与双向编码具有完全相同的表示效率。例如，在需要对每个输入 Token 分别进行分类的命名实体识别任务中，双向 Encoder 能直接利用每个位置两侧的上下文。

## 五、第三次重大变化：从序列转换转向语言建模

前面讨论的是网络结构层面的变化。Decoder-Only 取得成功的一个关键因素，在于它与自回归语言模型学习目标之间的高度统一。

### 5.1 标准 Transformer 的典型学习目标

以机器翻译为例，监督训练数据需要事先准备成输入和输出对应的形式。

| 输入 X | 标签 Y |
|---|---|
| 你好。 | Hello. |
| 我喜欢人工智能。 | I love artificial intelligence. |
| 马哥出品，必属精品。 | MageEdu guarantees quality. |

学习目标为 $P(Y\mid X)$，即给定一个源序列，预测对应的目标序列。如果希望构建高质量的监督式翻译模型，就需要具有相应的平行语料。

### 5.2 Decoder-Only 的典型学习目标

Decoder-Only 可以直接使用大量普通文本进行自监督预训练。例如，对“马哥出品，必属精品。”进行分词，假设得到以下序列。

```text
马哥｜出品｜，｜必属｜精品｜。
```

接下来，只需要从同一条文本中自动构造输入和标签。

| 位置 | 训练输入 Token | 预测标签 |
|---:|---|---|
| 0 | BOS | 马哥 |
| 1 | 马哥 | 出品 |
| 2 | 出品 | ， |
| 3 | ， | 必属 |
| 4 | 必属 | 精品 |
| 5 | 精品 | 。 |
| 6 | 。 | EOS |

此时，标签由文本自身提供，无须人为逐个标注。这就是 **Next Token Prediction（NTP，下一个词元预测）**。表中的输入列仅列出当前行的词元，该行还可以读取此前的前缀。

### 5.3 从数学角度理解语言建模

假设一段文本包含 $T$ 个 Token。

$$
X=(x_1,x_2,\ldots,x_T)
$$

根据概率的链式法则，整个序列的联合概率可以分解为

$$
P(X)=\prod_{t=1}^{T}P(x_t\mid x_{1:t-1})
$$

展开后得到

$$
\begin{aligned}
P(X)=\;&P(x_1)\\
&\cdot P(x_2\mid x_1)\\
&\cdot P(x_3\mid x_1,x_2)\\
&\cdots\\
&\cdot P(x_T\mid x_1,\ldots,x_{T-1})
\end{aligned}
$$

相应的平均负对数似然损失为

$$
\mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log P_\theta(x_t\mid x_{1:t-1})
$$

这里省略了固定的起始标记。普通文章、书籍、网页、代码、技术文档、对话记录，都可以成为预训练材料。

```mermaid
flowchart TD
    A["海量原始语料"] --> B["书籍"]
    A --> C["网页"]
    A --> D["代码"]
    A --> E["技术文档"]
    B --> F["清洗与分词"]
    C --> F
    D --> F
    E --> F
    F --> G["自动构造输入与标签"]
    G --> H["Decoder-Only Transformer"]
    H --> I["Next Token Prediction"]
    I --> J["Cross Entropy Loss"]
    J --> K["反向传播与参数更新"]
    K --> H
    style G fill:#fef3c7,stroke:#d97706,color:#111827
    style H fill:#dbeafe,stroke:#2563eb,color:#111827
    style I fill:#dcfce7,stroke:#16a34a,color:#111827
```

这一变化极大地降低了大规模训练对人工标注数据的依赖。

**自监督学习并非 Decoder-Only 独有。** BERT 可以通过 MLM 进行自监督学习，T5 也可以通过文本片段破坏与恢复进行自监督学习。Decoder-Only 的突出特点在于，自回归预训练目标与开放式文本生成的推理方式高度一致。

## 六、第四次重大变化：将各种 NLP 任务统一为下一个 Token 预测

传统自然语言处理往往需要围绕不同任务设计不同的输出形式、任务头或训练目标。

| 任务 | 传统实现方式 |
|---|---|
| 文本分类 | 分类输出层 |
| 情感分析 | 分类输出层 |
| 命名实体识别 | Token 分类层 |
| 机器翻译 | Seq2Seq |
| 文本摘要 | Seq2Seq |
| 阅读理解 | 起止位置预测或生成 |
| 文本生成 | 自回归语言模型 |

在具有通用生成能力的 Decoder-Only 模型中，可以将这些任务统一转换为文本续写问题。

### 6.1 机器翻译

```text
输入：
将下面的中文翻译成英文：
马哥出品，必属精品。
英文：

输出：
MageEdu guarantees quality.
```

### 6.2 情感分析

```text
输入：
判断以下评论的情感倾向：
这门课程讲得非常清晰，收获很大。
情感倾向：

输出：
正面
```

### 6.3 知识问答

```text
输入：
问题：Linux 系统中的 PID 1 通常承担什么职责？
回答：

输出：
负责系统初始化以及相关服务的管理……
```

### 6.4 代码生成

```text
输入：
使用 Python 定义一个计算两个整数之和的函数。

输出：
def add(a, b):
    return a + b
```

### 6.5 运维故障分析

```text
输入：
Nginx 返回 502 错误。
后端服务连接被拒绝。
请分析可能的故障原因。

输出：
应优先检查后端服务是否正常运行、
监听地址和端口是否正确……
```

虽然这些任务的业务含义完全不同，但对于模型而言，它们都可以表示为 $P(\text{Response}\mid\text{Prompt})$。用 C 表示提示上下文，R 表示回答，进一步展开可得

$$
P(R\mid C)=\prod_{t=1}^{T}P(r_t\mid C,r_{1:t-1})
$$

```mermaid
flowchart TD
    A["翻译"] --> G["统一为 Token 序列"]
    B["分类"] --> G
    C["问答"] --> G
    D["摘要"] --> G
    E["代码生成"] --> G
    F["故障分析"] --> G
    G --> H["统一的 Decoder-Only 模型"]
    H --> I["统一的词表输出层"]
    I --> J["Next Token Prediction"]
    J --> K["生成任务结果"]
    style H fill:#dbeafe,stroke:#2563eb,color:#111827
    style J fill:#dcfce7,stroke:#16a34a,color:#111827
```

这使得一个模型可以使用同一套网络参数、同一个词表输出层和同一种基本生成机制，处理大量不同类型的任务。

[T5 的 Text-to-Text 框架](https://arxiv.org/abs/1910.10683)同样明确实现了任务形式的统一。因此，任务统一也不是 Decoder-Only 独占的能力。

## 七、Decoder-Only 为什么能够从预测下一个 Token 中学到知识与推理能力？

假如仅仅要求模型预测下一个 Token，它为什么还需要学习语法、知识、逻辑、数学和编程？因为不同类型文本的后续内容，依赖于不同层次的信息和规律。

### 7.1 预测下一个 Token 所需要的能力

| 已知前缀 | 可能的后续内容 | 所涉及的能力 |
|---|---|---|
| 中国的首都是 | 北京 | 事实知识 |
| 一年有十二个 | 月 | 常识知识 |
| 2 + 3 = | 5 | 数学计算 |
| 如果 A 大于 B，B 大于 C，那么 A | 大于 C | 逻辑关系 |
| He is a | student | 英语语法 |
| 马哥出品，必属 | 精品 | 语言模式 |
| Kubernetes 中负责 Pod 调度的组件是 | kube-scheduler | 专业知识 |
| Python 中定义函数使用关键字 | def | 编程知识 |

表中展示的是可能的文本续写片段，不要求每个答案恰好是一个 Token。为了在大规模、多样化的文本上持续降低预测损失，模型有动力学习能够提高预测准确性的内部表示与计算规律。

```mermaid
flowchart BT
    A["Next Token Prediction"]
    B["词序与语法规律"] --> A
    C["事实与领域知识"] --> A
    D["上下文语义关系"] --> A
    E["逻辑与数学模式"] --> A
    F["代码结构与算法模式"] --> A
    G["多层隐藏状态与模型参数"] --> B
    G --> C
    G --> D
    G --> E
    G --> F
    style A fill:#dcfce7,stroke:#16a34a,color:#111827
    style G fill:#dbeafe,stroke:#2563eb,color:#111827
```

这解释了为什么简单的训练目标能够支持复杂的模型能力。图中的分类描述了可能被利用的信息，不代表模型中存在一一对应的独立模块。

预测损失降低并不保证模型获得可靠的事实知识、严格的逻辑推理能力或真实世界理解。模型也可能通过记忆、统计关联和其他捷径完成预测，这与幻觉等问题密切相关。

## 八、Decoder-Only 的另一项重要优势：上下文学习

Decoder-Only 架构与自回归预训练相结合，可以自然地支持 **In-Context Learning（ICL，上下文学习）**。

2020 年，OpenAI 在 GPT-3 论文 [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) 中系统展示了大规模语言模型在零样本、单样本和少样本任务上的表现。

例如，提供下面的输入。

```text
中文：你好。
英文：Hello.

中文：谢谢。
英文：Thank you.

中文：再见。
英文：
```

模型可能继续生成：

```text
Goodbye.
```

在这一过程中，没有进行反向传播，没有修改模型参数，也没有重新训练模型。用户只在输入上下文中提供了几个示例。因为整个输入和输出都位于同一个序列中，模型可以通过注意力机制读取此前的示例、任务描述及其对应关系。

| 学习方式 | 是否更新参数 | 信息主要存放在哪里 |
|---|---|---|
| 预训练 Pretraining | 是 | 模型参数 |
| 全量微调 Fine-tuning | 是 | 模型参数 |
| LoRA 微调 | 是 | 适配器参数 |
| 上下文学习 ICL | 否 | 当前上下文及其运行时表示 |

这种交互方式进一步推动了 Prompt Engineering、RAG、对话系统和 Agent 等应用的发展。不过，上下文学习能力还受到预训练数据分布、训练规模和训练方法等因素的影响，并非只要采用 Decoder-Only 就一定具备强大的上下文学习能力。

## 九、从网络结构与参数量角度看 Decoder-Only 的优势

Decoder-Only 还具有结构规则、模块种类少、参数配置灵活等特点。

### 9.1 一个 Transformer Block 有多少参数？

假设隐藏维度为 $D$，FFN 中间维度为 $4D$，使用标准多头注意力。忽略 Bias 和 LayerNorm 参数，暂时不考虑 GQA、SwiGLU、MoE 等现代化改进。

#### Self-Attention 参数量

包括四个投影矩阵 $W_Q,W_K,W_V,W_O$。将各头的同类投影合并后，每个矩阵的形状均为 $D\times D$，因此

$$
N_{\mathrm{Attention}}=4D^2
$$

#### FFN 参数量

由两个线性层构成，分别执行 $D\rightarrow4D$ 和 $4D\rightarrow D$ 的变换。因此

$$
N_{\mathrm{FFN}}=8D^2
$$

#### Cross-Attention 参数量

采用相同宽度的标准多头交叉注意力时，

$$
N_{\mathrm{CrossAttention}}=4D^2
$$

### 9.2 三类 Block 的参数量比较

| 组件 | Encoder Block | 标准 Decoder Block | Decoder-Only Block |
|---|---:|---:|---:|
| Self-Attention | 4D² | 4D² | 4D² |
| Cross-Attention | 0 | 4D² | 0 |
| FFN | 8D² | 8D² | 8D² |
| **合计** | **12D²** | **16D²** | **12D²** |

假设采用原始 Transformer Base 的宽度 $D=512$，则有下列结果。

| 模块 | 参数量 |
|---|---:|
| Self-Attention | 1,048,576 |
| Cross-Attention | 1,048,576 |
| FFN | 2,097,152 |
| Encoder Block | 3,145,728 |
| 标准 Decoder Block | 4,194,304 |
| Decoder-Only Block | 3,145,728 |

将这些模块堆叠成不同深度的模型，可以得到以下对照。

| 架构 | 层数 | 主体参数量 |
|---|---|---:|
| Encoder–Decoder | 6 层 Encoder + 6 层 Decoder | 44.04M |
| Decoder-Only | 6 层 | 18.87M |
| Decoder-Only | 12 层 | 37.75M |
| Decoder-Only | 14 层 | 44.04M |

上述参数量均未包含 Embedding、输出层、归一化及偏置参数。第一行与最后一行的主体参数量相同，因为

$$
6\times12D^2+6\times16D^2=168D^2=14\times12D^2
$$

在相同主体参数预算下，可以将原本用于独立 Encoder 和 Cross-Attention 的参数重新配置到更多统一的 Decoder-Only Block 中。对于规模扩展而言，这种结构非常规整。

**参数量相同并不意味着训练计算量相同，也不意味着推理性能或模型能力相同。**

## 十、从 AI Infra 的角度看 Decoder-Only 的优势

这一部分对于后续学习 vLLM、SGLang、KV Cache、分布式推理等内容尤其重要。

### 10.1 网络结构高度统一

原始 Encoder–Decoder 需要维护两类不同的 Transformer Block。

```mermaid
flowchart BT
    subgraph A["Encoder–Decoder"]
        A1["Encoder Block × N"] --> A2["Encoder Hidden States"]
        A2 --> A3["Decoder Block × M"] --> A4["LM Head"]
    end
    subgraph B["Decoder-Only"]
        B1["Decoder Block 1"] --> B2["Decoder Block 2"]
        B2 --> B3["……"] --> B4["Decoder Block N"] --> B5["LM Head"]
    end
    style B1 fill:#dcfce7,stroke:#16a34a,color:#111827
    style B2 fill:#dcfce7,stroke:#16a34a,color:#111827
    style B4 fill:#dcfce7,stroke:#16a34a,color:#111827
```

Decoder-Only 的高度重复结构有利于统一算子实现、张量并行（TP）、流水线并行（PP）、计算图优化、Kernel 融合、权重量化、推理引擎适配和模型规模扩展。

这些技术同样可以应用于 Encoder–Decoder，统一结构通常能够降低部分工程实现和维护复杂度。

### 10.2 训练时具有较好的并行性

Decoder-Only 虽然具有因果约束，但训练时所有输入 Token 都已经确定，因此可以对同一层中的所有位置进行并行计算。假设序列长度为 $L$，每个头的逻辑注意力矩阵为 $L\times L$，通过因果掩码控制可见性即可。

这使得大规模矩阵乘法能够充分利用 GPU 的并行计算能力。但这一优势主要是相对于 RNN 等循环网络而言，标准 Encoder–Decoder Transformer 同样支持教师强制下的位置并行计算。

### 10.3 推理过程自然划分为 Prefill 与 Decode

例如，用户提交以下问题。

```text
请解释一下什么是 Kubernetes。
```

Decoder-Only 推理一般可以划分为两个阶段。

```mermaid
flowchart TD
    A["用户 Prompt"] --> B["Prefill"]
    B --> C["计算输入序列的 K、V"] --> D["建立 KV Cache"]
    B --> E["根据末行分数选择首个 Token"]
    E --> H{"达到停止条件？"}
    H -->|否| F["Decode · 输入刚选出的 Token"]
    D --> F
    F --> G["追加该 Token 的 K、V 并预测下一个 Token"]
    G --> H
    H -->|是| I["结束生成"]
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style D fill:#fef3c7,stroke:#d97706,color:#111827
    style F fill:#dcfce7,stroke:#16a34a,color:#111827
```

| 阶段 | Prefill | Decode |
|---|---|---|
| 输入 | 完整 Prompt 或其分块 | 通常每个请求一个新增 Token |
| 主要任务 | 建立上下文表示 | 持续生成后续 Token |
| KV Cache | 批量建立 | 增量追加 |
| 典型性能特征 | 计算密集倾向 | 显存带宽密集倾向 |
| 关键指标 | TTFT，首个词元延迟 | TPOT、ITL，每个输出词元耗时与词元间延迟 |

实际瓶颈受批量大小、上下文长度和硬件等因素影响。端到端 TTFT 还会受到排队、网络等环节的影响。

这一结构适合围绕 KV Cache 构建现代大模型推理服务。相关技术包括 PagedAttention、Continuous Batching、Prefix Caching、Chunked Prefill、Speculative Decoding 和 Prefill/Decode Disaggregation。

这些技术并非全部为 Decoder-Only 所独有，但当前主流生成式大模型的工程生态大量围绕这种架构展开。

### 10.4 KV Cache 的管理更加统一

标准 Encoder–Decoder 推理通常涉及三类状态。

| 状态 | 用途 |
|---|---|
| Encoder Hidden States | 保存源序列编码结果 |
| Cross-Attention KV Cache | 保存各解码层对源表示的投影 |
| Self-Attention KV Cache | 保存生成过程中的历史状态 |

典型 Decoder-Only 则可以将 Prompt 和生成内容统一组织为每层的自注意力 KV Cache。

```mermaid
flowchart LR
    subgraph A["Decoder-Only · 某一层 KV Cache"]
        A1["Prompt Token 1"] --- A2["Prompt Token 2"]
        A2 --- A3["Prompt Token N"]
        A3 --- A4["生成 Token 1"] --- A5["生成 Token 2"]
    end
    style A1 fill:#dbeafe,stroke:#2563eb,color:#111827
    style A2 fill:#dbeafe,stroke:#2563eb,color:#111827
    style A3 fill:#dbeafe,stroke:#2563eb,color:#111827
    style A4 fill:#dcfce7,stroke:#16a34a,color:#111827
    style A5 fill:#dcfce7,stroke:#16a34a,color:#111827
```

对于标准 MHA、GQA 等注意力结构，假设每层配置相同、K 与 V 的头维度相同且缓存完整历史，单个请求的 KV Cache 理论存储量可以近似表示为

$$
M_{\mathrm{KV}}=2\times N\times L\times H_{\mathrm{KV}}\times D_{\mathrm{head}}\times b
$$

| 符号 | 含义 |
|---|---|
| 2 | Key 和 Value |
| N | Transformer 层数 |
| L | 已缓存的序列长度 |
| H_KV | KV Head 数量 |
| D_head | 每个 Head 的维度 |
| b | 每个元素占用的字节数 |

这种统一的状态管理，方便推理引擎实施缓存分页、动态分配、前缀复用及请求调度。公式估算的是缓存张量的有效数据量，未计入分页余量和管理开销。

## 十一、Decoder-Only 是否一定比 Encoder–Decoder 更好？

答案是否定的。Decoder-Only 在通用生成式大语言模型领域取得了巨大的成功，但不能由此推导出它在任何任务上都具有架构优势。

### 11.1 Decoder-Only 的局限性

#### 局限一：输入序列缺乏完整的双向上下文

例如，“苹果发布了新款手机。”

假设“苹果”是第一个 Token，对于标准因果 Decoder-Only 模型，该 Token 自身的隐藏状态无法读取后面的“发布了新款手机”。双向 Encoder 可以直接利用后文更新“苹果”的表示。

Decoder-Only 可以在后续位置综合这些信息，因此仍然能够正确回答“这里的苹果指什么”。不过，它的逐位置表示与双向 Encoder 存在明显差异。

#### 局限二：长输入、短输出场景未必具有计算优势

设输入长度为 $S$，输出长度为 $T$。固定模型宽度，忽略常数因子、投影和 FFN 开销时，标准 Encoder–Decoder 在一次完整序列前向传播中的注意力计算复杂度可以表示为

$$
O\left(N_eS^2+N_dT^2+N_dST\right)
$$

而 Decoder-Only 的完整序列注意力计算复杂度为

$$
O\left(N(S+T)^2\right)
$$

其中，$N_e$、$N_d$、$N$ 分别表示编码器层数、标准解码器层数和 Decoder-Only 层数。

实际因果注意力可以利用下三角结构减少计算，但输入和输出仍共同占用模型的上下文窗口。在一些超长输入、短输出或者需要反复复用同一源序列的场景中，独立 Encoder 可能提供更灵活的计算与参数配置。Decoder-Only 也可以通过前缀缓存复用相同输入，具体效率需要结合工作负载比较。

#### 局限三：自回归生成仍有顺序依赖

常规逐词元解码时，每一步通常都要经过整个模型主体。模型越大、输出越长，推理成本越值得关注。不过，这也是标准自回归 Encoder–Decoder 所具有的问题。

### 11.2 研究结论也不支持 Decoder-Only 全面占优

2022 年的一项研究 [What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?](https://arxiv.org/abs/2204.05832) 专门比较了不同架构与预训练目标的组合。

研究发现，在其特定实验设置中：

- 仅经过无监督预训练时，因果 Decoder-Only 配合自回归目标具有最强的零样本泛化表现。
- 经过多任务微调后，具有非因果输入可见性、采用掩码语言建模目标的模型表现更好。

这说明模型表现是架构、训练目标、数据和后训练方法共同作用的结果。

## 十二、Decoder-Only 究竟有何过人之处？

| 优势 | 核心机制 | 带来的价值 |
|---|---|---|
| 架构统一 | 一类 Transformer Block 重复堆叠 | 降低部分系统复杂度 |
| 信息访问统一 | 因果自注意力同时读取输入与输出前缀 | 省去独立交叉注意力 |
| 训练数据获取方便 | 文本自身构造监督信号 | 支持海量自监督预训练 |
| 学习目标简单 | Next Token Prediction | 便于统一训练流程 |
| 任务表达统一 | Prompt + Response | 一个模型支持多种任务 |
| 上下文学习 | 从前缀读取示例和任务描述 | 支持 Few-shot、Prompt 等交互方式 |
| 工程扩展方便 | 规则的层结构与统一 KV Cache | 便于大规模训练和推理优化 |

其中，部分优势也可以由其他架构实现。Decoder-Only 的竞争力来自这些特征的组合。

## 十三、从技术演进的角度重新认识 Decoder-Only

将前面学习过的 RNN、Encoder–Decoder、Bahdanau 注意力、Luong 注意力和 Transformer 串联起来，可以得到一条清晰的学习路径。下图按各阶段解决的问题组织，省略了其他并行发展的技术路线。

```mermaid
flowchart TD
    A["RNN"] --> A1["循环隐藏状态处理序列"]
    A1 --> B["RNN Encoder–Decoder"]
    B --> B1["将输入压缩为固定长度上下文"]
    B1 --> C["Bahdanau / Luong Attention"]
    C --> C1["保留所有源位置表示<br/>按需读取源序列"]
    C1 --> D["标准 Transformer"]
    D --> D1["以自注意力替代循环<br/>通过交叉注意力连接两条序列"]
    D1 --> E["Decoder-Only Transformer"]
    E --> E1["合并输入与输出序列<br/>统一为因果自注意力"]
    E1 --> F["大规模自监督预训练"]
    F --> F1["Next Token Prediction"]
    F1 --> G["通用生成式大语言模型"]
    style C fill:#fef3c7,stroke:#d97706,color:#111827
    style D fill:#dbeafe,stroke:#2563eb,color:#111827
    style E fill:#ede9fe,stroke:#7c3aed,color:#111827
    style G fill:#dcfce7,stroke:#16a34a,color:#111827
```

从这条演进路径来看，每一次关键变化都在解决不同的问题。

| 技术阶段 | 解决的核心问题 |
|---|---|
| RNN | 如何处理具有先后顺序的数据 |
| Encoder–Decoder | 如何处理输入输出长度不同的序列转换任务 |
| Attention | 如何缓解固定长度上下文的信息瓶颈 |
| Transformer | 如何减少循环依赖并提高训练并行性 |
| Decoder-Only | 如何将条件信息和生成历史统一到一条因果序列中 |
| 大规模预训练 | 如何利用海量语料学习可迁移的语言表示与能力 |
| 指令微调与对齐 | 如何让模型更好地理解并遵循人类意图 |

## 十四、最值得记住的三个结论

**第一，Decoder-Only 去掉了独立的 Encoder，但保留了编码和理解输入信息的能力。**

输入表示由多层因果自注意力与前馈网络逐步构建，后续位置可以综合此前的全部有效上下文。

**第二，Decoder-Only 去掉了 Cross-Attention，但保留了输出序列读取输入信息的能力。**

输入与输出被组织到同一个序列中，生成位置通过因果自注意力同时读取输入信息和历史生成信息。

**第三，Decoder-Only 与自回归语言建模相结合，将训练、任务表达和推理生成统一在下一个 Token 预测这一基本机制之上。**

> 标准 Transformer 将输入理解与输出生成分别交给两个相互协作的网络。Decoder-Only 将输入和输出组织成一个连续序列，通过统一的因果注意力网络完成上下文表示学习与自回归生成，从而为大规模通用语言模型提供了一种结构简洁、目标统一、易于扩展的实现方案。

