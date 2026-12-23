# 自然语言处理的核心前置步骤

自然语言处理（Natural Language Processing，NLP）的核心前置步骤主要解决一个问题。

**如何将人类能够理解的自然语言，转换为神经网络能够计算、能够学习的数值化表示？**

以现代 Transformer 大语言模型（LLM）为主线，可以将这个过程划分为 **文本预处理、分词、词元编号、词元嵌入、位置信息引入** 五个核心步骤，以及面向批量计算的辅助处理。

## 一、自然语言处理的整体前置流程

以文本“马哥出品，必属精品。”为例。

```mermaid
flowchart TD
    A["原始文本<br/>马哥出品，必属精品。"] --> B["① 文本预处理<br/>Text Preprocessing"]
    B --> C["② 分词 / 词元化<br/>Tokenization"]
    C --> D["马哥｜出品｜，｜必属｜精品｜。"]
    D --> E["③ 词元编号<br/>Token → Token ID"]
    E --> F["[1024, 3856, 11, 7621, 5280, 13]"]
    F --> G["④ 词元嵌入<br/>Token Embedding"]
    G --> H["连续稠密向量矩阵<br/>6 × D"]
    H --> I["⑤ 引入位置信息<br/>Positional Information"]
    I --> J["神经网络主体<br/>Transformer Blocks"]
    J --> K["上下文化语义表示<br/>Contextual Representations"]
    style A fill:#e0f2fe,stroke:#0284c7,color:#111827
    style C fill:#fef3c7,stroke:#d97706,color:#111827
    style E fill:#fef3c7,stroke:#d97706,color:#111827
    style G fill:#dcfce7,stroke:#16a34a,color:#111827
    style I fill:#ede9fe,stroke:#7c3aed,color:#111827
    style J fill:#dbeafe,stroke:#2563eb,color:#111827
    style K fill:#cffafe,stroke:#0891b2,color:#111827
```

> 以上分词结果及 Token ID 均为教学示例。实际结果由具体模型的 Tokenizer 决定。对于采用 RoPE 的现代大模型，位置信息主要在注意力计算内部引入。

| 步骤 | 英文名称 | 核心问题 | 输出结果 |
|---|---|---|---|
| 文本预处理 | Text Preprocessing | 原始文本是否规范、可用 | 规范化文本 |
| 分词 | Tokenization | 以什么作为语言的基本处理单位 | Token 序列 |
| 词元编号 | Token Encoding | 如何用数字标识每个 Token | 整数序列 |
| 词元嵌入 | Token Embedding | 如何用向量表示每个 Token | 稠密向量矩阵 |
| 位置编码 | Positional Encoding | 如何表达 Token 的先后及相对位置 | 包含或可利用位置信息的表示 |
| 填充与掩码 | Padding & Masking | 如何实现批量计算及控制信息可见性 | 批量张量及掩码 |

## 二、第一步：文本预处理（Text Preprocessing）

### 2.1 为什么需要文本预处理？

现实世界中的文本通常来自网页、书籍、代码仓库、聊天记录、PDF、数据库等不同来源，存在大量不规范的内容。例如下面这段网页源码。

```html
<p>马哥出品，&nbsp;&nbsp;必属精品。</p>
```

经过适当的预处理后，可以得到下面的纯文本。

```text
马哥出品，必属精品。
```

### 2.2 常见的预处理操作

| 操作 | 英文名称 | 主要作用 |
|---|---|---|
| 文本清洗 | Text Cleaning | 去除无关标签、乱码等 |
| 文本规范化 | Normalization | 统一字符表示形式 |
| Unicode 规范化 | Unicode Normalization | 处理同一字符的不同编码表示 |
| 空白字符处理 | Whitespace Processing | 处理多余空格、换行等 |
| 句子切分 | Sentence Segmentation | 将长文本切分为句子 |
| 大小写转换 | Lowercasing | 统一英文大小写 |
| 停用词处理 | Stop Words Removal | 去除特定任务中低信息量的词 |
| 词干提取 | Stemming | 提取单词的词干 |
| 词形还原 | Lemmatization | 将单词还原为基本形式 |

传统 NLP 与现代 LLM 在这一步有较大的差异。

| 操作 | 传统 NLP | 现代 LLM |
|---|---|---|
| 去除停用词 | 常见 | 通常保留 |
| 去除标点符号 | 部分任务采用 | 通常保留 |
| 统一大小写 | 常见 | 通常保留原始大小写 |
| 词干提取 | 部分任务采用 | 通常不使用 |
| 词形还原 | 部分任务采用 | 通常不使用 |
| 空格与换行处理 | 经常简化 | 需要谨慎保留 |
| 数据去重 | 常用 | 预训练阶段非常重要 |
| 数据质量过滤 | 常用 | 预训练阶段非常重要 |

例如，下面两句话仅相差一个“不”字。

- 我喜欢学习人工智能。
- 我不喜欢学习人工智能。

如果错误地将“不”当作停用词删除，就会直接改变原文语义。对于现代大模型，尤其是代码模型，空格、换行、缩进、标点符号本身都可能携带重要信息。

## 三、第二步：分词（Tokenization）

### 3.1 为什么需要分词？

人类看到一句话时，可以自然地识别其中的字、词、短语及其含义。神经网络需要先确定一个基本的处理单位，才能将文本转换为可计算的数据。这个基本单位称为 **Token（词元）**。

例如，“马哥出品，必属精品。”可以采用多种不同的切分方式。

| 分词粒度 | 切分结果 | Token 数量 |
|---|---|---:|
| 字符级 Character | 马｜哥｜出｜品｜，｜必｜属｜精｜品｜。 | 10 |
| 词级 Word | 马哥｜出品｜，｜必属｜精品｜。 | 6 |
| 子词级 Subword | 马｜哥｜出品｜，｜必｜属｜精品｜。 | 8 |
| 字节级 Byte | 按 UTF-8 字节拆分 | 30 |

以上为不同粒度的示意结果。

### 3.2 分词粒度的选择

| 分词方式 | 优点 | 缺点 |
|---|---|---|
| 字符级 | 词表相对较小 | 序列较长 |
| 词级 | 语言单位直观、序列较短 | 词表庞大，存在未登录词问题 |
| 子词级 | 平衡词表规模与序列长度 | 切分结果未必符合语言学直觉 |
| 字节级 | 可以覆盖任意 UTF-8 文本 | 部分语言的序列较长 |

现代大语言模型普遍采用子词级分词算法，并经常结合字节级表示或字节回退机制。

### 3.3 常见的分词算法

| 算法 | 全称 | 核心机制 | 代表性应用 |
|---|---|---|---|
| BPE | Byte Pair Encoding | 反复合并高频相邻单元 | GPT 系列中的多种模型 |
| WordPiece | WordPiece | 根据词表构造规则选择子词，编码时常用最长匹配 | BERT |
| Unigram | Unigram Language Model | 从候选词表中逐渐筛选子词 | T5 |
| Byte-level BPE | Byte-level Byte Pair Encoding | 从字节表示出发进行 BPE 合并 | GPT-2、Qwen 系列中的多种模型 |

**SentencePiece 是一个分词工具及训练框架**，可以支持 BPE、Unigram 等算法。

### 3.4 Tokenizer 与 Vocabulary

分词过程中有两个非常重要的概念。

- **Tokenizer（分词器）** 负责将文本切分并转换为 Token ID，以及执行反向解码。
- **Vocabulary（词表）** 保存模型可以识别的 Token 及其对应的编号。

假设有如下词表。

| Token | Token ID |
|---|---:|
| `<pad>` | 0 |
| `<bos>` | 1 |
| `<eos>` | 2 |
| ， | 11 |
| 。 | 13 |
| 马哥 | 1024 |
| 出品 | 3856 |
| 精品 | 5280 |
| 必属 | 7621 |

词表的大小通常用 $V$ 表示，即 Vocabulary Size。例如，$V=100000$ 表示词表中共有 10 万个 Token。

## 四、第三步：词元编号（Token Encoding）

完成分词后，得到的是一组文本形式的 Token。

```text
["马哥", "出品", "，", "必属", "精品", "。"]
```

接下来，根据词表查询每个 Token 对应的整数编号。

| 序列位置 | Token | Token ID |
|---:|---|---:|
| 0 | 马哥 | 1024 |
| 1 | 出品 | 3856 |
| 2 | ， | 11 |
| 3 | 必属 | 7621 |
| 4 | 精品 | 5280 |
| 5 | 。 | 13 |

最终得到整数序列。

$$
X_{\text{ids}}=[1024,3856,11,7621,5280,13]
$$

此时，文本已经完成了初步的数字化。假设序列长度为 $L$，那么有

$$
X_{\text{ids}}\in\{0,\ldots,V-1\}^{L}
$$

如果有 $B$ 个等长样本组成一个 Batch，则张量形状为

$$
\operatorname{shape}(X_{\text{ids}})=(B,L)
$$

**Token ID 是否已经具有语义？**

Token ID 本身仅仅是一个索引编号，它的数值大小及距离通常没有语义上的意义。

| Token | Token ID |
|---|---:|
| 苹果 | 100 |
| 汽车 | 101 |
| 香蕉 | 9865 |

虽然苹果与汽车的编号仅相差 1，但在日常语义上，苹果与香蕉通常具有更密切的关系。因此，还需要进一步将离散编号转换为连续向量。

## 五、第四步：词元嵌入（Token Embedding）

这是自然语言进入神经网络计算过程的关键环节。

### 5.1 为什么需要 Embedding？

神经网络擅长处理向量、矩阵和高维张量。我们希望将每一个 Token 表示为一个具有多个特征维度的连续向量，并通过模型训练，让这些向量逐渐获得有意义的特征。

例如，假设每个 Token 使用一个四维向量表示。

| Token | Token ID | Embedding Vector |
|---|---:|---|
| 马哥 | 1024 | [0.21, -0.35, 0.82, 0.16] |
| 出品 | 3856 | [0.53, 0.18, -0.27, 0.64] |
| ， | 11 | [-0.12, 0.07, 0.36, 0.25] |
| 必属 | 7621 | [0.41, -0.62, 0.15, 0.78] |
| 精品 | 5280 | [0.76, 0.32, -0.18, 0.56] |
| 。 | 13 | [-0.25, 0.11, 0.43, 0.08] |

这些数值均为教学示例。

### 5.2 嵌入矩阵（Embedding Matrix）

假设词表大小为 $V$，每个 Token 的嵌入维度为 $D$，输入序列长度为 $L$。那么，只需要构建一个形状为 $V\times D$ 的矩阵。

$$
E\in\mathbb{R}^{V\times D}
$$

其中，每一行对应一个 Token 的嵌入向量。

$$
E=
\begin{bmatrix}
e_{0,1}&e_{0,2}&\cdots&e_{0,D}\\
e_{1,1}&e_{1,2}&\cdots&e_{1,D}\\
\vdots&\vdots&\ddots&\vdots\\
e_{V-1,1}&e_{V-1,2}&\cdots&e_{V-1,D}
\end{bmatrix}
$$

根据 Token ID，直接查找相应的行即可。

$$
x_i=E[\mathrm{TokenID}_i]
$$

```mermaid
flowchart LR
    subgraph A["Token ID"]
        A1["1024"]
        A2["3856"]
        A3["11"]
        A4["7621"]
        A5["5280"]
        A6["13"]
    end
    subgraph B["嵌入矩阵 E"]
        B1["第 1024 行"]
        B2["第 3856 行"]
        B3["第 11 行"]
        B4["第 7621 行"]
        B5["第 5280 行"]
        B6["第 13 行"]
    end
    subgraph C["输入向量矩阵 X"]
        C1["马哥 → x₀"]
        C2["出品 → x₁"]
        C3["， → x₂"]
        C4["必属 → x₃"]
        C5["精品 → x₄"]
        C6["。 → x₅"]
    end
    A1 --> B1 --> C1
    A2 --> B2 --> C2
    A3 --> B3 --> C3
    A4 --> B4 --> C4
    A5 --> B5 --> C5
    A6 --> B6 --> C6
    style A fill:#eff6ff,stroke:#3b82f6,color:#111827
    style B fill:#fff7ed,stroke:#f97316,color:#111827
    style C fill:#ecfdf5,stroke:#10b981,color:#111827
```

最终得到输入矩阵。

$$
X=
\begin{bmatrix}
0.21&-0.35&0.82&0.16\\
0.53&0.18&-0.27&0.64\\
-0.12&0.07&0.36&0.25\\
0.41&-0.62&0.15&0.78\\
0.76&0.32&-0.18&0.56\\
-0.25&0.11&0.43&0.08
\end{bmatrix}
$$

单个样本的输入矩阵和批量输入张量的形状分别为

$$
X\in\mathbb{R}^{L\times D},\qquad
X_{\text{batch}}\in\mathbb{R}^{B\times L\times D}
$$

### 5.3 嵌入矩阵从哪里来？

对于从零开始训练的大语言模型，嵌入矩阵通常与其他神经网络参数一样，经过以下过程得到。

```mermaid
flowchart LR
    A["随机初始化"] --> B["Embedding 查表"]
    B --> C["模型前向传播"]
    C --> D["计算损失"]
    D --> E["反向传播"]
    E --> F["更新嵌入矩阵"]
    F --> B
```

因此，Embedding 层是神经网络的可训练组成部分。其参数量为

$$
N_{\text{embedding}}=V\times D
$$

假设 $V=150000$，$D=4096$，则有

$$
150000\times4096=614400000
$$

仅嵌入层就包含约 **6.14 亿个参数**。使用 BF16 存储时，仅权重就需要约 1.14 GiB 显存。这也是词表规模会影响大模型参数量和显存需求的原因之一。

### 5.4 Embedding 是否已经完全表达了语义？

还没有。例如下面两句话中，“银行”出现在不同的上下文中。

- 我去银行办理业务。
- 河流两岸有许多银行网点。

同一个 Token 在不同上下文中可能承担不同的语义或语法作用。更典型的例子是下面两句中的“苹果”。

- 这个苹果很好吃。
- 苹果发布了新款手机。

假设两处“苹果”被编码为同一个 Token ID，那么初始嵌入向量是相同的。经过 Transformer 的多层上下文计算后，两者才会形成不同的上下文化表示。

| 表示阶段 | 特征 |
|---|---|
| Token ID | 离散身份标识 |
| Token Embedding | 可学习的基础向量表示 |
| Hidden State | 经过神经网络计算的隐藏状态 |
| Contextual Embedding | 融合上下文信息后的向量表示 |

## 六、第五步：位置编码（Positional Encoding）

### 6.1 为什么需要位置信息？

考虑如下两句话。

```text
小明喜欢小红。
小红喜欢小明。
```

两句话包含的词完全相同，但语义明显不同。

| 位置 | 第一句 | 第二句 |
|---:|---|---|
| 0 | 小明 | 小红 |
| 1 | 喜欢 | 喜欢 |
| 2 | 小红 | 小明 |
| 3 | 。 | 。 |

仅通过 Token Embedding，可以获得每个 Token 的基础表示，但嵌入向量本身并没有显式记录其在当前序列中的位置。不同神经网络架构处理位置信息的方式也不同。

| 模型架构 | 获取顺序信息的机制 |
|---|---|
| RNN | 隐藏状态按时间步顺序传递 |
| LSTM | 通过隐藏状态和细胞状态顺序传递 |
| GRU | 通过门控隐藏状态顺序传递 |
| CNN | 通过具有固定偏移方向的局部卷积核处理邻接关系 |
| Transformer | 通常通过专门的位置机制引入位置信息 |

标准的无位置、无掩码自注意力具有排列等变性，因此需要额外的机制来表达序列顺序。因果掩码也能够提供一定的顺序信息。

### 6.2 常见的位置编码机制

| 类型 | 英文名称 | 核心思想 |
|---|---|---|
| 正余弦绝对位置编码 | Sinusoidal Positional Encoding | 使用不同频率的正余弦函数表示位置 |
| 可学习绝对位置嵌入 | Learned Positional Embedding | 为每个位置学习一个向量 |
| 相对位置编码 | Relative Positional Encoding | 表达两个 Token 之间的相对距离 |
| 旋转位置编码 | RoPE | 通过旋转 Q、K 向量引入相对位置信息 |
| 线性位置偏置 | ALiBi | 根据位置距离调整注意力分数 |

### 6.3 原始 Transformer 的位置编码

对于原始 Transformer，通常将 Token Embedding 与位置编码逐元素相加。

$$
X_{\text{input}}=X_{\text{embedding}}+P
$$

两个输入矩阵的形状相同，相加后形状保持不变。

$$
X_{\text{embedding}}\in\mathbb{R}^{L\times D},\quad
P\in\mathbb{R}^{L\times D},\quad
X_{\text{input}}\in\mathbb{R}^{L\times D}
$$

这里省略了原论文中的嵌入缩放操作。

### 6.4 现代大语言模型的 RoPE

采用 RoPE 的 Transformer，其处理位置有所不同。

```mermaid
flowchart TD
    A["Token Embedding<br/>X"] --> B["线性投影"]
    B --> C["Query · Q"]
    B --> D["Key · K"]
    B --> E["Value · V"]
    P["位置索引"] --> F["RoPE 旋转"]
    P --> G["RoPE 旋转"]
    C --> F
    D --> G
    F --> H["Q′"]
    G --> I["K′"]
    H --> J["注意力分数计算"]
    I --> J
    J --> K["Softmax"]
    K --> L["加权求和"]
    E --> L
    style F fill:#ede9fe,stroke:#8b5cf6,color:#111827
    style G fill:#ede9fe,stroke:#8b5cf6,color:#111827
    style J fill:#dbeafe,stroke:#3b82f6,color:#111827
```

因此，在讲授现代大语言模型时，需要区分两种位置引入方式。

- 绝对位置嵌入通常在进入 Transformer Block 之前与词元嵌入相加。
- RoPE 通常在每一层注意力模块内部，对 Q、K 向量进行旋转。

## 七、第六步：批量化、填充与掩码

除了前面几个核心步骤，实际工程中还需要解决不同样本长度不一致的问题。

### 7.1 特殊 Token（Special Tokens）

Tokenizer 通常还包含一些具有特殊功能的 Token。

| 特殊 Token | 全称 | 作用 |
|---|---|---|
| BOS | Beginning of Sequence | 序列开始 |
| EOS | End of Sequence | 序列结束 |
| PAD | Padding | 序列填充 |
| UNK | Unknown | 未知词元 |
| MASK | Mask | 遮盖指定词元 |
| CLS | Classification | 聚合分类信息 |
| SEP | Separator | 分隔不同文本 |
| Chat Control Tokens | 对话控制词元 | 标识角色、消息边界等 |

不同模型支持的特殊 Token 并不完全相同。

### 7.2 填充（Padding）

假设有三个样本，分词、编号后的结果分别如下。

```text
样本1：[15, 27, 36, 42, 58, 63]
样本2：[19, 23, 37, 48]
样本3：[12, 26, 31]
```

长度分别为 6、4、3。为了组成一个规则的二维张量，可以使用 PAD 进行填充，假设 PAD ID 为 0。

$$
X_{\text{ids}}=
\begin{bmatrix}
15&27&36&42&58&63\\
19&23&37&48&0&0\\
12&26&31&0&0&0
\end{bmatrix}
$$

此时 $B=3$，$L=6$，张量形状为 $(B,L)=(3,6)$。

### 7.3 填充掩码（Padding Mask）

填充的 Token 没有实际文本含义，因此需要告诉模型哪些位置有效。一种常见的 Attention Mask 表示如下。

$$
M=
\begin{bmatrix}
1&1&1&1&1&1\\
1&1&1&1&0&0\\
1&1&1&0&0&0
\end{bmatrix}
$$

其中，1 表示有效 Token，0 表示填充 Token。

### 7.4 因果掩码（Causal Mask）

对于 GPT、Qwen 等自回归语言模型，训练时还需要限制当前位置只能访问当前及之前的 Token。假设序列长度为 4，可以使用如下可见性矩阵表达。

$$
M_{\text{causal}}=
\begin{bmatrix}
1&0&0&0\\
1&1&0&0\\
1&1&1&0\\
1&1&1&1
\end{bmatrix}
$$

| Query 位置 | Token 0 | Token 1 | Token 2 | Token 3 |
|---|:---:|:---:|:---:|:---:|
| Token 0 | ✅ | — | — | — |
| Token 1 | ✅ | ✅ | — | — |
| Token 2 | ✅ | ✅ | ✅ | — |
| Token 3 | ✅ | ✅ | ✅ | ✅ |

不同掩码解决的问题各有不同。

| 掩码 | 主要作用 |
|---|---|
| Padding Mask | 避免关注填充位置 |
| Causal Mask | 防止访问未来的 Token |
| Loss Mask | 控制哪些位置参与损失计算 |

现代推理框架还可以通过变长序列计算、序列打包等机制减少 Padding 带来的计算浪费。

## 八、从张量形状理解整个前置过程

如果从神经网络及 AI Infra 的角度学习，建议重点关注整个过程中的张量形状变化。假设各维度取值如下。

| 符号 | 含义 | 示例值 |
|---|---|---:|
| B | Batch Size，批量大小 | 4 |
| L | Sequence Length，序列长度 | 128 |
| V | Vocabulary Size，词表大小 | 150000 |
| D | Embedding Dimension，嵌入维度 | 4096 |

整个数据流如下。

```mermaid
flowchart TD
    A["原始文本<br/>4 个文本样本"] --> B["Tokenizer<br/>分词 · 编号 · 截断 · 填充"]
    B --> C["Input IDs<br/>4 × 128 · int64"]
    B --> D["Attention Mask<br/>4 × 128"]
    B --> E["Position IDs<br/>4 × 128"]
    F["Embedding Matrix<br/>150000 × 4096"] --> G["Embedding Lookup<br/>根据 ID 查表"]
    C --> G
    G --> H["Input Embeddings<br/>4 × 128 × 4096 · BF16"]
    H --> I["Transformer Blocks<br/>Attention + FFN"]
    D --> I
    E --> I
    I --> J["Hidden States<br/>4 × 128 × 4096"]
    J --> K["LM Head"]
    K --> L["Logits<br/>4 × 128 × 150000"]
    style B fill:#fef3c7,stroke:#d97706,color:#111827
    style F fill:#dcfce7,stroke:#16a34a,color:#111827
    style H fill:#dcfce7,stroke:#16a34a,color:#111827
    style I fill:#dbeafe,stroke:#2563eb,color:#111827
    style L fill:#ede9fe,stroke:#7c3aed,color:#111827
```

这里以常见 Decoder-only 模型的完整序列前向计算为例，Position IDs 也可以由模型内部生成。

| 阶段 | 张量形状 | 数据类型示例 |
|---|---|---|
| 原始文本 | B 个字符串 | String |
| Input IDs | B × L | INT64 |
| Attention Mask | B × L | INT64 / Bool |
| Position IDs | B × L | INT64 |
| Embedding Matrix | V × D | BF16 |
| Input Embeddings | B × L × D | BF16 |
| Hidden States | B × L × D | BF16 |
| Logits | B × L × V | BF16 / FP32 |

其中最值得掌握的维度变化如下。

$$
\boxed{
(B,L)
\xrightarrow{\text{Embedding}}
(B,L,D)
\xrightarrow{\text{Transformer}}
(B,L,D)
\xrightarrow{\text{LM Head}}
(B,L,V)
}
$$

## 九、哪些步骤属于预处理，哪些属于神经网络？

从严格的工程实现角度来看，需要将前面讨论的步骤划分成不同的层次。

| 所属层次 | 处理步骤 | 是否通常包含可训练参数 | 典型执行设备 |
|---|---|---|---|
| 数据准备 | 数据清洗、过滤、去重 | 否 | CPU |
| 文本处理 | 文本规范化 | 否 | CPU |
| Tokenizer | 分词、词元编号 | 模型训练期间通常固定 | CPU |
| 输入组织 | 截断、填充、批量化 | 否 | CPU / GPU |
| 输入组织 | Mask、Position IDs | 否 | CPU / GPU |
| 神经网络输入层 | Token Embedding | 是 | GPU |
| 位置机制 | 正余弦位置编码 | 否 | GPU |
| 位置机制 | 可学习位置嵌入 | 是 | GPU |
| 位置机制 | 标准 RoPE | 通常否 | GPU |
| 神经网络主体 | Attention、FFN | 是 | GPU |

尤其需要区分三个容易混淆的对象。

| 对象 | 本质 | 如何产生 |
|---|---|---|
| Tokenizer | 文本编码与解码工具 | 通过语料训练分词算法或采用已有规则 |
| Vocabulary | Token 与编号的映射表 | 分词器构建过程中产生 |
| Embedding Matrix | Token 与向量的映射矩阵 | 神经网络训练过程中学习得到 |

**训练 Tokenizer 和训练语言模型，是两个可以独立进行的过程。**

## 十、传统 NLP 与现代 NLP 的前置流程有何不同？

如果从整个 NLP 技术发展历史来看，文本的数值化表示经历了多个阶段。

```mermaid
flowchart TD
    A["原始自然语言"] --> B["文本预处理与切分"]
    B --> C["传统统计 NLP"]
    B --> D["早期深度学习 NLP"]
    B --> E["现代 Transformer NLP"]
    C --> C1["One-Hot / BoW / TF-IDF"]
    C1 --> C2["朴素贝叶斯 / SVM 等"]
    D --> D1["Word2Vec / GloVe / 可训练 Embedding"]
    D1 --> D2["CNN / RNN / LSTM / GRU"]
    E --> E1["Subword Tokenization"]
    E1 --> E2["Token Embedding + 位置机制"]
    E2 --> E3["Transformer"]
    E3 --> E4["上下文化语义表示"]
    style C fill:#fef3c7,stroke:#d97706,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style E fill:#dbeafe,stroke:#2563eb,color:#111827
```

| 特征 | 传统 NLP | RNN 时代 | Transformer 时代 |
|---|---|---|---|
| 基本单位 | 词、字符、N-gram | 词、字符、子词 | 多为子词 |
| 数值化方法 | One-Hot、BoW、TF-IDF | Word Embedding | Token Embedding |
| 向量形式 | 多为稀疏向量 | 稠密向量 | 稠密向量 |
| 顺序信息 | 部分方法丢失 | 时间步递归传递 | 位置机制 |
| 上下文建模 | 人工特征或统计机制 | 隐藏状态 | Self-Attention 等 |
| 特征学习 | 较依赖人工设计 | 神经网络自动学习 | 大规模端到端学习 |

