# Decoder-Only 架构模型从训练到推理的关键流程

理解 Decoder-Only 架构，除了要理解其内部的 Self-Attention、FFN、Residual Connection、Normalization 等组件之外，还需要从动态的角度理解两个完整的过程。

- **训练（Training）**：模型如何利用已有的文本数据，通过不断预测下一个 Token，学习语言规律、知识及各种能力。
- **推理（Inference）**：模型如何利用训练完成的参数，根据用户提供的输入，逐个生成后续 Token。

这两个过程使用基本相同的神经网络架构和前向传播机制，但在数据组织、计算流程、执行方式、资源消耗等方面存在显著差异。

理解这两个过程，也是后续学习**大模型训练、GPU 显存管理、Prefill、Decode、KV Cache、vLLM、SGLang 以及分布式推理**的基础。

## 一、Decoder-Only 模型从训练到推理的整体流程

首先，从一个模型完整的生命周期来看。

```mermaid
flowchart TD
    A["原始语料<br/>网页、书籍、代码、文档"] --> B["数据清洗与预处理"]
    B --> C["Tokenizer<br/>分词与编号"] --> D["构建训练样本<br/>Input IDs + Labels"]
    E["模型定义与参数初始化"]
    subgraph TRAIN["第一阶段：模型训练"]
        F["Forward<br/>前向传播"] --> G["Loss<br/>计算损失"]
        G --> H["Backward<br/>反向传播"] --> I["Optimizer Step<br/>更新参数"]
        I --> F
    end
    D --> F
    E --> F
    I --> J["预训练模型<br/>Base Model"]
    J --> K["指令微调 SFT"] --> L["偏好对齐<br/>DPO / RLHF 等"]
    L --> M["模型评估与保存"] --> N["模型制品<br/>权重、配置、Tokenizer"]
    subgraph SERVE["第二阶段：模型推理"]
        O["加载模型"] --> R["Prefill"]
        P["用户输入 Prompt"] --> Q["Tokenizer"] --> R
        R --> S["生成首个 Token"] --> T["Decode"]
        T --> U["生成后续 Token"]
        U --> T
        U --> V["Detokenization<br/>还原文本"]
    end
    N --> O
    style TRAIN fill:#eff6ff,stroke:#2563eb,color:#111827
    style SERVE fill:#ecfdf5,stroke:#059669,color:#111827
    style J fill:#fef3c7,stroke:#d97706,color:#111827
    style N fill:#ede9fe,stroke:#7c3aed,color:#111827
```

这是一个典型的对话大模型构建流程。实际项目中，指令微调、偏好对齐等阶段可以根据模型用途选择或调整，基础模型也可以直接用于推理。

| 阶段 | 核心任务 | 主要产出 |
|---|---|---|
| 数据准备 | 将自然语言转换为训练数据 | Token ID 序列 |
| 模型初始化 | 定义架构并初始化参数 | 初始神经网络 |
| 预训练 | 学习语言规律及通用知识 | Base Model |
| 后训练 | 学习指令遵循、交互方式及偏好 | Instruct / Chat Model |
| 评估与保存 | 验证模型能力并保存制品 | 模型文件 |
| 推理初始化 | 加载权重并建立运行环境 | 可执行的模型实例 |
| 推理生成 | 根据输入生成后续 Token | 输出文本 |

在深入这些阶段之前，我们需要先明确训练和推理共同使用的网络结构。

## 二、训练与推理共同使用的模型架构

以现代常见的、采用 Pre-Norm、RMSNorm、RoPE、SwiGLU 的稠密 Decoder-Only Transformer 为例。Decoder-Only 是一类架构，其具体组件可以有所不同。

### 2.1 模型的整体网络结构

```mermaid
flowchart BT
    A["Input IDs<br/>B × L"] --> B["Token Embedding<br/>B × L × D"]
    subgraph BLOCK["Decoder Block × N"]
        X["本层输入"] --> C["RMSNorm"]
        C --> D["Causal Self-Attention<br/>MHA / GQA + RoPE"]
        D --> E["Residual Add"] --> F["RMSNorm"]
        F --> G["FFN / MLP<br/>SwiGLU"] --> H["Residual Add"]
        X -->|"残差连接"| E
        E -->|"残差连接"| H
    end
    B --> X
    H --> I["Final RMSNorm<br/>B × L × D"]
    I --> J["LM Head<br/>D → V"] --> K["Logits<br/>B × L × V"]
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style D fill:#fef3c7,stroke:#d97706,color:#111827
    style G fill:#dcfce7,stroke:#16a34a,color:#111827
    style K fill:#ede9fe,stroke:#7c3aed,color:#111827
```

图中展示的是一个 Block 的内部结构，实际模型将其重复堆叠 N 次，每一层均有自己的残差路径和独立参数。

| 组件 | 英文名称 | 核心职责 |
|---|---|---|
| 词元嵌入层 | Token Embedding | 将离散 Token ID 转换为连续向量 |
| 归一化层 | RMSNorm / LayerNorm | 调节隐藏状态的数值尺度 |
| 位置机制 | RoPE 等 | 引入序列位置信息 |
| 因果自注意力 | Causal Self-Attention | 聚合当前位置及历史位置的信息 |
| 前馈网络 | FFN / MLP | 对每个位置进行非线性特征变换 |
| 残差连接 | Residual Connection | 保留输入信息并改善梯度传播 |
| 最终归一化 | Final Norm | 对模型主体的输出进行归一化 |
| 语言模型输出层 | LM Head | 将隐藏状态映射到词表空间 |

### 2.2 统一使用的模型参数

为了便于后续分析，我们假设有如下一个教学模型。

| 参数 | 符号 | 示例值 |
|---|---|---:|
| Vocabulary Size | V | 100000 |
| Hidden Size | D | 4096 |
| Decoder Layers | N | 32 |
| Attention Heads | H | 32 |
| KV Heads | Hkv | 8 |
| Head Dimension | Dh | 128 |
| FFN Intermediate Size | F | 11008 |
| Batch Size | B | 4 |
| Sequence Length | L | 128 |
| 权重数据类型 | dtype | BF16 |

其中，

$$
D=H\times D_h=32\times128=4096
$$

这是一个采用 GQA（Grouped-Query Attention，分组查询注意力）的假设模型配置，主要用于说明张量形状和资源计算，不特指某个实际发布的模型。B 和 L 是本次计算的输入配置。

### 2.3 一次前向传播的张量变化

```mermaid
flowchart TD
    A["Input IDs<br/>4 × 128<br/>INT64"] --> B["Embedding<br/>4 × 128 × 4096"]
    B --> C["Decoder Block 1<br/>4 × 128 × 4096"]
    C --> D["Decoder Block 2<br/>4 × 128 × 4096"]
    D --> E["……"] --> F["Decoder Block 32<br/>4 × 128 × 4096"]
    F --> G["Final RMSNorm<br/>4 × 128 × 4096"]
    G --> H["LM Head<br/>4096 × 100000"]
    H --> I["Logits<br/>4 × 128 × 100000"]
    style A fill:#dbeafe,stroke:#2563eb,color:#111827
    style B fill:#dcfce7,stroke:#16a34a,color:#111827
    style I fill:#fef3c7,stroke:#d97706,color:#111827
```

最值得关注的维度变化是

$$
(B,L)\rightarrow(B,L,D)\rightarrow(B,L,D)\rightarrow(B,L,V)
$$

**带有 LM Head 的 Decoder-Only 语言模型最终输出词表空间上的 Logits。** 训练阶段根据 Logits 和 Labels 计算损失，推理阶段根据 Logits 选择下一个 Token。这也是训练与推理在计算流程上的一个主要分界点。

## 三、训练阶段之一：训练数据的准备

### 3.1 训练数据从哪里来？

Decoder-Only 基础模型通常采用自监督学习（Self-Supervised Learning）进行预训练，可以使用大量没有经过人工逐条标注的文本，例如互联网网页、图书与百科、新闻与论文、程序代码、技术文档、多语言语料和经过筛选的合成数据。

假设原始训练语料中有这样一段文本。

```text
马哥出品，必属精品。
```

如何将其转换为类似此前 MLP 训练时所使用的特征 X 和标签 Y？

### 3.2 分词与编号

假设 Tokenizer 将其切分为

```text
["马哥", "出品", "，", "必属", "精品", "。"]
```

假设相应词表中的编号如下。

| Token | Token ID |
|---|---:|
| `<BOS>` | 1 |
| `<EOS>` | 2 |
| 马哥 | 1024 |
| 出品 | 3856 |
| ， | 11 |
| 必属 | 7621 |
| 精品 | 5280 |
| 。 | 13 |

添加序列开始和结束标记后，得到

```text
[1, 1024, 3856, 11, 7621, 5280, 13, 2]
```

以上分词和编号均为教学示例。

### 3.3 自动构造输入与标签

对于自回归语言模型而言，训练目标是预测下一个 Token。因此，只需要对原始 Token 序列进行一次错位切片。

```python
tokens = [1, 1024, 3856, 11, 7621, 5280, 13, 2]

input_ids = tokens[:-1]
labels = tokens[1:]
```

得到

```python
input_ids = [1, 1024, 3856, 11, 7621, 5280, 13]
labels = [1024, 3856, 11, 7621, 5280, 13, 2]
```

从文本角度来观察。

| 位置 | Input IDs 对应的 Token | Labels 对应的 Token |
|---:|---|---|
| 0 | BOS | 马哥 |
| 1 | 马哥 | 出品 |
| 2 | 出品 | ， |
| 3 | ， | 必属 |
| 4 | 必属 | 精品 |
| 5 | 精品 | 。 |
| 6 | 。 | EOS |

```mermaid
flowchart TD
    A["原始文本<br/>马哥出品，必属精品。"] --> B["Tokenizer"]
    B --> C["BOS｜马哥｜出品｜，｜必属｜精品｜。｜EOS"]
    C --> D["去掉最后一个 Token"]
    C --> E["去掉第一个 Token"]
    D --> F["Input IDs<br/>BOS｜马哥｜出品｜，｜必属｜精品｜。"]
    E --> G["Labels<br/>马哥｜出品｜，｜必属｜精品｜。｜EOS"]
    F --> H["Decoder-Only 模型"] --> I["Logits"]
    I --> J["Cross Entropy Loss"]
    G --> J
    style F fill:#dbeafe,stroke:#2563eb,color:#111827
    style G fill:#dcfce7,stroke:#16a34a,color:#111827
    style J fill:#fee2e2,stroke:#dc2626,color:#111827
```

这就是自监督学习的核心特点之一。**训练数据自身提供了监督信号。**

实际工程中，有些模型框架允许直接传入与 Input IDs 相同的 Labels，由模型内部完成错位操作。使用这类接口时，需要避免重复错位。

## 四、训练阶段之二：模型初始化

假设我们准备从零开始训练一个 Decoder-Only 模型。除了准备训练数据之外，还需要创建模型本身。

### 4.1 哪些参数需要初始化？

| 组件 | 典型参数 | 是否可训练 |
|---|---|:---:|
| Token Embedding | E | ✓ |
| Query Projection | Wq | ✓ |
| Key Projection | Wk | ✓ |
| Value Projection | Wv | ✓ |
| Attention Output | Wo | ✓ |
| FFN Gate Projection | Wgate | ✓ |
| FFN Up Projection | Wup | ✓ |
| FFN Down Projection | Wdown | ✓ |
| RMSNorm | γ | ✓ |
| LM Head | Wlm | ✓ |
| 标准 RoPE | 旋转频率与位置 | 通常否 |
| Causal Mask | 可见性规则 | 否 |

模型的权重矩阵通常按照特定分布随机初始化，归一化层的缩放参数则通常初始化为 1。部分模型还会让 Embedding 与 LM Head 共享权重。

### 4.2 初始模型具备什么能力？

此时，模型已经具备完整的网络架构，也能够执行前向传播。但它尚未通过语料学习到有效的语言规律。例如，输入“马哥出品，必属”，初始模型可能给出类似这样的概率分布。

| 候选 Token | 假设的预测概率 |
|---|---:|
| 精品 | 0.0012% |
| 天空 | 0.0015% |
| 数据 | 0.0008% |
| 学习 | 0.0011% |
| 其他 Token | 剩余概率 |

假设词表大小为 100000，一个完全均匀的概率分布中，每个 Token 的概率为

$$
P=\frac{1}{100000}=0.00001
$$

对应的交叉熵损失为

$$
-\ln(0.00001)\approx11.51
$$

这里采用自然对数。随机初始化模型的真实初始损失会受到权重初始化、网络深度、Logits 分布等因素影响。训练的目的，就是通过大量训练样本，使模型逐渐提高正确后续 Token 的条件概率。

## 五、训练阶段之三：前向传播（Forward）

仍然假设输入为

```text
BOS｜马哥｜出品｜，｜必属｜精品｜。
```

模型需要一次性完成七个位置的预测。下面用这句话解释位置之间的关系，用第 2.2 节的批量配置展示实际张量形状。

### 5.1 第一步：Token Embedding

输入的 Token ID 是整数编号。模型内部有一个可训练的嵌入矩阵。

$$
X_{\mathrm{ids}}\in\mathbb{Z}^{B\times L},\qquad E\in\mathbb{R}^{V\times D}
$$

按照 Token ID 进行查表，得到

$$
X=E[X_{\mathrm{ids}}],\qquad X\in\mathbb{R}^{B\times L\times D}
$$

| 对象 | 张量形状 |
|---|---|
| Input IDs | 4 × 128 |
| Embedding Matrix | 100000 × 4096 |
| Embedding Output | 4 × 128 × 4096 |

完成这一步以后，每个 Token 都已经转换成了一个 4096 维的向量。

### 5.2 第二步：RMSNorm

进入第一个 Decoder Block 后，首先对隐藏状态进行归一化。对于某个 Token 的隐藏向量 $x=(x_1,x_2,\ldots,x_D)$，其 RMSNorm 计算公式为

$$
\mathrm{RMSNorm}(x)=\frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^{D}x_i^2+\epsilon}}\odot\gamma
$$

其中，$\gamma$ 是可训练的缩放参数，$\epsilon$ 用于防止分母过小，$\odot$ 表示逐元素乘法。归一化前后的张量形状不变。

$$
(B,L,D)\rightarrow(B,L,D)
$$

### 5.3 第三步：计算 Q、K、V

假设归一化后的结果为 $X'$，分别通过三个不同的线性投影。

$$
Q=X'W_Q,\qquad K=X'W_K,\qquad V=X'W_V
$$

| 对象 | 名称 | 职责 |
|---|---|---|
| Q | Query | 表达当前位置需要查询什么信息 |
| K | Key | 表达当前位置可以通过什么特征被匹配 |
| V | Value | 表达当前位置可供其他位置读取的内容 |

在注意力公式里，V 表示值张量；在词表相关的形状中，V 表示词表大小。采用前面假设的 GQA 配置，得到

| 张量 | 投影后的形状 | 拆分多头后的形状 |
|---|---|---|
| Q | 4 × 128 × 4096 | 4 × 32 × 128 × 128 |
| K | 4 × 128 × 1024 | 4 × 8 × 128 × 128 |
| V | 4 × 128 × 1024 | 4 × 8 × 128 × 128 |

32 个 Query Head 共享 8 个 KV Head，每组 4 个 Query Head 共享一组 Key 和 Value。

### 5.4 第四步：引入 RoPE 位置信息

分别对 Q 和 K 进行与其所在位置相关的旋转变换。

$$
Q'_i=R_iQ_i,\qquad K'_j=R_jK_j
$$

其中，$R_i$ 和 $R_j$ 表示由对应位置决定的旋转矩阵，此处采用列向量记法。RoPE 通常作用于 Q 和 K 的全部或部分特征维度，标准实现中不旋转 V。

```mermaid
flowchart TD
    A["Hidden States"] --> B["RMSNorm"]
    B --> C["Wq"] --> F["Q"] --> I["RoPE"] --> K["Q′"]
    B --> D["Wk"] --> G["K"] --> J["RoPE"] --> L["K′"]
    B --> E["Wv"] --> H["V"]
    K --> M["Attention"]
    L --> M
    H --> M
    style I fill:#ede9fe,stroke:#7c3aed,color:#111827
    style J fill:#ede9fe,stroke:#7c3aed,color:#111827
    style M fill:#dbeafe,stroke:#2563eb,color:#111827
```

### 5.5 第五步：因果自注意力计算

对于单个注意力头，其核心计算公式为

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V
$$

这里假设 Q 和 K 已经完成位置旋转，$M$ 为因果掩码。假设忽略 BOS，仅观察六个文本 Token。

| Query / Key | 马哥 | 出品 | ， | 必属 | 精品 | 。 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 马哥 | ✓ | — | — | — | — | — |
| 出品 | ✓ | ✓ | — | — | — | — |
| ， | ✓ | ✓ | ✓ | — | — | — |
| 必属 | ✓ | ✓ | ✓ | ✓ | — | — |
| 精品 | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| 。 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

对于“必属”所在的位置，模型需要预测“精品”。因此，它只能访问“马哥｜出品｜，｜必属”，不能提前看到“精品｜。”。

实际采用加性掩码时，

$$
M_{ij}=\begin{cases}
0,&j\leq i\\
-\infty,&j>i
\end{cases}
$$

经过 Softmax 后，被屏蔽位置的注意力权重为 0。

### 5.6 第六步：多头合并与输出投影

各个 Query Head 分别完成注意力计算，再将结果沿特征维度拼接起来。

$$
O=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_H)W_O
$$

| 计算阶段 | 张量形状 |
|---|---|
| Q | 4 × 32 × 128 × 128 |
| K、V | 4 × 8 × 128 × 128 |
| 注意力权重（逻辑形状） | 4 × 32 × 128 × 128 |
| 每头输出 | 4 × 32 × 128 × 128 |
| 多头合并 | 4 × 128 × 4096 |
| 输出投影 | 4 × 128 × 4096 |

注意，这里序列长度与 Head Dimension 恰好都是 128，二者属于不同的维度。此外，FlashAttention 等实现可以避免在显存中完整保存整个注意力权重矩阵。

### 5.7 第七步：残差连接

注意力计算完成后，将结果与该子层之前的输入相加。

$$
U=X+\mathrm{Attention}(\mathrm{RMSNorm}(X))
$$

这里将 QKV 投影、RoPE、多头合并等过程统一包含在 Attention 模块中。

### 5.8 第八步：前馈神经网络 FFN

现代大语言模型经常使用 SwiGLU 形式的 FFN。首先进行第二次归一化。

$$
U'=\mathrm{RMSNorm}(U)
$$

随后分别执行 Gate Projection 和 Up Projection。

$$
G=U'W_{\mathrm{gate}},\qquad P=U'W_{\mathrm{up}}
$$

进行激活与逐元素相乘。

$$
Z=\mathrm{SiLU}(G)\odot P
$$

最后进行 Down Projection。

$$
F=ZW_{\mathrm{down}}
$$

```mermaid
flowchart TD
    A["输入<br/>4 × 128 × 4096"] --> B["RMSNorm"]
    B --> C["Gate Projection<br/>4096 → 11008"]
    B --> D["Up Projection<br/>4096 → 11008"]
    C --> E["SiLU"] --> F["逐元素相乘"]
    D --> F
    F --> G["Down Projection<br/>11008 → 4096"] --> H["Residual Add"]
    A --> H
    H --> I["输出<br/>4 × 128 × 4096"]
    style E fill:#fef3c7,stroke:#d97706,color:#111827
    style F fill:#dcfce7,stroke:#16a34a,color:#111827
```

经过残差连接后，

$$
X_{\mathrm{next}}=U+F
$$

至此，一个完整的 Decoder Block 计算结束。

### 5.9 第九步：重复执行 N 个 Decoder Block

假设模型共有 32 层。

```mermaid
flowchart LR
    A["Embedding"] --> B["Block 1"] --> C["Block 2"]
    C --> D["……"] --> E["Block 32"] --> F["Final Norm"]
```

每一层都具有独立的可训练参数。各层在输入和输出时通常维持相同的隐藏维度，但隐藏状态的内容不断发生变化。可以将整个过程概括为

$$
X^{(l+1)}=\mathrm{DecoderBlock}^{(l)}(X^{(l)})
$$

经过全部层后，再执行最终归一化。

$$
H=\mathrm{RMSNorm}(X^{(N)})
$$

### 5.10 第十步：LM Head 输出 Logits

此时模型为每个 Token 产生一个 4096 维的隐藏状态。但我们的训练目标是预测下一个 Token，因此需要将 4096 维的隐藏状态映射到 100000 维的词表空间。

$$
W_{\mathrm{lm}}\in\mathbb{R}^{D\times V},\qquad \mathrm{Logits}=HW_{\mathrm{lm}}
$$

张量变化为

$$
(4,128,4096)\rightarrow(4,128,100000)
$$

也就是说，每个位置都产生了 100000 个候选 Token 的预测分数。

| 候选 Token | 假设的 Logit |
|---|---:|
| 精品 | 8.2 |
| 优质 | 6.1 |
| 产品 | 5.3 |
| 学习 | 1.2 |
| 天空 | -2.7 |
| …… | …… |

到这里，神经网络的前向计算已经完成。

## 六、训练阶段之四：损失计算、反向传播与参数更新

### 6.1 计算交叉熵损失

假设模型正在使用如下训练样本。

| Input | BOS | 马哥 | 出品 | ， | 必属 | 精品 | 。 |
|---|---|---|---|---|---|---|---|
| Label | 马哥 | 出品 | ， | 必属 | 精品 | 。 | EOS |

模型执行一次前向传播后，得到每个位置的 Logits。对每个位置沿词表维度执行 Softmax，可以得到条件概率。

$$
p_{t,j}=\frac{e^{z_{t,j}}}{\sum_{k=1}^{V}e^{z_{t,k}}}
$$

其中，$z_{t,j}$ 表示第 t 个位置对第 j 个词表项的预测分数。假设各位置正确标签被赋予的概率如下。

| 输入位置 | 正确标签 | 正确标签的预测概率 | 交叉熵损失 |
|---|---|---:|---:|
| BOS | 马哥 | 0.10 | 2.303 |
| 马哥 | 出品 | 0.40 | 0.916 |
| 出品 | ， | 0.80 | 0.223 |
| ， | 必属 | 0.30 | 1.204 |
| 必属 | 精品 | 0.70 | 0.357 |
| 精品 | 。 | 0.90 | 0.105 |
| 。 | EOS | 0.60 | 0.511 |

单位置损失为

$$
\mathcal{L}_t=-\log p_{t,y_t}
$$

整个序列的平均损失为

$$
\mathcal{L}=-\frac{1}{L}\sum_{t=1}^{L}\log p_{t,y_t}
$$

上述示例中，$\mathcal{L}\approx0.803$。实际工程中，通常直接将 Logits 提供给 CrossEntropyLoss，由其完成数值稳定的 LogSoftmax 与负对数似然计算。

### 6.2 反向传播

完成损失计算以后，需要确定每个可训练参数对损失的影响。通过链式法则计算梯度。

$$
\frac{\partial\mathcal{L}}{\partial W}
$$

反向传播的主要路径如下。

```mermaid
flowchart RL
    A["Loss"] --> B["LM Head"] --> C["Final Norm"]
    C --> D["Decoder Block 32"] --> E["……"]
    E --> F["Decoder Block 1"] --> G["Embedding"]
    style A fill:#fee2e2,stroke:#dc2626,color:#111827
    style D fill:#fef3c7,stroke:#d97706,color:#111827
    style G fill:#dbeafe,stroke:#2563eb,color:#111827
```

进入每一个 Decoder Block 内部后，梯度还需要分别传播到以下部分。

- FFN 的 Gate、Up、Down Projection。
- Attention 的 Q、K、V、O Projection。
- RMSNorm 的缩放参数。
- 残差分支。

最终，参与计算的可训练参数获得相应梯度。Token ID 本身不参与梯度优化，Embedding Matrix 的参数可以被更新。

### 6.3 优化器更新参数

大语言模型训练通常使用 AdamW 等优化器。以最简单的梯度下降形式表示，

$$
W_{t+1}=W_t-\eta\frac{\partial\mathcal{L}}{\partial W_t}
$$

AdamW 还会维护一阶矩、二阶矩等优化器状态，并执行解耦权重衰减。完成参数更新以后，模型继续处理下一个 Batch。

### 6.4 一个完整的训练 Step

```mermaid
flowchart TD
    A["读取一个 Batch"] --> B["Input IDs + Labels"]
    B --> C["清理旧梯度"] --> D["Forward"]
    D --> E["Logits"] --> F["Cross Entropy Loss"]
    F --> G["Backward"] --> H["计算梯度"]
    H --> I["Optimizer Step"] --> J["更新模型权重"]
    J --> K["下一个 Batch"] --> A
    style D fill:#dbeafe,stroke:#2563eb,color:#111827
    style F fill:#fee2e2,stroke:#dc2626,color:#111827
    style G fill:#fef3c7,stroke:#d97706,color:#111827
    style J fill:#dcfce7,stroke:#16a34a,color:#111827
```

对应的 PyTorch 核心训练逻辑可以简化为以下片段。假设模型、设备、数据加载器和优化器已经创建，输入无需填充，标签已在模型外完成错位。

```python
import torch.nn.functional as F

model.train()

for input_ids, labels in dataloader:
    input_ids = input_ids.to(device)
    labels = labels.to(device)

    optimizer.zero_grad(set_to_none=True)

    # 前向传播
    logits = model(input_ids).logits

    # 损失计算，假设 labels 已完成错位
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100
    )

    # 反向传播
    loss.backward()

    # 更新模型参数
    optimizer.step()
```

这个示例省略了混合精度、梯度累积、梯度裁剪、学习率调度和分布式训练等工程细节。即使是几十亿参数的 Transformer 模型，其基本训练闭环仍然与此前介绍的单个神经元、MLP 模型一致。

**模型 → 前向传播 → 损失 → 梯度 → 参数更新。**

## 七、训练阶段之五：预训练与后训练

前面介绍的是训练的基本计算过程。一个能够与用户进行多轮对话的大语言模型，通常需要经历多个不同目标的训练阶段。

### 7.1 预训练（Pretraining）

预训练主要利用大规模语料执行 Next Token Prediction。例如：

```text
Linux系统中的进程调度由……
Kubernetes中的Pod是……
马哥出品，必属……
```

模型通过预测后续 Token，逐渐学习语言规律、事实知识、领域知识以及各种模式。预训练完成后得到的模型通常称为 **Base Model（基础模型）**。基础模型具备文本续写能力，但未必能够按照人类期望的方式稳定执行指令。

### 7.2 监督微调（SFT）

SFT 的全称是 Supervised Fine-Tuning。其主要目标是让基础模型学习如何根据指令生成符合要求的回答。例如：

```json
{
  "messages": [
    {
      "role": "user",
      "content": "什么是Kubernetes？"
    },
    {
      "role": "assistant",
      "content": "Kubernetes是一个开源的容器编排平台。"
    }
  ]
}
```

经过 Chat Template 处理后，可能形成类似的序列。

```text
<user>
什么是Kubernetes？
<assistant>
Kubernetes是一个开源的容器编排平台。
<eos>
```

在许多指令微调方案中，只对 Assistant 回答部分及相应结束标记计算损失。

| 序列区域 | 参与前向计算 | 作为预测目标参与损失 |
|---|:---:|:---:|
| System Prompt | ✓ | 通常否 |
| User Prompt | ✓ | 通常否 |
| Assistant 回答 | ✓ | 是 |
| 回答结束标记 | ✓ | 通常是 |
| Padding | 视实现而定 | 否 |

这里引入了另一种非常重要的 Mask，称为 Loss Mask。

| Mask 类型 | 主要作用 |
|---|---|
| Causal Mask | 决定某个位置可以读取哪些位置 |
| Padding Mask | 避免关注无效填充位置 |
| Loss Mask | 决定哪些预测目标参与损失计算 |

即使 Prompt 部分不直接计算损失，其隐藏状态仍然能够通过回答位置的注意力路径参与梯度传播。

### 7.3 偏好对齐（Preference Alignment）

经过监督微调之后，还可以进一步利用人类偏好或其他评价信号进行训练。常见方法包括：

- RLHF（Reinforcement Learning from Human Feedback）。
- DPO（Direct Preference Optimization）。
- 基于可验证奖励的强化学习等。

这些方法的目标可以包括提高指令遵循能力、回答质量、安全性及特定任务表现。

```mermaid
flowchart LR
    A["随机初始化模型"] --> B["Pretraining<br/>学习语言与知识"]
    B --> C["Base Model"] --> D["SFT<br/>学习指令遵循"]
    D --> E["Instruct Model"] --> F["偏好对齐"] --> G["对话与任务模型"]
    style B fill:#dbeafe,stroke:#2563eb,color:#111827
    style D fill:#dcfce7,stroke:#16a34a,color:#111827
    style F fill:#ede9fe,stroke:#7c3aed,color:#111827
```

各阶段通常可以沿用同一模型主体架构，但使用的数据、损失函数和优化方法有所不同。

## 八、训练阶段之六：模型评估与保存

### 8.1 模型评估

训练完成后，需要在未参与相应参数更新的数据上评估模型。

| 指标 | 主要评估内容 |
|---|---|
| Validation Loss | 验证数据上的预测损失 |
| Perplexity | 语言模型对文本的预测能力 |
| Accuracy | 分类或选择题正确率 |
| Exact Match | 输出与标准答案的完全匹配程度 |
| Pass@k | 代码等任务中多个候选结果的通过情况 |
| 指令遵循率 | 对用户指令的执行能力 |
| 人工评价 | 回答质量、可读性及有用性 |

其中，困惑度（Perplexity，PPL）与以自然对数计算的平均交叉熵的关系为

$$
\mathrm{PPL}=e^{\mathcal{L}}
$$

例如，$\mathcal{L}=0.803$ 时，$\mathrm{PPL}\approx2.23$。比较不同模型的 PPL 时，需要关注分词器、数据集和损失计算口径是否一致。

### 8.2 模型保存

一个典型的 Hugging Face 风格模型目录可能包含以下文件。

```text
model/
├── config.json
├── generation_config.json
├── model-00001-of-00004.safetensors
├── model-00002-of-00004.safetensors
├── model-00003-of-00004.safetensors
├── model-00004-of-00004.safetensors
├── model.safetensors.index.json
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

| 文件 | 功能 |
|---|---|
| config.json | 模型架构、层数、隐藏维度等配置 |
| safetensors | 模型权重 |
| model.safetensors.index.json | 权重分片与参数名称的映射 |
| tokenizer.json | 分词器相关数据 |
| tokenizer_config.json | 分词器配置及可能的对话模板 |
| generation_config.json | 默认生成参数 |
| special_tokens_map.json | 特殊 Token 映射 |

需要区分两类保存结果。

| 内容 | 训练检查点 Checkpoint | 推理模型制品 |
|---|:---:|:---:|
| 模型参数 | ✓ | ✓ |
| 架构配置 | ✓ | ✓ |
| Tokenizer | 通常配套保存 | ✓ |
| 优化器状态 | ✓ | 通常不需要 |
| 学习率调度器状态 | ✓ | 不需要 |
| 当前训练 Step | ✓ | 不需要 |
| 随机数状态 | 恢复训练时有用 | 不需要 |

**训练检查点用于恢复训练，推理制品用于执行模型。** 这也是训练环境和推理环境之间的一个重要交接点。

## 九、推理阶段之一：模型加载与初始化

假设我们已经获得了一个训练完成的 Decoder-Only 模型，接下来需要使用 Transformers、vLLM 或 SGLang 等工具将其运行起来。

### 9.1 推理服务启动过程

```mermaid
flowchart TD
    A["启动推理引擎"] --> B["读取 config.json"]
    B --> C["确定模型架构与参数布局"] --> D["初始化 GPU 与运行时"]
    D --> E["加载模型权重"] --> F["加载 Tokenizer 与 Chat Template"]
    F --> G["初始化计算内核与执行环境"] --> H["规划 KV Cache 显存"]
    H --> I["模型预热与可选计算图捕获"] --> J["启动 API 服务"]
    J --> K["等待推理请求"]
    style E fill:#dbeafe,stroke:#2563eb,color:#111827
    style H fill:#fef3c7,stroke:#d97706,color:#111827
    style K fill:#dcfce7,stroke:#16a34a,color:#111827
```

图中展示的是逻辑阶段，具体引擎的执行顺序可能有所不同。

### 9.2 推理时显存中有哪些内容？

| 显存组成 | 主要用途 |
|---|---|
| Model Weights | 已经训练完成的模型参数 |
| KV Cache | 保存历史 Token 的 K、V |
| Activations | 当前前向传播的中间结果 |
| Workspace | 算子执行所需的临时空间 |
| CUDA Context | GPU 运行时相关资源 |
| CUDA Graph | 可选的计算图相关显存 |
| 其他开销 | 内存分配、通信缓冲区、碎片等 |

将工作空间、上下文及其他开销合并为运行时开销，推理显存可以粗略表示为

$$
M_{\mathrm{inference}}\approx M_{\mathrm{weights}}+M_{\mathrm{KV}}+M_{\mathrm{activations}}+M_{\mathrm{runtime}}
$$

与训练相比，常规推理不需要保存用于参数更新的梯度和优化器状态，也无须为反向传播长期保留各层激活值。

## 十、推理阶段之二：用户请求与 Tokenization

假设用户向模型提交如下请求。

```text
请将“马哥出品，必属精品。”翻译成英文。
```

对于对话模型，推理服务通常需要经过以下几个步骤。

```mermaid
flowchart LR
    A["用户请求"] --> B["Chat Template"] --> C["Tokenizer"]
    C --> D["Input IDs"] --> E["请求调度与资源分配"] --> F["进入 Prefill"]
```

### 10.1 Chat Template

用户输入经过对话模板处理后，可能被组织为：

```text
<system>
你是一个有帮助的AI助手。
<user>
请将“马哥出品，必属精品。”翻译成英文。
<assistant>
```

实际格式由模型训练时所使用的模板决定。

### 10.2 Tokenization

经过分词和编号后，得到整数序列。

```text
[101, 735, 263, 891, ..., 1024, 3856, ..., 729]
```

为便于计算，假设完整 Prompt 包含 128 个 Token。单请求的逻辑输入形状为 $(1,128)$。接下来进入模型推理过程中最重要的两个阶段，即 Prefill（预填充）和 Decode（解码生成）。

## 十一、推理阶段之三：Prefill

### 11.1 什么是 Prefill？

Prefill 是模型处理已经确定的输入 Token、建立上下文表示并为后续生成建立 KV Cache 的阶段。假设输入 Prompt 长度为 128。由于这 128 个 Token 已经全部确定，因此可以在同一层中并行处理这些位置。这与训练时的前向传播非常相似。

```mermaid
flowchart TD
    A["Prompt<br/>128 Tokens"] --> B["Embedding<br/>1 × 128 × 4096"]
    subgraph L1["Decoder Block 1"]
        C["计算全部位置的 Q、K、V"] --> D["Causal Attention + FFN"]
        C --> E["保存第1层 K、V"]
    end
    subgraph LN["Decoder Block 32"]
        F["计算全部位置的 Q、K、V"] --> G["Causal Attention + FFN"]
        F --> H["保存第32层 K、V"]
    end
    B --> C
    D --> M["中间30层"] --> F
    G --> I["取最后一个有效位置的隐藏状态"]
    I --> J["LM Head"] --> K["下一个 Token 的 Logits"]
    K --> L["选择第一个输出 Token"]
    E --> N["KV Cache"]
    H --> N
    M --> N
    style N fill:#fef3c7,stroke:#d97706,color:#111827
    style L fill:#dcfce7,stroke:#16a34a,color:#111827
```

图中省略了部分归一化和残差计算。

### 11.2 Prefill 完成了哪些工作？

#### 第一，处理整个输入序列

将所有输入 Token 转换为上下文化的隐藏状态。

$$
(1,128)\rightarrow(1,128,4096)
$$

#### 第二，为每一层建立 KV Cache

每个 Decoder Block 都会为输入 Token 计算自己的 Key 和 Value。

| 层 | K Cache | V Cache |
|---|---|---|
| Layer 1 | 1 × 8 × 128 × 128 | 1 × 8 × 128 × 128 |
| Layer 2 | 1 × 8 × 128 × 128 | 1 × 8 × 128 × 128 |
| …… | …… | …… |
| Layer 32 | 1 × 8 × 128 × 128 | 1 × 8 × 128 × 128 |

这是逻辑形状，实际推理引擎可能采用分页存储、分块布局或其他内存组织方式。

#### 第三，预测第一个输出 Token

对于普通自回归生成，通常只需要最后一个有效输入位置的隐藏状态执行词表投影。

$$
H_{\mathrm{last}}\in\mathbb{R}^{1\times4096}
$$

$$
\mathrm{Logits}_{\mathrm{next}}=H_{\mathrm{last}}W_{\mathrm{lm}}
$$

得到形状为 $(1,100000)$ 的分数，然后选择第一个输出 Token。例如，假设 `MageEdu` 恰好对应一个 Token，且被选为首个输出。

**第一个输出 Token 通常由 Prefill 阶段末尾的预测产生。** 这也是为什么在大模型推理服务中，Prefill 与 TTFT（Time To First Token，首 Token 延迟）密切相关。端到端 TTFT 还会受到排队等环节的影响。

## 十二、推理阶段之四：Token 选择与采样

模型的 LM Head 输出的是 Logits。但最终需要向用户返回一个确定的 Token，因此还需要执行 Token 选择策略。

### 12.1 Greedy Decoding

直接选择 Logit 最大的 Token。

$$
y_t=\arg\max_j z_j
$$

| Token | Logit | 是否选中 |
|---|---:|:---:|
| MageEdu | 8.2 | ✓ |
| Mage | 7.9 | — |
| The | 5.6 | — |
| Quality | 4.1 | — |

这种方法简单、确定性强，但不一定能够产生整体概率最高的完整序列。

### 12.2 Temperature Sampling

通过温度参数调整概率分布。

$$
P_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
$$

其中 $T>0$。

| Temperature | 典型效果 |
|---|---|
| 接近 0 | 概率集中于高分候选 |
| 0.5 | 相对保守 |
| 1.0 | 使用原始 Softmax 分布 |
| 1.5 | 概率分布更平缓 |

许多推理接口使用 `temperature=0` 表示贪心解码，数学上不能直接除以零。

### 12.3 Top-K 与 Top-P

| 策略 | 核心机制 |
|---|---|
| Greedy | 直接选择分数最高的 Token |
| Temperature | 调整候选概率的集中程度 |
| Top-K | 仅保留概率最高的 K 个候选 |
| Top-P | 按概率降序保留累计概率达到阈值的最小候选集合 |

```mermaid
flowchart LR
    A["Logits"] --> B["Temperature"]
    B --> C["候选过滤<br/>Top-K / Top-P"] --> D["概率归一化"]
    D --> E["随机采样"] --> F["Next Token"]
    A --> G["Argmax"] --> F
```

具体处理顺序与采样器的实现及配置有关。

## 十三、推理阶段之五：Decode 与 KV Cache

这是理解大模型推理性能的核心。

### 13.1 不使用 KV Cache 时会发生什么？

假设用户输入为“请翻译：马哥出品，必属精品。”，令其完整 Token 序列为 Prompt。模型生成过程可能如下。

| 轮次 | 送入模型的完整序列 | 预测结果 |
|---|---|---|
| 1 | Prompt | MageEdu |
| 2 | Prompt + MageEdu | guarantees |
| 3 | Prompt + MageEdu guarantees | quality |
| 4 | Prompt + MageEdu guarantees quality | . |
| 5 | Prompt + MageEdu guarantees quality. | EOS |

假设 Prompt 长度为 128 个 Token，各轮预测结果分别占一个 Token。

| 前向传播轮次 | 需要重新处理的 Token 数 |
|---|---:|
| 第 1 次 | 128 |
| 第 2 次 | 129 |
| 第 3 次 | 130 |
| 第 4 次 | 131 |
| 第 5 次 | 132 |

总共需要处理 $128+129+130+131+132=650$ 个 Token 位置的模型前向计算，其中有大量重复计算。

### 13.2 为什么历史 K、V 可以复用？

因为 Decoder-Only 采用因果自注意力。对于已经处理完成的 Token，追加新的 Token 不会改变它此前能够读取的上下文。例如：

```text
马哥｜出品｜，｜必属
```

追加“精品”后：

```text
马哥｜出品｜，｜必属｜精品
```

原来“必属”所在位置仍然看不到后面的“精品”。在模型参数、位置编码规则和输入前缀保持一致，且推理随机层关闭的条件下，历史位置的隐藏状态以及各层产生的 K、V 可以复用。

因此，可以将这些 K、V 保存起来，供后续 Token 使用。这就是 **KV Cache（键值缓存）**。

### 13.3 为什么只缓存 K、V，而通常不缓存 Q？

对于新的 Token，需要在每层计算

$$
q_t=x_tW_Q,\qquad k_t=x_tW_K,\qquad v_t=x_tW_V
$$

随后，使用当前的 Query 与所有历史 Key 以及当前 Key 进行匹配。下面按位置逐行堆叠，并假设 Q、K 已经完成相应的位置变换。

$$
K_{1:t}=\mathrm{Concat}(K_{1:t-1},k_t)
$$

$$
V_{1:t}=\mathrm{Concat}(V_{1:t-1},v_t)
$$

计算单头输出：

$$
o_t=\mathrm{softmax}\left(\frac{q_tK_{1:t}^{\top}}{\sqrt{d_k}}\right)V_{1:t}
$$

| 对象 | 后续增量计算当前行是否需要 |
|---|:---:|
| 历史 Query | 否 |
| 历史 Key | 是 |
| 历史 Value | 是 |
| 当前 Query | 是 |
| 当前 Key | 是 |
| 当前 Value | 是 |

历史 Query 已经完成了它所在位置的查询任务，后续 Token 会产生自己的 Query。因此，标准增量注意力计算只需要缓存历史 K 和 V。

### 13.4 使用 KV Cache 后的实际计算过程

```mermaid
flowchart TD
    A["Prefill<br/>处理128个Prompt Token"] --> B["KV Cache<br/>128个位置"]
    A --> C["生成 MageEdu"]
    C --> D["Decode Step 1<br/>输入 MageEdu"]
    D --> E["计算新增 Q、K、V"]
    B --> F["读取历史128个位置的 K、V"]
    E --> G["Attention + FFN"]
    F --> G
    E --> H["KV Cache 更新为129个位置"]
    B --> H
    G --> I["生成 guarantees"]
    I --> J["Decode Step 2<br/>输入 guarantees"]
    J --> K["读取历史缓存并计算"]
    H --> K
    K --> L["KV Cache 更新为130个位置"]
    K --> M["生成 quality"]
    style B fill:#fef3c7,stroke:#d97706,color:#111827
    style H fill:#fef3c7,stroke:#d97706,color:#111827
    style L fill:#fef3c7,stroke:#d97706,color:#111827
```

在 Prefill 末尾选出 MageEdu 时，缓存中有 128 个输入位置。第一次 Decode 将 MageEdu 送入模型后，缓存才增至 129 个位置，此时预测出 guarantees。

| 阶段 | 不使用 KV Cache | 使用 KV Cache |
|---|---:|---:|
| Prefill | 128 | 128 |
| Decode 1 | 129 | 1 |
| Decode 2 | 130 | 1 |
| Decode 3 | 131 | 1 |
| Decode 4 | 132 | 1 |
| **累计送入模型计算的位置数** | **650** | **132** |

这里统计的是送入模型各层进行新一轮特征计算的 Token 位置数，不能直接将 650/132 作为真实加速比。使用 KV Cache 后，新 Token 仍然需要读取历史 K、V，并完成注意力计算。

## 十四、Decode 阶段的张量形状变化

这一部分可以直接帮助学员理解为什么 Prefill 和 Decode 具有不同的性能特征。仍然使用前面的教学模型，假设已经缓存 128 个 Prompt Token，现在送入第一个生成的 Token。

### 14.1 Prefill 与 Decode 的张量形状对比

| 张量 | Prefill | 第一次 Decode |
|---|---|---|
| Input IDs | 1 × 128 | 1 × 1 |
| Hidden States | 1 × 128 × 4096 | 1 × 1 × 4096 |
| Q | 1 × 32 × 128 × 128 | 1 × 32 × 1 × 128 |
| 新增 K | 1 × 8 × 128 × 128 | 1 × 8 × 1 × 128 |
| 新增 V | 1 × 8 × 128 × 128 | 1 × 8 × 1 × 128 |
| 可用 K Cache | 1 × 8 × 128 × 128 | 1 × 8 × 129 × 128 |
| 可用 V Cache | 1 × 8 × 128 × 128 | 1 × 8 × 129 × 128 |
| Attention Scores | 1 × 32 × 128 × 128 | 1 × 32 × 1 × 129 |
| Attention Output | 1 × 128 × 4096 | 1 × 1 × 4096 |
| FFN Output | 1 × 128 × 4096 | 1 × 1 × 4096 |
| 用于采样的 Logits | 1 × 100000 | 1 × 100000 |

### 14.2 Attention 计算方式的变化

Prefill 阶段，忽略 Batch 和 Head 维度。

$$
Q\in\mathbb{R}^{128\times128},\qquad K^\top\in\mathbb{R}^{128\times128}
$$

得到

$$
QK^\top\in\mathbb{R}^{128\times128}
$$

第一次 Decode 阶段，

$$
Q\in\mathbb{R}^{1\times128},\qquad K^\top\in\mathbb{R}^{128\times129}
$$

得到

$$
QK^\top\in\mathbb{R}^{1\times129}
$$

这说明 Decode 阶段虽然每次只处理一个新的 Token，但需要访问的历史上下文长度仍在不断增加。

```mermaid
flowchart LR
    subgraph A["Prefill"]
        A1["128 个 Query"] --> A2["匹配128个 Key"]
        A2 --> A3["128 × 128<br/>逻辑注意力矩阵"]
    end
    subgraph B["Decode"]
        B1["1 个新 Query"] --> B2["匹配129个 Key"]
        B2 --> B3["1 × 129<br/>注意力向量"]
    end
    style A fill:#eff6ff,stroke:#2563eb,color:#111827
    style B fill:#ecfdf5,stroke:#16a34a,color:#111827
```

这也是长上下文请求可能导致 Decode 速度下降的重要原因之一。

## 十五、KV Cache 究竟占用多少显存？

对于采用完整历史缓存的 MHA 或 GQA 模型，假设每一层的 K、V 形状一致，则 KV Cache 理论存储量为

$$
M_{\mathrm{KV}}=2\times N\times B\times L\times H_{\mathrm{KV}}\times D_{\mathrm{head}}\times b
$$

| 参数 | 含义 | 示例值 |
|---|---|---:|
| 2 | Key 与 Value | 2 |
| N | 模型层数 | 32 |
| B | 等长缓存的请求数 | 1 |
| L | 已缓存序列长度 | 128 |
| Hkv | KV Head 数量 | 8 |
| Dh | Head Dimension | 128 |
| b | 每个缓存元素占用字节数 | 2 |

### 15.1 每个 Token 的 KV Cache

$$
M_{\mathrm{token}}=2\times32\times8\times128\times2=131072\ \mathrm{Bytes}
$$

即 **128 KiB/Token**。

### 15.2 不同上下文长度的 KV Cache

| 上下文长度 | 单请求 KV Cache |
|---:|---:|
| 128 | 16 MiB |
| 512 | 64 MiB |
| 1024 | 128 MiB |
| 2048 | 256 MiB |
| 4096 | 512 MiB |
| 8192 | 1 GiB |
| 16384 | 2 GiB |
| 32768 | 4 GiB |
| 65536 | 8 GiB |
| 131072 | 16 GiB |

### 15.3 不同并发请求的显存需求

假设每个请求均已缓存 4096 个 Token，且不存在前缀共享。

| 并发请求数 | KV Cache 总量 |
|---:|---:|
| 1 | 512 MiB |
| 4 | 2 GiB |
| 8 | 4 GiB |
| 16 | 8 GiB |
| 32 | 16 GiB |
| 64 | 32 GiB |

上述结果仅包含 KV Cache 的理论有效数据量，不包含分页对齐、内存碎片、模型权重和其他运行时开销。

由此可以发现，模型本身能够加载到 GPU，并不意味着它能够同时支持大量长上下文请求。这也是大模型推理服务需要进行容量规划的重要原因。

## 十六、为什么 Prefill 和 Decode 的性能特征不同？

虽然两个阶段执行的是相同的模型，但它们的输入规模和计算密度存在显著差别。

### 16.1 Prefill 阶段

假设输入长度为 128。对于一个形状为 $4096\times4096$ 的线性层权重矩阵，Prefill 中执行以下矩阵乘法。

```text
(128, 4096) @ (4096, 4096) → (128, 4096)
```

同一份模型权重可以被多个输入位置复用。这种大规模矩阵乘法具有较高的算术强度，更容易发挥 GPU 的并行计算能力。

### 16.2 Decode 阶段

假设单请求每次只有一个新增 Token。同一个线性层执行以下矩阵乘法。

```text
(1, 4096) @ (4096, 4096) → (1, 4096)
```

在这种情况下，仍然需要访问大量权重，但一次只为一个新增 Token 执行计算。同时，还需要读取历史 KV Cache。因此，小 Batch 的 Decode 阶段往往受到显存带宽的明显限制。

### 16.3 两个阶段的核心差异

| 对比维度 | Prefill | Decode |
|---|---|---|
| 输入 Token 数 | 多个 | 通常每请求一个 |
| 计算方式 | 大规模矩阵乘法 | 小矩阵乘法或矩阵向量乘法 |
| 权重复用程度 | 较高 | 小 Batch 时较低 |
| KV Cache | 批量建立 | 增量读取与追加 |
| 注意力规模 | L × L | 1 × 可见键总数（含当前位置） |
| 典型性能瓶颈 | 计算能力 | 显存带宽 |
| 核心延迟指标 | TTFT | TPOT、ITL |
| 典型优化技术 | FlashAttention、Chunked Prefill | Continuous Batching、GQA、量化 |
| 资源调度关注点 | 大块计算及首 Token 延迟 | 持续生成与并发效率 |

TPOT 表示每个输出 Token 的平均生成耗时，ITL 表示相邻输出 Token 之间的时间间隔。这里描述的是典型性能倾向。具体瓶颈还受到 Batch Size、上下文长度、模型架构、硬件和算子实现等因素影响。

这也解释了为什么 vLLM 等推理引擎需要引入 Continuous Batching。当多个请求同时执行 Decode 时，可以将来自不同请求的新增 Token 合并成一个较大的计算批次，提高模型权重的复用率。

## 十七、训练与推理的完整对比

现在，将训练和推理放在同一张图中进行比较。

```mermaid
flowchart TD
    A["训练语料 / 用户输入"] --> B["Tokenizer"] --> C["Input IDs"]
    C --> D["Token Embedding"] --> E["Decoder Blocks × N"]
    E --> F["Final Norm"] --> G["LM Head"] --> H["Logits"]
    subgraph TRAIN["训练路径"]
        I["Labels"] --> J["Cross Entropy"]
        J --> K["Backward"] --> L["Optimizer Step"]
    end
    subgraph INFER["推理路径"]
        M["Sampling / Greedy"] --> N["Next Token"]
        N --> O["追加到已有序列"]
        N --> P["Detokenization"] --> Q["输出文本"]
        R["KV Cache"]
    end
    H --> J
    L -->|"更新参数"| E
    H --> M
    O -->|"未结束时输入新增 Token"| D
    E --> R
    R --> E
    style TRAIN fill:#eff6ff,stroke:#2563eb,color:#111827
    style INFER fill:#ecfdf5,stroke:#16a34a,color:#111827
    style H fill:#fef3c7,stroke:#d97706,color:#111827
```

图中参数更新同时适用于 Embedding、Decoder Blocks、LM Head 等所有参与训练的参数。

| 对比维度 | 训练 Training | 推理 Inference |
|---|---|---|
| 核心目的 | 学习和更新模型参数 | 利用已有参数生成内容 |
| 输入 | 训练样本 | 用户 Prompt 和生成历史 |
| 标签 | 需要监督信号 | 生成时不需要 |
| 前向传播 | 需要 | 需要 |
| 损失计算 | 需要 | 通常不需要 |
| 反向传播 | 需要 | 不需要 |
| 参数更新 | 需要 | 不需要 |
| 优化器 | 需要 | 不需要 |
| Dropout | 按训练配置启用 | 关闭 |
| 位置并行计算 | 通常可以 | Prefill 可以，常规生成逐步执行 |
| Logits | 通常计算所有监督位置 | 通常只需待采样位置 |
| KV Cache | 常规全序列训练通常不使用增量缓存 | 广泛使用 |
| 激活值 | 为反向传播保存或重计算 | 通常按需临时保留 |
| 主要显存消耗 | 权重、梯度、优化器状态、激活值 | 权重、KV Cache、运行时开销 |
| 核心性能指标 | Loss、PPL、训练 Tokens/s、MFU | TTFT、TPOT、吞吐量、并发量 |

## 十八、从 GPU 显存角度进一步理解训练和推理

这里另取一个 7B 参数的模型，即大约 70 亿个参数，用于比较两种显存预算。

### 18.1 推理时的权重显存

使用 BF16 格式。

$$
7\times10^9\times2=14\times10^9\ \mathrm{Bytes}\approx13.04\ \mathrm{GiB}
$$

此时还需要额外预留 KV Cache 和运行时显存。

### 18.2 训练时的显存

假设采用一种典型的混合精度 AdamW 训练配置。

| 内容 | 每个参数占用字节数 | 7B 模型理论占用 |
|---|---:|---:|
| BF16 模型权重 | 2 | 13.04 GiB |
| BF16 梯度 | 2 | 13.04 GiB |
| FP32 主权重 | 4 | 26.08 GiB |
| Adam 一阶矩 | 4 | 26.08 GiB |
| Adam 二阶矩 | 4 | 26.08 GiB |
| **合计** | **16** | **104.31 GiB** |

合计按未舍入的字节数计算。这里还没有包括前向传播的激活值、Attention 中间结果、临时工作空间、通信缓冲区和内存碎片。

不同训练框架对主权重、梯度及优化器状态的数据类型和保存方式可能不同，16 Bytes/Parameter 是一种特定配置下的估算口径。

```mermaid
flowchart TD
    A["相同的 7B 模型"] --> B["训练"]
    A --> C["推理"]
    B --> B1["模型权重与主权重"]
    B --> B2["梯度"]
    B --> B3["优化器状态"]
    B --> B4["激活值"]
    B --> B5["运行时开销"]
    C --> C1["模型权重"]
    C --> C2["KV Cache"]
    C --> C3["临时激活值"]
    C --> C4["运行时开销"]
    style B fill:#fee2e2,stroke:#dc2626,color:#111827
    style C fill:#dcfce7,stroke:#16a34a,color:#111827
```

这也是为什么一张 24GB 显存的 RTX 3090 可以在适当配置下运行一个 7B 的 BF16 推理模型，但无法在全部状态常驻单卡显存的条件下，直接使用上述常规全参数 AdamW 配置训练同一个模型。

## 十九、最后，将整个过程归纳为三个计算闭环

### 19.1 训练闭环

核心目标是让参数逐渐具备正确预测下一个 Token 的能力。

```mermaid
flowchart LR
    A["训练数据"] --> B["前向传播"] --> C["损失计算"]
    C --> D["反向传播"] --> E["更新参数"] --> B
```

核心公式（省略优化器内部状态）：

$$
\theta_{t+1}=\mathrm{Optimizer}(\theta_t,\nabla_\theta\mathcal{L})
$$

### 19.2 推理生成闭环

核心目标是利用已有模型参数生成新的内容。

```mermaid
flowchart LR
    A["Prompt"] --> B["前向传播"] --> C["Logits"]
    C --> D["选择 Token"] --> E["追加到前缀"] --> B
```

按模型原始分布采样时，核心公式为

$$
x_{t+1}\sim P_\theta(x\mid x_{1:t})
$$

### 19.3 KV Cache 增量计算闭环

核心目标是避免重复计算历史 Token 的隐藏状态及其 K、V。

```mermaid
flowchart LR
    A["新增 Token"] --> B["计算 Q、K、V"]
    B --> C["读取历史 KV"] --> D["结合当前 K、V 计算注意力"]
    B --> E["追加新的 K、V"] --> F["KV Cache"]
    F --> C
    D --> G["经后续网络预测下一 Token"] --> A
```

核心公式：

$$
K_{\mathrm{cache}}^{(t)}=\mathrm{Concat}(K_{\mathrm{cache}}^{(t-1)},k_t)
$$

$$
V_{\mathrm{cache}}^{(t)}=\mathrm{Concat}(V_{\mathrm{cache}}^{(t-1)},v_t)
$$

这是一种逻辑上的拼接关系，实际推理引擎可以通过分页内存管理等方式避免每一步重新复制整个缓存。

## 二十、最核心的五个认识

**第一，预训练与推理具有相同的基本预测任务。**

两者都围绕 Next Token Prediction 展开。预训练使用真实文本中的后续 Token 作为监督信号，推理则使用模型生成的 Token 继续构造上下文。

**第二，训练与推理共享同一套模型主体和基本前向传播机制。**

训练需要计算损失、反向传播和更新参数，推理需要进行 Token 选择和自回归生成。

**第三，训练可以并行处理多个目标位置，生成过程具有顺序依赖。**

训练时完整序列已经确定，因果掩码可以控制信息可见性；推理时未来的 Token 尚未产生，常规自回归生成必须逐步推进。

**第四，Prefill 和 Decode 是同一模型在不同输入规模与缓存状态下的执行过程。**

Prefill 处理已有上下文，建立 KV Cache 并预测首个输出 Token；Decode 利用历史缓存，逐步处理新增 Token。

**第五，训练与推理的资源瓶颈具有明显差异。**

训练需要重点关注计算能力、激活值、梯度、优化器状态及分布式通信；推理需要重点关注权重显存、KV Cache、显存带宽、Batch、请求调度及服务延迟。

从 AI Infra 的课程体系来看，这五个认识建立之后，就可以自然地过渡到下一阶段的几个核心专题：

- 大语言模型参数量与显存占用的计算。
- GPU 计算能力、显存带宽与算术强度。
- Prefill 和 Decode 的性能差异。
- KV Cache 的原理、容量计算与优化。
- Continuous Batching 与请求调度。
- vLLM、SGLang 等推理引擎的工作机制。
- 单卡、多卡与分布式推理。

它们共同构成了**从理解大模型的计算原理，到掌握大模型推理基础设施**之间的知识桥梁。

