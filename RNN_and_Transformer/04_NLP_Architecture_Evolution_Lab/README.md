# NLP 模型架构演进与语言建模实践教程

面向已学过单神经元、MLP、前向传播、反向传播、损失函数、优化器和 PyTorch 基础操作，并完成过 CNN 图像分类的学员。每次引入一个研究问题，改变模型、执行训练、观察结果，理解相应机制。

## 目录

- [第一部分　实践导读与知识地图](#part-1)
- [第二部分　建立实验环境](#part-2)
- [第三部分　认识实验工程](#part-3)
- [第四部分　完成第一个 NLP 模型训练实验](#part-4)
- [第五部分　构建、训练与评估 LSTM](#part-5)
- [第六部分　Series A · RNN、LSTM 与 GRU 的演进实验](#part-6)
- [第七部分　Series B · 从序列记忆到文本分类](#part-7)
- [第八部分　Series C · 从分类到序列生成](#part-8)
- [第九部分　引入注意力机制](#part-9)
- [第十部分　引入 Transformer](#part-10)
- [第十一部分　Series D · 自回归语言模型训练](#part-11)
- [第十二部分　从合成数据迁移至真实语料](#part-12)
- [第十三部分　模型性能评估与实验报告](#part-13)
- [第十四部分　提高实验结果的可信度](#part-14)
- [第十五部分　知识体系回顾与最终验收](#part-15)
- [附录一　建议的课堂实践安排](#part-16)
- [附录二　第一次实践的最小命令清单](#part-17)

<a name="part-1"></a>

## 第一部分　实践导读与知识地图

### 第 1 章　我们究竟要通过实验学习什么？

#### 1.1 从图像分类到自然语言处理

在 CNN 猫狗分类实验中，我们依次准备图片及标签、转换为 Tensor、构建 CNN、前向传播、计算损失、反向传播、更新参数、验证与测试、保存模型，最后识别新图片。换成文本后，基本训练逻辑仍然成立，数据表示、网络结构和训练目标发生了变化。

|对比维度|CNN 图像分类|NLP 序列建模|
|---|---|---|
|原始数据|图片|文本|
|基本单位|像素、局部区域|Token|
|预处理|Resize、Normalize|Tokenization、Padding|
|输入|像素值|Token ID|
|特征表示|像素矩阵|Embedding|
|典型输入形状|`[B,C,H,W]`|`[B,T]`|
|常用网络|CNN|RNN、LSTM、Transformer|
|输出|图片类别|类别或 Token 序列|
|损失|CrossEntropyLoss|CrossEntropyLoss|
|优化器|Adam、AdamW|Adam、AdamW|

**顺序关系**决定“我喜欢你。”与“你喜欢我。”的区别，两句字符完全相同。**上下文关系**使“苹果发布了一款新手机。”和“苹果富含多种维生素。”中的“苹果”具有不同语义。

#### 1.2 整体学习路线

```mermaid
flowchart TD
N0["已有基础 · MLP、CNN、PyTorch"] --> N1["Token、ID、Embedding"] --> N2["A 序列记忆 · RNN、LSTM、GRU"] --> N3["B 文本理解 · 双向网络与 Transformer Encoder"] --> N4["C 序列转换 · Seq2Seq、Bahdanau、Luong、Transformer"] --> N5["D 自回归建模 · 循环语言模型与 MiniGPT"] --> N6["现代生成式语言模型"]
```

#### 1.3 各阶段学习任务

|阶段|核心问题|能力|
|---|---|---|
|一|项目如何运行？|环境、工程结构、命令|
|二|文本怎样进入网络？|Token、词表、Embedding、Tensor|
|三|怎样完成一次训练？|训练、评估、保存、推理|
|四|如何记住更远的信息？|对比 RNN、LSTM、GRU|
|五|如何理解完整上下文？|单向与双向建模|
|六|怎样转换序列？|Encoder-Decoder|
|七|如何动态检索？|Bahdanau、Luong|
|八|如何摆脱循环计算？|Transformer|
|九|怎样生成文本？|自回归训练、Decoder-Only|
|十|怎样评价表现？|精度、效率、稳定性与泛化|

<a name="part-2"></a>

## 第二部分　建立实验环境

### 第 2 章　准备 Python 与 PyTorch 环境

#### Step 01　解压项目

```bash
cd 04_NLP_Architecture_Evolution_Lab
```

此后命令均在项目根目录的同一个 Bash 会话中执行。

#### Step 02　准备 Conda 环境

已有 nlplab 环境时跳过创建命令。

```bash
conda create -n nlplab python=3.12 pip -y
conda activate nlplab
which python
python --version
python -m pip --version
```

#### Step 03　检查 GPU 与 PyTorch

```bash
nvidia-smi
python - <<'PY'
import torch
print("PyTorch Version:", torch.__version__)
print("CUDA Version:", torch.version.cuda)
print("CUDA Available:", torch.cuda.is_available())
print("GPU Count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(i, props.name, round(props.total_memory / 1024**3, 2), "GiB")
PY
nvidia-smi --query-gpu=index,name,memory.total --format=csv
export CUDA_VISIBLE_DEVICES=0
```

选择物理卡 1 可改用 `export CUDA_VISIBLE_DEVICES=1`，此时进程内通常编号为 cuda:0。CPU 用户跳过显卡命令。未安装 torch 时先完成下一步，再回来检查。

#### Step 04　安装项目依赖

```bash
cat requirements.txt
# 仅 CPU 且尚未安装 PyTorch 时执行下面一行，GPU 环境跳过
# python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

核心依赖为 torch>=2.2 和 PyYAML>=6。GPU 用户先安装适配驱动的 PyTorch。

#### Step 05　执行单元测试

```bash
python -m unittest discover -s tests -v
```

|测试|验证内容|
|---|---|
|test_alignment|注意力归一化、Padding 屏蔽|
|test_bleu|BLEU 基础计算|
|test_causal|未来信息泄漏检查|
|test_splits|数据划分可复现、输入互斥|

预期 4 项均为 ok，结尾显示 OK。先完成环境验证，暂时不用跑全部 28 组训练。

<a name="part-3"></a>

## 第三部分　认识实验工程

### 第 3 章　理解项目结构和执行流程

#### Step 06　查看项目目录

```bash
tree -L 2
# 没有 tree 时使用
find . -maxdepth 2 -type d | sort
```

根目录包含 README.md、requirements.txt、environment.yml、Makefile。

|目录|职责|优先级|
|---|---|---|
|configs|模型与实验参数|★★★★★|
|data|原始数据、词表、划分|★★★★★|
|src|模型、训练器与评估器|★★★★★|
|scripts|命令入口|★★★★★|
|experiments|批量执行|★★★★|
|outputs|训练结果|★★★★★|
|tests|功能验证|★★★|
|docs|分阶段说明|★★★★|

```mermaid
flowchart TD
U[用户命令] --> S[scripts 命令入口]
C[configs 实验参数] --> S
S --> D[准备数据] --> M[构建模型] --> T[训练] --> E[评估] --> P[推理]
D --> A["data/splits 和 data/tokenizers"]
T --> B["outputs/checkpoints 和 outputs/logs"]
E --> F["outputs/metrics"]
P --> G[预测与可视化]
```

#### Step 07　了解项目命令

```bash
ls scripts/
python scripts/train.py --help
python scripts/inspect_model.py --help
python scripts/predict.py --help
```

|脚本|用途|
|---|---|
|generate_dataset.py|生成合成数据|
|download_dataset.py|下载支持的外部数据|
|check_dataset.py|检查并准备数据|
|prepare_dataset.py|数据准备|
|build_tokenizer.py|构建字符词表|
|inspect_model.py|结构及张量形状|
|train.py|训练|
|evaluate.py|评估权重|
|predict.py|分类及翻译|
|generate.py|文本生成|
|benchmark.py|前向耗时|
|compare.py|比较实验|
|build_report.py|HTML 报告|

R1 多个脚本共享 scripts/cli.py 的参数解析，帮助信息中的参数并非全部适用于每一个入口。

### 第 4 章　理解实验配置

#### Step 08　查看公共配置

```bash
cat configs/common.yaml
```

```yaml
heads: 4
dropout: 0.1
lr: 0.003
clip: 1.0
profiles:
  smoke: {samples: 80, epochs: 1, batch: 16, width: 16, layers: 1, limit: 32}
  demo: {samples: 1600, epochs: 6, batch: 32}
  full: {samples: 20000, epochs: 20, batch: 64}
```

heads 是注意力头数，dropout 是随机失活概率，lr 是学习率，clip 是梯度裁剪阈值。width、layers、limit 分别控制表示宽度、层数和序列长度上限。

|Profile|候选样本 samples|轮数 epochs|批量 batch|目的|
|---|---|---|---|---|
|smoke|80|1|16|快速验证，同时缩小网络|
|demo|1600|6|32|课堂实践|
|full|20000|20|64|完整实验|

demo 与 full 默认沿用模型规模。外部 JSONL 读取全部记录。记忆任务长度单独由 --length 控制。

#### Step 09　查看具体模型配置

```bash
cat configs/memory/lstm.yaml
```

```yaml
layers: 1
limit: 64
model: lstm
task: memory
width: 64
```

单层 LSTM，嵌入和隐藏状态均为 64 维。后面的配置覆盖前面同名参数。

```mermaid
flowchart TD
N0["公共配置 common.yaml"] --> N1["模型配置 lstm.yaml"] --> N2["实验规模 smoke、demo、full"] --> N3["命令行 epochs、length、seed"] --> N4["最终生效配置"] --> N5["构建与训练"]
```

<a name="part-4"></a>

## 第四部分　完成第一个 NLP 模型训练实验

### 第 5 章　实验 A01 · 让 LSTM 记住第一个字符

#### 5.1 明确目标

读完 D 0 5 0 3 5 4 ? 后回答 D。首字符从 A～J 均匀抽取，中间是随机数字，末位固定为问号。模型必须在序列结束时保留起始信息。这个十分类任务排除了词义、语法、歧义与知识等干扰因素。

|输入|标签|
|---|---|
|A725831?|A|
|B481296?|B|
|C318742?|C|
|D050354?|D|
|F963271?|F|

```mermaid
flowchart LR
N0["D"] --> N1["0"] --> N2["5"] --> N3["0"] --> N4["3"] --> N5["5"] --> N6["4"] --> N7["?"] --> N8["预测 D"]
```

#### Step 10　生成数据集

```bash
python scripts/generate_dataset.py --task memory --length 8 --profile demo
```

选择记忆任务、8 字符和课堂规模。R1 默认输出如下。

```text
2db98c4ec459 {'train': 1281, 'valid': 159, 'test': 159} 25
```

依次是数据指纹、训练集、验证集、测试集样本数量与词表大小。1600 条候选按输入去重后剩 1599 条。

#### Step 11　查看数据集文件

```bash
find data/ -type f ! -name '.gitkeep'
KEY=2db98c4ec459
cat data/processed/${KEY}.json
```

data 下 synthetic 保存快照、splits 保存分区、tokenizers 保存词表、processed 保存统计。文件名均为数据指纹加 .json。后续所有示例指纹如有不同，请替换为本地实际值。

#### Step 12　读取实际训练样本

```bash
python - <<'PY'
import json
dataset=json.load(open("data/splits/2db98c4ec459.json", encoding="utf-8"))
for split in ["train","valid","test"]:
    print(split)
    for text,label in dataset[split][:5]:
        print("Input:",text,"Label:",label)
        assert text[0]==label and text[-1]=="?" and len(text)==8
PY
```

测试集第一条 D050354? 的标签为 D，后面用它执行单样本推理。

### 第 6 章　字符如何进入神经网络？

```mermaid
flowchart TD
N0["原始文本 D050354?"] --> N1["字符切分 D、0、5、0、3、5、4、?"] --> N2["词表查询"] --> N3["Token ID 序列"] --> N4["张量 B × T"] --> N5["Embedding"] --> N6["向量序列 B × T × E"] --> N7["LSTM"]
```

#### Step 13　查看词表

```bash
cat data/tokenizers/${KEY}.json
```

|Token|ID|作用|
|---|---|---|
|`<pad>`|0|对齐不同长度|
|`<bos>`|1|标识序列开始|
|`<eos>`|2|标识序列结束|
|`<unk>`|3|词表外字符|
|0～9|4～13|数字按顺序映射|
|?|14|问号|
|A～J|15～24|字母按顺序映射，D 为 18|

记忆任务暂不用 BOS、EOS，项目统一预留。词表总大小为

```math
V=4+10+1+10=25
```

#### Step 14　手动完成字符编码

```bash
python - <<'PY'
import json, torch
vocab=json.load(open("data/tokenizers/2db98c4ec459.json"))
text="D050354?"
ids=[vocab.get(ch,3) for ch in text]
x=torch.tensor([ids],dtype=torch.long)
print(text,ids,x,x.shape,x.dtype)
PY
```

预期 ID 为 [18, 4, 9, 4, 7, 9, 8, 14]，形状 [1,8]，类型 torch.int64。B 为样本数 1，T 为每个样本的 Token 数 8。

```math
X\in\mathbb{N}^{B\times T}
```

ID 只表示索引。D 的编号比 A 大，不代表语义或重要性更大。

### 第 7 章　从 Token ID 到 Embedding

#### Step 15　单独体验 Embedding

```bash
python - <<'PY'
import torch
from torch import nn
torch.manual_seed(17)
x=torch.tensor([[18,4,9,4,7,9,8,14]])
embedding=nn.Embedding(25,64,padding_idx=0)
z=embedding(x)
print(x.shape,embedding.weight.shape,z.shape)
print(z[0,0,:8])
print(torch.equal(z[0,1],z[0,3]))
PY
```

输入 [1,8]，权重 [25,64]，输出 [1,8,64]。重复的 0 查到同一向量，最终打印 True。

```math
W_E\in\mathbb{R}^{25\times64},\qquad e_D=W_E[18]
```

每个整数索引变为 64 维浮点向量。矩阵含 25 × 64 = 1600 个参数。初始向量尚未学到任务表示，训练时随其他参数更新。本例单独创建的层与实际训练权重独立。

<a name="part-5"></a>

## 第五部分　构建、训练与评估 LSTM

### 第 8 章　查看完整模型结构

#### Step 16　执行模型检查

```bash
python scripts/inspect_model.py --config configs/memory/lstm.yaml --profile demo --length 8
# 显式指定 GPU 时在末尾追加 --device cuda:0
```

R1 已修复模型与输入设备不一致的问题。预期结构如下。

```text
Classifier(
  (emb): Embedding(25, 64, padding_idx=0)
  (net): LSTM(64, 64, batch_first=True)
  (head): Sequential(
    (0): Dropout(p=0.1, inplace=False)
    (1): Linear(in_features=64, out_features=10, bias=True)
  )
)
```

检查脚本取 4 个样本，输入 torch.Size([4, 8])，输出 torch.Size([4, 10])。

#### 8.1 网络结构

```mermaid
flowchart TD
 A["输入 B × 8"] --> B["Embedding 25 × 64"] --> C["输出 B × 8 × 64"]
subgraph R["单层 LSTM"]
D["t=1 D"] --> E["t=2 0"] --> F["…"] --> G["t=8 ?"]
end
C --> D
G --> H["最终隐藏状态 B × 64"] --> I["Dropout 0.1"] --> J["Linear 64 → 10"] --> K["Logits B × 10"] --> L["CrossEntropyLoss"]
```

|阶段|训练时形状|
|---|---|
|输入 ID|`[32,8]`|
|Embedding|`[32,8,64]`|
|各时间步输出|`[32,8,64]`|
|最终隐藏状态 h|`[1,32,64]`|
|最终记忆状态 c|`[1,32,64]`|
|取最后一层隐藏状态|`[32,64]`|
|分类器输出|`[32,10]`|
|标签|`[32]`|
|平均损失|标量|

#### 8.2 计算参数量

设输入维度为 I，隐藏维度为 H。PyTorch 单层单向 LSTM 默认有四组计算、两组偏置。

```math
P_{\mathrm{emb}}=25\times64=1600
```

```math
P_{\mathrm{LSTM}}=4H(I+H+2)=4\times64\times(64+64+2)=33280
```

```math
P_{\mathrm{Linear}}=64\times10+10=650
```

```math
P_{\mathrm{Total}}=1600+33280+650=\boxed{35530}
```

核对检查命令输出的参数量。

### 第 9 章　执行第一次完整训练

#### Step 17　先执行快速训练

```bash
python scripts/train.py --config configs/memory/lstm.yaml --profile smoke --length 8
```

检查数据加载、编码、建模、前向、损失、反向、优化器更新、保存与测试链路。宽度仅 16，候选数据 80 条，此时不用关注准确率。

#### Step 18　执行课堂规模训练

```bash
python scripts/train.py --config configs/memory/lstm.yaml --profile demo --length 8
# GPU 可显式追加 --device cuda:0 --seed 17
```

|参数|值|
|---|---|
|模型|单层 LSTM|
|训练、验证、测试|1281、159、159|
|Embedding Dim / Hidden Size|64 / 64|
|Epochs / Batch Size|6 / 32|
|Learning Rate|0.003|
|Optimizer|AdamW|
|Gradient Clip|1.0|
|Dropout|0.1|
|Loss|CrossEntropyLoss|

每轮最后一个小批量也参与更新。

```math
\left\lceil\frac{1281}{32}\right\rceil=41,\qquad 41\times6=246
```

#### 9.1 训练工作流

```mermaid
flowchart TD
A[读取配置] --> B[生成数据与词表] --> C[初始化 LSTM] --> D[初始化 AdamW] --> E[开始一轮] --> F[读取一个 Batch]
F --> G[清空旧梯度] --> H[前向传播] --> I[交叉熵损失] --> J[反向传播] --> K[梯度裁剪] --> L[更新参数] --> M{还有 Batch？}
M -->|是| F
M -->|否| N[验证集评估] --> O{验证损失改善？}
O -->|是| P[保存 best.pt] --> Q{还有 Epoch？}
O -->|否| Q
Q -->|是| E
Q -->|否| R[加载最佳模型] --> S[测试集评估]
```

#### 9.2 核心代码

```bash
cat src/trainers/__init__.py
```

```python
net.train()
for x, y in batches(rows, c, device):
    opt.zero_grad(set_to_none=True)
    loss, pred, mask = objective(net, x, y, c)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), c["clip"], error_if_nonfinite=True)
    opt.step()
```

基本过程与 MLP、CNN 一致。梯度裁剪限制过大的梯度范数，降低梯度爆炸的影响。

### 第 10 章　观察训练日志

#### Step 19　理解每轮输出

|指标|含义|观察重点|
|---|---|---|
|epoch|当前轮次|训练进度|
|train_loss|训练集平均损失|是否下降|
|valid_loss|验证集平均损失|泛化是否改善|
|grad_norm|当轮最大裁剪前梯度范数|异常梯度|
|seconds|当轮训练耗时|效率|
|input_tokens_s|每秒有效输入 Token 数|吞吐|

十类均匀预测时的交叉熵为

```math
\mathcal L=-\ln(1/10)\approx2.3026
```

初期接近 2.3 合理，理想情况下两种损失逐步下降。

|现象|可能原因|检查|
|---|---|---|
|两种损失均下降|正在学习|继续观察|
|均不下降|学习困难、学习率不合适|数据、标签、梯度|
|训练降而验证升|过拟合|数据量、容量、轮数|
|大幅震荡|学习率偏大、梯度不稳|lr、grad_norm|
|NaN|数值异常|学习率、梯度、输入|
|很快接近零|任务简单或泄漏|划分、输入与标签关系|

### 第 11 章　检查训练制品

#### Step 20　查看训练文件

```bash
tree outputs/
KEY=2db98c4ec459
RUN=memory/demo/${KEY}/lstm-s17-e6
CK=outputs/checkpoints/${RUN}/best.pt
ls -lh "$CK"
python -m json.tool outputs/logs/${RUN}.json
python -m json.tool outputs/metrics/${RUN}.json
```

lstm-s17-e6 表示 LSTM、种子 17、6 轮。checkpoints 保存权重，logs 保存配置与历史，metrics 保存测试指标。验证损失最低的一轮才写入 best.pt，可能早于最后一轮。

#### Step 21　查看权重内部结构

```bash
python - <<'PY'
import torch
path="outputs/checkpoints/memory/demo/2db98c4ec459/lstm-s17-e6/best.pt"
ckpt=torch.load(path,map_location="cpu",weights_only=True)
print(ckpt.keys(), "Best Epoch:",ckpt["epoch"])
for name,value in ckpt["state"].items():
    print(f"{name:30s} {tuple(value.shape)}")
PY
```

```text
emb.weight                     (25, 64)
net.weight_ih_l0               (256, 64)
net.weight_hh_l0               (256, 64)
net.bias_ih_l0                 (256,)
net.bias_hh_l0                 (256,)
head.1.weight                  (10, 64)
head.1.bias                    (10,)
```

输入门、遗忘门、候选记忆状态与输出门拼接后得到

```math
4H=4\times64=256
```

### 第 12 章　模型评估与推理

#### Step 22　重新评估模型

```bash
python scripts/evaluate.py --checkpoint "$CK"
```

指标包括 loss、accuracy 与 macro_f1。Macro-F1 对各类别 F1 取算术平均。十类均匀随机猜测期望准确率约为 10%。

```math
\mathrm{Accuracy}=\frac{N_{\mathrm{correct}}}{N_{\mathrm{test}}}
```

#### Step 23　执行单样本推理

```bash
for text in 'D050354?' 'A725831?' 'F963271?'; do
    python scripts/predict.py --checkpoint "$CK" --text "$text"
done
```

目标依次为 D、A、F。预测错误时可尝试增加轮数重新训练。

```bash
python scripts/train.py --config configs/memory/lstm.yaml --profile demo --length 8 --epochs 15
CK=outputs/checkpoints/memory/demo/${KEY}/lstm-s17-e15/best.pt
```

#### Step 24　查看所有类别的预测概率

以下沿用 6 轮权重。若要比较 15 轮结果请改文件名。

```bash
python - <<'PY'
import torch
from src.models import build
path="outputs/checkpoints/memory/demo/2db98c4ec459/lstm-s17-e6/best.pt"
ckpt=torch.load(path,map_location="cpu",weights_only=True)
config=ckpt["config"]
model=build(config)
model.load_state_dict(ckpt["state"])
model.eval()
text="D050354?"
x=torch.tensor([[config["ids"].get(ch,3) for ch in text]])
with torch.no_grad():
    logits=model(x)
    probs=torch.softmax(logits,dim=-1)
print("Input:",text)
for label,prob in zip(config["labels"],probs[0].tolist()):
    print(f"{label}: {prob:.6f}")
print("Prediction:",config["labels"][probs.argmax().item()])
PY
```

检查 D 的概率是否最高，其他类别是否接近零，有无相近候选。更换输入观察置信度。阶段验收要求能独立解释字符编码、查表、循环处理、隐藏状态分类、交叉熵、最佳权重选择及加载预测。

<a name="part-6"></a>

## 第六部分　Series A · RNN、LSTM 与 GRU 的演进实验

### 第 13 章　固定模型，改变序列长度

#### Step 25　训练不同长度的 LSTM

```bash
python scripts/train.py --config configs/memory/lstm.yaml --profile demo --lengths 8 16 32 64 128 256
```

|实验|长度|干扰字符|
|---|---|---|
|A01|8|6|
|A02|16|14|
|A03|32|30|
|A04|64|62|
|A05|128|126|
|A06|256|254|

起始信息需经过更多时间步。六个长度独立训练，不能据此推断短序列训练后的长序列外推。

### 第 14 章　固定任务，改变模型结构

#### Step 26　训练 Vanilla RNN

```bash
python scripts/train.py --config configs/memory/rnn.yaml --profile demo --lengths 8 16 32 64 128 256
```

#### Step 27　训练 GRU

```bash
python scripts/train.py --config configs/memory/gru.yaml --profile demo --lengths 8 16 32 64 128 256
```

也可以用一条命令替代 Step 25～27，合计 3 × 6 = 18 组。重复执行会覆盖同路径结果。

```bash
bash experiments/run_memory.sh --profile demo --lengths 8 16 32 64 128 256
```

#### Step 28　比较实验结果

```bash
python scripts/compare.py --task memory --models rnn lstm gru
python - <<'PY'
import json
from pathlib import Path
rows=[]
for path in Path("outputs/metrics/memory/demo").rglob("*-s17-e6.json"):
    d=json.loads(path.read_text())
    rows.append(tuple(d[k] for k in ("length","model","accuracy","macro_f1","parameters","train_s")))
print("Length  Model  Accuracy  Macro-F1  Params  Seconds")
for length,model,acc,f1,params,seconds in sorted(rows):
    print(f"{length:6} {model:6} {acc:9.4f} {f1:9.4f} {params:7} {seconds:8.2f}")
PY
```

|长度|RNN Accuracy|LSTM Accuracy|GRU Accuracy|
|---|---|---|---|
|8|待测|待测|待测|
|16|待测|待测|待测|
|32|待测|待测|待测|
|64|待测|待测|待测|
|128|待测|待测|待测|
|256|待测|待测|待测|

|模型|循环层参数|总参数|
|---|---|---|
|RNN|8320|10570|
|GRU|24960|27210|
|LSTM|33280|35530|

宽度均为 64，但容量不同。RNN 以隐藏状态传递历史，LSTM 用记忆状态和门控控制信息，GRU 简化门控。更好表现可能同时来自机制和参数量，需另做等参数实验。序列越长可能越难学。梯度裁剪不能直接解决梯度消失。若都表现差，检查训练集能否拟合，再增加轮数或调整学习率。

<a name="part-7"></a>

## 第七部分　Series B · 从序列记忆到文本分类

### 第 15 章　为什么需要考虑词序？

#### Step 29　准备文本分类数据集

```bash
python scripts/generate_dataset.py --task classification --profile demo
python - <<'PY'
import json
data=json.load(open("data/splits/61485bfaf402.json"))
for text,label in data["train"][:10]:
    print(text,"=>",label)
PY
```

模板“第3部电影开头无聊，但结尾精彩。”标为 1，“第8部动画开头精彩，但结尾无聊。”标为 0。结尾评价词决定正负，用于检验顺序与位置。

### 第 16 章　建立忽略词序的基线模型

#### Step 30　查看 Mean Pooling 模型

```bash
python scripts/inspect_model.py --config configs/classification/mean_pooling.yaml --profile demo
```

```mermaid
flowchart TD
N0["输入文本"] --> N1["字符级 Tokenization"] --> N2["Embedding"] --> N3["Mean Pooling"] --> N4["Linear"] --> N5["正面或负面"]
```

对有效 Token 向量取平均。

```math
h=\frac{1}{T}\sum_{t=1}^{T}e_t
```

加法满足交换律，忽略浮点舍入误差，字符及次数相同则平均向量相同。

#### Step 31　训练模型

```bash
python scripts/train.py --config configs/classification/mean_pooling.yaml --profile demo
KEY=61485bfaf402
CK=outputs/checkpoints/classification/demo/${KEY}/mean_pooling-s17-e6/best.pt
```

#### Step 32　构造对照样本

```bash
python scripts/predict.py --checkpoint "$CK" --text '第3部电影开头无聊，但结尾精彩。'
python scripts/predict.py --checkpoint "$CK" --text '第3部电影开头精彩，但结尾无聊。'
```

两句包含的字符和次数一致，标签相反，平均池化无法稳定区分。接下来加入顺序建模。

### 第 17 章　引入单向循环网络

#### Step 33　依次训练 RNN、LSTM 和 GRU

```bash
for model in rnn lstm gru; do
    python scripts/train.py --config configs/classification/${model}.yaml --profile demo
done
CK=outputs/checkpoints/classification/demo/61485bfaf402/lstm-s17-e6/best.pt
python scripts/predict.py --checkpoint "$CK" --text '第3部电影开头无聊，但结尾精彩。'
python scripts/predict.py --checkpoint "$CK" --text '第3部电影开头精彩，但结尾无聊。'
```

```math
h_t=f(x_t,h_{t-1})
```

各时间步依赖先前状态，调换字符顺序改变计算过程。检查能否区分两句。

### 第 18 章　引入双向循环网络

#### Step 34　训练双向模型

```bash
for model in birnn bilstm bigru; do
    python scripts/train.py --config configs/classification/${model}.yaml --profile demo
done
```

```mermaid
flowchart TD
subgraph F["前向 LSTM"]
F1[开头] --> F2[无聊] --> F3[结尾] --> F4[精彩]
end
subgraph B["反向 LSTM"]
B4[精彩] --> B3[结尾] --> B2[无聊] --> B1[开头]
end
F4 --> C[拼接最终状态]
B1 --> C
C --> L[Linear] --> Y[预测类别]
```

```math
h=[\overrightarrow{h_T};\overleftarrow{h_1}]\in\mathbb{R}^{128}
```

两个方向各 64 维，拼接后分类器输入 128 维。检查 bidirectional=True 和 Linear(in_features=128, out_features=2)。

```bash
python scripts/inspect_model.py --config configs/classification/bilstm.yaml --profile demo
```

标签主要由结尾决定，单向末状态也读过全句，双向模型未必明显领先。

### 第 19 章　引入注意力池化

#### Step 35　训练 BiLSTM 加注意力

```bash
python scripts/train.py --config configs/classification/bilstm_attention.yaml --profile demo
```

保留所有有效位置的输出，学习每个位置的重要程度。

```math
e_t=w^\top h_t+b
```

```math
\alpha_t=\frac{\exp(e_t)}{\sum_j\exp(e_j)},\qquad c=\sum_t\alpha_t h_t
```

```mermaid
flowchart TD
A[BiLSTM] --> B["各位置隐藏状态"]
B --> S[可学习打分层] --> W[Softmax] --> C[加权求和]
B --> C
C --> F[Linear] --> Y[分类结果]
```

整句分类只池化一次。翻译每生成一个目标 Token 都会重新计算注意力。

#### Step 36　比较分类实验

```bash
python scripts/compare.py --task classification --models mean_pooling rnn lstm gru birnn bilstm bigru bilstm_attention
```

保留 transformer_encoder，学习 Transformer 后回来对照。

<a name="part-8"></a>

## 第八部分　Series C · 从分类到序列生成

### 第 20 章　为什么需要 Encoder-Decoder？

D050354? → D 和“这部电影非常精彩。”→ 1 都是 Many-to-One。现在要求“三五八二六”→“35826”，将来扩展到“马哥出品，必属精品。”→“From MageEdu, Excellence Guaranteed.”。输出也变为序列，即 Sequence-to-Sequence。

|维度|文本分类|序列翻译|
|---|---|---|
|输入|一个序列|源序列与右移目标序列|
|输出|一个类别|目标序列|
|标签形状|`[B]`|`[B,T_y]`|
|Logits|`[B,C]`|`[B,T_y,V]`|
|结构|Encoder 加分类头|Encoder 与 Decoder|
|预测|一次分类|逐 Token 生成|

### 第 21 章　准备序列转换数据

#### Step 37　生成翻译数据集

```bash
python scripts/generate_dataset.py --task translation --profile demo
python - <<'PY'
import json
data=json.load(open("data/splits/bfca1de66fbc.json"))
for src,tgt in data["train"][:10]:
    print(src,"=>",tgt)
PY
```

九六零一零零 → 960100，三五八二六 → 35826，七八六四一 → 78641。中文数字逐位转换排除了自然翻译的复杂性，便于研究编码、解码与对齐。成绩不能代表真实中英翻译能力。

### 第 22 章　理解 Encoder、Decoder 与 Teacher Forcing

```text
Encoder Input    三 五 八 二 六
Decoder Input    <BOS> 3 5 8 2 6
Decoder Target   3 5 8 2 6 <EOS>
```

|时间步|输入|预测目标|
|---|---|---|
|1|BOS|3|
|2|3|5|
|3|5|8|
|4|8|2|
|5|2|6|
|6|6|EOS|

训练时使用真实目标前缀，输入与预测目标错开一位。

#### Step 38　查看数据如何进入模型

```bash
cat src/tokenizers/__init__.py
cat src/evaluators/__init__.py
```

```python
d = torch.cat([y.new_ones(len(y), 1), y[:, :-1]], 1)
```

y 包含 EOS。切片去掉最后一列，new_ones 创建编号为 1 的 BOS，沿序列维拼到前方，得到右移后的 Decoder 输入。

### 第 23 章　训练朴素 Encoder-Decoder

#### Step 39　查看 LSTM Seq2Seq 结构

```bash
python scripts/inspect_model.py --config configs/translation/seq2seq_lstm.yaml --profile demo
```

```mermaid
flowchart TD
subgraph EN["Encoder"]
A[三] --> B[五] --> C[八] --> D[二] --> E[六]
end
E --> H[最终隐藏状态 h] --> INIT[初始化 Decoder]
E --> M[最终记忆状态 c] --> INIT
subgraph DE["Decoder"]
F[BOS] --> G[3] --> I[5] --> J[8] --> K[2] --> L[6] --> Z[EOS]
end
INIT --> F
```

#### Step 40　训练四种基础 Seq2Seq 模型

```bash
for model in seq2seq_rnn seq2seq_gru seq2seq_lstm seq2seq_bilstm; do
    python scripts/train.py --config configs/translation/${model}.yaml --profile demo
done
```

依次验证循环编码与解码能否工作、门控是否改善转换、记忆状态是否有帮助、双向编码能否改善输入表示。

#### Step 41　执行自由生成

```bash
KEY=bfca1de66fbc
CK=outputs/checkpoints/translation/demo/${KEY}/seq2seq_lstm-s17-e6/best.pt
python scripts/predict.py --checkpoint "$CK" --text '三五八二六'
```

目标 35826。3582 表示可能遗漏或提前结束，358266 表示重复，35822 表示 Token 错误。它们是错误类型示例，以实际输出为准。

#### Step 42　查看测试集翻译结果

```bash
python - <<'PY'
import json
path="outputs/predictions/translation/demo/bfca1de66fbc/seq2seq_lstm-s17-e6.json"
rows=json.load(open(path))
for row in rows[:20]:
    mark="OK" if row["prediction"]==row["target"] else "FAIL"
    print(row["source"],row["prediction"],row["target"],mark)
PY
```

#### 23.1 为什么 Token 准确率高，整句正确率却可能低？

|指标|含义|
|---|---|
|loss|有效目标位置平均交叉熵|
|token_accuracy|给定真实前缀的 Token 准确率|
|exact_match|自由生成的整句完全匹配率|
|char_bleu|字符级 BLEU|

若各位置独立且预测正确概率均为 90%，长度 10 的序列完全正确的概率为

```math
0.9^{10}\approx34.87\%
```

实际自回归推理还会发生错误传播。训练使用真实前缀，生成依赖模型自己的输出。

<a name="part-9"></a>

## 第九部分　引入注意力机制

### 第 24 章　Bahdanau Attention

固定数量的最终状态可能遗漏长输入中的信息。保留所有编码器隐藏状态，生成各目标 Token 时重新计算源位置的重要性。

```math
H=(h_1,h_2,\ldots,h_{T_x})
```

```mermaid
flowchart TD
subgraph EN["Encoder 输出"]
H1["三 h₁"]
H2["五 h₂"]
H3["八 h₃"]
H4["二 h₄"]
H5["六 h₅"]
end
H1 --> ATT[Attention]
H2 --> ATT
H3 --> ATT
H4 --> ATT
H5 --> ATT
S[上一步状态] --> ATT --> W[注意力权重] --> C[动态上下文向量] --> D[Decoder] --> Y[当前 Token]
S --> D
```

#### Step 43　训练 Bahdanau Attention

```bash
python scripts/train.py --config configs/translation/bahdanau.yaml --profile demo
python scripts/inspect_model.py --config configs/translation/bahdanau.yaml --profile demo
cat src/models/attention/__init__.py
```

```math
e_{t,i}=v^\top\tanh(W_hh_i+W_ss_{t-1})
```

```math
\alpha_{t,i}=\frac{\exp(e_{t,i})}{\sum_j\exp(e_{t,j})}
```

```math
c_t=\sum_i\alpha_{t,i}h_i
```

#### Step 44　生成注意力热力图

```bash
CK=outputs/checkpoints/translation/demo/bfca1de66fbc/bahdanau-s17-e6/best.pt
python scripts/predict.py --checkpoint "$CK" --text '三五八二六' --show-attention
cp outputs/figures/attention.html outputs/figures/bahdanau.html
```

用浏览器打开副本，防止下次生成覆盖原图。以下仅为理想逐位对齐示意，实际权重由模型计算。

|目标 / 源|三|五|八|二|六|
|---|---|---|---|---|---|
|3|高|低|低|低|低|
|5|低|高|低|低|低|
|8|低|低|高|低|低|
|2|低|低|低|高|低|
|6|低|低|低|低|高|

### 第 25 章　Luong Attention

#### Step 45　训练 Luong Dot

```bash
python scripts/train.py --config configs/translation/luong_dot.yaml --profile demo
```

#### Step 46　训练 Luong General

```bash
python scripts/train.py --config configs/translation/luong_general.yaml --profile demo
```

|机制|Query 来源|打分|
|---|---|---|
|Bahdanau|更新前状态|加性|
|Luong Dot|更新后状态|直接点积|
|Luong General|更新后状态|线性变换后点积|

Dot 与 General 的公式依次为

```math
e_{t,i}=s_t^\top h_i
```

```math
e_{t,i}=s_t^\top W_a h_i
```

#### Step 47　批量生成三种注意力热力图

```bash
KEY=bfca1de66fbc
for model in bahdanau luong_dot luong_general; do
    CK=outputs/checkpoints/translation/demo/${KEY}/${model}-s17-e6/best.pt
    python scripts/predict.py --checkpoint "$CK" --text '三五八二六' --show-attention &&
        cp outputs/figures/attention.html outputs/figures/${model}.html
done
ls -lh outputs/figures/
```

比较真实输出、各目标位置的源权重、是否过于分散或重复关注同一位置、参数量和训练耗时。

#### Step 48　生成阶段性比较报告

```bash
python scripts/compare.py --task translation --models seq2seq_lstm seq2seq_bilstm bahdanau luong_dot luong_general
```

默认数字序列仅 5～10 字符，可能不足以展示固定上下文瓶颈。可自备更长 JSONL 对照。

<a name="part-10"></a>

## 第十部分　引入 Transformer

### 第 26 章　Transformer Encoder-Decoder

循环网络即便引入注意力仍依赖时间步。能否直接联系任意两个位置，减少训练时顺序计算？

#### Step 49　查看 Transformer 配置

```bash
cat configs/translation/transformer.yaml
python scripts/inspect_model.py --config configs/translation/transformer.yaml --profile demo
```

|参数|值|
|---|---|
|d_model|64|
|Attention Heads|4|
|Encoder Layers|1|
|Decoder Layers|1|
|FFN Dimension|256|
|Dropout|0.1|
|Max Length|64|
|位置表示|可学习绝对位置嵌入|

每个头的维度为

```math
d_k=64/4=16
```

#### 26.1 Transformer 基本结构

```mermaid
flowchart TD
X[源序列] --> XE["Embedding + Position"]
subgraph EN["Transformer Encoder"]
E1["Multi-Head Self-Attention"] --> E2["Add & Norm"] --> E3["Feed Forward"] --> E4["Add & Norm"]
end
XE --> E1
Y[右移目标序列] --> YE["Embedding + Position"]
subgraph DE["Transformer Decoder"]
D1["Masked Self-Attention"] --> D2["Add & Norm"] --> D3["Cross-Attention"] --> D4["Add & Norm"] --> D5["Feed Forward"] --> D6["Add & Norm"]
end
YE --> D1
E4 -->|Key 和 Value| D3
D6 --> O[Linear] --> Z[目标 Token Logits]
```

#### Step 50　训练 Transformer

```bash
python scripts/train.py --config configs/translation/transformer.yaml --profile demo
```

#### Step 51　执行翻译

```bash
CK=outputs/checkpoints/translation/demo/bfca1de66fbc/transformer-s17-e6/best.pt
python scripts/predict.py --checkpoint "$CK" --text '三五八二六'
```

#### Step 52　比较所有序列转换模型

```bash
python scripts/compare.py --task translation
```

|模型|参数量|Token Accuracy|Exact Match|Char BLEU|训练耗时|
|---|---|---|---|---|---|
|RNN Seq2Seq|—|—|—|—|—|
|GRU Seq2Seq|—|—|—|—|—|
|LSTM Seq2Seq|—|—|—|—|—|
|BiLSTM Seq2Seq|—|—|—|—|—|
|Bahdanau|—|—|—|—|—|
|Luong Dot|—|—|—|—|—|
|Luong General|—|—|—|—|—|
|Transformer|—|—|—|—|—|

小数据与统一学习率下，Transformer 未必最好。综合考虑架构、数据规模、优化策略和预算。

### 第 27 章　回到文本分类验证 Transformer Encoder

#### Step 53　训练 Transformer Encoder

```bash
python scripts/train.py --config configs/classification/transformer_encoder.yaml --profile demo
python scripts/compare.py --task classification
```

```mermaid
flowchart TD
N0["输入文本"] --> N1["Token Embedding"] --> N2["加入 Position Embedding"] --> N3["Transformer Encoder"] --> N4["有效位置 Mean Pooling"] --> N5["Dropout"] --> N6["Linear"] --> N7["分类结果"]
```

回想平均池化怎样丢失顺序、循环状态如何处理词序、BiLSTM 如何利用前后文、注意力池化如何选取信息。自注意力建立上下文关联，还需位置表示区分各位置。

<a name="part-11"></a>

## 第十一部分　Series D · 自回归语言模型训练

### 第 28 章　从序列翻译到下一个 Token 预测

翻译学习给定源序列的条件概率。

```math
P(Y\mid X)
```

现在只给一段文本，让模型预测后续 Token。

```text
原文    马哥出品，必属精品。
Input   <BOS> 马 哥 出 品 ， 必 属 精 品 。
Target  马 哥 出 品 ， 必 属 精 品 。 <EOS>
```

|已知上下文|预测目标|
|---|---|
|BOS|马|
|BOS 马|哥|
|BOS 马 哥|出|
|BOS 马 哥 出|品|
|BOS 马 哥 出 品|，|
|…|…|

每个位置都预测下一个 Token，整段概率分解为

```math
P(x_1,\ldots,x_T)=\prod_{t=1}^{T}P(x_t\mid x_{<t})
```

### 第 29 章　准备语言模型训练语料

#### Step 54　生成语言模型数据集

```bash
python scripts/generate_dataset.py --task language_modeling --profile demo
python - <<'PY'
import json
data=json.load(open("data/splits/a671c3d5e068.json"))
for text,_ in data["train"][:10]:
    print(text)
PY
```

```text
节点856的磁盘出现故障，请检查服务日志。
节点12的缓存出现异常，请检查服务日志。
节点28的网络出现超时，请检查服务日志。
```

模板仅提供原文，训练标签自动构造，不需人工分类标签或单独的翻译目标。

#### Step 55　查看输入与目标的错位关系

```bash
python - <<'PY'
import json
data=json.load(open("data/splits/a671c3d5e068.json"))
text=data["train"][0][0]
inputs=["<BOS>"]+list(text)
targets=list(text)+["<EOS>"]
print("Original:",text)
for x,y in zip(inputs,targets):
    print(f"{x:8s} => {y}")
PY
```

### 第 30 章　从 Bigram 到循环语言模型

#### Step 56　训练 Bigram 语言模型

```bash
python scripts/train.py --config configs/language_modeling/bigram.yaml --profile demo
```

可训练的词表到词表 Logits 映射只能利用一个先前 Token，适合作为基线。

```math
P(x_t\mid x_{t-1})
```

#### Step 57　训练 MLP 语言模型

```bash
python scripts/train.py --config configs/language_modeling/mlp.yaml --profile demo
```

固定窗口扩大到 4 个位置。

```math
P(x_t\mid x_{t-4},\ldots,x_{t-1})
```

#### Step 58　训练循环语言模型

```bash
for model in rnn lstm gru; do
    python scripts/train.py --config configs/language_modeling/${model}.yaml --profile demo
done
```

|维度|RNN 分类器|RNN 语言模型|
|---|---|---|
|输入|Token 序列|Token 序列|
|隐藏状态|最终状态|每个有效时间步|
|输出|分类 Logits|逐位置词表 Logits|
|输出形状|`[B,C]`|`[B,T,V]`|
|标签形状|`[B]`|`[B,T]`|

同一种循环结构通过改变输出方式与训练目标，可以承担不同任务。

### 第 31 章　训练第一个 MiniGPT

#### Step 59　查看 MiniGPT 配置

```bash
cat configs/language_modeling/minigpt_tiny.yaml
python scripts/inspect_model.py --config configs/language_modeling/minigpt_tiny.yaml --profile demo
```

|参数|Tiny|Small|Medium|
|---|---|---|---|
|d_model|128|256|512|
|Layers|2|4|8|
|Attention Heads|4|4|4|
|Context Length|128|256|512|
|FFN Dimension|512|1024|2048|
|词表|训练集构建|训练集构建|训练集构建|

#### 31.1 MiniGPT 基本结构

```mermaid
flowchart TD
A[Token IDs] --> B[Token Embedding] --> C[加入可学习位置嵌入]
subgraph BL["Causal Transformer Block × N"]
D["Masked Multi-Head Self-Attention"] --> E["Residual + LayerNorm"] --> F["Feed Forward Network"] --> G["Residual + LayerNorm"]
end
C --> D
G --> H[LM Head] --> I[Vocabulary Logits] --> J[预测下一个 Token]
```

R1 复用 TransformerEncoderLayer 配合因果掩码，构造 Decoder-Only 的单向自注意力。即便打印出 TransformerEncoder，也应结合掩码、是否存在 Cross-Attention 与训练目标判断实际信息流。

#### Step 60　单独观察 Causal Mask

```bash
python - <<'PY'
import torch
from src.models.transformer import causal
x=torch.tensor([[1,2,3,4,5,6]])
mask=causal(x)
print(mask)
print(mask.int())
PY
```

```text
tensor([[0, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
```

本实现中 0 允许关注，1 禁止关注。训练可以同时计算多个位置，当前位置看不到未来答案。

|Query / Key|BOS|马|哥|出|品|
|---|---|---|---|---|---|
|BOS|✓|×|×|×|×|
|马|✓|✓|×|×|×|
|哥|✓|✓|✓|×|×|
|出|✓|✓|✓|✓|×|
|品|✓|✓|✓|✓|✓|

#### Step 61　训练 MiniGPT-Tiny

```bash
python scripts/train.py --config configs/language_modeling/minigpt_tiny.yaml --profile demo
KEY=a671c3d5e068
CK=outputs/checkpoints/language_modeling/demo/${KEY}/minigpt_tiny-s17-e6/best.pt
```

#### Step 62　执行文本生成

```bash
python scripts/generate.py --checkpoint "$CK" --prompt '节点1的' --temperature 0 --max-new-tokens 30
python scripts/generate.py --checkpoint "$CK" --prompt '节点28的网络' --temperature 0 --max-new-tokens 30
```

观察贪心解码是否延续了语料的表达方式。

#### Step 63　比较不同 Temperature

```bash
for temp in 0 0.3 0.7 1.0 1.5; do
    echo "Temperature = ${temp}"
    python scripts/generate.py --checkpoint "$CK" --prompt '节点1的' --temperature "$temp" --max-new-tokens 30
    echo
done
```

|温度|机制|特征|
|---|---|---|
|0|贪心|每步最高分|
|0.3|低温采样|偏向高概率 Token|
|0.7|中低温采样|一定随机性|
|1.0|原始分布采样|按模型分布抽样|
|1.5|高温采样|分布更平坦|

正温度下，给定各 Token 的 Logit，采样概率为

```math
P_i=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}
```

温度为 0 时直接取 Argmax，避免除零。

### 第 32 章　扩展 MiniGPT 模型规模

#### Step 64　训练 MiniGPT-Small

```bash
python scripts/train.py --config configs/language_modeling/minigpt_small.yaml --profile demo
```

#### Step 65　训练 MiniGPT-Medium

```bash
python scripts/train.py --config configs/language_modeling/minigpt_medium.yaml --profile demo
```

在另一个终端观察 GPU。

```bash
watch -n 1 nvidia-smi
```

关注显存、利用率、耗时、输入吞吐、训练与验证损失、测试困惑度。模板短且规则，扩大模型与窗口未必有收益。宽度、层数、窗口同时变化，不能归因于单一因素。

### 第 33 章　使用 Perplexity 评价语言模型

#### Step 66　比较语言模型实验

```bash
python scripts/compare.py --task language_modeling
```

```math
\mathrm{PPL}=\exp(\mathcal L)
```

```math
\mathcal L=-\frac{1}{N}\sum_{t=1}^{N}\ln P_\theta(x_t\mid x_{<t})
```

下表仅说明数学关系。

|交叉熵|PPL|
|---|---|
|4.0|54.60|
|3.0|20.09|
|2.0|7.39|
|1.0|2.72|
|0.5|1.65|
|0.1|1.11|

测试语料、Tokenizer、截断规则与评估位置一致时，PPL 越低意味着对真实后续 Token 分配的几何平均概率越高。

|模型|参数量|Loss|PPL|Token Accuracy|训练耗时|
|---|---|---|---|---|---|
|Bigram|—|—|—|—|—|
|MLP|—|—|—|—|—|
|RNN|—|—|—|—|—|
|LSTM|—|—|—|—|—|
|GRU|—|—|—|—|—|
|MiniGPT-Tiny|—|—|—|—|—|
|MiniGPT-Small|—|—|—|—|—|
|MiniGPT-Medium|—|—|—|—|—|

<a name="part-12"></a>

## 第十二部分　从合成数据迁移至真实语料

### 第 34 章　使用真实中文情感分类数据集

合成数据便于隔离机制，真实语料用于观察泛化。

#### Step 67　安装可选依赖

```bash
python -m pip install datasets
```

#### Step 68　下载 ChnSentiCorp

```bash
python scripts/download_dataset.py --dataset chnsenticorp
ls -lh data/raw/
head -n 3 data/raw/chnsenticorp.jsonl
```

使用 Hugging Face 上的 lansinuote/ChnSentiCorp。R1 读取镜像的 train 再重新划分。未验证联网下载，镜像不可用时可自备 UTF-8 JSONL。

```jsonl
{"text":"这家酒店的环境非常好，服务也很周到。","label":1}
{"text":"房间很小，而且卫生条件很差。","label":0}
{"text":"交通方便，下次还会选择这里。","label":1}
```

正式实验需准备充分的不同样本。

#### Step 69　检查数据集

```bash
python scripts/check_dataset.py --task classification --file data/raw/chnsenticorp.jsonl
```

#### Step 70　准备数据集与词表

```bash
python scripts/prepare_dataset.py --task classification --dataset chnsenticorp
python scripts/build_tokenizer.py --task classification --dataset chnsenticorp
```

三个入口在 R1 共用读取、检查、划分、建词表的实现。分别展示是为了认识入口，实际操作无需重复。

#### Step 71　使用真实语料训练 BiLSTM

```bash
python scripts/train.py --config configs/classification/bilstm.yaml --profile demo --file data/raw/chnsenticorp.jsonl
```

#### Step 72　执行全部文本分类模型对比

```bash
bash experiments/run_classification.sh --profile demo --file data/raw/chnsenticorp.jsonl
```

比较合成任务上的优势是否保持、截断是否影响判断、UNK 是否过多、从零训练的 Transformer 能否超过循环模型、参数量增加是否过拟合。默认只保留 64 个字符，先统计评论长度再决定是否修改。

### 第 35 章　使用自定义中英平行语料

准备 data/raw/zh_en.jsonl。

```jsonl
{"src":"马哥出品，必属精品。","tgt":"From MageEdu, Excellence Guaranteed."}
{"src":"我喜欢学习人工智能。","tgt":"I like studying artificial intelligence."}
{"src":"今天天气很好。","tgt":"The weather is nice today."}
```

以上仅展示格式。R1 至少需要 20 条不同输入，真实翻译训练需大得多的平行语料。

#### Step 73　检查中英翻译数据

```bash
python scripts/check_dataset.py --task translation --file data/raw/zh_en.jsonl
```

#### Step 74　训练带注意力的 Seq2Seq

```bash
python scripts/train.py --config configs/translation/bahdanau.yaml --profile demo --file data/raw/zh_en.jsonl
```

#### Step 75　训练 Transformer

```bash
python scripts/train.py --config configs/translation/transformer.yaml --profile demo --file data/raw/zh_en.jsonl
```

字符级分词会让每个英文字母、空格、标点占一个位置。64 字符可能截断英文。另建进阶起始配置，在验证集上调优。

```bash
cp configs/translation/transformer.yaml configs/transformer_zh_en.yaml
cat > configs/transformer_zh_en.yaml <<'EOF'
task: translation
model: transformer
width: 256
layers: 3
limit: 256
heads: 4
dropout: 0.1
lr: 0.0003
EOF
python scripts/train.py --config configs/transformer_zh_en.yaml --profile demo --epochs 20 --file data/raw/zh_en.jsonl
```

### 第 36 章　使用 Linux/SRE 领域语料训练 MiniGPT

准备 data/raw/linux_sre.jsonl，使用已授权、清洗、脱敏的语料，补足独立样本。

```jsonl
{"text":"Linux 操作系统通过进程调度机制分配 CPU 时间。"}
{"text":"当 Nginx 返回 502 错误时，可以检查上游服务的运行状态。"}
{"text":"Prometheus 使用时间序列数据模型保存监控指标。"}
{"text":"Kubernetes 通过控制器持续协调实际状态与期望状态。"}
```

#### Step 76　检查领域语料

```bash
python scripts/check_dataset.py --task language_modeling --file data/raw/linux_sre.jsonl
```

#### Step 77　训练领域 MiniGPT

```bash
python scripts/train.py --config configs/language_modeling/minigpt_small.yaml --profile demo --epochs 20 --file data/raw/linux_sre.jsonl
```

把训练末尾打印的 best.pt 路径输入下面的提示。

```bash
read -r -p 'best.pt 路径：' CK
python scripts/generate.py --checkpoint "$CK" --prompt '当 Nginx 返回 502 错误时' --temperature 0.7 --max-new-tokens 100
```

观察是否学到领域术语和表达规律。描述通顺不能证明模型具备可靠的故障诊断能力。

<a name="part-13"></a>

## 第十三部分　模型性能评估与实验报告

### 第 37 章　测量模型前向计算效率

#### Step 78　执行 Benchmark

```bash
CK=outputs/checkpoints/memory/demo/2db98c4ec459/lstm-s17-e6/best.pt
python scripts/benchmark.py --checkpoint "$CK" --device cuda:0
```

CPU 环境改用 --device cpu。加载模型与测试集，构造一个 Batch，预热三次，再执行二十次前向，计算单次平均耗时。假设输出为 batch 32 ms/forward 2.0，则理论前向吞吐为

```math
\mathrm{Throughput}=\frac{32}{0.002}=16000\ \mathrm{samples/s}
```

以上仅为算例。测试不包含完整预处理、网络、排队及逐 Token 生成，不能直接代表线上性能。

### 第 38 章　生成 HTML 实验报告

#### Step 79　生成各系列报告

```bash
python scripts/build_report.py --task memory
python scripts/build_report.py --task classification
python scripts/build_report.py --task translation
python scripts/build_report.py --task language_modeling
```

#### Step 80　生成完整报告

```bash
python scripts/build_report.py --format html
ls -lh outputs/reports/
```

memory.html、classification.html、translation.html、language_modeling.html 和 all.html 展示损失曲线与指标。对比前核对档位和数据指纹。远程 Linux 服务器上执行

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory outputs/reports
```

本地终端将 user@server 替换为实际登录信息，建立 SSH 转发。

```bash
ssh -N -L 8000:127.0.0.1:8000 user@server
```

浏览器访问 [本地实验报告](http://127.0.0.1:8000/all.html)。

<a name="part-14"></a>

## 第十四部分　提高实验结果的可信度

### 第 39 章　使用多个随机种子验证实验结果

单次训练受初始化、批次顺序和随机失活影响。保持数据划分不变，替换种子。

#### Step 81　重复训练

```bash
for seed in 17 29 43; do
    bash experiments/run_memory.sh --profile demo --seed "$seed" --lengths 8 16 32 64
done
```

三个模型、三个种子、四种长度。

```math
3\times3\times4=36
```

#### Step 82　计算平均准确率与标准差

```bash
python - <<'PY'
import json, statistics
from pathlib import Path
from collections import defaultdict
groups=defaultdict(dict)
for path in Path("outputs/metrics/memory/demo").rglob("*.json"):
    d=json.loads(path.read_text())
    log_path=Path("outputs/logs",d["run"]+".json")
    config=json.loads(log_path.read_text())["config"]
    if config["epochs"]!=6 or config["file"]:
        continue
    if config["seed"] not in (17,29,43) or d["length"] not in (8,16,32,64):
        continue
    key=(d["model"],d["length"],config["key"])
    groups[key][config["seed"]]=d["accuracy"]
for (model,length,key),results in sorted(groups.items()):
    values=list(results.values())
    mean=statistics.mean(values)
    std=statistics.stdev(values) if len(values)>1 else float("nan")
    print(f"Model={model:5s} Length={length:3d} N={len(values)} Accuracy={mean:.4f} ± {std:.4f}")
PY
```

核对每组 N=3，结合均值与样本标准差比较表现及波动。

<a name="part-15"></a>

## 第十五部分　知识体系回顾与最终验收

### 第 40 章　重新理解整个架构演进过程

|架构|主要机制|解决的问题|局限|
|---|---|---|---|
|Mean Pooling|特征平均|变长文本分类|忽略词序|
|RNN|循环隐藏状态|顺序建模|长距离依赖困难|
|LSTM|记忆状态与门控|长期信息保存|顺序计算|
|GRU|简化门控|减少部分参数与计算|依赖循环|
|BiLSTM|双向上下文|利用前后文|不宜直接用于标准因果预测|
|Encoder-Decoder|编码解码分离|变长序列转换|固定状态瓶颈|
|Bahdanau|加性注意力|动态检索编码器状态|仍依赖循环|
|Luong|点积与乘性打分|匹配效率|仍需循环解码|
|Transformer Encoder|全局自注意力|上下文表示、并行训练|全注意力计算随长度平方增长|
|Transformer Encoder-Decoder|自注意力与交叉注意力|并行条件建模|自回归推理逐步生成|
|Decoder-Only|因果自注意力|统一自回归建模|依赖训练数据和算力|

**架构决定信息如何流动，训练任务决定数据如何组织，训练目标决定标签如何构造。**

|系列|输入|标签|输出|
|---|---|---|---|
|Memory|字符序列|首字符类别|`[B,10]`|
|Classification|评论文本|情感类别|`[B,2]`|
|Translation|源序列与右移目标序列|目标 Token|`[B,T_y,V]`|
|Language Modeling|右移文本|下一个 Token|`[B,T,V]`|

### 第 41 章　最终实践验收

|编号|任务|标准|
|---|---|---|
|01|环境|识别 CPU/GPU，测试通过|
|02|数据|解释训练、验证、测试划分|
|03|词表|手工完成字符到 ID 的转换|
|04|Embedding|计算参数量和形状|
|05|LSTM|独立训练、评估、保存和预测|
|06|记忆|制作不同长度下三种模型结果表|
|07|分类|用词序互换解释模型差异|
|08|Seq2Seq|解释编码与解码输入|
|09|Teacher Forcing|手动构造右移目标|
|10|注意力|输出并解释三种热力图|
|11|Transformer|区分自注意力和交叉注意力|
|12|MiniGPT|解释因果掩码与标签错位|
|13|生成|比较不同温度|
|14|评价|区分 Accuracy、BLEU、PPL|
|15|报告|比较模型效果和效率|

<a name="part-16"></a>

## 附录一　建议的课堂实践安排

建议用 12～15 小时分阶段实践。

|教学单元|主要内容|小时|
|---|---|---|
|一|环境、结构、配置|0.5|
|二|Token、Embedding、Tensor Shape|1|
|三|LSTM 完整训练推理|1.5|
|四|三种循环网络长期记忆|1|
|五|文本分类与双向网络|1.5|
|六|Encoder-Decoder 与 Teacher Forcing|1.5|
|七|Bahdanau、Luong、热力图|1.5|
|八|Transformer Encoder-Decoder|1.5|
|九|自回归模型与 MiniGPT|2|
|十|性能评估与报告|1|
|合计|十个单元|13|

每天约 7 小时，第一天完成至朴素 Encoder-Decoder，第二天完成注意力、Transformer 与 MiniGPT。外部语料、多个种子和完整规模训练作为课后综合实践。

<a name="part-17"></a>

## 附录二　第一次实践的最小命令清单

```bash
# 1. 激活环境
conda activate nlplab
# 2. 进入项目
cd ~/NLP-Architecture-Evolution-Lab
# 3. 单元测试
python -m unittest discover -s tests -v
# 4. 准备数据
python scripts/generate_dataset.py --task memory --profile demo --length 8
# 5. 查看模型
python scripts/inspect_model.py --config configs/memory/lstm.yaml --profile demo --length 8
# 6. 训练
python scripts/train.py --config configs/memory/lstm.yaml --profile demo --length 8
# 7. 设置权重路径
CK=outputs/checkpoints/memory/demo/2db98c4ec459/lstm-s17-e6/best.pt
# 8. 评估
python scripts/evaluate.py --checkpoint "$CK"
# 9. 推理
python scripts/predict.py --checkpoint "$CK" --text 'D050354?'
# 10. 前向性能
python scripts/benchmark.py --checkpoint "$CK"
# 11. 生成报告
python scripts/build_report.py --task memory
```

建议先完整运行这 11 个操作，再进入架构对比。数据指纹及划分按默认设置给出，精度、收敛和生成质量以实际训练为准。未在读者的 CUDA 服务器上逐项验证。
