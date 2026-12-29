# CNN 图像二分类动手实践

CNN网络训练工程实践案例，下面是六组实验的配置概览。

| 实验   | 实验名称              | 网络架构     | 初始化方式      | 训练策略       |
| ------ | --------------------- | ------------ | --------------- | -------------- |
| 01     | 最小 CNN              | Minimal CNN  | 随机初始化      | 全参数训练     |
| 02     | 数据增强              | Minimal CNN  | 随机初始化      | 全参数训练     |
| 03     | 增强型 CNN            | Enhanced CNN | 随机初始化      | 全参数训练     |
| **04** | **ResNet18 从零训练** | **ResNet18** | **随机初始化**  | **全参数训练** |
| 05     | ResNet18 特征提取     | ResNet18     | ImageNet 预训练 | 冻结主干       |
| 06     | ResNet18 全量微调     | ResNet18     | ImageNet 预训练 | 全参数微调     |

它们是六组递进式的实验：

```mermaid
flowchart TB
    A["实验一<br/>Minimal CNN"] --> B["实验二<br/>数据增强"]
    B --> C["实验三<br/>Enhanced CNN"]
    C --> D["实验四<br/>ResNet18 从零训练"]

    D --> E["实验五<br/>预训练 ResNet18<br/>冻结主干"]
    E --> F["实验六<br/>预训练 ResNet18<br/>全量微调"]

    A -.-> A1["理解 CNN 训练闭环"]
    B -.-> B1["理解数据与泛化"]
    C -.-> C1["理解网络容量与正则化"]
    D -.-> D1["理解残差网络与深层架构"]
    E -.-> E1["理解特征复用"]
    F -.-> F1["理解迁移学习与微调"]

    style D fill:#fef3c7,stroke:#d97706,stroke-width:2px
    style E fill:#dbeafe,stroke:#2563eb
    style F fill:#dcfce7,stroke:#16a34a
```

## 快速实践

1. **解压及安装依赖**

```
cd 07_Cats_Ddogs_CNN
pip install -r requirements.txt
```

2. **下载并校验 ModelScope 数据集**

```
python prepare_modelscope.py --full
```

3. **分别启动六组实验**

```
export CUDA_VISIBLE_DEVICES=0

# 实验一：最小 CNN
python train.py --experiment minimal

# 实验二：数据增强
python train.py --experiment augmented

# 实验三：增强型 CNN
python train.py --experiment enhanced

# 实验四：ResNet18 从零训练
python train.py --experiment resnet18-scratch

# 实验五：ResNet18 冻结主干
python train.py --experiment resnet18

# 实验六：ResNet18 全量微调
python train.py --experiment resnet18-finetune
```

默认数据源为 ModelScope。

4. **一键完成六组训练及评估**

也可以直接使用新增的批量执行脚本。

```
CUDA_VISIBLE_DEVICES=0 WORKERS=4 bash run_all.sh
```

后台执行：

```
nohup bash run_all.sh > run_all.log 2>&1 &
```

查看进度：

```
tail -f run_all.log
```

5. **启动推理服务**

以 ResNet18 全量微调模型为例。

```
python app.py \
  --checkpoint checkpoints/resnet18-finetune/best.pth \
  --host 0.0.0.0 \
  --port 7860
```



## 项目全貌与实验目标

给定一张 RGB 图片，如何得到“猫”或“狗”的判断？在这个工程中，一张图片经过解码和缩放，进入卷积网络，最后得到两个分数。训练时我们用已知标签调整参数；推理时我们加载保存下来的参数，对一张新图片做判断。

动手实践时，建议先完成一次 Minimal 实验，再回到模型定义阅读代码。学完后应能独立回答三个问题：**哪一份数据在更新权重？哪个检查点可以交付？换一种训练策略时，究竟改变了什么？**

| 阶段 | 工程入口与框架 | 产物或检查点 |
|---|---|---|
| 数据准备 | dataset.py 分派，prepare_modelscope.py / prepare_hf.py 处理来源，download.py 下载与校验 | train、val、test 各有两个类别目录 |
| 读取样本 | common.py 调用 torchvision ImageFolder、transforms 和 PyTorch DataLoader | 图片批次与整数标签 |
| 训练 | train.py 选择 models/ 下的网络，common.run_epoch 执行一个阶段 | history.csv 和 best.pth |
| 评估 | evaluate.py 读取检查点与独立测试集 | test.json、混淆矩阵 |
| 应用 | predict.py 提供 Predictor，app.py 通过 Gradio 调用同一预测器 | 类别名称和两类分数 |

默认使用ModelScope上的 [XCsunny/cat_vs_dog_class](https://modelscope.cn/datasets/XCsunny/cat_vs_dog_class/files)数据集，其中，训练集每类 3000 张，提供梯度；验证集每类 1000 张，每轮用来选择模型；测试集每类 1000 张，保留到实验方案确定后再计算最终结果。数据集中三组数据都已划分，不需要自行进行随机拆分。

### 六组实验的默认值

| 编号与实验标识 | 输入边长 | 初始化 / 更新范围 | 可训练参数 | 轮数 | 学习率 |
|---|---:|---|---:|---:|---:|
| 01 minimal | 128 | 随机 / 全部 | 23,714 | 30 | 0.001 |
| 02 augmented | 128 | 随机 / 全部 | 23,714 | 30 | 0.001 |
| 03 enhanced | 128 | 随机 / 全部 | 389,410 | 30 | 0.001 |
| 04 resnet18-scratch | 224 | 随机 / 全部 | 11,177,538 | 50 | 0.001 |
| 05 resnet18 | 224 | ImageNet / 新分类头 | 1,026 | 10 | 0.001 |
| 06 resnet18-finetune | 224 | ImageNet / 全部 | 11,177,538 | 20 | 0.0001 |

只有实验 01 不做随机增强。实验 02–06 只在训练时增加随机水平翻转、±10° 旋转及亮度和对比度扰动。六组都用 Adam 和交叉熵。实验编号表示学习顺序，各组独立创建模型，不会自动继承上一组权重。

### 命令行参数介绍

| 参数 | 默认值 | 使用时要知道的事 |
|---|---|---|
| --source / --data | modelscope / data | 数据来源与根目录。hf 默认 data/hf，local 必须指定 --data |
| --experiment | minimal | 选择前一节表中的可用训练方案，该选择也将决定网络、输入尺寸和预处理 |
| --epochs / --lr | 参考前一节的表 | 前者是遍历训练集的次数，后者控制 Adam 的更新尺度。显式给值会覆盖默认值 |
| --batch-size | 32 | 每次更新使用的图片数上限。显存不足先降至 16 或 8 |
| --workers | 0 | 0 表示在主进程读取数据。Linux 可比较 0 与 4 的耗时 |
| --device | auto | 自动优先 CUDA，否则 CPU。可指定 cpu 或 cuda:0 |
| --seed | 42 | 固定 Python 和 PyTorch 随机种子。不同硬件和软件环境仍可能产生差异 |
| --offline | 默认关闭 | 禁止补下载；使用预训练权重时须有缓存 |
| --run | 根据数据源与实验名生成 | 自定义输出目录名。同名重跑会覆盖历史与最佳权重，需要保留时换名 |

## 图片处理机制

图中尺寸按通道、高度、宽度排列，省略最前面的批次维 B。图中每组彩色方片代表一组特征图，真实通道数以标注为准。所有网络的分类头都输出两个未经归一化的分数，即 logits。

### Minimal CNN · 实验 01 和 02

![Minimal CNN 的三个卷积块](figures/minimal.svg)

阅读 models/minimal_cnn.py 时，先看第一个卷积块。16 个卷积核各自跨越 RGB 三个输入通道。3×3 卷积、步幅 1 和填充 1 保留 128×128 的空间尺寸，ReLU 引入非线性，2×2 最大池化再将宽高各缩小一半。

最后一组特征是 64×16×16。全局平均池化（GAP）对每个通道的 256 个值求平均。若把全部空间位置直接接入二分类线性层，需要 16,384×2+2 个参数；GAP 后只需 64×2+2=130 个。代价是分类头无法直接区分这些响应发生在哪个位置。

**手算验收**　带偏置卷积的参数量为输出通道数 ×（输入通道数 × 核高 × 核宽 + 1）。逐层得到 448、4,640、18,496，加上分类头 130，合计 23,714。实验 02 只改变训练图片的呈现方式，因此此数值不变。

### Enhanced CNN · 实验 03

![Enhanced CNN 的四个卷积块与分类头](figures/enhanced.svg)

models/enhanced_cnn.py 的卷积关闭偏置，紧接 BatchNorm2d。BN 对各输出通道归一化，并学习缩放和偏移。四个卷积层共有 387936 个权重，BN 有 960 个可训练参数，分类头有 514 个，合计 389410。运行均值与方差属于模型缓冲区，不计入可训练参数。

训练时 Dropout 随机将部分特征置零，概率为 0.3。验证与推理必须切换到 eval 模式，让 Dropout 停止随机屏蔽，BN 使用保存的运行统计量。

### ResNet18 · 实验 04、05 和 06

![ResNet18 的四个残差阶段与 BasicBlock 内部捷径](figures/resnet18.svg)

models/resnet18.py 复用 torchvision 的 ResNet18。上排是整网，下排展开一个 BasicBlock。主分支计算 F(x)，捷径保留 x 或用投影对齐尺寸，两个分支逐元素相加后通过 ReLU。加法要求通道数和空间尺寸一致。

例如从 Layer 1 的 64×56×56 进入 Layer 2，第一个块在主分支降采样，捷径以步幅 2 的 1×1 卷积和 BN 得到 128×28×28，两个分支才能相加。四个阶段各有两个块，每块两层主分支卷积。按常用命名方式，入口卷积 1 层、主分支卷积 16 层、末端全连接 1 层，共 18 层。

三个实验都把原始分类头换成 512→2 的线性层。**换头只改变输出类别数；初始化决定训练从哪里开始，冻结策略决定哪些权重会更新。**

## Minimal 实践一：建立环境与数据基线

以下使用 Linux Bash。首次操作建议解压到新目录，避免覆盖已有工程。后续命令均在同一终端、同一项目根目录执行。

### 步骤 1　准备 Python 和设备

```bash
cd 07_Cats_Ddogs_CNN
conda create -n cnn python=3.12 -y
conda activate cnn
```

已有可用环境可直接激活。GPU 环境先按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 选择与驱动适配的 torch 和 torchvision 组合。仅 CPU 环境可先执行下面一行。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

然后安装项目依赖并检查。多卡主机先用 nvidia-smi 确认编号，按需设置 CUDA_VISIBLE_DEVICES。只暴露一张卡后，程序内部使用 cuda:0。

```bash
python -m pip install -r requirements.txt
python -m pip check
python - <<'PY'
import torch, torchvision
print(torch.__version__, torchvision.__version__, torch.version.cuda)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
PY
python train.py --help
mkdir -p logs
set -o pipefail
```

**通过条件**　能导入两个库，帮助中出现六组实验名。若预期使用 GPU 却显示 CPU，先核对驱动、环境和 PyTorch 安装版本。pipefail 使训练失败时经 tee 保存日志的管道也能报告失败。

### 步骤 2　先独立准备数据，再离线复查

```bash
python prepare_modelscope.py --full
python dataset.py --source modelscope --offline
```

首次运行按 train、val、test 下载并校验。终端显示的是当前文件的传输进度。**100% 只代表传输结束**，随后还需要看到 SHA256 通过和对应类别的检查结果。终端原位刷新；重定向日志约每 10 秒记录一次。服务器未给出总大小时无法估算百分比。失败最多尝试三次，每次重新下载。

已有非空分区会先检查图片，空分区或缺失分区可由同名 ZIP 重建。--full 逐张解码，常规启动只抽样解码。损坏的非空目录会使程序停止。先将出错分区移到备份位置，再用完整 ZIP 重建，避免误删原始数据。

| 检查位置 | cats | dogs | 作用 |
|---|---:|---:|---|
| data/train | 3,000 | 3,000 | 计算梯度 |
| data/val | 1,000 | 1,000 | 选择检查点 |
| data/test | 1,000 | 1,000 | 最终评估 |

想展示原始标注时，执行 `python prepare_modelscope.py --metadata`，再查看 `head data/train.csv`。训练时 ImageFolder 直接按类别目录名排序得到 cats=0、dogs=1，无需 CSV。避免在类别目录放入隐藏文件和说明文档。

### 步骤 3　检查一个真实批次

先跟踪数据形状，再投入长时间训练。以下命令调用项目自身的加载器和模型，无需另写训练脚本。

```bash
python - <<'PY'
from common import loader
from models import build
import torch
cfg = dict(experiment='minimal', size=128, classes=['cats','dogs'],
           mean=[0.5]*3, std=[0.5]*3)
batches = loader('data', 'train', cfg, 32, 0)
x, y = next(iter(batches))
model = build('minimal')
with torch.no_grad():
    z = model(x)
print(batches.dataset.class_to_idx, len(batches))
print(x.shape, x.dtype, y.shape, y.dtype, z.shape)
print(sum(p.numel() for p in model.parameters()))
assert tuple(x.shape) == (32,3,128,128)
assert y.dtype == torch.long and tuple(z.shape) == (32,2)
PY
```

图片解码为 RGB，缩放至 128×128。ToTensor 把常见 8 位像素转换到 [0,1]，再按通道执行 (x−0.5)/0.5，得到约 [−1,1] 的范围。标签是长度为 32 的 int64 向量，每个元素对应一张图片。模型输出的每一行对应一张图，每一列对应一个类别。

**验收**　应看到 188 个批次、23714 个参数。6,000 = 187×32 + 16，最后一批只有 16 张。计算整轮损失要按样本数加权，common.py 中的 loss.item() × len(y) 正是为此服务。

## Minimal 实践二：训练与选择检查点

### 步骤 4　先跑一轮，再正式训练

```bash
python -u train.py --source modelscope --experiment minimal \
  --epochs 1 --run smoke --offline 2>&1 | tee logs/smoke.log
test -s checkpoints/smoke/best.pth && head outputs/smoke/history.csv
```

这里的一轮会遍历整个训练集和验证集。它用于确认数据能读完、损失有限、检查点能落盘。首次运行可以在另一个终端用 `watch -n 1 nvidia-smi` 观察显存占用。若加载子进程异常，保持 --workers 0 以便阅读原始异常。

```bash
python -u train.py --source modelscope --experiment minimal \
  --epochs 30 --batch-size 32 --lr 0.001 --workers 0 --seed 42 \
  --offline 2>&1 | tee logs/minimal.log
```

正式训练从随机初始化重新开始。smoke 使用单独运行名，避免与正式产物混淆。每轮更新 188 次，30 轮共 5640 次。--offline 只限制下载，不会禁用 GPU。

### 步骤 5　把日志对应到一次更新

阅读 common.py 中的 run_epoch。下面摘出主要计算过程，便于与项目源码对照。

```python
optimizer.zero_grad(set_to_none=True)
logits = model(x)
loss = criterion(logits, y)
loss.backward()
optimizer.step()
```

清除旧梯度后，模型根据当前参数生成两列 logits。CrossEntropyLoss 直接接收 logits 和整数标签，在内部完成相应的对数概率计算。提前加 Softmax 会改变损失的输入。反向传播写入梯度，Adam 才实际更新参数。验证阶段关闭梯度，不调用反向传播和 optimizer.step()。

每 50 个训练 Step 打印一次从本轮开始到当前的样本加权平均损失。每轮结束的 train 与 val 后依次是损失和准确率。训练指标汇总了不断更新的模型，验证指标来自轮末的固定模型。两者即使在同一轮也可能不同。

| 观察到的现象 | 优先检查 | 下一步 |
|---|---|---|
| 两边准确率长期约 50%，损失约 0.693 | 均衡二分类下，均匀预测的损失约为 ln 2 | 抽看图片与标签，检查梯度、学习率和预测是否塌缩到一类 |
| 训练损失持续降，验证损失反升 | 可能过拟合 | 找到最佳轮次，用实验 02 对照 |
| 开始若干分钟无 Step 输出 | 可能仍在下载、解码或未达到 50 批 | 看日志阶段和 GPU 状态，先用 workers=0 排查 |
| CUDA 内存不足 | 输入尺寸、批量和全部梯度开销 | 降低 batch-size，记录变化，避免把不同设置混为一组 |

### 步骤 6　复核为什么选中了这一轮

train.py 用 (验证准确率, −验证损失) 进行比较。准确率优先，同准确率时取更低损失，完全相同时保留先出现的轮次。执行下面的核对，避免只看最后一行日志。

```bash
python - <<'PY'
import csv, torch
with open('outputs/minimal/history.csv') as f:
    best = max(csv.DictReader(f), key=lambda r: (float(r['val_acc']), -float(r['val_loss'])))
ck = torch.load('checkpoints/minimal/best.pth', map_location='cpu', weights_only=True)
print('最佳记录', best)
print('模型配置', ck['config'])
assert ck['epoch'] == int(best['epoch'])
assert abs(ck['val_acc'] - float(best['val_acc'])) < 1e-7
PY
```

检查点包含 state、config、args、epoch、val_acc、val_loss。程序按 config 重建网络和预处理，再加载 state。v3.1 未保存优化器状态，也没有续训入口。请将检查点与 history.csv、运行命令和环境版本一起保留。

## Minimal 实践三：独立评估与推理

### 步骤 7　用未参与选模的数据验收

若仅完成 Minimal，确定方案后就可执行本节。若要比较六组实验，建议先完成下文五组训练并固定方案，再统一测试。避免根据测试集准确率反复调参。

```bash
python evaluate.py --checkpoint checkpoints/minimal/best.pth --offline
python -m json.tool outputs/minimal/test.json
```

评估脚本从检查点读取数据来源，核对文件相对路径和大小构成的签名。移动数据后可以传 --data 指定新的根目录，保持原划分。签名不符时先查是否混用了另一份数据；此签名不能识别所有同大小的文件内容变化。

**如何读混淆矩阵？** 以下数字仅为算例。行表示真实标签，列表示预测标签，请先核对 test.json 的 classes 顺序。

| 真实类别 | 预测 cats | 预测 dogs | 合计 |
|---|---:|---:|---:|
| cats | 860 | 140 | 1,000 |
| dogs | 90 | 910 | 1,000 |

准确率为 (860+910)/2000 = 88.5%。猫的召回率为 86%，狗的召回率为 91%。若只看总准确率，就容易忽略模型把猫认成狗的次数更多。下面直接验证真实报告中的样本数与准确率。

```bash
python - <<'PY'
import json
with open('outputs/minimal/test.json') as f:
    result = json.load(f)
m = result['confusion_matrix']
assert [sum(row) for row in m] == [1000, 1000]
assert abs((m[0][0]+m[1][1])/2000-result['test_accuracy']) < 1e-7
for name, row, i in zip(result['classes'], m, range(2)):
    print(name, 'recall', format(row[i]/sum(row), '.2%'))
PY
```

### 步骤 8　命令行单图、批量与交互预测

```bash
CK=checkpoints/minimal/best.pth
python predict.py --checkpoint "$CK" data/val/cats/cat.3001.jpg
python predict.py --checkpoint "$CK" data/val/cats/cat.3001.jpg data/val/dogs/dog.3001.jpg
python predict.py --checkpoint "$CK" --device cpu
```

最后一条会等待输入，每行输入一张本机图片路径，输入 q 退出。命令中的验证图片用于检查程序；要观察真实使用效果，另选未参与训练的照片。单图预处理后为 [3,128,128]，unsqueeze(0) 增加批次维，模型输出 [1,2]，Softmax 后两列之和约为 1。分数最高的类别即预测值。模型只能二选一，即便输入汽车也会给出猫或狗，分数不代表经过校准的正确率。

### 步骤 9　用浏览器复核同一张图片

```bash
python app.py --checkpoint checkpoints/minimal/best.pth --host 0.0.0.0 --port 7860
```

本机打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，远程使用服务器实际 IP 和端口。0.0.0.0 表示监听所有 IPv4 接口。默认无登录，仅在可信隔离网络开放。单机演示改为 --host 127.0.0.1。需启用登录时，在启动前执行 `read -rs -p 'Password: ' CNN_PASSWORD; export CNN_PASSWORD`，用户名 student。上传限制为 12 MB。

选一张无 EXIF 旋转的普通 RGB 图片，用 CLI 和浏览器分别预测。确认页面上的实验名、最佳轮次与检查点一致，再核对最高分类及两类分数。显示精度和图片解码可能带来小差异。用 Ctrl+C 停止服务。

**完成标准**　能说明一张图如何变成张量，能从 CSV 找到最佳轮次，能用独立测试集复核准确率，还能只凭本项目代码、依赖、检查点和新图片进行推理。至此已完成一次完整工程实践。

## 其余五组实验的特有步骤

下列命令沿用已准备好的 ModelScope 数据。每次执行都会重新建模。完成后将上节命令中的 minimal 替换为对应标识，即可评估和推理。第一次对照建议保持前三组的 batch-size、seed 和 workers 不变。

### augmented：只改变训练输入

```bash
python train.py --source modelscope --experiment augmented --epochs 30 --offline
```

先确认日志中的可训练参数仍为 23,714。打开 common.transform，检查只有 training=True 且实验名不为 minimal 时才添加随机增强。原文件不变，同一张图片在下一轮可以以另一个角度和亮度出现，标签保持不变。下面用固定图片验证这种差异。

```bash
python - <<'PY'
from PIL import Image
from common import transform
import torch
cfg = dict(experiment='augmented', size=128, mean=[.5]*3, std=[.5]*3)
with Image.open('data/val/cats/cat.3001.jpg') as f:
    im = f.convert('RGB')
for training in (True, False):
    op = transform(cfg, training)
    print(training, (op(im)-op(im)).abs().mean().item())
PY
```

这里手动用一张验证图片演示变换，未执行训练。训练变换的两次输出通常有差异，确定性变换的差异应为零。比较两组的最佳验证准确率和曲线趋势。增强组训练准确率降低时，应结合验证表现判断。

### enhanced：增加特征通道与正则化

```bash
python train.py --source modelscope --experiment enhanced --epochs 30 --offline
```

检查日志中的 389,410 个可训练参数，再查看训练和验证损失分离的轮次。与实验 02 相比，数据增强策略不变，网络同时加入第四个卷积块、更多通道、BN 和 Dropout。结果只能用于判断组合效果。若要证明 BN 的独立作用，需要额外保持其他结构一致的消融实验。

### resnet18-scratch：从随机权重开始

```bash
python train.py --source modelscope --experiment resnet18-scratch --epochs 50 --offline
```

确认启动信息为预训练 False、冻结主干 False、可训练参数 11,177,538。模型以 weights=None 构建，数据齐全时可完全离线运行。输入改用 224×224，三个通道使用均值 [0.485,0.456,0.406]、标准差 [0.229,0.224,0.225]。使用这套归一化并不意味着加载了 ImageNet 权重。若训练集迅速接近满分而验证集停滞，先记录过拟合现象。

### resnet18：冻结预训练主干

```bash
python - <<'PY'
import torch
from torchvision.models import ResNet18_Weights, resnet18
print(torch.hub.get_dir())
model = resnet18(weights=ResNet18_Weights.DEFAULT)
print(model.fc)
PY
python train.py --source modelscope --experiment resnet18 --epochs 10 --offline
```

第一段先取得 torchvision 权重，首次运行需要联网。这个下载与 ModelScope 图片下载相互独立，使用同一用户、相同缓存位置执行后续命令。也可直接运行训练命令并去掉 --offline，让脚本自动取权重。

先冻结旧网络，再创建新的 fc。新层默认可训练，故只有 512×2+2=1,026 个参数更新。common.run_epoch 在训练时还会先 model.eval()，再 model.fc.train()，确保冻结主干的 BN 统计量不会继续变化。比较第 1 轮与实验 04 的第 1 轮，观察迁移特征带来的起点差异。

### resnet18-finetune：全量微调

```bash
python train.py --source modelscope --experiment resnet18-finetune \
  --epochs 20 --lr 0.0001 --offline
```

该命令复用实验 05 已缓存的 ImageNet 权重，重新随机初始化二分类头。它不读取第 05 组的 best.pth。全部 11,177,538 个参数参与优化，主干 BN 也会更新。若跳过了实验 05 且没有预训练缓存，首次运行去掉 --offline。

**如何比较才公平？** 第 04、06 组的默认轮数和学习率不同。要研究初始化的贡献，请增加下列同预算对照，两个运行名可避免覆盖前面的记录。结论只适用于所选预算与学习率。

```bash
for exp in resnet18-scratch resnet18-finetune; do
  python train.py --experiment "$exp" --epochs 20 --lr 0.0001 \
    --seed 42 --batch-size 32 --run "control-$exp" --offline
done
```

## 统一验收与实验报告

### 已逐组训练时，只补评估

```bash
for exp in minimal augmented enhanced resnet18-scratch resnet18 resnet18-finetune; do
  python evaluate.py --checkpoint "checkpoints/$exp/best.pth" --offline || break
done
```

若尚未逐组训练，可以改用 `WORKERS=4 bash run_all.sh` 顺序训练六组并评估。已经完成训练时无需再跑这个脚本，否则会覆盖同名结果。若想快速检查整套流程，使用 `RUN_PREFIX=trial- EPOCHS=1 bash run_all.sh`，不会缩小数据集。日志位于 logs/。以下汇总命令按默认运行名读取，使用 trial- 时把 prefix 改为 trial-。

```bash
python - <<'PY'
import csv, json
from pathlib import Path
prefix = ''
print('experiment,epoch,train_acc,val_acc,test_acc,test_loss')
for name in 'minimal augmented enhanced resnet18-scratch resnet18 resnet18-finetune'.split():
    d = Path('outputs') / (prefix+name)
    result = json.loads((d/'test.json').read_text())
    with (d/'history.csv').open() as f:
        row = next(r for r in csv.DictReader(f) if int(r['epoch']) == result['epoch'])
    print(d.name, result['epoch'], row['train_acc'], row['val_acc'],
          result['test_accuracy'], result['test_loss'], sep=',')
PY
```

提交报告时，附上数据源、设备、软件版本、运行命令、最佳轮次、测试混淆矩阵和两张误分类图片。用三句话分别解释增强的效果、扩大网络的代价，以及预训练特征在当前数据规模下的价值。若只跑了一轮，请明确标为流程检查。

### 更换数据源时保留实验设计

| 来源 | 数据准备 | 训练与产物路径 |
|---|---|---|
| Hugging Face | python prepare_hf.py | python train.py --source hf --experiment minimal，检查点位于 checkpoints/hf-minimal/ |
| 自备图片 | python dataset.py --source local --data /srv/fruit --full | python train.py --source local --data /srv/fruit --run fruit，检查点位于 checkpoints/fruit/ |

HF 使用 [microsoft/cats_vs_dogs](https://huggingface.co/datasets/microsoft/cats_vs_dogs) 的两个 Parquet 分片，清洗后以固定种子按类划分约 8∶1∶1。已有缓存时保留 hf_manifest.json。自备数据在 train、val、test 下各放两个一致的类别目录。不要将来源不同但可能重叠的图片混合后声称独立测试。改变数据集时先固定模型和超参数，单独记录数据规模与类别分布。

## 附：
