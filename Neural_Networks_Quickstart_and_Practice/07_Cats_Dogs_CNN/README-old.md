# 马哥教育 · 可切换数据源的 PyTorch 图像二分类实验

在项目根目录运行。默认仍用 ModelScope。六组实验均支持三种来源。数据准备不依赖 torch，单独准备数据可安装 Pillow 和 pyarrow（Python 3.11+）。完整环境见下方第 1 节。

## 快速切换

| --source | 独立入口 | 默认数据目录 | 默认最小模型 |
|---|---|---|---|
| hf | prepare_hf.py | data/hf | checkpoints/hf-minimal/best.pth |
| modelscope | prepare_modelscope.py | data | checkpoints/minimal/best.pth |
| local | dataset.py --source local --data 路径 | 需指定 | checkpoints/local-minimal/best.pth |

### Hugging Face · microsoft/cats_vs_dogs

```bash
python -m pip install -r requirements.txt
python prepare_hf.py
python dataset.py --source hf --offline --full
python train.py --source hf --experiment minimal --epochs 30 --batch-size 32
CK=checkpoints/hf-minimal/best.pth
python evaluate.py --checkpoint "$CK" --offline
python predict.py --checkpoint "$CK"
python app.py --checkpoint "$CK" --host 0.0.0.0 --port 7860
```

可省略独立准备和全量复检，训练自动准备缺失数据。使用 --data /srv/hf-cats 指定其他目录时，独立准备与训练须传同一路径。评估从检查点读取来源和路径，迁移机器后可用 --data 指向相同划分。推理只需要检查点。若更换实验，把路径中的 minimal 替换为 augmented、enhanced、resnet18-scratch、resnet18 或 resnet18-finetune。

[Microsoft 数据集](https://huggingface.co/datasets/microsoft/cats_vs_dogs) 的原始 train 含 23,410 条记录，image 是内嵌图片，labels 为 0 猫、1 狗。prepare_hf.py 按固定提交下载两个 Parquet 到 raw/，按 hf_checksums.json 核验 SHA256，逐批解码。下载约 722 MB，建议预留 2 GB。手动离线准备可将相同版本两个原名 Parquet 放入 data/hf/raw/，执行 python prepare_hf.py --offline。

完全相同的图像字节只留一份，同一图片标签冲突时剔除该图片的全部记录，解码失败和跳过的重复行写入 hf_manifest.json。按类别分别使用固定种子 42 打乱，验证和测试各取该类数量的十分之一向下取整，其余训练。训练的 --seed 不改变划分。输出文件名为原图 SHA256，保留原图编码。该检查不能识别近似图片。不要把两份猫狗数据合并后用于独立评估，来源间可能存在重叠。

已有 HF 清单时只检查本地目录、名称、文件大小及抽样解码。--full 逐张解码并核验 HF 文件摘要。失败时保留原目录，另选新目录重建。转换中断时可将 raw/ 移到新的空根目录再准备。所有来源都将文件相对路径与大小的摘要写进新检查点，用于发现误用的数据划分，不能排除同名同大小的内容替换。

### 自备任意二分类图片

以 apple 和 pear 为例。根目录下必须有 train、val、test，每个分区下放两个同名的非空类别目录，例如 train/apple/ 和 train/pear/。图片直接放在类别目录中，支持 JPEG、PNG、WebP、BMP，不混入其他文件。类别按目录名排序。请自行确保数据划分无重叠。

```bash
python dataset.py --source local --data /srv/fruit --full
python train.py --source local --data /srv/fruit --run fruit --epochs 30
python evaluate.py --checkpoint checkpoints/fruit/best.pth
python predict.py --checkpoint checkpoints/fruit/best.pth
python app.py --checkpoint checkpoints/fruit/best.pth
```

local 不下载图片。多个本地数据集请使用不同的 --run。接入其他远程数据集时，可以单独写一个下载转换脚本生成上述目录，再选 local，无需改网络、训练或 UI。download.py 提供通用下载校验，dataset.py 负责分派和目录校验。

## 以下为原 ModelScope 实验和共用训练选项

使用 [XCsunny/cat_vs_dog_class](https://modelscope.cn/datasets/XCsunny/cat_vs_dog_class/files)。在项目根目录运行命令。安装后直接训练即可，ZIP 不含数据集。附带独立的一轮演示权重，安装后可直接运行 python app.py --checkpoint checkpoints/demo/best.pth 或 python predict.py --checkpoint checkpoints/demo/best.pth。演示权重仅用于验证功能，验证准确率 59.85%，不适合判断最终识别效果。

## 1. 快速开始

Linux / Miniconda，推荐 Python 3.12。已有可用的 GPU 版 torch 和 torchvision 可以复用。新 GPU 环境请先按 https://pytorch.org/get-started/locally/ 选择匹配驱动的组合。仅 CPU 可执行下方 CPU 安装行。

```bash
conda create -n catcnn python=3.12 -y
conda activate catcnn
# 仅 CPU 环境执行下一行
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
python train.py --epochs 1 --run smoke
python predict.py --checkpoint checkpoints/smoke/best.pth data/val/cats/cat.3001.jpg
python app.py --checkpoint checkpoints/smoke/best.pth
```

一轮只验证流程，准确率可能接近随机猜测。Ctrl+C 停止服务。前三组默认训练 30 轮，默认检查点路径供评估、CLI 和 Web 共用。

```bash
python train.py
python predict.py data/val/dogs/dog.3001.jpg
python predict.py
python app.py
```

## 2. 项目文件

| 入口 | 用途 |
|---|---|
| dataset.py、checksums.json | 下载、SHA256、解压、检查本地数据 |
| models/__init__.py | 根据实验名构建网络 |
| models/minimal_cnn.py、models/enhanced_cnn.py、models/resnet18.py | 三种模型 |
| common.py | 预处理、DataLoader、训练或评估一轮、恢复权重 |
| train.py | 训练和验证，按验证集结果选模型 |
| evaluate.py | 独立测试集评估 |
| predict.py、app.py | 命令行和 Gradio 共用 Predictor |
| data/、checkpoints/、outputs/ | 数据、最佳权重、指标日志 |

## 3. 自动下载与离线复用

训练和评估启动时按 train、val、test 顺序处理。首次需要访问 modelscope.cn 及其下载存储域名，保留 ZIP 和展开图片，建议预留 1 GB 空间。使用标准库直连 ModelScope 的 resolve/master 文件地址，无需安装 ModelScope SDK。可选命令如下。

```bash
python dataset.py                       # 单独准备数据
python dataset.py --metadata            # 补充 CSV 与 classname.txt，ImageFolder 无需它们
python dataset.py --offline --full      # 不联网，逐张解码
python train.py --data /srv/catdog --offline
```

--data 指向包含三个分区的根目录。每个分区直接包含 cats/、dogs/，每类分别为 train 3000、val 1000、test 1000 张 JPG。标签由目录确定，cats=0、dogs=1。不要混入隐藏文件或额外目录。

1. 已有图片时检查类别目录、数量、扩展名、非空并各抽查约 10 张解码，通过即复用。抽检不能发现全部损坏或错标。
2. 空目录或分区缺失时先检查根目录中同名 ZIP，例如 data/train.zip。SHA256 与仓库清单一致就直接解压，否则在线模式重新下载该包并校验。临时目录通过检查后才移入目标位置。
3. 非空目录校验失败时保留原文件并停止。例如 train 损坏可先执行 mv data/train data/train.backup，再运行 python dataset.py --full。离线模式缺包会报错。上游更新导致校验不一致时先核对仓库版本和来源。
4. 只做推理时无需数据目录、联网或预训练权重缓存，仅需本项目生成的可信检查点。

## 4. 六组实验

在工程根目录执行。以下命令依次训练，使用相同的 ModelScope 数据划分，默认批量 32，Adam，种子 42。

```bash
python prepare_modelscope.py --full
python train.py --experiment minimal --offline
python train.py --experiment augmented --offline
python train.py --experiment enhanced --offline
python train.py --experiment resnet18-scratch --offline
python train.py --experiment resnet18
python train.py --experiment resnet18-finetune
```

| 标识 | 输入 | 初始化和优化范围 | 默认轮数 | 学习率 |
|---|---|---|---:|---:|
| minimal | 128 | 小型 CNN 随机初始化，全参数训练 | 30 | 0.001 |
| augmented | 128 | 同上，增加翻转、旋转和颜色扰动 | 30 | 0.001 |
| enhanced | 128 | 四个卷积块、BN、Dropout，全参数训练 | 30 | 0.001 |
| resnet18-scratch | 224 | ResNet18 随机初始化，全参数训练 | 50 | 0.001 |
| resnet18 | 224 | ImageNet 权重，冻结主干及 BN 统计，只训练分类头 | 10 | 0.001 |
| resnet18-finetune | 224 | ImageNet 权重，全参数微调 | 20 | 0.0001 |

实验二至六使用相同的训练增强操作。三组 ResNet18 使用相同的 ImageNet 归一化和二分类头结构。每组独立初始化，不加载上一组检查点。若要单独比较初始化影响，给第四、六组显式指定相同的 --epochs、--lr、--batch-size 和 --seed。旧命令 --experiment resnet18 --finetune 仍可用，保留 resnet18-ft 目录。与 v2.1 相比，冻结训练默认从 30 轮改为 10 轮，旧微调命令默认从 30 轮改为 20 轮。

第五、六组首次运行需要 torchvision 下载 ImageNet 权重，默认缓存到 torch.hub.get_dir() 下的 checkpoints。缓存后可用 --offline。第四组无需下载权重。默认 ModelScope 运行名就是实验标识。HF 加 hf- 前缀，本地加 local- 前缀。--run 可自定义。重复使用同一运行名会覆盖结果。

### 批量训练和评估（与上述逐组命令二选一）

```bash
# 在 Bash 里执行，默认 ModelScope。所有训练完成后再逐组评估。
CUDA_VISIBLE_DEVICES=0 WORKERS=4 bash run_all.sh
# 可选，使用单独前缀给每组只跑一轮，仍使用完整数据
RUN_PREFIX=trial- EPOCHS=1 bash run_all.sh
# 可选，其他来源
SOURCE=hf bash run_all.sh
SOURCE=local DATA=/srv/fruit RUN_PREFIX=fruit- bash run_all.sh
```

可用 BATCH_SIZE=16 减小显存开销。OFFLINE=1 要求本地已有数据和 ImageNet 权重。日志在 logs/，训练历史及独立测试集指标在 outputs/<运行名>/。每轮验证，优先保留验证准确率高的检查点，平局取验证损失低者。测试集只用于最终比较。混淆矩阵行是真实类别，列为预测类别。

```bash
python evaluate.py --checkpoint checkpoints/resnet18-scratch/best.pth --offline
python predict.py --checkpoint checkpoints/resnet18-finetune/best.pth
python app.py --checkpoint checkpoints/resnet18-finetune/best.pth --host 0.0.0.0 --port 7860
```

## 5. 两种推理入口

```bash
CK=checkpoints/enhanced/best.pth
python predict.py --checkpoint "$CK" data/val/cats/cat.3001.jpg data/val/dogs/dog.3001.jpg
python predict.py --checkpoint "$CK" --device cpu
python app.py --checkpoint "$CK" --host 0.0.0.0 --port 7860
```

交互模式每行输入一个本地图片路径，q 退出。浏览器本机访问 http://127.0.0.1:7860 ，局域网使用 http://服务器IP:7860 。0.0.0.0 为监听地址。上传或粘贴图片后点击“开始识别”。两端都从检查点恢复同一套预处理，使用 Softmax 输出两类分数，无法识别未知类别。

默认监听所有 IPv4 接口、无登录、不创建分享链接，仅限可信实验网络。远程访问只向指定网段开放端口。可在启动前执行以下命令启用 student 账号，密码通过环境变量传入。跨公网使用 HTTPS 反向代理和访问控制。仅本机使用时指定 --host 127.0.0.1。

```bash
read -rs -p 'Password: ' CNN_PASSWORD
export CNN_PASSWORD
python app.py --checkpoint "$CK"
unset CNN_PASSWORD
```

## 数据验收记录

固定提交的两个真实分片通过 SHA256 校验。23,410 条原始记录中排除了 23 条同标签重复记录、2 条标签冲突记录。清洗后 train 18,709（猫 9,381，狗 9,328），val 与 test 各 2,338（猫 1,172，狗 1,166）。旧 demo 权重来自 ModelScope，不代表 HF 训练结果。可通过 python -m unittest test_data -v 离线检查重复、冲突、坏图和空文件处理。

## V3.1 下载进度

ModelScope 和 Hugging Face 共用 download.py，无需额外依赖。终端按约 0.4 秒原位刷新，重定向或 tee 时每约 10 秒输出一次，另含首条和结束记录。速度为本次传输平均值。服务器未提供文件大小时仅显示已下载量和速度。已缓存的数据不会重新下载。网络错误最多尝试三次，每次重新下载，不支持断点续传。进度 100% 表示传输结束，以 SHA256 校验通过为成功标志。
