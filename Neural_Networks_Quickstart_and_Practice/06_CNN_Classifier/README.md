# CupCNN 杯子识别

从零训练整图二分类模型。只判断是否有杯子，不定位或计数。包内无图片、预训练权重或预生成结果。

## 环境要求

### 1. 原始图片的要求



| 项目         | 要求                      | 是否需要预先进行手动处理 |
| ------------ | ------------------------- | ------------------------ |
| 图片格式     | JPG、JPEG、PNG、WebP、BMP | 通常不需要               |
| 图片分辨率   | 可以不同                  | 不需要                   |
| 图片宽高比   | 可以不同                  | 不需要                   |
| 图片通道数   | 自动转换为 RGB            | 不需要                   |
| 图片方向     | 支持根据 EXIF 信息纠正    | 通常不需要               |
| 图片文件名   | 无特殊要求                | 不需要                   |
| 图片内容     | 具有代表性、多样性        | 需要                     |
| 图片分类     | 正负样本正确归类          | 需要                     |
| 图片质量     | 避免损坏、严重模糊        | 需要检查                 |
| 目标位置标注 | 无需提供                  | 不需要                   |

例如，以下图片可以同时作为训练数据。

```
raw/
├── 0_no_cup/
│   ├── desk.jpg          # 1920 × 1080
│   ├── bottle.png        # 800 × 600
│   ├── phone.jpg         # 4032 × 3024
│   └── bowl.webp         # 512 × 512
└── 1_cup/
    ├── cup01.jpg         # 1920 × 1080
    ├── cup02.png         # 640 × 480
    ├── cup03.jpg         # 3024 × 4032
    └── cup04.webp        # 1024 × 1024
```



> 注意：首次克隆该仓库时，这些目录需要读者自行创建，并准备好相关的图片。



### 2. 当前项目是如何统一图像规格的

`config.py` 脚本中，定义了如下参数。

```
SIZE, BATCH, EPOCHS, LR, SEED = 128, 32, 30, 0.001, 42
```

其中，`SIZE = 128` 表示统一将图片转换为 `128 × 128`。而后，在 `dataset.py` 中，通过以下代码完成图片预处理。

```
def transform(train=False):
    aug = [
        T.RandomHorizontalFlip(),
        T.RandomRotation(8),
        T.ColorJitter(0.15, 0.15)
    ] if train else []

    return T.Compose([
        T.Resize((SIZE, SIZE)),
        *aug,
        T.ToTensor(),
        T.Normalize([0.5]*3, [0.5]*3)
    ])
```

整个处理流程如下。

```mermaid
flowchart TD
    A1["原始图片 A<br/>1920 × 1080"]
    A2["原始图片 B<br/>640 × 480"]
    A3["原始图片 C<br/>3024 × 4032"]

    A1 --> B
    A2 --> B
    A3 --> B

    B["读取图片<br/>纠正 EXIF 方向"]
    B --> C["统一转换为 RGB"]
    C --> D["Resize<br/>128 × 128 × 3"]
    D --> E{"是否为训练集？"}

    E -->|是| F["随机翻转、旋转<br/>亮度与对比度调整"]
    E -->|否| G["跳过随机增强"]
    F --> H
    G --> H

    H["ToTensor<br/>3 × 128 × 128<br/>像素值 0～1"]
    H --> I["Normalize<br/>像素值 -1～1"]
    I --> J["DataLoader<br/>32 × 3 × 128 × 128"]
    J --> K["CNN"]

    style D fill:#dbeafe,stroke:#2563eb
    style F fill:#fef3c7,stroke:#d97706
    style H fill:#ede9fe,stroke:#7c3aed
    style J fill:#dcfce7,stroke:#16a34a
```

需要注意，**图片规格的转换发生在数据加载过程中，磁盘上的原始图片不会被修改。**



### 3. 代码调用关系

```mermaid
flowchart TD
    A["config.py<br/>SIZE = 128"]

    subgraph Dataset["dataset.py"]
        C["transform()"]
        D["loader()"]

        C --> D
    end

    A --> C

    D --> E["train.py<br/>训练与验证"]
    D --> F["evaluate.py<br/>测试集评估"]
    C --> G["predict.py<br/>单张图片推理"]
    G --> H["app.py<br/>Gradio Web UI"]

    style C fill:#fef3c7,stroke:#d97706
    style E fill:#dbeafe,stroke:#2563eb
    style F fill:#dbeafe,stroke:#2563eb
    style G fill:#dcfce7,stroke:#16a34a
    style H fill:#dcfce7,stroke:#16a34a
```





## 测试步骤

### 1. 环境

解压后在 cup-cnn-classifier 目录运行。建议新建环境。

```bash
conda create -n cupcnn python=3.12 -y
conda activate cupcnn
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```



> 提示：如需指定 CUDA 构建，请先按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/) 安装匹配的 torch 和 torchvision，再安装其余依赖。默认优先 CUDA，否则使用 CPU。



### 2. 准备图片（二选一）

0_no_cup 表示无杯子，1_cup 表示至少一个杯子。支持 JPG、JPEG、PNG、BMP、WebP。建议覆盖不同光线、桌面和拍摄角度，负样本加入碗、瓶子、笔筒。简单的二分类任务，无需 LabelMe进行标注。

- 自动划分：分别放入 raw/0_no_cup 和 raw/1_cup，每类至少 3 张，仅适合相互独立的照片。运行 python scripts/split_dataset.py，按类随机复制到 data 下，约 8:1:1，保留原图。data 非空时拒绝覆盖。
- 手工划分：直接填充 data/train、data/val、data/test 下各自的两个类别目录。连拍、视频帧和相同场景应按组放进同一集合，不运行自动划分。

下图是“自动划分”在整体上的执行流程。

```mermaid
flowchart TD
    A["创建 raw 分类目录(scripts/init_dirs.sh)"] --> B["放入正负样本图片"]
    B --> C["执行 split_dataset.py"]
    C --> D["自动创建 data 数据集目录"]
    D --> E["划分训练集、验证集、测试集"]
    E --> F["执行 check_dataset.py"]
    F --> G{"检查通过？"}
    G -->|是| H["执行 train.py"]
    G -->|否| I["修复数据集问题"]
    I --> F

    style C fill:#fef3c7,stroke:#d97706
    style F fill:#dbeafe,stroke:#2563eb
    style H fill:#dcfce7,stroke:#16a34a
```



### 3. 训练与测试

```bash
python scripts/check_dataset.py
python train.py --epochs 30 --batch-size 32 --lr 0.001
python evaluate.py
```

检查器会拒绝空类别、解码失败以及字节完全相同的图片，不能发现所有近似图。训练前可先用 --epochs 1 检查流程。重新训练会覆盖同名权重和曲线，保留实验时请提前备份。

- config.py 集中定义路径和默认参数。dataset.py 将 RGB 图片缩放至 128×128，归一化至 [-1,1]，只在训练时随机翻转、旋转和调整颜色。
- model.py 包含三组卷积、ReLU、最大池化，随后全局平均池化和单输出线性层。train.py 使用 Adam 和 BCEWithLogitsLoss。outputs/batch.png 可对照终端标签检查前 16 个样本。
- checkpoints/best_model.pth 按最低验证损失选取，last_model.pth 保存末轮。outputs 下生成 training_history.csv、loss_curve.png 和 accuracy_curve.png。
- evaluate.py 使用最佳权重和 0.5 阈值，输出 classification_report.txt、confusion_matrix.png 与 misclassified 下按时间分组的错误图片。测试集用于最终评估，不用于调整超参数。



### 4. 推理

将一张待测图片命名为 cup.jpg 放入 samples/，或将命令中的路径改为实际文件。网页无需预放示例图片。

```bash
python predict.py --image samples/cup.jpg --threshold 0.5
python app.py
```

在运行程序的电脑打开 http://127.0.0.1:7860 ，上传图片并点击“开始识别”。用 Ctrl+C 停止服务。远程训练机可用 SSH 本地转发 7860 端口。若启用代理，将 localhost 和 127.0.0.1 加入 NO_PROXY。重新训练后重启应用以加载新权重。

predict.py 与 app.py 共享预处理和模型。分数来自 Sigmoid，未经过概率校准。耗时包含预处理和模型计算，不含浏览器上传。小目标、遮挡、反光或背景变化都可能带来误判。
