# NLP Architecture Evolution Lab

用同一套原生 PyTorch 训练代码对比四类任务。默认通过固定种子生成数据，不下载语料或预训练权重。Python 3.11/3.12，建议在 Linux 下从项目根目录运行。

## 1. 安装与第一次验证

```bash
cd NLP-Architecture-Evolution-Lab
conda create -n nlp-lab python=3.11 pip -y
conda activate nlp-lab
# CPU 环境使用下面一行。已有适配 NVIDIA 驱动的 torch 时跳过此行
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
bash experiments/run_all.sh --profile smoke --device cpu
python scripts/build_report.py
```

浏览器打开 outputs/reports/all.html。预计有 28 张结果卡。smoke 将所有网络缩至宽度 16、单层、80 条候选数据、1 轮，仅用于排错，曲线只有一个采样点。切勿用它做架构排名。也可以用 environment.yml 创建环境。GPU 用户请先安装适配本机的 CUDA 版 PyTorch，确认上面命令输出 True。默认自动使用可用 CUDA，否则使用 CPU。指定物理卡可用 CUDA_VISIBLE_DEVICES=0。

## 2. 选择实验

|任务|配置数|默认数据和评价|
|---|---:|---|
|memory|3|记住首字符，准确率、Macro-F1|
|classification|9|根据评论结尾分类，准确率、Macro-F1|
|translation|8|中文数字逐位转换，整句匹配、字符 BLEU|
|language_modeling|8|运维模板续写，交叉熵、PPL|

```bash
# 从小实验开始，训练会自动完成数据准备
python scripts/generate_dataset.py --task memory --lengths 8 16 32 64 --profile demo
python scripts/inspect_model.py --config configs/memory/lstm.yaml --profile demo
python scripts/train.py --config configs/memory/lstm.yaml --profile demo --length 16
# 三个模型分别训练四个长度
bash experiments/run_memory.sh --profile demo --lengths 8 16 32 64
bash experiments/run_classification.sh --profile demo
bash experiments/run_translation.sh --profile demo
bash experiments/run_language_modeling.sh --profile demo
python scripts/compare.py --task translation --models bahdanau luong_general transformer
python scripts/build_report.py --format html
```

配置生效顺序为 configs/common.yaml → 单模型 YAML → profile → 命令行覆盖。demo 为 1600 条候选、6 轮，full 为 20000 条候选、20 轮。--epochs 覆盖轮数，--seed 控制模型初始化和训练洗牌，数据划分固定。--length 仅改变记忆任务的总长度。全量实验建议先测单模型。MiniGPT 同一档位中宽度、层数和窗口同时变化，比较时应记录这些差异。

## 3. 重新评估与推理

下面命令接续第一节全套 smoke。若已产生多组数据，请将变量换为训练末尾打印的确切路径。

```bash
CK=$(find outputs/checkpoints/translation/smoke -path '*/bahdanau-s17-e1/best.pt' -print -quit)
python scripts/evaluate.py --checkpoint "$CK"
python scripts/benchmark.py --checkpoint "$CK"
python scripts/predict.py --checkpoint "$CK" --text 三五八二六 --show-attention
LM=$(find outputs/checkpoints/language_modeling/smoke -path '*/minigpt_tiny-s17-e1/best.pt' -print -quit)
python scripts/generate.py --checkpoint "$LM" --prompt 节点1的 --temperature 0.8 --max-new-tokens 30
CLS=$(find outputs/checkpoints/classification/smoke -path '*/bilstm-s17-e1/best.pt' -print -quit)
python scripts/predict.py --checkpoint "$CLS" --text '第3部电影开头无聊，但结尾精彩。'
```

热力图写入 outputs/figures/attention.html，每次覆盖，支持 Bahdanau 和两种 Luong。benchmark 统计预热后 20 次单批前向均值，翻译使用真实前缀，不含自回归生成。生成温度为 0 时贪心解码。只加载可信权重。

## 4. 使用真实语料

UTF-8 JSONL，每行一个对象。每次实验传一种格式，至少 20 条不同输入，每类要有充分样本。

|任务|一行示例|
|---|---|
|classification 或 memory|{"text":"这部电影很精彩","label":1}|
|translation|{"src":"马哥出品，必属精品。","tgt":"From MageEdu, Excellence Guaranteed."}|
|language_modeling|{"text":"节点磁盘使用率超过阈值，请检查日志。"}|

```bash
# 自备 data/raw/zh_en.jsonl
python scripts/check_dataset.py --task translation --file data/raw/zh_en.jsonl
python scripts/train.py --config configs/translation/transformer.yaml --file data/raw/zh_en.jsonl --profile demo
# 可选联网示例，要求 Hugging Face 数据源可访问
python -m pip install datasets
python scripts/download_dataset.py --dataset chnsenticorp
python scripts/prepare_dataset.py --task classification --dataset chnsenticorp
python scripts/build_tokenizer.py --task classification --dataset chnsenticorp
bash experiments/run_classification.sh --file data/raw/chnsenticorp.jsonl --profile demo
```

下载器只取第三方镜像的 train 部分并重新划分，不能与官方测试集分数直接比较。如镜像不可用，将同格式数据存为 data/raw/chnsenticorp.jsonl。外部文件使用全部记录，不受 samples 限制。按原始输入去重后用种子 42 打乱，约 8:1:1 划分。三个准备命令共享同一流程，均执行解析、检查、划分和建词表。训练时按同样规则重建。generate_dataset 另存一份分区 JSON 快照。

字符表只从训练集创建，翻译共用源和目标字符表。PAD/BOS/EOS/UNK 编号依次为 0/1/2/3。超过 limit 的内容截断，长文请提前切分，避免同源文本跨分区。检查模板重复、近重复和截断后重复。原文会写入本地分区和翻译结果，先脱敏。

## 5. 结果与复现

- data/splits 保存分区，data/tokenizers 保存词表，data/processed 保存计数。评估需要保留对应分区。
- outputs/checkpoints 保存验证损失最低的 best.pt。outputs/logs 保存生效配置和各轮损失、裁剪前最大梯度范数、训练耗时和输入吞吐。
- outputs/metrics 保存测试指标，outputs/predictions 保存逐条翻译。报告按任务、档位、数据指纹、模型、种子和轮数显示历次记录。相同路径重跑会覆盖旧结果，修改学习率等参数前先归档。
- 同一任务用相同数据、窗口和评估规则，建议以 17、29、43 三个种子独立运行并汇总。默认没有匹配参数预算。样本量、设备、后端均会影响结果。
- docs/ 下六篇指南给出对照实验和判读方法。src/ 为实现，scripts/ 为命令入口，experiments/ 为批量脚本，tests/ 为离线测试。
