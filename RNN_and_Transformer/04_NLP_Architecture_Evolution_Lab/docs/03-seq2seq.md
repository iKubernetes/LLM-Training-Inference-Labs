# 03 · 固定上下文

先执行 python scripts/train.py --config configs/translation/seq2seq_lstm.yaml --profile demo。对照 seq2seq_bilstm。源序列“三五八二六”应生成“35826”。编码器终态初始化解码器，LSTM 同时传递 h 和 c，双向编码器每个方向宽度减半后拼接。

训练输入为 BOS 3 5 8 2 6，标签为 3 5 8 2 6 EOS。交叉熵忽略 PAD。测试 token_accuracy 仍用真实前缀；exact_match 用从 BOS 起自由生成的文本。打开 outputs/predictions 中的 JSON，根据 source 长度分组，分别记录完全正确、重复、漏译的数量。
