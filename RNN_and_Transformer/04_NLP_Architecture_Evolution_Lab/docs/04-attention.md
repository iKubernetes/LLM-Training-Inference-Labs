# 04 · 对齐

运行 bash experiments/run_translation.sh --profile demo。按 README 替换对应 checkpoint，使用同一输入和 --show-attention。热力图列为源字符，行为实际生成步骤，每行权重和约为 1，末行可能为 EOS。

Bahdanau 以更新前的状态做加性打分，上下文与当前输入拼接。Luong 使用更新后的状态，与编码器输出直接点积或先对键做线性投影。两个 Luong 实验更适合单独比较打分函数。

数字逐位转换若出现对角线高权重，检查输出是否也正确。热力图是信息聚合的线索，不能单独证明因果。char_bleu 为按字符计算、有效阶数至 4、加一平滑的语料 BLEU，含长度惩罚，不等同标准分词评测。
