# 05 · 并行训练与生成

分别查看 configs/classification/transformer_encoder.yaml 和 configs/translation/transformer.yaml 的 inspect_model 输出。前者把有效位置做均值池化；后者以编码器结果为交叉注意力记忆。可学习位置向量加入嵌入。源端屏蔽填充，目标端还屏蔽未来位置。

在同一设备、同一批量下比较 transformer 与 bahdanau 的输入吞吐和测试整句匹配。训练可同时计算各目标位置，推理仍逐个生成。为便于阅读，贪心翻译每步重算完整前缀及编码器，未使用 KV Cache。不要将这里的生成耗时推广到优化后的服务。
