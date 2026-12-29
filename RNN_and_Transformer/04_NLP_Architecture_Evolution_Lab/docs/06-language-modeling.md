# 06 · 下一个字符预测

运行 bash experiments/run_language_modeling.sh --profile demo。输入 BOS 马 哥，标签 马 哥 EOS。Bigram 查询单个位置的分数表，MLP 用最近四个位置，循环网络传递状态。MiniGPT 用带上三角掩码的自注意力堆叠，没有交叉注意力，嵌入与输出投影共享权重。代码复用 TransformerEncoderLayer 实现因果块。

先固定提示词和温度 0，再试 0.8。区分语句流畅与事实可靠。PPL 为测试集有效预测位置平均交叉熵的自然指数，越低越好。只有分词、截断、样本和打分位置一致时才直接比较。用长语料时将三份配置的 limit 改为相同值。模板语料不足以验证真实运维问答能力。
