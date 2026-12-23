import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. 准备“原句 -> 精炼改写/摘要”训练对
# 覆盖前面“马哥教育”简介中的创办背景、方向定位与教学形式
pairs = [
    (
        "马哥教育是一家由马永亮（马哥）于2009年创办的IT职业教育培训机构，总部位于北京，以“匠心精神，良心教育”为宗旨。",
        "马哥教育于2009年创办于北京，秉持匠心与良心教育宗旨。",
    ),
    (
        "它早年从Linux运维起步，逐步扩展至云计算、大模型工程实践、SRE、Python开发、人工智能、网络安全、DevOps及云原生等方向。",
        "从Linux运维起家，拓展至云计算、大模型、云原生等IT方向。",
    ),
    (
        "定位于培养面向一线互联网企业的实战型技术人才。",
        "培养面向一线互联网企业的实战型技术人才。",
    ),
    (
        "课程形式包括线下面授班、线上直播班以及免费公开课，部分实战项目以小组协作方式模拟企业工作环境。",
        "提供面授、直播与公开课，并以小组实战模拟企业环境。",
    ),
    (
        "马哥教育是一家由马永亮（马哥）于2009年创办的IT职业教育培训机构，定位于培养面向一线互联网企业的实战型技术人才。",
        "2009年创办的IT实战培训机构，培养一线互联网技术人才。",
    ),
]

BOS = "<bos>"
EOS = "<eos>"
PAD = "<pad>"

all_text = "".join(src + tgt for src, tgt in pairs)
vocab = [PAD, BOS, EOS] + sorted(set(all_text))
stoi = {ch: idx for idx, ch in enumerate(vocab)}
itos = {idx: ch for idx, ch in enumerate(vocab)}
vocab_size = len(vocab)

pad_id = stoi[PAD]
bos_id = stoi[BOS]
eos_id = stoi[EOS]


def encode_src(text: str) -> list[int]:
    return [stoi[ch] for ch in text]


def encode_tgt_in(text: str) -> list[int]:
    # Decoder 输入以 <bos> 开头
    return [bos_id] + [stoi[ch] for ch in text]


def encode_tgt_out(text: str) -> list[int]:
    # Decoder 目标以 <eos> 结尾
    return [stoi[ch] for ch in text] + [eos_id]


max_src_len = max(len(encode_src(s)) for s, _ in pairs)
max_tgt_len = max(len(encode_tgt_in(t)) for _, t in pairs)


def pad_to(seq: list[int], target_len: int) -> list[int]:
    return seq + [pad_id] * (target_len - len(seq))


src_tensor = torch.tensor([pad_to(encode_src(s), max_src_len) for s, _ in pairs], dtype=torch.long)
tgt_in_tensor = torch.tensor([pad_to(encode_tgt_in(t), max_tgt_len) for _, t in pairs], dtype=torch.long)
tgt_out_tensor = torch.tensor([pad_to(encode_tgt_out(t), max_tgt_len) for _, t in pairs], dtype=torch.long)

loader = DataLoader(TensorDataset(src_tensor, tgt_in_tensor, tgt_out_tensor), batch_size=2, shuffle=True)


# 2. 带 Luong 全局注意力（Dot）的 RNN Encoder-Decoder
class RNNEncoderDecoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.encoder_rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        # 将编码器末尾隐状态映射为解码器初始隐状态
        self.enc_to_dec = nn.Linear(hidden_dim, hidden_dim)
        self.decoder_rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        # Luong 注意力后置合成：将 [c_t; h_t] 映射并 tanh 激活得到 \tilde{h}_t
        self.attn_combine = nn.Linear(hidden_dim * 2, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, vocab_size)

    def encode(self, src_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # src_x: [B, S] -> enc_outputs: [B, S, H], enc_h_n: [1, B, H]
        src_emb = self.embedding(src_x)
        enc_outputs, enc_h_n = self.encoder_rnn(src_emb)
        # 压缩为上下文向量并初始化解码器隐状态: [1, B, H]
        dec_h0 = torch.tanh(self.enc_to_dec(enc_h_n))
        return dec_h0, enc_outputs

    def _luong_step(
        self,
        dec_h_t: torch.Tensor,
        enc_outputs: torch.Tensor,
        src_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # dec_h_t: [B, 1, H], enc_outputs: [B, S, H], src_valid_mask: [B, S]
        # 1. Dot 打分: [B, 1, H] x [B, H, S] -> [B, 1, S]
        scores = torch.bmm(dec_h_t, enc_outputs.transpose(1, 2))
        scores = scores.masked_fill(~src_valid_mask.unsqueeze(1), float("-inf"))
        # 2. Softmax 归一化得到对齐权重: [B, 1, S]
        attn_weights = torch.softmax(scores, dim=-1)
        # 3. 加权求和得到上下文向量 c_t: [B, 1, H]
        context = torch.bmm(attn_weights, enc_outputs)
        # 4. 拼接 [c_t; h_t] 并合成 \tilde{h}_t: [B, 1, H]
        attn_hidden = torch.tanh(self.attn_combine(torch.cat([context, dec_h_t], dim=-1)))
        return attn_hidden

    def forward(self, src_x: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        dec_h, enc_outputs = self.encode(src_x)
        src_valid_mask = src_x != pad_id
        tgt_emb = self.embedding(tgt_in)  # [B, T_y, E]

        attn_hiddens: list[torch.Tensor] = []
        for t in range(tgt_emb.size(1)):
            step_emb = tgt_emb[:, t : t + 1, :]      # [B, 1, E]
            dec_out_t, dec_h = self.decoder_rnn(step_emb, dec_h)  # [B, 1, H]
            attn_h_t = self._luong_step(dec_out_t, enc_outputs, src_valid_mask)
            attn_hiddens.append(attn_h_t)

        dec_attn_out = torch.cat(attn_hiddens, dim=1)  # [B, T_y, H]
        logits = self.out_proj(dec_attn_out)           # [B, T_y, V]
        return logits


# 3. 训练闭环
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

model = RNNEncoderDecoder(vocab_size=vocab_size, embed_dim=32, hidden_dim=64).to(device)
criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

epochs = 260
for epoch in range(1, epochs + 1):
    model.train()
    total_loss = 0.0
    for b_src, b_tin, b_tout in loader:
        b_src = b_src.to(device)
        b_tin = b_tin.to(device)
        b_tout = b_tout.to(device)

        optimizer.zero_grad()
        logits = model(b_src, b_tin)  # [B, T_y, V]
        # 展平为 [B * T_y, V] 与 [B * T_y] 计算交叉熵，忽略 <pad>
        loss = criterion(logits.reshape(-1, vocab_size), b_tout.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * b_src.size(0)

    if epoch % 50 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{epochs} | Loss: {total_loss / len(pairs):.4f}")


# 4. 自回归精炼改写推理
@torch.no_grad()
def summarize_or_rewrite(model: RNNEncoderDecoder, src_text: str, max_steps: int = 36) -> str:
    model.eval()
    src_ids = [stoi.get(ch, pad_id) for ch in src_text]
    src_ids = pad_to(src_ids, max_src_len)
    src_x = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_valid_mask = src_x != pad_id

    # 阶段一：编码整段输入，得到初始隐状态 [1, 1, H] 与各步编码器状态 [1, S, H]
    dec_h, enc_outputs = model.encode(src_x)

    # 阶段二：从 <bos> 开始逐步生成目标字符，直到遇到 <eos> 或达到上限
    cur_token = torch.tensor([[bos_id]], dtype=torch.long, device=device)
    result_chars: list[str] = []

    for _ in range(max_steps):
        emb = model.embedding(cur_token)                 # [1, 1, E]
        out, dec_h = model.decoder_rnn(emb, dec_h)       # out: [1, 1, H]
        attn_out = model._luong_step(out, enc_outputs, src_valid_mask)
        logits = model.out_proj(attn_out[:, -1, :])      # [1, V]
        next_id = int(torch.argmax(logits, dim=-1).item())
        if next_id == eos_id:
            break
        if next_id not in (pad_id, bos_id):
            result_chars.append(itos[next_id])
        cur_token = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return "".join(result_chars)


print("\n=== 精炼改写 / 摘要测试 ===")
test_texts = [
    "马哥教育是一家由马永亮（马哥）于2009年创办的IT职业教育培训机构，总部位于北京，以“匠心精神，良心教育”为宗旨。",
    "它早年从Linux运维起步，逐步扩展至云计算、大模型工程实践、SRE、Python开发、人工智能、网络安全、DevOps及云原生等方向。",
    "课程形式包括线下面授班、线上直播班以及免费公开课，部分实战项目以小组协作方式模拟企业工作环境。",
]

for idx, text in enumerate(test_texts, 1):
    print(f"\n样本 {idx} 原文: {text}")
    print(f"样本 {idx} 改写: {summarize_or_rewrite(model, text)}")
