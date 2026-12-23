import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. 准备“原句 -> 精炼改写/摘要”训练对（延续前面“马哥教育”简介）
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
    return [bos_id] + [stoi[ch] for ch in text]


def encode_tgt_out(text: str) -> list[int]:
    return [stoi[ch] for ch in text] + [eos_id]


max_src_len = max(len(encode_src(s)) for s, _ in pairs)
max_tgt_len = max(len(encode_tgt_in(t)) for _, t in pairs)


def pad_to(seq: list[int], target_len: int) -> list[int]:
    return seq + [pad_id] * (target_len - len(seq))


src_tensor = torch.tensor([pad_to(encode_src(s), max_src_len) for s, _ in pairs], dtype=torch.long)
tgt_in_tensor = torch.tensor([pad_to(encode_tgt_in(t), max_tgt_len) for _, t in pairs], dtype=torch.long)
tgt_out_tensor = torch.tensor([pad_to(encode_tgt_out(t), max_tgt_len) for _, t in pairs], dtype=torch.long)

loader = DataLoader(TensorDataset(src_tensor, tgt_in_tensor, tgt_out_tensor), batch_size=2, shuffle=True)


# 2. Bahdanau 加性注意力模块
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int, attn_dim: int = 64) -> None:
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, attn_dim, bias=False)  # 投影解码器前一状态 s_{t-1}
        self.U_a = nn.Linear(hidden_dim, attn_dim, bias=False)  # 投影编码器各位置状态 h_i
        self.v_a = nn.Linear(attn_dim, 1, bias=False)          # 打分向量 v_a^T

    def forward(
        self,
        dec_h_prev: torch.Tensor,  # [B, H]
        enc_outputs: torch.Tensor,  # [B, S, H]
        src_valid_mask: torch.Tensor,  # [B, S], bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # dec_h_prev.unsqueeze(1): [B, 1, H] -> 广播相加 [B, S, attn_dim]
        energy = torch.tanh(self.W_a(dec_h_prev).unsqueeze(1) + self.U_a(enc_outputs))
        scores = self.v_a(energy).squeeze(-1)  # [B, S]
        scores = scores.masked_fill(~src_valid_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)  # [B, S]
        # 动态上下文向量 c_t: [B, 1, S] x [B, S, H] -> [B, 1, H] -> [B, H]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn_weights


# 3. 带 Bahdanau 注意力的 RNN Encoder-Decoder
class RNNEncoderDecoderBahdanau(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64, attn_dim: int = 64) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.encoder_rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.enc_to_dec = nn.Linear(hidden_dim, hidden_dim)
        self.attention = BahdanauAttention(hidden_dim=hidden_dim, attn_dim=attn_dim)
        # 解码器每步接收 [tgt_emb_t; context_t]，维度为 embed_dim + hidden_dim
        self.decoder_rnn = nn.RNN(embed_dim + hidden_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Linear(hidden_dim * 2, vocab_size)

    def encode(self, src_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        src_emb = self.embedding(src_x)                # [B, S, E]
        enc_outputs, enc_h_n = self.encoder_rnn(src_emb)  # enc_outputs: [B, S, H], enc_h_n: [1, B, H]
        dec_h0 = torch.tanh(self.enc_to_dec(enc_h_n))  # [1, B, H]
        return dec_h0, enc_outputs

    def forward(self, src_x: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        src_valid_mask = src_x != pad_id
        dec_h, enc_outputs = self.encode(src_x)  # dec_h: [1, B, H]
        tgt_emb = self.embedding(tgt_in)         # [B, T_y, E]

        step_logits: list[torch.Tensor] = []
        for t in range(tgt_emb.size(1)):
            tok_emb_t = tgt_emb[:, t, :]  # [B, E]
            dec_h_prev = dec_h.squeeze(0)  # [B, H]（更新前的隐状态 s_{t-1}）

            # 1) 先用 s_{t-1} 对齐源端各位置，算动态上下文 c_t
            context_t, _ = self.attention(dec_h_prev, enc_outputs, src_valid_mask)  # [B, H]

            # 2) 将词元嵌入与 c_t 拼接后送入 decoder_rnn，更新当前隐状态 s_t
            rnn_inp_t = torch.cat([tok_emb_t, context_t], dim=-1).unsqueeze(1)  # [B, 1, E+H]
            dec_out_t, dec_h = self.decoder_rnn(rnn_inp_t, dec_h)  # dec_out_t: [B, 1, H]

            # 3) 融合当前状态 s_t 与当步上下文 c_t 预测词表分布
            pred_feat = torch.cat([dec_out_t.squeeze(1), context_t], dim=-1)  # [B, 2H]
            logits_t = self.out_proj(pred_feat)  # [B, V]
            step_logits.append(logits_t)

        return torch.stack(step_logits, dim=1)  # [B, T_y, V]


# 4. 训练闭环
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

model = RNNEncoderDecoderBahdanau(vocab_size=vocab_size, embed_dim=32, hidden_dim=64, attn_dim=64).to(device)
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
        logits = model(b_src, b_tin)
        loss = criterion(logits.reshape(-1, vocab_size), b_tout.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * b_src.size(0)

    if epoch % 50 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d}/{epochs} | Loss: {total_loss / len(pairs):.4f}")


# 5. 自回归精炼改写推理
@torch.no_grad()
def summarize_or_rewrite(model: RNNEncoderDecoderBahdanau, src_text: str, max_steps: int = 36) -> str:
    model.eval()
    src_ids = [stoi.get(ch, pad_id) for ch in src_text]
    src_ids = pad_to(src_ids, max_src_len)
    src_x = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_valid_mask = src_x != pad_id

    dec_h, enc_outputs = model.encode(src_x)
    cur_token = torch.tensor([[bos_id]], dtype=torch.long, device=device)
    result_chars: list[str] = []

    for _ in range(max_steps):
        tok_emb = model.embedding(cur_token).squeeze(1)  # [1, E]
        dec_h_prev = dec_h.squeeze(0)                   # [1, H]
        context_t, _ = model.attention(dec_h_prev, enc_outputs, src_valid_mask)

        rnn_inp = torch.cat([tok_emb, context_t], dim=-1).unsqueeze(1)
        dec_out, dec_h = model.decoder_rnn(rnn_inp, dec_h)

        pred_feat = torch.cat([dec_out.squeeze(1), context_t], dim=-1)
        logits = model.out_proj(pred_feat)
        next_id = int(torch.argmax(logits, dim=-1).item())
        if next_id == eos_id:
            break
        if next_id not in (pad_id, bos_id):
            result_chars.append(itos[next_id])
        cur_token = torch.tensor([[next_id]], dtype=torch.long, device=device)

    return "".join(result_chars)


print("\n=== Bahdanau Encoder-Decoder 精炼改写测试 ===")
test_texts = [
    "马哥教育是一家由马永亮（马哥）于2009年创办的IT职业教育培训机构，总部位于北京，以“匠心精神，良心教育”为宗旨。",
    "它早年从Linux运维起步，逐步扩展至云计算、大模型工程实践、SRE、Python开发、人工智能、网络安全、DevOps及云原生等方向。",
    "课程形式包括线下面授班、线上直播班以及免费公开课，部分实战项目以小组协作方式模拟企业工作环境。",
]

for idx, text in enumerate(test_texts, 1):
    print(f"\n样本 {idx} 原文: {text}")
    print(f"样本 {idx} 改写: {summarize_or_rewrite(model, text)}")
