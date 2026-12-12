import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. 准备中文语料与字符级词表（词表大小 V 自动由去重字符决定）
corpus = (
    "马哥出品，必属精品。"
    "循环神经网络沿着时间步推进，维护隐状态记住历史信息。"
    "先用短序列跑通前向、损失、反向传播与参数更新闭环，再逐步增加难度。"
)

chars = sorted(set(corpus))
stoi = {ch: idx for idx, ch in enumerate(chars)}
itos = {idx: ch for idx, ch in enumerate(chars)}
vocab_size = len(chars)

ids = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

# 2. 构造滑动窗口训练对：x 为长度 T 的字符序列，y 为紧随其后的下一个字符
seq_len = 6
xs, ys = [], []
for i in range(len(ids) - seq_len):
    xs.append(ids[i : i + seq_len])
    ys.append(ids[i + seq_len])

x_data = torch.stack(xs)  # [N, T]
y_data = torch.stack(ys)  # [N]

loader = DataLoader(TensorDataset(x_data, y_data), batch_size=16, shuffle=True)


# 3. 定义极简字符级 RNN 模型
class CharRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # batch_first=True 让输入/输出张量保持 [Batch, Time, Feature] 直觉
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T] -> emb: [B, T, E]
        emb = self.embedding(x)
        # out: [B, T, H], h_n: [1, B, H]
        out, _ = self.rnn(emb)
        # 取最后一个时间步的隐状态输出 [B, H] 预测下一个字符的 logits [B, V]
        logits = self.fc(out[:, -1, :])
        return logits


# 4. 训练闭环
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

model = CharRNN(vocab_size=vocab_size, embed_dim=32, hidden_dim=64).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

epochs = 120
for epoch in range(1, epochs + 1):
    model.train()
    total_loss = 0.0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        logits = model(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * bx.size(0)

    if epoch % 30 == 0 or epoch == 1:
        avg_loss = total_loss / len(x_data)
        print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f}")


# 5. 极简贪心续写测试
@torch.no_grad()
def generate_text(model: nn.Module, prompt: str, max_new_tokens: int = 15) -> str:
    model.eval()
    cur_ids = [stoi.get(ch, 0) for ch in prompt]
    for _ in range(max_new_tokens):
        window = cur_ids[-seq_len:]
        if len(window) < seq_len:
            window = [0] * (seq_len - len(window)) + window
        inp = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(inp)
        next_id = int(torch.argmax(logits, dim=-1).item())
        cur_ids.append(next_id)
    return "".join(itos[i] for i in cur_ids)


print("\n续写示例 1:", generate_text(model, "马哥出品", max_new_tokens=16))
print("续写示例 2:", generate_text(model, "循环神经", max_new_tokens=18))
