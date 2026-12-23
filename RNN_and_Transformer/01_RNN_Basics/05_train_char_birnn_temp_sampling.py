import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. 准备中文语料与字符级词表
corpus = (
    "马哥教育是一家由马永亮（马哥）于2009年创办的IT职业教育培训机构，"
    "总部位于北京，以“匠心精神，良心教育”为宗旨。"
    "它早年从Linux运维起步，逐步扩展至云计算、大模型工程实践、SRE、Python开发、"
    "人工智能、网络安全、DevOps及云原生等方向，定位于培养面向一线互联网企业的实战型技术人才。"
    "课程形式包括线下面授班、线上直播班以及免费公开课，部分实战项目以小组协作方式模拟企业工作环境。"
)

chars = sorted(set(corpus))
stoi = {ch: idx for idx, ch in enumerate(chars)}
itos = {idx: ch for idx, ch in enumerate(chars)}
vocab_size = len(chars)

ids = torch.tensor([stoi[ch] for ch in corpus], dtype=torch.long)

# 2. 构造滑动窗口训练对：x 为长度 T 的字符序列，y 为紧随其后的下一个字符
seq_len = 8
xs, ys = [], []
for i in range(len(ids) - seq_len):
    xs.append(ids[i : i + seq_len])
    ys.append(ids[i + seq_len])

x_data = torch.stack(xs)  # [N, T]
y_data = torch.stack(ys)  # [N]

loader = DataLoader(TensorDataset(x_data, y_data), batch_size=16, shuffle=True)


# 3. 定义双向字符级 RNN 模型
class CharBiRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 32, hidden_dim: int = 64) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        # bidirectional=True 时，out 的最后一维为前向 + 反向拼接，维度为 2 * hidden_dim
        self.rnn = nn.RNN(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)            # [B, T, E]
        out, _ = self.rnn(emb)             # [B, T, 2*H]
        logits = self.fc(out[:, -1, :])    # [B, V]
        return logits


# 4. 训练闭环
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

model = CharBiRNN(vocab_size=vocab_size, embed_dim=32, hidden_dim=64).to(device)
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


# 5. 支持贪心与温度采样的续写函数
@torch.no_grad()
def generate_text(
    model: nn.Module,
    prompt: str,
    max_new_tokens: int = 28,
    temperature: float | None = None,
) -> str:
    model.eval()
    cur_ids = [stoi.get(ch, 0) for ch in prompt]
    for _ in range(max_new_tokens):
        window = cur_ids[-seq_len:]
        if len(window) < seq_len:
            window = [0] * (seq_len - len(window)) + window
        inp = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(inp)  # [1, V]

        if temperature is None or temperature <= 0:
            next_id = int(torch.argmax(logits, dim=-1).item())
        else:
            scaled_logits = logits / temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        cur_ids.append(next_id)
    return "".join(itos[i] for i in cur_ids)


# 6. 多温度对比演示
prompts = ["马哥教育是", "它早年从Linux", "课程形式包括"]
temperatures = [None, 0.3, 0.8, 1.5]

for prompt in prompts:
    print(f"\n=== 提示词: 「{prompt}」 ===")
    for temp in temperatures:
        torch.manual_seed(123)
        tag = "贪心(argmax)" if temp is None else f"temp={temp:.1f}"
        print(f"  [{tag:12s}] {generate_text(model, prompt, max_new_tokens=28, temperature=temp)}")
