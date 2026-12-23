import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 目标规律: y = 1.5 * ReLU(ReLU(x1+x2-0.5) + ReLU(x3-x4)) + 2.0 * ReLU(ReLU(2x1-x3+0.5) - 0.5*ReLU(x3-x4)) + 0.5
def target_y(x: torch.Tensor) -> torch.Tensor:
    h1_a = torch.relu(x[:, 0] + x[:, 1] - 0.5)
    h1_b = torch.relu(x[:, 2] - x[:, 3])
    h1_c = torch.relu(2.0 * x[:, 0] - x[:, 2] + 0.5)
    h2_a = torch.relu(h1_a + h1_b)
    h2_b = torch.relu(h1_c - 0.5 * h1_b)
    return (1.5 * h2_a + 2.0 * h2_b + 0.5).unsqueeze(1)

X = torch.tensor([
    [1.0, 0.5, 2.0, 1.0],
    [0.0, 1.0, 1.0, 2.0],
    [2.0, 0.0, 1.0, 0.0],
    [0.5, 1.5, 2.0, 0.5],
], dtype=torch.float32)
Y = target_y(X)

class DeepMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 3),
            nn.ReLU(),
            nn.Linear(3, 2),
            nn.ReLU(),
            nn.Linear(2, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.constant_(m.weight, 0.2)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DeepMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

loader = DataLoader(TensorDataset(X, Y), batch_size=2, shuffle=True)
epochs = 60
global_step = 0

for epoch in range(1, epochs + 1):
    model.train()
    for bx, by in loader:
        global_step += 1
        bx, by = bx.to(device), by.to(device)

        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

    if epoch in (1, 20, 40, 60):
        model.eval()
        with torch.no_grad():
            full_loss = criterion(model(X.to(device)), Y.to(device)).item()
            last_bias = model.net[-1].bias.item()
        print(f"ep={epoch:2d} step={global_step:3d} | loss={full_loss:.4f} | c={last_bias:.3f}")
