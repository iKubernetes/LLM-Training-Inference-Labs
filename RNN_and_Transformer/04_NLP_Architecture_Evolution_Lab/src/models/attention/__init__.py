import torch
from torch import nn


class Alignment(nn.Module):
    def __init__(self, name, h):
        super().__init__()
        self.name = name
        if name == "bahdanau":
            self.key = nn.Linear(h, h)
            self.query = nn.Linear(h, h, bias=False)
            self.v = nn.Linear(h, 1, bias=False)
        if name == "luong_general":
            self.key = nn.Linear(h, h, bias=False)

    def forward(self, q, memory, mask):
        if self.name == "bahdanau":
            score = self.v(
                torch.tanh(self.key(memory) + self.query(q)[:, None])
            ).squeeze(-1)
        else:
            k = self.key(memory) if hasattr(self, "key") else memory
            score = (k * q[:, None]).sum(-1)
        a = score.masked_fill(mask, -torch.inf).softmax(1)
        return (a[:, :, None] * memory).sum(1), a
