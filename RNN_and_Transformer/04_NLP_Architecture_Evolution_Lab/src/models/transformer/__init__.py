import torch
from torch import nn


def causal(x):
    return torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu(1)


class Position(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.pos = nn.Embedding(c["limit"] + 1, c["width"])

    def forward(self, x):
        return x + self.pos(torch.arange(x.size(1), device=x.device))


def stack(c):
    h = c["width"]
    return nn.TransformerEncoder(
        nn.TransformerEncoderLayer(
            h, c["heads"], 4 * h, c["dropout"], batch_first=True
        ),
        c["layers"],
        enable_nested_tensor=False,
    )
