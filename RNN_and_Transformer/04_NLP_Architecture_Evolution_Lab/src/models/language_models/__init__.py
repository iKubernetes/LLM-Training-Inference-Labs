import torch
from torch import nn
from ..transformer import Position, stack, causal
from ..recurrent import cell


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = self.name = c["model"]
        h = c["width"]
        v = len(c["ids"])
        self.emb = nn.Embedding(v, v if n == "bigram" else h, 0)
        if n == "bigram":
            return
        self.head = nn.Linear(h, v, bias=False)
        if n.startswith("minigpt"):
            self.pos = Position(c)
            self.net = stack(c)
            self.head.weight = self.emb.weight
        elif n == "mlp":
            self.net = nn.Sequential(nn.Linear(h * 4, h), nn.Tanh())
        else:
            self.net = cell(n)(h, h, c["layers"], batch_first=True)

    def forward(self, x, d=None):
        z = self.emb(x)
        if self.name == "bigram":
            return z
        if self.name == "mlp":
            z = self.net(nn.functional.pad(z, (0, 0, 3, 0)).unfold(1, 4, 1).flatten(2))
        elif self.name.startswith("minigpt"):
            z = self.net(self.pos(z), mask=causal(x), src_key_padding_mask=x.eq(0))
        else:
            z = self.net(z)[0]
        return self.head(z)
