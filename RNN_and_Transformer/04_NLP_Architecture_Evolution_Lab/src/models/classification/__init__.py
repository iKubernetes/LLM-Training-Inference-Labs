import torch
from torch import nn
from ..recurrent import run, cell
from ..transformer import Position, stack


class Classifier(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c["width"]
        self.name = n = c["model"]
        self.emb = nn.Embedding(len(c["ids"]), h, 0)
        if n == "transformer_encoder":
            self.net = stack(c)
            self.pos = Position(c)
        elif n != "mean_pooling":
            bi = n.startswith("bi")
            self.net = cell(n)(h, h, c["layers"], batch_first=True, bidirectional=bi)
            if bi:
                h *= 2
            if n.endswith("attention"):
                self.score = nn.Linear(h, 1)
        self.head = nn.Sequential(
            nn.Dropout(c["dropout"]), nn.Linear(h, len(c["labels"]))
        )

    def forward(self, x, d=None):
        mask = x.eq(0)
        z = self.emb(x)
        if self.name in ["mean_pooling", "transformer_encoder"]:
            if self.name == "transformer_encoder":
                z = self.net(self.pos(z), src_key_padding_mask=mask)
            pooled = z.masked_fill(mask[:, :, None], 0).sum(1) / (~mask).sum(
                1, keepdim=True
            )
        else:
            out, state = run(self.net, z, mask)
            h = state[0] if isinstance(state, tuple) else state
            if hasattr(self, "score"):
                weights = (
                    self.score(out).masked_fill(mask[:, :, None], -torch.inf).softmax(1)
                )
                pooled = (weights * out).sum(1)
            else:
                pooled = (
                    torch.cat([h[-2], h[-1]], 1) if self.net.bidirectional else h[-1]
                )
        return self.head(pooled)
