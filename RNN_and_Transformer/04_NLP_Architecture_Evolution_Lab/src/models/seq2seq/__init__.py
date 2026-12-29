import torch
from torch import nn
from ..attention import Alignment
from ..recurrent import cell, run
from ..transformer import Position, causal


class Translator(nn.Module):
    def __init__(self, c):
        super().__init__()
        n = self.name = c["model"]
        h = c["width"]
        v = len(c["ids"])
        l = c["layers"]
        self.emb = nn.Embedding(v, h, 0)
        self.weights = None
        self.out = nn.Linear(h, v)
        if n == "transformer":
            self.pos = Position(c)
            self.net = nn.Transformer(
                h, c["heads"], l, l, 4 * h, c["dropout"], batch_first=True
            )
            return
        self.att = n in ("bahdanau", "luong_dot", "luong_general")
        bi = self.att or n == "seq2seq_bilstm"
        kind = nn.LSTM if bi else cell(n)
        self.enc = kind(h, h // 2 if bi else h, l, bidirectional=bi, batch_first=True)
        self.dec = kind(2 * h if n == "bahdanau" else h, h, l, batch_first=True)
        if self.att:
            self.align = Alignment(n, h)
            self.combine = nn.Linear(2 * h, h)

    def forward(self, x, d):
        mask = x.eq(0)
        src = self.emb(x)
        tgt = self.emb(d)
        if self.name == "transformer":
            return self.out(
                self.net(
                    self.pos(src),
                    self.pos(tgt),
                    tgt_mask=causal(d),
                    src_key_padding_mask=mask,
                    tgt_key_padding_mask=d.eq(0),
                    memory_key_padding_mask=mask,
                )
            )
        mem, state = run(self.enc, src, mask)
        if self.enc.bidirectional:
            state = tuple(torch.cat([s[::2], s[1::2]], -1) for s in state)
        if not self.att:
            return self.out(self.dec(tgt, state)[0])
        outputs = []
        weights = []
        for token in tgt.unbind(1):
            if self.name == "bahdanau":
                ctx, a = self.align(state[0][-1], mem, mask)
                token = torch.cat([token, ctx], 1)
            z, state = self.dec(token[:, None], state)
            if self.name != "bahdanau":
                ctx, a = self.align(z[:, 0], mem, mask)
            outputs.append(torch.tanh(self.combine(torch.cat([z[:, 0], ctx], 1))))
            weights.append(a.detach())
        self.weights = torch.stack(weights, 1)
        return self.out(torch.stack(outputs, 1))
