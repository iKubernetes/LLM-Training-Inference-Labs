import torch
from torch.nn.utils.rnn import pad_sequence


def vocab(rows, t):
    chars = set()
    for x, y in rows:
        chars.update(x + (y if t == "translation" else ""))
    return ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(chars)


def encode(x, v):
    return [v.get(a, 3) for a in x]


def batch(rows, c, device):
    v = c["ids"]
    t = c["task"]
    m = c["limit"]
    xs = []
    ys = []
    for x, y in rows:
        a = encode(x, v)[:m]
        if t == "language_modeling":
            b = a + [2]
            a = [1] + a
        elif t == "translation":
            b = encode(y, v)[:m] + [2]
        else:
            b = c["labels"].index(y)
        xs.append(torch.tensor(a))
        ys.append(torch.tensor(b))

    def pad(z):
        return (pad_sequence(z, batch_first=True) if z[0].ndim else torch.stack(z)).to(
            device
        )

    return pad(xs), pad(ys)
