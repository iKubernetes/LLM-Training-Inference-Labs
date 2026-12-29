import torch, math
from ..tokenizers import batch
from ..inference import decode, render
from ..metrics import macro, bleu


def batches(rows, c, device):
    for i in range(0, len(rows), c["batch"]):
        yield batch(rows[i : i + c["batch"]], c, device)


def objective(net, x, y, c):
    d = None
    if c["task"] == "translation":
        d = torch.cat([y.new_ones(len(y), 1), y[:, :-1]], 1)
    z = net(x, d)
    valid = y.ne(0) if y.ndim == 2 else torch.ones_like(y, dtype=torch.bool)
    loss = torch.nn.functional.cross_entropy(z[valid], y[valid])
    return loss, z.argmax(-1), valid


@torch.no_grad()
def evaluate(net, rows, c, device, test=False):
    net.eval()
    n = hit = loss = 0
    pred = []
    gold = []
    pairs = []
    for x, y in batches(rows, c, device):
        l, p, m = objective(net, x, y, c)
        k = int(m.sum())
        n += k
        loss += l.item() * k
        hit += int(((p == y) & m).sum())
        if y.ndim == 1:
            pred.extend(p.tolist())
            gold.extend(y.tolist())
        if test and c["task"] == "translation":
            hyp = decode(net, x, c, c["limit"] + 1)
            for a in hyp.tolist():
                pairs.append((render(a, c), rows[len(pairs)][1][: c["limit"]]))
    result = dict(loss=loss / n)
    result["accuracy" if gold else "token_accuracy"] = hit / n
    if gold:
        result["macro_f1"] = macro(gold, pred)
    if pairs:
        result.update(
            exact_match=sum(a == b for a, b in pairs) / len(pairs),
            char_bleu=bleu(pairs),
        )
    if c["task"] == "language_modeling":
        result["ppl"] = math.exp(loss / n)
    return result, pairs
