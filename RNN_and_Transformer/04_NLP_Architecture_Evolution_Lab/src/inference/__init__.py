import torch


@torch.no_grad()
def decode(net, x, c, steps, temp=0):
    d = x.new_ones((len(x), 1))
    done = x.new_zeros(len(x), dtype=torch.bool)
    lm = c["task"] == "language_modeling"
    if lm:
        d = torch.cat([d, x], 1)
    start = d.size(1)
    for _ in range(steps):
        scores = (net(d[:, -c["limit"] :]) if lm else net(x, d))[:, -1].clone()
        scores[:, :2] = -torch.inf
        token = (
            torch.multinomial((scores / temp).softmax(-1), 1).squeeze(1)
            if temp
            else scores.argmax(-1)
        )
        token[done] = 0
        done |= token.eq(2)
        d = torch.cat([d, token[:, None]], 1)
        if done.all():
            break
    return d[:, start:]


def render(ids, c):
    chars = list(c["ids"])
    return "".join(chars[i] for i in ids if i not in (0, 1, 2))
