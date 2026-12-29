from collections import Counter
import math


def macro(gold, pred):
    a, b = Counter(gold), Counter(pred)
    hit = Counter(x for x, y in zip(gold, pred) if x == y)
    keys = a.keys() | b.keys()
    return sum(2 * hit[k] / (a[k] + b[k]) for k in keys) / len(keys)


def bleu(pairs):
    # Corpus BLEU on characters, effective order, add-one smoothing
    hits = [0] * 4
    total = [0] * 4
    lp = lr = 0
    for p, r in pairs:
        lp += len(p)
        lr += len(r)
        for i in range(4):

            def grams(s):
                return Counter(s[j : j + i + 1] for j in range(len(s) - i))

            hits[i] += sum((grams(p) & grams(r)).values())
            total[i] += max(0, len(p) - i)
    if not lp:
        return 0.0
    logs = [math.log((x + 1) / (y + 1)) for x, y in zip(hits, total) if y]
    return 100 * math.exp(min(0, 1 - lr / lp) + sum(logs) / len(logs))
