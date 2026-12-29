import json, random
from pathlib import Path


def synthetic(task, n, length):
    r = random.Random(314)
    for i in range(n):
        if task == "memory":
            y = r.choice("ABCDEFGHIJ")
            yield y + "".join(r.choices("0123456789", k=length - 2)) + "?", y
        elif task == "translation":
            x = "".join(r.choices("零一二三四五六七八九", k=r.randint(5, 10)))
            yield x, "".join(str("零一二三四五六七八九".index(t)) for t in x)
        elif task == "classification":
            a, b = r.choices(["精彩", "出色", "有趣", "无聊", "糟糕", "乏味"], k=2)
            yield f'第{i}部{r.choice(["电影","短剧","动画"])}开头{a}，但结尾{b}。', str(
                int(b in ["精彩", "出色", "有趣"])
            )
        else:
            yield f'节点{i}的{r.choice(["缓存","网络","磁盘"])}出现{r.choice(["超时","异常","故障"])}，请检查服务日志。', ""


def split(c):
    t = c["task"]
    if c["file"]:
        rows = []
        for line in Path(c["file"]).read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            j = json.loads(line)
            x = j["src" if t == "translation" else "text"]
            y = (
                j["tgt"]
                if t == "translation"
                else "" if t == "language_modeling" else str(j["label"])
            )
            if (
                not isinstance(x, str)
                or not x.strip()
                or not isinstance(y, str)
                or (t != "language_modeling" and not y.strip())
            ):
                raise ValueError(line)
            rows.append((x, y))
    else:
        rows = list(synthetic(t, c["samples"], c["length"]))
    unique = {}
    for x, y in rows:
        if unique.setdefault(x, y) != y:
            raise ValueError("标签冲突 " + x)
    rows = list(unique.items())
    random.Random(42).shuffle(rows)
    n = len(rows) // 10
    if n < 2:
        raise ValueError("至少需要 20 条不同输入")
    return dict(train=rows[2 * n :], valid=rows[n : 2 * n], test=rows[:n])
