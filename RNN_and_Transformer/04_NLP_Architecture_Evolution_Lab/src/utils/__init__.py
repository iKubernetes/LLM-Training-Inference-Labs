from pathlib import Path
import json, hashlib, yaml
from ..datasets import split
from ..tokenizers import vocab


def save(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def prepare(path, a):
    c = yaml.safe_load(Path("configs/common.yaml").read_text())
    c.update(yaml.safe_load(Path(path).read_text()))
    c.update(c.pop("profiles")[a.profile])
    c.update(file=a.file, profile=a.profile, seed=a.seed, length=a.length)
    if c["task"] == "memory":
        if a.length < 2:
            raise ValueError("length >= 2")
        c["limit"] = a.length
    if a.epochs:
        c["epochs"] = a.epochs
    data = split(c)
    c["ids"] = {v: i for i, v in enumerate(vocab(data["train"], c["task"]))}
    c["labels"] = (
        sorted({y for _, y in data["train"]})
        if c["task"] in ("classification", "memory")
        else []
    )
    if c["labels"] and any(
        y not in c["labels"] for rows in data.values() for _, y in rows
    ):
        raise ValueError("训练集缺少标签")
    key = hashlib.sha256(json.dumps(data).encode()).hexdigest()[:12]
    c["key"] = key
    save(f"data/splits/{key}.json", data)
    save(f"data/tokenizers/{key}.json", c["ids"])
    save(f"data/processed/{key}.json", {s: len(rows) for s, rows in data.items()})
    c["run"] = f"{c['task']}/{a.profile}/{key}/{c['model']}-s{a.seed}-e{c['epochs']}"
    return c, data
