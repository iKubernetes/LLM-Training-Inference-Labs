import sys, argparse, json, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.utils import prepare
from src.models import build
from src.trainers import train
from src.tokenizers import encode, batch
from src.inference import decode, render
from src.evaluators import evaluate
from src.visualization import report, heat


def main(cmd):
    p = argparse.ArgumentParser()
    for k in [
        "task",
        "file",
        "config",
        "suite",
        "checkpoint",
        "text",
        "prompt",
        "dataset",
    ]:
        p.add_argument("--" + k)
    p.add_argument("--profile", choices=["smoke", "demo", "full"], default="smoke")
    p.add_argument("--models", nargs="+")
    p.add_argument("--lengths", nargs="+", type=int)
    p.add_argument("--show-attention", action="store_true")
    p.add_argument("--format", choices=["html"], default="html")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    for key, val in [
        ("length", 8),
        ("seed", 17),
        ("epochs", 0),
        ("max-new-tokens", 50),
        ("temperature", 0.0),
    ]:
        p.add_argument("--" + key, type=type(val), default=val)
    a = p.parse_args()
    device = a.device
    torch.set_num_threads(2)
    if cmd in ["compare", "build_report"]:
        return report(a)
    if cmd == "download_dataset":
        if a.dataset != "chnsenticorp":
            p.error("指定 --dataset chnsenticorp")
        from datasets import load_dataset

        ds = load_dataset("lansinuote/ChnSentiCorp", split="train")
        with open("data/raw/chnsenticorp.jsonl", "w", encoding="utf8") as f:
            for row in ds:
                f.write(
                    json.dumps(
                        dict(text=row["text"], label=row["label"]), ensure_ascii=False
                    )
                    + "\n"
                )
        return
    if cmd in ["evaluate", "predict", "generate", "benchmark"]:
        if not a.checkpoint:
            p.error("需要 --checkpoint")
        state = torch.load(a.checkpoint, map_location=device, weights_only=True)
        c = state["config"]
        net = build(c).to(device)
        net.load_state_dict(state["state"])
        net.eval()
        if cmd in ["evaluate", "benchmark"]:
            rows = json.loads(Path("data/splits", c["key"] + ".json").read_text())[
                "test"
            ]
            if cmd == "evaluate":
                return print(evaluate(net, rows, c, device, True)[0])
            x, y = batch(rows[: c["batch"]], c, device)
            d = (
                torch.cat([y.new_ones(len(y), 1), y[:, :-1]], 1)
                if c["task"] == "translation"
                else None
            )
            with torch.no_grad():
                for _ in range(3):
                    net(x, d)
                if x.is_cuda:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                for _ in range(20):
                    net(x, d)
                if x.is_cuda:
                    torch.cuda.synchronize(device)
                print("batch", len(x), "ms/forward", (time.perf_counter() - start) * 50)
            return
        s = a.text or a.prompt
        if not s:
            p.error("需要 --text 或 --prompt")
        lm = c["task"] == "language_modeling"
        if not lm:
            s = s[: c["limit"]]
        x = torch.tensor([encode(s, c["ids"])], device=device)
        if c["labels"]:
            return print(c["labels"][net(x).argmax().item()])
        ids = decode(
            net, x, c, a.max_new_tokens if lm else c["limit"] + 1, a.temperature
        )[0].tolist()
        print((s if lm else "") + render(ids, c))
        if a.show_attention:
            if getattr(net, "weights", None) is None:
                p.error("仅 Bahdanau 和 Luong 支持")
            heat(s, [list(c["ids"])[i] for i in ids], net.weights[0].tolist())
        return
    if a.dataset and not a.file:
        a.file = "data/raw/" + a.dataset + ".jsonl"
    if a.suite:
        paths = sorted(
            Path("configs").glob(("*" if a.suite == "all" else a.suite) + "/*.yaml")
        )
    elif a.config:
        paths = [Path(a.config)]
    elif a.task:
        paths = sorted(Path("configs", a.task).glob("*.yaml"))[:1]
    else:
        paths = []
    if not paths:
        p.error("需要有效的 --config、--suite 或 --task")
    for path in paths:
        for length in a.lengths or [a.length]:
            a.length = length
            c, data = prepare(path, a)
            if cmd == "train":
                train(c, data, device)
            elif cmd == "inspect_model":
                net = build(c).to(device).eval()
                x, y = batch(data["train"][:4], c, device)
                d = (
                    torch.cat([y.new_ones(len(y), 1), y[:, :-1]], 1)
                    if c["task"] == "translation"
                    else None
                )
                print(
                    net,
                    sum(p.numel() for p in net.parameters()),
                    x.shape,
                    net(x, d).shape,
                )
            else:
                print(c["key"], {k: len(v) for k, v in data.items()}, len(c["ids"]))
                if cmd == "generate_dataset":
                    Path("data/synthetic", c["key"] + ".json").write_bytes(
                        Path("data/splits", c["key"] + ".json").read_bytes()
                    )
