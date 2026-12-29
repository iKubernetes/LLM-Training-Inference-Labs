import time, random, torch, json
from pathlib import Path
from ..models import build
from ..utils import save
from ..evaluators import batches, objective, evaluate


def train(c, data, device):
    torch.manual_seed(c["seed"])
    r = random.Random(c["seed"])
    net = build(c).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=c["lr"])
    name = c["run"]
    path = Path("outputs/checkpoints", name, "best.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, c["epochs"] + 1):
        net.train()
        rows = data["train"].copy()
        r.shuffle(rows)
        start = time.perf_counter()
        loss = n = tokens = 0
        norms = []
        for x, y in batches(rows, c, device):
            opt.zero_grad(set_to_none=True)
            l, _, m = objective(net, x, y, c)
            l.backward()
            norms.append(
                float(
                    torch.nn.utils.clip_grad_norm_(
                        net.parameters(), c["clip"], error_if_nonfinite=True
                    )
                )
            )
            opt.step()
            tokens += int(x.ne(0).sum())
            k = int(m.sum())
            loss += l.item() * k
            n += k
        elapsed = time.perf_counter() - start
        valid, _ = evaluate(net, data["valid"], c, device)
        rec = dict(
            epoch=epoch,
            train_loss=loss / n,
            valid_loss=valid["loss"],
            grad_norm=max(norms),
            seconds=elapsed,
            input_tokens_s=tokens / elapsed,
        )
        history.append(rec)
        print(name, rec, flush=True)
        if valid["loss"] < best:
            best = valid["loss"]
            best_epoch = epoch
            torch.save(dict(config=c, state=net.state_dict(), epoch=epoch), path)
    net.load_state_dict(
        torch.load(path, map_location=device, weights_only=True)["state"]
    )
    scores, pairs = evaluate(net, data["test"], c, device, True)
    if pairs:
        save(
            f"outputs/predictions/{name}.json",
            [
                dict(source=x, prediction=p, target=y)
                for (x, _), (p, y) in zip(data["test"], pairs)
            ],
        )
    save(f"outputs/logs/{name}.json", dict(config=c, history=history))
    report = dict(
        run=name,
        model=c["model"],
        task=c["task"],
        length=c["limit"],
        parameters=sum(p.numel() for p in net.parameters()),
        best_epoch=best_epoch,
        train_s=sum(h["seconds"] for h in history),
        device=device,
        peak_MiB=(
            torch.cuda.max_memory_allocated(device) / 2**20
            if device.startswith("cuda")
            else None
        ),
        **scores,
    )
    save(f"outputs/metrics/{name}.json", report)
    print(path, scores)
