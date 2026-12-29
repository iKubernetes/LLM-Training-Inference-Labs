import json, html
from pathlib import Path


def report(a):
    rows = []
    for p in sorted(Path("outputs/metrics").rglob("*.json")):
        d = json.loads(p.read_text())
        if a.task and d["task"] != a.task or a.models and d["model"] not in a.models:
            continue
        print(d)
        log = json.loads(Path("outputs/logs", d["run"] + ".json").read_text())[
            "history"
        ]
        peak = max(max(i["train_loss"], i["valid_loss"]) for i in log) or 1
        svg = '<svg width="320" height="90">'
        for k, color in [("train_loss", "#2563eb"), ("valid_loss", "#e35a28")]:
            pts = " ".join(
                f"{5+310*j/max(1,len(log)-1)},{85-80*i[k]/peak}"
                for j, i in enumerate(log)
            )
            svg += f'<polyline points="{pts} {pts.split()[-1]}" stroke="{color}" stroke-width="3" stroke-linecap="round" fill="none"/>'
        rows.append(
            "<article><h2>"
            + html.escape(d["run"])
            + "</h2>"
            + svg
            + "</svg><pre>"
            + html.escape(json.dumps(d, indent=2))
            + "</pre></article>"
        )
    if not rows:
        raise SystemExit("没有匹配的训练记录")
    out = Path("outputs/reports", (a.task or "all") + ".html")
    out.write_text(
        "<meta charset=utf-8><title>马哥教育 · NLP</title><style>body{background:#eef4fb;color:#152e51;font:16px system-ui;margin:4%}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(365px,1fr));gap:18px}article{padding:20px;background:white;border-radius:16px;overflow-wrap:anywhere}pre{white-space:pre-wrap}h2{font-size:16px}</style><h1>马哥教育 · NLP 实验报告</h1>训练损失（蓝）与验证损失（橙） · 各图独立刻度 · 请核对数据指纹和上下文长度<main>"
        + "".join(rows)
        + "</main>",
        encoding="utf8",
    )
    print(out)


def heat(x, y, w):
    rows = [
        "<meta charset=utf-8><h2>目标 ↓ / 源 →</h2><table><tr><th></th>"
        + "".join("<th>" + html.escape(t) + "</th>" for t in x)
        + "</tr>"
    ]
    for t, line in zip(y, w):
        rows.append(
            "<tr><th>"
            + html.escape(t)
            + "</th>"
            + "".join(
                f'<td style="padding:6px;background:rgba(30,125,245,{v})">{v:.3f}</td>'
                for v in line
            )
            + "</tr>"
        )
    p = Path("outputs/figures/attention.html")
    p.write_text("".join(rows) + "</table>", encoding="utf8")
    print(p)
