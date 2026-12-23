import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 1. 模型定义（与训练/评估脚本结构严格一致） ====================
class PyTorchMNISTMLP(nn.Module):
    """784 -> 128 -> ReLU -> 64 -> ReLU -> 10（总参数量 109,386）。"""

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 10)
        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int = 42) -> None:
        gen = torch.Generator().manual_seed(seed)
        for layer, fan_in in ((self.fc1, 784), (self.fc2, 128), (self.fc3, 64)):
            nn.init.normal_(layer.weight, mean=0.0, std=math.sqrt(2.0 / fan_in), generator=gen)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.relu1(self.fc1(x))
        h2 = self.relu2(self.fc2(h1))
        return self.fc3(h2)


# ==================== 2. 数据与权重加载 ====================
def _has_local_mnist(data_dir: Path) -> bool:
    raw_dir = data_dir / "MNIST" / "raw"
    has_raw = all(
        (raw_dir / f"{stem}.gz").exists() or (raw_dir / stem).exists()
        for stem in (
            "train-images-idx3-ubyte",
            "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte",
            "t10k-labels-idx1-ubyte",
        )
    )
    processed_dir = data_dir / "MNIST" / "processed"
    has_processed = (processed_dir / "training.pt").exists() and (processed_dir / "test.pt").exists()
    return has_raw or has_processed


def load_test_set_pytorch(data_dir: str = "./data") -> tuple[torch.Tensor, torch.Tensor]:
    """加载 MNIST 官方测试集（10,000 张），展平为 [10000, 784] float32（缩放到 [0, 1]）。"""
    root_path = Path(data_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    download_flag = not _has_local_mnist(root_path)

    raw_test = datasets.MNIST(root=str(root_path), train=False, download=download_flag)
    x_test = raw_test.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    y_test = raw_test.targets.to(dtype=torch.long)
    return x_test, y_test


def load_best_model_pt(ckpt_path: Path, device: torch.device) -> tuple[PyTorchMNISTMLP, dict[str, float], dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到最佳权重文件: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"存档格式不符合预期，缺少 model_state_dict: {ckpt_path}")

    model = PyTorchMNISTMLP(seed=0)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    stats = ckpt.get("stats") or {"mean": 0.0, "std": 1.0}
    stats = {"mean": float(stats["mean"]), "std": float(stats["std"])}
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, stats, meta


# ==================== 3. 混淆矩阵与误分类深度分析 ====================
@torch.no_grad()
def analyze_misclassifications_pytorch(
    ckpt_path: str = "./checkpoints_pytorch/best_model.pt",
    data_dir: str = "./data",
    batch_size: int = 256,
    top_pairs: int = 8,
    num_error_samples: int = 10,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats, meta = load_best_model_pt(Path(ckpt_path), device=device)

    x_test, y_test = load_test_set_pytorch(data_dir=data_dir)
    x_test_norm = (x_test - stats["mean"]) / stats["std"]

    criterion = nn.CrossEntropyLoss()
    test_loader = DataLoader(TensorDataset(x_test_norm, y_test), batch_size=batch_size, shuffle=False)

    all_probs = []
    all_preds = []
    loss_sum = 0.0
    total_samples = 0

    for bx, by in test_loader:
        bx = bx.to(device, non_blocking=True)
        by = by.to(device, non_blocking=True)

        logits = model(bx)
        loss = criterion(logits, by)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        bs = bx.size(0)
        loss_sum += float(loss.item()) * bs
        total_samples += bs
        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())

    probs_all = torch.cat(all_probs, dim=0)  # [10000, 10]
    preds_all = torch.cat(all_preds, dim=0)  # [10000]
    targets_all = y_test  # [10000]

    test_loss = loss_sum / total_samples
    num_errors = int((preds_all != targets_all).sum().item())
    test_acc = (total_samples - num_errors) / total_samples

    # 1. 全局摘要
    print("=" * 78)
    print("[1/4 测试集全局摘要]")
    print(
        f"设备={device} | 存档 Epoch={meta.get('epoch', 'N/A')} | "
        f"统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    )
    print(
        f"样本总数={total_samples} | 正确={total_samples - num_errors} | "
        f"误分类={num_errors} ({num_errors / total_samples:.2%}) | "
        f"Test Loss={test_loss:.4f} | Test Acc={test_acc:.2%}"
    )

    # 2. 10x10 混淆矩阵（行=真实 True，列=预测 Pred）+ 每类 Recall / Precision
    cm = torch.zeros((10, 10), dtype=torch.int64)
    for t, p in zip(targets_all.tolist(), preds_all.tolist()):
        cm[t, p] += 1

    print("\n[2/4 测试集 10x10 混淆矩阵（行=真实 True，列=预测 Pred）]")
    print("T\\P " + " ".join(f"{c:4d}" for c in range(10)) + " |  Recall")
    for r in range(10):
        row_cells = " ".join(f"{int(cm[r, c]):4d}" for c in range(10))
        row_sum = int(cm[r].sum().item())
        recall = int(cm[r, r].item()) / row_sum if row_sum > 0 else 0.0
        print(f" {r}  {row_cells} | {recall:6.2%}")

    prec_items = []
    for c in range(10):
        col_sum = int(cm[:, c].sum().item())
        prec = int(cm[c, c].item()) / col_sum if col_sum > 0 else 0.0
        prec_items.append(f"{c}:{prec:.1%}")
    print("各类精确率 Precision -> " + " | ".join(prec_items))

    # 3. Top 易混淆数字对（真实 -> 预测）
    confused_pairs: list[tuple[int, int, int]] = []
    for r in range(10):
        for c in range(10):
            if r != c and int(cm[r, c].item()) > 0:
                confused_pairs.append((int(cm[r, c].item()), r, c))
    confused_pairs.sort(reverse=True)

    print(f"\n[3/4 Top {min(top_pairs, len(confused_pairs))} 易混淆数字对（真实 True -> 预测 Pred）]")
    for rank, (cnt, r, c) in enumerate(confused_pairs[:top_pairs], start=1):
        share = cnt / num_errors if num_errors > 0 else 0.0
        print(f"  #{rank} 真实 {r} -> 预测 {c} : {cnt:2d} 条（占全部误分类 {share:5.1%}）")

    # 4. 误分类置信度分布与典型误分类样本抽检
    err_indices = torch.where(preds_all != targets_all)[0]
    err_confs = probs_all[err_indices, preds_all[err_indices]]

    high_conf_cnt = int((err_confs >= 0.80).sum().item())
    mid_conf_cnt = int(((err_confs >= 0.50) & (err_confs < 0.80)).sum().item())
    low_conf_cnt = int((err_confs < 0.50).sum().item())

    print("\n[4/4 误分类置信度分桶与典型样本抽检]")
    print(
        f"  误分类预测置信度分布 -> 高置信度(>=80%): {high_conf_cnt} 条 | "
        f"中等置信度(50%~80%): {mid_conf_cnt} 条 | 低置信度(<50%): {low_conf_cnt} 条"
    )

    show_n = min(num_error_samples, len(err_indices))
    print(f"  前 {show_n} 条误分类样本明细:")
    for idx_t in err_indices[:show_n]:
        idx = int(idx_t.item())
        true_cls = int(targets_all[idx].item())
        pred_cls = int(preds_all[idx].item())
        p_vec = probs_all[idx]
        top2_vals, top2_cls = torch.topk(p_vec, k=2)
        top2_str = ", ".join(
            f"类别{int(c)}({float(v):.1%})" for v, c in zip(top2_vals, top2_cls)
        )
        true_prob = float(p_vec[true_cls].item())
        print(
            f"    样本 #{idx:4d} | 真实: {true_cls} (真值概率 {true_prob:4.1%}) -> "
            f"预测: {pred_cls} | Top-2: {top2_str}"
        )
    print("=" * 78)


if __name__ == "__main__":
    analyze_misclassifications_pytorch()
