import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 1. 模型定义（与训练脚本结构严格一致） ====================
class PyTorchMNISTMLP(nn.Module):
    """
    784 -> 128 -> ReLU -> 64 -> ReLU -> 10（总参数量 109,386）
    """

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


# ==================== 2. 独立加载 best_model.pt 与校验 ====================
def load_best_model_pt(ckpt_path: Path, device: torch.device) -> tuple[PyTorchMNISTMLP, dict[str, float], dict]:
    """
    加载 best_model.pt 并核对结构、张量形状、数值有限性及预处理统计量。
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到最佳权重文件: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"存档格式不符合预期，缺少 model_state_dict: {ckpt_path}")

    model = PyTorchMNISTMLP(seed=0)
    expected_shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    state_dict = ckpt["model_state_dict"]

    missing_keys = set(expected_shapes.keys()) - set(state_dict.keys())
    if missing_keys:
        raise KeyError(f"state_dict 缺少键: {sorted(missing_keys)}")

    for key, exp_shape in expected_shapes.items():
        tensor = state_dict[key]
        if tuple(tensor.shape) != exp_shape:
            raise ValueError(f"权重 {key} 形状不匹配: 期望 {exp_shape}, 实际 {tuple(tensor.shape)}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"权重 {key} 存在 NaN 或 Inf")

    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    stats = ckpt.get("stats") or {"mean": 0.0, "std": 1.0}
    stats = {"mean": float(stats["mean"]), "std": float(stats["std"])}
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
    return model, stats, meta


# ==================== 3. 独立测试集加载 ====================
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


# ==================== 4. 独立推理与测试集评估 ====================
@torch.no_grad()
def evaluate_best_model(
    ckpt_path: str = "./checkpoints_pytorch/best_model.pt",
    data_dir: str = "./data",
    batch_size: int = 256,
    probe_size: int = 16,
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, stats, meta = load_best_model_pt(Path(ckpt_path), device=device)

    saved_epoch = meta.get("epoch", "N/A")
    saved_val_loss = meta.get("val_loss", float("nan"))
    saved_val_acc = meta.get("val_acc", float("nan"))
    print(
        f"[1/3 权重加载校验通过] 设备={device} | 文件={ckpt_path} | "
        f"存档 Epoch={saved_epoch} (Val Loss={saved_val_loss:.4f}, Val Acc={saved_val_acc:.2%}) | "
        f"统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    )

    x_test, y_test = load_test_set_pytorch(data_dir=data_dir)
    x_test_norm = (x_test - stats["mean"]) / stats["std"]

    # 固定样本（前 probe_size 条）推理抽检
    x_probe = x_test_norm[:probe_size].to(device)
    y_probe = y_test[:probe_size]
    probe_logits = model(x_probe)
    probe_probs = torch.softmax(probe_logits, dim=1)
    probe_preds = torch.argmax(probe_logits, dim=1).cpu()
    probe_acc = float((probe_preds == y_probe).float().mean().item())

    print(
        f"[2/3 固定样本推理] 前 {probe_size} 条 Acc={probe_acc:.2%} | "
        f"预测={probe_preds[:10].tolist()} | 真实={y_probe[:10].tolist()}"
    )
    print(
        f"    前 3 条最高置信度: "
        + ", ".join(
            f"#{i}(pred={int(probe_preds[i])}, conf={float(probe_probs[i, probe_preds[i]]):.1%})"
            for i in range(min(3, probe_size))
        )
    )

    # 全量测试集（10,000 条）评估
    criterion = nn.CrossEntropyLoss()
    test_loader = DataLoader(TensorDataset(x_test_norm, y_test), batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for bx, by in test_loader:
        bx = bx.to(device, non_blocking=True)
        by = by.to(device, non_blocking=True)
        logits = model(bx)
        loss = criterion(logits, by)
        preds = torch.argmax(logits, dim=1)

        bs = bx.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((preds == by).sum().item())
        total_samples += bs

    test_loss = total_loss / total_samples
    test_acc = total_correct / total_samples
    print(f"[3/3 独立测试集评估] 样本数={total_samples} | Test Loss={test_loss:.4f} | Test Acc={test_acc:.2%}")
    return {"test_loss": test_loss, "test_acc": test_acc}


if __name__ == "__main__":
    evaluate_best_model()
