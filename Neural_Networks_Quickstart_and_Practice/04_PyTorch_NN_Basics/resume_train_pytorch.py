import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 1. 模型定义（与训练脚本严格一致） ====================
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


# ==================== 2. 数据加载（复用已有本地数据，缺省自动下载） ====================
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


def load_mnist_with_stats(
    data_dir: str = "./data",
    val_size: int = 10_000,
    saved_stats: dict[str, float] | None = None,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    dict[str, float],
]:
    """加载 MNIST 并按检查点保存的 mean/std（若无则按训练集统计）执行标准化。"""
    root_path = Path(data_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    download_flag = not _has_local_mnist(root_path)

    raw_train = datasets.MNIST(root=str(root_path), train=True, download=download_flag)
    raw_test = datasets.MNIST(root=str(root_path), train=False, download=download_flag)

    x_full = raw_train.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    y_full = raw_train.targets.to(dtype=torch.long)
    x_test = raw_test.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    y_test = raw_test.targets.to(dtype=torch.long)

    if not (0 < val_size < x_full.shape[0]):
        raise ValueError(f"val_size 必须在 (0, {x_full.shape[0]}) 之间，当前为 {val_size}")

    split_idx = x_full.shape[0] - val_size
    x_train, y_train = x_full[:split_idx], y_full[:split_idx]
    x_val, y_val = x_full[split_idx:], y_full[split_idx:]

    if saved_stats is not None:
        mean = float(saved_stats["mean"])
        std = float(saved_stats["std"])
    else:
        mean = float(x_train.mean().item())
        std = float(x_train.std(unbiased=False).item())
        std = std if std > 1e-8 else 1.0

    stats = {"mean": mean, "std": std}
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    x_test = (x_test - mean) / std

    return (x_train, y_train), (x_val, y_val), (x_test, y_test), stats


# ==================== 3. 评估与原子存档辅助函数 ====================
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for bx, by in loader:
        bx = bx.to(device, non_blocking=True)
        by = by.to(device, non_blocking=True)
        logits = model(bx)
        loss = criterion(logits, by)
        preds = torch.argmax(logits, dim=1)

        bs = bx.size(0)
        total_loss += float(loss.item()) * bs
        total_correct += int((preds == by).sum().item())
        total_samples += bs

    return total_loss / total_samples, total_correct / total_samples


def save_pt_atomic(filepath: Path, payload: dict) -> None:
    """先写入临时文件再原子替换，避免存盘中断导致检查点损坏。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = filepath.parent / f".{filepath.name}.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(filepath)


def build_model_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ==================== 4. 从 last_checkpoint.pt 恢复模型与优化器继续训练 ====================
def resume_train_pytorch(
    ckpt_path: str = "./checkpoints_pytorch/last_checkpoint.pt",
    resumed_save_path: str = "./checkpoints_pytorch/resumed_checkpoint.pt",
    best_save_path: str = "./checkpoints_pytorch/best_model.pt",
    data_dir: str = "./data",
    val_size: int = 10_000,
    batch_size: int = 128,
    target_epochs: int = 12,
    lr: float = 0.02,
    update_best_if_improved: bool = True,
    seed: int = 42,
) -> None:
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"未找到检查点文件: {ckpt_file}，请先运行训练脚本生成存档。")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    if "model_state_dict" not in ckpt or "optimizer_state_dict" not in ckpt:
        raise ValueError(f"检查点缺少 model_state_dict 或 optimizer_state_dict: {ckpt_file}")

    saved_epoch = int(ckpt.get("epoch", 0))
    global_step = int(ckpt.get("global_step", 0))
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    best_val_acc = float(ckpt.get("best_val_acc", 0.0))
    best_epoch = int(ckpt.get("best_epoch", saved_epoch))
    saved_stats = ckpt.get("stats")

    start_epoch = saved_epoch + 1
    if start_epoch > target_epochs:
        print(
            f"当前检查点已完成至 Epoch {saved_epoch}，已达到或超过 target_epochs={target_epochs}，"
            f"无需继续训练。"
        )
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    (x_train, y_train), (x_val, y_val), (x_test, y_test), stats = load_mnist_with_stats(
        data_dir=data_dir,
        val_size=val_size,
        saved_stats=saved_stats,
    )

    train_gen = torch.Generator().manual_seed(seed + start_epoch)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=train_gen,
        pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        TensorDataset(x_val, y_val),
        batch_size=256,
        shuffle=False,
        pin_memory=pin_mem,
    )
    test_loader = DataLoader(
        TensorDataset(x_test, y_test),
        batch_size=256,
        shuffle=False,
        pin_memory=pin_mem,
    )

    # 1. 实例化模型并恢复权重
    model = PyTorchMNISTMLP(seed=seed).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)

    # 2. 实例化优化器并恢复优化器状态，随后应用本次续训学习率
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    for group in optimizer.param_groups:
        group["lr"] = lr

    # 记录续训前最后一层权重快照，验证后续步进确有参数更新
    fc3_weight_before = model.fc3.weight.detach().clone()

    print(
        f"[断点续训启动] 设备={device} | 来源={ckpt_file} | "
        f"已完成 Epoch {saved_epoch} (Global Step {global_step}) -> "
        f"从 Epoch {start_epoch} 训至 Epoch {target_epochs} (lr={lr})"
    )
    print(f"预处理统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    for epoch in range(start_epoch, target_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0

        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            global_step += 1
            bs = bx.size(0)
            train_loss_sum += float(loss.item()) * bs
            train_correct += int((torch.argmax(logits, dim=1) == by).sum().item())

        train_loss = train_loss_sum / x_train.shape[0]
        train_acc = train_correct / x_train.shape[0]

        val_loss, val_acc = evaluate_model(model, val_loader, criterion, device)

        improved_mark = ""
        if update_best_if_improved and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            save_pt_atomic(
                Path(best_save_path),
                {
                    "model_state_dict": build_model_state_dict_cpu(model),
                    "stats": stats,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                },
            )
            improved_mark = " * [Updated best_model.pt]"

        print(
            f"Epoch [{epoch:2d}/{target_epochs:2d}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2%} | "
            f"Step: {global_step}{improved_mark}"
        )

    # 另存续训后检查点（保留原 last_checkpoint.pt 作为锚点，便于多轮对比）
    save_pt_atomic(
        Path(resumed_save_path),
        {
            "model_state_dict": build_model_state_dict_cpu(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "stats": stats,
            "epoch": target_epochs,
            "global_step": global_step,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "best_epoch": best_epoch,
            "resumed_from": str(ckpt_file),
            "lr": lr,
        },
    )

    test_loss, test_acc = evaluate_model(model, test_loader, criterion, device)
    fc3_diff = float((model.fc3.weight - fc3_weight_before).abs().max().item())
    print("-" * 78)
    print(f"[续训完成校验] fc3.weight 最大变化={fc3_diff:.2e} | 续训后 Test Loss={test_loss:.4f} | Test Acc={test_acc:.2%}")
    print(f"[已保存续训快照] {resumed_save_path} (epoch={target_epochs}, global_step={global_step})")


if __name__ == "__main__":
    resume_train_pytorch(
        ckpt_path="./checkpoints_pytorch/last_checkpoint.pt",
        resumed_save_path="./checkpoints_pytorch/resumed_checkpoint.pt",
        best_save_path="./checkpoints_pytorch/best_model.pt",
        data_dir="./data",
        val_size=10_000,
        batch_size=128,
        target_epochs=12,
        lr=0.02,
        update_best_if_improved=True,
        seed=42,
    )

