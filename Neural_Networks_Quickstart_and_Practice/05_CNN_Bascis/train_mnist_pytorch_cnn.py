import math
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets


# ==================== 1. MNIST 数据加载与预处理（CNN 2D 网格输入） ====================
def _has_local_mnist(data_dir: Path) -> bool:
    """检查本地是否已存在 MNIST 原始 IDX 文件或 torchvision 已处理缓存。"""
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


def load_mnist_cnn_pytorch(
    data_dir: str = "./data",
    val_size: int = 10_000,
    normalize_stats: bool = True,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
    dict[str, float],
]:
    """
    加载 MNIST 数据集供 CNN 使用（本地已有则直接离线读取，否则通过 torchvision 自动下载）：
      - 输入形状为 (N, 1, 28, 28) 的 float32 张量，像素先缩放到 [0, 1]
      - 标签为 (N,) 的 int64 整数（0~9）
      - 从官方训练集（60,000）末尾划出 val_size 作为验证集，官方测试集（10,000）单独保留
    """
    root_path = Path(data_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    download_flag = not _has_local_mnist(root_path)

    raw_train = datasets.MNIST(root=str(root_path), train=True, download=download_flag)
    raw_test = datasets.MNIST(root=str(root_path), train=False, download=download_flag)

    # raw_train.data: [60000, 28, 28] uint8 -> [60000, 1, 28, 28] float32 in [0, 1]
    x_full = raw_train.data.unsqueeze(1).to(dtype=torch.float32) / 255.0
    y_full = raw_train.targets.to(dtype=torch.long)

    x_test = raw_test.data.unsqueeze(1).to(dtype=torch.float32) / 255.0
    y_test = raw_test.targets.to(dtype=torch.long)

    if not (0 < val_size < x_full.shape[0]):
        raise ValueError(f"val_size 必须在 (0, {x_full.shape[0]}) 之间，当前为 {val_size}")

    # 固定切分边界：前 (60000 - val_size) 为训练集，后 val_size 为验证集
    split_idx = x_full.shape[0] - val_size
    x_train, y_train = x_full[:split_idx], y_full[:split_idx]
    x_val, y_val = x_full[split_idx:], y_full[split_idx:]

    # 仅使用训练集计算标准化统计量，再复用至验证集与测试集，避免数据泄漏
    stats = {"mean": 0.0, "std": 1.0}
    if normalize_stats:
        mean = float(x_train.mean().item())
        std = float(x_train.std(unbiased=False).item())
        std = std if std > 1e-8 else 1.0
        stats = {"mean": mean, "std": std}

        x_train = (x_train - mean) / std
        x_val = (x_val - mean) / std
        x_test = (x_test - mean) / std

    return (x_train, y_train), (x_val, y_val), (x_test, y_test), stats


# ==================== 2. CNN 模型定义 ====================
class PyTorchMNISTCNN(nn.Module):
    """
    适用于 28x28 单通道灰度图的二维卷积神经网络：
      Conv 1 (1 -> 32, 3x3, pad=1) + ReLU + MaxPool(2) -> [B, 32, 14, 14]
      Conv 2 (32 -> 64, 3x3, pad=1) + ReLU + MaxPool(2) -> [B, 64, 7, 7]
      Flatten (3136) -> Linear (3136 -> 128) + ReLU -> Linear (128 -> 10)
    """

    def __init__(self, seed: int = 42) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)

        self.reset_parameters(seed=seed)

    def reset_parameters(self, seed: int = 42) -> None:
        """对卷积层与全连接隐藏层使用 He 正态初始化，偏置初始化为零。"""
        gen = torch.Generator().manual_seed(seed)

        # Conv1 fan_in = 1 * 3 * 3 = 9
        nn.init.normal_(self.conv1.weight, mean=0.0, std=math.sqrt(2.0 / (1 * 3 * 3)), generator=gen)
        nn.init.zeros_(self.conv1.bias)

        # Conv2 fan_in = 32 * 3 * 3 = 288
        nn.init.normal_(self.conv2.weight, mean=0.0, std=math.sqrt(2.0 / (32 * 3 * 3)), generator=gen)
        nn.init.zeros_(self.conv2.bias)

        # FC1 fan_in = 64 * 7 * 7 = 3136
        nn.init.normal_(self.fc1.weight, mean=0.0, std=math.sqrt(2.0 / (64 * 7 * 7)), generator=gen)
        nn.init.zeros_(self.fc1.bias)

        # 输出层采用较小的正态初始化与零偏置
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01, generator=gen)
        nn.init.zeros_(self.fc2.bias)

    def count_params(self) -> dict[str, int]:
        p_conv1 = sum(p.numel() for p in self.conv1.parameters())
        p_conv2 = sum(p.numel() for p in self.conv2.parameters())
        p_fc1 = sum(p.numel() for p in self.fc1.parameters())
        p_fc2 = sum(p.numel() for p in self.fc2.parameters())
        return {
            "Conv 1": p_conv1,
            "Conv 2": p_conv2,
            "FC 1": p_fc1,
            "FC 2": p_fc2,
            "Total": p_conv1 + p_conv2 + p_fc1 + p_fc2,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播，输入 [B, 1, 28, 28]，输出未归一化的 [B, 10] Logits。"""
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        logits = self.fc2(x)
        return logits

    @torch.no_grad()
    def predict(self, x: torch.Tensor, device: torch.device | None = None) -> torch.Tensor:
        """预测类别编号 [N,]（无需经过 Softmax）。"""
        self.eval()
        target_device = device if device is not None else next(self.parameters()).device
        logits = self.forward(x.to(target_device))
        return torch.argmax(logits, dim=1)


# ==================== 3. 评估与原子存档工具 ====================
@torch.no_grad()
def evaluate_pytorch_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """在验证集或测试集上评估平均交叉熵 Loss 与准确率。"""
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
    """先写入临时文件再原子替换目标文件，防止训练/写盘中断导致存档损坏。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = filepath.parent / f".{filepath.name}.tmp"
    torch.save(payload, tmp_path)
    tmp_path.replace(filepath)


def build_model_state_dict_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """导出独立的 CPU Tensor state_dict 快照，避免后续训练原地修改污染存档。"""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ==================== 4. 训练与评估闭环 ====================
def train_mnist_cnn_pytorch(
    data_dir: str = "./data",
    ckpt_dir: str = "./checkpoints_cnn_pytorch",
    val_size: int = 10_000,
    batch_size: int = 128,
    epochs: int = 10,
    lr: float = 1e-3,
    normalize_stats: bool = True,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_mem = device.type == "cuda"

    (x_train, y_train), (x_val, y_val), (x_test, y_test), stats = load_mnist_cnn_pytorch(
        data_dir=data_dir,
        val_size=val_size,
        normalize_stats=normalize_stats,
    )

    train_gen = torch.Generator().manual_seed(seed + 1)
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

    model = PyTorchMNISTCNN(seed=seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    save_dir = Path(ckpt_dir)
    best_path = save_dir / "best_model.pt"
    last_path = save_dir / "last_checkpoint.pt"

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = -1
    global_step = 0

    print(f"运行设备: {device} | 参数统计: {model.count_params()}")
    print(
        f"样本划分 -> Train: {x_train.shape[0]} | Val: {x_val.shape[0]} | Test: {x_test.shape[0]} "
        f"| 训练集统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    )

    for epoch in range(1, epochs + 1):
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

        val_loss, val_acc = evaluate_pytorch_model(model, val_loader, criterion, device)

        improved_mark = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            save_pt_atomic(
                best_path,
                {
                    "model_state_dict": build_model_state_dict_cpu(model),
                    "stats": stats,
                    "epoch": epoch,
                    "val_loss": best_val_loss,
                    "val_acc": best_val_acc,
                },
            )
            improved_mark = " * [Saved best_model.pt]"

        save_pt_atomic(
            last_path,
            {
                "model_state_dict": build_model_state_dict_cpu(model),
                "optimizer_state_dict": optimizer.state_dict(),
                "stats": stats,
                "epoch": epoch,
                "global_step": global_step,
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "seed": seed,
            },
        )

        print(
            f"Epoch [{epoch:2d}/{epochs:2d}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2%}{improved_mark}"
        )

    test_loss, test_acc = evaluate_pytorch_model(model, test_loader, criterion, device)
    print("-" * 72)
    print(f"测试集评估（Test Set）-> Loss: {test_loss:.4f} | Acc: {test_acc:.2%}")
    print(
        f"存档完成 -> Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2%}) | "
        f"最佳权重: {best_path} | 最近检查点: {last_path}"
    )


if __name__ == "__main__":
    train_mnist_cnn_pytorch(
        data_dir="./data",
        ckpt_dir="./checkpoints_cnn_pytorch",
        val_size=10_000,
        batch_size=128,
        epochs=10,
        lr=1e-3,
        normalize_stats=True,
        seed=42,
    )
