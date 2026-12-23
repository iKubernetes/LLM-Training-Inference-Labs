import gzip
import math
from pathlib import Path
import numpy as np


# ==================== 1. MNIST 数据加载与预处理 ====================
def _read_idx_images(path: Path) -> np.ndarray:
    """读取 IDX3 图像文件（支持 .gz 或已解压的 *-ubyte），跳过 16 字节文件头。"""
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 784)


def _read_idx_labels(path: Path) -> np.ndarray:
    """读取 IDX1 标签文件（支持 .gz 或已解压的 *-ubyte），跳过 8 字节文件头。"""
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rb") as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return labels.astype(np.int64)


def load_mnist_numpy(
    data_dir: str = "./data",
    val_size: int = 10_000,
    normalize_stats: bool = True,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    dict[str, float],
]:
    """
    加载本地离线 MNIST 数据集并转为纯 NumPy 数组：
      - 输入展平为 (N, 784) 的 float64 数组，像素先缩放到 [0, 1]
      - 标签为 (N,) 的 int64 整数（0~9）
      - 从官方训练集（60,000）末尾划出 val_size 作为验证集，官方测试集（10,000）单独保留
    """
    raw_dir = Path(data_dir) / "MNIST" / "raw"
    has_local_idx = all(
        (raw_dir / f"{stem}.gz").exists() or (raw_dir / stem).exists()
        for stem in (
            "train-images-idx3-ubyte",
            "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte",
            "t10k-labels-idx1-ubyte",
        )
    )

    if has_local_idx:
        # 优先直接用纯 NumPy 读取本地离线 IDX 文件，不触发任何网络请求
        def resolve_file(stem: str) -> Path:
            gz_path = raw_dir / f"{stem}.gz"
            return gz_path if gz_path.exists() else (raw_dir / stem)

        x_full = _read_idx_images(resolve_file("train-images-idx3-ubyte")).astype(np.float64) / 255.0
        y_full = _read_idx_labels(resolve_file("train-labels-idx1-ubyte"))
        x_test = _read_idx_images(resolve_file("t10k-images-idx3-ubyte")).astype(np.float64) / 255.0
        y_test = _read_idx_labels(resolve_file("t10k-labels-idx1-ubyte"))
    else:
        # 兜底：若本地没有 IDX 文件，尝试使用 torchvision（默认 download=False 避免意外联网）
        from torchvision import datasets

        raw_train = datasets.MNIST(root=data_dir, train=True, download=False)
        raw_test = datasets.MNIST(root=data_dir, train=False, download=False)

        x_full = raw_train.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
        y_full = raw_train.targets.numpy().astype(np.int64)
        x_test = raw_test.data.numpy().reshape(-1, 784).astype(np.float64) / 255.0
        y_test = raw_test.targets.numpy().astype(np.int64)

    if not (0 < val_size < x_full.shape[0]):
        raise ValueError(f"val_size 必须在 (0, {x_full.shape[0]}) 之间，当前为 {val_size}")

    # 固定切分边界：前 (60000 - val_size) 为训练集，后 val_size 为验证集
    split_idx = x_full.shape[0] - val_size
    x_train, y_train = x_full[:split_idx], y_full[:split_idx]
    x_val, y_val = x_full[split_idx:], y_full[split_idx:]

    # 仅使用训练集计算标准化统计量，再复用至验证集与测试集，避免数据泄漏
    stats = {"mean": 0.0, "std": 1.0}
    if normalize_stats:
        mean = float(np.mean(x_train))
        std = float(np.std(x_train))
        std = std if std > 1e-8 else 1.0
        stats = {"mean": mean, "std": std}

        x_train = (x_train - mean) / std
        x_val = (x_val - mean) / std
        x_test = (x_test - mean) / std

    return (x_train, y_train), (x_val, y_val), (x_test, y_test), stats


def iter_batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
):
    """按 batch_size 切分并迭代输出 (batch_x, batch_y)。"""
    n = x.shape[0]
    if shuffle:
        gen = rng if rng is not None else np.random.default_rng()
        indices = gen.permutation(n)
    else:
        indices = np.arange(n)

    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        yield x[idx], y[idx]


# ==================== 2. 模型定义（784 -> 128 -> ReLU -> 64 -> ReLU -> 10） ====================
class PureNumPyMNISTMLP:
    """
    对应图中规格的 3 层全连接网络（总参数量 109,386）：
      Linear 1 (784 -> 128) : 784*128 + 128 = 100,480
      ReLU     (128 -> 128) : 0
      Linear 2 (128 -> 64)  : 128*64 + 64   = 8,256
      ReLU     (64 -> 64)   : 0
      Linear 3 (64 -> 10)   : 64*10 + 10    = 650
    """

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)

        self.W1 = rng.normal(0.0, math.sqrt(2.0 / 784), size=(784, 128))
        self.b1 = np.zeros((1, 128), dtype=np.float64)

        self.W2 = rng.normal(0.0, math.sqrt(2.0 / 128), size=(128, 64))
        self.b2 = np.zeros((1, 64), dtype=np.float64)

        self.W3 = rng.normal(0.0, math.sqrt(2.0 / 64), size=(64, 10))
        self.b3 = np.zeros((1, 10), dtype=np.float64)

        self.cache: dict[str, np.ndarray] = {}

    def count_params(self) -> dict[str, int]:
        p1 = self.W1.size + self.b1.size
        p2 = self.W2.size + self.b2.size
        p3 = self.W3.size + self.b3.size
        return {
            "Linear 1": p1,
            "Linear 2": p2,
            "Linear 3": p3,
            "Total": p1 + p2 + p3,
        }

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播，输出未归一化的 [B, 10] Logits。"""
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)

        logits = a2 @ self.W3 + self.b3

        self.cache = {
            "x": x,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "logits": logits,
        }
        return logits

    @staticmethod
    def softmax_cross_entropy(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
        """数值稳定的 Softmax + 交叉熵损失及对 logits 的梯度。"""
        batch_size = logits.shape[0]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        correct_probs = probs[np.arange(batch_size), targets]
        loss = -float(np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))

        d_logits = probs.copy()
        d_logits[np.arange(batch_size), targets] -= 1.0
        d_logits /= batch_size
        return loss, d_logits

    def backward_and_step(self, d_logits: np.ndarray, lr: float = 0.1) -> None:
        """反向传播求梯度并执行 SGD 参数更新。"""
        x = self.cache["x"]
        z1 = self.cache["z1"]
        a1 = self.cache["a1"]
        z2 = self.cache["z2"]
        a2 = self.cache["a2"]

        dW3 = a2.T @ d_logits
        db3 = np.sum(d_logits, axis=0, keepdims=True)
        da2 = d_logits @ self.W3.T

        dz2 = da2 * (z2 > 0.0)

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)
        da1 = dz2 @ self.W2.T

        dz1 = da1 * (z1 > 0.0)

        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W3 -= lr * dW3
        self.b3 -= lr * db3
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1

    def predict(self, x: np.ndarray) -> np.ndarray:
        """预测类别编号 [N,]（无需经过 Softmax）。"""
        logits = self.forward(x)
        return np.argmax(logits, axis=1)


def evaluate_numpy_model(
    model: PureNumPyMNISTMLP,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 256,
) -> tuple[float, float]:
    """在验证集或测试集上评估平均交叉熵 Loss 与准确率（shuffle=False）。"""
    total_loss = 0.0
    total_correct = 0
    n = x.shape[0]

    for bx, by in iter_batches(x, y, batch_size=batch_size, shuffle=False):
        logits = model.forward(bx)
        loss, _ = model.softmax_cross_entropy(logits, by)
        preds = np.argmax(logits, axis=1)

        total_loss += loss * bx.shape[0]
        total_correct += int(np.sum(preds == by))

    return total_loss / n, total_correct / n


# ==================== 【新增改动：第 1 步】存档打包与原子写盘工具 ====================
def build_model_payload(
    model: PureNumPyMNISTMLP,
    stats: dict[str, float],
    extra: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """
    将模型参数、预处理统计量及可选训练状态显式 .copy() 打包为独立快照字典。
    显式拷贝可避免后续训练原地修改张量时污染已有快照（规避引用陷阱）。
    """
    payload: dict[str, np.ndarray] = {
        "W1": model.W1.copy(),
        "b1": model.b1.copy(),
        "W2": model.W2.copy(),
        "b2": model.b2.copy(),
        "W3": model.W3.copy(),
        "b3": model.b3.copy(),
        "mean": np.array([stats["mean"]], dtype=np.float64),
        "std": np.array([stats["std"]], dtype=np.float64),
    }
    if extra:
        # 仅合并附加状态（如 epoch、global_step、best_val_loss 等），不覆盖核心权重键
        for k, v in extra.items():
            if k not in payload:
                payload[k] = v.copy() if isinstance(v, np.ndarray) else np.array(v)
    return payload


def save_npz_atomic(filepath: Path, arrays: dict[str, np.ndarray]) -> None:
    """
    先写入临时 .npz 文件再原子替换目标文件，防止训练/写盘中途异常导致存档损坏。
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    # 传入不带额外 .npz 尾缀的临时路径，让 np.savez 统一生成 '<stem>.npz' 后再 replace
    tmp_base = filepath.parent / f".{filepath.stem}.tmp"
    tmp_actual = Path(f"{tmp_base}.npz")
    np.savez(tmp_base, **arrays)
    tmp_actual.replace(filepath)


# ==================== 3. 训练与评估闭环（含【第 2 步】双轨存档） ====================
def train_mnist_numpy(
    data_dir: str = "./data",
    ckpt_dir: str = "./checkpoints_numpy",
    val_size: int = 10_000,
    batch_size: int = 128,
    epochs: int = 10,
    lr: float = 0.1,
    normalize_stats: bool = True,
    seed: int = 42,
) -> None:
    (x_train, y_train), (x_val, y_val), (x_test, y_test), stats = load_mnist_numpy(
        data_dir=data_dir,
        val_size=val_size,
        normalize_stats=normalize_stats,
    )

    model = PureNumPyMNISTMLP(seed=seed)
    train_rng = np.random.default_rng(seed + 1)

    # 【新增改动：第 2 步】初始化最佳验证指标追踪、步数计数器与存档路径
    save_dir = Path(ckpt_dir)
    best_path = save_dir / "best_model.npz"
    last_path = save_dir / "last_checkpoint.npz"
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = -1
    global_step = 0

    print("参数统计:", model.count_params())
    print(
        f"样本划分 -> Train: {x_train.shape[0]} | Val: {x_val.shape[0]} | Test: {x_test.shape[0]} "
        f"| 训练集统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}"
    )

    for epoch in range(1, epochs + 1):
        train_loss_sum = 0.0
        train_correct = 0

        for bx, by in iter_batches(x_train, y_train, batch_size=batch_size, shuffle=True, rng=train_rng):
            logits = model.forward(bx)
            loss, d_logits = model.softmax_cross_entropy(logits, by)
            model.backward_and_step(d_logits, lr=lr)

            # 【新增改动：第 2 步】累计全局训练步数
            global_step += 1

            bs = bx.shape[0]
            train_loss_sum += loss * bs
            train_correct += int(np.sum(np.argmax(logits, axis=1) == by))

        train_loss = train_loss_sum / x_train.shape[0]
        train_acc = train_correct / x_train.shape[0]

        val_loss, val_acc = evaluate_numpy_model(model, x_val, y_val, batch_size=256)

        # 【新增改动：第 2 步】双轨保存：
        # 1) 验证集 Loss 改善时立即落盘 best_model.npz（供后续评估与预测）
        improved_mark = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            save_npz_atomic(best_path, build_model_payload(model, stats))
            improved_mark = " * [Saved best_model.npz]"

        # 2) 每轮结束均落盘 last_checkpoint.npz（记录进度与快照状态，便于后续扩展续训）
        save_npz_atomic(
            last_path,
            build_model_payload(
                model,
                stats,
                extra={
                    "epoch": np.array([epoch], dtype=np.int64),
                    "global_step": np.array([global_step], dtype=np.int64),
                    "best_val_loss": np.array([best_val_loss], dtype=np.float64),
                    "best_val_acc": np.array([best_val_acc], dtype=np.float64),
                    "best_epoch": np.array([best_epoch], dtype=np.int64),
                },
            ),
        )

        print(
            f"Epoch [{epoch:2d}/{epochs:2d}] | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2%}{improved_mark}"
        )

    test_loss, test_acc = evaluate_numpy_model(model, x_test, y_test, batch_size=256)
    print("-" * 72)
    print(f"测试集评估（Test Set）-> Loss: {test_loss:.4f} | Acc: {test_acc:.2%}")
    print(
        f"存档完成 -> Best Epoch: {best_epoch} (Val Loss: {best_val_loss:.4f}, Val Acc: {best_val_acc:.2%}) | "
        f"最佳权重: {best_path} | 最近检查点: {last_path}"
    )


if __name__ == "__main__":
    Path("./data").mkdir(parents=True, exist_ok=True)
    train_mnist_numpy(
        data_dir="./data",
        ckpt_dir="./checkpoints_numpy",
        val_size=10_000,
        batch_size=128,
        epochs=10,
        lr=0.1,
        normalize_stats=True,
        seed=42,
    )
