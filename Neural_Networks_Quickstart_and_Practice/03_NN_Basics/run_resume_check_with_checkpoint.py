import gzip
import math
from pathlib import Path
import numpy as np


# ==================== 1. 离线 MNIST 数据读取与组批 ====================
def _read_idx_images(path: Path) -> np.ndarray:
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=16)
    return data.reshape(-1, 784)


def _read_idx_labels(path: Path) -> np.ndarray:
    open_fn = gzip.open if path.suffix == ".gz" else open
    with open_fn(path, "rb") as f:
        labels = np.frombuffer(f.read(), dtype=np.uint8, offset=8)
    return labels.astype(np.int64)


def load_full_mnist_numpy(
    data_dir: str = "./data",
    val_size: int = 10_000,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """按固定边界切分 Train / Val / Test，像素缩放到 [0, 1]，标签为 int64。"""
    raw_dir = Path(data_dir) / "MNIST" / "raw"

    def resolve_file(stem: str) -> Path:
        gz_path = raw_dir / f"{stem}.gz"
        plain_path = raw_dir / stem
        if gz_path.exists():
            return gz_path
        if plain_path.exists():
            return plain_path
        raise FileNotFoundError(f"未在 {raw_dir} 找到 {stem} 或 {stem}.gz")

    x_full = _read_idx_images(resolve_file("train-images-idx3-ubyte")).astype(np.float64) / 255.0
    y_full = _read_idx_labels(resolve_file("train-labels-idx1-ubyte"))
    x_test = _read_idx_images(resolve_file("t10k-images-idx3-ubyte")).astype(np.float64) / 255.0
    y_test = _read_idx_labels(resolve_file("t10k-labels-idx1-ubyte"))

    split_idx = x_full.shape[0] - val_size
    return (x_full[:split_idx], y_full[:split_idx]), (x_full[split_idx:], y_full[split_idx:]), (x_test, y_test)


def iter_batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int = 128,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
):
    n = x.shape[0]
    if shuffle:
        gen = rng if rng is not None else np.random.default_rng()
        indices = gen.permutation(n)
    else:
        indices = np.arange(n)

    for start in range(0, n, batch_size):
        idx = indices[start : start + batch_size]
        yield x[idx], y[idx]


# ==================== 2. 纯 NumPy 模型定义与存档读写 ====================
class PureNumPyMNISTMLP:
    """784 -> 128 -> ReLU -> 64 -> ReLU -> 10（总参数量 109,386）。"""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / 784), size=(784, 128))
        self.b1 = np.zeros((1, 128), dtype=np.float64)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / 128), size=(128, 64))
        self.b2 = np.zeros((1, 64), dtype=np.float64)
        self.W3 = rng.normal(0.0, math.sqrt(2.0 / 64), size=(64, 10))
        self.b3 = np.zeros((1, 10), dtype=np.float64)
        self.cache: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        logits = a2 @ self.W3 + self.b3
        self.cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "logits": logits}
        return logits

    @staticmethod
    def softmax_and_ce(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        batch_size = logits.shape[0]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

        correct_probs = probs[np.arange(batch_size), targets]
        loss = -float(np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0))))

        d_logits = probs.copy()
        d_logits[np.arange(batch_size), targets] -= 1.0
        d_logits /= batch_size
        return loss, probs, d_logits

    def backward_and_step(self, d_logits: np.ndarray, lr: float = 0.02) -> None:
        x, z1, a1, z2, a2 = (
            self.cache["x"],
            self.cache["z1"],
            self.cache["a1"],
            self.cache["z2"],
            self.cache["a2"],
        )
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


def load_npz_into_model(ckpt_path: Path) -> tuple[PureNumPyMNISTMLP, dict[str, np.ndarray]]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到存档文件: {ckpt_path}，请先运行训练脚本生成存档。")

    with np.load(ckpt_path) as data:
        model = PureNumPyMNISTMLP(seed=0)
        model.W1 = data["W1"].astype(np.float64)
        model.b1 = data["b1"].astype(np.float64)
        model.W2 = data["W2"].astype(np.float64)
        model.b2 = data["b2"].astype(np.float64)
        model.W3 = data["W3"].astype(np.float64)
        model.b3 = data["b3"].astype(np.float64)
        meta = {k: data[k].copy() for k in data.files if k not in {"W1", "b1", "W2", "b2", "W3", "b3"}}
    return model, meta


def save_npz_atomic(filepath: Path, arrays: dict[str, np.ndarray]) -> None:
    """先写临时文件再原子替换，降低写盘中断导致存档损坏的风险。"""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    tmp_base = filepath.parent / f".{filepath.stem}.tmp"
    tmp_actual = Path(f"{tmp_base}.npz")
    np.savez(tmp_base, **arrays)
    tmp_actual.replace(filepath)


# ==================== 3. 断点续训与保存 resumed_checkpoint.npz ====================
def run_resume_verification(
    last_ckpt_path: Path = Path("./checkpoints_numpy/last_checkpoint.npz"),
    resumed_ckpt_path: Path = Path("./checkpoints_numpy/resumed_checkpoint.npz"),
    data_dir: str = "./data",
    extra_epochs: int = 2,
    lr: float = 0.02,
    seed: int = 42,
) -> None:
    model, meta = load_npz_into_model(last_ckpt_path)
    mean = float(meta["mean"][0])
    std = float(meta["std"][0])
    start_epoch = int(meta["epoch"][0]) if "epoch" in meta else 0
    global_step = int(meta["global_step"][0]) if "global_step" in meta else 0
    best_val_loss = float(meta["best_val_loss"][0]) if "best_val_loss" in meta else float("inf")
    best_val_acc = float(meta["best_val_acc"][0]) if "best_val_acc" in meta else 0.0
    best_epoch = int(meta["best_epoch"][0]) if "best_epoch" in meta else -1

    w3_before = model.W3.copy()

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_full_mnist_numpy(data_dir=data_dir)
    # 严格复用训练时保存的训练集统计量做归一化
    x_train_norm = (x_train - mean) / std
    x_val_norm = (x_val - mean) / std
    x_test_norm = (x_test - mean) / std

    rng = np.random.default_rng(seed + start_epoch + 10)
    print(
        f"[断点续训验证] 从 Epoch {start_epoch} (Global Step {global_step}) "
        f"恢复 | mean={mean:.4f}, std={std:.4f} | 追加训练 {extra_epochs} 轮 (lr={lr})"
    )

    final_epoch = start_epoch
    for offset in range(1, extra_epochs + 1):
        ep = start_epoch + offset
        final_epoch = ep
        tr_loss_sum = 0.0
        tr_correct = 0

        for bx, by in iter_batches(x_train_norm, y_train, batch_size=128, shuffle=True, rng=rng):
            logits = model.forward(bx)
            b_loss, b_probs, d_logits = model.softmax_and_ce(logits, by)
            model.backward_and_step(d_logits, lr=lr)
            global_step += 1
            tr_loss_sum += b_loss * bx.shape[0]
            tr_correct += int(np.sum(np.argmax(b_probs, axis=1) == by))

        val_loss_sum = 0.0
        val_correct = 0
        for bx, by in iter_batches(x_val_norm, y_val, batch_size=256, shuffle=False):
            logits = model.forward(bx)
            b_loss, b_probs, _ = model.softmax_and_ce(logits, by)
            val_loss_sum += b_loss * bx.shape[0]
            val_correct += int(np.sum(np.argmax(b_probs, axis=1) == by))

        val_loss = val_loss_sum / x_val.shape[0]
        val_acc = val_correct / x_val.shape[0]
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = ep

        print(
            f"  续训 Epoch {ep} (Global Step {global_step}) | "
            f"Train Acc: {tr_correct / x_train.shape[0]:.2%} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2%}"
        )

    test_correct = 0
    for bx, by in iter_batches(x_test_norm, y_test, batch_size=256, shuffle=False):
        preds = np.argmax(model.forward(bx), axis=1)
        test_correct += int(np.sum(preds == by))

    w3_diff = float(np.max(np.abs(model.W3 - w3_before)))
    test_acc = test_correct / x_test.shape[0]
    print(f"[续训后校验] W3 最大参数变化={w3_diff:.2e} | 续训后 Test Acc: {test_acc:.2%}")

    # 显式 .copy() 打包续训后权重、预处理统计量与训练进度，原子保存为 resumed_checkpoint.npz
    resumed_payload = {
        "W1": model.W1.copy(),
        "b1": model.b1.copy(),
        "W2": model.W2.copy(),
        "b2": model.b2.copy(),
        "W3": model.W3.copy(),
        "b3": model.b3.copy(),
        "mean": np.array([mean], dtype=np.float64),
        "std": np.array([std], dtype=np.float64),
        "epoch": np.array([final_epoch], dtype=np.int64),
        "global_step": np.array([global_step], dtype=np.int64),
        "best_val_loss": np.array([best_val_loss], dtype=np.float64),
        "best_val_acc": np.array([best_val_acc], dtype=np.float64),
        "best_epoch": np.array([best_epoch], dtype=np.int64),
    }
    save_npz_atomic(resumed_ckpt_path, resumed_payload)
    print(f"[存档完成] 已保存续训检查点至 {resumed_ckpt_path} (epoch={final_epoch}, global_step={global_step})")


if __name__ == "__main__":
    run_resume_verification(
        last_ckpt_path=Path("./checkpoints_numpy/last_checkpoint.npz"),
        resumed_ckpt_path=Path("./checkpoints_numpy/resumed_checkpoint.npz"),
        data_dir="./data",
        extra_epochs=2,
        lr=0.02,
        seed=42,
    )
