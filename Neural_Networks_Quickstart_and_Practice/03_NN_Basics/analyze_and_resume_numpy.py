import gzip
import math
from pathlib import Path
import numpy as np


# ==================== 1. 数据读取与评估辅助 ====================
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
    """读取本地离线 MNIST 数据集（像素缩放到 [0, 1]，按与训练一致的边界划分 Train/Val/Test）。"""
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


# ==================== 2. 纯 NumPy MLP（含前向、Loss、反传与存档加载） ====================
class PureNumPyMNISTMLP:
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

    def backward_and_step(self, d_logits: np.ndarray, lr: float = 0.05) -> None:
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
        raise FileNotFoundError(f"未找到存档文件: {ckpt_path}")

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


# ==================== 3. 第 4 步核心分析：混淆矩阵 + 误分类抽检 ====================
def analyze_best_model(
    best_ckpt_path: Path = Path("./checkpoints_numpy/best_model.npz"),
    last_ckpt_path: Path = Path("./checkpoints_numpy/last_checkpoint.npz"),
    data_dir: str = "./data",
    num_error_samples: int = 8,
) -> None:
    model, best_meta = load_npz_into_model(best_ckpt_path)
    mean = float(best_meta["mean"][0])
    std = float(best_meta["std"][0])

    _, _, (x_test, y_test) = load_full_mnist_numpy(data_dir=data_dir)
    x_test_norm = (x_test - mean) / std

    all_preds = []
    all_probs = []
    loss_sum = 0.0
    for bx, by in iter_batches(x_test_norm, y_test, batch_size=256, shuffle=False):
        logits = model.forward(bx)
        b_loss, b_probs, _ = model.softmax_and_ce(logits, by)
        loss_sum += b_loss * bx.shape[0]
        all_preds.append(np.argmax(b_probs, axis=1))
        all_probs.append(b_probs)

    preds = np.concatenate(all_preds, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    test_loss = loss_sum / y_test.shape[0]
    test_acc = float(np.mean(preds == y_test))

    # 1. 训练结果摘要（结合 last_checkpoint.npz 记录的最佳验证信息）
    print("=" * 76)
    print("[第 4.1 步 · 训练与测试摘要]")
    print(f"测试集评估 -> Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2%} | 误分类总数: {int(np.sum(preds != y_test))}/{y_test.shape[0]}")
    if last_ckpt_path.exists():
        with np.load(last_ckpt_path) as last_data:
            last_ep = int(last_data["epoch"][0]) if "epoch" in last_data.files else -1
            last_step = int(last_data["global_step"][0]) if "global_step" in last_data.files else -1
            best_ep = int(last_data["best_epoch"][0]) if "best_epoch" in last_data.files else -1
            best_vloss = float(last_data["best_val_loss"][0]) if "best_val_loss" in last_data.files else float("nan")
            best_vacc = float(last_data["best_val_acc"][0]) if "best_val_acc" in last_data.files else float("nan")
        print(
            f"存档元信息 -> 已完成 Epoch: {last_ep}, Global Step: {last_step} | "
            f"最佳验证轮次: Epoch {best_ep} (Val Loss={best_vloss:.4f}, Val Acc={best_vacc:.2%})"
        )

    # 2. 10x10 混淆矩阵与 Top 易混数字对（真实 -> 预测）
    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(y_test, preds):
        cm[t, p] += 1

    print("\n[第 4.2 步 · 测试集 10x10 混淆矩阵（行=真实 True，列=预测 Pred）]")
    header = "T\\P " + " ".join(f"{c:4d}" for c in range(10))
    print(header)
    for r in range(10):
        row_str = " ".join(f"{cm[r, c]:4d}" for c in range(10))
        print(f" {r}  {row_str}")

    confused_pairs = []
    for r in range(10):
        for c in range(10):
            if r != c and cm[r, c] > 0:
                confused_pairs.append((int(cm[r, c]), r, c))
    confused_pairs.sort(reverse=True)

    print("\nTop 8 易混淆数字对（真实 -> 预测）:")
    for cnt, r, c in confused_pairs[:8]:
        print(f"  真实 {r} -> 预测 {c} : {cnt} 条")

    # 3. 典型误分类样本抽检
    err_indices = np.where(preds != y_test)[0]
    print(f"\n[第 4.3 步 · 典型误分类样本抽检（展示前 {min(num_error_samples, len(err_indices))} 条）]")
    for idx in err_indices[:num_error_samples]:
        p_vec = probs[idx]
        top2_idx = np.argsort(p_vec)[::-1][:2]
        top2_desc = ", ".join(f"类别{int(k)}({p_vec[k]:.1%})" for k in top2_idx)
        print(f"  样本 #{int(idx):4d} | 真实: {int(y_test[idx])} | 预测: {int(preds[idx])} | Top-2 概率: {top2_desc}")
    print("=" * 76)


# ==================== 4. 第 4.4 步：从 last_checkpoint.npz 恢复并续训演示 ====================
def resume_from_checkpoint_demo(
    last_ckpt_path: Path = Path("./checkpoints_numpy/last_checkpoint.npz"),
    data_dir: str = "./data",
    extra_epochs: int = 2,
    lr: float = 0.02,
    seed: int = 42,
) -> None:
    if not last_ckpt_path.exists():
        print(f"跳过续训演示：未找到 {last_ckpt_path}")
        return

    model, meta = load_npz_into_model(last_ckpt_path)
    mean = float(meta["mean"][0])
    std = float(meta["std"][0])
    start_epoch = int(meta["epoch"][0]) if "epoch" in meta else 0
    global_step = int(meta["global_step"][0]) if "global_step" in meta else 0

    (x_train, y_train), (x_val, y_val), _ = load_full_mnist_numpy(data_dir=data_dir)
    x_train_norm = (x_train - mean) / std
    x_val_norm = (x_val - mean) / std

    rng = np.random.default_rng(seed + start_epoch + 10)
    print(f"\n[第 4.4 步 · 断点续训演示] 从 Epoch {start_epoch} (Step {global_step}) 继续训练 {extra_epochs} 轮 (lr={lr})...")

    for offset in range(1, extra_epochs + 1):
        ep = start_epoch + offset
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

        print(
            f"  续训 Epoch {ep} (Step {global_step}) | "
            f"Train Acc: {tr_correct / x_train.shape[0]:.2%} | "
            f"Val Loss: {val_loss_sum / x_val.shape[0]:.4f}, Val Acc: {val_correct / x_val.shape[0]:.2%}"
        )


if __name__ == "__main__":
    analyze_best_model()
    # 如需实际测试断点续训接续跑几轮，取消下面一行注释即可：
    # resume_from_checkpoint_demo(extra_epochs=2, lr=0.02)
