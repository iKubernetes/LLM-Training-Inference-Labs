import gzip
import math
from pathlib import Path
import numpy as np


# ==================== 1. 独立加载离线测试集（不走训练状态） ====================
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


def load_test_set_only(data_dir: str = "./data") -> tuple[np.ndarray, np.ndarray]:
    """仅读取 MNIST 测试集（10,000 张），输入缩放到 [0, 1]，标签为 int64。"""
    raw_dir = Path(data_dir) / "MNIST" / "raw"
    img_path = raw_dir / "t10k-images-idx3-ubyte.gz"
    lbl_path = raw_dir / "t10k-labels-idx1-ubyte.gz"
    if not img_path.exists():
        img_path = raw_dir / "t10k-images-idx3-ubyte"
    if not lbl_path.exists():
        lbl_path = raw_dir / "t10k-labels-idx1-ubyte"

    x_test = _read_idx_images(img_path).astype(np.float64) / 255.0
    y_test = _read_idx_labels(lbl_path)
    return x_test, y_test


# ==================== 2. 匹配网络结构与独立加载器 ====================
class PureNumPyMNISTMLP:
    """与训练脚本结构完全一致的 784 -> 128 -> ReLU -> 64 -> ReLU -> 10 网络。"""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, math.sqrt(2.0 / 784), size=(784, 128))
        self.b1 = np.zeros((1, 128), dtype=np.float64)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / 128), size=(128, 64))
        self.b2 = np.zeros((1, 64), dtype=np.float64)
        self.W3 = rng.normal(0.0, math.sqrt(2.0 / 64), size=(64, 10))
        self.b3 = np.zeros((1, 10), dtype=np.float64)

    def forward(self, x: np.ndarray) -> np.ndarray:
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        logits = a2 @ self.W3 + self.b3
        return logits

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(x), axis=1)


def load_best_model_from_npz(ckpt_path: Path) -> tuple[PureNumPyMNISTMLP, dict[str, float]]:
    """
    校验 .npz 键名、各层参数形状、数值有限性（无 NaN/Inf），
    并恢复权重与训练时保存的预处理统计量（mean, std）。
    """
    if not ckpt_path.exists():
        raise FileNotFoundError(f"未找到最佳模型文件: {ckpt_path}")

    with np.load(ckpt_path) as data:
        required_keys = {"W1", "b1", "W2", "b2", "W3", "b3", "mean", "std"}
        missing = required_keys - set(data.files)
        if missing:
            raise KeyError(f"存档缺少必要字段: {sorted(missing)}")

        model = PureNumPyMNISTMLP(seed=0)
        expected_shapes = {
            "W1": model.W1.shape,
            "b1": model.b1.shape,
            "W2": model.W2.shape,
            "b2": model.b2.shape,
            "W3": model.W3.shape,
            "b3": model.b3.shape,
        }

        for k, exp_shape in expected_shapes.items():
            arr = data[k]
            if arr.shape != exp_shape:
                raise ValueError(f"参数 {k} 形状不匹配: 期望 {exp_shape}, 实际 {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"参数 {k} 包含 NaN 或 Inf")

        model.W1 = data["W1"].astype(np.float64)
        model.b1 = data["b1"].astype(np.float64)
        model.W2 = data["W2"].astype(np.float64)
        model.b2 = data["b2"].astype(np.float64)
        model.W3 = data["W3"].astype(np.float64)
        model.b3 = data["b3"].astype(np.float64)

        stats = {
            "mean": float(data["mean"][0]),
            "std": float(data["std"][0]),
        }

    return model, stats


# ==================== 3. 独立进程验收与推理测试 ====================
def run_verification(
    ckpt_path: str = "./checkpoints_numpy/best_model.npz",
    data_dir: str = "./data",
    probe_size: int = 32,
) -> None:
    ckpt = Path(ckpt_path)
    model, stats = load_best_model_from_npz(ckpt)
    print(f"[1/3 结构与状态校验通过] 已加载 {ckpt} | 恢复统计量 mean={stats['mean']:.4f}, std={stats['std']:.4f}")

    x_test, y_test = load_test_set_only(data_dir=data_dir)
    # 严格复用训练时保存的 mean / std 进行输入预处理
    x_test_norm = (x_test - stats["mean"]) / stats["std"]

    # 固定样本（前 probe_size 条）预测检查
    x_probe = x_test_norm[:probe_size]
    y_probe = y_test[:probe_size]
    probe_logits = model.forward(x_probe)
    probe_preds = np.argmax(probe_logits, axis=1)
    probe_acc = float(np.mean(probe_preds == y_probe))
    print(f"[2/3 固定样本预测校验] 前 {probe_size} 条样本 Acc={probe_acc:.2%} | 前 10 条预测={probe_preds[:10].tolist()} | 真实={y_probe[:10].tolist()}")

    # 全量测试集（10,000 条）分批前向推理评估
    batch_size = 256
    correct = 0
    for start in range(0, x_test_norm.shape[0], batch_size):
        bx = x_test_norm[start : start + batch_size]
        by = y_test[start : start + batch_size]
        correct += int(np.sum(model.predict(bx) == by))

    test_acc = correct / x_test_norm.shape[0]
    print(f"[3/3 独立进程测试集评估] Test Samples={x_test_norm.shape[0]} | Test Acc={test_acc:.2%}")


if __name__ == "__main__":
    run_verification()
