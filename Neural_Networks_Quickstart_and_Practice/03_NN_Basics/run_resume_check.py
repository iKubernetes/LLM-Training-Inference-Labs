from pathlib import Path
import numpy as np

from analyze_and_resume_numpy import (
    iter_batches,
    load_full_mnist_numpy,
    load_npz_into_model,
)


def run_resume_verification(
    last_ckpt_path: Path = Path("./checkpoints_numpy/last_checkpoint.npz"),
    data_dir: str = "./data",
    extra_epochs: int = 2,
    lr: float = 0.02,
    seed: int = 42,
) -> None:
    if not last_ckpt_path.exists():
        raise FileNotFoundError(f"未找到检查点文件: {last_ckpt_path}，请先运行训练脚本生成存档。")

    model, meta = load_npz_into_model(last_ckpt_path)
    mean = float(meta["mean"][0])
    std = float(meta["std"][0])
    start_epoch = int(meta["epoch"][0]) if "epoch" in meta else 0
    global_step = int(meta["global_step"][0]) if "global_step" in meta else 0

    # 记录续训前的参数快照，用于确认后续步进确实改变了权重
    w3_before = model.W3.copy()

    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_full_mnist_numpy(data_dir=data_dir)
    x_train_norm = (x_train - mean) / std
    x_val_norm = (x_val - mean) / std
    x_test_norm = (x_test - mean) / std

    rng = np.random.default_rng(seed + start_epoch + 10)
    print(
        f"[断点续训验证] 从 Epoch {start_epoch} (Global Step {global_step}) "
        f"恢复 | mean={mean:.4f}, std={std:.4f} | 追加训练 {extra_epochs} 轮 (lr={lr})"
    )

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
            f"  续训 Epoch {ep} (Global Step {global_step}) | "
            f"Train Acc: {tr_correct / x_train.shape[0]:.2%} | "
            f"Val Loss: {val_loss_sum / x_val.shape[0]:.4f}, Val Acc: {val_correct / x_val.shape[0]:.2%}"
        )

    # 续训后测试集顺便看一眼表现，并核对权重确有更新
    test_correct = 0
    for bx, by in iter_batches(x_test_norm, y_test, batch_size=256, shuffle=False):
        preds = np.argmax(model.forward(bx), axis=1)
        test_correct += int(np.sum(preds == by))

    w3_diff = float(np.max(np.abs(model.W3 - w3_before)))
    print(
        f"[续训后校验] W3 最大参数变化={w3_diff:.2e} | "
        f"续训后 Test Acc: {test_correct / x_test.shape[0]:.2%}"
    )


if __name__ == "__main__":
    run_resume_verification(extra_epochs=2, lr=0.02, seed=42)
