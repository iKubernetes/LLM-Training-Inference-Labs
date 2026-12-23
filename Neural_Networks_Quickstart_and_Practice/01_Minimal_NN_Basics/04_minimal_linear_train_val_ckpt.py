# 真实规律: y = 2x + 1（补充样本至 12 条，拆分为 Train: 8 / Val: 2 / Test: 2）
all_samples = [
    (0.5, 2.0), (1.0, 3.0), (1.5, 4.0), (2.0, 5.0),
    (2.5, 6.0), (3.0, 7.0), (3.5, 8.0), (4.0, 9.0),
    (4.5, 10.0), (5.0, 11.0), (5.5, 12.0), (6.0, 13.0),
]
train_data, val_data, test_data = all_samples[:8], all_samples[8:10], all_samples[10:]

def mse(data, w, b):
    return sum((w * x + b - y) ** 2 for x, y in data) / len(data)

w, b = 0.5, 0.0
lr, epochs, global_step = 0.03, 50, 0
best_val_loss, best_ckpt = float("inf"), None
history = []  # 轻量监控记录：[(epoch, step, train_loss, val_loss, w, b), ...]

# 1. 训练 + 验证 + 监控 + 内存/字典级双轨存档
for epoch in range(1, epochs + 1):
    for x, y in train_data:
        global_step += 1
        err = (w * x + b) - y
        w -= lr * 2.0 * err * x
        b -= lr * 2.0 * err

    tr_loss = mse(train_data, w, b)
    va_loss = mse(val_data, w, b)
    history.append((epoch, global_step, tr_loss, va_loss, w, b))  # 监控留痕

    if va_loss < best_val_loss:
        best_val_loss = va_loss
        best_ckpt = {"w": w, "b": b, "epoch": epoch}  # 最佳快照

    if epoch in (1, 10, 20, 30, 40, 50):
        print(f"ep={epoch:2d} step={global_step:3d} | tr={tr_loss:.4f} val={va_loss:.4f} | w={w:.4f} b={b:.4f}")

last_ckpt = {"w": w, "b": b, "epoch": epochs, "step": global_step}  # 最近检查点

# 2. 恢复 best 快照并在独立测试集评估闭环
w_best, b_best = best_ckpt["w"], best_ckpt["b"]
print(f"Best(ep={best_ckpt['epoch']}) -> w={w_best:.4f}, b={b_best:.4f} | Test MSE={mse(test_data, w_best, b_best):.4f}")
