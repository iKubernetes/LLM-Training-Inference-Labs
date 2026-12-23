samples = [(-1.0, 0.0), (0.0, 0.0), (1.0, 0.0), (2.0, 2.0), (3.0, 4.0)]  # 折线目标: max(0, 2x - 2)
w, b = 0.5, 0.0
lr = 0.05
epochs = 50
global_step = 0

for epoch in range(1, epochs + 1):
    for x, y in samples:
        global_step += 1
        z = w * x + b
        p = z if z > 0.0 else 0.0          # ReLU 前向（折弯点在 z = 0）
        dp_dz = 1.0 if z > 0.0 else 0.0    # ReLU 导数门控
        err = p - y
        grad_w = 2.0 * err * dp_dz * x
        grad_b = 2.0 * err * dp_dz

        w -= lr * grad_w
        b -= lr * grad_b

    if epoch in (1, 10, 25, 50):
        print(f"epoch={epoch:2d} | step={global_step:3d} | w={w:.4f} | b={b:.4f}")
