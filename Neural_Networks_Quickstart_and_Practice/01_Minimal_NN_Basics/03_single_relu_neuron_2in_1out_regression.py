samples = [
    (-1.0, -1.0, 0.0),   # 真实规律: w1=2.0, w2=-1.0, b=0.5 -> z=-1.5 -> ReLU(z)=0.0
    (1.0, 1.0, 1.5),     # z = 2.0 - 1.0 + 0.5 = 1.5 -> ReLU(z) = 1.5
    (2.0, 0.0, 4.5),     # z = 4.0 - 0.0 + 0.5 = 4.5 -> ReLU(z) = 4.5
    (0.5, 2.0, -0.5),    # z = 1.0 - 2.0 + 0.5 = -0.5 -> ReLU(z) = 0.0
    (3.0, 1.0, 5.5),     # z = 6.0 - 1.0 + 0.5 = 5.5 -> ReLU(z) = 5.5
]

w1, w2, b = 0.5, -0.2, 0.0
lr = 0.02
epochs = 50
global_step = 0

for epoch in range(1, epochs + 1):
    for x1, x2, y in samples:
        global_step += 1
        z = w1 * x1 + w2 * x2 + b
        p = z if z > 0.0 else 0.0          # ReLU 前向，直接作为回归预测输出（无单独输出层）
        dp_dz = 1.0 if z > 0.0 else 0.0    # ReLU 导数门控
        err = p - y

        w1 -= lr * (2.0 * err * dp_dz * x1)
        w2 -= lr * (2.0 * err * dp_dz * x2)
        b -= lr * (2.0 * err * dp_dz)

    if epoch in (1, 10, 25, 50):
        print(f"epoch={epoch:2d} | step={global_step:3d} | w1={w1:.4f} | w2={w2:.4f} | b={b:.4f}")
