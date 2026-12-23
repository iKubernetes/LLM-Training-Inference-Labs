def target_y(x1, x2, x3, x4):
    h1 = max(0.0, x1 + x2 - 0.5)
    h2 = max(0.0, x3 - x4)
    h3 = max(0.0, 2.0 * x1 - x3 + 0.5)
    return 2.0 * h1 + 1.0 * h2 - 1.0 * h3 + 1.0

raw_x = [
    (1.0, 0.5, 2.0, 1.0),
    (0.0, 1.0, 1.0, 2.0),
    (2.0, 0.0, 1.0, 0.0),
    (0.5, 1.5, 2.0, 0.5),
]
samples = [(*xs, target_y(*xs)) for xs in raw_x]

W1 = [[0.2] * 3 for _ in range(4)]  # [4][3]
b1 = [0.0, 0.0, 0.0]
v = [0.5, 0.5, -0.5]
c = 0.0

batch_size = 2  # 固定每批 2 条样本
lr = 0.01
epochs = 50
global_step = 0

for epoch in range(1, epochs + 1):
    for start in range(0, len(samples), batch_size):
        global_step += 1
        batch = samples[start : start + batch_size]
        b_len = len(batch)

        sum_gW1 = [[0.0] * 3 for _ in range(4)]
        sum_gb1 = [0.0, 0.0, 0.0]
        sum_gv = [0.0, 0.0, 0.0]
        sum_gc = 0.0

        for x1, x2, x3, x4, y in batch:
            xs = [x1, x2, x3, x4]
            z1 = [sum(xs[i] * W1[i][j] for i in range(4)) + b1[j] for j in range(3)]
            h1 = [z if z > 0.0 else 0.0 for z in z1]
            dh1 = [1.0 if z > 0.0 else 0.0 for z in z1]
            p = sum(h1[j] * v[j] for j in range(3)) + c

            dL_dp = 2.0 * (p - y)
            sum_gc += dL_dp
            dL_dz1 = [dL_dp * v[j] * dh1[j] for j in range(3)]
            for j in range(3):
                sum_gv[j] += dL_dp * h1[j]
                sum_gb1[j] += dL_dz1[j]
                for i in range(4):
                    sum_gW1[i][j] += dL_dz1[j] * xs[i]

        # 按当前批次样本数求平均后更新
        c -= lr * (sum_gc / b_len)
        for j in range(3):
            v[j] -= lr * (sum_gv[j] / b_len)
            b1[j] -= lr * (sum_gb1[j] / b_len)
            for i in range(4):
                W1[i][j] -= lr * (sum_gW1[i][j] / b_len)

    if epoch in (1, 15, 30, 50):
        loss = sum(
            (
                sum(
                    max(0.0, sum(sx[i] * W1[i][j] for i in range(4)) + b1[j]) * v[j]
                    for j in range(3)
                )
                + c
                - sy
            )
            ** 2
            for sx1, sx2, sx3, sx4, sy in samples
            for sx in [(sx1, sx2, sx3, sx4)]
        ) / len(samples)
        print(f"ep={epoch:2d} step={global_step:3d} | loss={loss:.4f} | c={c:.3f}")
