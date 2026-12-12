def target_y(x1, x2, x3, x4):
    h1_a = max(0.0, x1 + x2 - 0.5)
    h1_b = max(0.0, x3 - x4)
    h1_c = max(0.0, 2.0 * x1 - x3 + 0.5)
    h2_a = max(0.0, h1_a + h1_b)
    h2_b = max(0.0, h1_c - 0.5 * h1_b)
    return 1.5 * h2_a + 2.0 * h2_b + 0.5

raw_x = [
    (1.0, 0.5, 2.0, 1.0),
    (0.0, 1.0, 1.0, 2.0),
    (2.0, 0.0, 1.0, 0.0),
    (0.5, 1.5, 2.0, 0.5),
]
samples = [(*xs, target_y(*xs)) for xs in raw_x]

# 第 1 隐藏层: 4 -> 3；第 2 隐藏层: 3 -> 2；输出层: 2 -> 1
W1 = [[0.2] * 3 for _ in range(4)]  # [4][3]
b1 = [0.0, 0.0, 0.0]
W2 = [[0.3] * 2 for _ in range(3)]  # [3][2]
b2 = [0.0, 0.0]
v = [0.5, 0.5]
c = 0.0

batch_size = 2
lr = 0.01
epochs = 60
global_step = 0

def forward_one(xs):
    z1 = [sum(xs[i] * W1[i][j] for i in range(4)) + b1[j] for j in range(3)]
    h1 = [z if z > 0.0 else 0.0 for z in z1]
    dh1 = [1.0 if z > 0.0 else 0.0 for z in z1]

    z2 = [sum(h1[j] * W2[j][k] for j in range(3)) + b2[k] for k in range(2)]
    h2 = [z if z > 0.0 else 0.0 for z in z2]
    dh2 = [1.0 if z > 0.0 else 0.0 for z in z2]

    p = sum(h2[k] * v[k] for k in range(2)) + c
    return p, (xs, z1, h1, dh1, z2, h2, dh2)

for epoch in range(1, epochs + 1):
    for start in range(0, len(samples), batch_size):
        global_step += 1
        batch = samples[start : start + batch_size]
        b_len = len(batch)

        sgW1 = [[0.0] * 3 for _ in range(4)]
        sgb1 = [0.0, 0.0, 0.0]
        sgW2 = [[0.0] * 2 for _ in range(3)]
        sgb2 = [0.0, 0.0]
        sgv = [0.0, 0.0]
        sgc = 0.0

        for x1, x2, x3, x4, y in batch:
            p, cache = forward_one([x1, x2, x3, x4])
            xs, _, h1, dh1, _, h2, dh2 = cache

            dL_dp = 2.0 * (p - y)
            sgc += dL_dp
            for k in range(2):
                sgv[k] += dL_dp * h2[k]

            dL_dz2 = [dL_dp * v[k] * dh2[k] for k in range(2)]
            for k in range(2):
                sgb2[k] += dL_dz2[k]
                for j in range(3):
                    sgW2[j][k] += dL_dz2[k] * h1[j]

            dL_dz1 = [sum(dL_dz2[k] * W2[j][k] for k in range(2)) * dh1[j] for j in range(3)]
            for j in range(3):
                sgb1[j] += dL_dz1[j]
                for i in range(4):
                    sgW1[i][j] += dL_dz1[j] * xs[i]

        c -= lr * (sgc / b_len)
        for k in range(2):
            v[k] -= lr * (sgv[k] / b_len)
            b2[k] -= lr * (sgb2[k] / b_len)
            for j in range(3):
                W2[j][k] -= lr * (sgW2[j][k] / b_len)
        for j in range(3):
            b1[j] -= lr * (sgb1[j] / b_len)
            for i in range(4):
                W1[i][j] -= lr * (sgW1[i][j] / b_len)

    if epoch in (1, 20, 40, 60):
        loss = sum(
            (forward_one([sx1, sx2, sx3, sx4])[0] - sy) ** 2
            for sx1, sx2, sx3, sx4, sy in samples
        ) / len(samples)
        print(f"ep={epoch:2d} step={global_step:3d} | loss={loss:.4f} | c={c:.3f}")
