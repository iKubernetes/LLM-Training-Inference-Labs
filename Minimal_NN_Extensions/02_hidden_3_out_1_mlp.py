# 真实规律示例: h1 = ReLU(x1 + x2 - 0.5), h2 = ReLU(x3 - x4), h3 = ReLU(2*x1 - x3 + 0.5)
# 目标 y = 2*h1 + 1*h2 - 1*h3 + 1.0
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

# 隐藏层（3 个神经元，每个接收 4 个输入）
W1 = [[0.2] * 3 for _ in range(4)]  # [4][3]
b1 = [0.0, 0.0, 0.0]

# 输出层（1 个线性神经元，接收 3 个隐藏单元输出）
v = [0.5, 0.5, -0.5]
c = 0.0

lr = 0.01
epochs = 50
global_step = 0

for epoch in range(1, epochs + 1):
    for x1, x2, x3, x4, y in samples:
        global_step += 1
        xs = [x1, x2, x3, x4]

        # 1. 前向：隐藏层(3 单元 + ReLU) -> 输出层(1 线性单元)
        z1 = [sum(xs[i] * W1[i][j] for i in range(4)) + b1[j] for j in range(3)]
        h1 = [z if z > 0.0 else 0.0 for z in z1]
        dh1 = [1.0 if z > 0.0 else 0.0 for z in z1]
        p = sum(h1[j] * v[j] for j in range(3)) + c

        # 2. 反向传播（L = (p - y)^2）
        dL_dp = 2.0 * (p - y)
        grad_v = [dL_dp * h1[j] for j in range(3)]
        grad_c = dL_dp

        dL_dz1 = [dL_dp * v[j] * dh1[j] for j in range(3)]
        grad_W1 = [[dL_dz1[j] * xs[i] for j in range(3)] for i in range(4)]
        grad_b1 = dL_dz1

        # 3. 逐样本更新
        for j in range(3):
            v[j] -= lr * grad_v[j]
            b1[j] -= lr * grad_b1[j]
        c -= lr * grad_c
        for i in range(4):
            for j in range(3):
                W1[i][j] -= lr * grad_W1[i][j]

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
