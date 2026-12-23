import numpy as np


def target_y(X):
    # X: (N, 4) -> h1: (N, 3) -> h2: (N, 2) -> y: (N, 1)
    h1_a = np.maximum(0.0, X[:, 0] + X[:, 1] - 0.5)
    h1_b = np.maximum(0.0, X[:, 2] - X[:, 3])
    h1_c = np.maximum(0.0, 2.0 * X[:, 0] - X[:, 2] + 0.5)
    h2_a = np.maximum(0.0, h1_a + h1_b)
    h2_b = np.maximum(0.0, h1_c - 0.5 * h1_b)
    return (1.5 * h2_a + 2.0 * h2_b + 0.5)[:, None]


X = np.array([
    [1.0, 0.5, 2.0, 1.0],
    [0.0, 1.0, 1.0, 2.0],
    [2.0, 0.0, 1.0, 0.0],
    [0.5, 1.5, 2.0, 0.5],
], dtype=np.float64)
Y = target_y(X)

rng = np.random.default_rng(42)
W1 = np.full((4, 3), 0.2, dtype=np.float64)
b1 = np.zeros((1, 3), dtype=np.float64)
W2 = np.full((3, 2), 0.3, dtype=np.float64)
b2 = np.zeros((1, 2), dtype=np.float64)
v = np.array([[0.5], [0.5]], dtype=np.float64)
c = np.zeros((1, 1), dtype=np.float64)

batch_size = 2
lr = 0.01
epochs = 60
global_step = 0


def forward(xb):
    z1 = xb @ W1 + b1          # (B, 3)
    h1 = np.maximum(0.0, z1)
    z2 = h1 @ W2 + b2          # (B, 2)
    h2 = np.maximum(0.0, z2)
    p = h2 @ v + c             # (B, 1)
    return p, (xb, z1, h1, z2, h2)


for epoch in range(1, epochs + 1):
    idx = rng.permutation(len(X))
    Xs, Ys = X[idx], Y[idx]

    for start in range(0, len(Xs), batch_size):
        global_step += 1
        xb = Xs[start : start + batch_size]
        yb = Ys[start : start + batch_size]
        bs = xb.shape[0]

        p, (x_in, z1, h1, z2, h2) = forward(xb)

        # 批平均 MSE 损失 L = mean((p - yb)^2) 对应的反向传播
        dp = (2.0 / bs) * (p - yb)                  # (B, 1)
        gv = h2.T @ dp                              # (2, 1)
        gc = np.sum(dp, axis=0, keepdims=True)      # (1, 1)

        dz2 = (dp @ v.T) * (z2 > 0.0)               # (B, 2)
        gW2 = h1.T @ dz2                            # (3, 2)
        gb2 = np.sum(dz2, axis=0, keepdims=True)    # (1, 2)

        dz1 = (dz2 @ W2.T) * (z1 > 0.0)             # (B, 3)
        gW1 = x_in.T @ dz1                          # (4, 3)
        gb1 = np.sum(dz1, axis=0, keepdims=True)    # (1, 3)

        W1 -= lr * gW1
        b1 -= lr * gb1
        W2 -= lr * gW2
        b2 -= lr * gb2
        v -= lr * gv
        c -= lr * gc

    if epoch in (1, 20, 40, 60):
        loss = float(np.mean((forward(X)[0] - Y) ** 2))
        print(f"ep={epoch:2d} step={global_step:3d} | loss={loss:.4f} | c={c[0, 0]:.3f}")
