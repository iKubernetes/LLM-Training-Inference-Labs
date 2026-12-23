# 真实规律: y = 2*x1 - 1*x2 + 0.5*x3 + 3*x4 + 1.0
samples = [
    (1.0, 0.0, 2.0, 0.0, 1.0 + 2.0 + 0.0 + 1.0 + 0.0),
    (0.0, 1.0, 0.0, 1.0, 1.0 + 0.0 - 1.0 + 0.0 + 3.0),
    (2.0, 1.0, 0.0, 0.5, 1.0 + 4.0 - 1.0 + 0.0 + 1.5),
    (1.0, 2.0, 1.0, 0.0, 1.0 + 2.0 - 2.0 + 0.5 + 0.0),
]

w1, w2, w3, w4, b = 0.5, 0.0, 0.0, 0.5, 0.0
lr = 0.01
epochs = 30
global_step = 0

for epoch in range(1, epochs + 1):
    for x1, x2, x3, x4, y in samples:
        global_step += 1
        p = w1 * x1 + w2 * x2 + w3 * x3 + w4 * x4 + b
        err = p - y

        w1 -= lr * 2.0 * err * x1
        w2 -= lr * 2.0 * err * x2
        w3 -= lr * 2.0 * err * x3
        w4 -= lr * 2.0 * err * x4
        b -= lr * 2.0 * err

    if epoch in (1, 10, 20, 30):
        print(
            f"ep={epoch:2d} step={global_step:3d} | "
            f"w=({w1:.3f}, {w2:.3f}, {w3:.3f}, {w4:.3f}) b={b:.3f}"
        )
