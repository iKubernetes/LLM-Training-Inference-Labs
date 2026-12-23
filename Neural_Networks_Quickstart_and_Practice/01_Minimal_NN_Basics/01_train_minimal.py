samples = [(1.0, 3.0), (2.0, 5.0), (3.0, 7.0), (4.0, 9.0)]  # 真实规律: y = 2x + 1
w, b = 0.5, 0.0
lr = 0.05
epochs = 20
global_step = 0

for epoch in range(1, epochs + 1):
    for x, y in samples:
        global_step += 1
        p = w * x + b
        err = p - y
        grad_w = 2.0 * err * x
        grad_b = 2.0 * err

        w -= lr * grad_w
        b -= lr * grad_b

    if epoch in (1, 5, 10, 20):
        print(f"epoch={epoch:2d} | step={global_step:2d} | w={w:.4f} | b={b:.4f}")
