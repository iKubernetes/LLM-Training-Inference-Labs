import argparse
import csv
import math
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import save_image
from config import OUT, CK, SIZE, CLASSES, LR, BATCH, EPOCHS, SEED
from dataset import loader
from model import CupCNN, DEVICE
from scripts.check_dataset import check


def run_epoch(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    criterion = torch.nn.BCEWithLogitsLoss()
    total = correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            x, y = images.to(DEVICE), labels.float().to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item() * len(y)
            correct += ((logits >= 0) == y.bool()).sum().item()
    n = len(batches.dataset)
    return total/n, correct/n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch-size', type=int, default=BATCH)
    parser.add_argument('--lr', type=float, default=LR)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0:
        parser.error('训练参数必须为正数')
    torch.manual_seed(SEED)
    check(splits=('train', 'val'))
    train, val = [loader(s, args.batch_size) for s in ('train', 'val')]
    OUT.mkdir(exist_ok=True)
    CK.mkdir(exist_ok=True)
    x, y = next(iter(train))
    save_image((x[:16]+1)/2, OUT/'batch.png', nrow=4)
    print('batch.png 标签（逐行）', y[:16].tolist())
    model = CupCNN().to(DEVICE)
    print(DEVICE, '参数量', sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = math.inf
    rows = []
    with (OUT/'training_history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','train_loss','train_acc','val_loss','val_acc'])
        for epoch in range(1, args.epochs+1):
            loss, acc = run_epoch(model, train, opt)
            vl, va = run_epoch(model, val)
            if not math.isfinite(vl):
                raise RuntimeError('验证损失异常，请检查学习率和输入')
            rows.append([epoch, loss, acc, vl, va])
            writer.writerow(rows[-1])
            f.flush()
            print(f'{epoch}/{args.epochs} train {loss:.4f} {acc:.2%} val {vl:.4f} {va:.2%}')
            state = dict(weights=model.state_dict(), size=SIZE, classes=CLASSES,
                         epoch=epoch, val_loss=vl)
            torch.save(state, CK/'last_model.pth')
            if vl < best:
                best = vl
                torch.save(state, CK/'best_model.pth')
    for i, name in enumerate(['loss','accuracy'], 1):
        for j, label in [(i,'train'), (i+2,'val')]:
            plt.plot([r[0] for r in rows], [r[j] for r in rows], 'o-', label=label)
        plt.xlabel('Epoch')
        plt.ylabel(name)
        plt.legend()
        plt.savefig(OUT/f'{name}_curve.png')
        plt.close()


if __name__ == '__main__':
    main()
