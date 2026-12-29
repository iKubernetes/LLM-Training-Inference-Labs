import argparse
import csv
import random
from pathlib import Path

import torch
from common import device_for, loader, run_epoch
from dataset import prepare, SOURCES
from models import build, EXPERIMENTS, RESNETS


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', choices=EXPERIMENTS, default='minimal')
    p.add_argument('--source', choices=SOURCES, default='modelscope')
    p.add_argument('--data')
    p.add_argument('--offline', action='store_true', help='禁止下载数据和预训练权重')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--lr', type=float)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--finetune', action='store_true', help='解冻 ResNet18 全部参数')
    p.add_argument('--run', help='自定义实验目录名')
    a = p.parse_args()
    legacy = a.finetune and a.experiment == 'resnet18'
    if a.finetune and a.experiment not in ('resnet18', 'resnet18-finetune'):
        p.error('--finetune 仅适用于预训练 ResNet18')
    if legacy:
        a.experiment = 'resnet18-finetune'
    resnet = a.experiment in RESNETS
    pretrained = a.experiment in ('resnet18', 'resnet18-finetune')
    frozen = a.experiment == 'resnet18'
    a.finetune = a.experiment == 'resnet18-finetune'
    if a.epochs is None:
        a.epochs = {'resnet18-scratch': 50, 'resnet18': 10,
                    'resnet18-finetune': 20}.get(a.experiment, 30)
    prefix = '' if a.source == 'modelscope' else a.source + '-'
    run = a.run or prefix + ('resnet18-ft' if legacy else a.experiment)
    if not run or Path(run).name != run or run == '..' or a.epochs < 1:
        p.error('请检查 run 和 epochs')
    root, classes, signature = prepare(a.source, a.data, a.offline)
    if pretrained and a.offline:
        from torchvision.models import ResNet18_Weights
        path = Path(torch.hub.get_dir())/'checkpoints'/Path(ResNet18_Weights.DEFAULT.url).name
        if not path.exists():
            p.error(f'缺少缓存的预训练权重 {path}')
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = device_for(a.device)
    cfg = dict(experiment=a.experiment, classes=classes, source=a.source, signature=signature, size=224 if resnet else 128,
               mean=[.485, .456, .406] if resnet else [.5]*3,
               std=[.229, .224, .225] if resnet else [.5]*3)
    train = loader(root, 'train', cfg, a.batch_size, a.workers)
    val = loader(root, 'val', cfg, a.batch_size, a.workers)
    cfg.update(pretrained=pretrained, frozen=frozen)
    model = build(a.experiment, pretrained=pretrained, freeze=frozen).to(device)
    params = [v for v in model.parameters() if v.requires_grad]
    a.lr = a.lr if a.lr is not None else (1e-4 if a.finetune else 1e-3)
    optimizer = torch.optim.Adam(params, lr=a.lr)
    out, ck = Path('outputs')/run, Path('checkpoints')/run
    for directory in (out, ck):
        directory.mkdir(parents=True, exist_ok=True)
    print('实验', a.experiment, '预训练', pretrained, '冻结主干', frozen, '轮数', a.epochs)
    print(device, '可训练参数', sum(v.numel() for v in params), '学习率', a.lr)
    best = (-1., float('-inf'))
    with (out/'history.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','train_loss','train_acc','val_loss','val_acc'])
        for epoch in range(1, a.epochs+1):
            tl, ta, _ = run_epoch(model, train, device, optimizer, frozen)
            vl, va, _ = run_epoch(model, val, device)
            writer.writerow([epoch, tl, ta, vl, va])
            f.flush()
            print(f'{epoch}/{a.epochs} train {tl:.4f} {ta:.2%} | val {vl:.4f} {va:.2%}', flush=True)
            if (va, -vl) > best:
                best = (va, -vl)
                torch.save(dict(state=model.state_dict(), config=cfg, args=vars(a),
                                epoch=epoch, val_acc=va, val_loss=vl), ck/'best.tmp')
                (ck/'best.tmp').replace(ck/'best.pth')
    print('最佳验证准确率', f'{best[0]:.2%}', ck/'best.pth')


if __name__ == '__main__':
    main()
