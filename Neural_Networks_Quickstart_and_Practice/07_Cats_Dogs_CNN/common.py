from pathlib import Path
import torch
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from models import build



def device_for(value):
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if value == 'auto' else value)


def transform(cfg, training=False):
    size = cfg['size']
    ops = [T.Resize((size, size))]
    if training and cfg['experiment'] != 'minimal':
        ops += [T.RandomHorizontalFlip(), T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(cfg['mean'], cfg['std'])])


def loader(root, split, cfg, batch, workers):
    training = split == 'train'
    ds = ImageFolder(Path(root)/split, transform(cfg, training))
    if ds.classes != cfg['classes']:
        raise ValueError('类别映射与检查点不匹配')
    return DataLoader(ds, batch_size=batch, shuffle=training, num_workers=workers)


def load(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cfg = ck['config']
    model = build(cfg['experiment'])
    model.load_state_dict(ck['state'])
    return model.to(device).eval(), ck


def run_epoch(model, batches, device, optimizer=None, frozen=False):
    training = optimizer is not None
    model.train(training)
    if training and frozen:
        model.eval()  # 保持冻结主干中 BatchNorm 的统计值
        model.fc.train()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss, n = 0., 0
    matrix = torch.zeros(2, 2, dtype=torch.long)
    with torch.set_grad_enabled(training):
        for step, (x, y) in enumerate(batches, 1):
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            if training and step % 50 == 0:
                print(f"  step {step}/{len(batches)} loss {total_loss/n:.4f}", flush=True)
            ids = (2*y + logits.argmax(1)).cpu()
            matrix += torch.bincount(ids, minlength=4).reshape(2, 2)
    return total_loss/n, matrix.trace().item()/n, matrix.tolist()
