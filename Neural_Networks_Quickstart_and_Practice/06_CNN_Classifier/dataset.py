from PIL import Image, ImageOps
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from config import DATA, SIZE, BATCH, EXT, CLASSES
from pathlib import Path


def rgb(im):
    return ImageOps.exif_transpose(im).convert('RGB')


def read(path):
    with Image.open(path) as im:
        return rgb(im)


def transform(train=False):
    aug = [T.RandomHorizontalFlip(), T.RandomRotation(8),
           T.ColorJitter(0.15, 0.15)] if train else []
    return T.Compose([T.Resize((SIZE, SIZE)), *aug, T.ToTensor(),
                      T.Normalize([0.5]*3, [0.5]*3)])


def loader(split, batch=BATCH):
    train = split == 'train'
    ds = ImageFolder(DATA / split, transform=transform(train), loader=read,
                     is_valid_file=lambda p: Path(p).suffix.lower() in EXT)
    if ds.classes != CLASSES:
        raise ValueError(f'类别目录应为 {CLASSES}')
    return DataLoader(ds, batch_size=batch, shuffle=train)
