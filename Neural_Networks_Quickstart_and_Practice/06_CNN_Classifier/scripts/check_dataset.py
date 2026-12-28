import hashlib
import sys
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA, CLASSES, EXT


def check(root=DATA, splits=('train', 'val', 'test')):
    seen = {}
    for split in splits:
        folder = root / split
        if sorted(p.name for p in folder.iterdir() if p.is_dir()) != CLASSES:
            raise ValueError(f'{folder} 应只含两个类别目录 {CLASSES}')
        for label in CLASSES:
            files = sorted(p for p in (folder / label).rglob('*')
                           if p.is_file() and p.suffix.lower() in EXT)
            if not files:
                raise ValueError(f'{folder / label} 没有图片')
            print(split, label, len(files))
            for p in files:
                with Image.open(p) as im:
                    im.load()
                key = hashlib.sha256(p.read_bytes()).digest()
                if key in seen:
                    raise ValueError(f'重复文件 {p} 与 {seen[key]}')
                seen[key] = p
    print('检查通过')


if __name__ == '__main__':
    check()
