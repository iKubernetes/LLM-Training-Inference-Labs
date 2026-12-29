"""统一数据准备入口，独立于模型和 PyTorch。"""
import argparse
import hashlib
from pathlib import Path
from PIL import Image

SOURCES = ('modelscope', 'hf', 'local')


def inspect(root, full=False):
    classes = None
    signature = hashlib.sha256()
    for split in ('train', 'val', 'test'):
        folder = root/split
        groups = sorted(f.name for f in folder.iterdir() if f.is_dir())
        if len(groups) != 2 or (classes is not None and classes != groups):
            raise ValueError(f'{folder} 必须包含相同的两个类别目录，发现 {groups}')
        classes = groups
        for group in groups:
            files = sorted((folder/group).iterdir())
            if not files:
                raise ValueError(f'空类别 {folder/group}')
            for i, f in enumerate(files):
                if not f.is_file() or f.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp') or not f.stat().st_size:
                    raise ValueError(f'无效文件 {f}')
                signature.update(f'{f.relative_to(root).as_posix()}:{f.stat().st_size}\n'.encode())
                if full or i % max(1, len(files)//10) == 0:
                    with Image.open(f) as im:
                        im.convert('RGB').load()
                if full and len(f.stem) == 64 and (root/'hf_manifest.json').exists():
                    if hashlib.sha256(f.read_bytes()).hexdigest() != f.stem:
                        raise ValueError(f'图片摘要不匹配 {f}')
            print(split, group, len(files))
    return classes, signature.hexdigest()


def prepare(source, data=None, offline=False, full=False):
    if source == 'local' and not data:
        raise ValueError('local 需要 --data 指向数据根目录')
    root = Path(data or ('data/hf' if source == 'hf' else 'data')).expanduser()
    if source == 'hf':
        from prepare_hf import prepare as hf
        classes, signature = hf(root, offline, full, inspect)
    else:
        if source == 'modelscope':
            from prepare_modelscope import prepare as ms
            ms(root, offline, full)
        elif source != 'local':
            raise ValueError(source)
        classes, signature = inspect(root, full)
    return root, classes, signature


def cli(default='modelscope'):
    p = argparse.ArgumentParser()
    p.add_argument('--source', default=default, choices=SOURCES)
    p.add_argument('--data')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--full', action='store_true')
    p.add_argument('--metadata', action='store_true')
    a = p.parse_args()
    if a.metadata and a.source != 'modelscope':
        p.error('--metadata 仅适用于 ModelScope')
    root, classes, signature = prepare(a.source, a.data, a.offline, a.full)
    if a.metadata:
        from prepare_modelscope import fetch, HASH
        for name in HASH:
            if not name.endswith('.zip'):
                fetch(root/name, a.offline)
    print(root, classes, signature)


if __name__ == '__main__':
    cli()
