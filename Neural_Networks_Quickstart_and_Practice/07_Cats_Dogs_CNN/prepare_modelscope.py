"""下载、校验和整理 ModelScope 猫狗数据。"""
import argparse
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from PIL import Image

BASE = 'https://modelscope.cn/datasets/XCsunny/cat_vs_dog_class/resolve/master/'
HASH = json.loads(Path(__file__).with_name('checksums.json').read_text())
COUNTS = {'train': 3000, 'val': 1000, 'test': 1000}
CLASSES = ['cats', 'dogs']


from download import fetch as download

def fetch(path, offline):
    download(path, offline, BASE, HASH[path.name])


def check(folder, full=False):
    groups = sorted(p.name for p in folder.iterdir() if p.is_dir())
    if groups != CLASSES:
        raise ValueError(f'{folder} 应只含 cats 和 dogs 两个类别目录，实际为 {groups}')
    for group in CLASSES:
        files = sorted((folder / group).iterdir())
        if len(files) != COUNTS[folder.name] or any(
            not p.is_file() or p.suffix.lower() not in ('.jpg', '.jpeg') or not p.stat().st_size
            for p in files
        ):
            raise ValueError(f'{folder/group} 应有 {COUNTS[folder.name]} 张非空 JPEG，发现 {len(files)} 项')
        for p in files if full else files[::max(1, len(files)//10)]:
            with Image.open(p) as im:
                im.convert('RGB').load()
        print(folder.name, group, len(files), 'OK')


def prepare(root, offline=False, full=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    for split in COUNTS:
        target = root / split
        if target.exists() and any(target.iterdir()):
            check(target, full)
            continue
        archive = root / (split + '.zip')
        fetch(archive, offline)
        with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(archive) as z:
            out = Path(tmp) / split
            for item in z.infolist():
                p = Path(item.filename)
                if p.suffix.lower() not in ('.jpg', '.jpeg') or p.parent.name not in CLASSES:
                    continue
                dest = out / p.parent.name / p.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(item) as src, dest.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
            check(out, full)
            if target.exists():
                target.rmdir()
            out.rename(target)
    return root


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--metadata', action='store_true')
    args = parser.parse_args()
    prepare(args.data, args.offline, args.full)
    if args.metadata:
        for name in HASH:
            if not name.endswith('.zip'):
                fetch(args.data / name, args.offline)
