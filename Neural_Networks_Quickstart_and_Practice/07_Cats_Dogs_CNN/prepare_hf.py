"""独立准备 microsoft/cats_vs_dogs，无需安装 PyTorch。"""
import hashlib
import io
import json
import random
import tempfile
from pathlib import Path
from PIL import Image
from download import fetch

REVISION = 'b5ae3589204019bc2cc97e99e4914a54589333ef'
BASE = f'https://huggingface.co/datasets/microsoft/cats_vs_dogs/resolve/{REVISION}/data/'
HASH = json.loads(Path(__file__).with_name('hf_checksums.json').read_text())
LABELS = ['cats', 'dogs']


def convert(paths, dest, expected=23410):
    import pyarrow.parquet as pq
    counts = {c: [] for c in LABELS}
    seen, skipped = {}, []
    pool = dest / 'pool'
    pool.mkdir()
    n = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=['image','labels']):
            for row in batch.to_pylist():
                n += 1
                if row['labels'] not in (0, 1):
                    raise ValueError(f'无效类别，第 {n} 条')
                group = LABELS[row['labels']]
                blob = row['image']['bytes']
                if not blob:
                    raise ValueError(f'图片数据缺失，第 {n} 条')
                key = hashlib.sha256(blob).hexdigest()
                if key in seen:
                    prior = seen[key]
                    if prior is None or prior[0] != group:
                        if prior is not None:
                            old_group, old_file, old_row = prior
                            counts[old_group].remove(old_file)
                            old_file.unlink()
                            skipped.append([old_row, 'label_conflict'])
                            seen[key] = None
                        skipped.append([n, 'label_conflict'])
                        continue
                    skipped.append([n, 'duplicate'])
                    continue
                try:
                    with Image.open(io.BytesIO(blob)) as im:
                        im.convert('RGB').load()
                        ext = {'JPEG':'.jpg','PNG':'.png'}.get(im.format)
                except (OSError, ValueError, SyntaxError) as exc:
                    skipped.append([n, str(exc)])
                    continue
                if not ext:
                    raise ValueError(f'未知图片格式，第 {n} 条')
                file = pool / (key + ext)
                seen[key] = (group, file, n)
                file.write_bytes(blob)
                counts[group].append(file)
        print(path.name, '累计读取', n, flush=True)
    if n != expected or min(map(len,counts.values())) < 10:
        raise ValueError(f'原始记录数或类别异常：{n}')
    for group, files in counts.items():
        random.Random(42).shuffle(files)
        k = len(files)//10
        for split, parts in [('val', files[:k]), ('test', files[k:2*k]), ('train', files[2*k:])]:
            folder = dest/split/group
            folder.mkdir(parents=True)
            for f in parts:
                f.rename(folder/f.name)
    pool.rmdir()
    return dict(revision=REVISION, seed=42, rows=n, skipped=skipped)


def prepare(root, offline, full, inspect):
    manifest = root/'hf_manifest.json'
    if manifest.exists():
        info = json.loads(manifest.read_text())
        result = inspect(root, full)
        if info['revision'] != REVISION or info['signature'] != result[1]:
            raise ValueError('HF 文件清单不一致，请备份原目录后在新目录重建')
        return result
    if any((root/s).exists() for s in ('train','val','test')):
        raise ValueError('已有划分缺少 HF 清单，请用 --source local 或改用空目录')
    cache = root/'raw'
    cache.mkdir(parents=True, exist_ok=True)
    for filename, digest in HASH.items():
        fetch(cache/filename, offline, BASE, digest)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        info = convert([cache/f for f in HASH], tmp)
        result = inspect(tmp, full)
        info['signature'] = result[1]
        for split in ('train','val','test'):
            (tmp/split).rename(root/split)
        manifest.write_text(json.dumps(info, indent=2))
        print('跳过记录', len(info['skipped']))
    return result


if __name__ == '__main__':
    from dataset import cli
    cli('hf')
