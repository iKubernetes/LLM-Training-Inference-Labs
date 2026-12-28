import random
import shutil
from check_dataset import check
from config import ROOT, DATA, SEED, CLASSES, EXT

if __name__ == '__main__':
    raw = ROOT / 'raw'
    check(raw, ('.',))
    if any(p.is_file() for p in DATA.rglob('*')):
        raise SystemExit('data 已有文件，请先备份并移出，再重新划分。')
    rng = random.Random(SEED)
    plan = []
    for label in CLASSES:
        files = sorted(p for p in (raw / label).rglob('*')
                       if p.is_file() and p.suffix.lower() in EXT)
        if len(files) < 3:
            raise SystemExit('每类至少 3 张图片')
        rng.shuffle(files)
        k = max(1, round(len(files) * 0.1))
        for i, p in enumerate(files):
            split = 'val' if i < k else 'test' if i < 2*k else 'train'
            plan.append((p, DATA / split / p.relative_to(raw)))
    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    check()
