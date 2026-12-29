"""共享下载器。终端原位刷新，日志按时间采样。"""
import hashlib
from http.client import IncompleteRead
from pathlib import Path
import sys
import tempfile
import time
import urllib.request


def size(n):
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if n < 1024 or unit == 'TiB':
            return f'{n:.1f} {unit}'
        n /= 1024


def transfer(response, output, name):
    raw = response.headers.get('Content-Length', '')
    total = int(raw) if raw.isdigit() and int(raw) > 0 else None
    tty = sys.stdout.isatty()
    start = time.monotonic()
    last = None
    done = width = 0
    digest = hashlib.sha256()
    read = getattr(response, 'read1', response.read)
    try:
        while True:
            block = read(256 * 1024)
            if block:
                output.write(block)
                digest.update(block)
                done += len(block)
            now = time.monotonic()
            if block and (done == total or (last is not None and now-last < (0.4 if tty else 10))):
                continue
            last = now
            rate = done / max(now-start, 0.001)
            line = f'{name}  {size(done)}'
            if total:
                line += f' / {size(total)}  {100*done/total:.1f}%'
            line += f'  {size(rate)}/s'
            if total and rate and done < total and block:
                minutes, seconds = divmod(int((total-done)/rate + .99), 60)
                line += f'  预计剩余 {minutes:02d}:{seconds:02d}'
            if tty:
                print('\r' + line.ljust(width), end='', flush=True)
                width = len(line)
            else:
                print(line, flush=True)
            if not block:
                break
    finally:
        if tty and width:
            print(flush=True)
    if total and done != total:
        raise ValueError(f'{name} 长度不符，收到 {done}，预期 {total}')
    return digest.hexdigest()


def fetch(path, offline, base, expected):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print('校验本地 SHA256', path, flush=True)
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() == expected:
            print('复用', path)
            return
    if offline:
        raise RuntimeError(f'离线模式，缺少有效文件 {path}')
    for attempt in range(1, 4):
        tmp = None
        try:
            print(f'下载 {path.name}（第 {attempt}/3 次）', flush=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                with urllib.request.urlopen(base + path.name, timeout=120) as response:
                    actual = transfer(response, f, path.name)
            if actual != expected:
                raise ValueError(f'{path.name} SHA256 不一致，请核对仓库版本')
            tmp.replace(path)
            print(f'{path.name} 下载完成，SHA256 校验通过', flush=True)
            return
        except (OSError, ValueError, IncompleteRead) as exc:
            print(f'下载失败 {attempt}/3: {exc}', flush=True)
            if attempt == 3:
                raise
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        time.sleep(2)
