"""Download a PyPI wheel in validated HTTP ranges into a cloud data directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from urllib.request import Request, urlopen
from urllib.parse import urlsplit


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package')
    p.add_argument('--version')
    p.add_argument('--filename')
    p.add_argument('--manifest', type=Path, help='one file with URL, size, SHA256 and relative output path')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--chunk-mib', type=int, default=8)
    p.add_argument('--mirror', choices=['tuna', 'aliyun', 'official'], default='tuna')
    args = p.parse_args()
    if not args.root.is_absolute() or not 1 <= args.workers <= 8 or args.chunk_mib not in (1, 2, 4, 8):
        p.error('use an absolute verified data root and 1-8 workers')
    if args.manifest:
        item = json.loads(args.manifest.read_text())
        expected, total, url = item['sha256'], item['size'], item['url']
        final = (args.root / item['relative_path']).resolve()
        if not final.is_relative_to(args.root.resolve()):
            p.error('manifest output must remain inside the verified data root')
        args.filename = final.name
        destination = final.parent
    else:
        if not all((args.package, args.version, args.filename)):
            p.error('provide --manifest or --package, --version and --filename')
        with urlopen(f'https://pypi.org/pypi/{args.package}/{args.version}/json', timeout=20) as response:
            metadata = json.load(response)
        item = next(i for i in metadata['urls'] if i['filename'] == args.filename)
        expected, total = item['digests']['sha256'], item['size']
        suffix = urlsplit(item['url']).path
        base = {'tuna': 'https://pypi.tuna.tsinghua.edu.cn',
                'aliyun': 'https://mirrors.aliyun.com/pypi',
                'official': 'https://files.pythonhosted.org'}[args.mirror]
        url = base + suffix
        destination = args.root / 'cache/wheels'
        final = destination / args.filename
    destination.mkdir(parents=True, exist_ok=True)
    if final.exists():
        if digest(final) != expected:
            raise RuntimeError('Existing wheel checksum mismatch; preserved for inspection')
        print('SHA256_OK', final, flush=True)
        return
    partial = destination / (args.filename + '.partial')
    state_path = destination / (args.filename + '.chunks.json')
    chunk = args.chunk_mib * 1024**2
    count = (total + chunk - 1) // chunk
    completed = set()
    if state_path.exists() and partial.exists():
        state = json.loads(state_path.read_text())
        if state['sha256'] != expected or state['size'] != total:
            raise RuntimeError('Saved download metadata differs; refusing to overwrite')
        if state['chunk'] == chunk:
            completed = set(state['completed'])
        elif state['chunk'] > chunk and state['chunk'] % chunk == 0:
            for index in state['completed']:
                start = index * state['chunk']
                end = min(total, start + state['chunk'])
                completed.update(range(start // chunk, (end + chunk - 1) // chunk))
        else:
            raise RuntimeError('Cannot convert saved chunks to the requested size')
        if partial.stat().st_size != total:
            raise RuntimeError('Partial file size changed; refusing to overwrite')
    else:
        if partial.exists():
            raise RuntimeError('Untracked partial file exists; preserved for inspection')
        seeds = []
        for seed in (args.root / 'tmp').glob('pip-unpack-*/' + args.filename):
            size = seed.stat().st_size
            if 0 < size <= total:
                seeds.append((size, seed))
        if seeds:
            size, seed = max(seeds)
            # Copy only complete chunks. The original pip files remain untouched.
            reusable = size // chunk * chunk
            with seed.open('rb') as src, partial.open('wb') as dst:
                remaining = reusable
                while remaining:
                    block = src.read(min(4 * 1024**2, remaining))
                    if not block:
                        raise RuntimeError('Seed file changed while copying')
                    dst.write(block)
                    remaining -= len(block)
                dst.truncate(total)
            completed.update(range(reusable // chunk))
            print(f'Reused {reusable / 1e6:.1f} MB from {seed.parent.name}', flush=True)
        else:
            with partial.open('wb') as dst:
                dst.truncate(total)
    lock = threading.Lock()

    def save_state():
        temporary = state_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps({'sha256': expected, 'size': total,
                                        'chunk': chunk, 'completed': sorted(completed)}))
        os.replace(temporary, state_path)

    save_state()
    started = time.monotonic()
    initial = sum(min(chunk, total - i * chunk) for i in completed)
    fd = os.open(partial, os.O_RDWR)

    def fetch(index):
        start, end = index * chunk, min(total, (index + 1) * chunk) - 1
        error = None
        for attempt in range(3):
            try:
                request = Request(url, headers={'Range': f'bytes={start}-{end}',
                                               'User-Agent': 'TraceCredit-download/1.0'})
                with urlopen(request, timeout=30) as response:
                    wanted = f'bytes {start}-{end}/{total}'
                    if response.status != 206 or response.headers.get('Content-Range') != wanted:
                        raise RuntimeError('Server did not return the requested byte range')
                    offset = start
                    while offset <= end:
                        block = response.read(min(256 * 1024, end - offset + 1))
                        if not block:
                            raise RuntimeError('Incomplete range response')
                        written = 0
                        while written < len(block):
                            amount = os.pwrite(fd, block[written:], offset + written)
                            if amount <= 0:
                                raise OSError('Could not write downloaded range')
                            written += amount
                        offset += len(block)
                with lock:
                    completed.add(index)
                    save_state()
                return index
            except Exception as exc:
                error = exc
                time.sleep(attempt + 1)
        raise RuntimeError(f'Chunk {index} failed after three attempts: {error}')

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch, i) for i in range(count) if i not in completed]
            for future in as_completed(futures):
                future.result()
                with lock:
                    done = sum(min(chunk, total - i * chunk) for i in completed)
                speed = (done - initial) / max(time.monotonic() - started, .01)
                print(f'{done / total:.1%}  {done / 1e6:.1f}/{total / 1e6:.1f} MB  '
                      f'{speed / 1e6:.2f} MB/s', flush=True)
    finally:
        os.close(fd)
    if digest(partial) != expected:
        raise RuntimeError('SHA256 mismatch. Partial file retained; do not install it')
    os.replace(partial, final)
    print('SHA256_OK', final, flush=True)


if __name__ == '__main__':
    main()
