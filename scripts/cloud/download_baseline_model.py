"""Fetch a pinned Qwen snapshot on the cloud, checking every required file."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

from storage import configure_storage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model', default='Qwen/Qwen3-4B')
    p.add_argument('--revision')
    args = p.parse_args()
    root = configure_storage(args.root)
    folder = root / 'models' / args.model.replace('/', '--')
    provenance_path = folder / 'tracecredit_model_source.json'
    previous = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    revision = args.revision or previous.get('commit') or 'main'
    with urlopen(f'https://hf-mirror.com/api/models/{args.model}/revision/{revision}?blobs=true', timeout=20) as r:
        hf = json.load(r)
    commit = hf['sha']
    with urlopen(f'https://modelscope.cn/api/v1/models/{args.model}/repo/files?Revision=master&Recursive=true', timeout=20) as r:
        ms = {f['Path']: f for f in json.load(r)['Data']['Files']}
    selected = [f for f in hf['siblings'] if f['rfilename'].endswith(('.safetensors', '.json', '.txt', '.model'))]
    folder.mkdir(parents=True, exist_ok=True)
    manifests = root / 'logs/model_manifests'
    manifests.mkdir(parents=True, exist_ok=True)
    logs = root / 'logs/model_downloads'
    logs.mkdir(parents=True, exist_ok=True)
    print(f'Model {args.model}; pinned HF commit {commit}; files {len(selected)}', flush=True)
    print(f'Total required model files: {sum(f["size"] for f in selected) / 1e9:.2f} GB', flush=True)

    def fetch(f):
        name = f['rfilename']
        if Path(name).name != name:
            raise ValueError('Unexpected nested model file')
        target = folder / name
        if 'lfs' in f:
            expected = f['lfs']['sha256']
            if name not in ms or ms[name]['Sha256'] != expected or ms[name]['Size'] != f['size']:
                raise RuntimeError(f'ModelScope file differs from pinned HF snapshot: {name}')
            manifest = {'sha256': expected, 'size': f['size'],
                        'url': f'https://modelscope.cn/models/{args.model}/resolve/{ms[name]["Revision"]}/{name}',
                        'relative_path': target.relative_to(root).as_posix()}
            path = manifests / (name + '.json')
            path.write_text(json.dumps(manifest, indent=2))
            with (logs / (name + '.log')).open('a') as log:
                result = subprocess.run([sys.executable, '-B', '-u',
                                         str(Path(__file__).with_name('fast_wheel_download.py')),
                                         '--root', str(root), '--manifest', str(path), '--workers', '4'],
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Model range download failed: {name}; inspect {logs}')
            return {'file': name, 'size': f['size'], 'sha256': expected,
                    'source': 'modelscope', 'source_revision': ms[name]['Revision']}
        def matches(data):
            header = f'blob {len(data)}\0'.encode()
            return len(data) == f['size'] and hashlib.sha1(header + data).hexdigest() == f['blobId']
        source = 'existing file matched pinned HF Git blob'
        if target.exists():
            if not matches(target.read_bytes()):
                raise RuntimeError(f'Existing model metadata differs: {target}')
        else:
            urls = [f'https://modelscope.cn/models/{args.model}/resolve/master/{name}',
                    f'https://hf-mirror.com/{args.model}/resolve/{commit}/{name}']
            error = None
            for attempt in range(3):
                for url in urls:
                    try:
                        with urlopen(Request(url, headers={'User-Agent': 'TraceCredit-download/1.0'}), timeout=20) as r:
                            data = r.read(f['size'] + 1)
                        if not matches(data):
                            raise RuntimeError(f'Pinned Git blob checksum mismatch: {name}')
                        source = url
                        error = None
                        break
                    except Exception as exc:
                        error = exc
                if error is None:
                    break
            if error is not None:
                raise RuntimeError(f'{name}: {error}')
            temporary = target.with_suffix(target.suffix + '.tmp')
            temporary.write_bytes(data)
            os.replace(temporary, target)
        return {'file': name, 'size': f['size'], 'git_blob': f['blobId'], 'source': source}

    completed, errors = [], []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(fetch, f) for f in selected]):
            try:
                result = future.result()
                completed.append(result)
                print(f'[{len(completed)}/{len(selected)}] CHECKSUM_OK {result["file"]}', flush=True)
            except Exception as error:
                errors.append(str(error))
                print('ERROR', error, flush=True)
    provenance = {'repo': args.model, 'commit': commit, 'files': completed,
                  'weight_source': 'ModelScope Qwen repository; hashes matched pinned HF snapshot',
                  'errors': errors}
    (folder / 'tracecredit_model_source.json').write_text(json.dumps(provenance, indent=2))
    print('MODEL_READY' if not errors else 'MODEL_INCOMPLETE', folder, flush=True)
    return 1 if errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
