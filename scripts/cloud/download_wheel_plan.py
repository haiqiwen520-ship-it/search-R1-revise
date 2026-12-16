"""Download the resolved binary dependencies with bounded concurrency."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import unquote, urlsplit

from storage import configure_storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error('--workers must be between 1 and 4')
    root = configure_storage(args.root)
    report = json.loads((root / 'logs/install_plan.json').read_text())
    entries = report['install']
    cache = root / 'cache/wheels'
    logs = root / 'logs/wheel_downloads'
    logs.mkdir(parents=True, exist_ok=True)
    downloader = Path(__file__).with_name('fast_wheel_download.py')
    started = time.monotonic()
    print(f'Resolved wheel count: {len(entries)}; concurrent packages: {args.workers}', flush=True)

    def fetch(entry):
        package, version = entry['metadata']['name'], entry['metadata']['version']
        filename = unquote(urlsplit(entry['download_info']['url']).path.rsplit('/', 1)[-1])
        if not filename.endswith('.whl') or Path(filename).name != filename:
            raise ValueError(f'Expected a binary wheel: {filename}')
        expected = entry['download_info']['archive_info']['hashes']['sha256']
        destination = cache / filename
        log_path = logs / (filename + '.log')
        if destination.exists():
            h = hashlib.sha256()
            with destination.open('rb') as f:
                for block in iter(lambda: f.read(4 * 1024**2), b''):
                    h.update(block)
            if h.hexdigest() == expected:
                return package, version, destination.stat().st_size
            raise RuntimeError(f'Existing file hash mismatch: {filename}')
        for mirror in ('tuna', 'aliyun', 'official'):
            with log_path.open('a') as log:
                result = subprocess.run([sys.executable, '-B', '-u', str(downloader),
                                         '--package', package, '--version', version,
                                         '--filename', filename, '--root', str(root),
                                         '--workers', '8', '--chunk-mib', '1', '--mirror', mirror],
                                        stdout=log, stderr=subprocess.STDOUT)
            if result.returncode == 0 and destination.is_file():
                return package, version, destination.stat().st_size
        raise RuntimeError(f'Download failed: {package} {version}; inspect {log_path}')

    completed, total_bytes, failures = 0, 0, []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch, entry): entry for entry in entries}
        for future in as_completed(futures):
            try:
                package, version, size = future.result()
                completed += 1
                total_bytes += size
                print(f'[{completed}/{len(entries)}] SHA256_OK {package}=={version} '
                      f'({size / 1e6:.1f} MB); cached total {total_bytes / 1e9:.2f} GB', flush=True)
            except Exception as error:
                failures.append(str(error))
                print(f'ERROR {error}', flush=True)
    summary = {'verified': completed, 'total': len(entries), 'bytes': total_bytes,
               'seconds': round(time.monotonic() - started, 1), 'failures': failures}
    (root / 'logs/wheel_download_status.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
