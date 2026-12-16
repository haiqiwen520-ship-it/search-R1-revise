"""Run a bounded preparation stage with an observable status file."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from storage import configure_storage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--stage', choices=['model', 'install'], required=True)
    args = p.parse_args()
    root = configure_storage(args.root)
    script_dir = Path(__file__).resolve().parent
    project = script_dir.parents[1]
    status_path = root / 'logs' / (args.stage + '_stage.json')
    state = {'stage': args.stage, 'state': 'running', 'pid': os.getpid(),
             'started_at': datetime.now().isoformat(timespec='seconds')}
    def save():
        temporary = status_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(state, indent=2))
        os.replace(temporary, status_path)
    save()
    started = time.monotonic()
    try:
        if args.stage == 'model':
            subprocess.run([sys.executable, '-B', '-u', str(script_dir / 'download_baseline_model.py'),
                            '--root', str(root)], check=True, timeout=600)
        else:
            plan = json.loads((root / 'logs/install_plan.json').read_text())
            lock = root / 'logs/offline_requirements.txt'
            lock.write_text('\n'.join(
                f'{entry["metadata"]["name"]}=={entry["metadata"]["version"]} --hash=sha256:{entry["download_info"]["archive_info"]["hashes"]["sha256"]}'
                for entry in plan['install']) + '\n')
            python = root / 'envs/baseline/bin/python'
            subprocess.run([str(python), '-m', 'pip', 'install', '--no-index',
                            '--find-links', str(root / 'cache/wheels'), '--require-hashes',
                            '--no-deps', '--no-compile', '-r', str(lock)],
                           check=True, timeout=1800)
            subprocess.run([str(python), '-m', 'pip', 'check'], check=True, timeout=120)
            state['state'] = 'checking'
            save()
            subprocess.run([str(python), '-B', str(script_dir / 'test_baseline_adapter.py')],
                           cwd=project, check=True, timeout=300)
        state['state'] = 'completed'
    except Exception as error:
        state['state'] = 'failed'
        state['error'] = f'{type(error).__name__}: {error}'
        print(state['error'], flush=True)
    finally:
        state['finished_at'] = datetime.now().isoformat(timespec='seconds')
        state['seconds'] = round(time.monotonic() - started, 1)
        save()
        print(json.dumps(state), flush=True)
    return 0 if state['state'] == 'completed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
