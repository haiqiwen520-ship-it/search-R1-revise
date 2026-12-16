"""Read-only progress bars for downloads, model files and environment setup."""

import argparse
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time

MODEL_FILES = {
    'config.json': 726, 'generation_config.json': 239, 'merges.txt': 1671853,
    'model-00001-of-00003.safetensors': 3957900840,
    'model-00002-of-00003.safetensors': 3987450520,
    'model-00003-of-00003.safetensors': 99630640,
    'model.safetensors.index.json': 32819, 'tokenizer.json': 11422654,
    'tokenizer_config.json': 9732, 'vocab.json': 2776833,
}


def read_json(path, fallback):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return fallback


def bar(label, done, total):
    ratio = min(done / total, 1) if total else 0
    blocks = int(ratio * 24)
    graphic = '#' * blocks + '-' * (24 - blocks)
    return f'{label} [{graphic}] {ratio:6.1%}  {done}/{total}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--interval', type=float, default=2)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be at least one second')
    root = args.root
    normalize = lambda text: re.sub(r'[-_.]+', '-', text).lower()
    while True:
        plan = read_json(root / 'logs/install_plan.json', {'install': []})['install']
        download = read_json(root / 'logs/wheel_download_status.json', {})
        folder = root / 'models/Qwen--Qwen3-4B'
        model_done = [name for name, size in MODEL_FILES.items()
                      if (folder / name).is_file() and (folder / name).stat().st_size == size]
        model_stage = read_json(root / 'logs/model_stage.json', {})
        install_stage = read_json(root / 'logs/install_stage.json', {})
        installed = {}
        try:
            for dist in importlib.metadata.distributions(path=[str(root / 'envs/baseline/lib/python3.12/site-packages')]):
                installed[normalize(dist.metadata['Name'])] = dist.version
        except (OSError, ValueError, KeyError, TypeError):
            pass
        installed_count = sum(installed.get(normalize(e['metadata']['name'])) == e['metadata']['version'] for e in plan)
        verified = download.get('verified', 0)
        lines = [datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '',
                 bar('\u4f9d\u8d56\u4e0b\u8f7d', verified, len(plan)),
                 bar('\u6a21\u578b\u6587\u4ef6', len(model_done), len(MODEL_FILES)),
                 bar('\u4f9d\u8d56\u5b89\u88c5', installed_count, len(plan)), '']
        for label, stage in [('\u6a21\u578b\u6821\u9a8c', model_stage), ('\u5b89\u88c5\u68c0\u67e5', install_stage)]:
            state = stage.get('state', 'not_started')
            if state in ('running', 'checking'):
                try:
                    os.kill(stage['pid'], 0)
                except (OSError, KeyError):
                    state = 'process_missing'
            lines.append(label + ' ' + state)
            if stage.get('error'):
                lines.append(stage['error'][:170])
        missing = [name for name in MODEL_FILES if name not in model_done]
        if missing:
            lines.extend(['', '\u5f85\u8865\u6a21\u578b\u6587\u4ef6', *missing])
        for filename in ('model_retry.log', 'offline_install.log'):
            log = root / 'logs' / filename
            if log.exists():
                lines.extend(['', filename])
                lines.extend(line[-160:] for line in log.read_text(errors='replace').splitlines()[-2:])
        if model_stage.get('state') == install_stage.get('state') == 'completed':
            lines.extend(['', '\u51c6\u5907\u68c0\u67e5\u5df2\u901a\u8fc7\uff0c\u53ef\u4ee5\u5207\u6362\u6709\u5361\u6a21\u5f0f\u8fdb\u884c\u771f\u5b9e\u63a8\u7406\u3002'])
        else:
            lines.extend(['', '\u4e0b\u4e00\u73af\u8282\u9700\u8981\u6a21\u578b\u6821\u9a8c\u548c\u5b89\u88c5\u68c0\u67e5\u5747\u663e\u793a completed\u3002'])
        lines.extend(['\u5f53\u524d\u8fdb\u5ea6\u4e0d\u4ee3\u8868\u771f\u5b9e\u6a21\u578b\u5df2\u8fd0\u884c\u3002',
                      'Ctrl+C \u53ea\u9000\u51fa\u89c2\u5bdf\u3002'])
        if sys.stdout.isatty() and not args.once:
            print('\033[2J\033[H', end='')
        print('\n'.join(lines), flush=True)
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('\n\u5df2\u9000\u51fa\u89c2\u5bdf\u3002')
