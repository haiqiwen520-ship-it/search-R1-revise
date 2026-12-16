"""Linux only: prepare a separate inference environment and download on the cloud."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

from storage import configure_storage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("run this on the cloud Linux instance; local Windows model downloads are disabled")
    if sys.version_info[:2] != (3, 12):
        parser.error("use Python 3.12 for this prepared environment; report the cloud preflight output first")
    root = configure_storage(args.root)
    venv = root / "envs" / "baseline"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    python = venv / "bin" / "python"
    subprocess.run([str(python), "-m", "pip", "install", "-c",
                    str(Path(__file__).with_name("constraints-baseline.txt")), "-r",
                    str(Path(__file__).with_name("requirements-baseline.txt"))], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    if not args.skip_download:
        target = root / "models" / args.model.replace("/", "--")
        # This subprocess uses the just-created cloud environment. No weights
        # are downloaded on the Windows development machine.
        download = """
import json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
repo, revision, target = sys.argv[1:]
commit = HfApi().model_info(repo, revision=revision).sha
snapshot_download(repo_id=repo, revision=commit, local_dir=target, max_workers=1)
Path(target, 'tracecredit_model_source.json').write_text(
    json.dumps({'repo':repo, 'commit':commit}, indent=2), encoding='utf-8')
print('Cloud model directory:', target)
"""
        subprocess.run([str(python), "-c", download, args.model, args.revision, str(target)], check=True)
    print(json.dumps({"python": str(python), "storage": str(root), "model": args.model}, indent=2))
    print("Preparation finished. Close the instance when preparation is no longer needed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
