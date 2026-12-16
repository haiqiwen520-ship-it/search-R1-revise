"""Read-only Linux cloud checks before installing dependencies or downloading models.

Run on the cloud machine, not on Windows:
python scripts/cloud/preflight.py --data-root /root/autodl-tmp --mode prepare
"""

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def run_command(command):
    if shutil.which(command[0]) is None:
        return {"command": command, "available": False}
    result = subprocess.run(command, capture_output=True, text=True, timeout=20)
    return {"command": command, "available": True, "returncode": result.returncode,
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "infer"), default="prepare")
    args = parser.parse_args()
    if platform.system() != "Linux":
        print("Run this check inside the Linux cloud instance. No local model is downloaded.")
        return 2
    if not args.data_root.is_absolute() or not args.data_root.is_dir():
        parser.error("--data-root must be an existing absolute directory; verify the cloud data-volume mount first")
    root = args.data_root.resolve()
    usage = shutil.disk_usage(root)
    gpu = run_command(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    report = {
        "mode": args.mode, "platform": platform.platform(), "python": sys.version,
        "executable": sys.executable, "data_root": str(root),
        "free_disk_GiB": round(usage.free / 2**30, 1),
        "filesystem": run_command(["df", "-h", str(root)]),
        "memory": run_command(["free", "-h"]), "gpu": gpu,
        "python312_on_path": shutil.which("python3.12"),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("No packages installed; no models downloaded; no settings changed.")
    if args.mode == "infer" and (gpu.get("returncode") != 0 or not gpu.get("stdout")):
        print("Inference check failed: a working NVIDIA GPU is required for the planned vLLM path.")
        return 1
    print("Review this report before choosing the installation commands.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
