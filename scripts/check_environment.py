"""Read-only environment check; no models or GPU libraries are downloaded."""

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Python:", sys.version.split()[0])
    print("Executable:", sys.executable)
    print("OS:", platform.platform())
    root = Path(__file__).resolve().parents[1]
    print("Repository:", root)
    print("Free disk (GiB):", round(shutil.disk_usage(root).free / 2**30, 1))
    storage_ok = True
    for name in ("TEMP", "TMP", "PIP_CACHE_DIR", "HF_HOME", "TORCH_HOME",
                 "PYTHONPYCACHEPREFIX", "JUPYTER_DATA_DIR", "RAY_TMPDIR", "WANDB_DIR"):
        value = os.environ.get(name)
        on_d_drive = bool(value) and Path(value).drive.upper() == "D:"
        storage_ok = storage_ok and on_d_drive
        print(f"Storage {name}: {value or 'not configured'}")
    actual_temp = tempfile.gettempdir()
    storage_ok = storage_ok and Path(actual_temp).drive.upper() == "D:"
    print("Python effective temporary directory:", actual_temp)
    print("Project storage on D:", "OK" if storage_ok else "NOT CONFIGURED - run scripts/use_d_drive.ps1 first")
    for package in ("torch", "pydantic", "tensordict", "transformers", "ray", "vllm"):
        try:
            value = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            value = "not installed"
        print(f"{package}: {value}")
    if importlib.util.find_spec("torch") is None:
        print("CPU walkthrough: install PyTorch first.")
        return 1
    import torch

    print("CUDA available:", torch.cuda.is_available())
    print("GPU count:", torch.cuda.device_count())
    print("CPU tensor check:", (torch.tensor([1, 2]) + 1).tolist())
    print("CPU walkthrough requirements: OK (PyTorch only).")
    return 0 if storage_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
