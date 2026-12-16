"""Process-local storage settings for the Linux cloud data volume."""

import os
from pathlib import Path


def configure_storage(root):
    if not Path(root).expanduser().is_absolute():
        raise ValueError("cloud storage root must be an absolute path")
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "TMPDIR": "tmp", "TEMP": "tmp", "TMP": "tmp",
        "PIP_CACHE_DIR": "cache/pip", "HF_HOME": "cache/huggingface",
        "HF_HUB_CACHE": "cache/huggingface/hub",
        "HF_DATASETS_CACHE": "cache/huggingface/datasets",
        "HF_XET_CACHE": "cache/huggingface/xet", "TORCH_HOME": "cache/torch",
        "TORCH_EXTENSIONS_DIR": "cache/torch-extensions",
        "TORCHINDUCTOR_CACHE_DIR": "cache/torch-inductor",
        "TRITON_CACHE_DIR": "cache/triton", "CUDA_CACHE_PATH": "cache/cuda",
        "XDG_CACHE_HOME": "cache/xdg", "MPLCONFIGDIR": "cache/matplotlib",
        "PYTHONPYCACHEPREFIX": "cache/pycache", "RAY_TMPDIR": "ray",
        "JUPYTER_CONFIG_DIR": "jupyter/config", "JUPYTER_DATA_DIR": "jupyter/data",
        "JUPYTER_RUNTIME_DIR": "jupyter/runtime", "IPYTHONDIR": "jupyter/ipython",
        "WANDB_DIR": "logs/wandb", "WANDB_CACHE_DIR": "cache/wandb",
    }
    for key, relative in paths.items():
        path = root / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.pop("TRANSFORMERS_CACHE", None)
    os.environ["TC_CLOUD_ROOT"] = str(root)
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUNBUFFERED"] = "1"
    return root
