"""Create a small upload package with source and example data, excluding local runtimes."""

import hashlib
import json
from pathlib import Path
import sys
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    destination = root / "output" / "cloud_bundle"
    destination.mkdir(parents=True, exist_ok=True)
    files = set()
    for name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "pyproject.toml",
                 "requirements.txt", ".gitignore", "AGENTS.md"):
        files.add(root / name)
    excluded = {"__pycache__", ".git", ".runtime", ".venv-cpu", "output", "checkpoints"}
    for relative in ("search_r1", "verl", "scripts", "docs", "data/retrieval_demo"):
        for path in (root / relative).rglob("*"):
            if path.is_file() and not path.is_symlink() and not (set(path.relative_to(root).parts) & excluded):
                files.add(path)
    paths = sorted(files, key=lambda path: path.relative_to(root).as_posix())
    package = destination / "tracecredit_source.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(package) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("source archive failed its integrity check")
        if any(set(Path(name).parts) & excluded for name in archive.namelist()):
            raise RuntimeError("a local runtime directory entered the source archive")
    manifest = {
        "archive": package.name, "bytes": package.stat().st_size,
        "sha256": hashlib.sha256(package.read_bytes()).hexdigest(),
        "files": [path.relative_to(root).as_posix() for path in paths],
        "contains_model_weights": False,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Cloud source package:", package)
    print("Files:", len(paths), "size MiB:", round(package.stat().st_size / 2**20, 2))
    print("Integrity check: PASS; local environments/caches/outputs excluded.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
