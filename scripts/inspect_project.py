"""Inspect actual project entry points and syntax without importing GPU code."""

import ast
import json
import os
from pathlib import Path
import sys


ENTRYPOINTS = {
    "retrieval service": "search_r1/search/retrieval_server.py",
    "linear search interaction": "search_r1/llm_agent/generation.py",
    "tree search interaction": "search_r1/llm_agent/generation_ts.py",
    "branch credit": "search_r1/llm_agent/tree_node.py",
    "plain PPO/GRPO": "verl/trainer/main_ppo.py",
    "tree PPO/GRPO/TraceCredit": "verl/trainer/main_ppo_ts.py",
    "training configuration": "verl/trainer/config/ppo_trainer.yaml",
    "optional SFT": "verl/trainer/fsdp_sft_trainer.py",
    "SFT configuration": "verl/trainer/config/sft_trainer.yaml",
    "answer scoring": "verl/utils/reward_score/qa_em.py",
}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    print("Repository:", root)
    paths = sorted(path for folder in ("search_r1", "verl", "scripts")
                   for path in (root / folder).rglob("*.py"))
    errors = []
    for path in paths:
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            errors.append({"path": path.relative_to(root).as_posix(), "error": str(exc)})
    print(f"Python syntax: {len(paths)} files; {len(errors)} errors")
    for role, relative in ENTRYPOINTS.items():
        print(f"{'FOUND' if (root / relative).is_file() else 'MISSING'}: {role}: {relative}")
    shell_files = sorted(str(p.relative_to(root)) for folder in ("search_r1", "verl", "scripts")
                         for p in (root / folder).rglob("*.sh"))
    print("Shell scripts in source:", shell_files or "none")
    print("This check parses code; it does not import or validate the GPU training stack.")
    print("For baseline inference use the trainer's val_only path after GPU setup;")
    print("main_generation alone generates text and does not provide the search loop.")
    report = {
        "python_file_count": len(paths), "syntax_errors": errors,
        "entrypoints": {role: {"path": relative, "exists": (root / relative).is_file()}
                        for role, relative in ENTRYPOINTS.items()},
        "shell_scripts": shell_files,
    }
    runtime = os.environ.get("TRACE_CREDIT_RUNTIME")
    if runtime:
        report_dir = Path(runtime) / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / "project_inspection.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("Report:", report_path)
    else:
        print("Report not saved: run scripts/use_d_drive.ps1 first to set storage.")
    for error in errors:
        print(error)
    return int(bool(errors) or any(not (root / path).is_file() for path in ENTRYPOINTS.values()))


if __name__ == "__main__":
    raise SystemExit(main())
