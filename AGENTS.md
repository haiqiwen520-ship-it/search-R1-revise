# Workspace storage preference

The user requires this project's generated files, environments, downloads,
temporary files, model/data/package caches, logs, indexes, and checkpoints to
stay on drive D:. Do not write project artifacts to C:.

Before Python, pip, model downloads, Jupyter, builds, or other project execution
in a new PowerShell process, dot-source `scripts/use_d_drive.ps1`. Settings are
process-local and must be applied again for each new tool shell. Prefer the
existing `.venv-cpu\Scripts\python.exe` for local CPU checks. Keep explicit
output paths within this D-drive workspace. Do not repurpose HOME or CODEX_HOME.

If PowerShell blocks the script under `RemoteSigned`, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force` first in
that terminal. This is process-local and does not require an administrator.

Follow `docs/DEPLOYMENT_zh.md` for staged real deployment. The CPU walkthrough
is supporting material, not evidence that a baseline LLM agent or RL training
has been deployed. Explain commands, observed results, and the next debugging
step in Chinese.

The user now prefers downloading models directly on the cloud GPU machine and
keeping inference and subsequent parameter updates there. See
`docs/CLOUD_PLAN_zh.md`. Do not download model weights on this Windows machine
as an intermediate step. Local project artifacts and result backups stay on D:;
remote artifacts belong on the selected cloud machine's verified data volume.

The user selected AutoDL and explicitly requires shutting down paid compute
whenever it is no longer needed. Explain pricing and stop controls before the
first rental. Use a bounded shutdown deadline when configuring a paid run, and
verify the AutoDL console/API state after stopping. Do not claim that closing
SSH, VS Code, or the model process stops billing. No instance has been created
or paid compute started as of this stage. See `docs/AUTODL_BASELINE_zh.md`.
