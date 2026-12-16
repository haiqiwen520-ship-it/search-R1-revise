"""Start local retrieval + one vLLM inference model, run one task, stop children.

Run only inside the AutoDL instance. With --shutdown, request instance shutdown
at the end on success or failure. Also set a platform shutdown deadline.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from storage import configure_storage


def await_ready(url, process, seconds=900):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"service exited ({process.returncode}) before {url} was ready; inspect the service log")
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError):
            pass
        time.sleep(1)
    raise TimeoutError(f"service startup timed out: {url}")


def stop_child(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--minutes", type=int, default=30)
    parser.add_argument("--shutdown", action="store_true", help="request AutoDL shutdown in finally, including on failure")
    args = parser.parse_args()
    if platform.system() != "Linux":
        parser.error("run this on the Linux GPU instance, not Windows")
    if not 5 <= args.minutes <= 60:
        parser.error("--minutes must be between 5 and 60")
    root = configure_storage(args.root)
    project = Path(__file__).resolve().parents[2]
    python = root / "envs/baseline/bin/python"
    model = root / "models" / args.model.replace("/", "--")
    if args.shutdown and not Path("/usr/bin/shutdown").exists():
        parser.error("AutoDL shutdown command missing; resolve this before starting paid inference")
    run_dir = root / "output" / ("baseline_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC"))
    run_dir.mkdir(parents=True)
    children, handles = [], []
    exit_code = 1

    def deadline_handler(signum, frame):
        raise TimeoutError("bounded baseline run reached its time limit or received termination")

    signal.signal(signal.SIGALRM, deadline_handler)
    signal.signal(signal.SIGTERM, deadline_handler)
    signal.alarm(args.minutes * 60)
    os.environ["VLLM_USE_V1"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    print("Run directory:", run_dir, flush=True)
    print("Automatic instance shutdown requested:", args.shutdown, flush=True)
    status = {"training_updates": 0, "model": args.model, "requested_shutdown": args.shutdown}

    def launch(command, filename):
        log = (run_dir / filename).open("w", encoding="utf-8")
        handles.append(log)
        process = subprocess.Popen(command, cwd=project, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        children.append(process)
        return process

    try:
        if not python.is_file() or not (model / "config.json").is_file():
            raise RuntimeError("run setup_baseline.py first; inference Python or model is missing")
        for port in (8000, 8001):
            with socket.socket() as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    raise RuntimeError(f"port {port} is occupied; check its owner instead of killing unrelated processes")
        subprocess.run([str(python), str(project / "scripts/cloud/preflight.py"),
                        "--data-root", str(root), "--mode", "infer"], check=True)
        retrieval = launch([str(python), str(project / "scripts/cpu_retrieval_server.py"),
                            "--corpus", str(project / "data/retrieval_demo/corpus.jsonl")], "retrieval.log")
        await_ready("http://127.0.0.1:8000/healthz", retrieval, seconds=30)
        vllm = launch([
            str(python), "-m", "vllm.entrypoints.openai.api_server",
            "--model", str(model), "--served-model-name", "tracecredit-baseline",
            "--host", "127.0.0.1", "--port", "8001", "--dtype", "bfloat16",
            "--tensor-parallel-size", "1", "--max-model-len", "4096",
            "--gpu-memory-utilization", "0.70", "--max-num-seqs", "1",
            "--max-num-batched-tokens", "4096", "--enforce-eager",
        ], "vllm.log")
        await_ready("http://127.0.0.1:8001/health", vllm)
        agent = launch([str(python), str(project / "scripts/cloud/baseline_agent.py"),
                        "--model-path", str(model), "--output", str(run_dir / "trajectory")], "agent.log")
        exit_code = agent.wait(timeout=600)
        status["agent_exit_code"] = exit_code
    except (Exception, KeyboardInterrupt) as error:
        status["error"] = f"{type(error).__name__}: {error}"
        print(status["error"], flush=True)
    finally:
        signal.alarm(0)
        for child in reversed(children):
            try:
                stop_child(child)
            except Exception as error:
                status.setdefault("cleanup_errors", []).append(str(error))
        for handle in handles:
            handle.close()
        status["exit_code"] = exit_code
        (run_dir / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print("Saved logs and trajectory:", run_dir, flush=True)
        if args.shutdown:
            print("Requesting AutoDL shutdown now. Verify stopped state in the console.", flush=True)
            try:
                result = subprocess.run(["/usr/bin/shutdown"], timeout=20, capture_output=True, text=True)
                status["shutdown_command_returncode"] = result.returncode
                status["shutdown_stdout"] = result.stdout.strip()
                status["shutdown_stderr"] = result.stderr.strip()
            except Exception as error:
                status["shutdown_error"] = str(error)
                print("Shutdown request failed: stop the instance in the AutoDL console now.", flush=True)
            (run_dir / "run_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        else:
            print("The instance is still ON: stop it in the AutoDL console when finished.", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
