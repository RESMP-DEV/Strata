"""Optuna sweep driver for Strata's load-balancing and decode knobs, run on the B550 host.

One trial is one engine start, one measurement, one engine stop.  The trial writes a per-trial
config (the base config with the tuned engine flags), starts the serving lane
(`python -m serve.server --engine strata --config <cfg.json> --host 127.0.0.1 --port <port>`,
cwd = the config's "cwd", interpreter = the config's "python" or the one running this sweep),
waits for `GET /v1/models` to answer 200 with the config's key, runs the B550 hill-climb harness
once against that lane (`--reps 1 --warmup 1 --nonce <study>-<trial> --prompt-repeat 12`), reads
the objective out of the harness's JSON report, and stops the engine (SIGTERM to the process
group).  A trial that never becomes ready, or that produces no report, is pruned.

The search space (nine knobs; the flags that change the serving shape, --layer-split,
--peer-device and --batch, are never touched):

    expert_cache      categorical {auto, 4096, 5120, 6300, 7168}
    vram_reserve_mib  int 512..1152 step 64
    spec              int 2..6
    spec_min_p        float 0.3..0.7
    suffix_draft      int 2..8
    ple_io            categorical {direct, ram}
    prefill           categorical {auto, auto:8192, auto:16384}
    pcie_frac         float 0.08..0.60
    kv_resident       int 0..64

Each suggestion replaces its flag in the base config's "args" when the base config carries that
flag, and is appended when it does not.  --kv-resident counts KV cells per layer (the engine's
own unit, src/program/generate.cpp); the 0..64 range here is deliberately aggressive.

Deploy to the B550 host (run the sweep with the serving venv's python, so serve.server runs under
that venv too):

    scp tools/b550_optuna_sweep.py kearm@B550:/home/kearm/strata-scratch/qwen4-35b/optuna_sweep.py
    ssh kearm@B550
    uv pip install --python /home/kearm/envs/salm-lora/bin/python optuna==5.1.0
    cd /home/kearm/strata-main
    /home/kearm/envs/salm-lora/bin/python /home/kearm/strata-scratch/qwen4-35b/optuna_sweep.py \\
        --trials 16 --gpu 1 --port 18085 \\
        --base-config /home/kearm/strata-scratch/qwen4-35b/server.json \\
        --harness /home/kearm/strata-scratch/qwen4-35b/hillclimb.py \\
        --objective decode_ms_tok --seed 7 --study-name qwen4-35b-b550 \\
        --storage /home/kearm/strata-scratch/qwen4-35b/optuna-strata.sqlite3

The study lives in SQLite, a JSONL log sits beside it (optuna-strata.jsonl: one record per trial
with its knobs, its value and its status), and the per-trial configs, engine logs and harness
reports land in optuna-strata-runs/.  A re-run with the same --storage and --study-name continues
the same study.

Read the best trial afterwards:

    /home/kearm/envs/salm-lora/bin/python -c "import optuna; \\
        s = optuna.load_study(study_name='qwen4-35b-b550', \\
        storage='sqlite:////home/kearm/strata-scratch/qwen4-35b/optuna-strata.sqlite3'); \\
        b = s.best_trial; print(b.number, b.value, b.params)"

Self-test (no GPU, no engine, no network):

    python3 tools/b550_optuna_sweep.py --selftest
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import optuna
except ImportError as exc:  # pragma: no cover - the dependency is named in the docstring
    raise SystemExit(f"optuna 5.1.0 is required: {exc}") from exc

DEFAULT_TRIALS = 16
DEFAULT_GPU = 1
DEFAULT_PORT = 18085
DEFAULT_STORAGE = "./optuna-strata.sqlite3"
DEFAULT_STUDY_NAME = "strata-b550-sweep"
DEFAULT_BASE_CONFIG = "/home/kearm/strata-scratch/qwen4-35b/server.json"
DEFAULT_HARNESS = "/home/kearm/strata-scratch/qwen4-35b/hillclimb.py"
DEFAULT_OBJECTIVE = "decode_ms_tok"
DEFAULT_TIMEOUT_SECS = 900

#: objective -> (the harness report's metric, the direction Optuna optimizes it in).  The decode
#: latency is minimized; the two rates are throughput and are maximized.
OBJECTIVES: dict[str, tuple[str, str]] = {
    "decode_ms_tok": ("ms_per_token_decode", "minimize"),
    "tok_s_total": ("tok_s_total", "maximize"),
    "engine_tok_s": ("engine_predicted_per_second", "maximize"),
}

#: the tuned knob -> the engine flag that carries it.
PARAM_FLAGS: dict[str, str] = {
    "expert_cache": "--expert-cache",
    "vram_reserve_mib": "--vram-reserve-mib",
    "spec": "--spec",
    "spec_min_p": "--spec-min-p",
    "suffix_draft": "--suffix-draft",
    "ple_io": "--ple-io",
    "prefill": "--prefill",
    "pcie_frac": "--pcie-frac",
    "kv_resident": "--kv-resident",
}

#: the search space, one line per knob, for the run log.
SEARCH_SPACE_LINES = (
    "expert_cache      categorical {auto, 4096, 5120, 6300, 7168}",
    "vram_reserve_mib  int 512..1152 step 64",
    "spec              int 2..6",
    "spec_min_p        float 0.3..0.7",
    "suffix_draft      int 2..8",
    "ple_io            categorical {direct, ram}",
    "prefill           categorical {auto, auto:8192, auto:16384}",
    "pcie_frac         float 0.08..0.60",
    "kv_resident       int 0..64",
)


@dataclass
class SweepContext:
    """Everything one sweep needs besides the trial itself."""

    base_config: dict[str, Any]
    base_config_path: Path
    base_args: list[str]
    run_dir: Path
    storage: Path
    jsonl: Path
    port: int
    gpu: int
    timeout_secs: int
    seed: int | None
    python: str
    harness: str
    study_name: str
    objective: str
    metric: str
    direction: str
    cwd: str
    api_key: str
    server_command: Callable[[Path, int], list[str]]
    study: optuna.Study | None = None


def config_api_key(config: dict[str, Any]) -> str:
    """The config's key: the server's own key, which the readiness check and the harness send."""
    key = config.get("api_key")
    if isinstance(key, list):
        key = key[0] if key else None
    if not isinstance(key, str) or not key:
        raise ValueError('the config has no "api_key" string')
    return key


def server_python(base_config: dict[str, Any]) -> str:
    """The interpreter that runs serve.server: the config's "python" when it names one, else the
    interpreter that runs this sweep (the serving venv's python)."""
    for key in ("python", "python_exe", "server_python"):
        value = base_config.get(key)
        if isinstance(value, str) and value:
            return value
    return sys.executable


def trial_gpu(base_config: dict[str, Any], gpu: int) -> Any:
    """The config's "gpu" for one trial: the --gpu card, unless the base config names several
    cards (a layer split), which the sweep never changes: the serving shape stays as it was."""
    base = base_config.get("gpu")
    if isinstance(base, (list, tuple)) and len(base) > 1:
        return list(base)
    if isinstance(base, str) and "," in base:
        return base
    return str(gpu)


def suggest_params(trial: optuna.Trial) -> dict[str, Any]:
    """The nine knobs of one trial."""
    return {
        "expert_cache": trial.suggest_categorical(
            "expert_cache", ["auto", "4096", "5120", "6300", "7168"]
        ),
        "vram_reserve_mib": trial.suggest_int("vram_reserve_mib", 512, 1152, step=64),
        "spec": trial.suggest_int("spec", 2, 6),
        "spec_min_p": trial.suggest_float("spec_min_p", 0.3, 0.7),
        "suffix_draft": trial.suggest_int("suffix_draft", 2, 8),
        "ple_io": trial.suggest_categorical("ple_io", ["direct", "ram"]),
        "prefill": trial.suggest_categorical("prefill", ["auto", "auto:8192", "auto:16384"]),
        "pcie_frac": trial.suggest_float("pcie_frac", 0.08, 0.60),
        "kv_resident": trial.suggest_int("kv_resident", 0, 64),
    }


def format_value(name: str, value: Any) -> str:
    """The value as the engine parses it."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def set_flag(args: list[str], flag: str, value: str) -> list[str]:
    """One engine flag's value in an argument list: the flag's own value is replaced when the
    base config carries the flag ("--flag value" or "--flag=value"), and appended when it does
    not."""
    for index, item in enumerate(args):
        if item == flag:
            if index + 1 < len(args):
                args[index + 1] = value
            else:
                args.append(value)
            return args
        if item.startswith(f"{flag}="):
            args[index] = f"{flag}={value}"
            return args
    args.extend([flag, value])
    return args


def apply_params(base_args: list[str], params: dict[str, Any]) -> list[str]:
    """The base config's "args" with every tuned knob in it."""
    args = list(base_args)
    for name, flag in PARAM_FLAGS.items():
        args = set_flag(args, flag, format_value(name, params[name]))
    return args


def read_flag(args: list[str], flag: str) -> str | None:
    """One engine flag's value out of an argument list."""
    for index, item in enumerate(args):
        if item == flag and index + 1 < len(args):
            return args[index + 1]
        if item.startswith(f"{flag}="):
            return item.split("=", 1)[1]
    return None


def describe_params(params: dict[str, Any]) -> str:
    """The knobs of one trial, one line."""
    return " ".join(f"{name}={params[name]}" for name in sorted(params))


def http_status(url: str, key: str, timeout: float) -> int | None:
    """The status of a GET with the lane's key, or None when the request could not be made."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(response.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (urllib.error.URLError, OSError, TimeoutError):
        return None


def wait_ready(port: int, process: subprocess.Popen, key: str, deadline: float) -> str | None:
    """None when the lane answers, else why it does not."""
    url = f"http://127.0.0.1:{port}/v1/models"
    while True:
        if process.poll() is not None:
            return f"the server exited with code {process.returncode} before it was ready"
        status = http_status(url, key, timeout=5.0)
        if status == 200:
            return None
        if status == 401:
            return "the server answered 401: the api key in the config does not match"
        if time.monotonic() >= deadline:
            return "the server was not ready within the trial's budget"
        time.sleep(2.0)


def stop_engine(process: subprocess.Popen) -> None:
    """SIGTERM the engine's process group, wait, then SIGKILL the group if it does not go."""
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        process.terminate()
    try:
        process.wait(timeout=60)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        process.kill()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        print("the engine did not stop", file=sys.stderr)


def run_harness(
    ctx: SweepContext,
    config_path: Path,
    report_path: Path,
    trial_number: int,
    deadline: float,
) -> tuple[int, str]:
    """The harness once against the lane: one measured rep after one warm-up."""
    command = [
        ctx.python,
        ctx.harness,
        "--port",
        str(ctx.port),
        "--key-file",
        str(config_path),
        "--reps",
        "1",
        "--warmup",
        "1",
        "--nonce",
        f"{ctx.study_name}-{trial_number}",
        "--prompt-repeat",
        "12",
        "--json-out",
        str(report_path),
    ]
    budget = max(1.0, deadline - time.monotonic())
    try:
        finished = subprocess.run(
            command, cwd=ctx.cwd, capture_output=True, text=True, timeout=budget
        )
    except subprocess.TimeoutExpired:
        return 124, f"the harness did not finish within {budget:.0f} s"
    return finished.returncode, (finished.stderr or "")[-400:]


def read_objective(report_path: Path, metric: str) -> tuple[float | None, str]:
    """The objective out of the harness's report, and the reason when there is none."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"the harness report is missing or unreadable: {exc}"
    if not isinstance(report, dict):
        return None, "the harness report is not a JSON object"
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return None, "the harness report has no summary"
    cell = summary.get(metric)
    if not isinstance(cell, dict):
        return None, f"the harness report has no {metric} in its summary"
    median = cell.get("median")
    if not isinstance(median, (int, float)) or isinstance(median, bool):
        return None, f"the harness report has no {metric} median"
    return float(median), ""


def measure(
    ctx: SweepContext,
    config_path: Path,
    report_path: Path,
    trial_number: int,
) -> tuple[float | None, str]:
    """Start the lane, run the harness once against it, and read the objective out of its report.

    The engine is started in its own session (start_new_session), so the whole process group can
    be stopped with one signal at the end of the trial.
    """
    deadline = time.monotonic() + ctx.timeout_secs
    command = ctx.server_command(config_path, ctx.port)
    log_path = ctx.run_dir / f"trial-{trial_number:03d}.server.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=ctx.cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        reason = wait_ready(ctx.port, process, ctx.api_key, deadline)
        if reason:
            return None, reason
        code, detail = run_harness(ctx, config_path, report_path, trial_number, deadline)
        if code != 0:
            return None, f"the harness exited with code {code}: {detail}"
        return read_objective(report_path, ctx.metric)
    finally:
        stop_engine(process)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """One trial's record in the JSONL log beside the study."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def trial_record(
    ctx: SweepContext,
    trial_number: int,
    params: dict[str, Any],
    value: float | None,
    status: str,
    reason: str,
    config_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    """One trial's record: what was suggested, what was measured, and where the evidence is."""
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study": ctx.study_name,
        "trial": trial_number,
        "status": status,
        "objective": ctx.objective,
        "metric": ctx.metric,
        "direction": ctx.direction,
        "value": value,
        "params": params,
        "config": str(config_path),
        "report": str(report_path),
        "reason": reason,
    }


def objective(trial: optuna.Trial, ctx: SweepContext) -> float:
    """One trial: tune, start the lane, measure, stop, and report the objective."""
    params = suggest_params(trial)
    trial.set_user_attr("params", params)
    config = dict(ctx.base_config)
    config["args"] = apply_params(ctx.base_args, params)
    config["gpu"] = trial_gpu(ctx.base_config, ctx.gpu)
    config["log"] = str(ctx.run_dir / f"trial-{trial.number:03d}.engine.log")
    config_path = ctx.run_dir / f"trial-{trial.number:03d}.config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    report_path = ctx.run_dir / f"trial-{trial.number:03d}.report.json"
    value, reason = measure(ctx, config_path, report_path, trial.number)
    status = "complete" if value is not None else "pruned"
    record = trial_record(
        ctx, trial.number, params, value, status, reason, config_path, report_path
    )
    trial.set_user_attr("status", status)
    trial.set_user_attr("value", value)
    trial.set_user_attr("reason", reason)
    if ctx.study is not None:
        ctx.study.set_user_attr(f"trial_{trial.number}", record)
    append_jsonl(ctx.jsonl, record)
    if value is None:
        print(f"trial {trial.number}: pruned ({reason})", flush=True)
        raise optuna.TrialPruned(reason)
    print(f"trial {trial.number}: {ctx.objective}={value} ({describe_params(params)})", flush=True)
    return value


def load_study(name: str, url: str, sampler: Any, pruner: Any) -> optuna.Study:
    """The stored study, continued: optuna.load_study keeps its trials and takes the new sampler."""
    loader = getattr(optuna, "load_study", None)
    if loader is None:
        loader = optuna.study.load_study
    return loader(study_name=name, storage=url, sampler=sampler, pruner=pruner)


def run_sweep(ctx: SweepContext, trials: int) -> optuna.Study:
    """Create or continue the study and run the trials."""
    sampler = optuna.samplers.TPESampler(seed=ctx.seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner()
    url = f"sqlite:///{ctx.storage}"
    if ctx.storage.exists():
        study = load_study(ctx.study_name, url, sampler, pruner)
        if study.direction.name != ctx.direction.upper():
            print(
                f"warning: the stored study optimizes {study.direction.name}, "
                f"not {ctx.direction.upper()}",
                file=sys.stderr,
            )
    else:
        study = optuna.create_study(
            study_name=ctx.study_name,
            storage=url,
            sampler=sampler,
            pruner=pruner,
            direction=ctx.direction,
        )
    ctx.study = study
    study.set_user_attr("objective", ctx.objective)
    study.set_user_attr("metric", ctx.metric)
    study.set_user_attr("direction", ctx.direction)
    study.set_user_attr("base_config", str(ctx.base_config_path))
    study.set_user_attr("harness", ctx.harness)
    study.set_user_attr("port", ctx.port)
    study.set_user_attr("gpu", ctx.gpu)
    study.optimize(lambda trial: objective(trial, ctx), n_trials=trials)
    return study


def make_server_command(python: str) -> Callable[[Path, int], list[str]]:
    """The command that starts one serving lane for a trial's config."""

    def command(config_path: Path, port: int) -> list[str]:
        return [
            python,
            "-m",
            "serve.server",
            "--engine",
            "strata",
            "--config",
            str(config_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]

    return command


def free_port() -> int:
    """A port on 127.0.0.1 that nothing listens on right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """The command line of the sweep."""
    parser = argparse.ArgumentParser(
        prog="b550_optuna_sweep.py",
        description="Sweep Strata's load-balancing and decode knobs on the B550 host "
        "(optuna 5.1.0).",
        epilog="Exit codes: 0 the sweep or the self-test finished, 1 no trial completed, "
        "2 a usage or setup error.",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help=f"the trials to run in this invocation (default {DEFAULT_TRIALS})",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=DEFAULT_GPU,
        help=f"the card the lane runs on (default {DEFAULT_GPU})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"the lane's port on 127.0.0.1 (default {DEFAULT_PORT})",
    )
    parser.add_argument(
        "--storage",
        default=DEFAULT_STORAGE,
        help=f"the SQLite study file (default {DEFAULT_STORAGE})",
    )
    parser.add_argument(
        "--study-name",
        default=DEFAULT_STUDY_NAME,
        help=f"the study's name (default {DEFAULT_STUDY_NAME})",
    )
    parser.add_argument(
        "--base-config",
        default=DEFAULT_BASE_CONFIG,
        help=f"the serving config to tune (default {DEFAULT_BASE_CONFIG})",
    )
    parser.add_argument(
        "--harness",
        default=DEFAULT_HARNESS,
        help=f"the hill-climb harness (default {DEFAULT_HARNESS})",
    )
    parser.add_argument(
        "--objective",
        choices=sorted(OBJECTIVES),
        default=DEFAULT_OBJECTIVE,
        help=f"the metric to optimize (default {DEFAULT_OBJECTIVE}; decode_ms_tok is minimized, "
        "tok_s_total and engine_tok_s are maximized)",
    )
    parser.add_argument(
        "--timeout-secs",
        type=int,
        default=DEFAULT_TIMEOUT_SECS,
        help=f"the budget of one trial (default {DEFAULT_TIMEOUT_SECS})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="the sampler's seed (default: none, so every run samples differently)",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="prove the whole path against a fake engine and a stub harness, and exit",
    )
    return parser.parse_args(argv)


def report_best(study: optuna.Study, ctx: SweepContext) -> int:
    """The best trial of the study, and where its evidence is."""
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print("no trial completed: the study holds no value", file=sys.stderr)
        return 1
    best = study.best_trial
    print(f"best trial {best.number}: {ctx.objective}={best.value}")
    print(f"  knobs: {describe_params(best.params)}")
    print(f"  study: {ctx.study_name} in {ctx.storage}")
    print(f"  log: {ctx.jsonl}")
    print(f"  run dir: {ctx.run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the sweep (or the self-test) and report what it found."""
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    storage = Path(args.storage).expanduser()
    base_path = Path(args.base_config).expanduser()
    harness_path = Path(args.harness).expanduser()
    for path, what in ((base_path, "base config"), (harness_path, "harness")):
        if not path.is_file():
            print(f"error: the {what} {path} does not exist", file=sys.stderr)
            return 2
    try:
        base_config = json.loads(base_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"error: the base config {base_path} is not readable JSON: {exc}", file=sys.stderr)
        return 2
    if not isinstance(base_config, dict):
        print(f"error: the base config {base_path} is not a JSON object", file=sys.stderr)
        return 2
    try:
        api_key = config_api_key(base_config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    base_args = [str(item) for item in base_config.get("args", [])]
    run_dir = storage.parent / f"{storage.stem}-runs"
    jsonl = storage.parent / f"{storage.stem}.jsonl"
    run_dir.mkdir(parents=True, exist_ok=True)
    metric, direction = OBJECTIVES[args.objective]
    python = server_python(base_config)
    ctx = SweepContext(
        base_config=base_config,
        base_config_path=base_path,
        base_args=base_args,
        run_dir=run_dir,
        storage=storage,
        jsonl=jsonl,
        port=args.port,
        gpu=args.gpu,
        timeout_secs=args.timeout_secs,
        seed=args.seed,
        python=python,
        harness=str(harness_path),
        study_name=args.study_name,
        objective=args.objective,
        metric=metric,
        direction=direction,
        cwd=str(base_config.get("cwd") or base_path.parent),
        api_key=api_key,
        server_command=make_server_command(python),
    )
    print(f"study {ctx.study_name} in {storage} ({args.trials} trials, {ctx.objective})")
    for line in SEARCH_SPACE_LINES:
        print(f"  {line}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = run_sweep(ctx, args.trials)
    return report_best(study, ctx)


#: The fake serving lane the self-test runs against: GET /v1/models and a streamed
#: POST /v1/chat/completions, with the config's api_key.
FAKE_ENGINE_SOURCE = '''#!/usr/bin/env python3
"""A fake Strata serving lane: GET /v1/models and a streamed POST /v1/chat/completions."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

MODEL = "qwen4-35b-a3b-strata"


class Handler(BaseHTTPRequestHandler):
    """The two endpoints the sweep's readiness check and the harness use."""

    protocol_version = "HTTP/1.0"

    def log_message(self, *args):
        """Quiet: the sweep's own log file holds the noise."""

    def _authorized(self):
        return self.headers.get("Authorization", "") == f"Bearer {self.server.key}"

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_error(404)
            return
        if not self._authorized():
            self.send_error(401)
            return
        body = json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if not self._authorized():
            self.send_error(401)
            return
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
            {"choices": [{"index": 0, "delta": {"content": "ok"}}]},
            {"choices": [{"index": 0, "delta": {"content": " done"}}]},
            {"usage": {"prompt_tokens": 12, "completion_tokens": 2}},
        ]
        body = "".join(f"data: {json.dumps(chunk)}\\n\\n" for chunk in chunks)
        raw = (body + "data: [DONE]\\n\\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    server.key = config.get("api_key")
    server.serve_forever()


if __name__ == "__main__":
    main()
'''


#: The stub harness: it talks to the lane and writes one report in the hill-climb harness's
#: shape.  The measured value follows the tuned flags, so a trial's knobs really reach the
#: measurement.
STUB_HARNESS_SOURCE = '''#!/usr/bin/env python3
"""A stub of the B550 hill-climb harness: it talks to the lane and writes one report."""
import argparse
import json
import time
import urllib.request
from pathlib import Path


def flag_value(args, flag, default):
    """One engine flag's value out of a config's "args"."""
    for index, item in enumerate(args):
        if item == flag and index + 1 < len(args):
            return args[index + 1]
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return default


def spread(value):
    """One metric's summary cell, as the harness writes it."""
    return {"median": value, "min": value, "max": value, "spread": 0.0, "n": 1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--nonce", default="")
    parser.add_argument("--prompt-repeat", type=int, default=12)
    parser.add_argument("--json-out", required=True)
    args = parser.parse_args()

    config = json.loads(Path(args.key_file).read_text(encoding="utf-8"))
    key = config.get("api_key")
    if isinstance(key, list):
        key = key[0]
    engine_args = config.get("args", [])

    body = json.dumps({"model": "qwen4-35b-a3b-strata",
                       "messages": [{"role": "user", "content": "ping"}],
                       "max_tokens": 8, "stream": True}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    started = time.time()
    with urllib.request.urlopen(request, timeout=30) as response:
        streamed = response.read().decode("utf-8")
    wall_ms = max((time.time() - started) * 1000.0, 0.001)

    cache = flag_value(engine_args, "--expert-cache", "4096")
    cache_n = 4096 if cache == "auto" else int(cache)
    reserve = int(flag_value(engine_args, "--vram-reserve-mib", "512"))
    spec = int(flag_value(engine_args, "--spec", "2"))
    pcie = float(flag_value(engine_args, "--pcie-frac", "0.1"))
    decode_ms = round(20.0 + (cache_n % 128) * 0.25 + (reserve - 512) / 64.0
                      + (spec - 2) * 2.0 + pcie * 10.0, 4)
    tok_s = round(1000.0 / decode_ms, 3)
    record = {"ok": "[DONE]" in streamed, "error_kind": None, "http_status": 200,
              "completion_tokens": 2, "ttft_ms": round(wall_ms / 2.0, 3),
              "wall_ms": round(wall_ms, 3), "ms_per_token_total": round(wall_ms / 2.0, 4),
              "ms_per_token_decode": decode_ms, "tok_s_total": tok_s, "tok_s_decode": tok_s,
              "engine_predicted_per_second": tok_s, "served_model": "qwen4-35b-a3b-strata"}
    report = {"schema": "strata-b550-hillclimb-v1", "label": "", "port": args.port,
              "ok": record["ok"], "error_count": 0 if record["ok"] else 1, "failures": [],
              "nonce": args.nonce, "prompt_repeat": args.prompt_repeat,
              "reps": [{"requests": [record]}], "warmup": [],
              "summary": {"ms_per_token_decode": spread(decode_ms),
                          "tok_s_total": spread(tok_s),
                          "engine_predicted_per_second": spread(tok_s)}}
    Path(args.json_out).write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def require(condition: bool, message: str) -> None:
    """The self-test's assertion: a plain check that survives `python -O`."""
    if not condition:
        raise AssertionError(message)


def selftest() -> int:
    """Prove the whole path against a fake engine and a stub harness: no GPU, no engine, no network.

    Three trials run end to end (config, engine start, readiness, harness, report, engine stop),
    and the study, the JSONL log and the per-trial configs are checked afterwards.
    """
    try:
        port = free_port()
    except OSError as exc:
        print(
            f"error: the self-test needs a loopback TCP port on 127.0.0.1: {exc}",
            file=sys.stderr,
        )
        return 2
    workdir = Path(tempfile.mkdtemp(prefix="strata-optuna-selftest-"))
    try:
        return run_selftest(workdir, port)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def run_selftest(workdir: Path, port: int) -> int:
    """The three trials and the assertions."""
    fake_engine = workdir / "fake_engine.py"
    fake_engine.write_text(FAKE_ENGINE_SOURCE, encoding="utf-8")
    stub_harness = workdir / "stub_harness.py"
    stub_harness.write_text(STUB_HARNESS_SOURCE, encoding="utf-8")
    base_config: dict[str, Any] = {
        "exe": str(workdir / "strata"),
        "cwd": str(workdir),
        "gpu": "1",
        "args": [
            "--expert-cache",
            "auto",
            "--vram-reserve-mib",
            "768",
            "--spec",
            "4",
            "--spec-min-p",
            "0.5",
            "--suffix-draft",
            "4",
            "--ple-io",
            "direct",
            "--prefill",
            "auto",
            "--pcie-frac",
            "0.20",
            "--kv-resident",
            "0",
        ],
        "log": str(workdir / "engine.log"),
        "api_key": "selftest-key",
    }
    base_path = workdir / "base.json"
    base_path.write_text(json.dumps(base_config, indent=2), encoding="utf-8")
    ctx = SweepContext(
        base_config=base_config,
        base_config_path=base_path,
        base_args=[str(item) for item in base_config["args"]],
        run_dir=workdir / "runs",
        storage=workdir / "selftest.sqlite3",
        jsonl=workdir / "selftest.jsonl",
        port=port,
        gpu=DEFAULT_GPU,
        timeout_secs=120,
        seed=7,
        python=sys.executable,
        harness=str(stub_harness),
        study_name="selftest-study",
        objective=DEFAULT_OBJECTIVE,
        metric=OBJECTIVES[DEFAULT_OBJECTIVE][0],
        direction=OBJECTIVES[DEFAULT_OBJECTIVE][1],
        cwd=str(workdir),
        api_key="selftest-key",
        server_command=lambda config_path, lane_port: [
            sys.executable,
            str(fake_engine),
            "--config",
            str(config_path),
            "--port",
            str(lane_port),
        ],
    )
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = run_sweep(ctx, 3)

    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    require(len(completed) == 3, f"expected 3 completed trials, got {len(completed)}")
    require(study.direction.name == "MINIMIZE", f"the study optimizes {study.direction.name}")
    values = [float(trial.value) for trial in completed]
    best = study.best_trial
    require(
        best.value == min(values),
        f"the best trial ({best.value}) is not the smallest value ({min(values)})",
    )
    require(len(set(values)) > 1, "every trial measured the same value: the knobs never arrived")
    for trial in completed:
        require(bool(trial.user_attrs.get("params")), f"trial {trial.number} kept no knobs")
        require(
            trial.user_attrs.get("status") == "complete",
            f"trial {trial.number} has status {trial.user_attrs.get('status')}",
        )
        require(
            f"trial_{trial.number}" in study.user_attrs,
            f"the study kept no record of trial {trial.number}",
        )
        config_path = ctx.run_dir / f"trial-{trial.number:03d}.config.json"
        require(config_path.is_file(), f"the per-trial config {config_path} is missing")
        trial_args = json.loads(config_path.read_text(encoding="utf-8"))["args"]
        for name, flag in PARAM_FLAGS.items():
            want = format_value(name, trial.user_attrs["params"][name])
            got = read_flag(trial_args, flag)
            require(got == want, f"trial {trial.number}: {flag} is {got}, not {want}")
    records = [
        json.loads(line)
        for line in ctx.jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(records) == 3, f"the JSONL log holds {len(records)} records, not 3")
    require(
        all(record["status"] == "complete" for record in records),
        "the JSONL log holds a record that is not complete",
    )
    print(
        f"selftest: 3 trials completed, best trial {best.number} at {best.value}, "
        "the study and the JSONL log hold all 3",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
