"""Optuna sweep driver for Strata's load-balancing and decode knobs, run on the B550 host.

One trial is one engine start, one harness run with N measured reps, one engine stop.  The
trial writes a per-trial config (the base config with the tuned engine flags), starts the
serving lane
(`python -m serve.server --engine strata --config <cfg.json> --host 127.0.0.1 --port <port>`,
cwd = the config's "cwd", interpreter = the config's "python" or the one running this sweep),
waits for `GET /v1/models` to answer 200 with the config's key, runs the B550 hill-climb harness
against that lane (`--reps <reps-per-trial> --warmup 2 --nonce <study>-<trial> --prompt-repeat
12`), reads the objective out of the harness's JSON report, and stops the engine (SIGTERM to the
process group).  A trial that never becomes ready, or that produces no report, is pruned.

The sampler is explicit on purpose.  Optuna's TPESampler draws n_startup_trials trials at random
before it fits a model, and the default is 10: a 12-trial sweep on the default never used the
model at all, so the sweep was random search wearing a TPE label.  The sampler here is
TPESampler(n_startup_trials=--startup-trials, multivariate=True, seed=--seed), the banner prints
how many of the trials are model-based, and a sweep with fewer than --startup-trials + 3 trials
is refused (exit 2) because TPE would never leave random sampling.

One rep is one ~10 s measurement, and the run-to-run spread is wider than most knob effects, so
each trial runs the harness with --reps-per-trial reps and the trial's value is the MEDIAN of
those reps: one value per measured rep (the median over that rep's own requests), then the
median across the reps.  The per-rep values ride along in the trial's user_attrs
("rep_values"), so the spread behind every value stays auditable.

Before the sweep the BASE configuration is measured --noise-floor-reps times with the same rep
count, which gives the study's baseline_median and baseline_spread.  A trial counts as an
improvement only when its median beats that floor: a smaller value than
baseline_median - baseline_spread for a minimized objective, a larger one than
baseline_median + baseline_spread for a maximized one.  Every trial is recorded either way and
carries beat_noise in its user_attrs; the final report says how many trials actually beat the
floor.

--objectives takes a comma-separated list.  Two or more of them turn the study into a
multi-objective one (directions come from the objective table), the objective returns a tuple,
and the final report prints the Pareto front.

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
    kv_resident       int 20480..131072 step 20480

Each suggestion replaces its flag in the base config's "args" when the base config carries that
flag, and is appended when it does not.  --kv-resident counts the KV cells of each QSA layer
kept in VRAM (the engine's own unit, src/program/generate.cpp); the rest of K/V stays in pinned
host RAM, which frees VRAM for expert slots.  The range starts at the engine's own minimum
(20480): the previous 0..64 range sat below it, so every point in it meant "no KV streaming at
all" and the knob could not say anything.  Optuna clamps the top of the range to 122880,
because the span is not a multiple of the step, so the knob draws from 20480, 40960, 61440,
81920, 102400 and 122880 cells.

Deploy to the B550 host (run the sweep with the serving venv's python, so serve.server runs under
that venv too):

    scp tools/b550_optuna_sweep.py kearm@B550:/home/kearm/strata-scratch/qwen4-35b/optuna_sweep.py
    ssh kearm@B550
    uv pip install --python /home/kearm/envs/salm-lora/bin/python optuna==5.1.0
    cd /home/kearm/strata-main
    /home/kearm/envs/salm-lora/bin/python /home/kearm/strata-scratch/qwen4-35b/optuna_sweep.py \\
        --trials 16 --startup-trials 5 --reps-per-trial 3 --noise-floor-reps 5 \\
        --gpu 1 --port 18085 \\
        --base-config /home/kearm/strata-scratch/qwen4-35b/server.json \\
        --harness /home/kearm/strata-scratch/qwen4-35b/hillclimb.py \\
        --objective decode_ms_tok --seed 7 --study-name qwen4-35b-b550 \\
        --storage /home/kearm/strata-scratch/qwen4-35b/optuna-strata.sqlite3

Two objectives at once (the Pareto front lands in the final report):

    /home/kearm/envs/salm-lora/bin/python /home/kearm/strata-scratch/qwen4-35b/optuna_sweep.py \\
        --trials 16 --objectives decode_ms_tok,ttft_ms --gpu 1 --port 18085 \\
        --base-config /home/kearm/strata-scratch/qwen4-35b/server.json \\
        --harness /home/kearm/strata-scratch/qwen4-35b/hillclimb.py \\
        --study-name qwen4-35b-b550-mo \\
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

In a multi-objective study s.best_trial raises; the Pareto front is s.best_trials, and the
noise floor is in s.user_attrs["baseline_median"] and s.user_attrs["baseline_spread"].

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
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field, replace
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
DEFAULT_STARTUP_TRIALS = 5
DEFAULT_REPS_PER_TRIAL = 3
DEFAULT_NOISE_FLOOR_REPS = 5

#: the warm-up rounds every harness run gets, before the measured reps.
WARMUP_ROUNDS = 2

#: objective -> (the harness report's metric, the direction Optuna optimizes it in).  The decode
#: latency is minimized; the two rates are throughput and are maximized.
OBJECTIVES: dict[str, tuple[str, str]] = {
    "decode_ms_tok": ("ms_per_token_decode", "minimize"),
    "ttft_ms": ("ttft_ms", "minimize"),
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
    "kv_resident       int 20480..131072 step 20480 (optuna clamps the top to 122880)",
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
    objectives: list[str]
    metrics: list[str]
    directions: list[str]
    startup_trials: int
    reps_per_trial: int
    noise_floor_reps: int
    cwd: str
    api_key: str
    server_command: Callable[[Path, int], list[str]]
    #: the readiness probe; None means the HTTP probe on 127.0.0.1.
    probe: Callable[[str, str, float], int | None] | None = None
    study: optuna.Study | None = None
    sampler: AuditedTPESampler | None = None
    #: objective -> {"median": float, "spread": float, "n": int}, the noise floor.
    baseline: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def primary_objective(self) -> str:
        """The objective the noise floor and the final report talk about first."""
        return self.objectives[0]

    @property
    def primary_metric(self) -> str:
        """The harness metric of the primary objective."""
        return self.metrics[0]

    @property
    def primary_direction(self) -> str:
        """The direction of the primary objective: "minimize" or "maximize"."""
        return self.directions[0]

    @property
    def multi(self) -> bool:
        """True when the study optimizes more than one objective."""
        return len(self.objectives) > 1


class AuditedTPESampler(optuna.samplers.TPESampler):
    """TPESampler that records the phase of every trial it sampled.

    Optuna's TPE draws its first n_startup_trials trials at random and fits its model only
    after that.  The audit counts the finished trials the sampler itself counts, so the sweep's
    own log can show that the model was really used: the previous 12-trial sweep never left the
    startup phase, because the default n_startup_trials is 10.
    """

    def __init__(self, *, n_startup_trials: int = 10, **kwargs: Any) -> None:
        super().__init__(n_startup_trials=n_startup_trials, **kwargs)
        self.startup_trials = n_startup_trials
        #: trial number -> "startup" (random) or "model" (TPE).
        self.phase_by_trial: dict[int, str] = {}

    def sample_relative(
        self,
        study: optuna.Study,
        trial: optuna.trial.FrozenTrial,
        search_space: dict[str, Any],
    ) -> dict[str, Any]:
        """The phase of this trial, recorded before the sampler draws."""
        finished = study.get_trials(
            deepcopy=False,
            states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED),
        )
        self.phase_by_trial[trial.number] = (
            "startup" if len(finished) < self.startup_trials else "model"
        )
        return super().sample_relative(study, trial, search_space)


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
        "kv_resident": trial.suggest_int("kv_resident", 20480, 131072, step=20480),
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


def wait_ready(ctx: SweepContext, process: subprocess.Popen, deadline: float) -> str | None:
    """None when the lane answers, else why it does not."""
    url = f"http://127.0.0.1:{ctx.port}/v1/models"
    probe = ctx.probe or http_status
    while True:
        if process.poll() is not None:
            return f"the server exited with code {process.returncode} before it was ready"
        status = probe(url, ctx.api_key, 5.0)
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
    label: str,
    deadline: float,
) -> tuple[int, str]:
    """The harness against the lane: the trial's measured reps after the warm-up rounds."""
    command = [
        ctx.python,
        ctx.harness,
        "--port",
        str(ctx.port),
        "--key-file",
        str(config_path),
        "--reps",
        str(ctx.reps_per_trial),
        "--warmup",
        str(WARMUP_ROUNDS),
        "--nonce",
        f"{ctx.study_name}-{label}",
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


def read_report(report_path: Path) -> tuple[dict[str, Any] | None, str]:
    """The harness's report, and the reason when there is none."""
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"the harness report is missing or unreadable: {exc}"
    if not isinstance(report, dict):
        return None, "the harness report is not a JSON object"
    return report, ""


def rep_values(report: dict[str, Any], metric: str) -> list[float]:
    """One value per measured rep: the median of that rep's own requests.

    The harness writes one entry per measured rep, each holding that rep's requests.  A rep
    whose requests carry no number for the metric is left out.
    """
    reps = report.get("reps")
    if not isinstance(reps, list):
        return []
    values: list[float] = []
    for rep in reps:
        if not isinstance(rep, dict):
            continue
        requests = rep.get("requests")
        if not isinstance(requests, list):
            continue
        numbers = [
            float(request[metric])
            for request in requests
            if isinstance(request, dict)
            and isinstance(request.get(metric), (int, float))
            and not isinstance(request.get(metric), bool)
        ]
        if numbers:
            values.append(float(statistics.median(numbers)))
    return values


def measured_values(report: dict[str, Any], metric: str) -> list[float]:
    """The values of one metric in one harness run: one per measured rep.

    A report without per-rep entries falls back to the summary cell, which holds the median
    over every request of the run.
    """
    values = rep_values(report, metric)
    if values:
        return values
    summary = report.get("summary")
    if not isinstance(summary, dict):
        return []
    cell = summary.get(metric)
    if not isinstance(cell, dict):
        return []
    median = cell.get("median")
    if not isinstance(median, (int, float)) or isinstance(median, bool):
        return []
    return [float(median)]


def measure(
    ctx: SweepContext,
    config_path: Path,
    report_path: Path,
    label: str,
) -> tuple[dict[str, list[float]], str]:
    """Start the lane, run the harness against it, and read every objective out of its report.

    The engine is started in its own session (start_new_session), so the whole process group can
    be stopped with one signal at the end of the trial.
    """
    deadline = time.monotonic() + ctx.timeout_secs
    command = ctx.server_command(config_path, ctx.port)
    log_path = ctx.run_dir / f"{label}.server.log"
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            command,
            cwd=ctx.cwd,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        reason = wait_ready(ctx, process, deadline)
        if reason:
            return {}, reason
        code, detail = run_harness(ctx, config_path, report_path, label, deadline)
        if code != 0:
            return {}, f"the harness exited with code {code}: {detail}"
        report, reason = read_report(report_path)
        if report is None:
            return {}, reason
        values: dict[str, list[float]] = {}
        for name, metric in zip(ctx.objectives, ctx.metrics, strict=True):
            measured = measured_values(report, metric)
            if not measured:
                return {}, f"the harness report has no usable {metric} value for {name}"
            values[name] = measured
        return values, ""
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
    value: float | tuple[float, ...] | None,
    status: str,
    reason: str,
    config_path: Path,
    report_path: Path,
    rep_values_by_objective: dict[str, list[float]],
    medians: dict[str, float],
    beat_noise: bool | None,
    phase: str,
) -> dict[str, Any]:
    """One trial's record: what was suggested, what was measured, and where the evidence is."""
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study": ctx.study_name,
        "trial": trial_number,
        "status": status,
        "objectives": ctx.objectives,
        "metrics": ctx.metrics,
        "directions": ctx.directions,
        "value": value,
        "medians": medians,
        "rep_values": rep_values_by_objective,
        "reps_per_trial": ctx.reps_per_trial,
        "beat_noise": beat_noise,
        "sampler_phase": phase,
        "params": params,
        "config": str(config_path),
        "report": str(report_path),
        "reason": reason,
    }


def beats_noise(ctx: SweepContext, name: str, value: float) -> bool | None:
    """True when the value beats the noise floor, None when there is no floor for it.

    A minimized objective has to beat baseline_median - baseline_spread, a maximized one
    baseline_median + baseline_spread: a difference inside the spread of the base
    configuration is noise, not an improvement.
    """
    floor = ctx.baseline.get(name)
    if not floor:
        return None
    direction = ctx.directions[ctx.objectives.index(name)]
    if direction == "minimize":
        return value < floor["median"] - floor["spread"]
    return value > floor["median"] + floor["spread"]


def objective(trial: optuna.Trial, ctx: SweepContext) -> float | tuple[float, ...]:
    """One trial: tune, start the lane, measure the reps, stop, and report the objective.

    The trial's value is the median of the reps it measured; a multi-objective study gets one
    value per objective, in the order of ctx.objectives.
    """
    params = suggest_params(trial)
    trial.set_user_attr("params", params)
    phase = ctx.sampler.phase_by_trial.get(trial.number, "unknown") if ctx.sampler else "unknown"
    config = dict(ctx.base_config)
    config["args"] = apply_params(ctx.base_args, params)
    config["gpu"] = trial_gpu(ctx.base_config, ctx.gpu)
    config["log"] = str(ctx.run_dir / f"trial-{trial.number:03d}.engine.log")
    config_path = ctx.run_dir / f"trial-{trial.number:03d}.config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    report_path = ctx.run_dir / f"trial-{trial.number:03d}.report.json"
    measured, reason = measure(ctx, config_path, report_path, f"trial-{trial.number:03d}")
    medians = {name: float(statistics.median(values)) for name, values in measured.items()}
    value: float | tuple[float, ...] | None
    if measured:
        ordered = [medians[name] for name in ctx.objectives]
        value = tuple(ordered) if ctx.multi else ordered[0]
    else:
        value = None
    status = "complete" if value is not None else "pruned"
    primary_median = medians.get(ctx.primary_objective)
    beat = (
        beats_noise(ctx, ctx.primary_objective, primary_median)
        if primary_median is not None
        else None
    )
    beat_by_objective = {
        name: beats_noise(ctx, name, medians[name]) for name in ctx.objectives if name in medians
    }
    record = trial_record(
        ctx,
        trial.number,
        params,
        value,
        status,
        reason,
        config_path,
        report_path,
        measured,
        medians,
        beat,
        phase,
    )
    trial.set_user_attr("status", status)
    trial.set_user_attr("value", value)
    trial.set_user_attr("reason", reason)
    trial.set_user_attr("sampler_phase", phase)
    trial.set_user_attr("rep_values", measured.get(ctx.primary_objective, []))
    trial.set_user_attr("rep_values_by_objective", measured)
    trial.set_user_attr("medians", medians)
    trial.set_user_attr("reps_per_trial", ctx.reps_per_trial)
    trial.set_user_attr("beat_noise", beat)
    trial.set_user_attr("beat_noise_by_objective", beat_by_objective)
    if ctx.study is not None:
        ctx.study.set_user_attr(f"trial_{trial.number}", record)
    append_jsonl(ctx.jsonl, record)
    if value is None:
        print(f"trial {trial.number} [{phase}]: pruned ({reason})", flush=True)
        raise optuna.TrialPruned(reason)
    shown = ", ".join(f"{name}={medians[name]:.4f}" for name in ctx.objectives)
    flag = "beats the noise floor" if beat else "does not beat the noise floor"
    print(
        f"trial {trial.number} [{phase}]: {shown} ({flag}) ({describe_params(params)})",
        flush=True,
    )
    return value


def measure_baseline(ctx: SweepContext, runs: int) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The base configuration measured `runs` times: the noise floor.

    Each run starts the lane with the base config (no tuned knob), runs the harness with the
    trial's rep count, and stops the lane.  The floor is the median and the spread of every
    measured value; the values of every objective come out of the same runs, so one pass
    measures them all.
    """
    collected: dict[str, list[float]] = {name: [] for name in ctx.objectives}
    failures: list[str] = []
    for index in range(runs):
        label = f"baseline-{index:03d}"
        config = dict(ctx.base_config)
        config["args"] = list(ctx.base_args)
        config["gpu"] = trial_gpu(ctx.base_config, ctx.gpu)
        config["log"] = str(ctx.run_dir / f"{label}.engine.log")
        config_path = ctx.run_dir / f"{label}.config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        report_path = ctx.run_dir / f"{label}.report.json"
        values, reason = measure(ctx, config_path, report_path, label)
        if reason:
            failures.append(f"{label}: {reason}")
            continue
        for name, measured in values.items():
            collected[name].extend(measured)
    baseline: dict[str, dict[str, Any]] = {}
    for name, values in collected.items():
        if not values:
            continue
        baseline[name] = {
            "median": float(statistics.median(values)),
            "spread": float(max(values) - min(values)),
            "n": len(values),
        }
    return baseline, failures


def measure_noise_floor(ctx: SweepContext, study: optuna.Study) -> None:
    """Measure the noise floor and record it on the study."""
    if ctx.noise_floor_reps <= 0:
        print("noise floor: disabled (--noise-floor-reps 0)")
        study.set_user_attr("noise_floor_enabled", False)
        study.set_user_attr("baseline_median", None)
        study.set_user_attr("baseline_spread", None)
        study.set_user_attr("baseline_by_objective", {})
        return
    baseline, failures = measure_baseline(ctx, ctx.noise_floor_reps)
    ctx.baseline = baseline
    primary = baseline.get(ctx.primary_objective)
    study.set_user_attr("noise_floor_enabled", True)
    study.set_user_attr("noise_floor_reps", ctx.noise_floor_reps)
    study.set_user_attr("baseline_median", primary["median"] if primary else None)
    study.set_user_attr("baseline_spread", primary["spread"] if primary else None)
    study.set_user_attr("baseline_by_objective", baseline)
    if failures:
        for failure in failures:
            print(f"noise floor: {failure}", file=sys.stderr)
    if not primary:
        print(
            "error: the base configuration produced no usable value, so the noise floor is "
            "unknown",
            file=sys.stderr,
        )
        return
    print(
        f"noise floor: the base configuration, {ctx.noise_floor_reps} run(s), "
        f"{primary['n']} measured value(s)",
    )
    for name in ctx.objectives:
        floor = baseline.get(name)
        if not floor:
            print(f"  {name}: no value")
            continue
        print(
            f"  {name}: median {floor['median']:.4f}, spread {floor['spread']:.4f} "
            f"(n={floor['n']})",
        )
    floor = primary["median"] - primary["spread"]
    print(f"  a trial counts as an improvement only below {floor:.4f} for {ctx.primary_objective}")


def load_study(name: str, url: str, sampler: Any, pruner: Any) -> optuna.Study:
    """The stored study, continued: optuna.load_study keeps its trials and takes the new sampler."""
    loader = getattr(optuna, "load_study", None)
    if loader is None:
        loader = optuna.study.load_study
    return loader(study_name=name, storage=url, sampler=sampler, pruner=pruner)


def run_sweep(ctx: SweepContext, trials: int) -> optuna.Study:
    """Create or continue the study, measure the noise floor, and run the trials."""
    sampler = AuditedTPESampler(
        n_startup_trials=ctx.startup_trials, multivariate=True, seed=ctx.seed
    )
    ctx.sampler = sampler
    # MedianPruner only prunes on intermediate values, which this sweep never reports, so it
    # never prunes a trial (in a multi-objective study it could not compare directions anyway).
    pruner = optuna.pruners.MedianPruner()
    url = f"sqlite:///{ctx.storage}"
    if ctx.storage.exists():
        study = load_study(ctx.study_name, url, sampler, pruner)
        stored = [direction.name.lower() for direction in study.directions]
        wanted = [direction.lower() for direction in ctx.directions]
        if stored != wanted:
            print(
                f"warning: the stored study optimizes {stored}, not {wanted}",
                file=sys.stderr,
            )
    else:
        study = optuna.create_study(
            study_name=ctx.study_name,
            storage=url,
            sampler=sampler,
            pruner=pruner,
            directions=ctx.directions,
        )
    ctx.study = study
    study.set_user_attr("objectives", ctx.objectives)
    study.set_user_attr("metrics", ctx.metrics)
    study.set_user_attr("directions", ctx.directions)
    study.set_user_attr("base_config", str(ctx.base_config_path))
    study.set_user_attr("harness", ctx.harness)
    study.set_user_attr("port", ctx.port)
    study.set_user_attr("gpu", ctx.gpu)
    study.set_user_attr("startup_trials", ctx.startup_trials)
    study.set_user_attr("reps_per_trial", ctx.reps_per_trial)
    study.set_user_attr("noise_floor_reps", ctx.noise_floor_reps)
    measure_noise_floor(ctx, study)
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
        "--objectives",
        default="",
        help="a comma-separated list of objectives to optimize together (default: none, so "
        "--objective decides); two or more make the study multi-objective and the final report "
        "prints the Pareto front",
    )
    parser.add_argument(
        "--startup-trials",
        type=int,
        default=DEFAULT_STARTUP_TRIALS,
        help=f"the trials TPESampler draws at random before it fits its model "
        f"(default {DEFAULT_STARTUP_TRIALS})",
    )
    parser.add_argument(
        "--reps-per-trial",
        type=int,
        default=DEFAULT_REPS_PER_TRIAL,
        help=f"the measured reps each trial runs; the trial's value is their median "
        f"(default {DEFAULT_REPS_PER_TRIAL})",
    )
    parser.add_argument(
        "--noise-floor-reps",
        type=int,
        default=DEFAULT_NOISE_FLOOR_REPS,
        help=f"the runs of the base configuration that measure the noise floor before the sweep; "
        f"0 disables it (default {DEFAULT_NOISE_FLOOR_REPS})",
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


def parse_objectives(spec: str, single: str) -> tuple[list[str], list[str], list[str]]:
    """The objectives of the sweep, with their metrics and their directions.

    --objectives wins over --objective: an empty --objectives means the single objective of
    --objective.
    """
    names = [name.strip() for name in spec.split(",") if name.strip()]
    if not names:
        names = [single]
    unknown = [name for name in names if name not in OBJECTIVES]
    if unknown:
        raise ValueError(
            f"unknown objective(s) {', '.join(unknown)}; the known ones are "
            f"{', '.join(sorted(OBJECTIVES))}"
        )
    if len(set(names)) != len(names):
        raise ValueError("the same objective was named twice")
    metrics = [OBJECTIVES[name][0] for name in names]
    directions = [OBJECTIVES[name][1] for name in names]
    return names, metrics, directions


def print_banner(ctx: SweepContext, trials: int) -> None:
    """What this sweep is about to do, before it spends an engine start on it."""
    model_based = trials - ctx.startup_trials
    print(f"study {ctx.study_name} in {ctx.storage}")
    print(f"  trials: {trials}")
    print(f"  startup trials (drawn at random): {ctx.startup_trials}")
    print(f"  model-based trials (drawn by the TPE model): {model_based}")
    print(
        f"  sampler: TPESampler(n_startup_trials={ctx.startup_trials}, multivariate=True, "
        f"seed={ctx.seed})",
    )
    print(
        f"  reps per trial: {ctx.reps_per_trial} measured ({WARMUP_ROUNDS} warm-up); "
        "the trial's value is their median",
    )
    print(f"  objectives: {', '.join(ctx.objectives)} ({', '.join(ctx.directions)})")
    if ctx.noise_floor_reps > 0:
        print(f"  noise floor: {ctx.noise_floor_reps} run(s) of the base configuration")
    else:
        print("  noise floor: disabled")


def report_best(study: optuna.Study, ctx: SweepContext) -> int:
    """The best trial (or the Pareto front), the noise floor, and where the evidence is."""
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        print("no trial completed: the study holds no value", file=sys.stderr)
        return 1
    if ctx.multi:
        front = study.best_trials
        print(f"Pareto front: {len(front)} trial(s) of {len(completed)} completed")
        for trial in front:
            shown = ", ".join(
                f"{name}={value:.4f}"
                for name, value in zip(ctx.objectives, trial.values, strict=False)
            )
            print(f"  trial {trial.number}: {shown}")
            print(f"    knobs: {describe_params(trial.params)}")
            print(f"    beat the noise floor: {trial.user_attrs.get('beat_noise')}")
    else:
        best = study.best_trial
        print(f"best trial {best.number}: {ctx.primary_objective}={best.value}")
        print(f"  knobs: {describe_params(best.params)}")
        print(f"  beat the noise floor: {best.user_attrs.get('beat_noise')}")
    baseline_median = study.user_attrs.get("baseline_median")
    baseline_spread = study.user_attrs.get("baseline_spread")
    if baseline_median is None:
        print("noise floor: not measured, so no trial can be called an improvement")
    else:
        beat = [trial for trial in completed if trial.user_attrs.get("beat_noise") is True]
        print(
            f"noise floor: {len(beat)} of {len(completed)} completed trials beat "
            f"{ctx.primary_objective}={baseline_median} (spread {baseline_spread})",
        )
    phases = [
        trial.user_attrs.get("sampler_phase", "unknown")
        for trial in completed
    ]
    startup = phases.count("startup")
    print(
        f"sampler: {startup} trial(s) drawn at random, {len(completed) - startup} by the TPE model"
    )
    print(f"  study: {ctx.study_name} in {ctx.storage}")
    print(f"  log: {ctx.jsonl}")
    print(f"  run dir: {ctx.run_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the sweep (or the self-test) and report what it found."""
    args = parse_args(argv)
    if args.selftest:
        return selftest()
    if args.startup_trials < 0:
        print("error: --startup-trials cannot be negative", file=sys.stderr)
        return 2
    if args.reps_per_trial < 1:
        print("error: --reps-per-trial must be at least 1", file=sys.stderr)
        return 2
    if args.noise_floor_reps < 0:
        print("error: --noise-floor-reps cannot be negative", file=sys.stderr)
        return 2
    if args.trials < args.startup_trials + 3:
        print(
            f"error: {args.trials} trials with {args.startup_trials} startup trials leaves "
            f"{args.trials - args.startup_trials} model-based trial(s). TPE draws its first "
            f"{args.startup_trials} trial(s) at random, so a sweep with fewer than "
            "--startup-trials + 3 trials never leaves random sampling and the model is never "
            "used. Raise --trials or lower --startup-trials.",
            file=sys.stderr,
        )
        return 2
    try:
        objectives, metrics, directions = parse_objectives(args.objectives, args.objective)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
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
        objectives=objectives,
        metrics=metrics,
        directions=directions,
        startup_trials=args.startup_trials,
        reps_per_trial=args.reps_per_trial,
        noise_floor_reps=args.noise_floor_reps,
        cwd=str(base_config.get("cwd") or base_path.parent),
        api_key=api_key,
        server_command=make_server_command(python),
    )
    print_banner(ctx, args.trials)
    print("  search space:")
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


#: The same fake lane without a socket: a restricted environment (no loopback TCP) still has
#: to be able to run the self-test, so the lane waits for the sweep's SIGTERM there.
FAKE_ENGINE_NOSOCKET_SOURCE = '''#!/usr/bin/env python3
"""A fake Strata serving lane without a socket: it waits until the sweep stops it."""
import signal
import sys
import time


def stop(*_):
    """The sweep's SIGTERM: the lane goes down."""
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
while True:
    time.sleep(0.05)
'''


#: The stub harness: it talks to the lane and writes one report in the hill-climb harness's
#: shape.  The measured value follows the tuned flags, so a trial's knobs really reach the
#: measurement.  It runs the requested warm-up rounds and measured reps, one report entry per
#: measured rep, and gives every rep a small deterministic jitter, so the median over the reps
#: of a trial is not the value of a single request.
STUB_HARNESS_SOURCE = '''#!/usr/bin/env python3
"""A stub of the B550 hill-climb harness: it talks to the lane and writes one report."""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

METRICS = ("ttft_ms", "wall_ms", "ms_per_token_total", "ms_per_token_decode",
           "tok_s_total", "tok_s_decode", "engine_predicted_per_second")


def flag_value(args, flag, default):
    """One engine flag's value out of a config's "args"."""
    for index, item in enumerate(args):
        if item == flag and index + 1 < len(args):
            return args[index + 1]
        if item.startswith(flag + "="):
            return item.split("=", 1)[1]
    return default


def spread(values):
    """One metric's summary cell, as the harness writes it."""
    if not values:
        return {"median": None, "min": None, "max": None, "spread": None, "n": 0}
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        median = ordered[middle]
    else:
        median = (ordered[middle - 1] + ordered[middle]) / 2.0
    return {"median": round(median, 4), "min": round(ordered[0], 4),
            "max": round(ordered[-1], 4), "spread": round(ordered[-1] - ordered[0], 4),
            "n": len(ordered)}


def measure_once(port, key):
    """One request against the lane: the streamed answer and its wall time."""
    if os.environ.get("STRATA_STUB_HARNESS_OFFLINE"):
        # No lane to talk to (a restricted environment): the same record, without the request.
        time.sleep(0.001)
        return "data: [DONE]\\n\\n", 12.0
    body = json.dumps({"model": "qwen4-35b-a3b-strata",
                       "messages": [{"role": "user", "content": "ping"}],
                       "max_tokens": 8, "stream": True}).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    started = time.time()
    with urllib.request.urlopen(request, timeout=30) as response:
        streamed = response.read().decode("utf-8")
    wall_ms = max((time.time() - started) * 1000.0, 0.001)
    return streamed, wall_ms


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

    cache = flag_value(engine_args, "--expert-cache", "4096")
    cache_n = 4096 if cache == "auto" else int(cache)
    reserve = int(flag_value(engine_args, "--vram-reserve-mib", "512"))
    spec = int(flag_value(engine_args, "--spec", "2"))
    pcie = float(flag_value(engine_args, "--pcie-frac", "0.1"))
    decode_ms = round(20.0 + (cache_n % 128) * 0.25 + (reserve - 512) / 64.0
                      + (spec - 2) * 2.0 + pcie * 10.0, 4)
    tok_s = round(1000.0 / decode_ms, 3)

    warmup = []
    for _ in range(max(0, args.warmup)):
        streamed, wall_ms = measure_once(args.port, key)
        warmup.append({"requests": [{"ok": "[DONE]" in streamed,
                                     "wall_ms": round(wall_ms, 3)}]})
    reps = []
    for index in range(max(1, args.reps)):
        streamed, wall_ms = measure_once(args.port, key)
        jitter = (index % 3 - 1) * 0.001
        record = {"ok": "[DONE]" in streamed, "error_kind": None, "http_status": 200,
                  "completion_tokens": 2,
                  "ttft_ms": round(wall_ms / 2.0 + jitter, 4),
                  "wall_ms": round(wall_ms, 3),
                  "ms_per_token_total": round(wall_ms / 2.0 + jitter, 4),
                  "ms_per_token_decode": round(decode_ms + jitter, 4),
                  "tok_s_total": tok_s, "tok_s_decode": tok_s,
                  "engine_predicted_per_second": tok_s,
                  "served_model": "qwen4-35b-a3b-strata"}
        reps.append({"index": index, "requests": [record], "aggregate_tok_s": tok_s})
    requests = [record for rep in reps for record in rep["requests"]]
    ok = all(record["ok"] for record in requests)
    report = {"schema": "strata-b550-hillclimb-v1", "label": "", "port": args.port,
              "ok": ok, "error_count": 0 if ok else 1, "failures": [],
              "nonce": args.nonce, "prompt_repeat": args.prompt_repeat,
              "reps_requested": len(reps), "warmup_rounds": len(warmup),
              "reps": reps, "warmup": warmup,
              "summary": {metric: spread([record[metric] for record in requests])
                          for metric in METRICS}}
    Path(args.json_out).write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def require(condition: bool, message: str) -> None:
    """The self-test's assertion: a plain check that survives `python -O`."""
    if not condition:
        raise AssertionError(message)


def selftest() -> int:
    """Prove the whole path against a fake engine and a stub harness: no GPU, no engine, no network.

    The trials run end to end (config, engine start, readiness, harness, report, engine stop),
    and the study, the JSONL log and the per-trial configs are checked afterwards.  The checks
    cover the sampler (the startup trials really are random), the reps (the trial's value is the
    median of its reps), the noise floor (the base configuration's own value) and the
    multi-objective path (two values per trial).

    A restricted environment that cannot bind a loopback socket (no TCP at all) still runs the
    self-test: the fake lane and the stub harness answer without a socket there, and every
    other part of the path is the same code.
    """
    try:
        port = free_port()
        transport = "http"
    except OSError as exc:
        print(
            f"note: no loopback TCP port on 127.0.0.1 ({exc}); "
            "the self-test runs without the HTTP transport",
        )
        port = DEFAULT_PORT
        transport = "no-socket"
    workdir = Path(tempfile.mkdtemp(prefix="strata-optuna-selftest-"))
    try:
        return run_selftest(workdir, port, transport)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def run_selftest(workdir: Path, port: int, transport: str = "http") -> int:
    """The trials and the assertions."""
    fake_engine = workdir / "fake_engine.py"
    fake_engine.write_text(
        FAKE_ENGINE_SOURCE if transport == "http" else FAKE_ENGINE_NOSOCKET_SOURCE,
        encoding="utf-8",
    )
    stub_harness = workdir / "stub_harness.py"
    stub_harness.write_text(STUB_HARNESS_SOURCE, encoding="utf-8")
    if transport != "http":
        os.environ["STRATA_STUB_HARNESS_OFFLINE"] = "1"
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
        objectives=[DEFAULT_OBJECTIVE],
        metrics=[OBJECTIVES[DEFAULT_OBJECTIVE][0]],
        directions=[OBJECTIVES[DEFAULT_OBJECTIVE][1]],
        startup_trials=2,
        reps_per_trial=3,
        noise_floor_reps=2,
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
        probe=None if transport == "http" else (lambda url, key, timeout: 200),
    )
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = run_sweep(ctx, 5)

    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    require(len(completed) == 5, f"expected 5 completed trials, got {len(completed)}")
    require(study.direction.name == "MINIMIZE", f"the study optimizes {study.direction.name}")
    values = [float(trial.value) for trial in completed]
    best = study.best_trial
    require(
        best.value == min(values),
        f"the best trial ({best.value}) is not the smallest value ({min(values)})",
    )
    require(len(set(values)) > 1, "every trial measured the same value: the knobs never arrived")

    # The startup trials really are random: the sampler fits its model only after them.
    require(ctx.sampler is not None, "the sweep kept no sampler to audit")
    phases = ctx.sampler.phase_by_trial
    for number in (0, 1):
        require(
            phases.get(number) == "startup",
            f"trial {number} was drawn by {phases.get(number)}, not at random",
        )
    for number in (2, 3, 4):
        require(
            phases.get(number) == "model",
            f"trial {number} was drawn by {phases.get(number)}, not by the TPE model",
        )

    # The noise floor is the base configuration's own value, measured before the sweep.
    baseline_median = study.user_attrs.get("baseline_median")
    baseline_spread = study.user_attrs.get("baseline_spread")
    require(baseline_median is not None, "the study kept no baseline_median")
    require(baseline_spread is not None, "the study kept no baseline_spread")
    expected_base = round(
        20.0 + (4096 % 128) * 0.25 + (768 - 512) / 64.0 + (4 - 2) * 2.0 + 0.20 * 10.0,
        4,
    )
    require(
        abs(float(baseline_median) - expected_base) < 1e-6,
        f"the noise floor is {baseline_median}, not the base configuration's {expected_base}",
    )
    require(
        float(baseline_spread) > 0.0,
        "the noise floor has no spread: the reps of the base configuration never differed",
    )

    for trial in completed:
        require(bool(trial.user_attrs.get("params")), f"trial {trial.number} kept no knobs")
        require(
            trial.user_attrs.get("status") == "complete",
            f"trial {trial.number} has status {trial.user_attrs.get('status')}",
        )
        require(
            trial.user_attrs.get("sampler_phase") == phases.get(trial.number),
            f"trial {trial.number} kept the phase {trial.user_attrs.get('sampler_phase')}",
        )
        # The trial's value is the median of its reps, and the reps stay auditable.
        reps = trial.user_attrs.get("rep_values")
        require(
            isinstance(reps, list) and len(reps) == ctx.reps_per_trial,
            f"trial {trial.number} kept the rep values {reps}",
        )
        require(len(set(reps)) > 1, f"trial {trial.number} measured one value in every rep")
        require(
            float(trial.value) == float(statistics.median(reps)),
            f"trial {trial.number} is {trial.value}, not the median of its reps {reps}",
        )
        require(
            isinstance(trial.user_attrs.get("beat_noise"), bool),
            f"trial {trial.number} kept no beat_noise flag",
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
        kv_resident = int(trial.user_attrs["params"]["kv_resident"])
        require(
            20480 <= kv_resident <= 131072 and kv_resident % 20480 == 0,
            f"trial {trial.number}: kv_resident is {kv_resident}, outside 20480..131072",
        )
    records = [
        json.loads(line)
        for line in ctx.jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    require(len(records) == 5, f"the JSONL log holds {len(records)} records, not 5")
    require(
        all(record["status"] == "complete" for record in records),
        "the JSONL log holds a record that is not complete",
    )
    require(
        all(
            len(record["rep_values"][ctx.primary_objective]) == ctx.reps_per_trial
            for record in records
        ),
        "the JSONL log holds a record whose rep values are missing",
    )
    logged = sum(1 for record in records if record["beat_noise"])
    flagged = len([trial for trial in completed if trial.user_attrs.get("beat_noise") is True])
    require(
        logged == flagged,
        f"the JSONL log counts {logged} trials above the noise floor, the study counts {flagged}",
    )

    # The multi-objective path: two objectives, two values per trial, a Pareto front.
    multi_ctx = replace(
        ctx,
        objectives=["decode_ms_tok", "ttft_ms"],
        metrics=["ms_per_token_decode", "ttft_ms"],
        directions=["minimize", "minimize"],
        startup_trials=1,
        study_name="selftest-study-multi",
        storage=workdir / "selftest-multi.sqlite3",
        jsonl=workdir / "selftest-multi.jsonl",
        run_dir=workdir / "runs-multi",
    )
    multi_ctx.run_dir.mkdir(parents=True, exist_ok=True)
    # The objective's own return value: optuna keeps it as a list, so the wrapper holds on to
    # the tuple the objective returned.
    returned: list[Any] = []
    original_objective = objective

    def capturing_objective(trial: optuna.Trial, ctx: SweepContext) -> Any:
        value = original_objective(trial, ctx)
        returned.append(value)
        return value

    globals()["objective"] = capturing_objective
    try:
        multi_study = run_sweep(multi_ctx, 3)
    finally:
        globals()["objective"] = original_objective
    multi_directions = [direction.name for direction in multi_study.directions]
    require(
        multi_directions == ["MINIMIZE", "MINIMIZE"],
        f"the multi-objective study optimizes {multi_directions}",
    )
    multi_completed = [
        trial
        for trial in multi_study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    require(
        len(multi_completed) == 3,
        f"the multi-objective study completed {len(multi_completed)} trials, not 3",
    )
    for trial in multi_completed:
        require(
            isinstance(trial.values, list) and len(trial.values) == 2,
            f"trial {trial.number} returned {trial.values}, not two values",
        )
        require(
            set(trial.user_attrs.get("rep_values_by_objective", {}))
            == {"decode_ms_tok", "ttft_ms"},
            f"trial {trial.number} kept the rep values of the wrong objectives",
        )
    require(len(multi_study.best_trials) >= 1, "the multi-objective study has no Pareto front")
    require(
        multi_study.user_attrs.get("baseline_median") is not None,
        "the multi-objective study kept no noise floor",
    )
    require(len(returned) == 3, f"the objective returned {len(returned)} values, not 3")
    for value in returned:
        require(
            isinstance(value, tuple) and len(value) == 2,
            f"the objective returned {value}, not a tuple of two values",
        )
    print(
        f"selftest: 5 trials completed (2 random, 3 by the model), best trial {best.number} at "
        f"{best.value}, the noise floor is {baseline_median} (spread {baseline_spread}), and the "
        "multi-objective study returned two values per trial",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
