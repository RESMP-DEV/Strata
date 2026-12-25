#!/usr/bin/env python3
"""Host-safe Linux GPU telemetry and measurement-receipt builder for B550 serving lanes.

Contract: python3 tools/b550_telemetry.py {snapshot,sample,requests,receipt} ... captures host GPU
state, polls /metrics + nvidia-smi during a run, fetches server-side per-request records, or emits
a validated strata-measurement-receipt-v1 JSON.

Worked example:
  python3 tools/b550_telemetry.py receipt \\
      --snapshot tools/fixtures/b550_telemetry/snapshot.json \\
      --arm tools/fixtures/b550_telemetry/arm.json \\
      --metric ttft_ms --out /tmp/receipt.json

Replaces: a hand-assembled JSON of GPU state next to a benchmark number, copied by hand without
file digests, PCIe link widths, throttle flags, or validator enforcement.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import platform
import re
import shlex
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

try:
    from tools import measurement_receipt
except ImportError:  # invoked directly as `python3 tools/b550_telemetry.py`
    import measurement_receipt  # type: ignore[no-redef]

SNAPSHOT_SCHEMA = "strata-b550-host-snapshot-v1"
ARM_SCHEMA = "strata-b550-arm-result-v1"

# Default GPU index, subprocess timeout, and HTTP scrape timeout trace to
# serve/telemetry.py:428 (gpu_index=0), serve/telemetry.py:254 (_Metal._ioreg timeout=10),
# and tools/b550_serving_bench.py:92 (METRICS_TIMEOUT_S=5.0).
DEFAULT_GPU_INDEX = 0
NVIDIA_SMI_TIMEOUT_S = 10.0
METRICS_TIMEOUT_S = 5.0
LOCAL_METRICS_HOST = "127.0.0.1"

SUPPORTED_METRICS: dict[str, str] = {
    "ttft_ms": "ms",
    "decode_ms_tok": "ms/token",
    "total_ms": "ms",
}

# NVML nvmlClocksThrottleReason* bits used by nvidia-smi clocks_throttle_reasons.active.
THROTTLE_FLAG_BITS: tuple[tuple[int, str], ...] = (
    (0x0000000000000001, "GpuIdle"),
    (0x0000000000000002, "ApplicationsClocksSetting"),
    (0x0000000000000004, "SwPowerCap"),
    (0x0000000000000008, "HwSlowdown"),
    (0x0000000000000010, "SyncBoost"),
    (0x0000000000000020, "SwThermalSlowdown"),
    (0x0000000000000040, "HwThermalSlowdown"),
    (0x0000000000000080, "HwPowerBrakeSlowdown"),
    (0x0000000000000100, "DisplayClockSetting"),
)

# Recorded 14-column B550 live probe order, plus the 16-column snapshot query with max PCIe link
# capability and the 8-column sampler query.
NVIDIA_SMI_RECORDED_FIELDS: tuple[str, ...] = (
    "index",
    "name",
    "pci.bus_id",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "driver_version",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "clocks.mem",
    "pstate",
    "clocks_throttle_reasons.active",
)

NVIDIA_SMI_SNAPSHOT_FIELDS: tuple[str, ...] = (
    "index",
    "name",
    "pci.bus_id",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "pcie.link.gen.max",
    "pcie.link.width.max",
    "driver_version",
    "memory.used",
    "memory.total",
    "temperature.gpu",
    "power.draw",
    "clocks.sm",
    "clocks.mem",
    "pstate",
    "clocks_throttle_reasons.active",
)

NVIDIA_SMI_SAMPLE_FIELDS: tuple[str, ...] = (
    "index",
    "utilization.gpu",
    "memory.used",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "clocks_throttle_reasons.active",
)

MODEL_SUFFIXES: frozenset[str] = frozenset(
    {".gguf", ".strp", ".zst", ".safetensors", ".iq", ".pt", ".pth", ".onnx"}
)
ENGINE_NAME_PREFIXES: tuple[str, ...] = ("strata", "llama")
QUANT_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])((?:UD-)?(?:IQ\d+_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|BF16|FP16|FP8|MXFP4))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
PROMETHEUS_LINE_PATTERN = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([^\s]+)(?:\s+[^\s]+)?$"
)

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]


class TelemetryError(RuntimeError):
    """Raised when host telemetry or CLI inputs fail safely."""


def _utc_now() -> str:
    """Current UTC timestamp formatted as ISO-8601."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Run one subprocess with a bounded timeout."""
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=NVIDIA_SMI_TIMEOUT_S,
        check=False,
    )


def _parse_number_token(raw: str) -> float | None:
    """Extract a finite numeric prefix from an nvidia-smi field such as '23584 MiB'."""
    text = raw.strip()
    if not text or text.startswith("["):
        return None
    token = text.split()[0]
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _parse_int(raw: str) -> int | None:
    """Parse an integer nvidia-smi CSV value."""
    value = _parse_number_token(raw)
    if value is None:
        return None
    return int(round(value))


def _parse_float(raw: str) -> float | None:
    """Parse a floating-point nvidia-smi CSV value."""
    return _parse_number_token(raw)


def parse_throttle_flags(raw: str) -> list[str]:
    """Decode an nvidia-smi clocks_throttle_reasons.active hex bitmask into flag names."""
    text = raw.strip()
    if not text or text.startswith("["):
        return []
    try:
        mask = int(text, 0)
    except ValueError:
        return [text]
    if mask == 0:
        return []
    flags: list[str] = []
    known_mask = 0
    for bit, name in THROTTLE_FLAG_BITS:
        known_mask |= bit
        if mask & bit:
            flags.append(name)
    unknown = mask & ~known_mask
    if unknown:
        flags.append(f"0x{unknown:x}")
    return flags


def _non_idle_throttle_reasons(flags: Sequence[str]) -> list[str]:
    """Filter out GpuIdle (expected at idle) for thermal_throttle_reasons."""
    return [flag for flag in flags if flag != "GpuIdle"]


def parse_nvidia_smi_csv(
    text: str,
    columns: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse nvidia-smi CSV output (with or without units, ignoring # comment lines)."""
    rows: list[list[str]] = []
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parsed = next(csv.reader([stripped]))
        rows.append([cell.strip() for cell in parsed])
    if not rows:
        raise TelemetryError("nvidia-smi produced no GPU rows")

    field_names: tuple[str, ...]
    if columns is not None:
        field_names = tuple(columns)
    elif len(rows[0]) == len(NVIDIA_SMI_SNAPSHOT_FIELDS):
        field_names = NVIDIA_SMI_SNAPSHOT_FIELDS
    elif len(rows[0]) == len(NVIDIA_SMI_RECORDED_FIELDS):
        field_names = NVIDIA_SMI_RECORDED_FIELDS
    elif len(rows[0]) == len(NVIDIA_SMI_SAMPLE_FIELDS):
        field_names = NVIDIA_SMI_SAMPLE_FIELDS
    else:
        raise TelemetryError(
            f"unexpected nvidia-smi column count {len(rows[0])}: expected "
            f"{len(NVIDIA_SMI_RECORDED_FIELDS)}, {len(NVIDIA_SMI_SNAPSHOT_FIELDS)}, "
            f"or {len(NVIDIA_SMI_SAMPLE_FIELDS)}"
        )

    gpus: list[dict[str, Any]] = []
    for row_idx, cells in enumerate(rows):
        if len(cells) != len(field_names):
            raise TelemetryError(
                f"nvidia-smi row {row_idx} has {len(cells)} columns, expected {len(field_names)}"
            )
        raw_map = dict(zip(field_names, cells, strict=True))
        throttle_raw = raw_map.get("clocks_throttle_reasons.active", "")
        throttle_flags = parse_throttle_flags(throttle_raw)
        gpu: dict[str, Any] = {
            "index": _parse_int(raw_map.get("index", "")),
            "name": raw_map.get("name") or None,
            "pci_bus_id": raw_map.get("pci.bus_id") or None,
            "pcie_gen_current": _parse_int(raw_map.get("pcie.link.gen.current", "")),
            "pcie_width_current": _parse_int(raw_map.get("pcie.link.width.current", "")),
            "pcie_gen_max": _parse_int(raw_map.get("pcie.link.gen.max", "")),
            "pcie_width_max": _parse_int(raw_map.get("pcie.link.width.max", "")),
            "driver_version": raw_map.get("driver_version") or None,
            "utilization_gpu": _parse_float(raw_map.get("utilization.gpu", "")),
            "memory_used_mib": _parse_int(raw_map.get("memory.used", "")),
            "memory_total_mib": _parse_int(raw_map.get("memory.total", "")),
            "temperature_c": _parse_float(raw_map.get("temperature.gpu", "")),
            "power_draw_w": _parse_float(raw_map.get("power.draw", "")),
            "clocks_sm_mhz": _parse_int(raw_map.get("clocks.sm", "")),
            "clocks_mem_mhz": _parse_int(raw_map.get("clocks.mem", "")),
            "pstate": raw_map.get("pstate") or None,
            "throttle_reasons_raw": throttle_raw or None,
            "throttle_reasons": throttle_flags,
        }
        gpus.append(gpu)
    return gpus


def query_nvidia_smi(
    fields: Sequence[str],
    runner: CommandRunner | None = None,
) -> list[dict[str, Any]]:
    """Run one nvidia-smi query for all GPUs and parse the CSV rows."""
    run = runner or _default_runner
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(fields)}",
        "--format=csv,noheader",
    ]
    cmd_str = shlex.join(cmd)
    try:
        proc = run(cmd)
    except OSError as exc:
        raise TelemetryError(f"command {cmd_str!r} failed: {exc}") from exc
    except subprocess.SubprocessError as exc:
        raise TelemetryError(f"command {cmd_str!r} failed: {exc}") from exc
    if proc.returncode != 0:
        output = " | ".join(part for part in (proc.stdout.strip(), proc.stderr.strip()) if part)
        raise TelemetryError(
            f"command {cmd_str!r} exited {proc.returncode}: {output or 'no output'}"
        )
    try:
        return parse_nvidia_smi_csv(proc.stdout, columns=fields)
    except TelemetryError as exc:
        raise TelemetryError(
            f"command {cmd_str!r} produced unparseable output ({exc}): {proc.stdout.strip()!r}"
        ) from exc


def derive_artifact_role(path: Path) -> str:
    """Derive an artifact role ('engine' or 'model') from a file path."""
    lower_name = path.name.lower()
    lower_suffixes = {suffix.lower() for suffix in path.suffixes}
    if lower_suffixes & MODEL_SUFFIXES:
        return "model"
    if any(
        lower_name == prefix or lower_name.startswith(f"{prefix}-")
        for prefix in ENGINE_NAME_PREFIXES
    ):
        return "engine"
    if path.exists() and path.is_file() and os.access(path, os.X_OK):
        return "engine"
    if not path.suffix:
        return "engine"
    return "model"


def _git_state(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """Read HEAD revision and dirty flag if running inside a git repository."""
    target = cwd or Path.cwd()
    try:
        rev_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=target,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
        if rev_proc.returncode != 0:
            return None, None
        rev = rev_proc.stdout.strip() or None
        dirty_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=target,
            capture_output=True,
            text=True,
            timeout=NVIDIA_SMI_TIMEOUT_S,
            check=False,
        )
        dirty = bool(dirty_proc.stdout.strip()) if dirty_proc.returncode == 0 else None
        return rev, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def _snapshot_gpu_entry(parsed: dict[str, Any]) -> dict[str, Any]:
    """Project one parsed nvidia-smi row into the snapshot's GPU block."""
    temp = parsed.get("temperature_c")
    temp_out: int | float | None = (
        int(temp) if temp is not None and float(temp).is_integer() else temp
    )
    return {
        "index": parsed.get("index"),
        "name": parsed.get("name"),
        "pci_bus_id": parsed.get("pci_bus_id"),
        "pcie_gen_current": parsed.get("pcie_gen_current"),
        "pcie_width_current": parsed.get("pcie_width_current"),
        "pcie_gen_max": parsed.get("pcie_gen_max"),
        "pcie_width_max": parsed.get("pcie_width_max"),
        "driver_version": parsed.get("driver_version"),
        "memory_used_mib": parsed.get("memory_used_mib"),
        "memory_total_mib": parsed.get("memory_total_mib"),
        "temperature_c": temp_out,
        "power_draw_w": parsed.get("power_draw_w"),
        "clocks_sm_mhz": parsed.get("clocks_sm_mhz"),
        "clocks_mem_mhz": parsed.get("clocks_mem_mhz"),
        "pstate": parsed.get("pstate"),
        "throttle_reasons_raw": parsed.get("throttle_reasons_raw"),
        "throttle_reasons": parsed.get("throttle_reasons", []),
    }


def _select_gpu(gpus: Sequence[dict[str, Any]], gpu_index: int) -> dict[str, Any]:
    """Select the GPU matching gpu_index, raising TelemetryError if absent."""
    for gpu in gpus:
        if gpu.get("index") == gpu_index:
            return gpu
    available = [gpu.get("index") for gpu in gpus]
    raise TelemetryError(f"GPU index {gpu_index} not found in nvidia-smi output (have {available})")


def build_snapshot(
    *,
    artifact_paths: Sequence[Path] = (),
    flags_json: Path | None = None,
    label: str | None = None,
    gpu_index: int = DEFAULT_GPU_INDEX,
    runner: CommandRunner | None = None,
    machine_id_path: Path | None = None,
    nvidia_smi_fields: Sequence[str] = NVIDIA_SMI_SNAPSHOT_FIELDS,
) -> dict[str, Any]:
    """Capture a host snapshot JSON object from nvidia-smi, /etc/machine-id, and artifacts."""
    parsed_gpus = query_nvidia_smi(nvidia_smi_fields, runner=runner)
    gpu_entries = [_snapshot_gpu_entry(gpu) for gpu in parsed_gpus]
    lane_gpu = _select_gpu(gpu_entries, gpu_index)

    mid_path = machine_id_path if machine_id_path is not None else Path("/etc/machine-id")
    machine_id_sha256: str | None = None
    if mid_path.is_file():
        machine_id_sha256 = measurement_receipt.file_digest(mid_path)

    artifacts: list[dict[str, Any]] = []
    for path in artifact_paths:
        if not path.is_file():
            raise TelemetryError(f"artifact path does not exist or is not a file: {path}")
        artifacts.append(
            {
                "role": derive_artifact_role(path),
                "path": str(path),
                "sha256": measurement_receipt.file_digest(path),
                "bytes": path.stat().st_size,
            }
        )

    flags: dict[str, Any] = {}
    if flags_json is not None:
        if not flags_json.is_file():
            raise TelemetryError(f"flags JSON file does not exist: {flags_json}")
        try:
            loaded_flags = json.loads(flags_json.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise TelemetryError(f"flags JSON {flags_json} is not valid JSON: {exc}") from exc
        if not isinstance(loaded_flags, dict):
            raise TelemetryError(
                f"flags JSON {flags_json} must be a JSON object (got {type(loaded_flags).__name__})"
            )
        flags = loaded_flags

    source_revision, source_dirty = _git_state()
    return {
        "schema": SNAPSHOT_SCHEMA,
        "label": label,
        "recorded_at": _utc_now(),
        "hostname": socket.gethostname(),
        "kernel_release": platform.release(),
        "host_machine_id_sha256": machine_id_sha256,
        "gpu_index": gpu_index,
        "host_gpu_model": lane_gpu["name"],
        "host_driver_version": lane_gpu["driver_version"],
        "host_pcie_gen": lane_gpu["pcie_gen_current"],
        "host_pcie_width": lane_gpu["pcie_width_current"],
        "clock_sm_mhz": lane_gpu["clocks_sm_mhz"],
        "clock_mem_mhz": lane_gpu["clocks_mem_mhz"],
        "clock_pstate": lane_gpu["pstate"],
        "thermal_gpu_c": lane_gpu["temperature_c"],
        "thermal_throttle_reasons": _non_idle_throttle_reasons(lane_gpu["throttle_reasons"]),
        "gpus": gpu_entries,
        "artifacts": artifacts,
        "flags": flags,
        "source_revision": source_revision,
        "source_dirty": source_dirty,
    }


def read_api_key(key_file: Path) -> str:
    """Read the lane's api_key from its server config JSON without exposing the key."""
    try:
        raw = key_file.read_text(encoding="utf-8")
    except OSError as exc:
        raise TelemetryError(f"cannot read --key-file {key_file}: {exc}") from exc
    try:
        config = json.loads(raw)
    except ValueError as exc:
        raise TelemetryError(f"--key-file {key_file} is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise TelemetryError(f"--key-file {key_file} must hold a JSON object")
    raw_key = config.get("api_key")
    key: str | None = None
    if isinstance(raw_key, str):
        key = raw_key.strip()
    elif isinstance(raw_key, list):
        for item in raw_key:
            if isinstance(item, str) and item.strip():
                key = item.strip()
                break
    if not key:
        raise TelemetryError(f"--key-file {key_file} lacks a non-empty 'api_key' field")
    return key


def _build_auth_headers(api_key: str | None, accept: str) -> dict[str, str]:
    """Build HTTP headers with optional Bearer authorization."""
    headers = {"Accept": accept}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _unauthorized_error(url: str, key_file: Path | None) -> TelemetryError:
    """Build a 401 error naming --key-file and never echoing the secret key."""
    flag = f"--key-file {key_file}" if key_file is not None else "--key-file"
    return TelemetryError(f"lane returned HTTP 401 Unauthorized for {url}; check {flag}")


def parse_prometheus_metrics(text: str) -> dict[str, int | None]:
    """Parse Prometheus text exported by GET /metrics?format=prometheus (serve/prometheus.py).

    Metric mapping from serve/prometheus.py and serve/server.py:
      - queued: vllm:num_requests_waiting (or llamacpp:requests_deferred)
      - running: vllm:num_requests_running (or llamacpp:requests_processing)
      - inflight: None (not exported in Prometheus text on GET /metrics)
      - refused_total: strata:requests_refused_total if exported in Prometheus text, else None
        (sample reads refused_total from JSON totals.refused per row)
      - requests_total: strata:requests_total if exported (/metrics/prometheus), else
        strata:requests_succeeded_total + strata:requests_failed_total, else
        vllm:request_success_total (+ strata:requests_failed_total if present)
    """
    sums: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = PROMETHEUS_LINE_PATTERN.match(line)
        if match is None:
            continue
        name, val_str = match.groups()
        try:
            value = float(val_str)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        sums[name] = sums.get(name, 0.0) + value

    def _get_int(*names: str) -> int | None:
        for name in names:
            if name in sums:
                return int(round(sums[name]))
        return None

    queued = _get_int("vllm:num_requests_waiting", "llamacpp:requests_deferred")
    running = _get_int("vllm:num_requests_running", "llamacpp:requests_processing")
    refused_total = _get_int("strata:requests_refused_total")

    requests_total: int | None
    if "strata:requests_total" in sums:
        requests_total = int(round(sums["strata:requests_total"]))
    elif "strata:requests_succeeded_total" in sums:
        succeeded = int(round(sums["strata:requests_succeeded_total"]))
        failed = int(round(sums.get("strata:requests_failed_total", 0.0)))
        requests_total = succeeded + failed
    elif "vllm:request_success_total" in sums:
        succeeded = int(round(sums["vllm:request_success_total"]))
        failed = int(round(sums.get("strata:requests_failed_total", 0.0)))
        requests_total = succeeded + failed
    else:
        requests_total = None

    return {
        "queued": queued,
        "inflight": None,
        "running": running,
        "refused_total": refused_total,
        "requests_total": requests_total,
    }


def fetch_prometheus_metrics(
    port: int,
    timeout: float = METRICS_TIMEOUT_S,
    *,
    api_key: str | None = None,
    key_file: Path | None = None,
) -> dict[str, int | None]:
    """Fetch GET http://127.0.0.1:<port>/metrics?format=prometheus and parse it."""
    url = f"http://{LOCAL_METRICS_HOST}:{port}/metrics?format=prometheus"
    request = urllib.request.Request(url, headers=_build_auth_headers(api_key, "text/plain"))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise _unauthorized_error(url, key_file) from exc
        return {
            "queued": None,
            "inflight": None,
            "running": None,
            "refused_total": None,
            "requests_total": None,
        }
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return {
            "queued": None,
            "inflight": None,
            "running": None,
            "refused_total": None,
            "requests_total": None,
        }
    return parse_prometheus_metrics(body)


def fetch_json_metrics(
    port: int,
    timeout: float = METRICS_TIMEOUT_S,
    *,
    api_key: str | None = None,
    key_file: Path | None = None,
    all_requests: bool = False,
    strict: bool = False,
) -> dict[str, Any] | None:
    """Fetch GET http://127.0.0.1:<port>/metrics as JSON."""
    suffix = "?requests=all" if all_requests else ""
    url = f"http://{LOCAL_METRICS_HOST}:{port}/metrics{suffix}"
    request = urllib.request.Request(url, headers=_build_auth_headers(api_key, "application/json"))
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            raise _unauthorized_error(url, key_file) from exc
        if strict:
            raise TelemetryError(f"lane returned HTTP {exc.code} for {url}") from exc
        return None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        if strict:
            raise TelemetryError(f"cannot reach {url}: {exc}") from exc
        return None
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        if strict:
            raise TelemetryError(f"lane {url} did not return valid JSON: {exc}") from exc
        return None
    if not isinstance(payload, dict):
        if strict:
            raise TelemetryError(
                f"lane {url} must return a JSON object (got {type(payload).__name__})"
            )
        return None
    return payload


def fetch_sample_metrics(
    port: int,
    timeout: float = METRICS_TIMEOUT_S,
    *,
    api_key: str | None = None,
    key_file: Path | None = None,
) -> dict[str, int | None]:
    """Read queued, running, success counter from Prometheus and refused_total from JSON totals."""
    prom = fetch_prometheus_metrics(port, timeout=timeout, api_key=api_key, key_file=key_file)
    json_doc = fetch_json_metrics(
        port, timeout=timeout, api_key=api_key, key_file=key_file, all_requests=False, strict=False
    )
    refused_total: int | None = None
    if isinstance(json_doc, dict):
        totals = json_doc.get("totals")
        if isinstance(totals, dict):
            raw_refused = totals.get("refused")
            if (
                isinstance(raw_refused, (int, float))
                and not isinstance(raw_refused, bool)
                and math.isfinite(raw_refused)
            ):
                refused_total = int(round(raw_refused))
    return {
        "queued": prom["queued"],
        "inflight": None,
        "running": prom["running"],
        "refused_total": refused_total,
        "requests_total": prom["requests_total"],
    }


def _sample_gpu_entry(parsed: dict[str, Any]) -> dict[str, Any]:
    """Project one parsed nvidia-smi row into the sampler's GPU entry."""
    return {
        "util": parsed.get("utilization_gpu"),
        "mem_used_mib": parsed.get("memory_used_mib"),
        "sm_mhz": parsed.get("clocks_sm_mhz"),
        "mem_mhz": parsed.get("clocks_mem_mhz"),
        "temp_c": parsed.get("temperature_c"),
        "power_w": parsed.get("power_draw_w"),
        "throttle": parsed.get("throttle_reasons", []),
    }


def collect_sample_row(
    *,
    port: int,
    gpu_index: int | None = None,
    runner: CommandRunner | None = None,
    metrics_fetcher: Callable[[int], dict[str, int | None]] | None = None,
    api_key: str | None = None,
    key_file: Path | None = None,
) -> dict[str, Any]:
    """Collect one timestamped telemetry sample from /metrics and one nvidia-smi call."""
    if metrics_fetcher is not None:
        lane = metrics_fetcher(port)
    else:
        lane = fetch_sample_metrics(port, api_key=api_key, key_file=key_file)
    parsed_gpus = query_nvidia_smi(NVIDIA_SMI_SAMPLE_FIELDS, runner=runner)
    if gpu_index is not None:
        selected = [_select_gpu(parsed_gpus, gpu_index)]
    else:
        selected = sorted(
            parsed_gpus,
            key=lambda g: g["index"] if isinstance(g.get("index"), int) else 0,
        )
    return {
        "t": round(time.time(), 3),
        "queued": lane["queued"],
        "inflight": None,
        "running": lane["running"],
        "refused_total": lane["refused_total"],
        "requests_total": lane["requests_total"],
        "gpu": [_sample_gpu_entry(gpu) for gpu in selected],
    }


def run_sampler(
    *,
    port: int,
    interval: float,
    duration: float,
    gpu_index: int | None = None,
    runner: CommandRunner | None = None,
    metrics_fetcher: Callable[[int], dict[str, int | None]] | None = None,
    api_key: str | None = None,
    key_file: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect telemetry rows at least every interval seconds for duration seconds."""
    if interval <= 0:
        raise TelemetryError(f"--interval must be positive (got {interval})")
    if duration < 0:
        raise TelemetryError(f"--duration must be non-negative (got {duration})")

    rows: list[dict[str, Any]] = []
    start = time.monotonic()
    step = 0
    while True:
        rows.append(
            collect_sample_row(
                port=port,
                gpu_index=gpu_index,
                runner=runner,
                metrics_fetcher=metrics_fetcher,
                api_key=api_key,
                key_file=key_file,
            )
        )
        step += 1
        next_target = start + step * interval
        now = time.monotonic()
        if now - start >= duration or duration == 0:
            break
        remaining_duration = (start + duration) - now
        sleep_s = min(max(0.0, next_target - now), remaining_duration)
        if sleep_s > 0:
            time.sleep(sleep_s)
        if time.monotonic() - start >= duration:
            break
    return rows


def fetch_requests_window(
    *,
    port: int,
    since: float,
    api_key: str,
    key_file: Path | None = None,
    timeout: float = METRICS_TIMEOUT_S,
) -> dict[str, Any]:
    """Fetch per-request records since a Unix timestamp from authenticated GET /metrics."""
    if not math.isfinite(since):
        raise TelemetryError(f"--since must be a finite Unix timestamp (got {since!r})")
    payload = fetch_json_metrics(
        port,
        timeout=timeout,
        api_key=api_key,
        key_file=key_file,
        all_requests=True,
        strict=True,
    )
    assert payload is not None
    raw_requests = payload.get("requests")
    if not isinstance(raw_requests, list):
        raise TelemetryError("lane /metrics 'requests' field is not a JSON list")

    filtered: list[dict[str, Any]] = []
    for rec in raw_requests:
        if not isinstance(rec, dict):
            continue
        rec_time = rec.get("time")
        if (
            isinstance(rec_time, (int, float))
            and not isinstance(rec_time, bool)
            and math.isfinite(rec_time)
            and float(rec_time) >= since
        ):
            filtered.append(rec)
    filtered.sort(key=lambda rec: float(rec["time"]))

    return {
        "since": since,
        "requests": filtered,
        "totals": payload.get("totals") if isinstance(payload.get("totals"), dict) else {},
        "live": payload.get("live") if isinstance(payload.get("live"), dict) else {},
        "engine": payload.get("engine") if isinstance(payload.get("engine"), dict) else {},
        "hardware": payload.get("hardware") if isinstance(payload.get("hardware"), dict) else {},
        "hardware_static": (
            payload.get("hardware_static")
            if isinstance(payload.get("hardware_static"), dict)
            else {}
        ),
    }


def sample_stdev(values: Sequence[float]) -> float:
    """Sample standard deviation (ddof=1) of a numeric sequence."""
    nums = [float(value) for value in values]
    if len(nums) < 2:
        raise ValueError(f"sample standard deviation requires at least 2 samples (got {len(nums)})")
    return statistics.stdev(nums)


def _infer_quantization(model_path: str | None) -> str | None:
    """Infer a quantization tag from a model artifact filename if present."""
    if not model_path:
        return None
    match = QUANT_PATTERN.search(Path(model_path).name)
    return match.group(1) if match else None


def _resolve_engine_flags(flags_obj: Any) -> Any:
    """Convert snapshot flags dict into the list[str] required by measurement_receipt."""
    if isinstance(flags_obj, list):
        return [str(item) for item in flags_obj]
    if not isinstance(flags_obj, dict):
        return flags_obj
    if (
        len(flags_obj) == 1
        and isinstance(flags_obj.get("engine_flags"), list)
        and all(isinstance(item, str) for item in flags_obj["engine_flags"])
    ):
        return list(flags_obj["engine_flags"])
    resolved: list[str] = []
    for key in sorted(flags_obj):
        val = flags_obj[key]
        if isinstance(val, str):
            resolved.append(f"{key}={val}")
        else:
            resolved.append(f"{key}={json.dumps(val, sort_keys=True)}")
    return resolved


def _find_artifact(snapshot: dict[str, Any], role: str) -> dict[str, Any] | None:
    """Return the first artifact matching role in snapshot['artifacts']."""
    artifacts = snapshot.get("artifacts")
    if not isinstance(artifacts, list):
        return None
    for item in artifacts:
        if isinstance(item, dict) and item.get("role") == role:
            return item
    return None


def _rounded_int(value: Any) -> int | None:
    """Round a finite number to int, or return None when absent/non-numeric."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return round(float(value))
    return None


def build_receipt(
    *,
    snapshot: dict[str, Any],
    arm: dict[str, Any],
    metric: str,
    control_id: str | None = None,
    non_claims: list[str] | None = None,
    prompt_shape: str | None = None,
    operator: str | None = None,
    source_revision: str | None = None,
    source_dirty: bool | None = None,
) -> dict[str, Any]:
    """Assemble one strata-measurement-receipt-v1 dictionary from snapshot + arm."""
    if metric not in SUPPORTED_METRICS:
        supported = ", ".join(SUPPORTED_METRICS)
        raise TelemetryError(f"unsupported --metric {metric!r}: expected one of {supported}")

    engine_art = _find_artifact(snapshot, "engine")
    model_art = _find_artifact(snapshot, "model")
    flags = snapshot.get("flags")
    flags_dict = flags if isinstance(flags, dict) else {}

    engine_sha256 = engine_art.get("sha256") if engine_art else snapshot.get("engine_sha256")
    engine_path = engine_art.get("path") if engine_art else snapshot.get("engine_path")
    model_sha256 = model_art.get("sha256") if model_art else snapshot.get("model_artifact_sha256")
    model_path = model_art.get("path") if model_art else None

    model_name = (
        flags_dict.get("model_name")
        or flags_dict.get("model")
        or snapshot.get("model_name")
        or arm.get("lane")
        or (Path(model_path).stem if isinstance(model_path, str) and model_path else None)
    )
    quantization = (
        flags_dict.get("quantization")
        or flags_dict.get("quant")
        or snapshot.get("quantization")
        or _infer_quantization(model_path if isinstance(model_path, str) else None)
        or "unknown"
    )

    git_rev, git_dirty = _git_state()
    resolved_rev = (
        source_revision
        if source_revision is not None
        else snapshot.get("source_revision") or git_rev
    )
    if source_dirty is not None:
        resolved_dirty: Any = source_dirty
    elif snapshot.get("source_dirty") is not None:
        resolved_dirty = snapshot.get("source_dirty")
    else:
        resolved_dirty = git_dirty

    raw_samples = arm.get(metric)
    values: list[float] = []
    if isinstance(raw_samples, list):
        for item in raw_samples:
            if (
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(item)
            ):
                values.append(float(item))
            else:
                values = []
                break

    metric_value: float | None = statistics.fmean(values) if values else None
    dispersion_value: float | None = sample_stdev(values) if len(values) >= 2 else None
    dispersion_n = len(values)

    arm_samples_field = arm.get("samples")
    reps = arm_samples_field if isinstance(arm_samples_field, int) else dispersion_n

    resolved_prompt_shape = prompt_shape
    if resolved_prompt_shape is None:
        pr = arm.get("prompt_repeat")
        mt = arm.get("max_tokens")
        if pr is not None and mt is not None:
            resolved_prompt_shape = f"prompt_repeat={pr},max_tokens={mt}"

    label = arm.get("label") or snapshot.get("label") or "arm"
    nonce = arm.get("nonce") or "0"
    receipt_id = f"{label}-{nonce}-{metric}"
    resolved_control_id = control_id if control_id is not None else receipt_id

    receipt: dict[str, Any] = {
        "schema": measurement_receipt.SCHEMA,
        "schema_version": measurement_receipt.SCHEMA_VERSION,
        "receipt_id": receipt_id,
        "recorded_at": snapshot.get("recorded_at"),
        "engine_sha256": engine_sha256,
        "engine_path": engine_path,
        "source_revision": resolved_rev,
        "source_dirty": resolved_dirty,
        "model_artifact_sha256": model_sha256,
        "model_name": model_name,
        "quantization": quantization,
        "engine_flags": _resolve_engine_flags(flags),
        "host_machine_id_sha256": snapshot.get("host_machine_id_sha256"),
        "host_gpu_model": snapshot.get("host_gpu_model"),
        "host_driver_version": snapshot.get("host_driver_version"),
        "host_pcie_gen": snapshot.get("host_pcie_gen"),
        "host_pcie_width": snapshot.get("host_pcie_width"),
        "clock_sm_mhz": snapshot.get("clock_sm_mhz"),
        "clock_mem_mhz": snapshot.get("clock_mem_mhz"),
        "clock_pstate": snapshot.get("clock_pstate"),
        "thermal_gpu_c": snapshot.get("thermal_gpu_c"),
        "thermal_throttle_reasons": snapshot.get("thermal_throttle_reasons"),
        "prompt_shape": resolved_prompt_shape,
        "prompt_tokens": _rounded_int(arm.get("prompt_tokens_mean")),
        "completion_tokens": _rounded_int(arm.get("completion_tokens_mean")),
        "concurrency": arm.get("concurrency"),
        "reps": reps,
        "warmup": arm.get("warmup"),
        "dispersion_statistic": "standard_deviation",
        "dispersion_definition": (
            f"sample standard deviation (ddof=1) of per-sample {metric} values"
        ),
        "dispersion_value": dispersion_value,
        "dispersion_n": dispersion_n,
        "metric_name": metric,
        "metric_value": metric_value,
        "metric_unit": SUPPORTED_METRICS[metric],
        "control_receipt_id": resolved_control_id,
        "non_claims": list(non_claims) if non_claims is not None else [],
    }
    if operator is not None:
        receipt["operator"] = operator
    return receipt


def _parse_bool(raw: str) -> bool:
    """Parse true|false CLI flag values."""
    text = raw.strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false (got {raw!r})")


def _load_json_file(path: Path, what: str) -> Any:
    """Read and decode a JSON file with a clear error on failure."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TelemetryError(f"cannot read {what} {path}: {exc}") from exc


def _write_json(path: Path, payload: Any) -> None:
    """Write formatted JSON to path, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser with contract, worked example, and replaced pattern."""
    root_desc = (
        "Capture Linux GPU serving host state and build validated measurement receipts.\n\n"
        "Worked example:\n"
        "  python3 tools/b550_telemetry.py sample --port 18081 \\\n"
        "      --key-file /opt/strata/server.json --interval 1.0 --duration 10.0 \\\n"
        "      --out /tmp/samples.json\n"
        "  python3 tools/b550_telemetry.py receipt \\\n"
        "      --snapshot tools/fixtures/b550_telemetry/snapshot.json \\\n"
        "      --arm tools/fixtures/b550_telemetry/arm.json \\\n"
        "      --metric ttft_ms --out /tmp/receipt.json\n\n"
        "Replaces: a hand-assembled JSON of GPU state next to a benchmark number, without\n"
        "verified file digests, PCIe link widths, throttle reasons, or schema validation."
    )
    parser = argparse.ArgumentParser(
        prog="b550_telemetry.py",
        description=root_desc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    snap_desc = (
        "Capture one host and GPU provenance snapshot JSON from nvidia-smi and artifacts.\n\n"
        "Worked example:\n"
        "  python3 tools/b550_telemetry.py snapshot --out /tmp/snap.json \\\n"
        "      --path /opt/strata/bin/strata --path /models/qwen.gguf \\\n"
        "      --flags-json /opt/strata/server.json --label b550-c4 --gpu 0\n\n"
        "Replaces: a hand-assembled JSON of GPU state next to a benchmark number."
    )
    snap_p = sub.add_parser(
        "snapshot",
        help="capture host provenance and per-GPU state",
        description=snap_desc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    snap_p.add_argument("--out", type=Path, required=True, help="output snapshot JSON path")
    snap_p.add_argument(
        "--path",
        type=Path,
        action="append",
        default=[],
        help="engine binary or model artifact path to digest and size (repeatable)",
    )
    snap_p.add_argument(
        "--flags-json",
        type=Path,
        default=None,
        help="JSON file holding the resolved engine/server flags object",
    )
    snap_p.add_argument("--label", default=None, help="optional run label")
    snap_p.add_argument(
        "--gpu",
        type=int,
        default=DEFAULT_GPU_INDEX,
        help=f"GPU index used by the lane (default: {DEFAULT_GPU_INDEX})",
    )

    sample_desc = (
        "Sample lane Prometheus /metrics and all-GPU nvidia-smi telemetry into a JSON array.\n\n"
        "Worked example:\n"
        "  python3 tools/b550_telemetry.py sample --port 18081 \\\n"
        "      --key-file /opt/strata/server.json --interval 1.0 --duration 10.0 \\\n"
        "      --out /tmp/samples.json --gpu 0\n\n"
        "Replaces: a hand-assembled JSON of GPU state next to a benchmark number."
    )
    sample_p = sub.add_parser(
        "sample",
        help="poll /metrics and nvidia-smi over an interval",
        description=sample_desc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sample_p.add_argument("--port", type=int, required=True, help="lane HTTP port")
    sample_p.add_argument(
        "--key-file",
        type=Path,
        required=True,
        help="lane server config JSON holding api_key for Bearer auth on /metrics",
    )
    sample_p.add_argument("--interval", type=float, required=True, help="sample period in seconds")
    sample_p.add_argument(
        "--duration", type=float, required=True, help="total sampling duration in seconds"
    )
    sample_p.add_argument("--out", type=Path, required=True, help="output JSON array path")
    sample_p.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="optional GPU index to keep in each row (still one nvidia-smi query for all GPUs)",
    )

    requests_desc = (
        "Fetch per-request records since a Unix timestamp from authenticated GET /metrics.\n\n"
        "Worked example:\n"
        "  python3 tools/b550_telemetry.py requests --port 18081 \\\n"
        "      --key-file /opt/strata/server.json --since 1765400000 --out /tmp/requests.json\n\n"
        "Replaces: copying /metrics manually or truncating to the last 12 requests without\n"
        "filtering to one benchmark cell."
    )
    requests_p = sub.add_parser(
        "requests",
        help="fetch per-request records since a Unix timestamp from /metrics",
        description=requests_desc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    requests_p.add_argument("--port", type=int, required=True, help="lane HTTP port")
    requests_p.add_argument(
        "--key-file",
        type=Path,
        required=True,
        help="lane server config JSON holding api_key for Bearer auth on /metrics",
    )
    requests_p.add_argument(
        "--since",
        type=float,
        required=True,
        help="Unix timestamp lower bound (keep records with time >= since)",
    )
    requests_p.add_argument("--out", type=Path, required=True, help="output JSON path")

    receipt_desc = (
        "Build and validate one strata-measurement-receipt-v1 JSON from snapshot + arm JSON.\n\n"
        "Worked example:\n"
        "  python3 tools/b550_telemetry.py receipt \\\n"
        "      --snapshot tools/fixtures/b550_telemetry/snapshot.json \\\n"
        "      --arm tools/fixtures/b550_telemetry/arm.json \\\n"
        "      --metric ttft_ms --out /tmp/receipt.json\n\n"
        "Replaces: a hand-assembled JSON of GPU state next to a benchmark number."
    )
    receipt_p = sub.add_parser(
        "receipt",
        help="assemble and validate a measurement receipt",
        description=receipt_desc,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    receipt_p.add_argument("--snapshot", type=Path, required=True, help="host snapshot JSON file")
    receipt_p.add_argument("--arm", type=Path, required=True, help="arm result JSON file")
    receipt_p.add_argument(
        "--metric",
        choices=tuple(SUPPORTED_METRICS),
        required=True,
        help="metric to extract and validate",
    )
    receipt_p.add_argument("--out", type=Path, required=True, help="output receipt JSON path")
    receipt_p.add_argument("--control-id", default=None, help="paired control receipt id")
    receipt_p.add_argument(
        "--non-claims-file",
        type=Path,
        default=None,
        help="JSON file containing a list of non-claim strings",
    )
    receipt_p.add_argument("--prompt-shape", default=None, help="workload prompt shape label")
    receipt_p.add_argument("--operator", default=None, help="operator identifier")
    receipt_p.add_argument("--source-revision", default=None, help="git commit revision")
    receipt_p.add_argument(
        "--source-dirty",
        type=_parse_bool,
        default=None,
        help="whether the working tree had uncommitted changes (true|false)",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    runner: CommandRunner | None = None,
    machine_id_path: Path | None = None,
) -> int:
    """CLI entry point for snapshot, sample, and receipt."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "snapshot":
            doc = build_snapshot(
                artifact_paths=args.path,
                flags_json=args.flags_json,
                label=args.label,
                gpu_index=args.gpu,
                runner=runner,
                machine_id_path=machine_id_path,
            )
            _write_json(args.out, doc)
            return 0

        if args.command == "sample":
            api_key = read_api_key(args.key_file)
            rows = run_sampler(
                port=args.port,
                interval=args.interval,
                duration=args.duration,
                gpu_index=args.gpu,
                runner=runner,
                api_key=api_key,
                key_file=args.key_file,
            )
            _write_json(args.out, rows)
            print(
                f"sampled {len(rows)} row(s) to {args.out}; "
                "the lane does not export an in-flight gauge (inflight is null)",
                file=sys.stderr,
            )
            return 0

        if args.command == "requests":
            api_key = read_api_key(args.key_file)
            doc = fetch_requests_window(
                port=args.port,
                since=args.since,
                api_key=api_key,
                key_file=args.key_file,
            )
            _write_json(args.out, doc)
            return 0

        if args.command == "receipt":
            snapshot = _load_json_file(args.snapshot, "snapshot")
            arm = _load_json_file(args.arm, "arm")
            if not isinstance(snapshot, dict):
                raise TelemetryError(
                    f"snapshot {args.snapshot} must be a JSON object "
                    f"(got {type(snapshot).__name__})"
                )
            if not isinstance(arm, dict):
                raise TelemetryError(
                    f"arm {args.arm} must be a JSON object (got {type(arm).__name__})"
                )
            non_claims: list[str] = []
            if args.non_claims_file is not None:
                loaded_nc = _load_json_file(args.non_claims_file, "non-claims file")
                if not isinstance(loaded_nc, list):
                    raise TelemetryError(
                        f"non-claims file {args.non_claims_file} must be a JSON list"
                    )
                non_claims = loaded_nc

            receipt = build_receipt(
                snapshot=snapshot,
                arm=arm,
                metric=args.metric,
                control_id=args.control_id,
                non_claims=non_claims,
                prompt_shape=args.prompt_shape,
                operator=args.operator,
                source_revision=args.source_revision,
                source_dirty=args.source_dirty,
            )
            problems = measurement_receipt.validate_receipt(receipt)
            if problems:
                for problem in problems:
                    print(f"FAIL: {problem}")
                return 1
            _write_json(args.out, receipt)
            print("PASS")
            return 0
    except TelemetryError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
