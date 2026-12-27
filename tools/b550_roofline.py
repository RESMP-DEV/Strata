#!/usr/bin/env python3
"""Roofline and bottleneck estimator for B550 dual-GPU serving telemetry.

Replaces hand arithmetic over one-second GPU telemetry and clock-sweep summaries.
It estimates link ratios, VRAM decode floors, inverse-clock fits, lane
contention ratios, and serial-lane ceilings strictly from recorded input points,
and proves nothing about any unmeasured configuration.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

MS_PER_SECOND = 1000.0
MB_PER_GB = 1000.0
BYTES_PER_GB = 1_000_000_000.0
PCIE_MB_PER_TOK_ROUNDING_TOL = 0.01
MIN_DISTINCT_CLOCKS = 2
MIN_TWO_AXIS_POINTS = 3
DEFAULT_REF_MEM_MHZ = 10251.0
SINGULAR_PIVOT_TOL = 1e-12

TOP_LEVEL_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"hardware", "geometry", "prefill_points", "decode_points", "concurrency_points"}
)
TOP_LEVEL_ALLOWED_KEYS: frozenset[str] = TOP_LEVEL_REQUIRED_KEYS | {"sources"}

HARDWARE_KEYS: frozenset[str] = frozenset({"vram_triad_GBps", "h2d_GBps"})
H2D_KEYS: frozenset[str] = frozenset({"A", "B"})

GEOMETRY_KEYS: frozenset[str] = frozenset(
    {
        "layers",
        "top_k",
        "expert_slot_bytes",
        "dense_bytes",
        "native_dense_bytes",
        "gdn_state_bytes",
        "kv_cell_bytes_per_layer",
        "qsa_layers",
        "kv_block_tokens",
        "indexer_bytes_per_block",
        "kv_context_cap",
    }
)

PREFILL_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "card",
        "prompt_tokens",
        "prefill_tok_s",
        "pcie_rx_MB_s_busy",
        "pcie_MB_per_prefill_token",
        "sm_clock_mhz",
        "other_lane",
    }
)
#: Optional per-point clocks: the memory clock a locked-memory cell ran at, and the
#: lane's host-thread placement.
PREFILL_KEYS: frozenset[str] = PREFILL_REQUIRED_KEYS | {
    "mem_clock_mhz",
    "fit_two_axis",
    "sm_clock_mhz_mean",
    "sm_clock_locked",
    "power_limit_w",
}

DECODE_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "name",
        "card",
        "context_tokens",
        "decode_ms_tok",
        "hit_rate",
        "pcie_share",
        "sm_clock_mhz",
        "other_lane",
        "mem_busy_pct",
        "power_w_mean",
    }
)
DECODE_KEYS: frozenset[str] = DECODE_REQUIRED_KEYS | {
    "host_core",
    "mem_clock_mhz",
    "fit_two_axis",
    "sm_clock_mhz_mean",
    "sm_clock_locked",
    "power_limit_w",
}
DEFAULT_HOST_CORE = "default"

CONCURRENCY_KEYS: frozenset[str] = frozenset({"name", "concurrency", "output_tok_s", "notes"})

VALID_CARDS: frozenset[str] = frozenset({"A", "B"})
VALID_LANE_STATES: frozenset[str] = frozenset({"idle", "busy"})


class RooflineError(ValueError):
    """Raised when an input document or estimator argument fails validation."""


def _is_number(value: Any) -> bool:
    """Return True if value is a finite int or float (and not a bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _require_dict(obj: Any, where: str) -> dict[str, Any]:
    """Validate that obj is a JSON object."""
    if not isinstance(obj, dict):
        raise RooflineError(f"{where} must be a JSON object (got {type(obj).__name__})")
    return obj


def _require_list(obj: Any, where: str) -> list[Any]:
    """Validate that obj is a JSON array."""
    if not isinstance(obj, list):
        raise RooflineError(f"{where} must be a JSON array (got {type(obj).__name__})")
    return obj


def _check_keys(
    obj: dict[str, Any],
    required: frozenset[str],
    where: str,
    allowed: frozenset[str] | None = None,
) -> None:
    """Reject missing required keys and unknown keys."""
    valid = allowed if allowed is not None else required
    keys = set(obj.keys())
    missing = sorted(required - keys)
    if missing:
        raise RooflineError(f"{where} missing required key(s): {', '.join(missing)}")
    unknown = sorted(keys - valid)
    if unknown:
        raise RooflineError(f"{where} has unknown key(s): {', '.join(unknown)}")


def _require_nonempty_str(value: Any, where: str) -> str:
    """Validate that value is a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise RooflineError(f"{where} must be a non-empty string (got {value!r})")
    return value


def _require_str(value: Any, where: str) -> str:
    """Validate that value is a string (possibly empty)."""
    if not isinstance(value, str):
        raise RooflineError(f"{where} must be a string (got {value!r})")
    return value


def _require_number(
    value: Any,
    where: str,
    *,
    allow_none: bool = False,
    strictly_positive: bool = False,
) -> float | None:
    """Validate a finite non-negative (or strictly positive) number."""
    if value is None:
        if allow_none:
            return None
        raise RooflineError(f"{where} must be a number (got null)")
    if not _is_number(value):
        raise RooflineError(f"{where} must be a finite number (got {value!r})")
    num = float(value)
    if num < 0.0:
        raise RooflineError(f"{where} must not be negative (got {value!r})")
    if strictly_positive and num <= 0.0:
        raise RooflineError(f"{where} must be positive (got {value!r})")
    return num


def _require_choice(value: Any, choices: frozenset[str], where: str) -> str:
    """Validate that value is one of the allowed string choices."""
    if not isinstance(value, str) or value not in choices:
        allowed = ", ".join(sorted(choices))
        raise RooflineError(f"{where} must be one of {allowed} (got {value!r})")
    return value


def validate_input(doc: Any) -> dict[str, Any]:
    """Validate the complete input JSON schema and cross-field constraints."""
    root = _require_dict(doc, "root")
    _check_keys(root, TOP_LEVEL_REQUIRED_KEYS, "root", allowed=TOP_LEVEL_ALLOWED_KEYS)

    hw = _require_dict(root["hardware"], "hardware")
    _check_keys(hw, HARDWARE_KEYS, "hardware")
    _require_number(hw["vram_triad_GBps"], "hardware.vram_triad_GBps", strictly_positive=True)
    h2d = _require_dict(hw["h2d_GBps"], "hardware.h2d_GBps")
    _check_keys(h2d, H2D_KEYS, "hardware.h2d_GBps")
    for card in sorted(H2D_KEYS):
        _require_number(h2d[card], f"hardware.h2d_GBps.{card}", strictly_positive=True)

    geom = _require_dict(root["geometry"], "geometry")
    _check_keys(geom, GEOMETRY_KEYS, "geometry")
    for key in sorted(GEOMETRY_KEYS):
        _require_number(
            geom[key],
            f"geometry.{key}",
            allow_none=(key == "native_dense_bytes"),
        )

    prefill_points = _require_list(root["prefill_points"], "prefill_points")
    for idx, raw_pt in enumerate(prefill_points):
        where = f"prefill_points[{idx}]"
        pt = _require_dict(raw_pt, where)
        _check_keys(pt, PREFILL_REQUIRED_KEYS, where, allowed=PREFILL_KEYS)
        name = _require_nonempty_str(pt["name"], f"{where}.name")
        _require_choice(pt["card"], VALID_CARDS, f"{where} ({name}).card")
        _require_number(pt["prompt_tokens"], f"{where} ({name}).prompt_tokens")
        rate = _require_number(
            pt["prefill_tok_s"], f"{where} ({name}).prefill_tok_s", strictly_positive=True
        )
        rx = _require_number(pt["pcie_rx_MB_s_busy"], f"{where} ({name}).pcie_rx_MB_s_busy")
        stored = _require_number(
            pt["pcie_MB_per_prefill_token"],
            f"{where} ({name}).pcie_MB_per_prefill_token",
            strictly_positive=True,
        )
        _require_number(
            pt["sm_clock_mhz"],
            f"{where} ({name}).sm_clock_mhz",
            allow_none=True,
            strictly_positive=True,
        )
        _require_choice(pt["other_lane"], VALID_LANE_STATES, f"{where} ({name}).other_lane")
        if "mem_clock_mhz" in pt:
            _require_number(
                pt["mem_clock_mhz"],
                f"{where} ({name}).mem_clock_mhz",
                strictly_positive=True,
                allow_none=True,
            )
        if "fit_two_axis" in pt and not isinstance(pt["fit_two_axis"], bool):
            raise RooflineError(f"{where} ({name}).fit_two_axis must be true or false")
        _check_optional_clock_fields(pt, where, name)

        assert rate is not None and rx is not None and stored is not None
        recomputed = rx / rate
        diff = abs(recomputed - stored)
        if diff > PCIE_MB_PER_TOK_ROUNDING_TOL:
            raise RooflineError(
                f"{where} ({name}): pcie_MB_per_prefill_token={stored} differs from "
                f"pcie_rx_MB_s_busy / prefill_tok_s={recomputed:.6f} by {diff:.6f} MB "
                f"(max allowed {PCIE_MB_PER_TOK_ROUNDING_TOL})"
            )

    decode_points = _require_list(root["decode_points"], "decode_points")
    for idx, raw_pt in enumerate(decode_points):
        where = f"decode_points[{idx}]"
        pt = _require_dict(raw_pt, where)
        _check_keys(pt, DECODE_REQUIRED_KEYS, where, allowed=DECODE_KEYS)
        name = _require_nonempty_str(pt["name"], f"{where}.name")
        _require_choice(pt["card"], VALID_CARDS, f"{where} ({name}).card")
        if "host_core" in pt:
            _require_nonempty_str(pt["host_core"], f"{where} ({name}).host_core")
        _require_number(pt["context_tokens"], f"{where} ({name}).context_tokens")
        _require_number(
            pt["decode_ms_tok"], f"{where} ({name}).decode_ms_tok", strictly_positive=True
        )
        _require_number(pt["hit_rate"], f"{where} ({name}).hit_rate")
        _require_number(pt["pcie_share"], f"{where} ({name}).pcie_share")
        _require_number(
            pt["sm_clock_mhz"],
            f"{where} ({name}).sm_clock_mhz",
            allow_none=True,
            strictly_positive=True,
        )
        _require_choice(pt["other_lane"], VALID_LANE_STATES, f"{where} ({name}).other_lane")
        if "mem_clock_mhz" in pt:
            _require_number(
                pt["mem_clock_mhz"],
                f"{where} ({name}).mem_clock_mhz",
                strictly_positive=True,
                allow_none=True,
            )
        if "fit_two_axis" in pt and not isinstance(pt["fit_two_axis"], bool):
            raise RooflineError(f"{where} ({name}).fit_two_axis must be true or false")
        _check_optional_clock_fields(pt, where, name)
        _require_number(pt["mem_busy_pct"], f"{where} ({name}).mem_busy_pct", allow_none=True)
        _require_number(pt["power_w_mean"], f"{where} ({name}).power_w_mean", allow_none=True)

    conc_points = _require_list(root["concurrency_points"], "concurrency_points")
    for idx, raw_pt in enumerate(conc_points):
        where = f"concurrency_points[{idx}]"
        pt = _require_dict(raw_pt, where)
        _check_keys(pt, CONCURRENCY_KEYS, where)
        name = _require_nonempty_str(pt["name"], f"{where}.name")
        _require_number(pt["concurrency"], f"{where} ({name}).concurrency", strictly_positive=True)
        _require_number(pt["output_tok_s"], f"{where} ({name}).output_tok_s")
        _require_str(pt["notes"], f"{where} ({name}).notes")

    return root


def prefill_link(point: dict[str, Any], h2d_gbps: float) -> dict[str, Any]:
    """Compute link_rate_tok_s and link_ratio for one prefill point."""
    if not _is_number(h2d_gbps) or float(h2d_gbps) <= 0.0:
        raise RooflineError(f"h2d_GBps must be positive (got {h2d_gbps!r})")
    pcie_mb_tok = float(point["pcie_MB_per_prefill_token"])
    prefill_tok_s = float(point["prefill_tok_s"])
    link_rate_tok_s = float(h2d_gbps) * MB_PER_GB / pcie_mb_tok
    link_ratio = prefill_tok_s / link_rate_tok_s
    return {
        "name": point["name"],
        "card": point["card"],
        "prompt_tokens": point["prompt_tokens"],
        "prefill_tok_s": prefill_tok_s,
        "pcie_rx_MB_s_busy": float(point["pcie_rx_MB_s_busy"]),
        "pcie_MB_per_prefill_token": pcie_mb_tok,
        "sm_clock_mhz": point["sm_clock_mhz"],
        "mem_clock_mhz": point.get("mem_clock_mhz"),
        "other_lane": point["other_lane"],
        "h2d_GBps": float(h2d_gbps),
        "link_rate_tok_s": link_rate_tok_s,
        "link_ratio": link_ratio,
    }


def _check_optional_clock_fields(pt: dict[str, Any], where: str, name: str) -> None:
    """Validate the optional observed-clock fields a point may carry."""
    if "sm_clock_mhz_mean" in pt:
        _require_number(
            pt["sm_clock_mhz_mean"],
            f"{where} ({name}).sm_clock_mhz_mean",
            strictly_positive=True,
            allow_none=True,
        )
    if "sm_clock_locked" in pt and not isinstance(pt["sm_clock_locked"], bool):
        raise RooflineError(f"{where} ({name}).sm_clock_locked must be true or false")
    if "power_limit_w" in pt:
        _require_number(
            pt["power_limit_w"],
            f"{where} ({name}).power_limit_w",
            strictly_positive=True,
            allow_none=True,
        )


def decode_floor(
    point: dict[str, Any],
    geometry: dict[str, Any],
    vram_triad_gbps: float,
) -> dict[str, Any]:
    """Compute VRAM traffic bytes per decoded token, floor_ms, and achieved_fraction."""
    if not _is_number(vram_triad_gbps) or float(vram_triad_gbps) <= 0.0:
        raise RooflineError(f"vram_triad_GBps must be positive (got {vram_triad_gbps!r})")

    context_tokens = float(point["context_tokens"])
    context_cells = min(context_tokens, float(geometry["kv_context_cap"]))
    native_raw = geometry["native_dense_bytes"]
    lower_bound = native_raw is None
    native_dense_bytes = 0.0 if lower_bound else float(native_raw)

    expert_bytes = (
        float(point["hit_rate"])
        * (1.0 - float(point["pcie_share"]))
        * float(geometry["layers"])
        * float(geometry["top_k"])
        * float(geometry["expert_slot_bytes"])
    )
    # KV reads stop at the selection window; the indexer keeps scanning the whole context, one
    # pooled key
    # (indexer_bytes_per_block) per kv_block_tokens cells, per QSA layer.
    kv_bytes = (
        context_cells * float(geometry["kv_cell_bytes_per_layer"]) * float(geometry["qsa_layers"])
    )
    indexer_bytes = (
        (math.floor(context_tokens / float(geometry["kv_block_tokens"])) + 1.0)
        * float(geometry["indexer_bytes_per_block"])
        * float(geometry["qsa_layers"])
    )
    total_bytes = (
        expert_bytes
        + float(geometry["dense_bytes"])
        + native_dense_bytes
        + float(geometry["gdn_state_bytes"])
        + kv_bytes
        + indexer_bytes
    )

    floor_ms = total_bytes / (float(vram_triad_gbps) * BYTES_PER_GB) * MS_PER_SECOND
    measured_ms = float(point["decode_ms_tok"])
    achieved_fraction = floor_ms / measured_ms
    return {
        "name": point["name"],
        "card": point["card"],
        "context_tokens": point["context_tokens"],
        "context_cells": context_cells,
        "decode_ms_tok": measured_ms,
        "bytes_per_token": total_bytes,
        "floor_ms": floor_ms,
        "achieved_fraction": achieved_fraction,
        "lower_bound": lower_bound,
        "other_lane": point["other_lane"],
        "sm_clock_mhz": point["sm_clock_mhz"],
        "mem_clock_mhz": point.get("mem_clock_mhz"),
        "mem_busy_pct": point["mem_busy_pct"],
        "power_w_mean": point["power_w_mean"],
    }


def predict_clock_ms(fit: dict[str, Any], clock_mhz: float) -> float:
    """Evaluate a fitted t(f) = a + b / f model at clock_mhz."""
    if not _is_number(clock_mhz) or float(clock_mhz) <= 0.0:
        raise RooflineError(f"clock_mhz must be positive (got {clock_mhz!r})")
    return float(fit["a_ms"]) + float(fit["b_ms_mhz"]) / float(clock_mhz)


def clock_fit(
    points: list[dict[str, Any]],
    ref_clock_mhz: float | None = None,
) -> dict[str, Any]:
    """Least-squares fit t(f) = a + b / f over locked-clock decode points."""
    valid = [pt for pt in points if pt.get("sm_clock_mhz") is not None]
    clocks = [float(pt["sm_clock_mhz"]) for pt in valid]
    if len(set(clocks)) < MIN_DISTINCT_CLOCKS:
        raise RooflineError(
            f"clock_fit requires at least {MIN_DISTINCT_CLOCKS} distinct non-null clocks "
            f"(got {len(set(clocks))})"
        )

    xs = [1.0 / clk for clk in clocks]
    ys = [float(pt["decode_ms_tok"]) for pt in valid]
    n = len(valid)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    s_xx = sum((x - mean_x) ** 2 for x in xs)
    s_xy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    b_ms_mhz = s_xy / s_xx
    a_ms = mean_y - b_ms_mhz * mean_x

    f0 = float(ref_clock_mhz) if ref_clock_mhz is not None else max(clocks)
    if f0 <= 0.0:
        raise RooflineError(f"ref_clock_mhz must be positive (got {f0!r})")
    t_f0 = a_ms + b_ms_mhz / f0
    if t_f0 == 0.0:
        raise RooflineError("fitted decode time at reference clock is zero")
    compute_share = (b_ms_mhz / f0) / t_f0

    residuals: list[dict[str, Any]] = []
    for pt in valid:
        clk = float(pt["sm_clock_mhz"])
        measured = float(pt["decode_ms_tok"])
        predicted = a_ms + b_ms_mhz / clk
        residuals.append(
            {
                "name": pt["name"],
                "sm_clock_mhz": pt["sm_clock_mhz"],
                "measured_ms": measured,
                "predicted_ms": predicted,
                "residual_ms": measured - predicted,
            }
        )

    return {
        "n_points": n,
        "distinct_clocks_mhz": sorted(set(clocks)),
        "a_ms": a_ms,
        "b_ms_mhz": b_ms_mhz,
        "ref_clock_mhz": f0,
        "compute_share": compute_share,
        "residuals": residuals,
    }


def _extract_time_ms(point: dict[str, Any]) -> float:
    """Extract measured time in milliseconds from a decode, prefill, or synthetic point."""
    name = point.get("name", "<unnamed>")
    if "decode_ms_tok" in point:
        val = _require_number(
            point["decode_ms_tok"],
            f"{name}.decode_ms_tok",
            strictly_positive=True,
        )
        assert val is not None
        return val
    if "prefill_tok_s" in point and "prompt_tokens" in point:
        tokens = _require_number(
            point["prompt_tokens"],
            f"{name}.prompt_tokens",
            strictly_positive=True,
        )
        rate = _require_number(
            point["prefill_tok_s"],
            f"{name}.prefill_tok_s",
            strictly_positive=True,
        )
        assert tokens is not None and rate is not None
        return MS_PER_SECOND * tokens / rate
    if "measured_ms" in point:
        val = _require_number(
            point["measured_ms"],
            f"{name}.measured_ms",
            strictly_positive=True,
        )
        assert val is not None
        return val
    raise RooflineError(
        f"point {name!r} has neither decode_ms_tok, (prompt_tokens, prefill_tok_s), nor measured_ms"
    )


def _solve_linear_3x3(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve a 3x3 linear system using Gaussian elimination with partial pivoting."""
    aug = [matrix[row][:] + [rhs[row]] for row in range(3)]
    for col in range(3):
        pivot_row = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) <= SINGULAR_PIVOT_TOL:
            raise RooflineError("two_axis_fit normal equations are singular")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot_val = aug[col][col]
        for row in range(col + 1, 3):
            factor = aug[row][col] / pivot_val
            for idx in range(col, 4):
                aug[row][idx] -= factor * aug[col][idx]

    sol = [0.0, 0.0, 0.0]
    for row in range(2, -1, -1):
        rem = aug[row][3] - sum(aug[row][col] * sol[col] for col in range(row + 1, 3))
        sol[row] = rem / aug[row][row]
    return sol


def _fit_clocks(pt: dict[str, Any]) -> tuple[float | None, float | None]:
    """The clocks a point's model uses: the locked SM clock, else the mean it ran at."""
    sm = pt.get("sm_clock_mhz")
    if sm is None:
        sm = pt.get("sm_clock_mhz_mean")
    return sm, pt.get("mem_clock_mhz")


def two_axis_fit(
    points: list[dict[str, Any]],
    ref_sm_mhz: float | None = None,
    ref_mem_mhz: float | None = None,
) -> dict[str, Any]:
    """Ordinary least-squares fit t = a + b / f_sm + c / f_mem over dual-clock points."""
    valid: list[tuple[dict[str, Any], float, float, float]] = []
    excluded_points = 0
    for pt in points:
        raw_sm = pt.get("sm_clock_mhz")
        if raw_sm is None:
            # a cell whose SM clock was not locked carries the mean clock it actually ran at
            raw_sm = pt.get("sm_clock_mhz_mean")
        raw_mem = pt.get("mem_clock_mhz")
        if raw_sm is None or raw_mem is None:
            excluded_points += 1
            continue
        name = pt.get("name", "<unnamed>")
        sm = _require_number(raw_sm, f"{name}.sm_clock_mhz", strictly_positive=True)
        mem = _require_number(raw_mem, f"{name}.mem_clock_mhz", strictly_positive=True)
        assert sm is not None and mem is not None
        t_ms = _extract_time_ms(pt)
        valid.append((pt, sm, mem, t_ms))

    if len(valid) < MIN_TWO_AXIS_POINTS:
        raise RooflineError(
            f"two_axis_fit requires at least {MIN_TWO_AXIS_POINTS} points with non-null "
            f"sm_clock_mhz and mem_clock_mhz (got {len(valid)}, excluded {excluded_points})"
        )

    distinct_sm = {sm for _, sm, _, _ in valid}
    distinct_mem = {mem for _, _, mem, _ in valid}
    if len(distinct_sm) < MIN_DISTINCT_CLOCKS or len(distinct_mem) < MIN_DISTINCT_CLOCKS:
        raise RooflineError(
            f"two_axis_fit requires >= {MIN_DISTINCT_CLOCKS} distinct SM and memory clocks "
            f"(got {len(distinct_sm)} SM, {len(distinct_mem)} memory; "
            f"excluded {excluded_points} null-clock point(s))"
        )

    # Scale inverse clocks to GHz^-1 (1000 / MHz) so the 3x3 normal matrix is well-conditioned.
    rows = [(1.0, MS_PER_SECOND / sm, MS_PER_SECOND / mem) for _, sm, mem, _ in valid]
    ys = [t_ms for _, _, _, t_ms in valid]
    xtx = [[sum(row[i] * row[j] for row in rows) for j in range(3)] for i in range(3)]
    xty = [sum(row[i] * y for row, y in zip(rows, ys, strict=True)) for i in range(3)]
    beta0, beta1, beta2 = _solve_linear_3x3(xtx, xty)
    a_ms = beta0
    b_ms_mhz = beta1 * MS_PER_SECOND
    c_ms_mhz = beta2 * MS_PER_SECOND

    if ref_sm_mhz is not None:
        checked_sm = _require_number(ref_sm_mhz, "ref_sm_mhz", strictly_positive=True)
        assert checked_sm is not None
        f_sm0 = checked_sm
    else:
        f_sm0 = max(distinct_sm)

    if ref_mem_mhz is not None:
        checked_mem = _require_number(ref_mem_mhz, "ref_mem_mhz", strictly_positive=True)
        assert checked_mem is not None
        f_mem0 = checked_mem
    else:
        f_mem0 = max(distinct_mem)

    fixed_ms = a_ms
    sm_scaled_ms = b_ms_mhz / f_sm0
    mem_scaled_ms = c_ms_mhz / f_mem0
    total_ms = fixed_ms + sm_scaled_ms + mem_scaled_ms
    if total_ms == 0.0:
        raise RooflineError("fitted time at reference clocks is zero")

    residuals: list[dict[str, Any]] = []
    for pt, sm, mem, measured in valid:
        predicted = a_ms + b_ms_mhz / sm + c_ms_mhz / mem
        residuals.append(
            {
                "name": pt.get("name", ""),
                "sm_clock_mhz": sm,
                "mem_clock_mhz": mem,
                "measured_ms": measured,
                "predicted_ms": predicted,
                "residual_ms": measured - predicted,
            }
        )

    return {
        "n_points": len(valid),
        "excluded_points": excluded_points,
        "distinct_sm_clocks_mhz": sorted(distinct_sm),
        "distinct_mem_clocks_mhz": sorted(distinct_mem),
        "a_ms": a_ms,
        "b_ms_mhz": b_ms_mhz,
        "c_ms_mhz": c_ms_mhz,
        "ref_sm_mhz": f_sm0,
        "ref_mem_mhz": f_mem0,
        "ref_model_ms": total_ms,
        "fixed_ms": fixed_ms,
        "sm_scaled_ms": sm_scaled_ms,
        "mem_scaled_ms": mem_scaled_ms,
        "fixed_share": fixed_ms / total_ms,
        "sm_share": sm_scaled_ms / total_ms,
        "mem_share": mem_scaled_ms / total_ms,
        "residuals": residuals,
    }


def contention(idle_point: dict[str, Any], busy_point: dict[str, Any]) -> dict[str, Any]:
    """Compute decode_ms_tok ratio (other lane busy / other lane idle) for a matched pair."""
    if idle_point.get("other_lane") != "idle" or busy_point.get("other_lane") != "busy":
        raise RooflineError(
            "contention requires one other_lane='idle' point and one other_lane='busy' point"
        )
    for key in ("card", "sm_clock_mhz"):
        if idle_point.get(key) != busy_point.get(key):
            raise RooflineError(
                f"contention pair {idle_point['name']} vs {busy_point['name']} differs on {key}: "
                f"{idle_point.get(key)!r} vs {busy_point.get(key)!r}"
            )
    if idle_point.get("host_core", DEFAULT_HOST_CORE) != busy_point.get(
        "host_core", DEFAULT_HOST_CORE
    ):
        raise RooflineError(
            f"contention pair {idle_point['name']} vs {busy_point['name']} differs on host_core: "
            f"{idle_point.get('host_core', DEFAULT_HOST_CORE)!r} vs "
            f"{busy_point.get('host_core', DEFAULT_HOST_CORE)!r}"
        )
    idle_ms = float(idle_point["decode_ms_tok"])
    busy_ms = float(busy_point["decode_ms_tok"])
    return {
        "card": idle_point["card"],
        "idle_name": idle_point["name"],
        "busy_name": busy_point["name"],
        "idle_ms_tok": idle_ms,
        "busy_ms_tok": busy_ms,
        "ratio": busy_ms / idle_ms,
        "host_core": idle_point.get("host_core", DEFAULT_HOST_CORE),
        "idle_context_tokens": idle_point["context_tokens"],
        "busy_context_tokens": busy_point["context_tokens"],
        "idle_hit_rate": idle_point["hit_rate"],
        "busy_hit_rate": busy_point["hit_rate"],
    }


def serial_lane(
    decode_ms_tok: float,
    concurrency_points: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute the serial-lane ceiling (1000 / decode_ms_tok) next to concurrency points."""
    if not _is_number(decode_ms_tok) or float(decode_ms_tok) <= 0.0:
        raise RooflineError(f"decode_ms_tok must be positive (got {decode_ms_tok!r})")
    ceiling_tok_s = MS_PER_SECOND / float(decode_ms_tok)
    rows = [
        {
            "name": pt["name"],
            "concurrency": pt["concurrency"],
            "output_tok_s": float(pt["output_tok_s"]),
            "serial_ceiling_tok_s": ceiling_tok_s,
            "notes": pt["notes"],
        }
        for pt in concurrency_points
    ]
    return {
        "decode_ms_tok": float(decode_ms_tok),
        "serial_ceiling_tok_s": ceiling_tok_s,
        "concurrency_points": rows,
    }


def estimate_all(
    doc: dict[str, Any],
    ref_sm_mhz: float | None = None,
    ref_mem_mhz: float | None = None,
) -> dict[str, Any]:
    """Validate doc and compute all six roofline estimator sections."""
    validated = validate_input(doc)
    if ref_sm_mhz is not None:
        _require_number(ref_sm_mhz, "ref_sm_mhz", strictly_positive=True)
    if ref_mem_mhz is not None:
        _require_number(ref_mem_mhz, "ref_mem_mhz", strictly_positive=True)
    hw = validated["hardware"]
    geom = validated["geometry"]
    h2d_map = hw["h2d_GBps"]
    vram_gbps = float(hw["vram_triad_GBps"])

    prefill_results = [
        prefill_link(pt, float(h2d_map[pt["card"]])) for pt in validated["prefill_points"]
    ]
    decode_results = [decode_floor(pt, geom, vram_gbps) for pt in validated["decode_points"]]

    # The one-axis fit holds the memory clock at the reference: a cell locked to another memory
    # clock belongs to the two-axis fit, not here.
    grouped_decode: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for pt in validated["decode_points"]:
        mem = pt.get("mem_clock_mhz")
        if mem is not None and float(mem) != float(ref_mem_mhz or DEFAULT_REF_MEM_MHZ):
            continue
        key = (str(pt["card"]), str(pt["other_lane"]))
        grouped_decode.setdefault(key, []).append(pt)

    clock_fits: list[dict[str, Any]] = []
    for (card, other_lane), group_pts in grouped_decode.items():
        clocks = {
            float(pt["sm_clock_mhz"]) for pt in group_pts if pt.get("sm_clock_mhz") is not None
        }
        if len(clocks) >= MIN_DISTINCT_CLOCKS:
            fit = clock_fit(group_pts)
            fit["card"] = card
            fit["other_lane"] = other_lane
            clock_fits.append(fit)

    # Contention pairs compare unlocked-clock cells only (a locked clock is its own
    # configuration) and pair a lane with itself under the same host-thread placement; serial
    # baselines use cells whose lane's host thread
    # was where the launch put it.
    unlocked = [pt for pt in validated["decode_points"] if pt.get("sm_clock_mhz") is None]
    contention_pairs: list[dict[str, Any]] = []
    for idle_pt in unlocked:
        if idle_pt["other_lane"] != "idle":
            continue
        for busy_pt in unlocked:
            if busy_pt["other_lane"] != "busy":
                continue
            if idle_pt["card"] == busy_pt["card"] and idle_pt.get(
                "host_core", DEFAULT_HOST_CORE
            ) == busy_pt.get("host_core", DEFAULT_HOST_CORE):
                contention_pairs.append(contention(idle_pt, busy_pt))

    serial_baselines: list[dict[str, Any]] = []
    for pt in unlocked:
        if (
            pt["other_lane"] != "idle"
            or pt.get("host_core", DEFAULT_HOST_CORE) != DEFAULT_HOST_CORE
        ):
            continue
        entry = serial_lane(float(pt["decode_ms_tok"]), validated["concurrency_points"])
        entry["name"] = pt["name"]
        entry["card"] = pt["card"]
        serial_baselines.append(entry)

    card_max_sm: dict[str, float] = {}
    for pt in validated["decode_points"] + validated["prefill_points"]:
        if pt.get("sm_clock_mhz") is not None:
            card = str(pt["card"])
            clk = float(pt["sm_clock_mhz"])
            if card not in card_max_sm or clk > card_max_sm[card]:
                card_max_sm[card] = clk

    two_axis_fits: list[dict[str, Any]] = []
    mode_sources = (
        ("decode", validated["decode_points"]),
        ("prefill", validated["prefill_points"]),
    )
    for mode, mode_pts in mode_sources:
        for card in sorted(VALID_CARDS):
            group_pts = [
                pt for pt in mode_pts if pt.get("card") == card and pt.get("fit_two_axis") is True
            ]
            if not group_pts:
                continue
            card_ref_sm = float(ref_sm_mhz) if ref_sm_mhz is not None else card_max_sm.get(card)
            card_ref_mem = float(ref_mem_mhz) if ref_mem_mhz is not None else DEFAULT_REF_MEM_MHZ
            try:
                fit = two_axis_fit(
                    group_pts,
                    ref_sm_mhz=card_ref_sm,
                    ref_mem_mhz=card_ref_mem,
                )
                two_axis_fits.append(
                    {
                        "card": card,
                        "mode": mode,
                        "status": "ok",
                        "n_total": len(group_pts),
                        **fit,
                    }
                )
            except RooflineError as exc:
                qualifying = [
                    pt
                    for pt in group_pts
                    if pt.get("sm_clock_mhz") is not None and pt.get("mem_clock_mhz") is not None
                ]
                two_axis_fits.append(
                    {
                        "card": card,
                        "mode": mode,
                        "status": "insufficient_data",
                        "n_total": len(group_pts),
                        "n_points": len(qualifying),
                        "excluded_points": len(group_pts) - len(qualifying),
                        "distinct_sm_clocks_mhz": sorted(
                            {float(pt["sm_clock_mhz"]) for pt in qualifying}
                        ),
                        "distinct_mem_clocks_mhz": sorted(
                            {float(pt["mem_clock_mhz"]) for pt in qualifying}
                        ),
                        "ref_sm_mhz": card_ref_sm,
                        "ref_mem_mhz": card_ref_mem,
                        "error": str(exc),
                    }
                )

    # Held-out check: a decode cell with both clocks that the fit did not use is predicted from
    # its card's fit, so the report shows where the additive model does not hold.
    decode_fits = {
        f["card"]: f for f in two_axis_fits if f.get("mode") == "decode" and f.get("status") == "ok"
    }
    two_axis_checks: list[dict[str, Any]] = []
    for pt in validated["decode_points"]:
        if pt.get("fit_two_axis") is True:
            continue
        sm, mem = _fit_clocks(pt)
        fit = decode_fits.get(str(pt["card"]))
        if sm is None or mem is None or fit is None:
            continue
        if float(mem) == float(fit["ref_mem_mhz"]):
            continue  # the same memory clock the fit was made at: not a joint point
        predicted = fit["a_ms"] + fit["b_ms_mhz"] / float(sm) + fit["c_ms_mhz"] / float(mem)
        measured = float(pt["decode_ms_tok"])
        two_axis_checks.append(
            {
                "name": pt["name"],
                "card": pt["card"],
                "sm_clock_mhz": float(sm),
                "mem_clock_mhz": float(mem),
                "measured_ms": measured,
                "predicted_ms": predicted,
                "residual_ms": measured - predicted,
                "residual_fraction": (measured - predicted) / predicted,
            }
        )

    return {
        "hardware": hw,
        "geometry": geom,
        "prefill_link": prefill_results,
        "decode_floor": decode_results,
        "clock_fit": clock_fits,
        "contention": contention_pairs,
        "serial_lane": serial_baselines,
        "two_axis_fit": two_axis_fits,
        "two_axis_check": two_axis_checks,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format the estimator report dictionary as plain text."""
    lines: list[str] = []
    hw = report["hardware"]
    geom = report["geometry"]
    lines.append("B550 Roofline Estimate (recorded-point summary; unmeasured configs not proven)")
    lines.append(
        f"Hardware: vram_triad={hw['vram_triad_GBps']} GB/s, "
        f"h2d A={hw['h2d_GBps']['A']} GB/s, B={hw['h2d_GBps']['B']} GB/s"
    )
    lines.append(
        f"Geometry: layers={geom['layers']}, top_k={geom['top_k']}, "
        f"native_dense_bytes={geom['native_dense_bytes']}, kv_context_cap={geom['kv_context_cap']}"
    )

    lines.append("")
    lines.append("1. prefill_link:")
    for row in report["prefill_link"]:
        clk = "boost" if row["sm_clock_mhz"] is None else f"{row['sm_clock_mhz']}MHz"
        lines.append(
            f"  {row['name']} (card {row['card']}, {row['other_lane']}, {clk}"
            + (f", mem {row['mem_clock_mhz']:.0f}MHz" if row.get("mem_clock_mhz") else "")
            + "): "
            f"measured={row['prefill_tok_s']:.1f} tok/s, "
            f"pcie={row['pcie_MB_per_prefill_token']:.4f} MB/tok, "
            f"link_rate={row['link_rate_tok_s']:.2f} tok/s, "
            f"link_ratio={row['link_ratio']:.5f}"
        )

    lines.append("")
    lines.append("2. decode_floor:")
    for row in report["decode_floor"]:
        bound_tag = "lower_bound(native_dense=null)" if row["lower_bound"] else "exact_inputs"
        clk = "boost" if row["sm_clock_mhz"] is None else f"{row['sm_clock_mhz']}MHz"
        lines.append(
            f"  {row['name']} (card {row['card']}, {row['other_lane']}, {clk}"
            + (f", mem {row['mem_clock_mhz']:.0f}MHz" if row.get("mem_clock_mhz") else "")
            + f", ctx={row['context_tokens']}->{row['context_cells']:.0f}): "
            f"bytes={row['bytes_per_token']:.0f}, floor={row['floor_ms']:.5f} ms, "
            f"measured={row['decode_ms_tok']:.3f} ms, "
            f"achieved={row['achieved_fraction']:.5f} [{bound_tag}]"
        )

    lines.append("")
    lines.append("3. clock_fit (t(f) = a + b / f):")
    if not report["clock_fit"]:
        lines.append("  (no group with >= 2 distinct locked clocks)")
    for fit in report["clock_fit"]:
        lines.append(
            f"  card {fit['card']} ({fit['other_lane']}, n={fit['n_points']}): "
            f"a={fit['a_ms']:.4f} ms, b={fit['b_ms_mhz']:.1f} ms*MHz, "
            f"compute_share@{fit['ref_clock_mhz']:.0f}MHz={fit['compute_share']:.4f}"
        )
        for res in fit["residuals"]:
            lines.append(
                f"    {res['name']} ({res['sm_clock_mhz']}MHz): "
                f"measured={res['measured_ms']:.3f} ms, "
                f"predicted={res['predicted_ms']:.3f} ms, "
                f"residual={res['residual_ms']:+.4f} ms"
            )

    lines.append("")
    lines.append("4. contention (other_lane busy / idle):")
    if not report["contention"]:
        lines.append("  (no matched idle/busy decode pairs)")
    for pair in report["contention"]:
        lines.append(
            f"  card {pair['card']}: {pair['busy_name']} ({pair['busy_ms_tok']:.3f} ms, "
            f"hit {pair['busy_hit_rate']:.3f}) / "
            f"{pair['idle_name']} ({pair['idle_ms_tok']:.3f} ms, "
            f"hit {pair['idle_hit_rate']:.3f}) = {pair['ratio']:.4f}x "
            f"[contexts {pair['busy_context_tokens']} vs {pair['idle_context_tokens']} tokens]"
        )

    lines.append("")
    lines.append("5. serial_lane (ceiling = 1000 / decode_ms_tok):")
    for base in report["serial_lane"]:
        lines.append(
            f"  baseline {base['name']} (card {base['card']}, {base['decode_ms_tok']:.3f} ms/tok): "
            f"ceiling={base['serial_ceiling_tok_s']:.2f} tok/s"
        )
        for pt in base["concurrency_points"]:
            lines.append(
                f"    {pt['name']} (C={pt['concurrency']}): "
                f"measured={pt['output_tok_s']:.2f} tok/s, "
                f"ceiling={pt['serial_ceiling_tok_s']:.2f} tok/s ({pt['notes']})"
            )

    lines.append("")
    lines.append("6. two_axis_fit (t = a + b / f_sm + c / f_mem):")
    lines.append(
        "  Note: SM-scaled and memory-scaled parts overlap in reality; this additive model "
        "splits the difference, and the shares are not independent."
    )
    two_axis_entries = report.get("two_axis_fit", [])
    if not two_axis_entries:
        lines.append("  (no fit_two_axis groups)")
    for fit in two_axis_entries:
        if fit.get("status") != "ok":
            ref_sm_str = f"{fit['ref_sm_mhz']:.0f}" if fit.get("ref_sm_mhz") is not None else "n/a"
            ref_mem_str = (
                f"{fit['ref_mem_mhz']:.0f}" if fit.get("ref_mem_mhz") is not None else "n/a"
            )
            lines.append(
                f"  card {fit['card']} ({fit['mode']}, total={fit['n_total']}, "
                f"qualifying={fit['n_points']}, excluded={fit['excluded_points']}, "
                f"ref={ref_sm_str}/{ref_mem_str}MHz): skipped ({fit['error']})"
            )
            continue
        lines.append(
            f"  card {fit['card']} ({fit['mode']}, n={fit['n_points']}, "
            f"excluded={fit['excluded_points']}): "
            f"a={fit['a_ms']:.4f} ms, b={fit['b_ms_mhz']:.1f} ms*MHz, "
            f"c={fit['c_ms_mhz']:.1f} ms*MHz"
        )
        lines.append(
            f"    ref {fit['ref_sm_mhz']:.0f}/{fit['ref_mem_mhz']:.0f}MHz: "
            f"model={fit['ref_model_ms']:.3f} ms, "
            f"fixed={fit['fixed_ms']:.3f} ms ({fit['fixed_share'] * 100:.1f}%), "
            f"sm={fit['sm_scaled_ms']:.3f} ms ({fit['sm_share'] * 100:.1f}%), "
            f"mem={fit['mem_scaled_ms']:.3f} ms ({fit['mem_share'] * 100:.1f}%)"
        )
        for res in fit["residuals"]:
            lines.append(
                f"    {res['name']} (sm={res['sm_clock_mhz']:.0f}MHz, "
                f"mem={res['mem_clock_mhz']:.0f}MHz): "
                f"measured={res['measured_ms']:.3f} ms, "
                f"predicted={res['predicted_ms']:.3f} ms, "
                f"residual={res['residual_ms']:+.4f} ms"
            )

    checks = report.get("two_axis_check") or []
    if checks:
        lines.append("  Held-out decode cells against their card's additive fit:")
        worst = max(abs(c["residual_fraction"]) for c in checks)
        lines.append(
            f"    largest absolute residual {worst * 100:.1f} percent; the single-axis fits are "
            "sensitivities, not budgets that add at joint clock points"
        )
        for chk in checks:
            lines.append(
                f"    {chk['name']} (sm={chk['sm_clock_mhz']:.0f}MHz, "
                f"mem={chk['mem_clock_mhz']:.0f}MHz): "
                f"measured={chk['measured_ms']:.3f} ms, predicted={chk['predicted_ms']:.3f} ms, "
                f"residual={chk['residual_ms']:+.3f} ms "
                f"({chk['residual_fraction'] * 100:+.1f} percent)"
            )

    return "\n".join(lines)


def _load_json(path: Path) -> Any:
    """Load and parse JSON from path."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RooflineError(f"cannot read input file {path}: {exc}") from exc
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise RooflineError(f"input file {path} is not valid JSON: {exc}") from exc


def _build_parser() -> argparse.ArgumentParser:
    """Construct the CLI parser."""
    parser = argparse.ArgumentParser(
        prog="b550_roofline.py",
        description=(
            "Estimate link ratios, VRAM decode floors, clock fits, lane contention, "
            "and serial-lane ceilings from recorded B550 telemetry points."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    est = sub.add_parser(
        "estimate",
        help="validate an input JSON file and print the roofline report",
    )
    est.add_argument("--input", type=Path, required=True, help="path to input JSON file")
    est.add_argument("--json", action="store_true", help="print the report as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "estimate":
        try:
            doc = _load_json(args.input)
            report = estimate_all(doc)
        except RooflineError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_report(report))
        return 0
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
