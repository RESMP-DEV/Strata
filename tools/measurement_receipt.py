#!/usr/bin/env python3
"""Host-safe validator for Strata measurement receipts.

Contract:
  python3 tools/measurement_receipt.py validate --receipt <r.json>
  python3 tools/measurement_receipt.py verify-pair --control <c.json> --treatment <t.json>
  python3 tools/measurement_receipt.py verdict --control <c.json> --treatment <t.json>
      [--method paired|unpaired]

Every subcommand reads JSON receipts and prints a plain-text report, or a JSON
report with --json. Exit 0 means the receipt, the pair, or the verdict is
acceptable; exit 1 means the input was refused, and the refusal names every
missing field, every ill-typed field, or every mismatched field with both
values.

Why this exists: the corpus compared published serving numbers without a
common provenance record, so a 0.746 full range was used as a noise band,
single-rep trials were ranked, and baselines drifted between files. A
measurement counts only when its receipt is complete, a comparison counts only
when both arms are a valid pair, and a verdict below two standard errors must
say it is not resolvable.

The required field list is the comparability matrix of docs/architecture.md, as
enumerated by the protocol's rule 1 in
evidence/measurement-validity-2026-12-10.json.

The dispersion constants are not invented here: d2(3)=1.693 and d2(5)=2.326
come from the resolvability method recorded in
evidence/measurement-validity-2026-12-10.json, and the paired and unpaired
two-standard-error bars are the two estimators that same method records.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "strata-measurement-receipt-v1"
SCHEMA_VERSION = 1

STR = "str"
INT = "int"
NUM = "number"
BOOL = "bool"
STR_LIST = "list[str]"

#: The required receipt fields, in the order the protocol's rule 1 lists them
#: (evidence/measurement-validity-2026-12-10.json, protocol rule 1). That list
#: spells the flags field "engine_flags (resolved)"; the key here is
#: "engine_flags" and the field carries the resolved flags.
REQUIRED_FIELDS: dict[str, str] = {
    "schema": STR,
    "schema_version": INT,
    "recorded_at": STR,
    "engine_sha256": STR,
    "engine_path": STR,
    "source_revision": STR,
    "source_dirty": BOOL,
    "model_artifact_sha256": STR,
    "model_name": STR,
    "quantization": STR,
    "engine_flags": STR_LIST,
    "host_machine_id_sha256": STR,
    "host_gpu_model": STR,
    "host_driver_version": STR,
    "host_pcie_gen": INT,
    "host_pcie_width": INT,
    "clock_sm_mhz": INT,
    "clock_mem_mhz": INT,
    "clock_pstate": STR,
    "thermal_gpu_c": NUM,
    "thermal_throttle_reasons": STR_LIST,
    "prompt_shape": STR,
    "prompt_tokens": INT,
    "completion_tokens": INT,
    "concurrency": INT,
    "reps": INT,
    "warmup": INT,
    "dispersion_statistic": STR,
    "dispersion_definition": STR,
    "dispersion_value": NUM,
    "dispersion_n": INT,
    "metric_name": STR,
    "metric_value": NUM,
    "metric_unit": STR,
    "control_receipt_id": STR,
    "non_claims": STR_LIST,
}

#: Fields that carry a SHA-256 digest, checked against the digest rule the
#: optimizer gate already enforces (tools/optimizer_gate.py, load_ready).
SHA256_FIELDS = ("engine_sha256", "model_artifact_sha256", "host_machine_id_sha256")

#: Integer fields that count something and cannot be zero.
POSITIVE_INTS = ("reps", "concurrency", "dispersion_n", "host_pcie_gen", "host_pcie_width")

#: Integer fields that count something and may be zero.
NONNEGATIVE_INTS = (
    "clock_sm_mhz",
    "clock_mem_mhz",
    "prompt_tokens",
    "completion_tokens",
    "warmup",
)

#: Metrics recorded in evidence/ that represent strictly positive physical
#: quantities (durations, latencies, throughputs, rates, bandwidths, IOPS,
#: perplexity) and must be greater than zero. Metrics that may legitimately be
#: zero (such as goodput or hit_rate) or negative (such as mean_nll_delta or
#: signed differences) are excluded so they are not over-constrained.
POSITIVE_METRICS: frozenset[str] = frozenset(
    {
        "decode_ms_tok",
        "ms_per_token",
        "ms_per_token_decode",
        "ms_per_token_total",
        "ttft_ms",
        "ttft_p50_ms",
        "ttft_p95_ms",
        "ttft_p99_ms",
        "ttft_seconds",
        "ttft_p50_s",
        "ttft_p95_s",
        "short_ttft_ms",
        "long_ttft_ms",
        "itl_ms",
        "itl_p50_ms",
        "itl_p95_ms",
        "itl_p99_ms",
        "wall_ms",
        "engine_tok_s",
        "tok_s",
        "tok_s_total",
        "tok_s_decode",
        "output_tok_s",
        "decode_tok_s",
        "prompt_tok_s",
        "prefill_tok_s",
        "combined_tok_s",
        "aggregate_tok_s",
        "tier1_tok_s",
        "tier2_tok_s",
        "direct_prefill_tok_s",
        "direct_decode_tok_s",
        "ram_prefill_tok_s",
        "ram_decode_tok_s",
        "request_rate",
        "iops",
        "bandwidth_kib_s",
        "bandwidth_mib_s",
        "qd1_4k_randread_latency_us",
        "latency_us_mean",
        "perplexity",
        "ppl",
    }
)

#: Metrics recorded in evidence/ that represent bounded non-negative fractions
#: or divergences and may legitimately be zero, but cannot be negative.
NONNEGATIVE_METRICS: frozenset[str] = frozenset(
    {
        "goodput",
        "hit_rate",
        "l1_hit_rate",
        "cache_hit_rate",
        "kl",
        "kl_divergence",
    }
)

#: Tiny float comparison tolerance for checking that a carried dispersion_sd
#: equals sd_from_range(dispersion_value, dispersion_n). Recorded corpus SDs
#: are rounded to five decimal places (e.g. 0.746/2.326 = 0.320722... -> 0.32072,
#: relative delta 7.1e-6), matching the 1e-4 check in check_measurement_receipt.py.
RANGE_SD_REL_TOL = 1e-4
RANGE_SD_ABS_TOL = 1e-9

#: A max-minus-min value is a full range under any of these names. A range is
#: never a noise band.
RANGE_STATISTICS = frozenset({"range", "spread", "max-min", "full_range"})

#: The dispersion statistics a receipt may declare.
KNOWN_STATISTICS = RANGE_STATISTICS | {
    "standard_deviation",
    "standard_error",
    "coefficient_of_variation",
}

#: The d2 constants that are recorded in the corpus, and only those: the
#: resolvability method of evidence/measurement-validity-2026-12-10.json
#: records d2(3)=1.693 and d2(5)=2.326 and no other sample size.
D2: dict[int, float] = {3: 1.693, 5: 2.326}

#: The fields two arms must agree on, grouped by the reason they must agree.
#: completion_tokens is included because the comparability matrix in
#: docs/architecture.md (families A2 and A4) flags missing output-token
#: counts per request as a non-comparable gap across runs.
MATCHED_FIELDS: dict[str, tuple[str, ...]] = {
    "engine digest": ("engine_sha256",),
    "model digest": ("model_artifact_sha256", "model_name", "quantization"),
    "resolved flags": ("engine_flags",),
    "host identity": (
        "host_machine_id_sha256",
        "host_gpu_model",
        "host_driver_version",
        "host_pcie_gen",
        "host_pcie_width",
    ),
    "clock state": ("clock_sm_mhz", "clock_mem_mhz", "clock_pstate"),
    "thermal state": ("thermal_gpu_c", "thermal_throttle_reasons"),
    "workload": (
        "prompt_shape",
        "prompt_tokens",
        "completion_tokens",
        "concurrency",
        "warmup",
    ),
    "metric": ("metric_name", "metric_unit", "reps"),
}

#: The pairing fields of the protocol's rule 2: a common control id, one
#: session, and an alternating arm order.
PAIRING_FIELDS = ("receipt_id", "session_id", "arm_order")

#: The two-standard-error comparison methods supported by verdict.
KNOWN_METHODS = ("paired", "unpaired")


def _optimizer_gate() -> Any:
    """The optimizer gate module, loaded by path like tools/test_optimizer_gate.py does."""
    path = Path(__file__).resolve().parent / "optimizer_gate.py"
    spec = importlib.util.spec_from_file_location("optimizer_gate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: The optimizer gate module, loaded once. Its streaming hasher is the
#: repository's one hashing implementation, reused rather than a second
#: hashing routine being added here.
_GATE = _optimizer_gate()


def file_digest(path: Path) -> str:
    """The SHA-256 of a file, from the repository's one hashing implementation.

    tools/optimizer_gate.py exposes no public digest helper, so its streaming
    hasher is reused rather than a second hashing routine being added here.
    """
    return _GATE._sha256(path)


def sd_from_range(full_range: float, n: int) -> float:
    """The standard deviation estimated from a recorded full range: Range/d2(n).

    Only the sample sizes whose d2 constant the corpus records are accepted;
    any other n is refused rather than estimated from an unrecorded constant.
    """
    if n not in D2:
        recorded = ", ".join(str(size) for size in sorted(D2))
        raise ValueError(
            f"no recorded d2 constant for n={n}; the corpus records d2 for n={recorded}"
        )
    return full_range / D2[n]


def _is_text(value: Any) -> bool:
    """A non-empty string."""
    return isinstance(value, str) and bool(value.strip())


def _is_int(value: Any) -> bool:
    """An integer, not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """A finite number, not a boolean."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_str_list(value: Any) -> bool:
    """A list of strings."""
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


#: The type of each required field, and the predicate that checks it.
TYPE_CHECKS: dict[str, tuple[Any, str]] = {
    STR: (_is_text, "a non-empty string"),
    INT: (_is_int, "an integer"),
    NUM: (_is_number, "a finite number"),
    BOOL: (lambda value: isinstance(value, bool), "a boolean"),
    STR_LIST: (_is_str_list, "a list of strings"),
}


def _type_problem(name: str, kind: str, value: Any) -> str | None:
    """The problem with one field's type, or None when the type is right."""
    check, description = TYPE_CHECKS[kind]
    if not check(value):
        return f"field {name} must be {description} (got {value!r})"
    return None


def _dispersion_problems(receipt: dict[str, Any]) -> list[str]:
    """The dispersion rules: a full range is never a noise band."""
    problems: list[str] = []
    statistic = receipt.get("dispersion_statistic")
    key = statistic.strip().lower() if isinstance(statistic, str) and statistic.strip() else ""

    if "dispersion_sd" in receipt and receipt["dispersion_sd"] is not None:
        derived = receipt["dispersion_sd"]
        if not _is_number(derived):
            problems.append(f"field dispersion_sd must be a finite number (got {derived!r})")
        elif derived <= 0:
            problems.append(f"field dispersion_sd must be positive (got {derived!r})")

    if "dispersion_mean" in receipt and receipt["dispersion_mean"] is not None:
        mean = receipt["dispersion_mean"]
        if not _is_number(mean):
            problems.append(f"field dispersion_mean must be a finite number (got {mean!r})")
        elif mean < 0:
            problems.append(f"field dispersion_mean must not be negative (got {mean!r})")
        elif key == "coefficient_of_variation" and mean <= 0:
            problems.append(
                f"field dispersion_mean must be positive with dispersion_statistic "
                f"coefficient_of_variation (got {mean!r})"
            )

    band = receipt.get("noise_band")
    if band is not None and not _is_number(band):
        problems.append(f"field noise_band must be a finite number (got {band!r})")

    if not key:
        return problems
    if key not in KNOWN_STATISTICS:
        known = ", ".join(sorted(KNOWN_STATISTICS))
        problems.append(
            f"field dispersion_statistic {statistic!r} is not a known statistic: {known}"
        )
        return problems
    if key in RANGE_STATISTICS:
        derived = receipt.get("dispersion_sd")
        if "dispersion_sd" not in receipt or derived is None:
            problems.append(
                "field dispersion_statistic is a full range; a range is never a noise band, "
                "so the receipt must also carry the derived standard deviation in "
                "dispersion_sd"
            )
        disp_n = receipt.get("dispersion_n")
        if _is_int(disp_n):
            if disp_n not in D2:
                recorded = ", ".join(str(size) for size in sorted(D2))
                problems.append(
                    f"field dispersion_n must be one of {recorded} when dispersion_statistic "
                    f"is a full range (got {disp_n!r})"
                )
            else:
                disp_val = receipt.get("dispersion_value")
                if _is_number(disp_val) and disp_val > 0 and _is_number(derived) and derived > 0:
                    expected_sd = sd_from_range(float(disp_val), disp_n)
                    if not math.isclose(
                        float(derived),
                        expected_sd,
                        rel_tol=RANGE_SD_REL_TOL,
                        abs_tol=RANGE_SD_ABS_TOL,
                    ):
                        problems.append(
                            f"field dispersion_sd must equal sd_from_range({disp_val!r}, "
                            f"{disp_n})={expected_sd:.5f} (got {derived!r})"
                        )
    if key == "coefficient_of_variation":
        mean = receipt.get("dispersion_mean")
        if "dispersion_mean" not in receipt or mean is None:
            problems.append(
                "field dispersion_mean is required with dispersion_statistic "
                "coefficient_of_variation, because the coefficient is relative to the mean"
            )
    source = receipt.get("noise_band_source")
    if band is not None:
        source_key = source.strip().lower() if isinstance(source, str) else ""
        if key in RANGE_STATISTICS or source_key in RANGE_STATISTICS:
            problems.append("a range is never accepted as a noise band")
    return problems


def validate_receipt(receipt: Any) -> list[str]:
    """Every problem with the receipt, not only the first one.

    An empty list means the receipt is complete and well typed.
    """
    problems: list[str] = []
    if not isinstance(receipt, dict):
        return [f"receipt must be a JSON object (got {type(receipt).__name__})"]
    for name, kind in REQUIRED_FIELDS.items():
        if name not in receipt:
            problems.append(f"missing required field: {name}")
            continue
        problem = _type_problem(name, kind, receipt[name])
        if problem is not None:
            problems.append(problem)
    if receipt.get("schema") != SCHEMA:
        problems.append(f"field schema must be {SCHEMA!r} (got {receipt.get('schema')!r})")
    if receipt.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"field schema_version must be {SCHEMA_VERSION} (got {receipt.get('schema_version')!r})"
        )
    for name in SHA256_FIELDS:
        value = receipt.get(name)
        if isinstance(value, str) and not (
            len(value) == 64 and all(character in "0123456789abcdef" for character in value)
        ):
            problems.append(
                f"field {name} must be 64 lowercase hexadecimal characters (got {value!r})"
            )
    for name in POSITIVE_INTS:
        value = receipt.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value < 1:
            problems.append(f"field {name} must be at least 1 (got {value!r})")
    for name in NONNEGATIVE_INTS:
        value = receipt.get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value < 0:
            problems.append(f"field {name} must not be negative (got {value!r})")
    disp_val = receipt.get("dispersion_value")
    if _is_number(disp_val) and disp_val <= 0:
        problems.append(f"field dispersion_value must be positive (got {disp_val!r})")
    metric_val = receipt.get("metric_value")
    metric_name = receipt.get("metric_name")
    if _is_number(metric_val) and isinstance(metric_name, str) and metric_name.strip():
        metric_key = metric_name.strip().lower()
        if metric_key in POSITIVE_METRICS and metric_val <= 0:
            problems.append(
                f"field metric_value must be positive for metric {metric_name!r} "
                f"(got {metric_val!r})"
            )
        elif metric_key in NONNEGATIVE_METRICS and metric_val < 0:
            problems.append(
                f"field metric_value must not be negative for metric {metric_name!r} "
                f"(got {metric_val!r})"
            )
    problems.extend(_dispersion_problems(receipt))
    return problems


def _fail(problems: list[str], record: dict[str, Any]) -> dict[str, Any]:
    """A refusal record."""
    return {"ok": False, "problems": problems, **record}


def verify_pair(control: Any, treatment: Any) -> dict[str, Any]:
    """Check that the two arms are a valid pair.

    A pair is valid when both receipts validate, when they agree on the engine
    digest, the model digest, the resolved flags, the host identity, the clock
    state and the thermal state, and when they carry a common control id, one
    session, and an alternating arm order.
    """
    record: dict[str, Any] = {
        "control_id": None,
        "session_id": None,
        "arm_order": [],
    }
    problems: list[str] = []
    for label, receipt in (("control", control), ("treatment", treatment)):
        for problem in validate_receipt(receipt):
            problems.append(f"{label}: {problem}")
    if problems:
        return _fail(problems, record)
    for label, receipt in (("control", control), ("treatment", treatment)):
        for name in ("receipt_id", "session_id"):
            if name not in receipt:
                problems.append(f"{label}: missing pairing field: {name}")
            elif not _is_text(receipt[name]):
                problems.append(
                    f"{label}: field {name} must be a non-empty string (got {receipt[name]!r})"
                )
        if "arm_order" not in receipt:
            problems.append(f"{label}: missing pairing field: arm_order")
        elif not isinstance(receipt["arm_order"], list):
            problems.append(
                f"{label}: field arm_order must be a list (got {receipt['arm_order']!r})"
            )
    if _is_text(control.get("receipt_id")):
        record["control_id"] = control["receipt_id"]
    if _is_text(control.get("session_id")):
        record["session_id"] = control["session_id"]
    if isinstance(control.get("arm_order"), list):
        record["arm_order"] = list(control["arm_order"])
    if problems:
        return _fail(problems, record)
    control_id = control["receipt_id"]
    treatment_id = treatment["receipt_id"]
    session_id = control["session_id"]
    arm_order = control["arm_order"]
    treatment_arm_order = treatment["arm_order"]
    if treatment_id == control_id:
        problems.append(
            f"receipt_id must differ between control and treatment (both are {control_id!r})"
        )
    if treatment["session_id"] != session_id:
        problems.append(
            f"session_id mismatch: control={session_id!r}, treatment={treatment['session_id']!r}"
        )
    if treatment_arm_order != arm_order:
        problems.append(
            f"arm_order mismatch: control={arm_order!r}, treatment={treatment_arm_order!r}"
        )
    if not arm_order:
        problems.append(f"field arm_order must be a non-empty list (got {arm_order!r})")
    else:
        labels: set[str] = set()
        broken = False
        for entry in arm_order:
            if not isinstance(entry, str) or entry not in {"control", "treatment"}:
                problems.append(f"field arm_order names an unknown arm: {entry!r}")
                broken = True
                break
            labels.add(entry)
        if not broken:
            for index in range(1, len(arm_order)):
                if arm_order[index] == arm_order[index - 1]:
                    problems.append(
                        "field arm_order does not alternate: "
                        f"{arm_order!r} repeats {arm_order[index]!r}"
                    )
                    break
            if labels != {"control", "treatment"}:
                problems.append(f"field arm_order must name both arms: {arm_order!r}")
        expected_len = int(control["reps"]) + int(treatment["reps"])
        if len(arm_order) != expected_len:
            problems.append(
                f"field arm_order length must equal control reps + treatment reps "
                f"({expected_len}, got {len(arm_order)})"
            )
        elif not broken and (
            arm_order.count("control") != int(control["reps"])
            or arm_order.count("treatment") != int(treatment["reps"])
        ):
            problems.append(
                f"field arm_order counts (control={arm_order.count('control')}, "
                f"treatment={arm_order.count('treatment')}) must match arm reps "
                f"(control={control['reps']}, treatment={treatment['reps']})"
            )
    if control["control_receipt_id"] != control_id:
        problems.append(
            "control_receipt_id mismatch: control names "
            f"{control['control_receipt_id']!r} but its own receipt_id is {control_id!r}"
        )
    if treatment["control_receipt_id"] != control_id:
        problems.append(
            "control_receipt_id mismatch: control="
            f"{control_id!r}, treatment={treatment['control_receipt_id']!r}"
        )
    for group, names in MATCHED_FIELDS.items():
        for name in names:
            if control[name] != treatment[name]:
                problems.append(
                    f"{group} mismatch on {name}: control={control[name]!r}, "
                    f"treatment={treatment[name]!r}"
                )
    if problems:
        return _fail(problems, record)
    return {"ok": True, "problems": [], **record}


def _dispersion_of(receipt: dict[str, Any]) -> tuple[str, float]:
    """The dispersion statistic of one arm as (statistic_family, standard_deviation).

    Every supported statistic is converted to a per-run standard deviation so
    that the paired and Welch bars apply at the pair's rep count:
    - range / spread / max-min / full_range: carried dispersion_sd
    - standard_deviation: dispersion_value
    - standard_error: dispersion_value * sqrt(dispersion_n)
    - coefficient_of_variation: dispersion_value * dispersion_mean
    """
    statistic = receipt["dispersion_statistic"].strip().lower()
    value = float(receipt["dispersion_value"])
    if statistic in RANGE_STATISTICS:
        return "standard_deviation", float(receipt["dispersion_sd"])
    if statistic == "standard_deviation":
        return "standard_deviation", value
    if statistic == "standard_error":
        return "standard_error", value * math.sqrt(int(receipt["dispersion_n"]))
    if statistic == "coefficient_of_variation":
        return "coefficient_of_variation", value * float(receipt["dispersion_mean"])
    raise ValueError(f"unknown dispersion statistic {statistic!r}")


def _bar(control_sd: float, treatment_sd: float, reps: int, method: str) -> float:
    """The two-standard-error bar of the delta from per-arm standard deviations.

    From evidence/measurement-validity-2026-12-10.json:318:
    - paired: 2*SD/sqrt(n) (conservative max across arms if their SDs differ)
    - unpaired: the Welch bar 2*sqrt((SD_c^2 + SD_t^2)/n), which reduces to the
      unpaired equal-SD bar 2*SD*sqrt(2/n) when SD_c == SD_t.
    """
    if method == "paired":
        return max(
            2.0 * control_sd / math.sqrt(reps),
            2.0 * treatment_sd / math.sqrt(reps),
        )
    if method == "unpaired":
        return 2.0 * math.sqrt((control_sd**2 + treatment_sd**2) / reps)
    known = ", ".join(KNOWN_METHODS)
    raise ValueError(f"unknown method {method!r}: must be one of {known}")


def compute_verdict(control: Any, treatment: Any, method: str = "paired") -> dict[str, Any]:
    """The resolvability verdict of a pair.

    The default method is ``"paired"`` because ``verify_pair`` enforces the
    paired-run rule (same engine, model, flags, rig, clocks, thermals, one
    session, alternating arm order, and shared ``control_receipt_id``); pass
    ``method="unpaired"`` explicitly to apply the Welch unpaired bar from
    ``evidence/measurement-validity-2026-12-10.json:318``. An unknown method
    name is refused rather than defaulted.

    The pair is verified first. Then each arm's dispersion is converted to a
    per-run standard deviation (rescaling a recorded standard error by
    ``sqrt(dispersion_n)`` before forming the bar at ``reps``), the delta and
    two-standard-error bar are computed, and the verdict says whether the
    delta is resolvable at the recorded rep count.
    """
    if not isinstance(method, str) or method not in KNOWN_METHODS:
        known = ", ".join(KNOWN_METHODS)
        return {
            "ok": False,
            "problems": [f"field method must be one of {known} (got {method!r})"],
            "verdict": None,
        }
    pair = verify_pair(control, treatment)
    if not pair["ok"]:
        return {"ok": False, "problems": pair["problems"], "verdict": None}
    control_statistic, control_sd = _dispersion_of(control)
    treatment_statistic, treatment_sd = _dispersion_of(treatment)
    if control_statistic != treatment_statistic:
        return {
            "ok": False,
            "problems": [
                "dispersion statistic mismatch: control="
                f"{control['dispersion_statistic']!r}, treatment="
                f"{treatment['dispersion_statistic']!r}"
            ],
            "verdict": None,
        }
    reps = int(control["reps"])
    delta = float(treatment["metric_value"]) - float(control["metric_value"])
    bar = _bar(control_sd, treatment_sd, reps, method)
    resolvable = abs(delta) >= bar
    verdict = f"resolvable at {reps} reps" if resolvable else f"not resolvable at {reps} reps"
    return {
        "ok": resolvable,
        "problems": [] if resolvable else [verdict],
        "verdict": verdict,
        "metric_name": control["metric_name"],
        "metric_unit": control["metric_unit"],
        "control_value": float(control["metric_value"]),
        "treatment_value": float(treatment["metric_value"]),
        "delta": delta,
        "dispersion_statistic": control["dispersion_statistic"],
        "dispersion_value": float(control["dispersion_value"]),
        "dispersion_n": int(control["dispersion_n"]),
        "reps": reps,
        "method": method,
        "bar": bar,
    }


def _fixture_digest(label: str) -> str:
    """A fixture digest of a label, not of any engine binary or model file."""
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def recorded_pair() -> tuple[dict[str, Any], dict[str, Any]]:
    """The recorded KV-arm pair of 2026-12-10 as two receipts.

    The metric values, the rep count, the warmup count and the dispersion come
    from evidence/b550-optuna-and-kv-correction-2026-12-10.json: the baseline
    arm decoded 9.057 ms/token, the kv_grow arm 8.791 ms/token, both were 3
    reps after 2 warmups, and the recorded full range of 0.746 ms/token over
    5 baseline runs gives the standard deviation 0.746/2.326 = 0.32072.

    The provenance fields the corpus never recorded carry fixture values, and
    the receipt says so in its non_claims: this is a schema fixture, not a
    measurement.
    """
    base: dict[str, Any] = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "recorded_at": "2026-12-10T11:40:00Z",
        "engine_sha256": _fixture_digest("fixture-engine-binary"),
        "engine_path": "/opt/strata/bin/strata",
        "source_revision": "b80d18d26b30863f7f19671e3f3282ef751f3247",
        "source_dirty": False,
        "model_artifact_sha256": _fixture_digest("fixture-model-artifact"),
        "model_name": "Qwen3.8-Flash-Next",
        "quantization": "Q4_0",
        "engine_flags": ["--kv", "int8", "--kv-resident", "65536"],
        "host_machine_id_sha256": _fixture_digest("fixture-host-machine-id"),
        "host_gpu_model": "NVIDIA GeForce RTX 3090 Ti",
        "host_driver_version": "550.54.14",
        "host_pcie_gen": 4,
        "host_pcie_width": 16,
        "clock_sm_mhz": 1905,
        "clock_mem_mhz": 10251,
        "clock_pstate": "P0",
        "thermal_gpu_c": 59,
        "thermal_throttle_reasons": [],
        "prompt_shape": "chat",
        "prompt_tokens": 512,
        "completion_tokens": 128,
        "concurrency": 1,
        "reps": 3,
        "warmup": 2,
        "dispersion_statistic": "standard_deviation",
        "dispersion_definition": (
            "standard deviation of the 5-run baseline full range 0.746 ms/token "
            "divided by d2(5)=2.326"
        ),
        "dispersion_value": 0.32072,
        "dispersion_n": 5,
        "metric_name": "decode_ms_tok",
        "metric_unit": "ms/token",
        "session_id": "b550-kv-arms-2026-12-10",
        "arm_order": [
            "control",
            "treatment",
            "control",
            "treatment",
            "control",
            "treatment",
        ],
        "non_claims": [
            "This is a schema fixture built from the recorded 2026-12-10 KV-arm values; "
            "no engine, model, quantization or GPU was run to produce it, and the "
            "provenance fields the corpus never recorded carry fixture values."
        ],
    }
    control = dict(base)
    control["receipt_id"] = "kv-arms-control-2026-12-10"
    control["control_receipt_id"] = "kv-arms-control-2026-12-10"
    control["metric_value"] = 9.057
    treatment = dict(base)
    treatment["receipt_id"] = "kv-arms-treatment-2026-12-10"
    treatment["control_receipt_id"] = "kv-arms-control-2026-12-10"
    treatment["metric_value"] = 8.791
    return control, treatment


def load_receipt(path: Path) -> Any:
    """The JSON document of one receipt."""
    return json.loads(path.read_text(encoding="utf-8"))


def _report_validate(receipt: Any, path: Path, as_json: bool) -> int:
    """The validate subcommand."""
    problems = validate_receipt(receipt)
    report = {
        "schema": SCHEMA,
        "receipt": str(path),
        "passed": not problems,
        "problems": problems,
    }
    if as_json:
        print(json.dumps(report, indent=2))
    elif problems:
        for problem in problems:
            print(f"FAIL measurement-receipt: {path}: {problem}")
    else:
        print(f"PASS measurement-receipt: {path} is a complete receipt")
    return 1 if problems else 0


def _report_pair(
    control: Any, treatment: Any, control_path: Path, treatment_path: Path, as_json: bool
) -> int:
    """The verify-pair subcommand."""
    result = verify_pair(control, treatment)
    report = {
        "schema": SCHEMA,
        "control": str(control_path),
        "treatment": str(treatment_path),
        "passed": result["ok"],
        "control_id": result.get("control_id"),
        "session_id": result.get("session_id"),
        "arm_order": result.get("arm_order"),
        "problems": result["problems"],
    }
    if as_json:
        print(json.dumps(report, indent=2))
    elif result["ok"]:
        print(
            f"PASS measurement-receipt: {control_path} and {treatment_path} are a valid pair "
            f"(control id {result['control_id']}, session {result['session_id']}, "
            f"arm order {result['arm_order']})"
        )
    else:
        for problem in result["problems"]:
            print(f"FAIL measurement-receipt: {problem}")
    return 0 if result["ok"] else 1


def _report_verdict(
    control: Any,
    treatment: Any,
    method: str,
    as_json: bool,
) -> int:
    """The verdict subcommand."""
    result = compute_verdict(control, treatment, method)
    report = {"schema": SCHEMA, "method": method, **result}
    if as_json:
        print(json.dumps(report, indent=2))
    elif result.get("verdict") is None:
        for problem in result["problems"]:
            print(f"FAIL measurement-receipt: {problem}")
    else:
        print(f"metric: {result['metric_name']} ({result['metric_unit']})")
        print(f"control: {result['control_value']} {result['metric_unit']}")
        print(f"treatment: {result['treatment_value']} {result['metric_unit']}")
        print(f"delta: {result['delta']} {result['metric_unit']}")
        print(
            f"dispersion: {result['dispersion_statistic']} {result['dispersion_value']} "
            f"over {result['dispersion_n']} observations, {result['reps']} reps per arm"
        )
        print(f"2 SE bar ({method}): {result['bar']}")
        print(result["verdict"])
    return 0 if result["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    """The command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")

    validate = commands.add_parser("validate", help="check one receipt for completeness")
    validate.add_argument("--receipt", type=Path, required=True, help="the receipt JSON file")
    validate.add_argument("--json", action="store_true", help="print the report as JSON")

    pair = commands.add_parser("verify-pair", help="check that two receipts are a valid pair")
    pair.add_argument("--control", type=Path, required=True, help="the control receipt JSON file")
    pair.add_argument(
        "--treatment", type=Path, required=True, help="the treatment receipt JSON file"
    )
    pair.add_argument("--json", action="store_true", help="print the report as JSON")

    verdict = commands.add_parser("verdict", help="the resolvability verdict of a valid pair")
    verdict.add_argument(
        "--control", type=Path, required=True, help="the control receipt JSON file"
    )
    verdict.add_argument(
        "--treatment", type=Path, required=True, help="the treatment receipt JSON file"
    )
    verdict.add_argument(
        "--method",
        choices=KNOWN_METHODS,
        default="paired",
        help=(
            "the two-standard-error estimator (default: paired, matching the paired-run rule): "
            "paired (2*SD/sqrt(n)) or unpaired (Welch 2*sqrt((SD_c^2 + SD_t^2)/n))"
        ),
    )
    verdict.add_argument("--json", action="store_true", help="print the report as JSON")

    arguments = parser.parse_args(argv)
    if arguments.command == "validate":
        return _report_validate(load_receipt(arguments.receipt), arguments.receipt, arguments.json)
    if arguments.command == "verify-pair":
        return _report_pair(
            load_receipt(arguments.control),
            load_receipt(arguments.treatment),
            arguments.control,
            arguments.treatment,
            arguments.json,
        )
    if arguments.command == "verdict":
        return _report_verdict(
            load_receipt(arguments.control),
            load_receipt(arguments.treatment),
            arguments.method,
            arguments.json,
        )
    parser.error(f"unknown command: {arguments.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
