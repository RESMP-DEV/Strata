#!/usr/bin/env python3
"""Host-side preflight for Strata measurement receipts.

Contract: `python3 scripts/check_measurement_receipt.py --receipt <r.json>`
validates one receipt and exits 0 only when it is complete and well typed.
`--self-test` builds fixtures in a temporary directory and asserts every rule
this gate enforces. With no arguments the script sweeps `evidence/*.json` and
validates only the receipts that declare the `strata-measurement-receipt-v1`
schema; every other receipt in the corpus is left untouched and unjudged.

Why R3 exists: the corpus compared published serving numbers without a common
provenance record. A 0.746 full range was used as a noise band, single-rep
trials were ranked, and baselines drifted between files. A measurement counts
only when its receipt is complete, a comparison counts only when both arms are
a valid pair, and a verdict below two standard errors must say it is not
resolvable. The rules live in tools/measurement_receipt.py; this script is the
gate that refuses an incomplete receipt, so the refusal happens before a
number is published rather than after.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
TOOLS = ROOT / "tools"


def _load_tool() -> Any:
    """The receipt module, loaded by path the way tools/test_optimizer_gate.py loads its tool.

    The tool lives in tools/, which is not a package, so the module is loaded
    from its file rather than imported by name.
    """
    spec = importlib.util.spec_from_file_location(
        "measurement_receipt", TOOLS / "measurement_receipt.py"
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {TOOLS / 'measurement_receipt.py'}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RECEIPT = _load_tool()
SCHEMA = RECEIPT.SCHEMA
compute_verdict = RECEIPT.compute_verdict
recorded_pair = RECEIPT.recorded_pair
sd_from_range = RECEIPT.sd_from_range
validate_receipt = RECEIPT.validate_receipt
verify_pair = RECEIPT.verify_pair

EVIDENCE = ROOT / "evidence"


def _write(root: Path, name: str, document: dict[str, Any]) -> Path:
    """One fixture document in the temporary directory."""
    path = root / name
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return path


def _cases() -> list[tuple[str, bool, str]]:
    """(name, passed, detail) for every rule this gate enforces."""
    control, treatment = recorded_pair()
    results: list[tuple[str, bool, str]] = []

    problems = validate_receipt(control)
    results.append(
        (
            "complete-receipt",
            not problems,
            "no problems" if not problems else "; ".join(problems),
        )
    )

    incomplete = dict(control)
    for field in ("engine_sha256", "clock_pstate", "non_claims"):
        incomplete.pop(field)
    found = validate_receipt(incomplete)
    named = all(
        field in " ".join(found) for field in ("engine_sha256", "clock_pstate", "non_claims")
    )
    results.append(
        (
            "missing-fields-are-named",
            named and len(found) == 3,
            f"found {len(found)} problems: {found}",
        )
    )

    ill_typed = dict(control)
    ill_typed["reps"] = "three"
    ill_typed["thermal_gpu_c"] = "warm"
    found = validate_receipt(ill_typed)
    named = "reps" in " ".join(found) and "thermal_gpu_c" in " ".join(found)
    results.append(("ill-typed-fields-are-named", named, f"found {found}"))

    ranged = dict(control)
    ranged["dispersion_statistic"] = "range"
    ranged["dispersion_value"] = 0.746
    ranged.pop("dispersion_sd", None)
    found = validate_receipt(ranged)
    refused = any("range" in problem for problem in found)
    results.append(("range-without-derived-sd-is-refused", refused, f"found {found}"))

    banded = dict(control)
    banded["dispersion_statistic"] = "range"
    banded["dispersion_value"] = 0.746
    banded["dispersion_sd"] = 0.32072
    banded["noise_band"] = 0.746
    banded["noise_band_source"] = "range"
    found = validate_receipt(banded)
    refused = any("noise band" in problem for problem in found)
    results.append(("range-as-noise-band-is-refused", refused, f"found {found}"))

    mismatched = dict(treatment)
    mismatched["engine_sha256"] = "0" * 64
    pair = verify_pair(control, mismatched)
    named = any("engine_sha256" in problem for problem in pair["problems"])
    results.append(
        ("mismatched-digest-is-refused", not pair["ok"] and named, f"{pair['problems']}")
    )

    ordered_control = dict(control)
    ordered_control["arm_order"] = ["control", "control"]
    ordered_treatment = dict(treatment)
    ordered_treatment["arm_order"] = ["control", "control"]
    pair = verify_pair(ordered_control, ordered_treatment)
    refused = any("alternate" in problem for problem in pair["problems"])
    results.append(("non-alternating-arm-order-is-refused", refused, f"{pair['problems']}"))

    pair = verify_pair(control, treatment)
    results.append(
        (
            "valid-pair-passes",
            pair["ok"],
            f"problems {pair['problems']}",
        )
    )

    sd_five = sd_from_range(0.746, 5)
    sd_three = sd_from_range(0.746, 3)
    reproduced = abs(sd_five - 0.32072) < 1e-4 and abs(sd_three - 0.44064) < 1e-4
    results.append(
        (
            "recorded-sd-values-reproduce",
            reproduced,
            f"sd(0.746, 5)={sd_five}, sd(0.746, 3)={sd_three}",
        )
    )

    refused_other = True
    detail = ""
    try:
        sd_from_range(0.746, 4)
        refused_other = False
        detail = "n=4 was accepted"
    except ValueError as error:
        detail = str(error)
    results.append(("unrecorded-d2-is-refused", refused_other, detail))

    with tempfile.TemporaryDirectory() as temporary:
        artifact = Path(temporary) / "artifact.bin"
        artifact.write_bytes(b"strata measurement artifact\n")
        digest = RECEIPT.file_digest(artifact)
        reused = digest == RECEIPT._optimizer_gate()._sha256(artifact)
    results.append(("file-digest-uses-the-repository-hasher", reused, f"digest {digest}"))

    verdict = compute_verdict(control, treatment, "paired")
    said_not_resolvable = verdict["verdict"] == "not resolvable at 3 reps"
    results.append(
        (
            "recorded-delta-is-not-resolvable",
            said_not_resolvable and not verdict["ok"],
            f"verdict {verdict['verdict']}, bar {verdict.get('bar')}",
        )
    )

    neg_disp = dict(control, dispersion_value=-1.0)
    found = validate_receipt(neg_disp)
    results.append(
        (
            "negative-dispersion-is-refused",
            any("dispersion_value" in problem for problem in found),
            f"found {found}",
        )
    )

    nan_metric = dict(control, metric_value=float("nan"))
    found = validate_receipt(nan_metric)
    results.append(
        (
            "non-finite-metric-is-refused",
            any("metric_value" in problem for problem in found),
            f"found {found}",
        )
    )

    bad_range = dict(
        control,
        dispersion_statistic="range",
        dispersion_value=0.746,
        dispersion_n=5,
        dispersion_sd=0.01,
    )
    found = validate_receipt(bad_range)
    results.append(
        (
            "range-sd-mismatch-is-refused",
            any("dispersion_sd" in problem for problem in found),
            f"found {found}",
        )
    )

    mismatched_workload = dict(treatment, concurrency=64, prompt_tokens=32768)
    pair = verify_pair(control, mismatched_workload)
    results.append(
        (
            "mismatched-workload-is-refused",
            not pair["ok"]
            and any("concurrency" in p for p in pair["problems"])
            and any("prompt_tokens" in p for p in pair["problems"]),
            f"{pair['problems']}",
        )
    )

    self_pair = verify_pair(control, dict(control))
    results.append(
        (
            "self-pair-is-refused",
            not self_pair["ok"] and any("receipt_id" in p for p in self_pair["problems"]),
            f"{self_pair['problems']}",
        )
    )

    se_value = 0.32072 / (25**0.5)
    se_c = dict(
        control, dispersion_statistic="standard_error", dispersion_n=25, dispersion_value=se_value
    )
    se_t = dict(
        treatment, dispersion_statistic="standard_error", dispersion_n=25, dispersion_value=se_value
    )
    se_verdict = compute_verdict(se_c, se_t, "paired")
    results.append(
        (
            "standard-error-is-rescaled-to-comparison-reps",
            not se_verdict["ok"] and abs(se_verdict["bar"] - 0.37034) < 1e-4,
            f"verdict {se_verdict.get('verdict')}, bar {se_verdict.get('bar')}",
        )
    )

    unknown_verdict = compute_verdict(control, treatment, "typo")
    results.append(
        (
            "unknown-method-is-refused",
            not unknown_verdict["ok"]
            and unknown_verdict.get("verdict") is None
            and any("method" in p for p in unknown_verdict["problems"]),
            f"{unknown_verdict['problems']}",
        )
    )

    return results


def _sweep() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate the tracked receipts that declare the new schema, and no others."""
    checked: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for path in sorted(EVIDENCE.glob("*.json")):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(document, dict) or document.get("schema") != SCHEMA:
            continue
        problems = validate_receipt(document)
        checked.append({"path": path.name, "problems": problems})
        if problems:
            failures.append({"path": path.name, "problems": problems})
    return checked, failures


def main(argv: list[str] | None = None) -> int:
    """The command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--receipt",
        type=Path,
        help="one receipt JSON file to validate; without it the tracked receipts are swept",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the built-in contract cases",
    )
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    arguments = parser.parse_args(argv)

    if arguments.self_test:
        cases = _cases()
        for name, passed, detail in cases:
            print(f"{'PASS' if passed else 'FAIL'} measurement-receipt: self-test {name}: {detail}")
        if not all(passed for _, passed, _ in cases):
            return 1
        if arguments.receipt is None:
            print("PASS measurement-receipt: the built-in contract cases pass")
            return 0

    if arguments.receipt is not None:
        try:
            document = json.loads(arguments.receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            print(
                f"FAIL measurement-receipt: {arguments.receipt}: "
                f"the receipt could not be read: {error}"
            )
            return 1
        problems = validate_receipt(document)
        if arguments.json:
            print(
                json.dumps(
                    {
                        "receipt": str(arguments.receipt),
                        "passed": not problems,
                        "problems": problems,
                    },
                    indent=2,
                )
            )
        elif problems:
            for problem in problems:
                print(f"FAIL measurement-receipt: {arguments.receipt}: {problem}")
        else:
            print(f"PASS measurement-receipt: {arguments.receipt} is a complete receipt")
        return 1 if problems else 0

    checked, failures = _sweep()
    if arguments.json:
        print(json.dumps({"checked": checked, "failures": failures}, indent=2))
    elif failures:
        for failure in failures:
            for problem in failure["problems"]:
                print(f"FAIL measurement-receipt: {failure['path']}: {problem}")
    else:
        print(
            "PASS measurement-receipt: "
            f"{len(checked)} tracked receipt(s) declare {SCHEMA} and are complete; "
            "every other tracked receipt is untouched and unjudged"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
