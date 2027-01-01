"""Reviewer-requested post-result sensitivity for zero-call runs at 75% progress."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "reports/zero_call_sensitivity.json"
MD_PATH = ROOT / "reports/zero_call_sensitivity.md"
FAMILIES = ("mcp", "computer_use")


def _runner():
    path = ROOT / "scripts/run_failure_transfer.py"
    spec = importlib.util.spec_from_file_location("run_failure_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build() -> dict:
    results_path = ROOT / ma.RESULTS_PATH
    if _sha(results_path) != ma.RESULTS_SHA256:
        raise ftm.FrozenInputError("frozen results hash mismatch")
    frozen = json.loads(results_path.read_text())
    runner = _runner()
    prereg, data, checks = runner.prepare(ROOT)
    index = data.features.index("call_count")
    complete = ftm.complete(data, 75)
    rows = {}
    for family in FAMILIES:
        zero = (data.family == family) & complete & (data.X[75][:, index] == 0)
        full = (data.family == family) & complete
        full_mixed = ftm.mixed_units(data.unit, data.y, full)
        touched = set(data.unit[zero].tolist()) & full_mixed
        filtered = data.subset(~zero)
        reference = ftm.within_family_reference(filtered, 75, family, prereg)
        baseline = frozen["by_progress"]["75"]["within_family"][family]
        rows[family] = {
            "zero_call_runs": int(zero.sum()),
            "zero_call_failures": int(data.y[zero].sum()),
            "zero_call_failure_rate": float(data.y[zero].mean()) if zero.any() else None,
            "zero_call_units": len(set(data.unit[zero].tolist())),
            "zero_call_runs_in_full_mixed_units": int(
                (zero & np.isin(data.unit, list(full_mixed))).sum()
            ),
            "full_mixed_units_touched": len(touched),
            "baseline_within_family_wu_auroc": baseline["within_unit_auroc"],
            "baseline_mixed_units": baseline["mixed_units"],
            "without_zero_call_wu_auroc": reference["within_unit_auroc"],
            "without_zero_call_mixed_units": reference["mixed_units"],
            "without_zero_call_C_by_fold": reference["C_by_fold"],
        }
    return {
        "schema": "zero-call-sensitivity/1.0",
        "status": "post-result reviewer-requested sensitivity; frozen result unchanged",
        "progress": 75,
        "frozen_results_sha256": ma.RESULTS_SHA256,
        "frozen_input_sha256": checks["hashes"],
        "method": "remove complete 75%-progress runs with call_count == 0, then rerun the unchanged nested within-family reference",
        "families": rows,
    }


def markdown(report: dict) -> str:
    names = {"mcp": "MCP", "computer_use": "Computer use"}
    lines = [
        "# Zero-call sensitivity (post-result, reviewer requested)",
        "",
        "The frozen result is unchanged. This analysis removes complete 75%-progress runs "
        "with `call_count == 0` and reruns the unchanged nested within-family reference.",
        "",
        "| Family | Zero-call runs | Failures | Failure rate | Mixed units touched | Baseline WU-AUROC | Without zero calls | Units retained |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family, value in report["families"].items():
        lines.append(
            f"| {names[family]} | {value['zero_call_runs']} | "
            f"{value['zero_call_failures']} | {100 * value['zero_call_failure_rate']:.1f}% | "
            f"{value['full_mixed_units_touched']} | "
            f"{value['baseline_within_family_wu_auroc']:.3f} | "
            f"{value['without_zero_call_wu_auroc']:.3f} | "
            f"{value['without_zero_call_mixed_units']} |"
        )
    mcp = report["families"]["mcp"]
    computer = report["families"]["computer_use"]
    computer_mixed = (
        "none" if computer["full_mixed_units_touched"] == 0
        else str(computer["full_mixed_units_touched"])
    )
    lines += [
        "",
        f"All {mcp['zero_call_runs']} zero-call MCP runs are failures; "
        f"{mcp['zero_call_runs_in_full_mixed_units']} occur in "
        f"{mcp['full_mixed_units_touched']} otherwise mixed units. Removing them lowers "
        f"MCP WU-AUROC from {mcp['baseline_within_family_wu_auroc']:.3f} to "
        f"{mcp['without_zero_call_wu_auroc']:.3f} and retains "
        f"{mcp['without_zero_call_mixed_units']} units. Computer use has "
        f"{computer['zero_call_runs']} zero-call runs, "
        f"{computer['zero_call_failures']} failures, and {computer_mixed} in a mixed unit; "
        f"removal therefore leaves its {computer['without_zero_call_wu_auroc']:.3f} "
        f"WU-AUROC and all {computer['without_zero_call_mixed_units']} mixed units "
        "unchanged.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build()
    json_blob = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    md_blob = (markdown(report) + "\n").encode()
    if args.check:
        checked = []
        for path, blob in ((JSON_PATH, json_blob), (MD_PATH, md_blob)):
            if not path.exists() or path.read_bytes() != blob:
                raise SystemExit(f"report differs: {path.relative_to(ROOT)}")
            checked.append(str(path.relative_to(ROOT)))
        print(json.dumps({"status": "ok", "checked": checked}))
        return
    if JSON_PATH.exists() or MD_PATH.exists():
        raise SystemExit("refusing to overwrite existing zero-call sensitivity reports")
    JSON_PATH.write_bytes(json_blob)
    MD_PATH.write_bytes(md_blob)
    print(json.dumps({"status": "written", "json": str(JSON_PATH), "markdown": str(MD_PATH)}))


if __name__ == "__main__":
    main()
