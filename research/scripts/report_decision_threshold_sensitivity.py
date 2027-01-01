#!/usr/bin/env python3
"""Report post-result decision-rule sensitivity without fitting any model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
RESULTS = RESEARCH / "reports" / "failure_transfer_results.json"
OPERATING_AUDIT = RESEARCH / "reports" / "calibration_weighting_audit.json"
OUTPUT_JSON = RESEARCH / "reports" / "decision_threshold_sensitivity.json"
OUTPUT_MD = RESEARCH / "reports" / "decision_threshold_sensitivity.md"

EXPECTED_RESULTS_SHA256 = (
    "ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9"
)
EXPECTED_OPERATING_SHA256 = (
    "5d2c850f0f965633fcfb2c64844065e61f7283eafb948a7643ae94912deb8e6f"
)
FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")
DISPLAY = {
    "swe": "SWE",
    "mcp": "MCP",
    "general_assistant": "General assistance",
    "computer_use": "Computer use",
}
WITHIN_BARS = (0.55, 0.60, 0.65)
TRANSFER_BARS = (0.50, 0.55, 0.60)
FPR_TOLERANCES = (0.05, 0.10, 0.20)
NONZERO_FPR_BAND = (0.05, 0.20)
MIN_TRANSFER_GAIN = 0.05
TARGET_FPR = 0.10
REQUIRED_FAMILIES = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def meeting(values: dict[str, float], threshold: float) -> list[str]:
    return [family for family in FAMILIES if values[family] >= threshold]


def threshold_rows(
    deviations: dict[str, float],
) -> list[dict[str, object]]:
    rows = []
    for tolerance in FPR_TOLERANCES:
        families = [
            family for family in FAMILIES if deviations[family] <= tolerance
        ]
        rows.append(
            {
                "tolerance": tolerance,
                "families_meeting": families,
                "n_families_meeting": len(families),
            }
        )
    return rows


def joint_rows(
    transfer: dict[str, float],
    gain: dict[str, float],
    deviations: dict[str, float],
) -> list[dict[str, object]]:
    rows = []
    for transfer_bar in TRANSFER_BARS:
        for tolerance in FPR_TOLERANCES:
            families = [
                family
                for family in FAMILIES
                if transfer[family] >= transfer_bar
                and gain[family] >= MIN_TRANSFER_GAIN
                and deviations[family] <= tolerance
            ]
            rows.append(
                {
                    "transfer_criterion": transfer_bar,
                    "fpr_tolerance": tolerance,
                    "families_meeting_all_conditions": families,
                    "n_families_meeting_all_conditions": len(families),
                    "portable_at_three_family_rule": len(families)
                    >= REQUIRED_FAMILIES,
                }
            )
    return rows


def build_report() -> dict:
    result_hash = sha256_file(RESULTS)
    operating_hash = sha256_file(OPERATING_AUDIT)
    if result_hash != EXPECTED_RESULTS_SHA256:
        raise RuntimeError(f"unexpected frozen-result hash: {result_hash}")
    if operating_hash != EXPECTED_OPERATING_SHA256:
        raise RuntimeError(f"unexpected operating-audit hash: {operating_hash}")

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    operating = json.loads(OPERATING_AUDIT.read_text(encoding="utf-8"))
    if results["result_branch"]["branch"] != "no_signal":
        raise RuntimeError("frozen result branch is not no_signal")

    within = {
        family: results["primary_metrics"][family]["within"] for family in FAMILIES
    }
    transfer = {
        family: results["primary_metrics"][family]["transfer"] for family in FAMILIES
    }
    call_count = {
        family: results["primary_metrics"][family]["call_count"] for family in FAMILIES
    }
    gain = {family: transfer[family] - call_count[family] for family in FAMILIES}
    deployment_target_fpr = {
        family: operating["per_family"][family]["target_all_runs"]["false_alarm_rate"]
        for family in FAMILIES
    }
    equal_unit_target_fpr = {
        family: operating["per_family"][family]["target_all_runs"][
            "weighted_false_alarm_rate"
        ]
        for family in FAMILIES
    }
    fpr_by_weighting = {
        "deployment": deployment_target_fpr,
        "equal_unit": equal_unit_target_fpr,
    }
    deviations_by_weighting = {
        weighting: {
            family: abs(values[family] - TARGET_FPR) for family in FAMILIES
        }
        for weighting, values in fpr_by_weighting.items()
    }

    within_rows = []
    for bar in WITHIN_BARS:
        families = meeting(within, bar)
        within_rows.append(
            {
                "criterion": bar,
                "families_meeting": families,
                "n_families_meeting": len(families),
            }
        )

    transfer_rows = []
    for bar in TRANSFER_BARS:
        families = meeting(transfer, bar)
        transfer_rows.append(
            {
                "criterion": bar,
                "families_meeting": families,
                "n_families_meeting": len(families),
            }
        )

    gain_families = meeting(gain, MIN_TRANSFER_GAIN)
    fpr_rows_by_weighting = {
        weighting: threshold_rows(deviations)
        for weighting, deviations in deviations_by_weighting.items()
    }
    nonzero_band_by_weighting = {
        weighting: [
            family
            for family in FAMILIES
            if NONZERO_FPR_BAND[0] <= values[family] <= NONZERO_FPR_BAND[1]
        ]
        for weighting, values in fpr_by_weighting.items()
    }
    joint_by_weighting = {
        weighting: joint_rows(transfer, gain, deviations)
        for weighting, deviations in deviations_by_weighting.items()
    }
    maximum_joint_count = max(
        row["n_families_meeting_all_conditions"]
        for rows in joint_by_weighting.values()
        for row in rows
    )
    band_maximum = max(len(x) for x in nonzero_band_by_weighting.values())
    reading = (
        "Changing the within-family bar changes how many families meet that single "
        f"condition. Across both FPR weightings, at most {maximum_joint_count} families "
        "meet transfer, gain, and alarm conditions jointly, below the required three. "
        f"The direct 5-20% target-FPR band admits at most {band_maximum} families. "
        "The wider additive bands include zero and admit near-silent alarms. "
        "The frozen no_signal branch is unchanged."
    )

    return {
        "schema": "failure-transfer-decision-threshold-sensitivity/1.2",
        "status": "post-result descriptive; no fitting, recalibration, or threshold selection",
        "frozen_result_branch": "no_signal",
        "inputs": {
            "results_path": RESULTS.relative_to(RESEARCH).as_posix(),
            "results_sha256": result_hash,
            "operating_audit_path": OPERATING_AUDIT.relative_to(RESEARCH).as_posix(),
            "operating_audit_sha256": operating_hash,
            "script_path": Path(__file__).resolve().relative_to(RESEARCH).as_posix(),
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "definitions": {
            "family_order": list(FAMILIES),
            "target_fpr": TARGET_FPR,
            "minimum_transfer_minus_call_count": MIN_TRANSFER_GAIN,
            "portable_family_count": REQUIRED_FAMILIES,
            "frozen_fpr_weighting": "deployment; every target run counts once",
            "additional_fpr_weighting": "equal unit; equal run within unit",
            "nonzero_target_fpr_band": list(NONZERO_FPR_BAND),
            "comparison": ">= for AUROC and gain; absolute target-FPR deviation <= tolerance",
        },
        "values": {
            family: {
                "within_wu_auroc": within[family],
                "transfer_wu_auroc": transfer[family],
                "call_count_wu_auroc": call_count[family],
                "transfer_minus_call_count": gain[family],
                "target_deployment_fpr": deployment_target_fpr[family],
                "target_deployment_fpr_deviation": deviations_by_weighting[
                    "deployment"
                ][family],
                "target_equal_unit_fpr": equal_unit_target_fpr[family],
                "target_equal_unit_fpr_deviation": deviations_by_weighting[
                    "equal_unit"
                ][family],
            }
            for family in FAMILIES
        },
        "within_family_criterion": within_rows,
        "transfer_criterion": transfer_rows,
        "transfer_gain_criterion": {
            "criterion": MIN_TRANSFER_GAIN,
            "families_meeting": gain_families,
            "n_families_meeting": len(gain_families),
        },
        "target_fpr_tolerance_by_weighting": fpr_rows_by_weighting,
        "nonzero_target_fpr_band_by_weighting": {
            weighting: {
                "band": list(NONZERO_FPR_BAND),
                "families_meeting": families,
                "n_families_meeting": len(families),
            }
            for weighting, families in nonzero_band_by_weighting.items()
        },
        "joint_portability_grid_by_weighting": joint_by_weighting,
        "maximum_joint_family_count": maximum_joint_count,
        "reading": reading,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Decision-Threshold Sensitivity",
        "",
        "**Status:** Post-result descriptive. This report reads existing frozen results and "
        "operating audits. It fits no model, changes no feature, recalibrates no score, and "
        "selects no deployment threshold.",
        "",
        "## Family Values",
        "",
        "| Family | Within WU-AUROC | Transfer WU-AUROC | Call-count WU-AUROC | Transfer - count | Target deployment FPR | Target equal-unit FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["values"][family]
        lines.append(
            f"| {DISPLAY[family]} | {row['within_wu_auroc']:.4f} | "
            f"{row['transfer_wu_auroc']:.3f} | {row['call_count_wu_auroc']:.3f} | "
            f"{row['transfer_minus_call_count']:.3f} | "
            f"{100 * row['target_deployment_fpr']:.1f}% | "
            f"{100 * row['target_equal_unit_fpr']:.1f}% |"
        )

    lines += [
        "",
        "## Single-Condition Sensitivity",
        "",
        "| Condition | Setting | Families meeting | Count |",
        "|---|---:|---|---:|",
    ]
    for row in report["within_family_criterion"]:
        names = ", ".join(DISPLAY[x] for x in row["families_meeting"]) or "None"
        lines.append(
            f"| Within-family WU-AUROC | >= {row['criterion']:.2f} | {names} | "
            f"{row['n_families_meeting']} |"
        )
    for row in report["transfer_criterion"]:
        names = ", ".join(DISPLAY[x] for x in row["families_meeting"]) or "None"
        lines.append(
            f"| Transfer WU-AUROC | >= {row['criterion']:.2f} | {names} | "
            f"{row['n_families_meeting']} |"
        )
    gain = report["transfer_gain_criterion"]
    names = ", ".join(DISPLAY[x] for x in gain["families_meeting"]) or "None"
    lines.append(
        f"| Transfer - call count | >= {gain['criterion']:.2f} | {names} | "
        f"{gain['n_families_meeting']} |"
    )
    for weighting, rows in report["target_fpr_tolerance_by_weighting"].items():
        label = "Deployment" if weighting == "deployment" else "Equal-unit"
        for row in rows:
            names = ", ".join(DISPLAY[x] for x in row["families_meeting"]) or "None"
            lines.append(
                f"| {label} target FPR deviation | <= {100 * row['tolerance']:.0f} points | "
                f"{names} | {row['n_families_meeting']} |"
            )

    for weighting, row in report["nonzero_target_fpr_band_by_weighting"].items():
        label = "Deployment" if weighting == "deployment" else "Equal-unit"
        names = ", ".join(DISPLAY[x] for x in row["families_meeting"]) or "None"
        low, high = row["band"]
        lines.append(
            f"| {label} target FPR band | {100 * low:.0f}-{100 * high:.0f}% | "
            f"{names} | {row['n_families_meeting']} |"
        )

    lines += [
        "",
        "## Joint Portability Grid",
        "",
        "Every cell also requires transfer minus call count >= 0.05. The frozen rule uses "
        "deployment FPR and needs at least three families; equal-unit FPR is an additional "
        "matched-weighting sensitivity.",
        "",
        "| FPR weighting | Transfer bar | FPR tolerance | Families meeting all conditions | Count | Portable |",
        "|---|---:|---:|---|---:|:---:|",
    ]
    for weighting, rows in report["joint_portability_grid_by_weighting"].items():
        label = "Deployment" if weighting == "deployment" else "Equal-unit"
        for row in rows:
            names = (
                ", ".join(DISPLAY[x] for x in row["families_meeting_all_conditions"])
                or "None"
            )
            portable = "Yes" if row["portable_at_three_family_rule"] else "No"
            lines.append(
                f"| {label} | {row['transfer_criterion']:.2f} | "
                f"+/-{100 * row['fpr_tolerance']:.0f} points | {names} | "
                f"{row['n_families_meeting_all_conditions']} | {portable} |"
            )

    lines += [
        "",
        "## Reading",
        "",
        report["reading"],
        "",
        f"Frozen result SHA-256: `{report['inputs']['results_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that both existing reports match the deterministic rendering",
    )
    args = parser.parse_args()
    report = build_report()
    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    markdown_text = render_markdown(report)
    if args.check:
        mismatches = []
        if not OUTPUT_JSON.is_file() or OUTPUT_JSON.read_text(encoding="utf-8") != json_text:
            mismatches.append(str(OUTPUT_JSON.relative_to(RESEARCH)))
        if not OUTPUT_MD.is_file() or OUTPUT_MD.read_text(encoding="utf-8") != markdown_text:
            mismatches.append(str(OUTPUT_MD.relative_to(RESEARCH)))
        if mismatches:
            raise SystemExit("report mismatch: " + ", ".join(mismatches))
        print("ok: decision-threshold sensitivity reports match")
        return
    OUTPUT_JSON.write_text(json_text)
    OUTPUT_MD.write_text(markdown_text)
    print(f"wrote {OUTPUT_JSON.relative_to(RESEARCH)}")
    print(f"wrote {OUTPUT_MD.relative_to(RESEARCH)}")


if __name__ == "__main__":
    main()
