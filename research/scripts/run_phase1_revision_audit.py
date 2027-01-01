"""Build deterministic Phase 1 manuscript diagnostics from frozen artifacts.

This script fits no model and changes no frozen result. It derives population,
operating-point, comparator, calibration, and recalibration summaries from the
frozen result JSON and fixed per-run predictions.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RESEARCH = Path(__file__).resolve().parents[1]
WORKSPACE = RESEARCH.parent
REPORT_JSON = RESEARCH / "reports" / "phase1_revision_audit.json"
REPORT_MD = RESEARCH / "reports" / "phase1_revision_audit.md"
GENERATED = WORKSPACE / "agentslice_acl" / "generated"

INPUTS = {
    "results": (
        RESEARCH / "reports" / "failure_transfer_results.json",
        "ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9",
    ),
    "predictions": (
        RESEARCH / "reports" / "failure_transfer_primary_predictions.parquet",
        "ae791cdf3201403fbb516fb2e6c0ecfceb904164a350632f7e0a443cdfe53cf0",
    ),
    "calibration_audit": (
        RESEARCH / "reports" / "calibration_weighting_audit.json",
        "5d2c850f0f965633fcfb2c64844065e61f7283eafb948a7643ae94912deb8e6f",
    ),
    "source_eval_audit": (
        RESEARCH / "reports" / "source_eval_operating_audit.json",
        "31a37418f8b638d3df0ea2aab60d0df4aa7a389a8fa39594f517426e210b87ff",
    ),
    "source_identity_probe": (
        RESEARCH / "reports" / "source_identity_probe.json",
        "d99b1b3f09caaafdd8ba55415d8c5cf28efcbd801f66b13e9cc8010e8bbfa17f",
    ),
    "dataset_manifest": (
        RESEARCH / "manifests" / "failure_transfer_dataset_manifest.json",
        "f149a285f6a6345a93488b725dd208079519a82b902912f65fab3434183bc15b",
    ),
}
FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")
DISPLAY = {
    "swe": "SWE",
    "mcp": "MCP",
    "general_assistant": "Gen. assist.",
    "computer_use": "Comp. use",
}
RESAMPLES = 2000
SEED = 31415
METRICS = ("fpr", "tpr", "precision", "recall", "alert_rate", "prevalence")
GROUPS = ("all", "mixed", "other")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], pd.DataFrame]:
    checked: dict[str, Any] = {}
    for name, (path, expected) in INPUTS.items():
        got = sha256(path)
        if got != expected:
            raise RuntimeError(f"{name} hash {got} != {expected}")
        checked[name] = {
            "path": str(path.relative_to(RESEARCH)),
            "sha256": got,
        }
    results = json.loads(INPUTS["results"][0].read_text())
    calibration = json.loads(INPUTS["calibration_audit"][0].read_text())
    source_eval = json.loads(INPUTS["source_eval_audit"][0].read_text())
    identity = json.loads(INPUTS["source_identity_probe"][0].read_text())
    predictions = pq.read_table(INPUTS["predictions"][0]).to_pandas()
    return results, calibration, source_eval, identity, predictions


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return float(numerator / denominator) if denominator else None


def confusion(frame: pd.DataFrame) -> dict[str, int]:
    label = frame["label"].to_numpy(dtype=np.int8)
    alarm = frame["alarm"].to_numpy(dtype=bool)
    return {
        "tp": int(np.sum((label == 1) & alarm)),
        "fp": int(np.sum((label == 0) & alarm)),
        "tn": int(np.sum((label == 0) & ~alarm)),
        "fn": int(np.sum((label == 1) & ~alarm)),
    }


def summarize_counts(value: dict[str, int]) -> dict[str, int | float | None]:
    tp, fp, tn, fn = (value[key] for key in ("tp", "fp", "tn", "fn"))
    runs = tp + fp + tn + fn
    failures = tp + fn
    successes = fp + tn
    alerts = tp + fp
    return {
        **value,
        "runs": runs,
        "failures": failures,
        "successes": successes,
        "alerts": alerts,
        "fpr": safe_ratio(fp, successes),
        "tpr": safe_ratio(tp, failures),
        "precision": safe_ratio(tp, alerts),
        "recall": safe_ratio(tp, failures),
        "alert_rate": safe_ratio(alerts, runs),
        "prevalence": safe_ratio(failures, runs),
    }


def subtract_counts(all_counts: dict[str, int], part_counts: dict[str, int]) -> dict[str, int]:
    return {key: all_counts[key] - part_counts[key] for key in ("tp", "fp", "tn", "fn")}


def cluster_count_arrays(frame: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    cluster_ids = sorted(frame["cluster_id"].unique().tolist())
    rows: list[list[int]] = []
    for cluster_id in cluster_ids:
        cluster = frame[frame["cluster_id"] == cluster_id]
        all_counts = confusion(cluster)
        mixed_counts = confusion(cluster[cluster["mixed_unit"]])
        other_counts = subtract_counts(all_counts, mixed_counts)
        rows.append(
            [
                *[all_counts[key] for key in ("tp", "fp", "tn", "fn")],
                *[mixed_counts[key] for key in ("tp", "fp", "tn", "fn")],
                *[other_counts[key] for key in ("tp", "fp", "tn", "fn")],
            ]
        )
    return cluster_ids, np.asarray(rows, dtype=np.int64)


def metric(summary: dict[str, int | float | None], name: str) -> float:
    value = summary[name]
    return float("nan") if value is None else float(value)


def bootstrap_operating(frame: pd.DataFrame) -> dict[str, Any]:
    cluster_ids, arrays = cluster_count_arrays(frame)
    rng = np.random.default_rng(SEED)
    samples = {
        group: {name: np.full(RESAMPLES, np.nan) for name in METRICS}
        for group in GROUPS
    }
    differences = {
        f"mixed_minus_other_{name}": np.full(RESAMPLES, np.nan) for name in METRICS
    }
    for replicate in range(RESAMPLES):
        selected = rng.integers(0, len(cluster_ids), size=len(cluster_ids))
        totals = arrays[selected].sum(axis=0)
        summaries = {}
        for index, group in enumerate(GROUPS):
            offset = index * 4
            counts = dict(zip(("tp", "fp", "tn", "fn"), totals[offset : offset + 4], strict=True))
            summaries[group] = summarize_counts({key: int(value) for key, value in counts.items()})
            for name in METRICS:
                samples[group][name][replicate] = metric(summaries[group], name)
        for name in METRICS:
            differences[f"mixed_minus_other_{name}"][replicate] = (
                metric(summaries["mixed"], name) - metric(summaries["other"], name)
            )

    def interval(values: np.ndarray) -> dict[str, Any]:
        finite = values[np.isfinite(values)]
        return {
            "ci95": [float(x) for x in np.quantile(finite, [0.025, 0.975])]
            if len(finite)
            else [None, None],
            "undefined_resamples": int(len(values) - len(finite)),
        }

    return {
        "seed": SEED,
        "resamples": RESAMPLES,
        "clusters": len(cluster_ids),
        "groups": {
            group: {name: interval(values) for name, values in metrics.items()}
            for group, metrics in samples.items()
        },
        "differences": {name: interval(values) for name, values in differences.items()},
    }


def population_row(
    family: str,
    frame: pd.DataFrame,
    results: dict[str, Any],
    identity: dict[str, Any],
) -> dict[str, Any]:
    mixed = frame[frame["mixed_unit"]]
    other = frame[~frame["mixed_unit"]]
    unit_groups = other.groupby("unit_id", sort=False)["label"]
    unit_sizes = unit_groups.size()
    unit_min = unit_groups.min()
    unit_max = unit_groups.max()
    singleton_units = set(unit_sizes[unit_sizes == 1].index)
    all_failure_units = set(unit_min[(unit_min == 1) & (unit_max == 1)].index) - singleton_units
    all_success_units = set(unit_min[(unit_min == 0) & (unit_max == 0)].index) - singleton_units

    def unit_stats(units: set[str]) -> dict[str, int]:
        return {
            "units": len(units),
            "runs": int(other["unit_id"].isin(units).sum()),
        }

    accepted = int(results["frozen_counts_reproduced"]["all"][family]["runs"])
    complete = len(frame)
    excluded = identity["counts"]["excluded_by_family"][family]
    if accepted - complete != sum(excluded.values()):
        raise AssertionError(f"{family}: exclusions do not reconcile")
    return {
        "accepted": accepted,
        "strict_mixed_units": int(results["frozen_counts_reproduced"]["all"][family]["mixed_units"]),
        "excluded": excluded,
        "complete": complete,
        "mixed_runs": len(mixed),
        "mixed_units": int(mixed["unit_id"].nunique()),
        "other_runs": len(other),
        "units": int(frame["unit_id"].nunique()),
        "clusters": int(frame["cluster_id"].nunique()),
        "mixed_clusters": int(mixed["cluster_id"].nunique()),
        "other_breakdown": {
            "singleton": unit_stats(singleton_units),
            "all_failure": unit_stats(all_failure_units),
            "all_success": unit_stats(all_success_units),
        },
    }


def operating_rows(frame: pd.DataFrame) -> dict[str, Any]:
    all_counts = confusion(frame)
    mixed_counts = confusion(frame[frame["mixed_unit"]])
    other_counts = subtract_counts(all_counts, mixed_counts)
    return {
        "all": summarize_counts(all_counts),
        "mixed": summarize_counts(mixed_counts),
        "other": summarize_counts(other_counts),
    }


def comparator_rows(results: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for family in FAMILIES:
        transfer = results["by_progress"]["75"]["transfer"][family]
        count = results["by_progress"]["75"]["call_count_only"][family]
        canonical = results["comparators"]["canonical_path"][family]
        oracle = results["comparators"]["difficulty_oracle"][family]
        tree_values = [
            value["target_within_unit_auroc"] for value in transfer["diagnostics"]["tree"].values()
        ]
        if not np.allclose(tree_values, tree_values[0], rtol=0, atol=0):
            raise AssertionError(f"{family}: tree seeds differ")
        output[family] = {
            "within_family": {
                "wu_auroc": results["by_progress"]["75"]["within_family"][family]["within_unit_auroc"],
                "zero_target": True,
                "coverage": "separate within-family fit",
            },
            "transfer": {
                "wu_auroc": transfer["target_ranking"]["within_unit_auroc"],
                "zero_target": True,
                "coverage": "primary complete mixed units",
            },
            "call_count": {
                "wu_auroc": count["target_ranking"]["within_unit_auroc"],
                "zero_target": True,
                "coverage": "primary complete mixed units",
                "fpr": count["target_all_runs"]["false_alarm_rate"],
                "tpr": count["target_all_runs"]["detection_rate"],
                "calibration_fallback": count["calibration"]["calibration_fallback"],
            },
            "tree": {
                "wu_auroc": tree_values[0],
                "zero_target": True,
                "coverage": "inherited primary complete mixed units",
            },
            "pooled_linear": {
                "wu_auroc": transfer["diagnostics"]["pooled_linear"]["target_within_unit_auroc"],
                "zero_target": True,
                "coverage": "inherited primary complete mixed units",
            },
            "canonical_path": {
                "wu_auroc": canonical["within_unit_auroc"],
                "zero_target": False,
                "eligible_runs": canonical["eligible_runs"],
                "complete_runs": canonical["complete_runs"],
                "mixed_units_eligible": canonical["mixed_units_eligible"],
                "mixed_units_complete": canonical["mixed_units_complete"],
            },
            "difficulty_oracle": {
                "wu_auroc": 0.5,
                "pooled_auroc": oracle["target_pooled"]["pooled_auroc"],
                "zero_target": False,
            },
        }
    return output


def calibration_rows(results: dict[str, Any], source_eval: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for family in FAMILIES:
        transfer = results["by_progress"]["75"]["transfer"][family]
        fold = source_eval["per_fold"][family]
        output[family] = {
            "slope": transfer["calibration"]["slope"],
            "intercept": transfer["calibration"]["intercept"],
            "fallback": transfer["calibration"]["calibration_fallback"],
            "threshold": transfer["threshold"],
            "achieved_weighted_calibration_fpr": fold[
                "achieved_weighted_calibration_false_alarm_rate"
            ],
        }
    return output


def source_constituents(source_eval: dict[str, Any]) -> dict[str, Any]:
    output = {}
    for held_out in FAMILIES:
        fold = source_eval["per_fold"][held_out]
        output[held_out] = {
            "aggregate": fold["source_eval"]["equal_family_unit_run"]["false_alarm_rate"],
            "ci95": fold["source_eval_bootstrap"]["equal_family_unit_run"]["false_alarm_rate"]["ci95"],
            "by_family": {
                family: {
                    "calibration_fpr": fold["source_calibration"]["by_family"][family][
                        "equal_family_unit_run"
                    ]["false_alarm_rate"],
                    "source_eval_fpr": fold["source_eval"]["by_family"][family][
                        "equal_family_unit_run"
                    ]["false_alarm_rate"],
                    "source_eval_ci95": fold["source_eval_bootstrap"]["by_family"][family][
                        "equal_family_unit_run"
                    ]["false_alarm_rate"]["ci95"],
                }
                for family in sorted(fold["source_eval"]["by_family"])
            },
        }
        mean = np.mean([value["source_eval_fpr"] for value in output[held_out]["by_family"].values()])
        if not math.isclose(mean, output[held_out]["aggregate"], rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"{held_out}: family mean does not equal aggregate")
    return output


def recalibration_rows(results: dict[str, Any]) -> dict[str, Any]:
    draws = []
    table = {"fallback": {"low": 0, "high": 0, "not_extreme": 0}, "no_fallback": {"low": 0, "high": 0, "not_extreme": 0}}
    by_family_budget = {
        family: {"n100": {"fallback": 0, "draws": 0}, "n20": {"fallback": 0, "draws": 0}}
        for family in FAMILIES
    }
    for family in FAMILIES:
        threshold = results["by_progress"]["75"]["transfer"][family]["threshold"]
        for key, value in sorted(results["secondary"]["recalibration"][family].items()):
            if not value.get("available"):
                continue
            match = key.split("_seed")
            budget = match[0]
            seed = int(match[1])
            fallback = bool(value["calibration"]["calibration_fallback"])
            fpr = float(value["remaining_all_runs"]["false_alarm_rate"])
            tpr = float(value["remaining_all_runs"]["detection_rate"])
            category = "low" if fpr < 0.01 else "high" if fpr > 0.95 else "not_extreme"
            group = "fallback" if fallback else "no_fallback"
            table[group][category] += 1
            by_family_budget[family][budget]["draws"] += 1
            by_family_budget[family][budget]["fallback"] += int(fallback)
            intercept = float(value["calibration"]["intercept"])
            draws.append(
                {
                    "family": family,
                    "budget": int(budget.removeprefix("n")),
                    "seed": seed,
                    "labelled": value["labelled"],
                    "evaluated": value["evaluated"],
                    "fallback": fallback,
                    "slope": value["calibration"]["slope"],
                    "constant_risk": 1.0 / (1.0 + math.exp(-intercept)),
                    "source_threshold": threshold,
                    "fpr": fpr,
                    "tpr": tpr,
                    "extreme": category != "not_extreme",
                    "extreme_category": category,
                    "shared_unit_runs": value["evaluated_runs_sharing_unit_with_labelled"],
                    "shared_cluster_runs": value["evaluated_runs_sharing_cluster_with_labelled"],
                }
            )
    return {
        "rule": "extreme means FPR < 0.01 or FPR > 0.95",
        "draws": draws,
        "crosstab": table,
        "by_family_budget": by_family_budget,
    }


def pct(value: float | None, digits: int = 2) -> str:
    return "--" if value is None else f"{100 * value:.{digits}f}"


def tex_pct(value: float | None, digits: int = 2) -> str:
    return "--" if value is None else rf"{100 * value:.{digits}f}\%"


def render_tex(report: dict[str, Any]) -> dict[str, str]:
    population = report["population_flow"]
    operating = report["operating"]
    calibration = report["calibration"]
    comparators = report["comparators"]
    recal = report["recalibration"]

    pop_rows = []
    for family in FAMILIES:
        row = population[family]
        pop_rows.append(
            f"{DISPLAY[family]} & {row['accepted']:,} & {row['complete']:,} & "
            f"{row['mixed_runs']:,} & {row['mixed_units']:,} & {row['mixed_clusters']:,} & "
            f"{row['other_runs']:,} \\\\"
        )
    totals = population["totals"]
    pop_rows.append(
        f"\\textbf{{Total}} & \\textbf{{{totals['accepted']:,}}} & "
        f"\\textbf{{{totals['complete']:,}}} & \\textbf{{{totals['mixed_runs']:,}}} & "
        f"\\textbf{{{totals['mixed_units']:,}}} & -- & \\textbf{{{totals['other_runs']:,}}} \\\\"
    )
    population_tex = """\\begin{table*}[htbp]
\\centering
\\small
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{@{}lrrrrrr@{}}
\\toprule
Family & Accepted & Complete & Mixed runs & Mixed units & Mixed clusters & Other complete \\\\
\\midrule
""" + "\n".join(pop_rows) + """
\\bottomrule
\\end{tabular}
\\caption{Population flow at the retrospective 75\\% prefix. Mixed units contain both outcomes among complete runs. Ranking uses mixed units. Alarm metrics use all complete runs. Mixed-unit eligibility conditions on observed outcomes and is not a live filtering policy.}
\\label{tab:population-flow}
\\end{table*}
"""

    op_rows = []
    for family in FAMILIES:
        row = operating[family]["all"]
        op_rows.append(
            f"{DISPLAY[family]} & {row['precision']:.3f} & {row['recall']:.3f} & "
            f"{row['alert_rate']:.3f} & {row['prevalence']:.3f} \\\\"
        )
    operating_tex = """\\begin{table}[htbp]
\\centering
\\small
\\setlength{\\tabcolsep}{5pt}
\\begin{tabular}{@{}lrrrr@{}}
\\toprule
Family & Precision & Recall & Alert rate & Prevalence \\\\
\\midrule
""" + "\n".join(op_rows) + """
\\bottomrule
\\end{tabular}
\\caption{Frozen-threshold operating rates on all complete target runs. Failure is positive. Rates use the 0--1 scale. Exact confusion counts appear in Table~\\ref{tab:target-operating-counts}.}
\\label{tab:alarm-operating}
\\end{table}
"""

    alarm_rows = []
    for family in FAMILIES:
        row = operating[family]
        alarm_rows.append(
            f"{DISPLAY[family]} & {pct(row['all']['fpr'])}/{pct(row['all']['tpr'])} & "
            f"{pct(row['mixed']['fpr'])}/{pct(row['mixed']['tpr'])} & "
            f"{pct(row['other']['fpr'])}/{pct(row['other']['tpr'])} \\\\"
        )
    population_alarm_tex = """\\begin{table}[htbp]
\\centering
\\small
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{@{}lrrr@{}}
\\toprule
Family & All & Mixed-unit runs & Other complete \\\\
\\midrule
""" + "\n".join(alarm_rows) + """
\\bottomrule
\\end{tabular}
\\caption{Deployment-weighted FPR/TPR (\\%) at the unchanged threshold across evaluation populations. Subgroups are disjoint and their confusion counts sum to the all-run population.}
\\label{tab:population-alarm}
\\end{table}
"""

    cal_rows = []
    for family in FAMILIES:
        row = calibration[family]
        cal_rows.append(
            f"{DISPLAY[family]} & {row['slope']:.4f} & {row['intercept']:.4f} & "
            f"{row['threshold']:.4f} & {tex_pct(row['achieved_weighted_calibration_fpr'])} \\\\"
        )
    calibration_tex = """\\begin{table}[htbp]
\\centering
\\small
\\setlength{\\tabcolsep}{4pt}
\\begin{tabular}{@{}lrrrr@{}}
\\toprule
Held out & Slope & Intercept & Threshold & Cal. FPR \\\\
\\midrule
""" + "\n".join(cal_rows) + """
\\bottomrule
\\end{tabular}
\\caption{Frozen source calibration and locked alarm threshold. Cal. FPR is the achieved family-balanced false-positive rate on source-calibration runs. No fold uses the fallback.}
\\label{tab:calibration-policy}
\\end{table}
"""

    comparator_rows_tex = []
    for family in FAMILIES:
        row = comparators[family]
        canonical = row["canonical_path"]
        comparator_rows_tex.append(
            f"{DISPLAY[family]} & {row['transfer']['wu_auroc']:.3f} & "
            f"{row['call_count']['wu_auroc']:.3f} & {row['pooled_linear']['wu_auroc']:.3f} & "
            f"{row['tree']['wu_auroc']:.3f} & {canonical['wu_auroc']:.3f} "
            f"({canonical['mixed_units_eligible']}/{canonical['mixed_units_complete']}) \\\\"
        )
    comparators_tex = """\\begin{table}[htbp]
\\centering
\\small
\\resizebox{\\columnwidth}{!}{%
\\begin{tabular}{@{}lrrrrr@{}}
\\toprule
Held out & Transfer & Count & Pooled linear & Tree & Canonical (units) \\\\
\\midrule
""" + "\n".join(comparator_rows_tex) + """
\\bottomrule
\\end{tabular}}
\\caption{Per-family transfer comparator WU-AUROC. Canonical paths use target outcomes and report eligible/complete mixed units, so they are not a zero-target or common-population comparison. Other comparators inherit the primary complete mixed-unit population. Standalone comparator intervals are unavailable.}
\\label{tab:comparators}
\\end{table}
"""

    crosstab = recal["crosstab"]
    recalibration_tex = f"""\\begin{{table}}[htbp]
\\centering
\\small
\\setlength{{\\tabcolsep}}{{5pt}}
\\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\\toprule
Calibration & FPR $<1\\%$ & FPR $>95\\%$ & Not extreme \\\\
\\midrule
Fallback & {crosstab['fallback']['low']} & {crosstab['fallback']['high']} & {crosstab['fallback']['not_extreme']} \\\\
No fallback & {crosstab['no_fallback']['low']} & {crosstab['no_fallback']['high']} & {crosstab['no_fallback']['not_extreme']} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Frozen target-label recalibration draws. Six extreme-FPR draws occur without fallback, so fallback alone does not explain the instability.}}
\\label{{tab:recalibration-fallback}}
\\end{{table}}
"""
    return {
        "population_flow.tex": population_tex,
        "alarm_operating.tex": operating_tex,
        "population_alarm.tex": population_alarm_tex,
        "calibration_policy.tex": calibration_tex,
        "comparators.tex": comparators_tex,
        "recalibration_fallback.tex": recalibration_tex,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 revision audit",
        "",
        "**Status:** Post-result descriptive. No model was fitted and no frozen result, score, calibration map, or threshold was changed.",
        "",
        "## Population flow",
        "",
        "| Family | Accepted | Complete | Mixed runs | Mixed units | Mixed clusters | Other complete |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["population_flow"][family]
        lines.append(
            f"| {DISPLAY[family]} | {row['accepted']:,} | {row['complete']:,} | "
            f"{row['mixed_runs']:,} | {row['mixed_units']:,} | {row['mixed_clusters']:,} | "
            f"{row['other_runs']:,} |"
        )
    totals = report["population_flow"]["totals"]
    lines.append(
        f"| **Total** | **{totals['accepted']:,}** | **{totals['complete']:,}** | "
        f"**{totals['mixed_runs']:,}** | **{totals['mixed_units']:,}** | — | "
        f"**{totals['other_runs']:,}** |"
    )
    lines += [
        "",
        "## Operating point",
        "",
        "| Family | TP | FP | FN | TN | Precision | Recall | Alert rate | Prevalence |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["operating"][family]["all"]
        lines.append(
            f"| {DISPLAY[family]} | {row['tp']:,} | {row['fp']:,} | {row['fn']:,} | "
            f"{row['tn']:,} | {pct(row['precision'])}% | {pct(row['recall'])}% | "
            f"{pct(row['alert_rate'])}% | {pct(row['prevalence'])}% |"
        )
    lines += [
        "",
        "## Mixed versus other complete runs",
        "",
        "| Family | All FPR/TPR | Mixed FPR/TPR | Other FPR/TPR |",
        "|---|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["operating"][family]
        lines.append(
            f"| {DISPLAY[family]} | {pct(row['all']['fpr'])}/{pct(row['all']['tpr'])} | "
            f"{pct(row['mixed']['fpr'])}/{pct(row['mixed']['tpr'])} | "
            f"{pct(row['other']['fpr'])}/{pct(row['other']['tpr'])} |"
        )
    lines += [
        "",
        "## Calibration policy",
        "",
        "| Held out | Slope | Intercept | Threshold | Weighted calibration FPR |",
        "|---|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["calibration"][family]
        lines.append(
            f"| {DISPLAY[family]} | {row['slope']:.4f} | {row['intercept']:.4f} | "
            f"{row['threshold']:.4f} | {pct(row['achieved_weighted_calibration_fpr'])}% |"
        )
    lines += [
        "",
        "## Comparator WU-AUROC",
        "",
        "| Family | Transfer | Count | Pooled linear | Tree | Canonical | Canonical units |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["comparators"][family]
        canonical = row["canonical_path"]
        lines.append(
            f"| {DISPLAY[family]} | {row['transfer']['wu_auroc']:.3f} | "
            f"{row['call_count']['wu_auroc']:.3f} | {row['pooled_linear']['wu_auroc']:.3f} | "
            f"{row['tree']['wu_auroc']:.3f} | {canonical['wu_auroc']:.3f} | "
            f"{canonical['mixed_units_eligible']}/{canonical['mixed_units_complete']} |"
        )
    crosstab = report["recalibration"]["crosstab"]
    lines += [
        "",
        "## Recalibration fallback overlap",
        "",
        "| Calibration | FPR <1% | FPR >95% | Not extreme |",
        "|---|---:|---:|---:|",
        f"| Fallback | {crosstab['fallback']['low']} | {crosstab['fallback']['high']} | {crosstab['fallback']['not_extreme']} |",
        f"| No fallback | {crosstab['no_fallback']['low']} | {crosstab['no_fallback']['high']} | {crosstab['no_fallback']['not_extreme']} |",
        "",
        f"Frozen result SHA-256: `{report['inputs']['results']['sha256']}`.",
        "",
    ]
    return "\n".join(lines)


@functools.lru_cache(maxsize=1)
def build_report() -> dict[str, Any]:
    results, calibration_audit, source_eval, identity, predictions = read_inputs()
    if len(predictions) != 105255:
        raise AssertionError(f"prediction rows {len(predictions)} != 105255")
    if not np.array_equal(
        predictions["alarm"].to_numpy(dtype=bool),
        predictions["calibrated_risk"].to_numpy() >= predictions["threshold"].to_numpy(),
    ):
        raise AssertionError("alarm does not equal calibrated risk >= threshold")

    population: dict[str, Any] = {}
    operating: dict[str, Any] = {}
    operating_bootstrap: dict[str, Any] = {}
    for family in FAMILIES:
        frame = predictions[predictions["family"] == family].copy()
        population[family] = population_row(family, frame, results, identity)
        operating[family] = operating_rows(frame)
        operating_bootstrap[family] = bootstrap_operating(frame)
        expected_all = calibration_audit["per_family"][family]["target_all_runs"]["confusion"]
        expected_mixed = calibration_audit["per_family"][family]["target_mixed_unit_runs"]["confusion"]
        for group, expected in (("all", expected_all), ("mixed", expected_mixed)):
            got = {key: operating[family][group][key] for key in ("tp", "fp", "tn", "fn")}
            if got != expected:
                raise AssertionError(f"{family} {group}: {got} != {expected}")

    population["totals"] = {
        key: sum(population[family][key] for family in FAMILIES)
        for key in ("accepted", "complete", "mixed_runs", "mixed_units", "other_runs")
    }
    population["mixed_run_share"] = population["totals"]["mixed_runs"] / population["totals"]["complete"]
    expected_totals = {
        "accepted": 105576,
        "complete": 105255,
        "mixed_runs": 26873,
        "mixed_units": 4035,
        "other_runs": 78382,
    }
    if population["totals"] != expected_totals:
        raise AssertionError(f"population totals {population['totals']} != {expected_totals}")

    report = {
        "schema": "phase1-revision-audit/1.0",
        "status": "post-result descriptive; no model fit; frozen results unchanged",
        "inputs": {
            name: {"path": str(path.relative_to(RESEARCH)), "sha256": expected}
            for name, (path, expected) in INPUTS.items()
        },
        "code_sha256": sha256(Path(__file__).resolve()),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "family_order": list(FAMILIES),
        "bootstrap": {
            "resamples": RESAMPLES,
            "seed": SEED,
            "unit": "target task cluster, jointly across mixed and other subgroups",
            "interval": "percentile 2.5/97.5",
        },
        "population_flow": population,
        "operating": operating,
        "operating_bootstrap": operating_bootstrap,
        "source_constituents": source_constituents(source_eval),
        "calibration": calibration_rows(results, source_eval),
        "comparators": comparator_rows(results),
        "recalibration": recalibration_rows(results),
        "assertions": {
            "hashes_match": True,
            "prediction_rows": len(predictions),
            "alarm_rule_matches": True,
            "confusion_counts_match_audit": True,
            "population_totals_match": True,
        },
    }
    return report


def output_texts(report: dict[str, Any]) -> dict[Path, str]:
    texts = {
        REPORT_JSON: json.dumps(report, indent=2, sort_keys=True) + "\n",
        REPORT_MD: render_markdown(report),
    }
    for name, text in render_tex(report).items():
        texts[GENERATED / name] = text
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare deterministic outputs")
    args = parser.parse_args()
    report = build_report()
    texts = output_texts(report)
    if args.check:
        failures = []
        for path, expected in texts.items():
            if not path.is_file() or path.read_text() != expected:
                failures.append(str(path.relative_to(WORKSPACE)))
        if failures:
            raise SystemExit("output mismatch: " + ", ".join(failures))
        print(f"ok: checked {len(texts)} Phase 1 outputs")
        return
    GENERATED.mkdir(parents=True, exist_ok=True)
    for path, text in texts.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
