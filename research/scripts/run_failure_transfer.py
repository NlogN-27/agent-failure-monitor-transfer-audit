"""Failure-transfer experiment runner under the frozen preregistration.

Default is a dry run: it verifies every frozen hash and complete-case count and
writes ``reports/failure_transfer_plan.json`` (counts, grids, pair counts, output
paths, code hashes). It fits no model and computes no score.

``--execute`` runs the frozen analysis and writes
``reports/failure_transfer_results.json``; it refuses to overwrite an existing
results file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import feature_table as ft
from trace_slicing import target_assisted_baselines as tab

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "reports/failure_transfer_plan.json"
RESULTS = ROOT / "reports/failure_transfer_results.json"
CODE = ("src/trace_slicing/failure_transfer_model.py", "scripts/run_failure_transfer.py",
        "src/trace_slicing/target_assisted_baselines.py", "src/trace_slicing/feature_table.py",
        "scripts/audit_structural_feature_coverage.py")
CLARIFICATIONS = ROOT / ftm.CLARIFICATIONS_PATH


def load_clarifications(path: Path = CLARIFICATIONS) -> tuple[dict, str]:
    """The pre-result decision record; its constants must equal the code's."""

    record = json.loads(path.read_text())
    want = {
        "ablation_groups": {k: list(v) for k, v in ftm.ABLATIONS.items()},
        "recalibration_sizes": list(ftm.RECALIBRATION_SIZES),
        "lineage_rules": [list(r) for r in ftm.LINEAGE_RULES],
        "sensitivities": {k: list(v) for k, v in ftm.SENSITIVITIES.items()},
        "canonical_path": {"threshold": tab.THRESHOLD, "min_references": tab.MIN_REFERENCES,
                           "progress": tab.PROGRESS},
        "max_false_alarm_rate": ftm.MAX_FPR,
    }
    got = record["encoded_constants"]
    if got != want:
        bad = sorted(k for k in want if got.get(k) != want[k])
        raise ftm.FrozenInputError(f"clarification record differs from code: {bad}")
    if record.get("model_results_included") is not False:
        raise ftm.FrozenInputError("clarification record must contain no model results")
    return record, ftm.sha256_file(path)


def _logical(path: Path) -> str:
    return ft.logical_sha256(ft.read_parquet(path))


def prepare(root: Path = ROOT) -> tuple[dict, ftm.Data, dict]:
    prereg = ftm.load_prereg(root)
    hashes = ftm.verify_frozen_inputs(root, prereg, logical_sha256=_logical)
    features = tuple(prereg["intended_primary_features"])
    if features != ft.FEATURES:
        raise ftm.FrozenInputError("feature table columns differ from the frozen feature list")
    inputs = prereg["frozen_inputs"]
    rows = ft.read_parquet(root / inputs["feature_table"]["path"])
    data = ftm.load_data(root / inputs["dataset_manifest"]["path"], rows, features)
    counts = ftm.check_frozen_counts(data, prereg)
    leaks = ftm.grouping_leaks(data)
    if any(leaks.values()):
        raise ftm.FrozenInputError(f"grouping leaks {leaks}")
    sensitivities = ftm.check_sensitivity_counts(data)
    return prereg, data, {"hashes": hashes, "counts": counts, "grouping_leaks": leaks,
                          "sensitivities": sensitivities}


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def execute(prereg: dict, data: ftm.Data) -> dict[str, Any]:
    families = [f["id"] for f in prereg["primary_families"]]
    seeds = prereg["seeds"]
    primary = prereg["primary_progress"]
    cluster_of = dict(zip(data.unit, data.cluster))
    out: dict[str, Any] = {"by_progress": {}}
    for progress in (primary, *prereg["secondary_progress"]):
        level: dict[str, Any] = {"transfer": {}, "call_count_only": {}, "within_family": {}}
        for target in families:
            print(f"progress {progress} hold out {target}", file=sys.stderr, flush=True)
            level["transfer"][target] = ftm.outer_fold(
                data, progress, target, prereg, diagnostics=progress == primary, seeds=seeds)
            level["call_count_only"][target] = ftm.outer_fold(
                data, progress, target, prereg, columns=("call_count",))
            level["within_family"][target] = ftm.within_family_reference(
                data, progress, target, prereg)
        out["by_progress"][str(progress)] = level

    level = out["by_progress"][str(primary)]
    per_family, pvalues, bootstrap = {}, {}, {}
    for fam in families:
        tr, cc, wf = (level[k][fam] for k in ("transfer", "call_count_only", "within_family"))
        per_family[fam] = {
            "transfer": tr["target_ranking"]["within_unit_auroc"],
            "call_count": cc["target_ranking"]["within_unit_auroc"],
            "within": wf["within_unit_auroc"],
            "fpr_deviation": tr["target_all_runs"]["false_alarm_deviation"],
            "fpr_deviation_mixed_unit_runs": tr["target_mixed_unit_runs"][
                "false_alarm_deviation"],
        }
        bootstrap[fam] = {
            "transfer": ftm.cluster_bootstrap(tr["_unit_credits"], cluster_of),
            "transfer_minus_call_count": ftm.cluster_bootstrap(
                tr["_unit_credits"], cluster_of, other=cc["_unit_credits"]),
            "within_family": ftm.cluster_bootstrap(wf["_unit_credits"], cluster_of),
        }
        pvalues[fam] = bootstrap[fam]["transfer_minus_call_count"]["p_one_sided_le_zero"]
    falsification = {}
    for target in families:
        source = data.family != target
        falsification[target] = {
            name: ftm.outer_fold(data, primary, target, prereg,
                                 columns=[f for f in data.features if f not in removed]
                                 )["target_ranking"]
            for name, removed in ftm.ABLATIONS.items()}
        falsification[target].update({
            "shuffled_within_source_units": {
                str(seed): ftm.outer_fold(
                    data, primary, target, prereg,
                    source_labels=ftm.shuffle_within_units(data.y, data.unit, source, seed),
                )["target_ranking"] for seed in seeds},
        })
    out["primary_metrics"] = {
        fam: dict(v, transfer_minus_within=None if None in (v["transfer"], v["within"])
                  else v["transfer"] - v["within"],
                  transfer_minus_call_count=None if None in (v["transfer"], v["call_count"])
                  else v["transfer"] - v["call_count"])
        for fam, v in per_family.items()}
    out["bootstrap"] = bootstrap
    out["holm_adjusted_p_transfer_minus_call_count"] = ftm.holm(pvalues)
    out["falsification"] = falsification
    out["result_branch"] = ftm.classify_branch(per_family)
    out["secondary"] = secondary(prereg, data, level)
    out["comparators"] = comparators(prereg, data)
    out["extra_families"] = {
        "injection": "AgentDojo: sensitivity-only, not in outer folds, never alters branches",
        "terminal": "Terminal-Bench 2: sensitivity-only, not in outer folds, never alters "
        "branches"}
    return _strip(out)


def secondary(prereg: dict, data: ftm.Data, level: dict) -> dict[str, Any]:
    """Recalibration, breakdowns, lineage holdout and family-restriction sensitivities."""

    families = [f["id"] for f in prereg["primary_families"]]
    primary, seeds = prereg["primary_progress"], prereg["seeds"]
    out: dict[str, Any] = {"recalibration": {}, "breakdowns": {}, "lineage_holdout": {},
                           "sensitivities": {}}
    for target in families:
        tr = level["transfer"][target]
        out["recalibration"][target] = ftm.target_recalibration(
            data, primary, target, tr["_scores"], tr["threshold"], ftm.RECALIBRATION_SIZES,
            seeds)
        keep, shared = ftm.lineage_holdout_keep(data, target)
        sources = ftm.lineage_source_families(data, target, keep)
        if not shared:
            out["lineage_holdout"][target] = {"available": False,
                                              "reason": "no identifiable target lineage"}
        elif len(sources) < 2:
            out["lineage_holdout"][target] = {
                "available": False, "shared_lineages": shared, "source_families": sources,
                "reason": "fewer than two source families remain for family-out C selection"}
        else:
            fold = ftm.outer_fold(data, primary, target, prereg, source_keep=keep)
            out["lineage_holdout"][target] = {"available": True, "shared_lineages": shared,
                                              "source_families": sources, **fold}
    for fam, flag in ftm.BREAKDOWNS.items():
        out["breakdowns"][fam] = {
            "transfer": ftm.breakdown(level["transfer"][fam]["_unit_credits"], data, flag),
            "call_count_only": ftm.breakdown(level["call_count_only"][fam]["_unit_credits"],
                                             data, flag),
            "within_family": ftm.breakdown(level["within_family"][fam]["_unit_credits"],
                                           data, flag)}
    for name, (family, rule, _expected) in ftm.SENSITIVITIES.items():
        print(f"sensitivity {name}", file=sys.stderr, flush=True)
        sub = data.subset(ftm.sensitivity_mask(data, name))
        out["sensitivities"][name] = {
            "family": family, "rule": rule,
            "transfer": ftm.outer_fold(sub, primary, family, prereg),
            "call_count_only": ftm.outer_fold(sub, primary, family, prereg,
                                              columns=("call_count",)),
            "within_family": ftm.within_family_reference(sub, primary, family, prereg)}
    return out


def comparators(prereg: dict, data: ftm.Data) -> dict[str, Any]:
    families = [f["id"] for f in prereg["primary_families"]]
    primary = prereg["primary_progress"]
    out: dict[str, Any] = {
        "chance": {"within_unit_auroc": 0.5, "note": "by definition of pair credit"},
        "source_identity_probe": {"frozen_report": prereg["frozen_inputs"][
            "source_identity_report"]},
        "difficulty_oracle": {f: ftm.difficulty_oracle(data, primary, f) for f in families},
    }
    loaders = _loaders()
    wanted = set(data.run_id.tolist())

    def streams():
        for family in families:
            for name, options in loaders.FAMILIES[family]:
                print(f"streaming {name} for canonical path", file=sys.stderr, flush=True)
                yield name, loaders.source_runs(name, options, None)

    records = tab.collect(streams(), wanted)
    if set(records) != wanted:
        raise ftm.FrozenInputError("canonical-path stream does not match the manifest")
    rid = data.run_id.tolist()
    c75, c100 = ftm.complete(data, primary), ftm.complete(data, 100)
    out["canonical_path"] = {}
    for family in families:
        m = data.family == family
        ids = [r for r, k in zip(rid, m) if k]
        scored = tab.scores(
            {r: records[r] for r in ids},
            dict(zip(rid, data.model_key)), dict(zip(rid, data.y.tolist())),
            dict(zip(rid, c75.tolist())), dict(zip(rid, c100.tolist())))
        out["canonical_path"][family] = tab.evaluate(data, family, scored)
    return out


def _loaders():
    import importlib.util

    path = ROOT / "scripts/audit_structural_feature_coverage.py"
    spec = importlib.util.spec_from_file_location("audit_structural_feature_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="fit the frozen models (default: dry run, no model)")
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    if args.execute and args.results.exists():
        raise SystemExit(f"{args.results} exists; refusing to overwrite results")

    prereg, data, checks = prepare()
    clarifications, clarifications_sha = load_clarifications()
    base = {
        "implementation_clarifications": {"path": ftm.CLARIFICATIONS_PATH,
                                          "sha256": clarifications_sha},
        "preregistration": {"path": ftm.PREREG_PATH, "raw_sha256": ftm.PREREG_RAW_SHA256,
                            "canonical_sha256": ftm.PREREG_CANONICAL_SHA256},
        "frozen_input_sha256": checks["hashes"],
        "frozen_counts_reproduced": checks["counts"],
        "grouping_leaks": checks["grouping_leaks"],
        "code_sha256": {path: ftm.sha256_file(ROOT / path) for path in CODE},
    }
    if not args.execute:
        plan = {
            "schema": "failure-transfer-plan/0.1",
            "execute": False,
            "model_scores": None,
            "note": "dry run: hashes and counts verified; no model fitted, no score computed",
            **base,
            "features": list(data.features),
            "progress": {"primary": prereg["primary_progress"],
                         "secondary": prereg["secondary_progress"]},
            "grids": {
                "primary_pairwise_C": prereg["models"]["primary_pairwise_linear"]["C_grid"],
                "pooled_linear_C": prereg["models"]["secondary_pooled_linear"]["C_grid"],
                "tree": ftm.tree_grid(prereg["models"]["secondary_tree"]),
            },
            "seeds": prereg["seeds"],
            "threshold": {"max_false_alarm_rate": ftm.MAX_FPR},
            "bootstrap": {"resamples": 2000, "seed": 31415, "unit": "task cluster"},
            "clarification_decisions": [d["id"] for d in clarifications["decisions"]],
            "matrices": ftm.plan(data, prereg),
            "outputs": {"plan": str(args.plan), "results": str(args.results)},
            "executed_analyses_on_execute": [
                "primary pairwise transfer at 75/25/50/100",
                "call_count-only pairwise transfer at every progress",
                "within-family nested grouped reference at every progress",
                "pooled linear and tree diagnostics at 75 (tree per seed)",
                "falsification at 75: without call_count, count_length, repetition; "
                "within-source-unit shuffle per seed",
                "task-cluster bootstrap, Holm correction, result branch",
                "20- and 100-label target recalibration per seed (not zero-target)",
                "chance, task-difficulty oracle, frozen source-identity reference",
                "target-assisted canonical-path comparator (not zero-target)",
                "shared model-lineage holdout where identifiable and feasible",
                "MCP per-service and SWE per-dataset breakdowns",
                "computer_use and MCP family-restriction sensitivities",
                "AgentDojo and Terminal-Bench 2 recorded as outside the outer folds",
            ],
            "not_implemented_yet": [],
        }
        args.plan.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"plan": str(args.plan), "execute": False}, sort_keys=True))
        return
    np.seterr(over="ignore")
    results = {"schema": "failure-transfer-results/0.1", "execute": True, **base,
               **execute(prereg, data)}
    args.results.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"results": str(args.results),
                      "branch": results["result_branch"]["branch"]}, sort_keys=True))


if __name__ == "__main__":
    main()
