"""Phase 3C: shared-lineage exclusion with matched controls (post-result exploratory).

Default is a dry run: preflight, frozen hashes and counts, configuration
inventory and Control B matching counts; it fits no model and writes
``reports/phase3/3C/plan.json``. ``--execute`` first reproduces the frozen
lineage holdout (GA 0.4712879409351928 on 3415 fit runs, SWE 0.5218166418075605
on 6695) and stops on any mismatch; then it fits the full-source fold,
Control A and Control B, and writes results, a Markdown report, a WITHHELD
note, local-only unit credits and a hash manifest under ``reports/phase3/3C``.
Existing outputs are never overwritten.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

from trace_slicing import failure_transfer_model as ftm  # noqa: E402
from trace_slicing import phase3_lineage_controls as plc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phase3_prep_2026-12-31"
OUT = ROOT / "reports/phase3/3C"
PROTOCOL_SHA256 = "44e4c9db0157c5580a2a0b0ca1353ef07dd31219f14f00a8c5ba73141030df54"
COMMON_SHA256 = "dcd9c03eedd1b86e837366d68ee968b4f47e9d1aa5d866b878425cfe57c54666"
MAX_WORKERS = 8
PROGRESS = 75
CODE = ("src/trace_slicing/phase3_lineage_controls.py", "scripts/run_phase3c_lineage_controls.py",
        "tests/test_phase3_lineage_controls.py", "scripts/run_phase3_preflight.py")
OUTPUT_NAMES = ("results.json", "REPORT.md", "WITHHELD.md", "manifest.json",
                "local_only/unit_credits.json")
GUARDED = OUTPUT_NAMES + ("REPRODUCTION_FAILURE.json",)
UNAVAILABLE = ("computer_use", "mcp")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_new(out: Path, names=OUTPUT_NAMES) -> None:
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise SystemExit(f"{out}: {existing} exist; refusing to overwrite")


def load_protocol() -> tuple[dict, dict]:
    protocol_path, common_path = PACKAGE / "PROTOCOL_3C.json", PACKAGE / "COMMON.json"
    if sha256(protocol_path) != PROTOCOL_SHA256:
        raise ftm.FrozenInputError("PROTOCOL_3C.json differs from its frozen hash")
    if sha256(common_path) != COMMON_SHA256:
        raise ftm.FrozenInputError("COMMON.json differs from the pinned hash")
    return json.loads(protocol_path.read_text()), json.loads(common_path.read_text())


def preflight(common: dict) -> dict[str, Any]:
    """The package preflight plus pinned software versions."""

    pre = _module("run_phase3_preflight", ROOT / "scripts/run_phase3_preflight.py")
    for name, value in common["inputs"].items():
        if sha256(ROOT / value["path"]) != value["sha256"]:
            raise ftm.FrozenInputError(f"{name} hash mismatch")
    protocols = [pre.verify_protocol(s) for s in pre.STUDIES]
    import pyarrow
    import scipy
    import sklearn
    got = {"python": platform.python_version(), "numpy": np.__version__,
           "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
           "pyarrow": pyarrow.__version__}
    want = {k: common["software"][k] for k in got}
    if got != want:
        raise ftm.FrozenInputError(f"software {got} != {want}")
    return {"inputs_checked": sorted(common["inputs"]), "protocols": protocols,
            "software": got, "status": "pass"}


# -- worker state (inherited by fork) --------------------------------------------------

_STATE: dict[str, Any] = {}


def _fit(task: tuple[str, str, list[str] | None]) -> dict[str, Any]:
    label, target, kept = task
    data, prereg = _STATE["data"], _STATE["prereg"]
    keep = None if kept is None else plc.keep_mask(data, target, kept)
    t0 = time.time()
    fold = ftm.outer_fold(data, PROGRESS, target, prereg, source_keep=keep)
    source = data.family != target
    fams = sorted(set(data.family[source & (keep if keep is not None else True)]))
    return {
        "label": label, "target": target, "seconds": time.time() - t0,
        "wu_auroc": fold["target_ranking"]["within_unit_auroc"],
        "summary": {k: fold[k] for k in ("C", "C_selection", "calibration", "coefficients",
                                         "source_rows", "threshold", "target_ranking",
                                         "isolation_stages_checked", "source_eval_ranking",
                                         "target_all_runs", "target_mixed_unit_runs",
                                         "source_calibration")},
        "source_families": fams,
        "credits": {str(u): v for u, v in fold["_unit_credits"].items()},
    }


def _init_worker() -> None:
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


# -- planning --------------------------------------------------------------------------


def plan(data: ftm.Data, protocol: dict) -> dict[str, Any]:
    cb = protocol["control_b"]
    out: dict[str, Any] = {"targets": {}, "unavailable": {}}
    for target in UNAVAILABLE:
        keep, shared = ftm.lineage_holdout_keep(data, target)
        sources = ftm.lineage_source_families(data, target, keep)
        reason = ("target lineage unavailable" if not shared else
                  "fewer than two source families remain" if len(sources) < 2 else None)
        if reason != protocol["unavailable_targets"][target]:
            raise ftm.FrozenInputError(f"{target}: unavailability reason {reason!r} differs")
        out["unavailable"][target] = {"reason": reason, "shared_lineages": shared,
                                      "source_families_after_removal": sources,
                                      "workaround": "none (protocol)"}
    for target in protocol["targets"]:
        keep_frozen, shared = ftm.lineage_holdout_keep(data, target)
        configs = plc.inventory(data, target, PROGRESS)
        roles = plc.roles(configs, shared)
        observed = plc.observed_kept(configs, roles)
        if not np.array_equal(plc.keep_mask(data, target, observed), keep_frozen):
            raise ftm.FrozenInputError(f"{target}: configuration set != frozen lineage mask")
        fit = ftm.complete(data, PROGRESS) & (data.partition == "fit") & (data.family != target)
        fit_runs = int((fit & keep_frozen).sum())
        want = protocol["reproduction_targets"][f"{target}_fit_runs"]
        if fit_runs != want:
            raise ftm.FrozenInputError(f"{target}: lineage fit runs {fit_runs} != {want}")
        control_a = plc.control_a_kept(configs, roles)
        a_fit = int((fit & plc.keep_mask(data, target, control_a)).sum())
        b = plc.control_b_sets(configs, roles, target, cb["draws"],
                               cb["match_runs_relative_tolerance"],
                               cb["match_fit_mixed_units_relative_tolerance"])
        out["targets"][target] = {
            "shared_lineages": list(shared),
            "family_roles": {"emptied": list(roles.emptied), "untouched": list(roles.untouched),
                             "partly_affected": list(roles.partly)},
            "inventory": {fam: [dict(c.__dict__, name=c.name,
                                     removed_by_lineage=c.lineage in shared)
                                for c in cs] for fam, cs in configs.items()},
            "observed_lineage": {"kept_configurations": observed, "fit_runs": fit_runs},
            "control_a": {"kept_configurations": control_a, "fit_runs": a_fit,
                          "dropped_families": list(roles.emptied),
                          "equals_full_source": not roles.emptied},
            "control_b": {"per_family_matching": b["per_family"],
                          "distinct_matching_sets_excluding_observed":
                              b["distinct_matching_sets"],
                          "enumerated_all": b["enumerated_all"],
                          "used_draws": len(b["used"]),
                          "used_draw_keys": [k for k, _ in b["used"]],
                          "feasibility": plc.feasibility(
                              b["distinct_matching_sets"],
                              protocol["feasibility"]["minimum_distinct_matching_sets"])},
            "_used": b["used"],
        }
    return out


def _strip(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


# -- execution -------------------------------------------------------------------------


def reproduce(frozen: dict, fits: dict, protocol: dict, common: dict) -> dict[str, Any]:
    """Observed lineage and full-source refits against the frozen result file."""

    rtol, atol = common["reproduction_gate"]["rtol"], common["reproduction_gate"]["atol"]
    keys = ("C", "C_selection", "calibration", "coefficients", "source_rows", "threshold",
            "target_ranking", "target_all_runs", "target_mixed_unit_runs",
            "source_calibration", "source_eval_ranking")
    out = {}
    for target in protocol["targets"]:
        for label, ref in (("observed_lineage", frozen["secondary"]["lineage_holdout"][target]),
                           ("full_source", frozen["by_progress"]["75"]["transfer"][target])):
            fit = fits[(label, target)]
            bad = [k for k in keys if not plc.close(fit["summary"][k], ref[k], rtol, atol)]
            out[f"{target}/{label}"] = {"wu_auroc": fit["wu_auroc"],
                                        "frozen_wu_auroc": ref["target_ranking"][
                                            "within_unit_auroc"],
                                        "fit_runs": fit["summary"]["source_rows"]["fit"],
                                        "mismatched_fields": bad, "pass": not bad}
        want = protocol["reproduction_targets"]
        o = fits[("observed_lineage", target)]
        if not np.isclose(o["wu_auroc"], want[f"{target}_wu_auroc"], rtol=rtol, atol=atol) or \
                o["summary"]["source_rows"]["fit"] != want[f"{target}_fit_runs"]:
            out[f"{target}/observed_lineage"]["pass"] = False
    return out


def run_pool(tasks: list, workers: int) -> list[dict]:
    if workers <= 1:
        _init_worker()
        return [_fit(t) for t in tasks]
    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_init_worker) as pool:
        results = []
        for i, r in enumerate(pool.map(_fit, tasks, chunksize=1)):
            results.append(r)
            if (i + 1) % 20 == 0 or i + 1 == len(tasks):
                print(f"fits {i + 1}/{len(tasks)}", file=sys.stderr, flush=True)
        return results


def analyse(planned: dict, fits: dict, draws: dict, data: ftm.Data, common: dict
            ) -> dict[str, Any]:
    cluster_of = {str(u): c for u, c in zip(data.unit, data.cluster)}
    n, seed = common["uncertainty"]["bootstrap_resamples"], common["uncertainty"]["bootstrap_seed"]
    out: dict[str, Any] = {}
    p_forward, p_reverse = {}, {}
    for target, info in planned["targets"].items():
        obs = fits[("observed_lineage", target)]
        full = fits[("full_source", target)]
        ctl_a = fits[("control_a", target)] if ("control_a", target) in fits else full
        b = draws[target]
        values = [d["wu_auroc"] for d in b]
        res: dict[str, Any] = {
            "wu_auroc": {"observed_lineage": obs["wu_auroc"], "full_source": full["wu_auroc"],
                         "control_a": ctl_a["wu_auroc"],
                         "control_b_mean": float(np.mean(values)) if values else None},
            "fit_runs": {"observed_lineage": obs["summary"]["source_rows"]["fit"],
                         "full_source": full["summary"]["source_rows"]["fit"],
                         "control_a": ctl_a["summary"]["source_rows"]["fit"]},
            "chosen_C": {"observed_lineage": obs["summary"]["C"],
                         "full_source": full["summary"]["C"],
                         "control_a": ctl_a["summary"]["C"]},
            "control_a_equals_full_source": info["control_a"]["equals_full_source"],
            "primary_empirical_rank": plc.empirical_rank(obs["wu_auroc"], values),
            "control_b_draw_spread": plc.draw_spread(values),
            "control_b_draws": [
                {"key": d["key"], "wu_auroc": d["wu_auroc"], "C": d["summary"]["C"],
                 "fit_runs": d["summary"]["source_rows"]["fit"],
                 "calibration_runs": d["summary"]["source_rows"]["calibration"],
                 "kept_configurations": d["kept"]} for d in b],
            "control_b_C_counts": {str(c): sum(d["summary"]["C"] == c for d in b)
                                   for c in sorted({d["summary"]["C"] for d in b})},
            "seed_spread": {
                "pairwise_fit": "deterministic lbfgs (frozen clarification 7); no seed enters "
                "observed, full-source, Control A or Control B fits; seed spread is 0 by "
                "construction and is not estimated",
                "control_draw_spread_is_matched_set_variability": True,
                "cluster_uncertainty": "task-cluster bootstrap on paired contrasts below"},
        }
        cb_mean = plc.mean_credits([d["credits"] for d in b]) if b else None
        contrasts = {
            "observed_minus_full_source": plc.paired_contrast(
                obs["credits"], full["credits"], cluster_of, n, seed),
            "observed_minus_control_a": plc.paired_contrast(
                obs["credits"], ctl_a["credits"], cluster_of, n, seed),
        }
        if cb_mean is not None:
            contrasts["observed_minus_control_b_mean"] = plc.paired_contrast(
                obs["credits"], cb_mean, cluster_of, n, seed)
            contrasts["control_a_minus_control_b_mean"] = plc.paired_contrast(
                ctl_a["credits"], cb_mean, cluster_of, n, seed)
            p_forward[target] = contrasts["observed_minus_control_b_mean"][
                "p_one_sided_difference_le_zero"]
            p_reverse[target] = contrasts["observed_minus_control_b_mean"][
                "p_one_sided_difference_ge_zero"]
        res["paired_target_unit_contrasts"] = contrasts
        out[target] = res
    holm = {"scope": "observed minus Control B mean, available targets only "
                     f"({sorted(p_forward)}); computer_use and mcp unavailable",
            "difference_le_zero": ftm.holm(p_forward), "difference_ge_zero": ftm.holm(p_reverse)}
    return {"by_target": out, "holm": holm}


def gates(planned: dict, repro: dict, fits: dict, draws: dict) -> dict[str, Any]:
    iso = {"C_selection", "calibration", "pairwise_fit", "scaler_fit", "threshold_selection"}
    all_fits = list(fits.values()) + [d for v in draws.values() for d in v]
    return {
        "preflight": "pass",
        "frozen_hashes_and_counts": "pass",
        "reproduction": {"pass": all(v["pass"] for v in repro.values()), "detail": repro},
        "configuration_sets_equal_frozen_lineage_mask": "pass",
        "isolation_stages_checked_every_fit": all(
            set(f["summary"]["isolation_stages_checked"]) == iso for f in all_fits),
        "control_b_feasibility": {t: v["control_b"]["feasibility"]
                                  for t, v in planned["targets"].items()},
        "fixed_targets": "target rows, complete-case mask and outcomes unchanged in every fit",
        "observed_set_excluded": all(
            d["kept"] != v["observed_lineage"]["kept_configurations"]
            for t, v in planned["targets"].items() for d in draws[t]),
    }


CAVEATS = [
    "Post-result exploratory: cannot alter the original no_signal branch, primary feature "
    "set, thresholds or claims.",
    "A decline after lineage removal is not evidence of leakage, and no result here is a "
    "leakage claim.",
    "Lineage is a coarse vendor rule on model keys; configurations, harnesses and datasets "
    "remain confounded with lineage.",
    "Control B matches kept fit runs and fit mixed units per partly affected family only; it "
    "does not match pair counts, calibration or source_eval rows, outcome balance or "
    "benchmark composition.",
    "Only general_assistant and swe are available; computer_use (no identifiable target "
    "lineage) and mcp (fewer than two source families remain) are unavailable with no "
    "workaround.",
    "Control B draws share most configurations, so draw values are not independent; the "
    "empirical rank describes the matched set, not a sampling distribution of the world.",
    "For general_assistant the whole swe family is emptied by lineage removal; Control A "
    "separates that family loss from partial removal inside mcp.",
]


def report_md(results: dict) -> str:
    lines = ["# Phase 3C: shared-lineage exclusion with matched controls", "",
             "Status: post-result exploratory. A decline is not evidence of leakage.", "",
             f"Runtime: {results['runtime_seconds']:.0f} s with {results['workers']} workers "
             "(1 BLAS/OpenMP thread each).", "", "## Gates", ""]
    g = results["gates"]
    lines += [f"- Preflight: {g['preflight']}; frozen hashes and counts: "
              f"{g['frozen_hashes_and_counts']}",
              f"- Reproduction of frozen folds: {'pass' if g['reproduction']['pass'] else 'FAIL'}",
              f"- Isolation stages checked in every fit: {g['isolation_stages_checked_every_fit']}",
              f"- Observed lineage set excluded from Control B: {g['observed_set_excluded']}", ""]
    lines += ["## Inventory and matching", ""]
    for t, v in results["plan"]["targets"].items():
        cb = v["control_b"]
        lines += [f"### {t}", "",
                  f"- Shared lineages: {', '.join(v['shared_lineages'])}",
                  f"- Families emptied / untouched / partly affected: "
                  f"{v['family_roles']['emptied']} / {v['family_roles']['untouched']} / "
                  f"{v['family_roles']['partly_affected']}",
                  f"- Fit runs: observed lineage {v['observed_lineage']['fit_runs']}, "
                  f"Control A {v['control_a']['fit_runs']}",
                  f"- Control B distinct matching sets (observed excluded): "
                  f"{cb['distinct_matching_sets_excluding_observed']}; used "
                  f"{cb['used_draws']}; enumerated all: {cb['enumerated_all']}; "
                  f"feasibility: {cb['feasibility']['status']}"]
        for fam, m in cb["per_family_matching"].items():
            lines.append(f"- {fam}: observed kept fit runs {m['observed_kept_fit_runs']}, "
                         f"fit mixed units {m['observed_kept_fit_mixed_units']}; matching "
                         f"subsets {m['matching_subsets']} of {m['subsets_examined']}")
        lines.append("")
    lines += ["## Results (75% progress, WU-AUROC)", "",
              "| target | observed lineage | full source | Control A | Control B mean | "
              "Control B SD | rank below/equal/above | p_low |", "|---|---|---|---|---|---|---|---|"]
    for t, r in results["analysis"]["by_target"].items():
        w, rk, sp = r["wu_auroc"], r["primary_empirical_rank"], r["control_b_draw_spread"]
        lines.append(f"| {t} | {w['observed_lineage']:.4f} | {w['full_source']:.4f} | "
                     f"{w['control_a']:.4f} | {w['control_b_mean']:.4f} | {sp['sd']:.4f} | "
                     f"{rk['below']}/{rk['equal']}/{rk['above']} | {rk['p_low_one_sided']:.3f} |")
    lines += ["", "Paired target-unit contrasts (task-cluster bootstrap, 2000 resamples, "
              "seed 31415):", "", "| target | contrast | difference | 95% CI | clusters |",
              "|---|---|---|---|---|"]
    for t, r in results["analysis"]["by_target"].items():
        for name, c in r["paired_target_unit_contrasts"].items():
            lines.append(f"| {t} | {name} | {c['difference']:+.4f} | "
                         f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['clusters']} |")
    lines += ["", "Control B draw quantiles are matched-set variability; the cluster CIs above "
              "are target-sample uncertainty. The pairwise fit is deterministic, so seed spread "
              "is zero by construction.", "", "## Caveats", ""]
    lines += [f"- {c}" for c in CAVEATS]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1..{MAX_WORKERS}")
    out: Path = args.out
    ensure_new(out, GUARDED if args.execute else ("plan.json",))
    start = time.time()
    protocol, common = load_protocol()
    pre = preflight(common)
    rft = _module("run_failure_transfer", ROOT / "scripts/run_failure_transfer.py")
    prereg, data, checks = rft.prepare()
    planned = plan(data, protocol)
    code = {p: sha256(ROOT / p) for p in CODE}
    inputs = {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in common["inputs"].items()}
    inputs["protocol_3c"] = {"path": "phase3_prep_2026-12-31/PROTOCOL_3C.json",
                             "sha256": PROTOCOL_SHA256}
    inputs["common"] = {"path": "phase3_prep_2026-12-31/COMMON.json", "sha256": COMMON_SHA256}
    base = {"schema": "failure-transfer-phase3-3c-results/1.0", "study": "3C",
            "status": "post-result exploratory", "claim_boundary": protocol["claim_boundary"],
            "claim_boundary_extra": protocol["claim_boundary_extra"],
            "implementation_clarifications": plc.__doc__.split("Implementation clarifications")[1],
            "preflight": pre, "frozen_counts": checks["counts"], "inputs_sha256": inputs,
            "code_sha256": code}
    out.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        doc = dict(base, execute=False, model_scores=None, plan=_strip(planned))
        (out / "plan.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"plan": str(out / "plan.json"), "execute": False}))
        return

    np.seterr(over="ignore")
    _STATE.update(data=data, prereg=prereg)
    frozen = json.loads((ROOT / common["inputs"]["results"]["path"]).read_text())
    targets = protocol["targets"]
    first = [(lbl, t, None if lbl == "full_source" else
              planned["targets"][t]["observed_lineage"]["kept_configurations"])
             for t in targets for lbl in ("observed_lineage", "full_source")]
    print("reproduction gate fits", file=sys.stderr, flush=True)
    fits = {(r["label"], r["target"]): r for r in run_pool(first, min(args.workers, len(first)))}
    repro = reproduce(frozen, fits, protocol, common)
    if not all(v["pass"] for v in repro.values()):
        (out / "REPRODUCTION_FAILURE.json").write_text(json.dumps(
            {"status": "stopped: frozen reproduction mismatch; no control fitted",
             "detail": repro}, indent=2, sort_keys=True) + "\n")
        raise SystemExit(f"reproduction mismatch: {json.dumps(repro)}")
    print("reproduction gate passed", file=sys.stderr, flush=True)
    tasks = []
    for t in targets:
        if not planned["targets"][t]["control_a"]["equals_full_source"]:
            tasks.append(("control_a", t, planned["targets"][t]["control_a"][
                "kept_configurations"]))
        if planned["targets"][t]["control_b"]["feasibility"]["status"] != "unavailable":
            tasks += [(f"control_b:{k}", t, kept) for k, kept in planned["targets"][t]["_used"]]
    done = run_pool(tasks, args.workers)
    draws: dict[str, list] = {t: [] for t in targets}
    for r in done:
        if r["label"] == "control_a":
            fits[("control_a", r["target"])] = r
        else:
            r["key"] = r["label"].split(":", 1)[1]
            r["kept"] = dict(planned["targets"][r["target"]]["_used"])[r["key"]]
            draws[r["target"]].append(r)
    analysis = analyse(planned, fits, draws, data, common)
    results = dict(base, execute=True, plan=_strip(planned), analysis=analysis,
                   gates=gates(planned, repro, fits, draws), caveats=CAVEATS,
                   workers=args.workers, runtime_seconds=time.time() - start,
                   fit_seconds_total=sum(f["seconds"] for f in list(fits.values()) + done),
                   fits_total=len(fits) + sum(len(v) for v in draws.values()),
                   attempt={"attempt": 1, "command": " ".join(sys.argv),
                            "design_changed": False})
    local = {"note": "local-only unit-level credits; listed in WITHHELD.md",
             "fits": {f"{k[0]}|{k[1]}": v["credits"] for k, v in fits.items()},
             "control_b": {t: {d["key"]: d["credits"] for d in v} for t, v in draws.items()}}
    (out / "local_only").mkdir(exist_ok=True)
    (out / "local_only/unit_credits.json").write_text(json.dumps(local, sort_keys=True) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "REPORT.md").write_text(report_md(results))
    (out / "WITHHELD.md").write_text(
        "# Withheld local-only outputs (3C)\n\n- `local_only/unit_credits.json`: per target "
        "mixed-unit pair credits for every fit. Unit-level, local only; not for release.\n")
    manifest = {"schema": "failure-transfer-phase3-3c-manifest/1.0",
                "inputs_sha256": inputs, "code_sha256": code,
                "outputs_sha256": {n: sha256(out / n) for n in OUTPUT_NAMES
                                   if n != "manifest.json"},
                "runtime_seconds": results["runtime_seconds"], "workers": args.workers,
                "threads_per_worker": 1}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    summary = {t: {"observed": r["wu_auroc"]["observed_lineage"],
                   "control_a": r["wu_auroc"]["control_a"],
                   "control_b_mean": r["wu_auroc"]["control_b_mean"],
                   "rank": r["primary_empirical_rank"]}
               for t, r in analysis["by_target"].items()}
    print(json.dumps({"results": str(out / "results.json"), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
