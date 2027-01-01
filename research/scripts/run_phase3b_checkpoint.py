"""Phase 3B: observable fixed-call checkpoint (post-result exploratory).

Default (``--preflight``) runs every gate that must pass before fitting and fits
nothing: output paths absent (no overwrite), the package preflight script,
PROTOCOL_3B freeze and pinned hash, pinned COMMON hash and inputs, software
versions, no earlier 3B attempt in the global log, the S0 sequence table byte,
manifest and logical hashes and invariants, the frozen feature-table logical
hash rebuilt from the sequences (clarification B3), frozen hashes, complete-case
counts and grouping leaks (frozen runner ``prepare``).

``--execute`` repeats the preflight, refits the four frozen 75% outer folds and
stops unless they reproduce ``reports/failure_transfer_results.json`` and the
frozen prediction scores within the COMMON tolerance. Only then does it build
the checkpoint features (k = 5 primary; 3, 10, 20 secondary), apply the
feasibility gates, fit feasible cells with the frozen ``outer_fold`` (12
features, and again with the constant ``call_count`` to verify the 12-vs-13
convention) and write ``reports/phase3/3B/{phase3b_checkpoint.json,
phase3b_checkpoint.md,MANIFEST.json}``, each created exclusively. No run-level
output is written. The global attempt log is never edited.

At most 8 worker processes, one numerical thread each.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

from trace_slicing import failure_transfer_model as ftm  # noqa: E402
from trace_slicing import phase3_checkpoint as pc  # noqa: E402
from trace_slicing import phase3_lineage_controls as plc  # noqa: E402
from trace_slicing import phase3_sequence as ps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phase3_prep_2026-12-31"
OUT = ROOT / "reports/phase3/3B"
STUDY = "3B"
PROTOCOL_SHA256 = "d8d1103396fbfba4a5323fc6f2122f1f1830658b44b8dbee9fab67498fe2a128"
COMMON_SHA256 = "dcd9c03eedd1b86e837366d68ee968b4f47e9d1aa5d866b878425cfe57c54666"
S0_PINNED = {
    "sha256": "3bd1b65e583525fbe0d0f431bb291c8991eb6ebc41119a7bc49b261ceb1ed47c",
    "manifest_sha256": "2c7d33eddf34c33cd905cfb7e1bbd0eeca8bf6e1a002cc5a6ea21fc316a09dad",
    "logical_sha256": "aac348dd0b18d11a7859d89d13faa3309c3df84fe0c2517c72bdcbfcd26b03d1",
}
FEATURE_LOGICAL_SHA256 = "b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113"
MAX_WORKERS = 8
ATTEMPT = 3
PRIOR_ATTEMPTS = [{
    "attempt": 1, "date": "2026-12-31", "kind": "3B", "status": "failed_before_results_write",
    "stage": "frozen 75% reproduction gate (before any checkpoint fit)",
    "error": "runner-added element-wise check of refit per-run raw scores against the frozen "
             "predictions file: 2 of 11200 general_assistant runs with |score| ~ 0.004 differed "
             "by ~1.3e-11 under one BLAS thread; every frozen results field passed the COMMON "
             "tolerance in all four folds",
    "outputs_written": False, "eligible_for_defect_rerun": True,
    "remediation": "check unit credits (COMMON tolerance) and alarm decisions (exact) against "
                   "the frozen predictions instead of element-wise raw scores; report the "
                   "element-wise count; one thread and every protocol choice unchanged"}, {
    "attempt": 2, "date": "2026-12-31", "kind": "3B", "status": "failed_before_results_write",
    "stage": "12-vs-13 convention verification (after checkpoint fits, before any analysis "
             "or write)",
    "error": "runner-added element-wise check of 12- vs 13-feature target raw scores at k=5 "
             "computer_use: max |diff| 1.7e-11 near zero; C, calibration, threshold, other "
             "coefficients, call_count coefficient (0) and target ranking all agreed",
    "outcomes_printed": False, "outputs_written": False, "eligible_for_defect_rerun": True,
    "remediation": "check target unit credits (COMMON tolerance) and alarm decisions (exact); "
                   "report the element-wise count; every protocol choice unchanged"}]
FROZEN_PROGRESS = 75
CALL_COUNT_REFERENCE = 0.5
OUTPUT_NAMES = ("phase3b_checkpoint.json", "phase3b_checkpoint.md", "MANIFEST.json")
OWN_CODE = ("src/trace_slicing/phase3_checkpoint.py", "scripts/run_phase3b_checkpoint.py",
            "tests/test_phase3_checkpoint.py")
REUSED_CODE = ("src/trace_slicing/failure_transfer_model.py", "scripts/run_failure_transfer.py",
               "src/trace_slicing/feature_table.py", "src/trace_slicing/structural_features.py",
               "src/trace_slicing/phase3_sequence.py",
               "src/trace_slicing/phase3_lineage_controls.py",
               "scripts/run_phase3_preflight.py")
REPRO_KEYS = ("C", "C_selection", "calibration", "coefficients", "features", "source_rows",
              "threshold", "target_ranking", "target_all_runs", "target_mixed_unit_runs",
              "source_calibration", "source_eval_ranking")
SUMMARY_KEYS = ("C", "C_selection", "calibration", "coefficients", "features", "source_rows",
                "threshold", "target_ranking", "target_all_runs", "target_mixed_unit_runs",
                "source_calibration", "source_eval_ranking", "isolation_stages_checked")
ISOLATION_STAGES = {"C_selection", "calibration", "pairwise_fit", "scaler_fit",
                    "threshold_selection"}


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


def _stop(message: str) -> None:
    raise SystemExit(f"3B STOP: {message}")


# -- preflight --------------------------------------------------------------------------


def ensure_new(out: Path) -> None:
    existing = [n for n in OUTPUT_NAMES if (out / n).exists()]
    if existing:
        _stop(f"{out}: {existing} exist; refusing to overwrite")


def load_protocol(root: Path = ROOT) -> tuple[dict, dict]:
    pkg = root / PACKAGE.name
    protocol_path, common_path = pkg / "PROTOCOL_3B.json", pkg / "COMMON.json"
    frozen = json.loads((pkg / "PROTOCOL_3B.frozen").read_text())
    got = sha256(protocol_path)
    if got != PROTOCOL_SHA256 or frozen["sha256"] != PROTOCOL_SHA256:
        _stop(f"PROTOCOL_3B.json {got} != pinned/frozen {PROTOCOL_SHA256}")
    if sha256(common_path) != COMMON_SHA256:
        _stop("COMMON.json differs from the pinned hash")
    protocol, common = json.loads(protocol_path.read_text()), json.loads(common_path.read_text())
    if protocol["status"] != "locally frozen exploratory protocol; not executed":
        _stop("PROTOCOL_3B status changed")
    check_protocol(protocol, common)
    return protocol, common


def check_protocol(protocol: dict, common: dict) -> None:
    """The protocol values this runner encodes; any drift stops the run."""

    want = {"study": STUDY, "primary_checkpoint": 5, "secondary_checkpoints": [3, 10, 20],
            "model_refit": True, "common_protocol": "COMMON.json",
            "metrics": ["coverage", "wu_auroc", "fpr", "recall", "precision", "alert_volume"],
            "feasibility": {"calibration_must_have_both_outcomes": True,
                            "failed_family_action": "coverage only; never move k",
                            "source_families_with_fit_mixed_units_min": 2,
                            "target_configurations_min": 2, "target_mixed_units_min": 50},
            "call_count_reference": "tied WU-AUROC 0.5; no advantage criterion"}
    bad = [k for k, v in want.items() if protocol.get(k) != v]
    seq = protocol["sequence_input"]
    if {k: seq[k] for k in S0_PINNED} != S0_PINNED:
        bad.append("sequence_input hashes")
    if common["reproduction_gate"]["require_frozen_fold_reproduction_before_refit"] is not True:
        bad.append("COMMON reproduction gate")
    if common["original_result_branch"] != "no_signal":
        bad.append("original branch")
    if bad:
        _stop(f"protocol values differ from the runner: {bad}")


def global_preflight(root: Path = ROOT) -> dict:
    """The package preflight script, run as is; it must exit 0."""

    proc = subprocess.run([sys.executable, str(root / "scripts/run_phase3_preflight.py")],
                          capture_output=True, text=True, cwd=root.parent)
    if proc.returncode != 0:
        _stop(f"package preflight failed: {proc.stderr.strip()[-500:]}")
    out = json.loads(proc.stdout)
    if STUDY in out["completed"] or STUDY in out["failed_before_results_write"]:
        _stop("a 3B attempt is already logged; this runner expects only the unlogged "
              "attempt 1 failure")
    return out


def software(common: dict) -> dict:
    import pyarrow
    import scipy
    import sklearn
    got = {"python": platform.python_version(), "numpy": np.__version__,
           "scikit_learn": sklearn.__version__, "scipy": scipy.__version__,
           "pyarrow": pyarrow.__version__}
    want = {k: common["software"][k] for k in got}
    if got != want:
        _stop(f"software {got} != COMMON {want}")
    return got


def check_inputs(common: dict, root: Path = ROOT) -> dict:
    out = {}
    for name, v in sorted(common["inputs"].items()):
        got = sha256(root / v["path"])
        if got != v["sha256"]:
            _stop(f"COMMON input {name}: {got} != {v['sha256']}")
        out[name] = {"path": v["path"], "sha256": got}
    return out


def load_sequences(protocol: dict, run_ids: list[str], root: Path = ROOT
                   ) -> tuple[list[dict], dict]:
    seq = protocol["sequence_input"]
    path, manifest = root / seq["path"], root / seq["manifest"]
    got = {"sha256": sha256(path), "manifest_sha256": sha256(manifest)}
    if got["sha256"] != S0_PINNED["sha256"] or got["manifest_sha256"] != \
            S0_PINNED["manifest_sha256"]:
        _stop(f"S0 byte hashes {got} != pinned")
    rows = ps.read_parquet(path)
    got["logical_sha256"] = ps.logical_sha256(rows)
    if got["logical_sha256"] != S0_PINNED["logical_sha256"]:
        _stop(f"S0 logical sha256 {got['logical_sha256']} != pinned")
    got["summary"] = ps.validate(rows, run_ids)
    rebuilt = pc.rebuilt_feature_logical_sha256(rows)
    if rebuilt != FEATURE_LOGICAL_SHA256:
        _stop(f"frozen feature rows rebuilt from S0: {rebuilt} != {FEATURE_LOGICAL_SHA256}")
    got["rebuilt_frozen_feature_logical_sha256"] = rebuilt
    return rows, got


def preflight(out: Path) -> dict[str, Any]:
    ensure_new(out)
    protocol, common = load_protocol()
    pre = global_preflight()
    sw = software(common)
    inputs = check_inputs(common)
    rft = _module("run_failure_transfer", ROOT / "scripts/run_failure_transfer.py")
    prereg, data, checks = rft.prepare()
    seq_rows, s0 = load_sequences(protocol, data.run_id.tolist())
    code = {p: sha256(ROOT / p) for p in OWN_CODE + REUSED_CODE}
    for key in ("src/trace_slicing/failure_transfer_model.py", "scripts/run_failure_transfer.py",
                "src/trace_slicing/feature_table.py"):
        frozen_results = json.loads((ROOT / common["inputs"]["results"]["path"]).read_text())
        if code[key] != frozen_results["code_sha256"][key]:
            _stop(f"{key} changed since the frozen run")
    report = {"status": "preflight passed", "protocol_sha256": PROTOCOL_SHA256,
              "common_sha256": COMMON_SHA256, "package_preflight": pre, "software": sw,
              "inputs_sha256": inputs, "s0": s0, "frozen_counts": checks["counts"],
              "grouping_leaks": checks["grouping_leaks"], "code_sha256": code,
              "attempt_log_sha256": sha256(PACKAGE / "EXECUTION_ATTEMPTS.json"),
              "threads": thread_config()}
    return {"report": report, "protocol": protocol, "common": common, "prereg": prereg,
            "data": data, "seq_rows": seq_rows}


def thread_config() -> dict:
    return {"env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                   "MKL_NUM_THREADS")},
            "pools": [{k: i.get(k) for k in ("internal_api", "num_threads")}
                      for i in threadpool_info()]}


# -- workers ----------------------------------------------------------------------------

_STATE: dict[str, Any] = {}


def _init_worker() -> None:
    threadpool_limits(1)


def _fit(task: tuple[str, int, str]) -> dict[str, Any]:
    """One outer fold: ``(variant, k, target)``; variant ``frozen75``, ``c12`` or ``c13``."""

    variant, k, target = task
    data = _STATE["datasets"][(variant, k)]
    t0 = time.time()
    fold = ftm.outer_fold(data, k, target, _STATE["prereg"])
    tgt = data.family == target
    return {"variant": variant, "k": k, "target": target, "seconds": time.time() - t0,
            "summary": {key: fold[key] for key in SUMMARY_KEYS},
            "credits": fold["_unit_credits"], "target_scores": fold["_scores"][tgt]}


def run_pool(tasks: list, workers: int) -> dict[tuple, dict]:
    if workers <= 1 or len(tasks) <= 1:
        with threadpool_limits(1):
            done = [_fit(t) for t in tasks]
    else:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=ctx,
                                 initializer=_init_worker) as pool:
            done = []
            for r in pool.map(_fit, tasks, chunksize=1):
                done.append(r)
                print(f"fit {r['variant']} k={r['k']} {r['target']} {r['seconds']:.0f}s "
                      f"({len(done)}/{len(tasks)})", file=sys.stderr, flush=True)
    return {(r["variant"], r["k"], r["target"]): r for r in done}


# -- execution --------------------------------------------------------------------------


def frozen_scores(data: ftm.Data, common: dict) -> tuple[np.ndarray, np.ndarray]:
    """Frozen 75% primary raw scores (NaN where none) and alarm flags per manifest row."""

    import pyarrow.parquet as pq

    table = pq.read_table(ROOT / common["inputs"]["predictions"]["path"],
                          columns=["run_id", "family", "raw_score", "alarm"]).to_pylist()
    index = {r: i for i, r in enumerate(data.run_id)}
    out = np.full(len(data), np.nan)
    alarm = np.zeros(len(data), bool)
    for row in table:
        i = index[row["run_id"]]
        if data.family[i] != row["family"] or not np.isnan(out[i]):
            _stop(f"prediction row mismatch for {row['run_id']}")
        out[i] = row["raw_score"]
        alarm[i] = row["alarm"]
    if not np.array_equal(~np.isnan(out), ftm.complete(data, FROZEN_PROGRESS)):
        _stop("frozen predictions do not cover exactly the complete 75% runs")
    return out, alarm


def reproduce(fits: dict, frozen: dict, frozen_score: np.ndarray, frozen_alarm: np.ndarray,
              data: ftm.Data, families: list[str], common: dict) -> dict[str, Any]:
    rtol, atol = common["reproduction_gate"]["rtol"], common["reproduction_gate"]["atol"]
    out = {}
    for target in families:
        fit = fits[("frozen75", FROZEN_PROGRESS, target)]
        ref = frozen["by_progress"][str(FROZEN_PROGRESS)]["transfer"][target]
        bad = [k for k in REPRO_KEYS if not pc.close(fit["summary"][k], ref[k], rtol, atol)]
        tgt = data.family == target
        # Per-run raw scores near zero carry last-bit noise (attempt 1: 2 of 11200 GA runs
        # with |score| ~ 0.004 differed by ~1e-11), which an element-wise rtol cannot absorb.
        # The gate therefore checks what the analysis uses: unit credits (within the COMMON
        # tolerance) and alarm decisions (exactly) against the frozen predictions file.
        scores = np.full(len(data), np.nan)
        scores[tgt] = fit["target_scores"]
        ok = tgt & ~np.isnan(frozen_score)
        if not np.array_equal(~np.isnan(scores) & tgt, ok):
            bad.append("target_score_support")
        mine = ftm.unit_credits(scores, data.y, data.unit, ok)
        theirs = ftm.unit_credits(frozen_score, data.y, data.unit, ok)
        if not pc.close({str(u): v[0] for u, v in mine.items()},
                        {str(u): v[0] for u, v in theirs.items()}, rtol, atol):
            bad.append("unit_credits_vs_frozen_predictions")
        risk = ftm.calibrate(scores, fit["summary"]["calibration"]["slope"],
                             fit["summary"]["calibration"]["intercept"])
        alarm_mismatch = int((ok & ((risk >= fit["summary"]["threshold"]) !=
                                    frozen_alarm)).sum())
        if alarm_mismatch:
            bad.append("alarms_vs_frozen_predictions")
        n_close = int(np.isclose(fit["target_scores"], frozen_score[tgt], rtol=rtol,
                                 atol=atol)[ok[tgt]].sum())
        out[target] = {"wu_auroc": fit["summary"]["target_ranking"]["within_unit_auroc"],
                       "frozen_wu_auroc": ref["target_ranking"]["within_unit_auroc"],
                       "threshold_abs_diff": abs(fit["summary"]["threshold"] - ref["threshold"]),
                       "max_abs_score_diff": float(np.nanmax(np.abs(
                           fit["target_scores"] - frozen_score[tgt]))),
                       "runs_scores_within_elementwise_tolerance": n_close,
                       "runs_with_frozen_score": int(ok.sum()),
                       "alarm_mismatches": alarm_mismatch,
                       "mismatched_fields": bad, "pass": not bad}
    return out


def alarms(fit: dict) -> np.ndarray:
    s = fit["summary"]
    risk = ftm.calibrate(fit["target_scores"], s["calibration"]["slope"],
                         s["calibration"]["intercept"])
    return ~np.isnan(fit["target_scores"]) & (risk >= s["threshold"])


def verify_convention(c12: dict, c13: dict, common: dict) -> dict[str, Any]:
    """12-vs-13 (clarification B2): the constant call_count changes nothing."""

    rtol, atol = common["reproduction_gate"]["rtol"], common["reproduction_gate"]["atol"]
    s12, s13 = c12["summary"], c13["summary"]
    coef = s13["coefficients"]["call_count"]
    rest13 = {k: v for k, v in s13["coefficients"].items() if k != "call_count"}
    checks = {
        "C_equal": s12["C"] == s13["C"],
        "threshold_close": pc.close(s12["threshold"], s13["threshold"], rtol, atol),
        "calibration_close": pc.close(s12["calibration"], s13["calibration"], rtol, atol),
        "other_coefficients_close": pc.close(s12["coefficients"], rest13, rtol, atol),
        "call_count_coefficient_zero": abs(coef) <= atol,
        # attempt 2: raw scores near zero differ by ~1e-11 (lbfgs path in 13 vs 12
        # dimensions), so the check is on what the analysis uses, as in the 75% gate
        "target_unit_credits_close": pc.close(
            {str(u): v[0] for u, v in c12["credits"].items()},
            {str(u): v[0] for u, v in c13["credits"].items()}, rtol, atol),
        "target_alarms_equal": bool(np.array_equal(alarms(c12), alarms(c13))),
        "target_wu_auroc_close": pc.close(s12["target_ranking"], s13["target_ranking"],
                                          rtol, atol),
    }
    within = np.isclose(c12["target_scores"], c13["target_scores"], rtol=rtol, atol=atol,
                        equal_nan=True)
    return {"pass": all(checks.values()), "checks": checks, "call_count_coefficient": coef,
            "target_rows_scores_within_elementwise_tolerance": int(within.sum()),
            "target_rows": int(len(within)),
            "max_abs_score_diff": float(np.nanmax(np.abs(c12["target_scores"] -
                                                         c13["target_scores"]))),
            "wu_auroc_12": s12["target_ranking"]["within_unit_auroc"],
            "wu_auroc_13": s13["target_ranking"]["within_unit_auroc"]}


def build_checkpoints(data: ftm.Data, seq_rows: list[dict], ks: list[int]
                      ) -> tuple[dict, dict, np.ndarray]:
    by_run = {r["run_id"]: r for r in seq_rows}
    run_ids = data.run_id.tolist()
    final_n = np.array([by_run[r]["final_call_count"] for r in run_ids])
    datasets, status = {}, {}
    for k in ks:
        X13, st = pc.checkpoint_matrix(by_run, run_ids, k, pc.FROZEN_FEATURES)
        scored = np.array([s is None for s in st])
        if not (X13[scored, 0] == k).all() or np.isnan(X13[scored]).any() or \
                not np.isnan(X13[~scored]).all():
            _stop(f"checkpoint {k}: call_count not constant or cohort mask inconsistent")
        cols12 = [pc.FROZEN_FEATURES.index(c) for c in pc.CHECKPOINT_FEATURES]
        datasets[("c12", k)] = pc.with_matrix(data, k, X13[:, cols12], pc.CHECKPOINT_FEATURES)
        datasets[("c13", k)] = pc.with_matrix(data, k, X13, pc.FROZEN_FEATURES)
        status[k] = st
    return datasets, status, final_n


def analyse_cell(k: int, target: str, data: ftm.Data, fit: dict, status: np.ndarray,
                 final_n: np.ndarray, frozen_score: np.ndarray, cluster_of: dict,
                 common: dict) -> dict[str, Any]:
    n, seed = common["uncertainty"]["bootstrap_resamples"], common["uncertainty"]["bootstrap_seed"]
    s = fit["summary"]
    tgt = data.family == target
    scored = tgt & np.array([v is None for v in status])
    scores = np.full(len(data), np.nan)
    scores[tgt] = fit["target_scores"]
    if np.isnan(scores[scored]).any() or not np.isnan(scores[tgt & ~scored]).all():
        raise pc.CheckpointError(f"k={k} {target}: scores outside the scored cohort")
    risk = ftm.calibrate(scores, s["calibration"]["slope"], s["calibration"]["intercept"])
    alarm = scored & (risk >= s["threshold"])
    credits = fit["credits"]
    return {
        "model": {key: s[key] for key in ("C", "C_selection", "calibration", "coefficients",
                                          "features", "source_rows", "threshold",
                                          "isolation_stages_checked", "source_calibration",
                                          "source_eval_ranking")},
        "wu_auroc": s["target_ranking"]["within_unit_auroc"],
        "target_ranking": s["target_ranking"],
        "wu_auroc_bootstrap": ftm.cluster_bootstrap(credits, cluster_of, resamples=n, seed=seed),
        "versus_call_count_reference": pc.versus_constant(credits, cluster_of,
                                                          CALL_COUNT_REFERENCE,
                                                          resamples=n, seed=seed),
        "alarms": pc.alarm_metrics(alarm, data.y, scored, tgt),
        "frozen_operating_metrics": {"scored_cohort": s["target_all_runs"],
                                     "mixed_unit_runs": s["target_mixed_unit_runs"]},
        "terminal_at_k": pc.terminal_share(final_n, k, scored, data.y, alarm),
        "common_support": pc.common_support(scores, frozen_score, data, scored, target,
                                            cluster_of, resamples=n, seed=seed),
    }


def execute(ctx: dict, workers: int, start: float) -> dict[str, Any]:
    protocol, common, prereg, data = ctx["protocol"], ctx["common"], ctx["prereg"], ctx["data"]
    families = [f["id"] for f in prereg["primary_families"]]
    frozen = json.loads((ROOT / common["inputs"]["results"]["path"]).read_text())
    frozen_score, frozen_alarm = frozen_scores(data, common)
    _STATE.update(prereg=prereg, datasets={("frozen75", FROZEN_PROGRESS): data})
    print("reproduction gate: frozen 75% folds", file=sys.stderr, flush=True)
    fits = run_pool([("frozen75", FROZEN_PROGRESS, t) for t in families], workers)
    repro = reproduce(fits, frozen, frozen_score, frozen_alarm, data, families, common)
    if not all(v["pass"] for v in repro.values()):
        _stop(f"frozen 75% reproduction mismatch; nothing fitted or written: "
              f"{json.dumps(repro)}")
    print("reproduction gate passed", file=sys.stderr, flush=True)

    ks = [protocol["primary_checkpoint"], *protocol["secondary_checkpoints"]]
    datasets, status, final_n = build_checkpoints(data, ctx["seq_rows"], ks)
    _STATE["datasets"].update(datasets)
    configuration = plc.configuration_of(data)
    cells: dict[str, dict[str, Any]] = {}
    tasks = []
    for k in ks:
        cells[str(k)] = {}
        for target in families:
            d = datasets[("c12", k)]
            feas = pc.feasibility(d, k, target, configuration, protocol["feasibility"])
            cells[str(k)][target] = {
                "coverage": pc.coverage(d, status[k], final_n, k, target, configuration),
                "feasibility": feas}
            if feas["feasible"]:
                tasks += [("c12", k, target), ("c13", k, target)]
    print(f"checkpoint fits: {len(tasks)}", file=sys.stderr, flush=True)
    fits.update(run_pool(tasks, workers))
    cluster_of = pc.unit_clusters(data)
    for k in ks:
        for target in families:
            cell = cells[str(k)][target]
            if not cell["feasibility"]["feasible"]:
                cell["result"] = None
                cell["note"] = "feasibility gate failed: coverage only; k not moved"
                continue
            c12, c13 = fits[("c12", k, target)], fits[("c13", k, target)]
            cell["convention_12_vs_13"] = verify_convention(c12, c13, common)
            if not cell["convention_12_vs_13"]["pass"]:
                _stop(f"k={k} {target}: 12-vs-13 convention check failed")
            cell["result"] = analyse_cell(k, target, datasets[("c12", k)], c12, status[k],
                                          final_n, frozen_score, cluster_of, common)
    primary = str(protocol["primary_checkpoint"])
    pvals = {t: c["result"]["versus_call_count_reference"]["p_one_sided_le_zero"]
             for t, c in cells[primary].items() if c["result"] is not None}
    iso_ok = all(set(f["summary"]["isolation_stages_checked"]) == ISOLATION_STAGES
                 for f in fits.values())
    gates = {
        "package_preflight": "pass", "protocol_and_common_pinned": "pass",
        "s0_byte_manifest_logical_hashes": "pass",
        "frozen_feature_rows_rebuilt_from_s0": "pass",
        "frozen_hashes_counts_grouping": "pass",
        "frozen_75_reproduction": {"pass": True, "detail": repro},
        "isolation_stages_checked_every_fit": iso_ok,
        "convention_12_vs_13_all_fitted_cells": all(
            c["convention_12_vs_13"]["pass"] for kk in cells.values() for c in kk.values()
            if c.get("result") is not None),
        "feasibility": {k: {t: c["feasibility"]["feasible"] for t, c in v.items()}
                        for k, v in cells.items()},
    }
    if not iso_ok:
        _stop("isolation stages missing in a fit")
    return {
        "checkpoints": cells,
        "primary_checkpoint": int(primary),
        "holm_primary": {"scope": f"k={primary}, checkpoint WU-AUROC minus tied call-count "
                         f"reference 0.5, feasible families {sorted(pvals)}",
                         "p_one_sided_le_zero": pvals, "holm_adjusted": ftm.holm(pvals)},
        "gates": gates,
        "fit_seconds_total": sum(f["seconds"] for f in fits.values()),
        "fits_total": len(fits),
    }


# -- outputs ----------------------------------------------------------------------------


def unfavorable(results: dict) -> list[str]:
    """Null and unfavorable outcomes, stated plainly (protocol requires them)."""

    out = []
    p = str(results["primary_checkpoint"])
    for k, cells in results["checkpoints"].items():
        for t, c in cells.items():
            tag = f"k={k} {t}"
            if c["result"] is None:
                failed = [n for n, v in c["feasibility"]["checks"].items() if not v["pass"]]
                out.append(f"{tag}: infeasible ({', '.join(failed)}); coverage only")
                continue
            r = c["result"]
            lo, hi = r["wu_auroc_bootstrap"]["ci95"]
            if lo <= CALL_COUNT_REFERENCE:
                out.append(f"{tag}: WU-AUROC {r['wu_auroc']:.4f}, 95% CI [{lo:.4f}, {hi:.4f}] "
                           "includes or lies below 0.5")
            fpr = r["alarms"]["conditional_on_cohort"]["fpr"]
            if fpr is not None and abs(fpr - ftm.MAX_FPR) > 0.05:
                out.append(f"{tag}: cohort FPR {fpr:.4f} deviates from 0.10 by more than 0.05")
            cs = r["common_support"]
            if cs.get("available"):
                ie = cs["information_effect"]
                if ie["point"] < 0:
                    out.append(f"{tag}: information effect {ie['point']:+.4f} "
                               f"[{ie['ci95'][0]:+.4f}, {ie['ci95'][1]:+.4f}] (checkpoint "
                               "below frozen 75% on identical units)")
        if k == p:
            adj = results["holm_primary"]["holm_adjusted"]
            out += [f"k={k} {t}: Holm-adjusted p {v:.4f} >= 0.05 versus 0.5"
                    for t, v in sorted(adj.items()) if v >= 0.05]
    return out


def fmt(v: Any, spec: str = ".4f") -> str:
    return "n/a" if v is None else format(v, spec)


def report_md(doc: dict) -> str:
    res = doc["results"]
    L = ["# Phase 3B: observable fixed-call checkpoint", "",
         "Status: post-result exploratory. " + doc["claim_boundary"], "",
         f"Runtime {doc['runtime_seconds']:.0f} s; {doc['workers']} workers, one numerical "
         "thread each. Decision instant: immediately after call k is issued. Cohort: runs "
         "reaching call k (N >= k), minus frozen truncated traces and runs with an unnamed "
         "call among calls 1..k. Features: the 12 frozen primary features on calls 1..k "
         "(constant call_count dropped; 12-vs-13 verified numerically).", "", "## Gates", ""]
    g = res["gates"]
    L += [f"- {k}: {v}" for k, v in g.items() if k not in ("frozen_75_reproduction",
                                                            "feasibility")]
    L.append("- frozen 75% reproduction: " + ", ".join(
        f"{t} {'pass' if v['pass'] else 'FAIL'} (|Δthreshold| {v['threshold_abs_diff']:.1e}, "
        f"max |Δscore| {v['max_abs_score_diff']:.1e})"
        for t, v in g["frozen_75_reproduction"]["detail"].items()))
    L += ["", "## Coverage and feasibility", "",
          "| k | target | starting | reaching | truncated | unnamed ≤k | scored | share | "
          "fail/succ | mixed units | clusters | configs | terminal@k | feasible |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, cells in res["checkpoints"].items():
        for t, c in cells.items():
            v, ex = c["coverage"], c["coverage"]["excluded"]
            L.append(f"| {k} | {t} | {v['starting_runs']} | {v['reaching_runs']} | "
                     f"{ex['truncated']} | {ex['name_missing_first_k']} | {v['scored_runs']} | "
                     f"{fmt(v['scored_share_of_starting'], '.3f')} | {v['scored_failures']}/"
                     f"{v['scored_successes']} | {v['mixed_units']} | "
                     f"{v['mixed_unit_clusters']} | {v['configurations_mixed']} | "
                     f"{fmt(v['terminal_at_k']['share'], '.3f')} | "
                     f"{'yes' if c['feasibility']['feasible'] else 'NO'} |")
    L += ["", "## Ranking and alarms (feasible cells)", "",
          "| k | target | WU-AUROC [95% CI] | C | FPR cohort / start | recall cohort / start | "
          "precision | alerts (per start) | terminal@k alarms |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, cells in res["checkpoints"].items():
        for t, c in cells.items():
            r = c["result"]
            if r is None:
                continue
            a, b = r["alarms"], r["wu_auroc_bootstrap"]
            co, st = a["conditional_on_cohort"], a["over_starting_runs"]
            L.append(f"| {k} | {t} | {r['wu_auroc']:.4f} [{b['ci95'][0]:.4f}, "
                     f"{b['ci95'][1]:.4f}] | {r['model']['C']} | {fmt(co['fpr'])} / "
                     f"{fmt(st['fpr'])} | {fmt(co['recall'])} / {fmt(st['recall'])} | "
                     f"{fmt(a['precision'])} | {a['alert_volume']} ({fmt(st['alert_rate'])}) | "
                     f"{fmt(r['terminal_at_k']['share_alarms'], '.3f')} |")
    hp = res["holm_primary"]
    L += ["", f"Primary contrast ({hp['scope']}): " + ", ".join(
        f"{t} p={hp['p_one_sided_le_zero'][t]:.4f}, Holm {hp['holm_adjusted'][t]:.4f}"
        for t in sorted(hp["holm_adjusted"])), "",
          "## Common support versus frozen 75% (task-cluster bootstrap, 2000 resamples, "
          "seed 31415)", "",
          "| k | target | support units / original | checkpoint | frozen75 support | "
          "frozen75 original | Δinformation [CI] (paired) | Δpopulation [CI] (joint) |",
          "|---|---|---|---|---|---|---|---|"]
    for k, cells in res["checkpoints"].items():
        for t, c in cells.items():
            r = c["result"]
            if r is None or not r["common_support"].get("available"):
                continue
            cs, w = r["common_support"], r["common_support"]["wu_auroc"]
            ie, pe = cs["information_effect"], cs["population_effect"]
            L.append(f"| {k} | {t} | {cs['support_units']}/{cs['original_units']} | "
                     f"{w['checkpoint_on_support']:.4f} | {w['frozen75_on_support']:.4f} | "
                     f"{w['frozen75_original']:.4f} | {ie['point']:+.4f} [{ie['ci95'][0]:+.4f}, "
                     f"{ie['ci95'][1]:+.4f}] | {pe['point']:+.4f} [{pe['ci95'][0]:+.4f}, "
                     f"{pe['ci95'][1]:+.4f}] |")
    L += ["", "## Null and unfavorable outcomes", ""]
    L += [f"- {u}" for u in doc["unfavorable_and_null"]] or ["- none"]
    L += ["", "## Caveats", ""] + [f"- {c}" for c in CAVEATS]
    return "\n".join(L) + "\n"


CAVEATS = [
    "Post-result exploratory: cannot alter the original no_signal branch, primary feature "
    "set, thresholds or claims; 3A outcome-by-length patterns were known when 3B was run "
    "(3B was frozen before 3A).",
    "The cohort conditions on reaching call k, which is itself post-decision information for "
    "short runs; the over-starting-runs denominators charge non-reaching runs as unalarmed.",
    "call_count is constant at a fixed call, so the call-count comparator is tied at 0.5 by "
    "construction; no advantage criterion is applied.",
    "Common-support effects compare against the frozen 75% scores, which use information "
    "after call k for most runs; they describe population and information shifts, not a "
    "deployable comparison.",
    "No run-level output is written; unit credits stay in memory.",
]


def write_exclusive(path: Path, text: str) -> str:
    with path.open("x") as f:
        f.write(text)
    return sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true", help="gates only (default)")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        _stop(f"--workers must be 1..{MAX_WORKERS}")
    start = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    with threadpool_limits(1):
        ctx = preflight(args.out)
    if not args.execute:
        print(json.dumps({k: v for k, v in ctx["report"].items()
                          if k not in ("inputs_sha256", "package_preflight")},
                         indent=2, sort_keys=True, default=str))
        return
    np.seterr(over="ignore")
    with threadpool_limits(1):
        results = execute(ctx, args.workers, start)
    protocol = ctx["protocol"]
    doc = {"schema": "failure-transfer-phase3-3b-results/1.0", "study": STUDY,
           "status": "post-result exploratory", "claim_boundary": protocol["claim_boundary"],
           "implementation_clarifications": pc.__doc__.split(
               "Implementation clarifications")[1].strip(),
           "protocol": protocol, "preflight": ctx["report"], "results": results,
           "caveats": CAVEATS, "workers": args.workers, "threads_per_worker": 1,
           "started_utc": started_utc, "runtime_seconds": time.time() - start,
           "attempt": ATTEMPT, "prior_attempts": PRIOR_ATTEMPTS}
    doc["unfavorable_and_null"] = unfavorable(results)
    args.out.mkdir(parents=True, exist_ok=True)
    ensure_new(args.out)
    outputs = {
        OUTPUT_NAMES[0]: write_exclusive(args.out / OUTPUT_NAMES[0], json.dumps(
            doc, indent=2, sort_keys=True, default=str) + "\n"),
        OUTPUT_NAMES[1]: write_exclusive(args.out / OUTPUT_NAMES[1], report_md(doc)),
    }
    rel = {f"reports/phase3/3B/{n}": h for n, h in outputs.items()}
    manifest = {
        "schema": "failure-transfer-phase3-3b-manifest/1.0", "study": STUDY,
        "protocol": {"path": "phase3_prep_2026-12-31/PROTOCOL_3B.json",
                     "sha256": PROTOCOL_SHA256},
        "common": {"path": "phase3_prep_2026-12-31/COMMON.json", "sha256": COMMON_SHA256},
        "s0": {k: v for k, v in ctx["report"]["s0"].items() if k != "summary"},
        "inputs_sha256": ctx["report"]["inputs_sha256"],
        "code_sha256": ctx["report"]["code_sha256"],
        "outputs_sha256": outputs, "runtime_seconds": doc["runtime_seconds"],
        "workers": args.workers, "threads_per_worker": 1,
        "attempt_log": {
            "path": "phase3_prep_2026-12-31/EXECUTION_ATTEMPTS.json",
            "note": "not edited by this runner; owner appends the proposed entry",
            "proposed_prior_entries": PRIOR_ATTEMPTS,
            "proposed_entry": {"attempt": ATTEMPT, "date": "2026-12-31", "kind": STUDY,
                               "status": "completed",
                               "runtime_seconds": round(doc["runtime_seconds"], 1),
                               "workers": args.workers, "threads_per_worker": 1,
                               "outputs": rel, "original_result_changed": False}},
    }
    mh = write_exclusive(args.out / OUTPUT_NAMES[2],
                         json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"outputs": rel, "manifest_sha256": mh,
                      "runtime_seconds": doc["runtime_seconds"],
                      "unfavorable_and_null": doc["unfavorable_and_null"]}, indent=2))


if __name__ == "__main__":
    main()
