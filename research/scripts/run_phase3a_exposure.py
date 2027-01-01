"""Phase 3A full-sequence exposure audit (post-result exploratory).

Follows ``phase3_prep_2026-12-31/COMMON.json`` and ``PROTOCOL_3A.json``. Fits no
model and changes no frozen score, risk, threshold or alarm. Runs the Phase 3
preflight first, refuses to overwrite ``reports/phase3/3A/``, and writes
aggregate JSON, Markdown and a manifest only (no run-level rows).

Usage: ``python scripts/run_phase3a_exposure.py [--preflight-only]``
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
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from trace_slicing import failure_transfer_model as ftm  # noqa: E402
from trace_slicing import phase3_exposure as px  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phase3_prep_2026-12-31"
OUT = ROOT / "reports/phase3/3A"
PROTOCOL = PACKAGE / "PROTOCOL_3A.json"
FAMILIES = ("computer_use", "general_assistant", "mcp", "swe")
PROGRESS = 75
TOL = {"rtol": 1e-9, "atol": 1e-12}
CODE = (
    "scripts/run_phase3a_exposure.py",
    "src/trace_slicing/phase3_exposure.py",
    "tests/test_phase3_exposure.py",
    "scripts/run_phase3_preflight.py",
    "scripts/run_failure_transfer.py",
    "src/trace_slicing/failure_transfer_model.py",
    "src/trace_slicing/feature_table.py",
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _runner():
    spec = importlib.util.spec_from_file_location(
        "run_failure_transfer", ROOT / "scripts/run_failure_transfer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def preflight() -> dict:
    """Phase 3 preflight, 3A protocol identity, pinned inputs and software versions."""

    if OUT.exists():
        raise SystemExit(f"refusing to overwrite existing {OUT.relative_to(ROOT)}")
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/run_phase3_preflight.py")],
                          capture_output=True, text=True, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(f"Phase 3 preflight failed:\n{proc.stderr}")
    gate = json.loads(proc.stdout)
    common = json.loads((PACKAGE / "COMMON.json").read_text())
    protocol = json.loads(PROTOCOL.read_text())
    frozen = json.loads((PACKAGE / "PROTOCOL_3A.frozen").read_text())
    if sha(PROTOCOL) != frozen["sha256"]:
        raise SystemExit("PROTOCOL_3A.json hash differs from its freeze record")
    if protocol["model_refit"] is not False or protocol["study"] != "3A":
        raise SystemExit("unexpected 3A protocol content")
    if protocol["common_protocol"] != "COMMON.json":
        raise SystemExit("3A does not point to COMMON.json")
    if common["original_result_sha256"] != sha(ROOT / common["inputs"]["results"]["path"]):
        raise SystemExit("original result file hash mismatch")
    for name in protocol["inputs"]:
        spec = common["inputs"][name]
        if sha(ROOT / spec["path"]) != spec["sha256"]:
            raise SystemExit(f"{name} hash mismatch")
    import pyarrow
    import scipy
    import sklearn
    got = {"python": platform.python_version(), "numpy": np.__version__,
           "pyarrow": pyarrow.__version__, "scipy": scipy.__version__,
           "scikit_learn": sklearn.__version__}
    bad = {k: (v, common["software"][k]) for k, v in got.items() if v != common["software"][k]}
    if bad:
        raise SystemExit(f"software differs from COMMON.json: {bad}")
    return {"preflight_stdout": gate, "protocol_sha256": frozen["sha256"],
            "common_sha256": sha(PACKAGE / "COMMON.json"), "software": got,
            "input_sha256": {k: v["sha256"] for k, v in common["inputs"].items()},
            "protocol_inputs": protocol["inputs"], "uncertainty": common["uncertainty"]}


def load_predictions(data: ftm.Data) -> dict[str, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(ROOT / "reports/failure_transfer_primary_predictions.parquet",
                          columns=["run_id", "family", "unit_id", "cluster_id", "label",
                                   "raw_score", "calibrated_risk", "threshold", "alarm",
                                   "mixed_unit"]).to_pydict()
    index = {r: i for i, r in enumerate(data.run_id)}
    rows = np.array([index[r] for r in table["run_id"]])
    complete = ftm.complete(data, PROGRESS)
    if len(set(rows.tolist())) != len(rows) or set(rows.tolist()) != set(
            np.flatnonzero(complete).tolist()):
        raise px.ExposureAssertionError("prediction rows != complete 75% runs")
    pred = {k: np.array(v, dtype=object if k in ("run_id", "family", "unit_id", "cluster_id")
                        else None) for k, v in table.items()}
    pred["row"] = rows
    checks = {"family": data.family[rows], "unit_id": data.unit[rows],
              "cluster_id": data.cluster[rows]}
    for key, want in checks.items():
        if not (pred[key] == want).all():
            raise px.ExposureAssertionError(f"prediction {key} differs from manifest")
    if not (pred["label"].astype(int) == data.y[rows]).all():
        raise px.ExposureAssertionError("prediction labels differ from manifest")
    if not (pred["alarm"] == (pred["calibrated_risk"] >= pred["threshold"])).all():
        raise px.ExposureAssertionError("frozen alarms differ from risk >= threshold")
    return pred


def reproduce_baseline(pred: dict, frozen: dict) -> dict:
    """Frozen 75% transfer metrics must be reproduced from the prediction rows."""

    out = {}
    y = pred["label"].astype(int)
    for fam in FAMILIES:
        m = pred["family"] == fam
        mixed = px.remaining_mixed(pred["unit_id"], y, m)
        if not (pred["mixed_unit"][m] == mixed[m]).all():
            raise px.ExposureAssertionError(f"{fam}: frozen mixed_unit flag not reproduced")
        credits = px.unit_credits(pred["raw_score"], y, pred["unit_id"], mixed)
        f = frozen["by_progress"][str(PROGRESS)]["transfer"][fam]
        got = {"wu_auroc": float(np.mean(list(credits.values()))), "mixed_units": len(credits)}
        want = {"wu_auroc": f["target_ranking"]["within_unit_auroc"],
                "mixed_units": f["target_ranking"]["mixed_units"]}
        for name, sub in (("all_runs", m), ("mixed_unit_runs", mixed)):
            ref = f["target_all_runs" if name == "all_runs" else "target_mixed_unit_runs"]
            a = pred["alarm"][sub].astype(bool)
            got[f"{name}.runs"] = int(sub.sum())
            got[f"{name}.fpr"] = float(a[y[sub] == 0].mean())
            got[f"{name}.recall"] = float(a[y[sub] == 1].mean())
            want[f"{name}.runs"] = ref["runs"]
            want[f"{name}.fpr"] = ref["false_alarm_rate"]
            want[f"{name}.recall"] = ref["detection_rate"]
        if len(set(pred["threshold"][m].tolist())) != 1 or not np.isclose(
                pred["threshold"][m][0], f["threshold"], **TOL):
            raise px.ExposureAssertionError(f"{fam}: frozen threshold not reproduced")
        bad = {k: (got[k], want[k]) for k in want if not np.isclose(got[k], want[k], **TOL)}
        if bad:
            raise px.ExposureAssertionError(f"{fam}: baseline not reproduced {bad}")
        out[fam] = {"reproduced": sorted(want), "threshold": f["threshold"], **got}
    return out


def build(gate: dict) -> dict:
    runner = _runner()
    prereg, data, checks = runner.prepare(ROOT)
    frozen = json.loads((ROOT / "reports/failure_transfer_results.json").read_text())
    j = data.features.index("call_count")
    n75_all, n100_all = data.X[75][:, j], data.X[100][:, j]
    assertions = {
        "ceil_identity_all_accepted_runs": px.check_ceil_identity(n75_all, n100_all),
        "feature_agreement_1_to_3_all_accepted_runs": px.check_short_feature_agreement(
            data.X[75], data.X[100], n100_all, data.features),
    }
    pred = load_predictions(data)
    baseline = reproduce_baseline(pred, frozen)
    rows = pred["row"]
    n = n100_all[rows]
    if np.isnan(n).any():
        raise px.ExposureAssertionError("complete 75% runs lack a final call count")
    y = pred["label"].astype(int)
    fam, unit, cluster = pred["family"], pred["unit_id"], pred["cluster_id"]
    alarm, score = pred["alarm"].astype(bool), pred["raw_score"].astype(float)
    bins = px.exposure_bin(n)
    full_mask = np.ones(len(n), bool)
    mixed_mask = pred["mixed_unit"].astype(bool)
    unc = gate["uncertainty"]
    R, seed = unc["bootstrap_resamples"], unc["bootstrap_seed"]

    primary = {}
    shares_all = px.exposure_shares(fam, y, n, full_mask)
    for f in FAMILIES:
        m = fam == f
        primary[f] = {
            "share_1_to_3_complete_runs": px.share_bootstrap(
                (n >= 1) & (n <= 3), cluster, m, R, seed),
            "full_exposure_share_all": px.share_bootstrap(n <= 3, cluster, m, R, seed),
            "full_exposure_share_positive_calls": px.share_bootstrap(
                n <= 3, cluster, m & (n >= 1), R, seed),
        }

    sensitivities = {}
    for name, rule in px.SENSITIVITIES.items():
        keep = px.sensitivity_keep(n, name)
        per = {}
        for f in FAMILIES:
            m = fam == f
            clusters = sorted(set(cluster[m]), key=str)
            base = px.cluster_stats(clusters, cluster[m], unit[m], y[m], alarm[m], score[m],
                                    np.ones(int(m.sum()), bool))
            sens = px.cluster_stats(clusters, cluster[m], unit[m], y[m], alarm[m], score[m],
                                    keep[m])
            feasible = bool(sens.units.sum() > 0)
            weights = px.bootstrap_draws(len(clusters), R, seed)
            row = {"feasible": feasible, "clusters": len(clusters),
                   "dropped_runs": int((m & ~keep).sum()),
                   "dropped_failures": int((m & ~keep & (y == 1)).sum()),
                   "dropped_runs_in_baseline_mixed_units": int((m & ~keep & mixed_mask).sum())}
            row["metrics"] = px.compare(base, sens, weights)
            if not np.isclose(row["metrics"]["wu_auroc"]["baseline"],
                              baseline[f]["wu_auroc"], **TOL):
                raise px.ExposureAssertionError(f"{f}: bootstrap baseline WU-AUROC drift")
            b_cred = px.unit_credits(score[m], y[m], unit[m],
                                     px.remaining_mixed(unit[m], y[m], np.ones(int(m.sum()),
                                                                               bool)))
            s_cred = px.unit_credits(score[m], y[m], unit[m],
                                     px.remaining_mixed(unit[m], y[m], keep[m]))
            row["paired_common_units_wu_auroc"] = px.paired_common_units(
                b_cred, s_cred, dict(zip(unit[m], cluster[m])), R, seed)
            row["units_newly_lost"] = len(set(b_cred) - set(s_cred))
            row["units_newly_mixed"] = len(set(s_cred) - set(b_cred))
            per[f] = row
        sensitivities[name] = {"rule": rule, "by_family": per}

    return {
        "schema": "failure-transfer-phase3-3a-results/1.0",
        "protocol_schema": "failure-transfer-phase3-3a/1.0",
        "status": "post-result exploratory; original no_signal branch, features, thresholds "
                  "and claims unchanged; no model fitted",
        "definitions": {
            "N": "frozen 100%-progress call_count (final call count)",
            "complete_runs": "runs complete at the frozen 75% primary progress "
                             "(= frozen primary prediction rows)",
            "mixed_runs": "complete 75% runs in units with >=1 failure and >=1 success; "
                          "recomputed after each exclusion",
            "full_exposure": "call_count_75 == N, i.e. N <= 3 under ceil(.75 N)",
            "scores": "frozen raw_score (ranking) and frozen alarm = calibrated_risk >= "
                      "frozen threshold, unchanged",
            "coverage": "share of baseline complete runs retained",
            "mixed_unit_coverage": "share of baseline mixed units still mixed",
            "units_lost": "baseline mixed units minus remaining mixed units (net)",
            "wu_auroc": "equal-unit within-unit AUROC of raw_score over remaining mixed units",
            "fpr": "share of successes with alarm", "recall": "share of failures with alarm",
            "precision": "share of alarms that are failures",
            "alert_rate": "share of runs with alarm",
            "bootstrap": f"joint task-cluster bootstrap within family, {R} resamples, seed "
                         f"{seed}; each resample recomputes baseline and sensitivity on the "
                         "same drawn clusters; intervals only for metrics whose point "
                         "estimate changed",
            "holm": "not applied: 3A has no family primary contrast (descriptive primary)",
        },
        "assertions": assertions,
        "frozen_baseline_reproduced": baseline,
        "frozen_counts_reproduced": checks["counts"],
        "counts_complete_runs": px.count_table(fam, y, bins, full_mask),
        "counts_mixed_runs": px.count_table(fam, y, bins, mixed_mask),
        "shares_complete_runs": shares_all,
        "shares_mixed_runs": px.exposure_shares(fam, y, n, mixed_mask),
        "primary": primary,
        "sensitivities": sensitivities,
    }


def _f(v, digits=3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"


def _ci(row) -> str:
    ci = row.get("ci95")
    return "n/a" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def markdown(report: dict) -> str:
    L = ["# Phase 3A: full-sequence exposure audit (post-result exploratory)", "",
         report["status"] + ".", "",
         "`N` is the frozen 100% call count. Under `call_count_75 = ceil(0.75 N)` every run "
         "with `N <= 3` exposes its full sequence at the 75% checkpoint. Both protocol "
         "assertions passed: "
         f"{report['assertions']['ceil_identity_all_accepted_runs']['eligible_rows']} rows "
         "satisfy the ceil identity and "
         f"{report['assertions']['feature_agreement_1_to_3_all_accepted_runs']['rows']} rows "
         "with `1 <= N <= 3` have identical 75%/100% values on all 13 features.", "",
         "## Primary: share of complete runs with 1 <= N <= 3", "",
         "| Family | Runs | 1<=N<=3 | Share | 95% CI | Full-exposure share (all) | 95% CI "
         "| Full-exposure share (N>=1) | 95% CI |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for f, p in report["primary"].items():
        s = report["shares_complete_runs"][f]["all"]
        a, b, c = (p["share_1_to_3_complete_runs"], p["full_exposure_share_all"],
                   p["full_exposure_share_positive_calls"])
        L.append(f"| {f} | {s['runs']} | {s['short_1_to_3_runs']} | {_f(a['point'])} | {_ci(a)} "
                 f"| {_f(b['point'])} | {_ci(b)} | {_f(c['point'])} | {_ci(c)} |")
    for title, key in (("Complete runs", "counts_complete_runs"),
                       ("Mixed-unit runs", "counts_mixed_runs")):
        L += ["", f"## Counts by N: {title.lower()}", "",
              "| Family | Outcome | N=0 | N=1 | N=2 | N=3 | N>=4 | Total |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for f, row in report[key].items():
            for o in ("failure", "success", "all"):
                r = row[o]
                L.append(f"| {f} | {o} | " + " | ".join(str(r[b]) for b in px.BINS)
                         + f" | {r['total']} |")
    for name, s in report["sensitivities"].items():
        L += ["", f"## Sensitivity `{name}`", "", s["rule"] + "; frozen scores and alarms "
              "unchanged. Intervals: joint task-cluster bootstrap of the delta.", "",
              "| Family | Dropped runs | Mixed units (base→sens) | Units lost | Coverage "
              "| WU-AUROC base | WU-AUROC sens | Δ | Δ 95% CI | FPR Δ (all) | Recall Δ (all) "
              "| Precision Δ (all) | Alert-rate Δ (all) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for f, r in s["by_family"].items():
            mt = r["metrics"]

            def d(k, mt=mt):
                return _f(mt[k]["delta"], 4)

            w = mt["wu_auroc"]
            ci = _ci(w["delta_bootstrap"]) if w["changed"] else "unchanged"
            L.append(f"| {f} | {r['dropped_runs']} | {int(mt['mixed_units']['baseline'])}→"
                     f"{int(mt['mixed_units']['sensitivity'])} | "
                     f"{int(mt['units_lost']['sensitivity'])} | "
                     f"{_f(mt['coverage']['sensitivity'])} | {_f(w['baseline'])} | "
                     f"{_f(w['sensitivity'])} | {_f(w['delta'], 4)} | {ci} | "
                     f"{d('all_runs.fpr')} | {d('all_runs.recall')} | "
                     f"{d('all_runs.precision')} | {d('all_runs.alert_rate')} |")
        L += ["", "Paired common-unit WU-AUROC change (units mixed in both populations):", "",
              "| Family | Common units | Units with changed credit | Δ | 95% CI |",
              "|---|---:|---:|---:|---:|"]
        for f, r in s["by_family"].items():
            p = r["paired_common_units_wu_auroc"]
            if p["feasible"]:
                L.append(f"| {f} | {p['units']} | {p['units_with_changed_credit']} | "
                         f"{_f(p['delta'], 4)} | [{p['delta_ci95'][0]:.4f}, "
                         f"{p['delta_ci95'][1]:.4f}] |")
            else:
                L.append(f"| {f} | 0 | 0 | n/a | n/a |")
    L += ["", "Full per-metric values, mixed-unit-run operating metrics and bootstrap "
          "intervals are in `phase3a_exposure.json`. No run-level rows are written.", ""]
    return "\n".join(L)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    start = time.time()
    gate = preflight()
    if args.preflight_only:
        print(json.dumps({"status": "preflight ok", "protocol_sha256": gate["protocol_sha256"]}))
        return
    code_before = {p: sha(ROOT / p) for p in CODE}
    report = build(gate)
    if {p: sha(ROOT / p) for p in CODE} != code_before:
        raise SystemExit("code changed during execution")
    runtime = time.time() - start
    report["runtime_seconds"] = round(runtime, 1)
    blobs = {
        "phase3a_exposure.json": (json.dumps(report, indent=2, sort_keys=True) + "\n").encode(),
        "phase3a_exposure.md": (markdown(report) + "\n").encode(),
    }
    manifest = {
        "schema": "failure-transfer-phase3-3a-manifest/1.0",
        "study": "3A",
        "status": report["status"],
        "protocol_sha256": gate["protocol_sha256"],
        "common_sha256": gate["common_sha256"],
        "input_sha256": gate["input_sha256"],
        "code_sha256": code_before,
        "software": gate["software"],
        "threads": {v: os.environ[v] for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                               "MKL_NUM_THREADS")},
        "preflight": gate["preflight_stdout"],
        "outputs": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()},
        "run_level_outputs": "none written",
        "attempt_log_note": "global EXECUTION_ATTEMPTS.json not edited by this runner",
        "runtime_seconds": report["runtime_seconds"],
        "executed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    blobs["phase3a_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True)
                                      + "\n").encode()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=False)
    for name, blob in blobs.items():
        with (OUT / name).open("xb") as handle:
            handle.write(blob)
    print(json.dumps({"status": "written", "dir": str(OUT), "runtime_seconds":
                      report["runtime_seconds"],
                      "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}},
                     indent=2))


if __name__ == "__main__":
    main()
