"""Phase 3E: placeholder bigram/trigram fractions (post-result exploratory).

Default is a dry run: package preflight, pinned COMMON/protocol/S0 hashes, frozen
counts, label-free n-gram features and the fold vocabularies with the
feasibility gate; it fits no model and writes ``reports/phase3/3E/plan.json``.

``--execute`` additionally (1) refits the frozen 13-feature transfer folds and
within-family references at 75% and stops unless they reproduce the frozen
result file within the COMMON tolerance; (2) fits the augmented (13 + V) and
n-gram-only models with every frozen choice; (3) writes results, a Markdown
report, a WITHHELD note, local-only unit credits and a hash manifest under
``reports/phase3/3E``. Existing outputs are never overwritten. At most 8 worker
processes, each limited to one numerical thread.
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
from threadpoolctl import threadpool_info, threadpool_limits  # noqa: E402

from trace_slicing import failure_transfer_model as ftm  # noqa: E402
from trace_slicing import phase3_ngrams as png  # noqa: E402
from trace_slicing import phase3_sequence as ps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phase3_prep_2026-12-31"
OUT = ROOT / "reports/phase3/3E"
PROTOCOL_SHA256 = "5e14a11de50a50fee585b9b709666ace9311fa7ea626a922b3215f6e5b89f9f8"
COMMON_SHA256 = "dcd9c03eedd1b86e837366d68ee968b4f47e9d1aa5d866b878425cfe57c54666"
MAX_WORKERS = 8
PROGRESS = png.PROGRESS
CODE = ("src/trace_slicing/phase3_ngrams.py", "scripts/run_phase3e_ngrams.py",
        "tests/test_phase3_ngrams.py", "scripts/run_phase3_preflight.py",
        "src/trace_slicing/phase3_sequence.py", "src/trace_slicing/failure_transfer_model.py",
        "scripts/run_failure_transfer.py")
OUTPUT_NAMES = ("results.json", "REPORT.md", "WITHHELD.md", "manifest.json",
                "local_only/unit_credits.json")
GUARDED = OUTPUT_NAMES + ("REPRODUCTION_FAILURE.json", "FEASIBILITY_FAILURE.json")
TRANSFER_KEYS = ("C", "C_selection", "calibration", "coefficients", "source_rows",
                 "threshold", "target_ranking", "target_all_runs", "target_mixed_unit_runs",
                 "source_calibration", "source_eval_ranking")
WITHIN_KEYS = ("C_by_fold", "within_unit_auroc", "mixed_units")
ISOLATION = {"C_selection", "calibration", "pairwise_fit", "scaler_fit", "threshold_selection"}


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


def ensure_new(out: Path, names) -> None:
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise SystemExit(f"{out}: {existing} exist; refusing to overwrite")


def load_protocol() -> tuple[dict, dict]:
    protocol_path, common_path = PACKAGE / "PROTOCOL_3E.json", PACKAGE / "COMMON.json"
    if sha256(protocol_path) != PROTOCOL_SHA256:
        raise ftm.FrozenInputError("PROTOCOL_3E.json differs from its frozen hash")
    frozen = json.loads((PACKAGE / "PROTOCOL_3E.frozen").read_text())
    if frozen["sha256"] != PROTOCOL_SHA256:
        raise ftm.FrozenInputError("PROTOCOL_3E.frozen differs from the pinned hash")
    if sha256(common_path) != COMMON_SHA256:
        raise ftm.FrozenInputError("COMMON.json differs from the pinned hash")
    protocol = json.loads(protocol_path.read_text())
    rep = protocol["representation"]
    want = {"ngrams": list(png.NGRAMS), "placeholder_cap": png.PLACEHOLDER_CAP,
            "overflow_token": "tool_5+", "minimum_document_frequency": png.MIN_DF,
            "minimum_source_families": png.MIN_FAMILIES,
            "maximum_candidates": png.MAX_CANDIDATES}
    got = {k: rep[k] for k in want}
    if got != want or rep["label_free_cap_evidence"]["progress"] != PROGRESS:
        raise ftm.FrozenInputError(f"protocol representation {got} != code {want}")
    if protocol["feasibility"] != "at least five vocabulary entries in every fold" or \
            png.MIN_VOCABULARY != 5:
        raise ftm.FrozenInputError("feasibility rule differs from code")
    return protocol, json.loads(common_path.read_text())


def preflight(common: dict) -> dict[str, Any]:
    """The package preflight (protocol freezes, COMMON inputs) plus pinned software."""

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


def load_s0(protocol: dict, run_ids) -> tuple[list[dict], dict]:
    """S0 sequence table after byte and logical hash checks."""

    spec = protocol["sequence_input"]
    table, manifest = ROOT / spec["path"], ROOT / spec["manifest"]
    got = {"sha256": sha256(table), "manifest_sha256": sha256(manifest)}
    if got["sha256"] != spec["sha256"] or got["manifest_sha256"] != spec["manifest_sha256"]:
        raise ftm.FrozenInputError(f"S0 byte hashes {got} differ from protocol")
    rows = ps.read_parquet(table)
    logical = ps.logical_sha256(rows)
    if logical != spec["logical_sha256"]:
        raise ftm.FrozenInputError(f"S0 logical sha256 {logical} != protocol")
    meta = json.loads(manifest.read_text())
    if meta["logical_sha256"] != logical or meta["parquet"]["sha256"] != got["sha256"]:
        raise ftm.FrozenInputError("S0 manifest disagrees with the table")
    summary = ps.validate(rows, sorted(run_ids))
    if summary != meta["counts"]:
        raise ftm.FrozenInputError(f"S0 counts {summary} != manifest {meta['counts']}")
    return rows, {"path": spec["path"], **got, "logical_sha256": logical, "counts": summary}


def vocabularies(data: ftm.Data, F: np.ndarray, families: list[str]) -> dict[str, dict]:
    return {t: png.build_vocabulary(F, data.family, png.fold_fit_rows(data, t))
            for t in families}


def feasibility(vocab: dict[str, dict]) -> dict[str, Any]:
    sizes = {t: v["size"] for t, v in vocab.items()}
    ok = all(s >= png.MIN_VOCABULARY for s in sizes.values())
    return {"rule": f"vocabulary size >= {png.MIN_VOCABULARY} in every fold", "sizes": sizes,
            "status": "pass" if ok else "fail"}


# -- worker state (inherited by fork) --------------------------------------------------

_STATE: dict[str, Any] = {}


def _init_worker() -> None:
    threadpool_limits(1)


def _transfer_summary(fold: dict) -> dict[str, Any]:
    return {k: fold[k] for k in TRANSFER_KEYS + ("isolation_stages_checked", "features")}


def _fit(task: tuple[str, str]) -> dict[str, Any]:
    kind, family = task
    data, prereg, F, vocab = (_STATE[k] for k in ("data", "prereg", "F", "vocab"))
    t0 = time.time()
    with threadpool_limits(1):
        if kind in ("frozen_transfer", "frozen_within"):
            model_data = data
        else:
            model_data = png.augmented_data(data, F, vocab[family])
            if not png.same_complete_case(data, model_data):
                raise png.Phase3EError(f"{kind}/{family}: complete-case rows differ")
        if kind.endswith("_transfer"):
            columns = vocab[family]["names"] if kind == "ngram_only_transfer" else None
            fold = ftm.outer_fold(model_data, PROGRESS, family, prereg, columns=columns)
            summary, credits = _transfer_summary(fold), fold["_unit_credits"]
            wu = fold["target_ranking"]["within_unit_auroc"]
        else:
            ref = ftm.within_family_reference(model_data, PROGRESS, family, prereg)
            summary = {"C_by_fold": {str(k): v for k, v in ref["C_by_fold"].items()},
                       "within_unit_auroc": ref["within_unit_auroc"],
                       "mixed_units": ref["mixed_units"], "features": list(model_data.features)}
            credits, wu = ref["_unit_credits"], ref["within_unit_auroc"]
    return {"kind": kind, "family": family, "seconds": time.time() - t0, "wu_auroc": wu,
            "summary": summary, "credits": {str(u): v for u, v in credits.items()}}


def run_pool(tasks: list, workers: int) -> dict[tuple[str, str], dict]:
    workers = min(workers, len(tasks))
    if workers <= 1:
        _init_worker()
        return {(t[0], t[1]): _fit(t) for t in tasks}
    ctx = mp.get_context("fork")
    out = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                             initializer=_init_worker) as pool:
        for i, r in enumerate(pool.map(_fit, tasks, chunksize=1)):
            out[(r["kind"], r["family"])] = r
            print(f"fits {i + 1}/{len(tasks)}: {r['kind']}/{r['family']} "
                  f"{r['seconds']:.0f}s", file=sys.stderr, flush=True)
    return out


# -- gates and analysis ----------------------------------------------------------------


def reproduce(frozen: dict, fits: dict, families: list[str], common: dict) -> dict[str, Any]:
    rtol, atol = common["reproduction_gate"]["rtol"], common["reproduction_gate"]["atol"]
    level = frozen["by_progress"][str(PROGRESS)]
    out = {}
    for fam in families:
        for kind, ref, keys in (("frozen_transfer", level["transfer"][fam], TRANSFER_KEYS),
                                ("frozen_within", level["within_family"][fam], WITHIN_KEYS)):
            fit = fits[(kind, fam)]
            bad = [k for k in keys if not png.close(fit["summary"][k], ref[k], rtol, atol)]
            frozen_wu = (ref["target_ranking"]["within_unit_auroc"] if kind == "frozen_transfer"
                         else ref["within_unit_auroc"])
            out[f"{fam}/{kind}"] = {"wu_auroc": fit["wu_auroc"], "frozen_wu_auroc": frozen_wu,
                                    "mismatched_fields": bad, "pass": not bad}
    return out


def _contrast(fits, a, b, fam, cluster_of, n, seed):
    ca, cb = fits[(a, fam)]["credits"], fits[(b, fam)]["credits"]
    if set(ca) != set(cb):
        raise png.Phase3EError(f"{fam}: {a} and {b} units differ")
    return png.paired_contrast(ca, cb, cluster_of, n, seed)


def _alarm(summary: dict) -> dict[str, Any]:
    keys = ("false_alarm_rate", "false_alarm_deviation", "detection_rate", "runs", "failures")
    return {part: {k: summary[part][k] for k in keys}
            for part in ("target_all_runs", "target_mixed_unit_runs")} | {
        "threshold": summary["threshold"],
        "calibration_fallback": summary["calibration"]["calibration_fallback"],
        "within_target_fpr_tolerance": ftm.v_ok(
            summary["target_all_runs"]["false_alarm_deviation"])}


def analyse(fits: dict, families: list[str], data: ftm.Data, common: dict) -> dict[str, Any]:
    cluster_of = {str(u): c for u, c in zip(data.unit, data.cluster)}
    n, seed = common["uncertainty"]["bootstrap_resamples"], common["uncertainty"]["bootstrap_seed"]
    primary, within, ngram_only, alarm = {}, {}, {}, {}
    for fam in families:
        primary[fam] = _contrast(fits, "augmented_transfer", "frozen_transfer", fam,
                                 cluster_of, n, seed)
        primary[fam].update(
            augmented_wu_auroc=fits[("augmented_transfer", fam)]["wu_auroc"],
            frozen_wu_auroc=fits[("frozen_transfer", fam)]["wu_auroc"],
            augmented_C=fits[("augmented_transfer", fam)]["summary"]["C"],
            frozen_C=fits[("frozen_transfer", fam)]["summary"]["C"])
        within[fam] = _contrast(fits, "augmented_within", "frozen_within", fam,
                                cluster_of, n, seed)
        within[fam].update(
            augmented_wu_auroc=fits[("augmented_within", fam)]["wu_auroc"],
            frozen_wu_auroc=fits[("frozen_within", fam)]["wu_auroc"],
            augmented_C_by_fold=fits[("augmented_within", fam)]["summary"]["C_by_fold"])
        ng = fits[("ngram_only_transfer", fam)]
        ngram_only[fam] = {
            "wu_auroc": ng["wu_auroc"], "C": ng["summary"]["C"],
            "alone": ftm.cluster_bootstrap(ng["credits"], cluster_of, resamples=n, seed=seed),
            "minus_frozen": _contrast(fits, "ngram_only_transfer", "frozen_transfer", fam,
                                      cluster_of, n, seed),
            "alarm_policy": _alarm(ng["summary"])}
        alarm[fam] = {"augmented": _alarm(fits[("augmented_transfer", fam)]["summary"]),
                      "frozen": _alarm(fits[("frozen_transfer", fam)]["summary"])}
        a, f = alarm[fam]["augmented"]["target_all_runs"], alarm[fam]["frozen"]["target_all_runs"]
        alarm[fam]["augmented_minus_frozen"] = {
            k: None if a[k] is None or f[k] is None else a[k] - f[k]
            for k in ("false_alarm_rate", "detection_rate", "false_alarm_deviation")}
    holm_le = ftm.holm({f: primary[f]["p_one_sided_difference_le_zero"] for f in families})
    holm_ge = ftm.holm({f: primary[f]["p_one_sided_difference_ge_zero"] for f in families})
    for fam in families:
        primary[fam]["holm_p_difference_le_zero"] = holm_le[fam]
        primary[fam]["holm_p_difference_ge_zero"] = holm_ge[fam]
    decision = png.decide(holm_le, {f: primary[f]["difference"] for f in families})
    return {"primary_transfer_augmented_minus_frozen": primary,
            "holm": {"scope": "four family primary contrasts (augmented minus frozen)",
                     "difference_le_zero": holm_le, "difference_ge_zero": holm_ge},
            "decision": decision,
            "secondary": {"within_family_augmented_minus_frozen": within,
                          "ngram_only_model": ngram_only,
                          "augmented_alarm_policy": alarm}}


def _strip_vocab(vocab: dict) -> dict:
    return {t: {k: v[k] for k in ("size", "size_by_order", "names", "source_families",
                                  "source_fit_runs", "document_frequency")}
            for t, v in vocab.items()}


CAVEATS = [
    "Post-result exploratory: cannot alter the original no_signal branch, primary feature "
    "set, thresholds or claims.",
    "One fixed representation only (placeholder bigram/trigram fractions at the 75% call "
    "prefix, cap 4 plus tool_5+); no other n, cap, frequency threshold, model class or "
    "vocabulary was or may be tried after outcomes.",
    "Placeholders are first-occurrence indices within a run, so the same token in two runs "
    "need not be the same tool; the representation encodes order patterns, not identity.",
    "The within-family secondary uses the vocabulary of the transfer fold that holds out the "
    "family (implementation clarification 3).",
    "Holm covers the four primary family contrasts only; secondary analyses are unadjusted.",
    "The pairwise fit is deterministic (lbfgs), so seed spread is zero by construction; the "
    "task-cluster bootstrap reflects target-sample uncertainty only.",
]


def _fmt(v, spec="+.4f"):
    return "n/a" if v is None else format(v, spec)


def report_md(results: dict) -> str:
    a, g = results["analysis"], results["gates"]
    lines = ["# Phase 3E: placeholder bigram/trigram fractions", "",
             "Status: post-result exploratory. " + results["claim_boundary"], "",
             f"Runtime: {results['runtime_seconds']:.0f} s with {results['workers']} workers "
             "(1 numerical thread each).", "", "## Gates", "",
             f"- Preflight: {g['preflight']}; S0 byte and logical hashes: {g['s0_hashes']}",
             f"- Vocabulary feasibility (>= 5 per fold): {g['feasibility']['status']} "
             f"{g['feasibility']['sizes']}",
             f"- Frozen reproduction (rtol 1e-9, atol 1e-12): "
             f"{'pass' if g['reproduction']['pass'] else 'FAIL'}",
             f"- Identical complete-case rows and units: {g['identical_complete_case']}",
             f"- Isolation stages checked in every transfer fit: "
             f"{g['isolation_stages_checked_every_fit']}", "",
             "## Primary: transfer WU-AUROC, augmented (13 + V) minus frozen (13)", "",
             "| target | V | frozen | augmented | difference | 95% CI | Holm p (<=0) | "
             "Holm p (>=0) | label |", "|---|---|---|---|---|---|---|---|---|"]
    vocab = results["vocabulary"]
    for fam, c in a["primary_transfer_augmented_minus_frozen"].items():
        lines.append(f"| {fam} | {vocab[fam]['size']} | {c['frozen_wu_auroc']:.4f} | "
                     f"{c['augmented_wu_auroc']:.4f} | {c['difference']:+.4f} | "
                     f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | "
                     f"{c['holm_p_difference_le_zero']:.3f} | "
                     f"{c['holm_p_difference_ge_zero']:.3f} | "
                     f"{a['decision']['by_family'][fam]} |")
    wording = results["decision_wording"][a["decision"]["study"]]
    lines += ["", f"Study decision: **{a['decision']['study']}**: {wording}.", "",
              "## Secondary", "", "Within-family WU-AUROC (augmented minus frozen):", "",
              "| family | frozen | augmented | difference | 95% CI |", "|---|---|---|---|---|"]
    for fam, c in a["secondary"]["within_family_augmented_minus_frozen"].items():
        lines.append(f"| {fam} | {c['frozen_wu_auroc']:.4f} | {c['augmented_wu_auroc']:.4f} | "
                     f"{c['difference']:+.4f} | [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] |")
    lines += ["", "N-gram-only transfer model:", "",
              "| target | WU-AUROC | 95% CI | minus frozen | 95% CI |", "|---|---|---|---|---|"]
    for fam, c in a["secondary"]["ngram_only_model"].items():
        m = c["minus_frozen"]
        lines.append(f"| {fam} | {c['wu_auroc']:.4f} | [{c['alone']['ci95'][0]:.4f}, "
                     f"{c['alone']['ci95'][1]:.4f}] | {m['difference']:+.4f} | "
                     f"[{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}] |")
    lines += ["", "Alarm policy at the source-calibrated threshold (all complete target runs):",
              "", "| target | frozen FAR | augmented FAR | frozen detection | "
              "augmented detection | augmented FAR deviation <= 0.05 |", "|---|---|---|---|---|---|"]
    for fam, c in a["secondary"]["augmented_alarm_policy"].items():
        fr, au = c["frozen"]["target_all_runs"], c["augmented"]["target_all_runs"]
        lines.append(f"| {fam} | {_fmt(fr['false_alarm_rate'], '.4f')} | "
                     f"{_fmt(au['false_alarm_rate'], '.4f')} | "
                     f"{_fmt(fr['detection_rate'], '.4f')} | {_fmt(au['detection_rate'], '.4f')} "
                     f"| {c['augmented']['within_target_fpr_tolerance']} |")
    lines += ["", "Bootstrap: 2000 task-cluster resamples within target family, seed 31415.",
              "", "## Caveats", ""] + [f"- {c}" for c in CAVEATS]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be 1..{MAX_WORKERS}")
    out = OUT
    ensure_new(out, GUARDED if args.execute else ("plan.json",))
    start = time.time()
    protocol, common = load_protocol()
    pre = preflight(common)
    rft = _module("run_failure_transfer", ROOT / "scripts/run_failure_transfer.py")
    prereg, data, checks = rft.prepare()
    families = [f["id"] for f in prereg["primary_families"]]
    rows, s0 = load_s0(protocol, data.run_id.tolist())
    F = png.feature_matrix(rows, data.run_id.tolist())
    del rows
    complete_frozen = ftm.complete(data, PROGRESS)
    if np.isnan(F[complete_frozen]).any():
        raise png.Phase3EError("frozen complete-case rows lack n-gram features")
    vocab = vocabularies(data, F, families)
    feas = feasibility(vocab)
    code = {p: sha256(ROOT / p) for p in CODE}
    inputs = {k: {"path": v["path"], "sha256": v["sha256"]} for k, v in common["inputs"].items()}
    inputs["protocol_3e"] = {"path": "phase3_prep_2026-12-31/PROTOCOL_3E.json",
                             "sha256": PROTOCOL_SHA256}
    inputs["common"] = {"path": "phase3_prep_2026-12-31/COMMON.json", "sha256": COMMON_SHA256}
    inputs["s0_sequence_table"] = {"path": s0["path"], "sha256": s0["sha256"],
                                   "logical_sha256": s0["logical_sha256"]}
    inputs["s0_sequence_manifest"] = {"path": protocol["sequence_input"]["manifest"],
                                      "sha256": s0["manifest_sha256"]}
    base = {"schema": "failure-transfer-phase3-3e-results/1.0", "study": "3E",
            "status": "post-result exploratory", "claim_boundary": protocol["claim_boundary"],
            "decision_wording": protocol["decision_wording"],
            "implementation_clarifications":
                png.__doc__.split("Implementation clarifications")[1].strip(),
            "preflight": pre, "frozen_counts": checks["counts"], "s0": s0,
            "inputs_sha256": inputs, "code_sha256": code, "progress": PROGRESS,
            "candidates": len(png.CANDIDATES), "vocabulary": _strip_vocab(vocab),
            "feasibility": feas,
            "complete_case_runs_75": int(complete_frozen.sum())}
    out.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        doc = dict(base, execute=False, model_scores=None)
        (out / "plan.json").write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"plan": str(out / "plan.json"), "feasibility": feas}, indent=2))
        return
    if feas["status"] != "pass":
        (out / "FEASIBILITY_FAILURE.json").write_text(json.dumps(
            dict(base, status="stopped: vocabulary below 5 in a fold; nothing fitted"),
            indent=2, sort_keys=True) + "\n")
        raise SystemExit(f"feasibility gate failed: {feas}")

    np.seterr(over="ignore")
    _STATE.update(data=data, prereg=prereg, F=F, vocab=vocab)
    frozen = json.loads((ROOT / common["inputs"]["results"]["path"]).read_text())
    if sha256(ROOT / common["inputs"]["results"]["path"]) != common["original_result_sha256"]:
        raise ftm.FrozenInputError("original result file changed")
    first = [(k, f) for f in families for k in ("frozen_within", "frozen_transfer")]
    print("reproduction gate fits", file=sys.stderr, flush=True)
    fits = run_pool(first, args.workers)
    repro = reproduce(frozen, fits, families, common)
    if not all(v["pass"] for v in repro.values()):
        (out / "REPRODUCTION_FAILURE.json").write_text(json.dumps(
            {"status": "stopped: frozen reproduction mismatch; no augmented model fitted",
             "detail": repro}, indent=2, sort_keys=True) + "\n")
        raise SystemExit(f"reproduction mismatch: {json.dumps(repro)}")
    print("reproduction gate passed", file=sys.stderr, flush=True)
    rest = [(k, f) for f in families
            for k in ("augmented_within", "augmented_transfer", "ngram_only_transfer")]
    fits.update(run_pool(rest, args.workers))
    analysis = analyse(fits, families, data, common)
    transfer_fits = [v for k, v in fits.items() if k[0].endswith("_transfer")]
    gates = {
        "preflight": "pass", "s0_hashes": "pass", "frozen_hashes_and_counts": "pass",
        "feasibility": feas,
        "reproduction": {"pass": True, "detail": repro},
        "identical_complete_case": True,
        "identical_units": {f: {k: len(fits[(k, f)]["credits"]) for k in
                                ("frozen_transfer", "augmented_transfer",
                                 "ngram_only_transfer", "frozen_within", "augmented_within")}
                            for f in families},
        "isolation_stages_checked_every_fit": all(
            set(v["summary"]["isolation_stages_checked"]) == ISOLATION for v in transfer_fits),
        "original_result_unchanged":
            sha256(ROOT / common["inputs"]["results"]["path"]) == common["original_result_sha256"],
    }
    fit_detail = {f"{k}|{f}": {"seconds": v["seconds"], "wu_auroc": v["wu_auroc"],
                               **{kk: vv for kk, vv in v["summary"].items()}}
                  for (k, f), v in sorted(fits.items())}
    results = dict(base, execute=True, analysis=analysis, gates=gates, fits=fit_detail,
                   caveats=CAVEATS, workers=args.workers, threads_per_worker=1,
                   threadpools=[{k: i.get(k) for k in ("internal_api", "num_threads")}
                                for i in threadpool_info()],
                   runtime_seconds=time.time() - start,
                   fit_seconds_total=sum(v["seconds"] for v in fits.values()),
                   attempt={"attempt": 1, "command": " ".join(sys.argv),
                            "design_changed": False})
    local = {"note": "local-only unit-level credits; listed in WITHHELD.md",
             "fits": {f"{k}|{f}": v["credits"] for (k, f), v in fits.items()}}
    (out / "local_only").mkdir(exist_ok=True)
    (out / "local_only/unit_credits.json").write_text(json.dumps(local, sort_keys=True) + "\n")
    (out / "results.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    (out / "REPORT.md").write_text(report_md(results))
    (out / "WITHHELD.md").write_text(
        "# Withheld local-only outputs (3E)\n\n- `local_only/unit_credits.json`: per-unit "
        "pair credits for every fit. Unit-level, local only; not for release.\n")
    manifest = {"schema": "failure-transfer-phase3-3e-manifest/1.0",
                "inputs_sha256": inputs, "code_sha256": code,
                "outputs_sha256": {n: sha256(out / n) for n in OUTPUT_NAMES
                                   if n != "manifest.json"},
                "runtime_seconds": results["runtime_seconds"], "workers": args.workers,
                "threads_per_worker": 1}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    p = analysis["primary_transfer_augmented_minus_frozen"]
    print(json.dumps({"results": str(out / "results.json"),
                      "decision": analysis["decision"],
                      "primary": {f: {k: p[f][k] for k in ("frozen_wu_auroc",
                                                           "augmented_wu_auroc", "difference",
                                                           "ci95", "holm_p_difference_le_zero")}
                                  for f in families},
                      "runtime_seconds": results["runtime_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
