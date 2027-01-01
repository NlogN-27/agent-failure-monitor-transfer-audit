"""Phase 3D runner: source-only worst-family threshold (post-result exploratory).

``--preflight`` (default) verifies the protocol freeze, COMMON input hashes, frozen
results and code hashes, software versions and that no 3D output exists. It reads
no outcome-bearing table beyond hash checks and fits nothing.

``--execute`` repeats the preflight, refits the four frozen outer folds serially in
this process with the default BLAS thread configuration (remediation A of the
logged attempt 1: the frozen run used it, and one BLAS thread moved the MCP
threshold by 3.3e-15, failing the exact gate), verifies them against
``reports/failure_transfer_results.json`` and only then derives and writes
``reports/phase3/3D/{phase3d_worst_source_threshold.json,.md,MANIFEST.json}``,
each created exclusively. It never edits frozen files or the global attempt log.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma
from trace_slicing import phase3_worst_source_threshold as p3d
from trace_slicing import source_eval_operating_audit as soea

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "phase3_prep_2026-12-31"
MAX_WORKERS = 8
ATTEMPT = 2
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
OWN_CODE = ("src/trace_slicing/phase3_worst_source_threshold.py",
            "scripts/run_phase3d_worst_source_threshold.py",
            "tests/test_phase3_worst_source_threshold.py")
REUSED_CODE = {  # pinned at the values the earlier audits ran with
    "src/trace_slicing/source_eval_operating_audit.py":
        "4dc8dbce41365a5c47e5f3dde0279f0f953b8cf55ecc636cee62b320d710e7d0",
    **soea.REUSED_CODE_SHA256,
}
FROZEN_CODE_KEYS = ("src/trace_slicing/failure_transfer_model.py",
                    "scripts/run_failure_transfer.py", "src/trace_slicing/feature_table.py")
SOFTWARE_KEYS = {"python": "python", "numpy": "numpy", "scikit_learn": "sklearn",
                 "scipy": "scipy", "pyarrow": "pyarrow"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def software() -> dict[str, str]:
    out = {"python": sys.version.split()[0]}
    for m in ("numpy", "sklearn", "scipy", "pyarrow"):
        out[m] = __import__(m).__version__
    return out


def preflight(root: Path = ROOT) -> dict:
    """Every gate that must pass before fitting; raises on the first mismatch."""

    pkg = root / PACKAGE
    common = json.loads((pkg / "COMMON.json").read_text())
    protocol_path = pkg / "PROTOCOL_3D.json"
    frozen_rec = json.loads((pkg / "PROTOCOL_3D.frozen").read_text())
    protocol_sha = _sha(protocol_path)
    if protocol_sha != frozen_rec["sha256"]:
        raise p3d.ProtocolError(f"PROTOCOL_3D.json sha256 {protocol_sha} != frozen")
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "locally frozen exploratory protocol; not executed":
        raise p3d.ProtocolError("PROTOCOL_3D status changed")
    p3d.check_protocol(protocol, common)
    inputs = {}
    for name, v in common["inputs"].items():
        got = _sha(root / v["path"])
        if got != v["sha256"]:
            raise p3d.ProtocolError(f"COMMON input {name}: {got} != {v['sha256']}")
        inputs[name] = {"path": v["path"], "sha256": got}
    results = json.loads((root / soea.RESULTS_PATH).read_text())
    if results["result_branch"]["branch"] != "no_signal" or \
            common["original_result_branch"] != "no_signal":
        raise p3d.ProtocolError("original branch is not no_signal")
    for key in FROZEN_CODE_KEYS:
        if _sha(root / key) != results["code_sha256"][key]:
            raise p3d.ProtocolError(f"{key} changed since the frozen run")
    for key, want in REUSED_CODE.items():
        if _sha(root / key) != want:
            raise p3d.ProtocolError(f"{key} changed since the earlier audits")
    have = software()
    want_sw = {SOFTWARE_KEYS[k]: common["software"][k] for k in SOFTWARE_KEYS}
    if have != want_sw:
        raise p3d.ProtocolError(f"software {have} != COMMON {want_sw}")
    attempts = json.loads((pkg / "EXECUTION_ATTEMPTS.json").read_text())
    check_attempt_history(attempts["attempts"])
    existing = [n for n in p3d.OUTPUT_NAMES if (root / p3d.OUT_DIR / n).exists()]
    if existing:
        raise SystemExit(f"3D outputs exist; refusing to overwrite: {existing}")
    return {"status": "preflight passed", "protocol_sha256": protocol_sha,
            "common_sha256": _sha(pkg / "COMMON.json"),
            "attempt_log_sha256": _sha(pkg / "EXECUTION_ATTEMPTS.json"),
            "attempt_log_entries": len(attempts["attempts"]), "inputs": inputs,
            "frozen_code_sha256": {k: results["code_sha256"][k] for k in FROZEN_CODE_KEYS},
            "reused_code_sha256": dict(REUSED_CODE),
            "own_code_sha256": {k: _sha(root / k) for k in OWN_CODE},
            "software": have}


def check_attempt_history(attempts: list) -> None:
    """Exactly one logged 3D attempt: attempt 1, failed before any results write."""

    prior = [a for a in attempts if a.get("kind") == p3d.STUDY or a.get("study") == p3d.STUDY]
    if len(prior) != ATTEMPT - 1:
        raise p3d.ProtocolError(f"expected {ATTEMPT - 1} logged 3D attempt(s), found "
                                f"{len(prior)}")
    a = prior[0]
    ok = (a.get("attempt") == 1 and a.get("status") == "failed_before_results_write"
          and a.get("outputs_written") is False and a.get("eligible_for_defect_rerun") is True)
    if not ok:
        raise p3d.ProtocolError("logged 3D attempt 1 is not an eligible failed-before-write "
                                "defect")


def blas_config() -> dict:
    return {"env": {v: os.environ.get(v) for v in THREAD_ENV},
            "pools": [{k: i.get(k) for k in ("internal_api", "num_threads", "version")}
                      for i in threadpool_info()]}


def _runner(root: Path):
    spec = importlib.util.spec_from_file_location("run_failure_transfer",
                                                  root / "scripts/run_failure_transfer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def refit_default_blas(data, prereg) -> dict:
    """Serial frozen-fold refit under the default BLAS configuration (remediation A)."""

    if any(os.environ.get(v) for v in THREAD_ENV):
        raise p3d.ProtocolError("remediation A needs the default BLAS thread configuration; "
                                f"unset {THREAD_ENV}")
    np.seterr(over="ignore")
    return {f["id"]: ftm.outer_fold(data, p3d.PROGRESS, f["id"], prereg)
            for f in prereg["primary_families"]}


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    start, t0 = datetime.now(timezone.utc), time.monotonic()
    gate = preflight(root)
    if not args.execute:
        print(json.dumps(gate, indent=2, sort_keys=True))
        return
    out_dir = root / p3d.OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    runner = _runner(root)
    prereg, data, checks = runner.prepare(root)
    _clar, clar_sha = runner.load_clarifications()
    frozen = json.loads((root / soea.RESULTS_PATH).read_text())
    if ftm.sha256_file(root / soea.RESULTS_PATH) != soea.RESULTS_SHA256:
        raise p3d.ProtocolError("frozen results hash changed")
    np.seterr(over="ignore")
    refit_blas = blas_config()
    t_refit = time.monotonic()
    folds = refit_default_blas(data, prereg)
    refit_seconds = time.monotonic() - t_refit
    # Exact frozen verification first, then derivation on one numerical thread.
    with threadpool_limits(limits=1):
        derive_blas = blas_config()
        analysis = p3d.analyze(prereg, data, frozen,
                               fold_fn=lambda _d, _p, target, _s: folds[target])
    doc = {
        "schema": "failure-transfer-phase3-3d-result/1.0", "study": p3d.STUDY,
        "status": p3d.STATUS, "attempt": ATTEMPT,
        "reproduction_threading": {
            "refit_and_verification": "serial, default BLAS thread configuration "
                                      "(remediation A of logged attempt 1)",
            "refit_blas": refit_blas, "derivation_blas": derive_blas,
            "scientific_tolerances_changed": False},
        "claim_boundary": "Cannot alter the original no_signal branch, primary feature set, "
                          "thresholds, or claims. Post-result exploratory. Detection cost "
                          "reported; no savings claim.",
        "frozen_result_branch": frozen["result_branch"]["branch"],
        "protocol": {"path": f"{PACKAGE}/PROTOCOL_3D.json", "sha256": gate["protocol_sha256"],
                     "common_sha256": gate["common_sha256"]},
        "inputs": {"common": gate["inputs"], "results_sha256": soea.RESULTS_SHA256,
                   "implementation_clarifications_sha256": clar_sha,
                   "prepare_hashes": checks["hashes"]},
        "code_sha256": {**gate["own_code_sha256"], **gate["frozen_code_sha256"],
                        **gate["reused_code_sha256"]},
        "software": gate["software"],
        "ceiling": p3d.CEILING, "tolerance": p3d.TOLERANCE,
        "weightings": dict(p3d.SCHEME_TEXT), "policies": list(p3d.POLICIES),
        "bootstrap": {"resamples": p3d.RESAMPLES, "seed": p3d.SEED},
        "method": list(p3d.METHOD), **analysis,
    }
    doc["reading_text"] = p3d.reading_text(doc)
    json_blob = (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    md_blob = p3d.markdown(doc).encode()
    # Write only after verification and derivation succeeded.
    json_sha = ma.write_new(out_dir / p3d.JSON_NAME, json_blob)
    md_sha = ma.write_new(out_dir / p3d.MD_NAME, md_blob)
    runtime = time.monotonic() - t0
    manifest = {
        "schema": "failure-transfer-phase3-3d-manifest/1.0", "study": p3d.STUDY,
        "status": p3d.STATUS,
        "outputs": {p3d.JSON_NAME: {"sha256": json_sha, "bytes": len(json_blob)},
                    p3d.MD_NAME: {"sha256": md_sha, "bytes": len(md_blob)}},
        "protocol_sha256": gate["protocol_sha256"], "common_sha256": gate["common_sha256"],
        "inputs": gate["inputs"], "code_sha256": doc["code_sha256"],
        "software": gate["software"],
        "execution": {"command": "python scripts/run_phase3d_worst_source_threshold.py "
                                 "--execute", "started_utc": start.isoformat(),
                      "finished_utc": datetime.now(timezone.utc).isoformat(),
                      "runtime_seconds": round(runtime, 1),
                      "refit_seconds": round(refit_seconds, 1), "worker_processes": 1,
                      "max_workers": MAX_WORKERS, "refit_blas": refit_blas,
                      "derivation_blas": derive_blas},
        "run_level_outputs": "none written",
        "attempt_log": {
            "note": "global attempt log not edited by this runner; owner appends this record",
            "path": f"{PACKAGE}/EXECUTION_ATTEMPTS.json",
            "sha256_at_preflight": gate["attempt_log_sha256"],
            "proposed_entry": {"kind": p3d.STUDY, "attempt": ATTEMPT, "status": "completed",
                               "started_utc": start.isoformat(),
                               "outputs_sha256": {p3d.JSON_NAME: json_sha,
                                                  p3d.MD_NAME: md_sha}}},
    }
    ma.write_new(out_dir / p3d.MANIFEST_NAME,
                 (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    print(json.dumps({"written": [f"{p3d.OUT_DIR}/{n}" for n in p3d.OUTPUT_NAMES],
                      "runtime_seconds": round(runtime, 1)}, sort_keys=True))


if __name__ == "__main__":
    main()
