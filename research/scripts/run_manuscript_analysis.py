"""Manuscript-only reproduction of the frozen 75% primary pairwise model.

Refits the four frozen outer folds with the unchanged frozen code, verifies every
primary quantity against ``reports/failure_transfer_results.json``, and only then
writes the per-run prediction file, its SHA-256 sidecar and manifest, and the
calibration weighting audit (JSON and Markdown). It refuses to start if any
output exists and creates each file exclusively. It changes no frozen artifact.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma

ROOT = Path(__file__).resolve().parents[1]
OWN_CODE = ("src/trace_slicing/manuscript_analysis.py", "scripts/run_manuscript_analysis.py")
FROZEN_CODE_KEYS = ("src/trace_slicing/failure_transfer_model.py",
                    "scripts/run_failure_transfer.py",
                    "src/trace_slicing/feature_table.py")


def _runner():
    path = ROOT / "scripts/run_failure_transfer.py"
    spec = importlib.util.spec_from_file_location("run_failure_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frozen(root: Path = ROOT) -> dict:
    path = root / ma.RESULTS_PATH
    got = ftm.sha256_file(path)
    if got != ma.RESULTS_SHA256:
        raise ftm.FrozenInputError(f"{ma.RESULTS_PATH} sha256 {got} != {ma.RESULTS_SHA256}")
    frozen = json.loads(path.read_text())
    for key in FROZEN_CODE_KEYS:
        now = ftm.sha256_file(root / key)
        if now != frozen["code_sha256"][key]:
            raise ftm.FrozenInputError(f"{key} changed since the frozen run")
    if frozen["result_branch"]["branch"] != "no_signal":
        raise ftm.FrozenInputError("frozen result branch is not no_signal")
    return frozen


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    existing = ma.existing_outputs(root)
    if existing:
        raise SystemExit(f"outputs exist; refusing to overwrite: {existing}")
    frozen = load_frozen(root)
    runner = _runner()
    prereg, data, checks = runner.prepare(root)
    _clarifications, clarifications_sha = runner.load_clarifications()
    np.seterr(over="ignore")
    start = time.time()
    records, audit = ma.analyze(prereg, data, frozen)
    elapsed = time.time() - start

    blob = ma.parquet_bytes(records)
    logical = ma.logical_sha256(records)
    inputs = {
        "results_path": ma.RESULTS_PATH, "results_sha256": ma.RESULTS_SHA256,
        "preregistration_raw_sha256": ftm.PREREG_RAW_SHA256,
        "implementation_clarifications_sha256": clarifications_sha,
        "frozen_input_sha256": checks["hashes"],
        "frozen_code_sha256": {k: frozen["code_sha256"][k] for k in FROZEN_CODE_KEYS},
        "execution_attempts_sha256": ftm.sha256_file(
            root / "reports/failure_transfer_execution_attempts.json"),
    }
    code = ma.code_sha256(root, OWN_CODE)
    software = {"python": sys.version.split()[0], "numpy": np.__version__,
                **{m: __import__(m).__version__ for m in ("sklearn", "scipy", "pyarrow")}}
    counts = {f: sum(r["family"] == f for r in records) for f in audit["per_family"]}
    predictions = {"path": ma.PREDICTIONS_PATH, "rows": len(records), "rows_by_family": counts,
                   "columns": list(ma.COLUMNS), "sha256": None, "logical_sha256": logical}

    # Write only after every verification inside analyze() passed.
    predictions["sha256"] = ma.write_new(root / ma.PREDICTIONS_PATH, blob)
    reread = ma.read_predictions(root / ma.PREDICTIONS_PATH)
    if ma.logical_sha256(reread) != logical:
        raise SystemExit("prediction file does not read back to the same rows")
    ma.write_new(root / ma.PREDICTIONS_SHA_PATH,
                 f"{predictions['sha256']}  {Path(ma.PREDICTIONS_PATH).name}\n".encode())
    manifest = {
        "schema": "failure-transfer-primary-predictions/0.1",
        "description": "one row per complete 75% target run of the frozen primary pairwise "
        "model in its held-out outer fold; label 1 = failure; alarm = calibrated_risk >= "
        "threshold; keep_<sensitivity> = retained by that declared family restriction "
        "(null outside its family); swe_source = declared SWE dataset breakdown",
        "content_policy": "identifiers, labels, scores and declared flags only; no task, "
        "message, tool, argument or output text",
        "predictions": predictions, "inputs": inputs, "code_sha256": code,
        "software": software, "verification": audit["verification"],
        "tolerance": {"rtol": ma.RTOL, "atol": ma.ATOL},
    }
    ma.write_new(root / ma.PREDICTIONS_MANIFEST_PATH,
                 (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())

    full = {
        "schema": "calibration-weighting-audit/0.1",
        "scope": "manuscript-only descriptive analysis of the frozen 75% primary pairwise "
        "model; not a new prediction experiment; frozen branch unchanged",
        "frozen_result_branch": frozen["result_branch"]["branch"],
        "inputs": inputs, "code_sha256": code, "software": software,
        "predictions": {k: predictions[k] for k in ("path", "rows", "sha256",
                                                    "logical_sha256")},
        "predictions_manifest_sha256": ftm.sha256_file(root / ma.PREDICTIONS_MANIFEST_PATH),
        "bootstrap": {"resamples": ma.RESAMPLES, "seed": ma.SEED, "unit": "task cluster",
                      "within": "held-out family"},
        "target_false_alarm_rate": ma.TARGET_FPR,
        "tolerance": {"rtol": ma.RTOL, "atol": ma.ATOL},
        "method": list(ma.METHOD), "runtime_seconds": round(elapsed, 1),
        **audit,
    }
    full["interpretation_text"] = ma.interpretation_text(full)
    ma.write_new(root / ma.AUDIT_JSON_PATH,
                 (json.dumps(full, indent=2, sort_keys=True) + "\n").encode())
    ma.write_new(root / ma.AUDIT_MD_PATH, ma.markdown(full).encode())
    print(json.dumps({"predictions_sha256": predictions["sha256"],
                      "predictions_logical_sha256": logical,
                      "changes_interpretation": audit["interpretation"][
                          "changes_calibration_collapse_interpretation"]}, sort_keys=True))


if __name__ == "__main__":
    main()
