"""Post-result descriptive source-evaluation operating-rate audit.

Refits the four frozen 75%-progress outer folds with the unchanged frozen code,
verifies every fold against ``reports/failure_transfer_results.json``, and only
then derives source-calibration, source-evaluation and held-out-target operating
rates at the frozen thresholds, cross-checks them against the earlier
calibration weighting audit (read only) and writes
``reports/source_eval_operating_audit.{json,md}``. It refuses to start if either
output exists, creates each file exclusively, and changes no frozen artifact.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma
from trace_slicing import source_eval_operating_audit as soea

ROOT = Path(__file__).resolve().parents[1]
OWN_CODE = ("src/trace_slicing/source_eval_operating_audit.py",
            "scripts/run_source_eval_operating_audit.py")
FROZEN_CODE_KEYS = ("src/trace_slicing/failure_transfer_model.py",
                    "scripts/run_failure_transfer.py",
                    "src/trace_slicing/feature_table.py")


def _runner():
    path = ROOT / "scripts/run_failure_transfer.py"
    spec = importlib.util.spec_from_file_location("run_failure_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frozen(root: Path = ROOT) -> tuple[dict, dict]:
    """Frozen results and the prior audit, each pinned by SHA-256, plus code checks."""

    path = root / soea.RESULTS_PATH
    got = ftm.sha256_file(path)
    if got != soea.RESULTS_SHA256:
        raise ftm.FrozenInputError(f"{soea.RESULTS_PATH} sha256 {got} != {soea.RESULTS_SHA256}")
    frozen = json.loads(path.read_text())
    for key in FROZEN_CODE_KEYS:
        if ftm.sha256_file(root / key) != frozen["code_sha256"][key]:
            raise ftm.FrozenInputError(f"{key} changed since the frozen run")
    if frozen["result_branch"]["branch"] != "no_signal":
        raise ftm.FrozenInputError("frozen result branch is not no_signal")
    prior_path = root / soea.PRIOR_AUDIT_PATH
    got = ftm.sha256_file(prior_path)
    if got != soea.PRIOR_AUDIT_SHA256:
        raise ftm.FrozenInputError(f"{soea.PRIOR_AUDIT_PATH} sha256 {got} != pinned")
    prior = json.loads(prior_path.read_text())
    for key, want in soea.REUSED_CODE_SHA256.items():
        now = ftm.sha256_file(root / key)
        if now != want or prior["code_sha256"].get(key) != want:
            raise ftm.FrozenInputError(f"{key} changed since the calibration weighting audit")
    return frozen, prior


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="reproduce in memory and require the existing reports to match exactly",
    )
    args = parser.parse_args(argv)
    existing = soea.existing_outputs(root)
    if not args.check and existing:
        raise SystemExit(f"outputs exist; refusing to overwrite: {existing}")
    if args.check and len(existing) != len(soea.OUTPUT_PATHS):
        raise SystemExit(f"cannot check incomplete outputs: {existing}")
    frozen, prior = load_frozen(root)
    runner = _runner()
    prereg, data, checks = runner.prepare(root)
    _clarifications, clarifications_sha = runner.load_clarifications()
    np.seterr(over="ignore")
    audit = soea.analyze(prereg, data, frozen)  # verifies every fold before deriving
    problems = soea.cross_check_prior(prior, audit["per_fold"])
    if problems:
        raise soea.ReproductionError("prior audit differs: " + "; ".join(problems[:20]))

    inputs = {
        "results_path": soea.RESULTS_PATH, "results_sha256": soea.RESULTS_SHA256,
        "prior_audit_path": soea.PRIOR_AUDIT_PATH,
        "prior_audit_sha256": soea.PRIOR_AUDIT_SHA256,
        "preregistration_raw_sha256": ftm.PREREG_RAW_SHA256,
        "implementation_clarifications_sha256": clarifications_sha,
        "frozen_input_sha256": checks["hashes"],
        "frozen_code_sha256": {k: frozen["code_sha256"][k] for k in FROZEN_CODE_KEYS},
        "reused_code_sha256": dict(soea.REUSED_CODE_SHA256),
    }
    software = {"python": sys.version.split()[0], "numpy": np.__version__,
                **{m: __import__(m).__version__ for m in ("sklearn", "scipy", "pyarrow")}}
    full = {
        "schema": "source-eval-operating-audit/0.1",
        "status": soea.STATUS,
        "scope": "post-result descriptive comparison of source-calibration, unused "
                 "source-evaluation and held-out-target operating rates at the frozen 75% "
                 "primary pairwise thresholds; not preregistered; not a new prediction "
                 "experiment; frozen branch unchanged",
        "frozen_result_branch": frozen["result_branch"]["branch"],
        "inputs": inputs, "code_sha256": ma.code_sha256(root, OWN_CODE),
        "software": software, "target_false_alarm_rate": soea.TARGET_FPR,
        "reference_band_half_width": soea.TOLERANCE,
        "weighting_schemes": {
            "deployment_run": "every run counts once",
            "equal_family_unit_run": "ftm.run_weights over the successful (FPR) or failed "
                                     "(TPR) runs of the set"},
        "bootstrap": {"resamples": soea.RESAMPLES, "seed": soea.SEED, "unit": "task cluster",
                      "within": "source family", "set": "source_eval"},
        "tolerance": {"rtol": soea.RTOL, "atol": soea.ATOL},
        "prior_audit_cross_check": {"mismatches": 0},
        "method": list(soea.METHOD),
        **audit,
    }
    full["reading_text"] = soea.reading_text(full)
    json_blob = (json.dumps(full, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    markdown_blob = soea.markdown(full).encode()
    json_path = root / soea.AUDIT_JSON_PATH
    markdown_path = root / soea.AUDIT_MD_PATH
    if args.check:
        for path, expected in ((json_path, json_blob), (markdown_path, markdown_blob)):
            if path.read_bytes() != expected:
                raise SystemExit(f"output differs from deterministic regeneration: {path}")
        print(json.dumps({"checked": list(soea.OUTPUT_PATHS), "status": "ok"}, sort_keys=True))
        return
    # Write only after every verification passed.
    ma.write_new(json_path, json_blob)
    ma.write_new(markdown_path, markdown_blob)
    print(json.dumps({"written": list(soea.OUTPUT_PATHS)}, sort_keys=True))


if __name__ == "__main__":
    main()
