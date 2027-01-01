"""Phase 3 S0: build the label-free placeholder sequence table.

Follows ``phase3_prep_2026-12-31/S0_SEQUENCE_EXTRACTION.md``. Every primary run
is streamed through the frozen coverage loaders and read only through
``FeatureView``. In the same pass the frozen 25/50/75/100 feature rows are
rebuilt; they must reproduce the frozen logical hash, the frozen Parquet bytes,
row counts, null counts and reason counts before any output is retained.

Gates (any mismatch exits non-zero and writes nothing under ``manifests/``):
    * every ``COMMON.json`` input hash and software version;
    * frozen feature code, coverage report and feature-table manifest identity;
    * 105576 manifest runs, each streamed exactly once;
    * rebuilt feature table: logical hash, Parquet bytes, counts, nulls, reasons;
    * sequence table: invariants, two byte-identical builds, read-back hash.

Sources stream in parallel, one process per source (at most 8). Numerical
libraries are limited to one thread. Existing outputs with different content are
never overwritten.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS",
             "ARROW_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.metadata  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

from trace_slicing import feature_table as ft  # noqa: E402
from trace_slicing import phase3_sequence as ps  # noqa: E402
from trace_slicing import structural_features as sf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "phase3_prep_2026-12-31"
COMMON = PREP / "COMMON.json"
MANIFEST = ROOT / "manifests/failure_transfer_dataset_manifest.json"
COVERAGE = ROOT / "reports/structural_feature_coverage.json"
FROZEN_TABLE = ROOT / "manifests/structural_feature_table.parquet"
FROZEN_TABLE_MANIFEST = ROOT / "manifests/structural_feature_table_manifest.json"
TABLE = ROOT / "manifests/phase3_sequence_table.parquet"
TABLE_MANIFEST = ROOT / "manifests/phase3_sequence_table_manifest.json"
EXPECTED_RUNS = 105576
EXPECTED_FEATURE_LOGICAL_SHA256 = (
    "b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113")
PRIMARY = ("swe", "mcp", "general_assistant", "computer_use")
MAX_WORKERS = 8
CODE_FILES = (
    "src/trace_slicing/phase3_sequence.py",
    "scripts/build_phase3_sequence_table.py",
    "tests/test_phase3_sequence.py",
    "src/trace_slicing/structural_features.py",
    "src/trace_slicing/feature_table.py",
    "src/trace_slicing/source_identity_probe.py",
    "scripts/audit_structural_feature_coverage.py",
    "scripts/build_structural_feature_table.py",
    "src/trace_slicing/gelato_osworld_adapter.py",
    "src/trace_slicing/mcpmark_adapter.py",
    "src/trace_slicing/omnilingual_gaia2_adapter.py",
    "src/trace_slicing/terminalbench_adapter.py",
    "uv.lock",
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sidecar(path: Path) -> None:
    path.with_name(path.name + ".sha256").write_text(f"{_sha(path)}  {path.name}\n")


def _stop(message: str) -> None:
    raise SystemExit(f"S0 STOP: {message}")


def _coverage_loaders():
    path = ROOT / "scripts/audit_structural_feature_coverage.py"
    spec = importlib.util.spec_from_file_location("audit_structural_feature_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source_records(name: str, options: dict | None, wanted: list[str]) -> tuple[str, list, float]:
    """Worker: stream one source and return its per-run records."""

    started = time.monotonic()
    loaders = _coverage_loaders()
    out = ps.records([(name, loaders.source_runs(name, options, None))], wanted)
    return name, out, time.monotonic() - started


def _software(common: dict) -> dict:
    import agentpile
    import numpy
    import pyarrow
    import scipy
    import sklearn

    direct = json.loads(importlib.metadata.distribution("agentpile").read_text("direct_url.json")
                        or "{}")
    found = {
        "agentpile": f"{agentpile.__version__}@{direct.get('vcs_info', {}).get('commit_id')}",
        "numpy": numpy.__version__,
        "pyarrow": pyarrow.__version__,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "scipy": scipy.__version__,
    }
    if found != common["software"]:
        _stop(f"software {found} != COMMON {common['software']}")
    return found


def _check_inputs(common: dict) -> dict:
    checked = {}
    for name, value in sorted(common["inputs"].items()):
        got = _sha(ROOT / value["path"])
        if got != value["sha256"]:
            _stop(f"COMMON input {name} ({value['path']}): {got} != {value['sha256']}")
        checked[name] = {"path": value["path"], "sha256": got}
    return checked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True,
                        help="directory for verification builds (outside manifests/)")
    parser.add_argument("--workers", type=int, default=6, help=f"at most {MAX_WORKERS}")
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        _stop(f"--workers must be in 1..{MAX_WORKERS}")
    started = time.monotonic()

    common = json.loads(COMMON.read_text())
    inputs = _check_inputs(common)
    software = _software(common)

    feature_code = _sha(Path(sf.__file__))
    if feature_code != ft.EXPECTED_FEATURE_CODE_SHA256:
        _stop(f"structural_features.py {feature_code} is not the frozen file")
    coverage = json.loads(COVERAGE.read_text())
    if coverage["feature_code_sha256"] != feature_code:
        _stop("coverage report was produced by different feature code")
    frozen = json.loads(FROZEN_TABLE_MANIFEST.read_text())
    if frozen["coverage_report_sha256"] != _sha(COVERAGE):
        _stop("coverage report differs from the one the frozen table used")
    if frozen["logical_sha256"] != EXPECTED_FEATURE_LOGICAL_SHA256:
        _stop("frozen table manifest does not carry the expected logical hash")
    if frozen["parquet"]["sha256"] != _sha(FROZEN_TABLE):
        _stop("frozen feature table bytes differ from its manifest")
    for code_path, sha in frozen["builder_code_sha256"].items():
        if _sha(ROOT / code_path) != sha:
            _stop(f"frozen builder code changed: {code_path}")

    run_ids, manifest_sha = ft.load_run_ids(MANIFEST)
    if len(run_ids) != EXPECTED_RUNS:
        _stop(f"{len(run_ids)} manifest runs != {EXPECTED_RUNS}")
    loaders = _coverage_loaders()
    if tuple(sorted(loaders.FAMILIES)) != tuple(sorted(PRIMARY)):
        _stop("coverage loaders do not match the primary families")
    sources = [(name, options) for family in PRIMARY
               for name, options in loaders.FAMILIES[family]]

    timings: dict[str, float] = {}
    parts: dict[str, list] = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(args.workers, len(sources)),
                             mp_context=context) as pool:
        futures = [pool.submit(_source_records, name, options, run_ids)
                   for name, options in sources]
        for future in futures:
            name, records, seconds = future.result()
            parts[name] = records
            timings[name] = round(seconds, 1)
            print(f"  {name}: {len(records)} runs in {seconds:.0f}s", file=sys.stderr, flush=True)
    sequences, features = ps.merge([parts[name] for name, _ in sources], run_ids)
    del parts

    # -- frozen feature-table reproduction gate -------------------------------------
    counts = ft.validate(features, run_ids)
    if counts != frozen["counts"]:
        _stop(f"feature counts {counts} != frozen {frozen['counts']}")
    nulls = ft.null_counts(features)
    if nulls != ft.expected_null_counts(coverage, PRIMARY):
        _stop("feature null counts differ from the coverage report")
    if nulls != frozen["null_counts_by_progress"]:
        _stop("feature null counts differ from the frozen table manifest")
    reasons = ft.reason_counts(features)
    if reasons != frozen["unavailable_reason_counts_by_progress"]:
        _stop("unavailable-reason counts differ from the frozen table manifest")
    feature_logical = ft.logical_sha256(features)
    if feature_logical != EXPECTED_FEATURE_LOGICAL_SHA256:
        _stop(f"feature logical hash {feature_logical} != {EXPECTED_FEATURE_LOGICAL_SHA256}")
    args.scratch.mkdir(parents=True, exist_ok=True)
    rebuilt = ft.write_parquet(features, args.scratch / "feature_rebuild.parquet")
    if rebuilt["sha256"] != frozen["parquet"]["sha256"]:
        _stop(f"rebuilt feature parquet {rebuilt['sha256']} != frozen {frozen['parquet']['sha256']}")
    del features

    # -- sequence table ---------------------------------------------------------------
    seq_summary = ps.validate(sequences, run_ids)
    if seq_summary["truncated_runs"] != nulls["100"]["call_count"]:
        _stop("truncated runs differ from the frozen call_count null count")
    logical = ps.logical_sha256(sequences)
    builds = [ps.write_parquet(sequences, args.scratch / f"sequence_build_{k}.parquet")
              for k in (1, 2)]
    if builds[0] != builds[1]:
        _stop(f"sequence parquet builds differ: {builds}")
    back = ps.read_parquet(args.scratch / "sequence_build_1.parquet")
    if ps.logical_sha256(back) != logical:
        _stop("sequence parquet read-back changes the logical hash")
    del back

    manifest = {
        "schema": "phase3-sequence-table-manifest/1.0",
        "status": "S0 label-free placeholder sequences; local-only run-level output",
        "procedure": "phase3_prep_2026-12-31/S0_SEQUENCE_EXTRACTION.md",
        "procedure_sha256": _sha(PREP / "S0_SEQUENCE_EXTRACTION.md"),
        "common_sha256": _sha(COMMON),
        "table": TABLE.name,
        "columns": list(ps.COLUMNS),
        "encoding": {
            "run_id": "<dataset>:<run id>, the frozen feature-table key",
            "placeholder_sequence": "int32 list; tool_k -> k by first occurrence within the "
            "run, in operation-stream order; null element = call without a source tool name",
            "final_call_count": "N = calls in the whole operation stream = sequence length",
            "truncated": "structural_features.is_truncated; truncated runs keep the reader's "
            "sequence and have unavailable frozen features",
        },
        "row_order": ["run_id"],
        "read_path": "coverage loaders -> FeatureView (events, steps, truncation flag only)",
        "input_manifest": {"file": MANIFEST.name, "sha256": manifest_sha,
                           "columns_read": ["run_id"]},
        "counts": seq_summary,
        "parquet": {"settings": ps.PARQUET_SETTINGS, "bytes": builds[0]["bytes"],
                    "sha256": builds[0]["sha256"], "rebuilds_identical": True},
        "logical_sha256": logical,
        "logical_hash_rule": "sha256 of JSON lines [[column, value], ...] in column order; "
        "lists as JSON arrays, null elements as null",
        "feature_reproduction": {
            "logical_sha256": feature_logical,
            "expected_logical_sha256": EXPECTED_FEATURE_LOGICAL_SHA256,
            "parquet_sha256": rebuilt["sha256"],
            "frozen_parquet_sha256": frozen["parquet"]["sha256"],
            "counts": counts,
            "null_counts_match_frozen_and_coverage": True,
            "reason_counts_match_frozen": True,
            "same_pass": True,
        },
        "common_inputs_verified": inputs,
        "software": software,
        "source_pins": coverage["source_pins"],
        "code_sha256": {path: _sha(ROOT / path) for path in CODE_FILES},
        "parallelism": {"max_workers": MAX_WORKERS, "workers": args.workers,
                        "unit": "one process per source", "numerical_threads": 1},
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    for path, want in ((TABLE, builds[0]["sha256"]),
                       (TABLE_MANIFEST, hashlib.sha256(text.encode()).hexdigest())):
        if path.exists() and _sha(path) != want:
            _stop(f"{path} exists with different content; refusing to overwrite")
    shutil.copyfile(args.scratch / "sequence_build_1.parquet", TABLE)
    if _sha(TABLE) != builds[0]["sha256"]:
        _stop("copied sequence table hash differs from the verified build")
    TABLE_MANIFEST.write_text(text)
    _sidecar(TABLE)
    _sidecar(TABLE_MANIFEST)
    print(json.dumps({
        "rows": seq_summary["rows"], "sequence_parquet_sha256": builds[0]["sha256"],
        "sequence_logical_sha256": logical, "bytes": builds[0]["bytes"],
        "manifest_sha256": _sha(TABLE_MANIFEST), "feature_logical_sha256": feature_logical,
        "source_seconds": timings, "runtime_seconds": round(time.monotonic() - started, 1),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
