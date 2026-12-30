"""Build the immutable structural feature table (Gate D input).

Streams every primary run through the final coverage loaders, keeps only the
manifest ``run_id`` join, and writes ``manifests/structural_feature_table.parquet``
plus its manifest and ``.sha256`` files. The Parquet file is written twice and
both copies must be byte-identical; the file read back must reproduce the
logical hash. An existing table with different content is never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from trace_slicing import feature_table as ft
from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/failure_transfer_dataset_manifest.json"
COVERAGE = ROOT / "reports/structural_feature_coverage.json"
TABLE = ROOT / "manifests/structural_feature_table.parquet"
TABLE_MANIFEST = ROOT / "manifests/structural_feature_table_manifest.json"
EXPECTED_RUNS = 105576
PRIMARY = ("swe", "mcp", "general_assistant", "computer_use")


def _coverage_loaders():
    path = Path(__file__).with_name("audit_structural_feature_coverage.py")
    spec = importlib.util.spec_from_file_location("audit_structural_feature_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sidecar(path: Path) -> None:
    path.with_name(path.name + ".sha256").write_text(f"{_sha(path)}  {path.name}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True,
                        help="directory for the two verification builds")
    args = parser.parse_args()

    feature_code = _sha(Path(sf.__file__))
    if feature_code != ft.EXPECTED_FEATURE_CODE_SHA256:
        raise SystemExit(f"structural_features.py hash {feature_code} is not the frozen one")
    coverage = json.loads(COVERAGE.read_text())
    if coverage["feature_code_sha256"] != feature_code:
        raise SystemExit("coverage report was produced by different feature code")
    run_ids, manifest_sha = ft.load_run_ids(MANIFEST)
    if len(run_ids) != EXPECTED_RUNS:
        raise SystemExit(f"{len(run_ids)} manifest runs != {EXPECTED_RUNS}")

    loaders = _coverage_loaders()
    if tuple(sorted(loaders.FAMILIES)) != tuple(sorted(PRIMARY)):
        raise SystemExit("coverage loaders do not match the primary families")

    def streams():
        for family in PRIMARY:
            for name, options in loaders.FAMILIES[family]:
                print(f"streaming {name}", file=sys.stderr, flush=True)
                yield name, loaders.source_runs(name, options, None)

    rows = ft.table_rows(streams(), run_ids)
    counts = ft.validate(rows, run_ids)
    nulls = ft.null_counts(rows)
    expected_nulls = ft.expected_null_counts(coverage, PRIMARY)
    if nulls != expected_nulls:
        raise SystemExit(f"null counts differ from coverage report: {nulls} vs {expected_nulls}")
    logical = ft.logical_sha256(rows)

    args.scratch.mkdir(parents=True, exist_ok=True)
    builds = [ft.write_parquet(rows, args.scratch / f"build_{k}.parquet") for k in (1, 2)]
    if builds[0] != builds[1]:
        raise SystemExit(f"parquet builds differ: {builds}")
    back = ft.read_parquet(args.scratch / "build_1.parquet")
    if ft.logical_sha256(back) != logical:
        raise SystemExit("parquet read-back changes the logical hash")
    if TABLE.exists() and _sha(TABLE) != builds[0]["sha256"]:
        raise SystemExit(f"{TABLE} exists with different content; refusing to overwrite")
    shutil.copyfile(args.scratch / "build_1.parquet", TABLE)
    if _sha(TABLE) != builds[0]["sha256"]:
        raise SystemExit("copied table hash differs from the verified build")

    manifest = {
        "schema": "structural-feature-table-manifest/0.1",
        "status": "label-free structural feature table; not the frozen preregistration",
        "table": TABLE.name,
        "input_manifest": {"file": MANIFEST.name, "sha256": manifest_sha,
                           "columns_read": ["run_id"]},
        "feature_code": {"file": "src/trace_slicing/structural_features.py",
                         "sha256": feature_code},
        "builder_code_sha256": {
            path: _sha(ROOT / path) for path in (
                "src/trace_slicing/feature_table.py",
                "scripts/build_structural_feature_table.py",
                "scripts/audit_structural_feature_coverage.py",
                "src/trace_slicing/source_identity_probe.py",
            )
        },
        "coverage_report_sha256": _sha(COVERAGE),
        "columns": list(ft.COLUMNS),
        "features": list(ft.FEATURES),
        "progress_levels": list(ft.PROGRESS_LEVELS),
        "unavailable_reasons": list(ft.REASONS),
        "row_order": ["run_id", "progress"],
        "counts": counts,
        "null_counts_by_progress": nulls,
        "null_counts_match_coverage_report": True,
        "unavailable_reason_counts_by_progress": ft.reason_counts(rows),
        "parquet": {"settings": ft.PARQUET_SETTINGS, "bytes": builds[0]["bytes"],
                    "sha256": builds[0]["sha256"], "rebuilds_identical": True},
        "logical_sha256": logical,
        "logical_hash_rule": "sha256 of JSON lines [[column, value], ...] in column order; "
        "floats as repr, nulls as null",
    }
    TABLE_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _sidecar(TABLE)
    _sidecar(TABLE_MANIFEST)
    print(json.dumps({"rows": counts["rows"], "parquet_sha256": builds[0]["sha256"],
                      "logical_sha256": logical, "bytes": builds[0]["bytes"]}, sort_keys=True))


if __name__ == "__main__":
    main()
