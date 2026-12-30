"""Run the pre-freeze source-family identity probe on the primary families.

Runs come from the final coverage loaders (``audit_structural_feature_coverage``)
and are joined to the pinned dataset manifest for family, unit, cluster and fold.
Only the structural view of each run is read (``source_identity_probe.FeatureView``).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from trace_slicing import source_identity_probe as probe
from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "manifests/failure_transfer_dataset_manifest.json"
OUTPUT = ROOT / "reports/source_identity_probe.json"


def _coverage_loaders():
    path = Path(__file__).with_name("audit_structural_feature_coverage.py")
    spec = importlib.util.spec_from_file_location("audit_structural_feature_coverage", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    assignments, facts = probe.load_assignments(args.manifest)
    if tuple(facts["intended_primary_features"]) != probe.FEATURES:
        raise SystemExit("manifest feature list differs from INTENDED_PRIMARY_FEATURES")
    leaks = probe.grouping_leaks(assignments.values())
    if any(leaks.values()):
        raise SystemExit(f"grouping leaks: {leaks}")

    coverage = _coverage_loaders()
    families = facts["primary_families"]
    if sorted(families) != sorted(coverage.FAMILIES):
        raise SystemExit(f"manifest families {families} != coverage families")
    sources = [(name, options) for family in families for name, options in
               coverage.FAMILIES[family]]

    def streams():
        for name, options in sources:
            print(f"streaming {name}", file=sys.stderr, flush=True)
            yield name, coverage.source_runs(name, options, None)

    data = probe.collect(streams(), assignments)
    if data.manifest_runs_not_streamed:
        raise SystemExit(f"manifest runs not streamed: {dict(data.manifest_runs_not_streamed)}")
    result = probe.run_probe(data)
    code = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in (
        "src/trace_slicing/source_identity_probe.py",
        "src/trace_slicing/structural_features.py",
        "scripts/run_source_identity_probe.py",
    )}
    report = {
        "schema": "source-identity-probe/0.1",
        "status": "pre-freeze diagnostic; no failure predictor trained",
        "manifest_sha256": facts["sha256"],
        "manifest_columns_read": list(probe.ASSIGNMENT_COLUMNS),
        "run_fields_read": ["events", "steps", "events_truncated flag"],
        "progress": probe.PROGRESS,
        "features": list(probe.FEATURES),
        "families": families,
        "model": {
            "preprocessing": "StandardScaler fitted on training folds",
            "classifier": "multinomial L2 logistic regression, lbfgs",
            "C": probe.C,
            "max_iter": probe.MAX_ITER,
            "sample_weight": "class-balanced over families in the training folds",
            "folds": "manifest fold column (5 cluster-grouped folds)",
        },
        "grouping_leaks": leaks,
        "code_sha256": code,
        "structural_features_sha256_matches_coverage": code[
            "src/trace_slicing/structural_features.py"] == hashlib.sha256(
                Path(sf.__file__).read_bytes()).hexdigest(),
        **result,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    primary = result["primary"]["pooled_out_of_fold"]
    print(json.dumps({
        "output": str(args.output),
        "balanced_accuracy": primary["balanced_accuracy"],
        "macro_f1": primary["macro_f1"],
        "recall_by_family": primary["recall_by_family"],
        "call_count_only": result["baselines"]["call_count_only"]["pooled_out_of_fold"][
            "balanced_accuracy"],
        "without_call_count": result["baselines"]["intended_without_call_count"][
            "pooled_out_of_fold"]["balanced_accuracy"],
        "interpretation": result["interpretation"]["reading"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
