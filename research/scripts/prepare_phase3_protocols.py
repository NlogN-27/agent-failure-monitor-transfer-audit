"""Create and verify the local Phase 3A–3E protocol freeze package.

The package is preparatory only. This script reads no outcomes, fits no model,
and never executes a Phase 3 study.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

RESEARCH = Path(__file__).resolve().parents[1]
OUTPUT = RESEARCH / "phase3_prep_2026-12-31"
DATE = "2026-12-31"
INPUT_PATHS = {
    "preregistration": "manifests/failure_transfer_preregistration.json",
    "implementation_clarifications": "manifests/failure_transfer_implementation_clarifications.json",
    "dataset_manifest": "manifests/failure_transfer_dataset_manifest.json",
    "feature_table": "manifests/structural_feature_table.parquet",
    "feature_table_manifest": "manifests/structural_feature_table_manifest.json",
    "results": "reports/failure_transfer_results.json",
    "predictions": "reports/failure_transfer_primary_predictions.parquet",
    "predictions_manifest": "reports/failure_transfer_primary_predictions_manifest.json",
    "failure_transfer_model": "src/trace_slicing/failure_transfer_model.py",
    "structural_features": "src/trace_slicing/structural_features.py",
    "feature_table_code": "src/trace_slicing/feature_table.py",
    "frozen_runner": "scripts/run_failure_transfer.py",
    "target_assisted_baselines": "src/trace_slicing/target_assisted_baselines.py",
    "environment_lock": "uv.lock",
}
EXPECTED = {
    "preregistration": "9a967136977ebf6ccc2b1531e22cd43431c5f31e87110212587089d1330d3fad",
    "implementation_clarifications": "0bdb0421b97827c7a056c5f232eda2bd7a6e99b50990d6e41d30fe601558f4ae",
    "dataset_manifest": "f149a285f6a6345a93488b725dd208079519a82b902912f65fab3434183bc15b",
    "feature_table": "bf8338b614190a72fe312a0f1e12cba35280610d948b35628132954cbcd9d446",
    "feature_table_manifest": "a756e291726be0764e64b48ccfa825a483ab6325d6e61f3ff5f5bdd3e50e3179",
    "results": "ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9",
    "predictions": "ae791cdf3201403fbb516fb2e6c0ecfceb904164a350632f7e0a443cdfe53cf0",
    "predictions_manifest": "1dc90dbf3cd9d15216142ccf7bc1663e8815f5786d65839aef9c7f750c344fec",
    "failure_transfer_model": "3056c1cb14cc2bb9a8924e4e02f20348378a19046d94747a5b86d7f76a4ccb6d",
    "structural_features": "a03c442f3f42176bc9a5aa482262e6872d82bcc0170a0903d5469c9e269d5057",
    "feature_table_code": "051f3d07f8e162f2a7134a08ebd52fb5433690243842e0beba8886ac53fea5a4",
    "frozen_runner": "43e70e8eca576bd77420e3c1399f3492f260132ee121d4179c72e38f47abf4ff",
    "target_assisted_baselines": "dcd84f1861e7cc5f7a3b228af9c32f7034af579820615e4bf2b2e5052ff99333",
    "environment_lock": "686b258da1b7eab1d9b6250b3684376b03ecf2cbe84a7e9e275a5ff0a1c49907",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def common() -> dict[str, Any]:
    inputs = {}
    for name, relative in INPUT_PATHS.items():
        path = RESEARCH / relative
        got = sha256(path)
        expected = EXPECTED[name]
        if got != expected:
            raise RuntimeError(f"{relative} sha256 {got} != {expected}")
        inputs[name] = {"path": relative, "sha256": got}
    return {
        "schema": "failure-transfer-phase3-common/1.0",
        "date": DATE,
        "status": "post-result exploratory preparation; no Phase 3 result executed",
        "original_result_branch": "no_signal",
        "original_stop_model_development": True,
        "original_result_sha256": EXPECTED["results"],
        "scope": ["3A", "3B", "3C", "3D", "3E"],
        "excluded_scope": ["3F", "new primary family", "deep model", "semantic content"],
        "known_before_design": [
            "all frozen 25/50/75/100 results",
            "frozen coefficients and comparator diagnostics",
            "zero-call sensitivity",
            "shared-lineage sensitivity",
            "post-result source-evaluation and weighting audits",
        ],
        "inputs": inputs,
        "software": {
            "python": "3.12.14",
            "numpy": "2.2.6",
            "scikit_learn": "1.6.1",
            "pyarrow": "18.1.0",
            "scipy": "1.15.1",
            "agentpile": "0.3.1@c8095e2d96e83271f9acd7701ad20cbdca6b399f",
        },
        "reproduction_gate": {
            "rtol": 1e-9,
            "atol": 1e-12,
            "require_frozen_fold_reproduction_before_refit": True,
        },
        "uncertainty": {
            "bootstrap_resamples": 2000,
            "bootstrap_seed": 31415,
            "unit": "task cluster within target family",
            "paired_common_unit_comparisons": True,
            "cross_population_resamples_recompute_both_populations": True,
            "holm_scope": "four family primary contrasts within each sub-study",
        },
        "global_stop_rules": [
            "stop before fitting on any hash, count, or isolation mismatch",
            "do not change a protocol after its first outcome-bearing output",
            "log defect reruns only when no result was printed or retained",
            "report null and unfavorable outcomes",
            "never modify the original result file or branch",
        ],
        "output_policy": {
            "root": "reports/phase3/<study>/",
            "refuse_overwrite": True,
            "run_level_outputs": "local-only and added to WITHHELD.md",
            "attempt_log": "phase3_prep_2026-12-31/EXECUTION_ATTEMPTS.json",
        },
    }


def base(study: str, title: str) -> dict[str, Any]:
    return {
        "schema": f"failure-transfer-phase3-{study.lower()}/1.0",
        "study": study,
        "title": title,
        "date": DATE,
        "status": "locally frozen exploratory protocol; not executed",
        "claim_boundary": (
            "This study cannot alter the original no_signal branch, primary feature set, "
            "thresholds, or claims. Results are post-result exploratory."
        ),
        "common_protocol": "COMMON.json",
        "report_null_and_unfavorable_results": True,
    }


def protocols() -> dict[str, dict[str, Any]]:
    p3a = base("3A", "Full-sequence exposure audit")
    p3a.update(
        {
            "model_refit": False,
            "inputs": ["feature_table", "dataset_manifest", "predictions"],
            "primary": "per-family share of complete runs with 1 <= final call count <= 3",
            "secondary": [
                "counts for final call count 0,1,2,3,>=4 by family and outcome",
                "same counts on mixed-unit runs",
                "unchanged-score sensitivity dropping N<=3 and recomputing mixed units",
                "variant dropping 1<=N<=3 while retaining zero-call runs",
            ],
            "assertions": [
                "call_count_75 == ceil(0.75 * call_count_100) on eligible rows",
                "all 13 feature values at 75 and 100 agree when 1<=N<=3",
            ],
            "metrics": ["coverage", "units_lost", "wu_auroc", "fpr", "recall", "precision", "alert_rate"],
            "feasibility": "counts always defined; sensitivity requires at least one remaining mixed unit",
            "ordering": "3B protocol choices are frozen before 3A executes",
            "runtime_estimate": "under 2 minutes",
        }
    )
    p3b = base("3B", "Observable fixed-call checkpoint")
    p3b.update(
        {
            "model_refit": True,
            "sequence_input": {
                "path": "manifests/phase3_sequence_table.parquet",
                "sha256": "3bd1b65e583525fbe0d0f431bb291c8991eb6ebc41119a7bc49b261ceb1ed47c",
                "logical_sha256": "aac348dd0b18d11a7859d89d13faa3309c3df84fe0c2517c72bdcbfcd26b03d1",
                "manifest": "manifests/phase3_sequence_table_manifest.json",
                "manifest_sha256": "2c7d33eddf34c33cd905cfb7e1bbd0eeca8bf6e1a002cc5a6ea21fc316a09dad",
            },
            "decision_instant": "immediately after call k is issued",
            "primary_checkpoint": 5,
            "secondary_checkpoints": [3, 10, 20],
            "cohort": "runs with final call count N >= k; described as runs reaching call k",
            "features": "the frozen feature extractor on calls 1..k, excluding constant call_count",
            "call_count_reference": "tied WU-AUROC 0.5; no advantage criterion",
            "fitting": "original grouped partitions, frozen C grid, source-only calibration and threshold",
            "feasibility": {
                "target_mixed_units_min": 50,
                "target_configurations_min": 2,
                "source_families_with_fit_mixed_units_min": 2,
                "calibration_must_have_both_outcomes": True,
                "failed_family_action": "coverage only; never move k",
            },
            "metrics": ["coverage", "wu_auroc", "fpr", "recall", "precision", "alert_volume"],
            "rate_denominators": ["conditional on cohort", "over starting runs with non-reaching runs not alarmed"],
            "secondary_common_support": {
                "population_effect": "frozen 75% score on k-cohort units minus frozen 75% score on original units",
                "information_effect": "checkpoint score minus frozen 75% score on identical units",
            },
            "runtime_estimate": "15-90 minutes depending on parallelism",
        }
    )
    p3c = base("3C", "Shared-lineage exclusion with matched controls")
    p3c.update(
        {
            "model_refit": True,
            "targets": ["general_assistant", "swe"],
            "unavailable_targets": {
                "mcp": "fewer than two source families remain",
                "computer_use": "target lineage unavailable",
            },
            "reproduction_targets": {
                "general_assistant_wu_auroc": 0.4712879409351928,
                "general_assistant_fit_runs": 3415,
                "swe_wu_auroc": 0.5218166418075605,
                "swe_fit_runs": 6695,
            },
            "control_a": "drop families emptied by lineage removal; retain all configurations in partly affected families",
            "control_b": {
                "draws": 200,
                "sample_whole_configurations": True,
                "match_fit_mixed_units_relative_tolerance": 0.10,
                "match_runs_relative_tolerance": 0.15,
                "preserve_emptied_and_untouched_families": True,
                "exclude_observed_lineage_set": True,
                "enumerate_if_fewer_than_draws": True,
            },
            "feasibility": {
                "minimum_distinct_matching_sets": 20,
                "below_minimum": "report exact coarse enumeration",
                "zero_sets": "unavailable; retain confounding caveat",
            },
            "primary": "empirical rank of observed lineage WU-AUROC among matched Control B values",
            "claim_boundary_extra": "a decline is not evidence of leakage",
            "runtime_estimate": "10-25 minutes on bounded parallel CPU workers",
        }
    )
    p3d = base("3D", "Source-only worst-family threshold")
    p3d.update(
        {
            "model_refit": "reproduce and verify the four frozen scorers; do not change scorer or calibration map",
            "fpr_ceiling": 0.10,
            "tolerance": 1e-12,
            "candidate_set": "unique calibrated risks plus nextafter candidates",
            "selection": "smallest threshold satisfying the ceiling in every source calibration family",
            "primary_weighting": "equal unit, then equal run within each source family",
            "secondary_weighting": "equal run within each source family",
            "no_ceiling_sweep": True,
            "no_alert_policy": "report explicitly if selected threshold produces no target alerts",
            "evaluation": [
                "unused-source worst-family and aggregate FPR",
                "target all-run and mixed-run FPR, recall, precision, and alert volume",
                "paired comparison with original threshold",
                "source and target score distributions with both thresholds",
            ],
            "feasibility": "each source calibration family has at least 50 successful runs",
            "claim_boundary_extra": "report detection cost; make no savings claim",
            "runtime_estimate": "5-20 minutes",
        }
    )
    p3e = base("3E", "Richer anonymized sequence representation")
    p3e.update(
        {
            "model_refit": True,
            "sequence_input": {
                "path": "manifests/phase3_sequence_table.parquet",
                "sha256": "3bd1b65e583525fbe0d0f431bb291c8991eb6ebc41119a7bc49b261ceb1ed47c",
                "logical_sha256": "aac348dd0b18d11a7859d89d13faa3309c3df84fe0c2517c72bdcbfcd26b03d1",
                "manifest": "manifests/phase3_sequence_table_manifest.json",
                "manifest_sha256": "2c7d33eddf34c33cd905cfb7e1bbd0eeca8bf6e1a002cc5a6ea21fc316a09dad",
            },
            "representation": {
                "ngrams": [2, 3],
                "placeholder_cap": 4,
                "overflow_token": "tool_5+",
                "maximum_candidates": 150,
                "minimum_document_frequency": 0.01,
                "minimum_source_families": 2,
                "denominator": "number of n-gram windows; zero windows map to zero",
                "vocabulary": "built independently per fold from source-fit runs only",
                "excluded_content": ["raw names", "arguments", "outputs", "metadata", "global name vocabulary"],
                "label_free_cap_evidence": {
                    "progress": 75,
                    "rows": 105255,
                    "share_unique_tool_count_le_4": 0.903938055199278,
                    "median_unique_tool_count": 3.0,
                    "p90_unique_tool_count": 4.0,
                },
            },
            "model": "frozen pairwise logistic on 13 plus vocabulary features, frozen C grid and calibration rule",
            "primary": "paired per-family transfer WU-AUROC difference: augmented minus frozen on identical units",
            "secondary": ["within-family difference", "n-gram-only model", "augmented-model alarm policy"],
            "feasibility": "at least five vocabulary entries in every fold",
            "stop_rule": "no other n, cap, frequency threshold, model class, or vocabulary after outcomes",
            "decision_wording": {
                "improvement": "narrows the original negative result to the 13 summaries",
                "null": "extends the evidence to one additional anonymized sequence representation",
            },
            "runtime_estimate": "15-60 minutes after S0",
        }
    )
    return {"3A": p3a, "3B": p3b, "3C": p3c, "3D": p3d, "3E": p3e}


def readme() -> str:
    return """# Phase 3A–3E preparation package

**Date:** 2026-12-31  
**Status:** protocols locally frozen; S0 and Phase 3A--3E executed as recorded in `EXECUTION_ATTEMPTS.json`.

The original `no_signal` branch and stop-model-development decision remain unchanged. Every Phase 3 result is post-result exploratory and stored separately under `research/reports/phase3/`. Phase 3F (new datasets) is explicitly out of scope. The protocol JSON `status` values record their freeze-time state and are not rewritten after execution.

## Executed order

1. Built S0 label-free placeholder sequences and reproduced the frozen feature-table logical hash.
2. Verified and locally froze all five protocol JSON files.
3. Executed 3A, 3B, 3D, 3C, and 3E; defect reruns are logged before successful outputs.
4. Reported null and unfavorable outcomes without altering an executed protocol.

3B was frozen before 3A because 3A reveals outcome-by-length patterns. Protocols 3B, 3C and 3E refit models but cannot alter the original paper branch or result file.

## Files

- `COMMON.json`: shared inputs, hashes, uncertainty and stop rules.
- `PROTOCOL_3A.json`–`PROTOCOL_3E.json`: study-specific choices.
- `*.frozen`: local content-hash records; these establish identity, not independent timing.
- `S0_SEQUENCE_EXTRACTION.md`: label-free preparation required by 3B and 3E.
- `EXECUTION_ATTEMPTS.json`: append-only execution log, initially empty.

Run `python research/scripts/run_phase3_preflight.py` before implementation or execution.
"""


def sequence_doc() -> str:
    return """# S0 label-free sequence extraction

S0 prepares the per-call placeholder sequences required by 3B and 3E. It reads no outcome field.

1. Stream every primary run with the frozen loaders from `research/scripts/audit_structural_feature_coverage.py`.
2. Apply the frozen operation stream and first-occurrence placeholder assignment.
3. Write `research/manifests/phase3_sequence_table.parquet` with `run_id`, placeholder integer sequence, final call count, and truncation flag.
4. In the same pass, rebuild the frozen 25/50/75/100 feature rows. Require the logical feature-table SHA-256 `b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113` and all frozen null counts.
5. Pin the new sequence-table byte and logical hashes into Protocols 3B and 3E before either executes.

A mismatch stops preparation. S0 may run before the exploratory protocols are frozen because it is label-free. Its output remains local if it contains run identifiers.
"""


def attempts() -> dict[str, Any]:
    return {
        "schema": "failure-transfer-phase3-execution-attempts/1.0",
        "status": "no Phase 3 execution attempted",
        "attempts": [],
    }


def output_texts(*, include_attempts: bool) -> dict[Path, str]:
    texts: dict[Path, str] = {
        OUTPUT / "README.md": readme(),
        OUTPUT / "COMMON.json": json.dumps(common(), indent=2, sort_keys=True) + "\n",
        OUTPUT / "S0_SEQUENCE_EXTRACTION.md": sequence_doc(),
    }
    if include_attempts:
        texts[OUTPUT / "EXECUTION_ATTEMPTS.json"] = (
            json.dumps(attempts(), indent=2, sort_keys=True) + "\n"
        )
    for study, protocol in protocols().items():
        path = OUTPUT / f"PROTOCOL_{study}.json"
        body = json.dumps(protocol, indent=2, sort_keys=True) + "\n"
        texts[path] = body
        texts[OUTPUT / f"PROTOCOL_{study}.frozen"] = json.dumps(
            {
                "schema": "local-protocol-content-freeze/1.0",
                "date": DATE,
                "path": path.name,
                "sha256": hashlib.sha256(body.encode()).hexdigest(),
                "note": "content identity only; not an independent timestamp",
            },
            indent=2,
            sort_keys=True,
        ) + "\n"
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--refresh-static",
        action="store_true",
        help="refresh static protocol files without touching the append-only attempt log",
    )
    args = parser.parse_args()
    if args.check and args.refresh_static:
        raise SystemExit("--check and --refresh-static are mutually exclusive")
    texts = output_texts(include_attempts=not (args.check or args.refresh_static))
    if args.check:
        mismatches = []
        for path, expected in texts.items():
            if not path.is_file() or path.read_text() != expected:
                mismatches.append(str(path.relative_to(RESEARCH)))
        if mismatches:
            raise SystemExit("protocol mismatch: " + ", ".join(mismatches))
        print(f"ok: checked {len(texts)} static Phase 3 preparation files")
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, text in texts.items():
        if path.exists() and not args.refresh_static:
            raise SystemExit(f"refusing to overwrite {path.relative_to(RESEARCH)}")
        path.write_text(text)
        print(f"wrote {path.relative_to(RESEARCH)}")


if __name__ == "__main__":
    main()
