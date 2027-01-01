from __future__ import annotations

import importlib.util
from pathlib import Path


def load_runner():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "run_phase1_revision_audit.py"
    spec = importlib.util.spec_from_file_location("run_phase1_revision_audit", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_phase1_report_reconciles_populations_and_operating_counts() -> None:
    runner = load_runner()
    report = runner.build_report()
    assert report["population_flow"]["totals"] == {
        "accepted": 105576,
        "complete": 105255,
        "mixed_runs": 26873,
        "mixed_units": 4035,
        "other_runs": 78382,
    }
    for family in runner.FAMILIES:
        all_counts = report["operating"][family]["all"]
        mixed_counts = report["operating"][family]["mixed"]
        other_counts = report["operating"][family]["other"]
        for key in ("tp", "fp", "tn", "fn"):
            assert all_counts[key] == mixed_counts[key] + other_counts[key]


def test_phase1_recalibration_and_comparator_checks() -> None:
    runner = load_runner()
    report = runner.build_report()
    assert report["recalibration"]["crosstab"] == {
        "fallback": {"low": 12, "high": 4, "not_extreme": 0},
        "no_fallback": {"low": 2, "high": 4, "not_extreme": 2},
    }
    assert report["comparators"]["swe"]["pooled_linear"]["wu_auroc"] > report[
        "comparators"
    ]["swe"]["transfer"]["wu_auroc"]
    assert report["comparators"]["computer_use"]["canonical_path"][
        "mixed_units_eligible"
    ] == 49


def test_phase1_outputs_match_checked_in_files() -> None:
    runner = load_runner()
    report = runner.build_report()
    for path, expected in runner.output_texts(report).items():
        assert path.read_text() == expected
