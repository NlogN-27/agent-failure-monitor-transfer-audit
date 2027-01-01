from __future__ import annotations

import importlib.util
from pathlib import Path


def load_summary():
    root = Path(__file__).resolve().parents[1]
    path = root / "scripts" / "summarize_phase3_results.py"
    spec = importlib.util.spec_from_file_location("summarize_phase3_results", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_phase3_summary_matches_completed_studies() -> None:
    module = load_summary()
    report = module.build()
    assert report["original_result_changed"] is False
    assert report["phase3f_excluded"] is True
    assert all(report["3B"][family]["alerts"] == 0 for family in module.FAMILIES)
    assert all(report["3E"][family]["difference"] < 0 for family in module.FAMILIES)
    assert report["3C"]["general_assistant"]["observed"] < report["3C"][
        "general_assistant"
    ]["matched_control_mean"]


def test_phase3_summary_outputs_are_deterministic() -> None:
    module = load_summary()
    for path, expected in module.texts(module.build()).items():
        assert path.read_text() == expected
