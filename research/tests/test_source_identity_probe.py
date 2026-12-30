from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

import pytest
from agentpile import ATIF_VERSION, EXT, Run

from trace_slicing import source_identity_probe as probe
from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
PROBE_FILES = (
    ROOT / "src/trace_slicing/source_identity_probe.py",
    ROOT / "scripts/run_source_identity_probe.py",
)
REPORT = ROOT / "reports/source_identity_probe.json"
FORBIDDEN = re.compile(r"success|outcome", re.IGNORECASE)
FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")


def _run(run_id, tools, *, won=True, truncated=False, unnamed_at=None):
    steps = [{"step_id": 1, "source": "user", "message": "PRIVATE TASK TEXT"}]
    for k, tool in enumerate(tools):
        cid = f"c{k}"
        steps.append({
            "step_id": k + 2, "source": "agent", "message": "",
            "tool_calls": [{"tool_call_id": cid,
                            "function_name": "" if k == unnamed_at else tool,
                            "arguments": {"secret": k}}],
            "observation": {"results": [{"source_call_id": cid, "content": "SECRET OUT"}]},
        })
    ext = {"version": "0", "outcome": {"success": won}, "task": {"id": "t", "text": "x"},
           "dataset": {"events_truncated": truncated, "meta": {"success": won}},
           "labels": [{"name": "success", "value": won}]}
    record = {"schema_version": ATIF_VERSION, "session_id": run_id, "trajectory_id": run_id,
              "agent": {"name": "a", "version": "1", "model_name": "model-x"},
              "steps": steps, "extra": {EXT: ext}}
    return Run(record)


def _tools(rng, family):
    if family == "swe":
        return [rng.choice("abc") for _ in range(rng.randint(30, 40))]
    if family == "mcp":
        return [rng.choice("abcdefgh") for _ in range(rng.randint(8, 14))]
    if family == "general_assistant":
        return [rng.choice("ab") for _ in range(rng.randint(15, 25))]
    return ["a"] * rng.randint(3, 6) + [rng.choice("bc") for _ in range(rng.randint(1, 3))]


def _synthetic(tmp_path, per_family=40, seed=7):
    rng = random.Random(seed)
    rows, streams = [], []
    for family in FAMILIES:
        dataset = f"ds_{family}"
        runs = []
        for i in range(per_family):
            cluster = f"cl-{family}-{i // 2}"
            fold = (i // 2) % 5
            run = _run(f"{family}/{i}", _tools(rng, family), won=bool(i % 2))
            runs.append(run)
            rows.append([f"{dataset}:{run.id}", dataset, family, f"{dataset}:u{i // 2}",
                         "m", cluster, bool(i % 2), "fit", fold, {}])
        streams.append((dataset, runs))
    manifest = {
        "runs": {"columns": ["run_id", "dataset", "family", "unit_id", "model_key",
                             "cluster_id", "success", "partition", "fold", "flags"],
                 "rows": rows},
        "primary_families": list(FAMILIES),
        "intended_primary_features": list(sf.INTENDED_PRIMARY_FEATURES),
        "partitioning": {"folds": 5},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, streams


def test_probe_code_never_names_evaluation_labels():
    for path in PROBE_FILES:
        hits = [line for line in path.read_text().splitlines() if FORBIDDEN.search(line)]
        assert not hits, f"{path.name} references evaluation labels: {hits}"


def test_report_never_names_evaluation_labels():
    if not REPORT.is_file():
        pytest.skip("report not generated")
    assert not FORBIDDEN.search(REPORT.read_text())


def test_assignments_keep_only_allowlisted_columns(tmp_path):
    path, _ = _synthetic(tmp_path)
    assignments, facts = probe.load_assignments(path, expected_sha256=None)
    row = next(iter(assignments.values()))
    assert tuple(vars(row)) == probe.ASSIGNMENT_COLUMNS
    assert facts["folds"] == 5 and len(assignments) == 160
    assert all(isinstance(r.fold, int) for r in assignments.values())


def test_manifest_hash_is_enforced(tmp_path):
    path, _ = _synthetic(tmp_path)
    with pytest.raises(probe.ManifestError):
        probe.load_assignments(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    probe.load_assignments(path, expected_sha256=digest)


def test_grouping_leaks_detect_crossings(tmp_path):
    path, _ = _synthetic(tmp_path)
    assignments, _ = probe.load_assignments(path, expected_sha256=None)
    assert not any(probe.grouping_leaks(assignments.values()).values())
    bad = list(assignments.values())
    bad.append(probe.Assignment("x", "d", bad[0].family, bad[0].unit_id, "cl-new",
                                (bad[0].fold + 1) % 5))
    leaks = probe.grouping_leaks(bad)
    assert leaks["unit_fold_crossings"] == 1 and leaks["cluster_fold_crossings"] == 0


def test_feature_view_blocks_everything_but_structure():
    view = probe.FeatureView(_run("r", ["a", "b"]))
    for name in ("outcome", "task", "agents", "source", "tools", "record", "to_dict"):
        with pytest.raises(probe.ProbeAccessError):
            getattr(view, name)
    assert view.dataset == {"events_truncated": False}
    assert view.labels == []
    with pytest.raises(probe.ProbeAccessError):
        view.x = 1


def test_feature_vector_matches_structural_features_and_flags_incomplete():
    run = _run("r", ["a", "a", "b", "a"])
    vector, reason = probe.feature_vector(run)
    (row,) = sf.extract_features(run, progress_levels=(75,))
    assert reason is None and vector == [row.core[n] for n in probe.FEATURES]
    assert probe.feature_vector(_run("r", ["a"], truncated=True)) == (None, "trace_truncated")
    assert probe.feature_vector(_run("r", ["a", "b"], unnamed_at=0)) == (
        None, "tool_name_missing")


def test_feature_vector_ignores_evaluation_labels():
    tools = ["a", "b", "a", "c"]
    assert probe.feature_vector(_run("r", tools, won=True)) == probe.feature_vector(
        _run("r", tools, won=False))


def _data(tmp_path, **kwargs):
    path, streams = _synthetic(tmp_path, **kwargs)
    assignments, _ = probe.load_assignments(path, expected_sha256=None)
    return probe.collect(streams, assignments)


def test_collect_counts_exclusions_and_unmatched(tmp_path):
    path, streams = _synthetic(tmp_path)
    assignments, _ = probe.load_assignments(path, expected_sha256=None)
    streams[0][1][0] = _run(streams[0][1][0].id, ["a", "b"], truncated=True)
    streams[1][1].append(_run("stray", ["a"]))
    data = probe.collect(streams, assignments)
    assert data.excluded["swe"] == {"trace_truncated": 1}
    assert data.complete["swe"] == 39 and data.not_in_manifest == {"ds_mcp": 1}
    assert not data.manifest_runs_not_streamed


def test_probe_is_deterministic_and_separates_synthetic_families(tmp_path):
    first = probe.run_probe(_data(tmp_path))
    second = probe.run_probe(_data(tmp_path))
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    pooled = first["primary"]["pooled_out_of_fold"]
    assert pooled["balanced_accuracy"] > 0.9
    assert set(pooled["recall_by_family"]) == set(FAMILIES)
    counts = pooled["confusion_matrix"]["counts"]
    assert sum(map(sum, counts)) == 160
    assert first["baselines"]["stratified_chance"]["balanced_accuracy"] == 0.25
    assert first["baselines"]["call_count_only"]["features"] == ["call_count"]
    assert "call_count" not in first["baselines"]["intended_without_call_count"]["features"]
    coef = first["primary"]["standardized_coefficients"]["mean"]
    assert set(coef) == set(FAMILIES) and set(coef["swe"]) == set(probe.FEATURES)
    assert first["interpretation"]["within_family_rank_normalization_sensitivity_mandated"]
    assert first["interpretation"]["stops_transfer_study"] is False


def test_identical_families_score_near_chance():
    rng = random.Random(3)
    X, y, folds = [], [], []
    for i in range(400):
        tools = [rng.choice("abcd") for _ in range(rng.randint(5, 20))]
        vector, _ = probe.feature_vector(_run(str(i), tools))
        X.append(vector)
        y.append(FAMILIES[i % 4])
        folds.append((i // 4) % 5)
    result = probe.grouped_logistic(X, y, folds, probe.FEATURES)
    assert result["pooled_out_of_fold"]["balanced_accuracy"] < 0.40
    assert probe.interpret(0.40)["family_identity_easily_recoverable"] is False
    assert probe.interpret(0.81)["family_identity_easily_recoverable"] is True
