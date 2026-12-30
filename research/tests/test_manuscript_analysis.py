from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("call_count", "f1", "f2")
FAMILIES = ("computer_use", "general_assistant", "mcp", "swe")
PARTS = ("fit",) * 7 + ("calibration",) * 2 + ("source_eval",)
SPEC = {
    "primary_progress": 75,
    "models": {"primary_pairwise_linear": {"C_grid": [0.01, 0.1, 1.0, 10.0],
                                           "max_iter": 2000}},
    "primary_families": [{"id": f} for f in FAMILIES],
}
FORBIDDEN = ("text", "message", "tool", "argument", "output", "content", "prompt", "name")


def _flags(fam, u):
    if fam == "computer_use":
        return {"harness_bug": u % 3 == 0, "status_only": u % 7 == 0,
                "step_counter_gap": u % 5 == 0}
    if fam == "mcp":
        return {"mcp_service": ("notion", "postgres", "github")[u % 3]}
    if fam == "swe":
        return {"swe_source": ("ds1", "ds2")[u % 2]}
    return {"events_truncated": False}


def _synthetic(seed=0, units=30, runs=4):
    rng = np.random.default_rng(seed)
    rows, table = [], []
    for fam in FAMILIES:
        for u in range(units):
            base = rng.normal(size=3) * 3
            for r in range(runs):
                fail = (r + u) % 3 == 0 if u % 4 else r % 2 == 0
                rid = f"{fam}:u{u}:r{r}"
                model = "gelato-30b" if u % 2 else "other"
                rows.append([rid, f"ds_{fam}", fam, f"{fam}:u{u}", f"cl-{fam}-{u // 2}",
                             not fail, PARTS[(u // 2) % 10], (u // 2) % 5, model,
                             _flags(fam, u)])
                for p in ftm.PROGRESS_LEVELS:
                    x = base + rng.normal(size=3) * 0.8 + (0.8 if fail else 0.0) * np.array(
                        [1.0, 0.5, 0.0])
                    table.append({"run_id": rid, "progress": p,
                                  **{f: float(v) for f, v in zip(FEATURES, x)}})
    return ftm.build_data(rows, table, FEATURES)


def _frozen(data):
    """A results document in the frozen layout, produced by the frozen code."""

    cluster_of = dict(zip(data.unit, data.cluster))
    out = {"by_progress": {"75": {"transfer": {}}}, "primary_metrics": {}, "bootstrap": {}}
    for fam in FAMILIES:
        fold = ftm.outer_fold(data, 75, fam, SPEC)
        out["by_progress"]["75"]["transfer"][fam] = ma.jsonable(
            {k: v for k, v in fold.items() if not k.startswith("_")})
        out["primary_metrics"][fam] = {
            "transfer": fold["target_ranking"]["within_unit_auroc"],
            "fpr_deviation": fold["target_all_runs"]["false_alarm_deviation"],
            "fpr_deviation_mixed_unit_runs":
                fold["target_mixed_unit_runs"]["false_alarm_deviation"],
            "call_count": None, "within": None}
        out["bootstrap"][fam] = {"transfer": ma.jsonable(
            ftm.cluster_bootstrap(fold["_unit_credits"], cluster_of))}
    return out


@pytest.fixture(scope="module")
def synthetic():
    np.seterr(over="ignore")
    data = _synthetic()
    return data, _frozen(data)


# -- hand calculation ------------------------------------------------------------------


def test_operating_summary_hand_calculation():
    # unit A: 3 successes (1 alarm), 1 failure (alarm); unit B: 1 success (alarm),
    # 2 failures (0 alarms); unit C: failures only, 1 of 1 alarmed.
    alarm = np.array([1, 0, 0, 1, 1, 0, 0, 1], bool)
    y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    units = np.array(["A", "A", "A", "A", "B", "B", "B", "C"], dtype=object)
    fams = np.array(["f"] * 8, dtype=object)
    s = ma.operating_summary(alarm, y, units, fams)
    assert s["confusion"] == {"tp": 2, "fp": 2, "tn": 2, "fn": 2}
    assert s["false_alarm_rate"] == pytest.approx(2 / 4)
    assert s["detection_rate"] == pytest.approx(2 / 4)
    assert s["false_alarm_rate_minus_target"] == pytest.approx(0.4)
    # equal unit among successes: A 1/3, B 1/1 -> (1/3 + 1) / 2
    assert s["weighted_false_alarm_rate"] == pytest.approx((1 / 3 + 1) / 2)
    assert s["weighted_false_alarm_rate_minus_target"] == pytest.approx((1 / 3 + 1) / 2 - 0.1)
    # equal unit among failures: A 1/1, B 0/2, C 1/1 -> 2/3
    assert s["weighted_detection_rate"] == pytest.approx(2 / 3)
    assert s["weighted_units"] == {"successes": 2, "failures": 3}


def test_weighted_rate_equal_family_scheme_matches_threshold_weights():
    alarm = np.array([1, 0, 0, 1, 0], bool)
    units = np.array(["a1", "a1", "a2", "b1", "b1"], dtype=object)
    fams = np.array(["a", "a", "a", "b", "b"], dtype=object)
    # family a: (1/2 + 0)/2 = 0.25; family b: 1/2; equal family -> 0.375
    assert ma.weighted_rate(alarm, units, fams) == pytest.approx(0.375)
    risk = np.where(alarm, 0.9, 0.1)
    t = ftm.select_threshold(risk, ftm.run_weights(units, fams), max_fpr=0.375)
    assert t == pytest.approx(0.9)
    assert ma.weighted_rate(np.array([], bool), units[:0], fams[:0]) is None


def test_confusion_and_rates_handle_one_class():
    s = ma.operating_summary(np.array([True, False]), np.array([1, 1]),
                             np.array(["u", "u"], dtype=object), np.array(["f", "f"],
                                                                         dtype=object))
    assert s["false_alarm_rate"] is None and s["weighted_false_alarm_rate"] is None
    assert s["detection_rate"] == 0.5


# -- bootstrap and cluster grouping ----------------------------------------------------


def _toy(seed=3, clusters=12):
    rng = np.random.default_rng(seed)
    alarm, y, units, cl = [], [], [], []
    for c in range(clusters):
        for u in range(rng.integers(1, 4)):
            for _ in range(rng.integers(1, 6)):
                y.append(int(rng.uniform() < 0.5))
                alarm.append(bool(rng.uniform() < 0.3))
                units.append(f"c{c}u{u}")
                cl.append(f"c{c}")
    return (np.array(alarm), np.array(y), np.array(units, dtype=object),
            np.array(cl, dtype=object))


def test_bootstrap_is_deterministic_and_seeded():
    alarm, y, units, cl = _toy()
    a = ma.bootstrap_operating(alarm, y, units, cl, resamples=300)
    assert a == ma.bootstrap_operating(alarm, y, units, cl, resamples=300)
    assert a["seed"] == 31415 and ma.SEED == 31415 and ma.RESAMPLES == 2000
    b = ma.bootstrap_operating(alarm, y, units, cl, resamples=300, seed=1)
    assert a["false_alarm_rate"]["ci95"] != b["false_alarm_rate"]["ci95"]
    point = ma.operating_summary(alarm, y, units, np.array(["f"] * len(y), dtype=object))
    for name in ma.BOOTSTRAP_STATS:
        assert a[name]["point"] == pytest.approx(point[name])
        lo, hi = a[name]["ci95"]
        assert lo <= hi
    assert a["false_alarm_rate_minus_target"]["ci95"] == pytest.approx(
        [v - 0.1 for v in a["false_alarm_rate"]["ci95"]])


def test_resample_recomputes_weights_over_drawn_cluster_copies():
    alarm, y, units, cl = _toy()
    table = ma.cluster_table(alarm, y, units, cl)
    rng = np.random.default_rng(7)
    draws = rng.integers(0, len(table["clusters"]), size=(25, len(table["clusters"])))
    stats = ma.resample_stats(table, draws)
    for r, draw in enumerate(draws):
        idx, copy_units = [], []
        for k, ci in enumerate(draw):  # expand: each drawn copy is its own unit
            rows = np.flatnonzero(cl == table["clusters"][ci])
            idx += rows.tolist()
            copy_units += [f"{k}|{units[i]}" for i in rows]
        idx = np.array(idx)
        cu = np.array(copy_units, dtype=object)
        fam = np.array(["f"] * len(idx), dtype=object)
        s = ma.operating_summary(alarm[idx], y[idx], cu, fam)
        for name in ma.BOOTSTRAP_STATS:
            assert stats[name][r] == pytest.approx(s[name], abs=1e-12)


def test_cluster_grouping_keeps_units_whole_and_rejects_spanning_units():
    alarm, y, units, cl = _toy()
    table = ma.cluster_table(alarm, y, units, cl)
    assert table["clusters"] == sorted(set(cl.tolist()), key=str)
    assert table["neg"].sum() == (y == 0).sum() and table["tp"].sum() == (alarm & (y == 1)).sum()
    assert table["neg_units"].sum() == len(set(units[y == 0].tolist()))
    bad = cl.copy()
    multi = next(u for u in units if (units == u).sum() > 1)
    bad[np.flatnonzero(units == multi)[0]] = "elsewhere"  # unit now spans two clusters
    with pytest.raises(ValueError, match="spans clusters"):
        ma.cluster_table(alarm, y, units, bad)
    # one cluster only: every resample is the original sample, so the CI collapses
    one = np.array(["c"] * len(y), dtype=object)
    b = ma.bootstrap_operating(alarm, y, units, one, resamples=50)
    assert b["clusters"] == 1
    assert b["false_alarm_rate"]["ci95"] == [b["false_alarm_rate"]["point"]] * 2


# -- exact reproduction ------------------------------------------------------------------


def test_analysis_reproduces_frozen_folds_and_records(synthetic):
    data, frozen = synthetic
    records, audit = ma.analyze(SPEC, data, frozen, resamples=200)
    assert len(records) == len(data)
    assert all(v["mismatches"] == 0 and v["records_reproduce_aggregates"]
               for v in audit["verification"].values())
    for fam in FAMILIES:
        f = frozen["by_progress"]["75"]["transfer"][fam]
        rows = [r for r in records if r["family"] == fam]
        c = audit["per_family"][fam]["target_all_runs"]["confusion"]
        assert c["fp"] / (c["fp"] + c["tn"]) == f["target_all_runs"]["false_alarm_rate"]
        assert c["tp"] + c["fn"] == f["target_all_runs"]["failures"]
        assert {r["threshold"] for r in rows} == {f["threshold"]}
        assert all(r["alarm"] == (r["calibrated_risk"] >= f["threshold"]) for r in rows)
        src = audit["per_family"][fam]["source_calibration"]
        assert src["false_alarm_rate"] == pytest.approx(
            f["source_calibration"]["false_alarm_rate"], abs=0)
        assert src["weighted_false_alarm_rate"] <= 0.1 + 1e-12
        assert fam not in src["source_families"]
    text = ma.markdown({**audit, "frozen_result_branch": "no_signal",
                        "inputs": {"results_sha256": "x"},
                        "predictions": {"sha256": "y", "logical_sha256": "z",
                                        "rows": len(records)},
                        "interpretation_text": ma.interpretation_text(audit),
                        "method": list(ma.METHOD)})
    assert "Exact confusion counts" in text and "| Computer use |" in text


@pytest.mark.parametrize("path, delta", [
    (("coefficients", "f1"), 1e-6),
    (("threshold",), 1e-7),
    (("calibration", "slope"), 1e-6),
    (("target_all_runs", "false_alarm_rate"), 1e-6),
    (("source_eval_ranking", "family_mean"), 1e-6),
])
def test_analysis_refuses_any_mismatch(synthetic, path, delta):
    data, frozen = synthetic
    bad = json.loads(json.dumps(frozen))
    node = bad["by_progress"]["75"]["transfer"]["mcp"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] += delta
    with pytest.raises(ma.ReproductionError):
        ma.analyze(SPEC, data, bad, resamples=10)


def test_analysis_refuses_changed_C_and_bootstrap(synthetic):
    data, frozen = synthetic
    bad = json.loads(json.dumps(frozen))
    bad["by_progress"]["75"]["transfer"]["swe"]["C"] = 123.0
    with pytest.raises(ma.ReproductionError, match="C"):
        ma.analyze(SPEC, data, bad, resamples=10)
    bad = json.loads(json.dumps(frozen))
    bad["bootstrap"]["swe"]["transfer"]["ci95"][0] += 1e-6
    with pytest.raises(ma.ReproductionError, match="bootstrap"):
        ma.analyze(SPEC, data, bad, resamples=10)


def test_records_check_detects_altered_alarm(synthetic):
    data, frozen = synthetic
    fold = ftm.outer_fold(data, 75, "mcp", SPEC)
    rows = ma.target_records(data, "mcp", fold, ma.sensitivity_memberships(data))
    ma.verify_records(frozen["by_progress"]["75"]["transfer"]["mcp"], rows)
    rows[0] = {**rows[0], "calibrated_risk": 1.0 if not rows[0]["alarm"] else 0.0,
               "alarm": not rows[0]["alarm"]}
    with pytest.raises(ma.ReproductionError):
        ma.verify_records(frozen["by_progress"]["75"]["transfer"]["mcp"], rows)


def test_compare_tolerance_and_types():
    assert ma.compare({"a": [1.0, 2]}, {"a": [1.0 + 1e-13, 2]}) == []
    assert ma.compare({"a": 1.0}, {"a": 1.0 + 1e-6})
    assert ma.compare({"a": 1}, {"a": 2})
    assert ma.compare({"a": True}, {"a": 1})
    assert ma.compare({"a": None}, {"a": 0.0})
    assert ma.compare({"a": 1}, {"b": 1})


# -- schema and privacy -------------------------------------------------------------------


def test_prediction_schema_and_privacy(synthetic, tmp_path):
    data, frozen = synthetic
    records, _ = ma.analyze(SPEC, data, frozen, resamples=10)
    assert all(not any(w in c for w in FORBIDDEN) for c in ma.COLUMNS)
    assert set(ma.COLUMNS) == {
        "run_id", "family", "unit_id", "cluster_id", "label", "raw_score", "calibrated_risk",
        "threshold", "alarm", "mixed_unit", "swe_source",
        *(f"keep_{n}" for n in ftm.SENSITIVITIES)}
    path = tmp_path / "p.parquet"
    ma.write_new(path, ma.parquet_bytes(records))
    back = ma.read_predictions(path)
    assert ma.logical_sha256(back) == ma.logical_sha256(records)
    assert ma.parquet_bytes(records) == path.read_bytes()  # deterministic bytes
    by = {r["run_id"]: r for r in back}
    cu = by["computer_use:u3:r0"]
    assert cu["keep_computer_use_exclude_harness_bug"] is False  # u3 has harness_bug
    assert cu["keep_computer_use_gelato_30b_only"] is True
    assert cu["keep_mcp_notion_postgres_only"] is None and cu["swe_source"] is None
    assert by["mcp:u2:r0"]["keep_mcp_notion_postgres_only"] is False  # github
    assert by["swe:u1:r0"]["swe_source"] == "ds2"
    assert {r["label"] for r in back} == {0, 1}
    with pytest.raises(ValueError):
        ma.parquet_bytes([{**records[0], "tool_names": "x"}])
    with pytest.raises(ValueError):
        ma.logical_sha256([{k: v for k, v in records[0].items() if k != "alarm"}])


REAL = ROOT / ma.PREDICTIONS_PATH


@pytest.mark.skipif(not REAL.exists(), reason="manuscript analysis outputs not generated")
def test_real_outputs_hashes_schema_and_frozen_aggregates():
    data = REAL.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert (ROOT / ma.PREDICTIONS_SHA_PATH).read_text().split()[0] == digest
    manifest = json.loads((ROOT / ma.PREDICTIONS_MANIFEST_PATH).read_text())
    audit = json.loads((ROOT / ma.AUDIT_JSON_PATH).read_text())
    assert manifest["predictions"]["sha256"] == digest == audit["predictions"]["sha256"]
    rows = ma.read_predictions(REAL)
    assert ma.logical_sha256(rows) == manifest["predictions"]["logical_sha256"]
    assert ftm.sha256_file(ROOT / ma.RESULTS_PATH) == ma.RESULTS_SHA256
    frozen = json.loads((ROOT / ma.RESULTS_PATH).read_text())
    by_fam: dict[str, list] = {}
    for r in rows:
        by_fam.setdefault(r["family"], []).append(r)
    assert set(by_fam) == set(FAMILIES)
    for fam, rs in by_fam.items():
        ma.verify_records(frozen["by_progress"]["75"]["transfer"][fam], rs)
        c = audit["per_family"][fam]["target_all_runs"]["confusion"]
        assert c == ma.confusion(np.array([r["alarm"] for r in rs]),
                                 np.array([r["label"] for r in rs]))
    for r in rows[:: max(1, len(rows) // 2000)]:
        for c in ("unit_id", "cluster_id", "run_id"):
            assert len(r[c]) < 400 and "\n" not in r[c]


# -- no overwrite ---------------------------------------------------------------------------


def _script():
    path = ROOT / "scripts/run_manuscript_analysis.py"
    spec = importlib.util.spec_from_file_location("run_manuscript_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_write_new_never_overwrites(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("frozen")
    with pytest.raises(FileExistsError):
        ma.write_new(path, b"new")
    assert path.read_text() == "frozen"


def test_script_refuses_before_any_work_when_an_output_exists(tmp_path, monkeypatch):
    script = _script()
    (tmp_path / "reports").mkdir()
    (tmp_path / ma.AUDIT_MD_PATH).write_text("existing")

    def forbidden(*_a, **_k):
        raise AssertionError("work started despite existing output")

    monkeypatch.setattr(script, "load_frozen", forbidden)
    monkeypatch.setattr(ma, "analyze", forbidden)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        script.main([], root=tmp_path)
    assert (tmp_path / ma.AUDIT_MD_PATH).read_text() == "existing"
    assert ma.existing_outputs(tmp_path) == [ma.AUDIT_MD_PATH]


def test_frozen_results_hash_is_pinned(tmp_path):
    script = _script()
    (tmp_path / "reports").mkdir()
    (tmp_path / ma.RESULTS_PATH).write_text("{}")
    with pytest.raises(ftm.FrozenInputError, match="sha256"):
        script.load_frozen(tmp_path)
    assert script.load_frozen(ROOT)["result_branch"]["branch"] == "no_signal"


def test_no_frozen_artifact_is_an_output():
    frozen = {ma.RESULTS_PATH, "reports/failure_transfer_execution_attempts.json",
              "reports/failure_transfer_plan.json", ftm.PREREG_PATH, ftm.CLARIFICATIONS_PATH}
    assert not frozen & set(ma.OUTPUT_PATHS)
    assert all(p.startswith("reports/") for p in ma.OUTPUT_PATHS)
    assert sys.modules["trace_slicing.manuscript_analysis"] is ma
