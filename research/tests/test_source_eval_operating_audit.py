from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma
from trace_slicing import source_eval_operating_audit as soea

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


def _synthetic(seed=0, units=60, runs=4):
    """Clusters of two units; partition and fold assigned per cluster."""

    rng = np.random.default_rng(seed)
    rows, table = [], []
    for fam in FAMILIES:
        for u in range(units):
            base = rng.normal(size=3) * 3
            for r in range(runs):
                fail = (r + u) % 3 == 0 if u % 4 else r % 2 == 0
                rid = f"{fam}:u{u}:r{r}"
                rows.append([rid, f"ds_{fam}", fam, f"{fam}:u{u}", f"cl-{fam}-{u // 2}",
                             not fail, PARTS[(u // 2) % 10], (u // 2) % 5, "m", {}])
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
                fold["target_mixed_unit_runs"]["false_alarm_deviation"]}
        out["bootstrap"][fam] = {"transfer": ma.jsonable(
            ftm.cluster_bootstrap(fold["_unit_credits"], cluster_of))}
    return out


@pytest.fixture(scope="module")
def synthetic():
    np.seterr(over="ignore")
    data = _synthetic()
    frozen = _frozen(data)
    return data, frozen, soea.analyze(SPEC, data, frozen, resamples=200)


# -- point rates ------------------------------------------------------------------------


def test_rates_hand_calculation_two_families():
    # family a: unit a1 succ [1, 0] fail [1]; unit a2 succ [0]
    # family b: unit b1 succ [1] fail [0, 0]
    alarm = np.array([1, 0, 1, 0, 1, 0, 0], bool)
    y = np.array([0, 0, 1, 0, 0, 1, 1])
    units = np.array(["a1", "a1", "a1", "a2", "b1", "b1", "b1"], dtype=object)
    clusters = np.array(["ca", "ca", "ca", "ca", "cb", "cb", "cb"], dtype=object)
    fams = np.array(["a"] * 4 + ["b"] * 3, dtype=object)
    r = soea.rates(alarm, y, units, clusters, fams)
    assert r["confusion"] == {"tp": 1, "fp": 2, "tn": 2, "fn": 2}
    assert (r["runs"], r["successes"], r["failures"], r["clusters"]) == (7, 4, 3, 2)
    d = r["deployment_run"]
    assert d["false_alarm_rate"] == pytest.approx(2 / 4)
    assert d["false_alarm_rate_minus_target"] == pytest.approx(0.4)
    assert d["detection_rate"] == pytest.approx(1 / 3)
    assert (d["false_alarm_denominator_runs"], d["detection_denominator_runs"]) == (4, 3)
    w = r["equal_family_unit_run"]
    # FPR: family a = mean(a1 1/2, a2 0) = 1/4; family b = 1; equal family -> 5/8
    assert w["false_alarm_rate"] == pytest.approx(5 / 8)
    assert w["false_alarm_rate_minus_target"] == pytest.approx(5 / 8 - 0.1)
    # TPR: family a = 1; family b = 0 -> 1/2
    assert w["detection_rate"] == pytest.approx(0.5)
    assert w["false_alarm_denominator"] == {"runs": 4, "units": 3, "families": 2}
    assert w["detection_denominator"] == {"runs": 3, "units": 2, "families": 2}


def test_rates_handle_one_class():
    r = soea.rates(np.array([True]), np.array([1]), np.array(["u"], dtype=object),
                   np.array(["c"], dtype=object), np.array(["f"], dtype=object))
    for scheme in soea.SCHEMES:
        assert r[scheme]["false_alarm_rate"] is None
        assert r[scheme]["false_alarm_rate_minus_target"] is None
        assert r[scheme]["detection_rate"] == 1.0


# -- bootstrap --------------------------------------------------------------------------


def _toy(seed=5, families=("a", "b", "c"), clusters=9):
    rng = np.random.default_rng(seed)
    alarm, y, units, cl, fam = [], [], [], [], []
    for f in families:
        for c in range(clusters):
            for u in range(int(rng.integers(1, 4))):
                for _ in range(int(rng.integers(1, 6))):
                    y.append(int(rng.uniform() < 0.5))
                    alarm.append(bool(rng.uniform() < 0.3))
                    units.append(f"{f}{c}u{u}")
                    cl.append(f"{f}{c}")
                    fam.append(f)
    return (np.array(alarm), np.array(y), np.array(units, dtype=object),
            np.array(cl, dtype=object), np.array(fam, dtype=object))


def _expanded_reference(alarm, y, units, cl, fam, resamples, seed):
    """Brute force: draw clusters per family in sorted order, expand, apply run_weights."""

    rng = np.random.default_rng(seed)
    draws = {}
    for f in sorted(set(fam.tolist())):
        names = sorted(set(cl[fam == f].tolist()), key=str)
        draws[f] = (names, rng.integers(0, len(names), size=(resamples, len(names))))
    out = {s: {k: [] for k in ("false_alarm_rate", "detection_rate")} for s in soea.SCHEMES}
    for r in range(resamples):
        idx, cu = [], []
        for f, (names, d) in draws.items():
            for k, ci in enumerate(d[r]):
                rows = np.flatnonzero(cl == names[ci])
                idx += rows.tolist()
                cu += [f"{f}|{k}|{units[i]}" for i in rows]
        idx = np.array(idx)
        rr = soea.rates(alarm[idx], y[idx], np.array(cu, dtype=object), cl[idx], fam[idx])
        for s in soea.SCHEMES:
            for k in out[s]:
                out[s][k].append(rr[s][k])
    return out


def test_bootstrap_matches_brute_force_expanded_resamples():
    alarm, y, units, cl, fam = _toy()
    b = soea.bootstrap_source_eval(alarm, y, units, cl, fam, resamples=60, seed=11)
    ref = _expanded_reference(alarm, y, units, cl, fam, 60, 11)
    point = soea.rates(alarm, y, units, cl, fam)
    for s in soea.SCHEMES:
        for k in ("false_alarm_rate", "detection_rate"):
            v = np.array(ref[s][k], float)
            want = [np.quantile(v, 0.025), np.quantile(v, 0.975)]
            assert b[s][k]["ci95"] == pytest.approx(want, abs=1e-12)
            assert b[s][k]["point"] == pytest.approx(point[s][k], abs=1e-12)
        assert b[s]["false_alarm_rate_minus_target"]["ci95"] == pytest.approx(
            [v - 0.1 for v in b[s]["false_alarm_rate"]["ci95"]], abs=1e-12)
    assert b["families"]["a"]["clusters"] == 9
    assert b["resamples_missing_a_family"] == {"false_alarm_rate": 0, "detection_rate": 0}


def test_bootstrap_is_deterministic_seeded_and_pinned():
    alarm, y, units, cl, fam = _toy()
    a = soea.bootstrap_source_eval(alarm, y, units, cl, fam, resamples=200)
    assert a == soea.bootstrap_source_eval(alarm, y, units, cl, fam, resamples=200)
    assert a["seed"] == 31415 and soea.SEED == 31415 and soea.RESAMPLES == 2000
    b = soea.bootstrap_source_eval(alarm, y, units, cl, fam, resamples=200, seed=1)
    assert a["deployment_run"]["false_alarm_rate"]["ci95"] != \
        b["deployment_run"]["false_alarm_rate"]["ci95"]
    assert a["status"] == "post-result descriptive"


def test_bootstrap_draws_are_independent_across_families():
    # Two families with identical data: a per-family fresh generator would give
    # identical intervals; one generator drawing families in turn does not.
    alarm, y, units, cl, _ = _toy(families=("a",))
    two = lambda x, pre: np.concatenate([x, np.array([pre + str(v) for v in x], dtype=object)])  # noqa: E731
    fam = np.array(["a"] * len(y) + ["b"] * len(y), dtype=object)
    b = soea.bootstrap_source_eval(np.concatenate([alarm, alarm]), np.concatenate([y, y]),
                                   two(units, "b"), two(cl, "b"), fam, resamples=200)
    fa = b["by_family"]["a"]["equal_family_unit_run"]["false_alarm_rate"]
    fb = b["by_family"]["b"]["equal_family_unit_run"]["false_alarm_rate"]
    assert fa["point"] == fb["point"] and fa["ci95"] != fb["ci95"]


def test_bootstrap_rejects_cluster_spanning_families_and_unit_spanning_clusters():
    alarm, y, units, cl, fam = _toy()
    bad = fam.copy()
    bad[np.flatnonzero(cl == cl[0])[0]] = "z"
    with pytest.raises(ValueError, match="spans families"):
        soea.bootstrap_source_eval(alarm, y, units, cl, bad, resamples=5)
    multi = next(u for u in units if (units == u).sum() > 1)
    bad_cl = cl.copy()
    bad_cl[np.flatnonzero(units == multi)[0]] = cl[0] + "x"
    with pytest.raises(ValueError, match="spans clusters"):
        soea.bootstrap_source_eval(alarm, y, units, bad_cl, fam, resamples=5)


# -- verification and derivation ---------------------------------------------------------


def test_analysis_reproduces_and_compares_three_sets(synthetic):
    data, frozen, audit = synthetic
    assert set(audit["per_fold"]) == set(FAMILIES)
    assert all(v["mismatches"] == 0 for v in audit["verification"].values())
    for t, v in audit["per_fold"].items():
        f = frozen["by_progress"]["75"]["transfer"][t]
        assert v["status"] == "post-result descriptive" and v["threshold"] == f["threshold"]
        assert v["source_eval"]["runs"] == f["source_rows"]["source_eval"] > 0
        assert v["source_calibration"]["runs"] == f["source_rows"]["calibration"]
        assert v["target"]["families"] == [t]
        assert t not in v["source_eval"]["families"]
        for s in soea.SETS:
            c = v[s]["confusion"]
            assert sum(c.values()) == v[s]["runs"]
            assert c["fp"] + c["tn"] == v[s]["successes"]
        cal = v["source_calibration"]
        assert cal["deployment_run"]["false_alarm_rate"] == \
            f["source_calibration"]["false_alarm_rate"]
        assert v["target"]["deployment_run"]["false_alarm_rate"] == \
            f["target_all_runs"]["false_alarm_rate"]
        achieved = v["achieved_weighted_calibration_false_alarm_rate"]
        assert achieved == cal["equal_family_unit_run"]["false_alarm_rate"] <= 0.1 + 1e-12
        # source eval rates equal run_weights applied directly to the fold's own alarms
        fold = ftm.outer_fold(data, 75, t, SPEC)
        m = soea.masks(data, t)["source_eval"] & (data.y == 0)
        alarm = soea.fold_risk(fold)[m] >= f["threshold"]
        w = ftm.run_weights(data.unit[m], data.family[m])
        assert v["source_eval"]["equal_family_unit_run"]["false_alarm_rate"] == pytest.approx(
            float(np.sum(w * alarm) / np.sum(w)), abs=1e-12)
        d = v["differences"]["equal_family_unit_run"]
        assert d["target_minus_source_eval_false_alarm_rate"] == pytest.approx(
            v["target"]["equal_family_unit_run"]["false_alarm_rate"]
            - v["source_eval"]["equal_family_unit_run"]["false_alarm_rate"])
        boot = v["source_eval_bootstrap"]
        assert set(boot["families"]) == set(v["source_eval"]["families"])
        for scheme in soea.SCHEMES:
            assert boot[scheme]["false_alarm_rate"]["point"] == pytest.approx(
                v["source_eval"][scheme]["false_alarm_rate"], abs=1e-12)


@pytest.mark.parametrize("path, delta", [
    (("threshold",), 1e-7),
    (("source_rows", "source_eval"), 1),
    (("source_eval_ranking", "family_mean"), 1e-6),
    (("source_calibration", "false_alarm_rate"), 1e-6),
    (("coefficients", "f1"), 1e-6),
])
def test_any_fold_mismatch_stops_before_derivation(synthetic, monkeypatch, path, delta):
    data, frozen, _ = synthetic
    bad = json.loads(json.dumps(frozen))
    node = bad["by_progress"]["75"]["transfer"]["swe"]  # last fold: earlier ones pass
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] += delta

    def forbidden(*_a, **_k):
        raise AssertionError("derived before every fold was verified")

    monkeypatch.setattr(soea, "derive_fold", forbidden)
    with pytest.raises(soea.ReproductionError):
        soea.analyze(SPEC, data, bad, resamples=5)


def test_mask_check_detects_wrong_partition(synthetic):
    data, frozen, _ = synthetic
    fold = ftm.outer_fold(data, 75, "mcp", SPEC)
    soea.verify_masks(frozen, "mcp", fold, data)
    moved = data.subset(np.ones(len(data), bool))
    i = np.flatnonzero((moved.partition == "source_eval") & (moved.family == "swe"))[0]
    moved.partition[i] = "calibration"
    with pytest.raises(soea.ReproductionError):
        soea.verify_masks(frozen, "mcp", fold, moved)


def test_cross_check_prior_detects_differences(synthetic):
    _, _, audit = synthetic
    prior = {"per_family": {}}
    for t, v in audit["per_fold"].items():
        sc, tg = v["source_calibration"], v["target"]
        prior["per_family"][t] = {
            "threshold": v["threshold"],
            "source_calibration": {
                "confusion": copy.deepcopy(sc["confusion"]),
                "weighted_false_alarm_rate": sc["equal_family_unit_run"]["false_alarm_rate"],
                "weighted_detection_rate": sc["equal_family_unit_run"]["detection_rate"]},
            "target_all_runs": {
                "confusion": copy.deepcopy(tg["confusion"]),
                "weighted_false_alarm_rate": tg["equal_family_unit_run"]["false_alarm_rate"],
                "weighted_detection_rate": tg["equal_family_unit_run"]["detection_rate"]}}
    assert soea.cross_check_prior(prior, audit["per_fold"]) == []
    prior["per_family"]["mcp"]["target_all_runs"]["confusion"]["fp"] += 1
    assert soea.cross_check_prior(prior, audit["per_fold"])


def test_report_labels_and_reading(synthetic):
    _, _, audit = synthetic
    full = {**audit, "frozen_result_branch": "no_signal", "inputs": {"results_sha256": "x"},
            "method": list(soea.METHOD)}
    full["reading_text"] = soea.reading_text(full)
    text = soea.markdown(full)
    assert text.startswith("# Source-evaluation operating-rate audit (post-result descriptive)")
    assert "post-result descriptive" in full["reading_text"]
    for heading in ("Denominators and confusion counts", "False-alarm rate",
                    "Detection rate", "Source-evaluation bootstrap", "Per source family"):
        assert heading in text
    assert "| Computer use | Source evaluation |" in text
    assert audit["descriptive_reading"]["status"] == "post-result descriptive"
    json.dumps(full, allow_nan=False)


# -- script and outputs -------------------------------------------------------------------


def _script():
    path = ROOT / "scripts/run_source_eval_operating_audit.py"
    spec = importlib.util.spec_from_file_location("run_source_eval_operating_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_refuses_before_any_work_when_an_output_exists(tmp_path, monkeypatch):
    script = _script()
    (tmp_path / "reports").mkdir()
    (tmp_path / soea.AUDIT_MD_PATH).write_text("existing")

    def forbidden(*_a, **_k):
        raise AssertionError("work started despite existing output")

    monkeypatch.setattr(script, "load_frozen", forbidden)
    monkeypatch.setattr(soea, "analyze", forbidden)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        script.main([], root=tmp_path)
    assert (tmp_path / soea.AUDIT_MD_PATH).read_text() == "existing"


def test_frozen_inputs_are_pinned(tmp_path):
    script = _script()
    (tmp_path / "reports").mkdir()
    (tmp_path / soea.RESULTS_PATH).write_text("{}")
    with pytest.raises(ftm.FrozenInputError, match="sha256"):
        script.load_frozen(tmp_path)
    frozen, prior = script.load_frozen(ROOT)
    assert frozen["result_branch"]["branch"] == "no_signal"
    assert ftm.sha256_file(ROOT / soea.PRIOR_AUDIT_PATH) == soea.PRIOR_AUDIT_SHA256


def test_outputs_are_only_the_two_new_reports():
    assert soea.OUTPUT_PATHS == ("reports/source_eval_operating_audit.json",
                                 "reports/source_eval_operating_audit.md")
    frozen = {soea.RESULTS_PATH, soea.PRIOR_AUDIT_PATH, ma.AUDIT_MD_PATH, *ma.OUTPUT_PATHS,
              "reports/failure_transfer_execution_attempts.json",
              "reports/failure_transfer_plan.json", ftm.PREREG_PATH, ftm.CLARIFICATIONS_PATH}
    assert not frozen & set(soea.OUTPUT_PATHS)


REAL = ROOT / soea.AUDIT_JSON_PATH


@pytest.mark.skipif(not REAL.exists(), reason="source-eval operating audit not generated")
def test_real_report_is_consistent_with_frozen_results():
    audit = json.loads(REAL.read_text())
    frozen = json.loads((ROOT / soea.RESULTS_PATH).read_text())
    assert ftm.sha256_file(ROOT / soea.RESULTS_PATH) == soea.RESULTS_SHA256
    assert audit["status"] == "post-result descriptive"
    assert audit["frozen_result_branch"] == "no_signal"
    assert audit["bootstrap"] == {"resamples": 2000, "seed": 31415, "unit": "task cluster",
                                  "within": "source family", "set": "source_eval"}
    assert audit["prior_audit_cross_check"] == {"mismatches": 0}
    for t, v in audit["per_fold"].items():
        f = frozen["by_progress"]["75"]["transfer"][t]
        assert v["threshold"] == f["threshold"]
        assert v["source_eval"]["runs"] == f["source_rows"]["source_eval"]
        assert v["source_calibration"]["runs"] == f["source_rows"]["calibration"]
        assert v["source_calibration"]["deployment_run"]["false_alarm_rate"] == pytest.approx(
            f["source_calibration"]["false_alarm_rate"], rel=1e-9, abs=1e-12)
        assert v["target"]["deployment_run"]["false_alarm_rate"] == pytest.approx(
            f["target_all_runs"]["false_alarm_rate"], rel=1e-9, abs=1e-12)
        assert v["achieved_weighted_calibration_false_alarm_rate"] <= 0.1 + 1e-12
        b = v["source_eval_bootstrap"]
        assert b["resamples"] == 2000 and b["seed"] == 31415
        for scheme in soea.SCHEMES:
            lo, hi = b[scheme]["false_alarm_rate"]["ci95"]
            assert lo <= b[scheme]["false_alarm_rate"]["point"] <= hi
    text = (ROOT / soea.AUDIT_MD_PATH).read_text()
    assert "post-result descriptive" in text
