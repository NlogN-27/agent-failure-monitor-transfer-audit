from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import manuscript_analysis as ma
from trace_slicing import phase3_worst_source_threshold as p3d

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("call_count", "f1", "f2")
FAMILIES = ("computer_use", "general_assistant", "mcp", "swe")
PARTS = ("fit",) * 6 + ("calibration",) * 3 + ("source_eval",)
SPEC = {
    "primary_progress": 75,
    "models": {"primary_pairwise_linear": {"C_grid": [0.1, 1.0], "max_iter": 2000}},
    "primary_families": [{"id": f} for f in FAMILIES],
}


def _synthetic(seed=0, units=80, runs=4):
    rng = np.random.default_rng(seed)
    rows, table = [], []
    for k, fam in enumerate(FAMILIES):
        shift = 0.6 * k  # families differ so a worst family exists
        for u in range(units):
            base = rng.normal(size=3) * 2 + shift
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
    return data, frozen, p3d.analyze(SPEC, data, frozen, resamples=200)


# -- selection --------------------------------------------------------------------------


def test_weights_equal_unit_then_run():
    w = p3d.within_family_weights(np.array(["a", "a", "b"], dtype=object), "primary")
    assert w == pytest.approx([0.25, 0.25, 0.5])
    w = p3d.within_family_weights(np.array(["a", "a", "b"], dtype=object), "secondary")
    assert w == pytest.approx([1 / 3] * 3)


def test_candidates_match_frozen_set():
    risk = np.array([0.3, 0.1, 0.3, 0.9])
    c = p3d.candidates(risk)
    assert list(c[:-1]) == [0.1, 0.3, 0.9]
    assert c[-1] == math.nextafter(0.9, math.inf)


def test_hand_selection_worst_family_binds():
    # family a: 10 single-run units with risks 0.91..1.00 -> own threshold 1.00 (1/10)
    # family b: 40 single-run units with risks k/50, k=1..40 -> own 0.74 (4/40)
    ra = np.round(np.arange(91, 101) / 100, 2)
    rb = np.round(np.arange(1, 41) / 50, 2)
    risk = np.concatenate([ra, rb])
    units = np.array([f"a{i}" for i in range(10)] + [f"b{i}" for i in range(40)], dtype=object)
    fams = np.array(["a"] * 10 + ["b"] * 40, dtype=object)
    s = p3d.select_worst_source(risk, units, fams, "primary")
    assert s["threshold"] == 1.0
    assert s["per_family"]["a"]["own_smallest_threshold"] == 1.0
    assert s["per_family"]["b"]["own_smallest_threshold"] == 0.74
    assert s["binding_families"] == ["a"]
    assert s["per_family"]["a"]["achieved_false_alarm_rate"] == pytest.approx(0.1)
    assert s["per_family"]["b"]["achieved_false_alarm_rate"] == 0.0
    # frozen equal-family pooled rule is lower: at 0.99 share = (2/10 + 0)/2 = 0.10
    pooled = ftm.select_threshold(risk, ftm.run_weights(units, fams))
    assert pooled == 0.99 < s["threshold"]


def test_primary_vs_secondary_differ_with_unequal_units():
    # one unit with 20 runs at risk 0, 9 single-run units with risk i/10
    risk = np.array([0.0] * 20 + [i / 10 for i in range(1, 10)])
    units = np.array(["big"] * 20 + [f"u{i}" for i in range(9)], dtype=object)
    fams = np.array(["a"] * 29, dtype=object)
    prim = p3d.select_worst_source(risk, units, fams, "primary")
    sec = p3d.select_worst_source(risk, units, fams, "secondary")
    assert prim["threshold"] == 0.9  # 1 of 10 units = 0.10; at 0.8 it is 0.20
    assert sec["threshold"] == 0.8  # 2 of 29 runs = 0.069; at 0.7 it is 3/29 = 0.103


def test_tie_convention_alerts_at_threshold():
    risk = np.array([0.5, 0.5, 0.2])
    units = np.array(["a", "b", "c"], dtype=object)
    s = p3d.select_worst_source(risk, units, np.array(["f"] * 3, dtype=object), "secondary",
                                ceiling=0.7)
    assert s["threshold"] == 0.5  # 2/3 alert with risk >= 0.5
    assert (risk >= s["threshold"]).sum() == 2


def test_top_candidate_flags_nothing():
    risk = np.array([0.4, 0.4])
    s = p3d.select_worst_source(risk, np.array(["a", "b"], dtype=object),
                                np.array(["f", "f"], dtype=object), "primary", ceiling=0.0)
    assert s["threshold"] == math.nextafter(0.4, math.inf)


def test_random_selection_satisfies_every_family_and_is_minimal():
    rng = np.random.default_rng(3)
    risk = rng.uniform(size=600)
    units = np.array([f"u{i // 3}" for i in range(600)], dtype=object)
    fams = np.array([("a", "b", "c")[i // 200] for i in range(600)], dtype=object)
    for scheme in p3d.SCHEMES:
        s = p3d.select_worst_source(risk, units, fams, scheme)
        t = s["threshold"]
        cands = p3d.candidates(risk)
        prev = cands[np.searchsorted(cands, t) - 1]
        for f in "abc":
            w = p3d.within_family_weights(units[fams == f], scheme)
            assert p3d.direct_share(risk[fams == f], w, t) <= 0.1 + 1e-12
        assert any(p3d.direct_share(risk[fams == f],
                                    p3d.within_family_weights(units[fams == f], scheme),
                                    prev) > 0.1 + 1e-12 for f in "abc")
        assert t >= ftm.select_threshold(risk, ftm.run_weights(units, fams))


# -- metrics and bootstrap --------------------------------------------------------------


def test_family_metrics_hand():
    alarm = np.array([1, 0, 1, 0, 1], bool)
    y = np.array([0, 0, 1, 0, 1])
    units = np.array(["a", "a", "a", "b", "b"], dtype=object)
    m = p3d.family_metrics(alarm, y, units)
    assert m["confusion"] == {"tp": 2, "fp": 1, "tn": 2, "fn": 0}
    assert m["secondary"]["false_alarm_rate"] == pytest.approx(1 / 3)
    assert m["secondary"]["precision"] == pytest.approx(2 / 3)
    assert m["primary"]["false_alarm_rate"] == pytest.approx((1 / 2 + 0) / 2)
    assert m["primary"]["alert_rate"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    none = p3d.family_metrics(np.zeros(2, bool), np.array([0, 1]), units[:2])
    assert none["no_alerts"] and none["secondary"]["precision"] is None


def _toy(seed=1):
    rng = np.random.default_rng(seed)
    n = 300
    y = (rng.uniform(size=n) < 0.4).astype(int)
    risk = rng.uniform(size=n) + 0.2 * y
    units = np.array([f"u{i // 3}" for i in range(n)], dtype=object)
    clusters = np.array([f"c{i // 6}" for i in range(n)], dtype=object)
    fams = np.array([("a", "b")[i // 150] for i in range(n)], dtype=object)
    return risk, y, units, clusters, fams


def test_bootstrap_points_equal_set_metrics_and_identical_policies_zero():
    risk, y, units, clusters, fams = _toy()
    alarms = {"unchanged": risk >= 0.6, "worst_source_primary": risk >= 0.8,
              "worst_source_secondary": risk >= 0.6}
    b = p3d.paired_bootstrap(alarms, y, units, clusters, fams, resamples=300, seed=7)
    for p, a in alarms.items():
        sm = p3d.set_metrics(a, y, units, fams)
        bp = b["policies"][p]
        assert bp["pooled.false_alarm_rate"]["point"] == pytest.approx(
            sm["pooled_runs"]["rates"]["false_alarm_rate"])
        assert bp["primary.worst_family_false_alarm_rate"]["point"] == pytest.approx(
            sm["primary"]["worst_family_false_alarm_rate"])
        assert bp["primary.equal_family_false_alarm_rate"]["point"] == pytest.approx(
            sm["primary"]["equal_family_false_alarm_rate"])
        for f in ("a", "b"):
            assert bp[f"family.{f}.primary.recall"]["point"] == pytest.approx(
                sm["by_family"][f]["primary"]["recall"])
    same = b["paired_differences"]["worst_source_secondary_minus_unchanged"]
    assert same["pooled.false_alarm_rate"]["ci95"] == [0.0, 0.0]
    assert same["pooled.false_alarm_rate"]["p_two_sided"] == 1.0
    d = b["paired_differences"]["worst_source_primary_minus_unchanged"]
    assert d["pooled.false_alarm_rate"]["ci95"][1] <= 0  # higher threshold never adds alerts
    assert d["pooled.alerts"]["ci95"][1] <= 0


def test_bootstrap_matches_brute_force_expansion():
    risk, y, units, clusters, fams = _toy(2)
    m = fams == "a"
    alarm = risk[m] >= 0.7
    b = p3d.paired_bootstrap({"unchanged": alarm}, y[m], units[m], clusters[m], fams[m],
                             resamples=50, seed=11)
    rng = np.random.default_rng(11)
    names = sorted(set(clusters[m].tolist()))
    draws = rng.integers(0, len(names), size=(50, len(names)))
    vals = []
    for row in draws:
        a_, y_, u_ = [], [], []
        for j, ci in enumerate(row):
            idx = clusters[m] == names[ci]
            a_ += alarm[idx].tolist()
            y_ += y[m][idx].tolist()
            u_ += [f"{x}#{j}" for x in units[m][idx]]
        a_, y_, u_ = np.array(a_), np.array(y_), np.array(u_, dtype=object)
        vals.append(p3d.family_metrics(a_, y_, u_)["primary"]["false_alarm_rate"])
    want = [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]
    got = b["policies"]["unchanged"]["primary.worst_family_false_alarm_rate"]["ci95"]
    assert got == pytest.approx(want)


def test_score_distribution_shares():
    risk = np.array([0.1, 0.5, 0.9, 0.7])
    y = np.array([0, 0, 1, 1])
    d = p3d.score_distribution(risk, y, np.array(["f"] * 4, dtype=object),
                               {"unchanged": 0.5, "worst_source_primary": 0.8})
    assert d["f"]["success"]["share_at_or_above"] == {"unchanged": 0.5,
                                                      "worst_source_primary": 0.0}
    assert d["f"]["failure"]["quantiles"]["0.5"] == pytest.approx(0.8)


# -- end to end on synthetic data ---------------------------------------------------------


def test_analyze_verifies_and_derives(synthetic):
    data, frozen, out = synthetic
    assert set(out["verification"]) == set(FAMILIES)
    for t, v in out["per_fold"].items():
        assert v["feasibility"]["feasible"]
        th = v["thresholds"]
        assert th["unchanged"] == frozen["by_progress"]["75"]["transfer"][t]["threshold"]
        assert th["worst_source_primary"] >= th["unchanged"]
        for s in p3d.SCHEMES:
            assert v["selection"][s]["worst_achieved_false_alarm_rate"] <= 0.1 + 1e-12
        tgt = v["sets"]["target"]["unchanged"]["pooled_runs"]["rates"]
        assert tgt["false_alarm_rate"] == pytest.approx(
            frozen["by_progress"]["75"]["transfer"][t]["target_all_runs"]["false_alarm_rate"])
        cost = v["detection_cost"]["target"]["worst_source_primary"]
        assert cost["additional_missed_failures"] >= 0 and cost["alerts_removed"] >= 0
    assert set(out["holm"]["primary_contrast"]["holm_p"]) <= set(FAMILIES)
    doc = {"per_fold": out["per_fold"], "verification": out["verification"],
           "holm": out["holm"], "frozen_result_branch": "no_signal",
           "method": list(p3d.METHOD)}
    doc["reading_text"] = p3d.reading_text(doc)
    text = p3d.markdown(doc)
    assert "no savings claim" in text.lower()


def test_analyze_refuses_on_tampered_frozen(synthetic):
    data, frozen, _ = synthetic
    bad = copy.deepcopy(frozen)
    bad["by_progress"]["75"]["transfer"]["mcp"]["threshold"] += 1e-6
    with pytest.raises(ma.ReproductionError):
        p3d.analyze(SPEC, data, bad, resamples=10)


def test_infeasible_fold_is_reported(synthetic, monkeypatch):
    data, frozen, _ = synthetic
    monkeypatch.setattr(p3d, "MIN_CALIBRATION_SUCCESSES", 10 ** 6)
    out = p3d.analyze(SPEC, data, frozen, resamples=10)
    assert all(v["infeasible"] for v in out["per_fold"].values())
    assert out["holm"]["primary_contrast"]["raw_p"] == {}


# -- protocol and runner gates -------------------------------------------------------------


def _script():
    path = ROOT / "scripts/run_phase3d_worst_source_threshold.py"
    spec = importlib.util.spec_from_file_location("run_phase3d", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_protocol_matches_implementation():
    import json

    pkg = ROOT / "phase3_prep_2026-12-31"
    p3d.check_protocol(json.loads((pkg / "PROTOCOL_3D.json").read_text()),
                       json.loads((pkg / "COMMON.json").read_text()))
    with pytest.raises(p3d.ProtocolError):
        p3d.check_protocol({"fpr_ceiling": 0.2}, json.loads((pkg / "COMMON.json").read_text()))


def test_preflight_refuses_overwrite(tmp_path):
    mod = _script()
    existing = [n for n in p3d.OUTPUT_NAMES if (ROOT / p3d.OUT_DIR / n).exists()]
    if existing:
        with pytest.raises((SystemExit, p3d.ProtocolError)):
            mod.preflight(ROOT)
    else:
        assert mod.preflight(ROOT)["status"] == "preflight passed"
    target = tmp_path / "x.json"
    ma.write_new(target, b"a")
    with pytest.raises(FileExistsError):
        ma.write_new(target, b"b")


def test_attempt_history_requires_logged_failed_attempt_1():
    mod = _script()
    good = {"kind": "3D", "attempt": 1, "status": "failed_before_results_write",
            "outputs_written": False, "eligible_for_defect_rerun": True}
    other = {"kind": "3A", "attempt": 1, "status": "completed"}
    mod.check_attempt_history([other, good])
    with pytest.raises(p3d.ProtocolError):
        mod.check_attempt_history([other])  # attempt 1 must be logged before attempt 2
    with pytest.raises(p3d.ProtocolError):
        mod.check_attempt_history([good, dict(good, attempt=2)])
    for key, bad in (("status", "completed"), ("outputs_written", True),
                     ("eligible_for_defect_rerun", False)):
        with pytest.raises(p3d.ProtocolError):
            mod.check_attempt_history([dict(good, **{key: bad})])


def test_refit_refuses_forced_single_thread(monkeypatch):
    mod = _script()
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    with pytest.raises(p3d.ProtocolError):
        mod.refit_default_blas(None, {"primary_families": []})
