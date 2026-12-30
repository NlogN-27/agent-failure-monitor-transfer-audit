from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ("call_count", "f1", "f2")
FAMILIES = ("fa", "fb", "fc", "fd")
SPEC = {
    "models": {
        "primary_pairwise_linear": {"C_grid": [0.01, 0.1, 1.0, 10.0], "max_iter": 2000},
        "secondary_pooled_linear": {"C_grid": [0.01, 1.0], "max_iter": 2000},
        "secondary_tree": {"learning_rate": [0.1], "max_leaf_nodes": [7], "max_iter": [20],
                           "l2_regularization": [0.0]},
    },
    "primary_families": [{"id": f} for f in FAMILIES],
}
PARTS = ("fit",) * 7 + ("calibration",) * 2 + ("source_eval",)


MODELS = {"fa": ("claude-a", "gpt-b"), "fb": ("claude-c", "gemini-d"),
          "fc": ("qwen-e", "glm-f"), "fd": ("acme-1", "acme-2")}


def _flags(fam, u):
    if fam == "fd":
        return {"harness_bug": u % 3 == 0, "status_only": u % 7 == 0,
                "step_counter_gap": u % 5 == 0}
    if fam == "fc":
        return {"mcp_service": ("notion", "postgres", "github")[u % 3]}
    return {"swe_source": ("ds1", "ds2")[u % 2]}


def _synthetic(seed=0, units_per_family=30, runs_per_unit=4, meta=False):
    rng = np.random.default_rng(seed)
    rows, table = [], []
    for fam in FAMILIES:
        for u in range(units_per_family):
            base = rng.normal(size=3) * 3
            for r in range(runs_per_unit):
                fail = r % 2 == 0
                rid = f"{fam}:u{u}:r{r}"
                row = [rid, f"ds_{fam}", fam, f"{fam}:u{u}", f"cl-{fam}-{u // 2}",
                       not fail, PARTS[(u // 2) % 10], (u // 2) % 5]
                if meta:
                    row += [MODELS[fam][u % 2], _flags(fam, u)]
                rows.append(row)
                for p in ftm.PROGRESS_LEVELS:
                    x = base + rng.normal(size=3) * 0.3 + (1.5 if fail else 0.0) * np.array(
                        [1.0, 0.5, 0.0])
                    table.append({"run_id": rid, "progress": p,
                                  **{f: float(v) for f, v in zip(FEATURES, x)}})
    return ftm.build_data(rows, table, FEATURES)


# -- metric arithmetic -----------------------------------------------------------------


def test_within_unit_auroc_hand_calculation_with_ties():
    scores = np.array([3.0, 1.0, 2.0, 5.0, 5.0, 4.0, 9.0, 9.0])
    y = np.array([1, 1, 0, 1, 0, 0, 1, 1])
    units = np.array(["A", "A", "A", "B", "B", "B", "C", "C"])
    credits = ftm.unit_credits(scores, y, units)
    assert credits == {"A": (0.5, 2), "B": (0.75, 2)}  # C has no success: not mixed
    assert ftm.within_unit_auroc(scores, y, units) == pytest.approx(0.625)
    fams = np.array(["x"] * 3 + ["z"] * 5)
    assert ftm.family_auroc(scores, y, units, fams)["by_family"] == {"x": 0.5, "z": 0.75}


def test_pair_weights_equal_units_and_families():
    X = np.arange(18, dtype=float).reshape(9, 2)
    y = np.array([1, 0, 0, 1, 0, 1, 1, 0, 0])
    units = np.array(["u1"] * 3 + ["u2"] * 2 + ["u3"] * 4)
    fams = np.array(["a"] * 5 + ["b"] * 4)
    D, lab, w = ftm.pair_examples(X, y, units, fams)
    assert len(D) == 2 * (2 + 1 + 4) and lab.sum() == 7
    assert w.sum() == pytest.approx(3.0)
    assert sorted(set(np.round(w, 6))) == [0.1875, 0.375]
    assert w[:4].sum() == pytest.approx(0.75)  # u1: 2 pairs mirrored
    np.testing.assert_allclose(D[:2], X[[0, 0]] - X[[1, 2]])
    np.testing.assert_allclose(D[2:4], -D[:2])
    assert lab[:2].tolist() == [1, 1] and lab[2:4].tolist() == [0, 0]


def test_run_weights_equal_family_unit_and_run():
    units = np.array(["u1", "u1", "u2", "u3"])
    fams = np.array(["a", "a", "a", "b"])
    w = ftm.run_weights(units, fams)
    assert w.mean() == pytest.approx(1.0)
    assert w[:3].sum() == pytest.approx(w[3])
    assert w[0] == pytest.approx(w[1]) and w[2] == pytest.approx(2 * w[0])


def test_C_ties_choose_smaller_C():
    assert ftm.choose([(0.01, 0.7), (0.1, 0.7 + 1e-14), (1.0, 0.6)]) == 0.01
    assert ftm.choose([(0.01, 0.7), (0.1, 0.71)]) == 0.1
    assert ftm.choose([(0.01, None), (0.1, 0.5)]) == 0.1
    with pytest.raises(ValueError):
        ftm.choose([(0.01, None)])


def test_threshold_ties_take_the_high_threshold():
    distinct = np.linspace(0.1, 1.0, 10)
    assert ftm.select_threshold(distinct, np.ones(10)) == pytest.approx(1.0)
    tied = np.array([0.1] * 8 + [0.9, 0.9])
    t = ftm.select_threshold(tied, np.ones(10))
    assert t > 0.9 and (tied >= t).sum() == 0
    weighted = np.array([0.2, 0.5, 0.8])
    assert ftm.select_threshold(weighted, np.array([7.0, 1.5, 1.5])) > 0.8
    assert ftm.select_threshold(weighted, np.array([8.0, 1.0, 1.0])) == pytest.approx(0.8)


def test_debiased_ece_perfect_calibration_near_zero():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=20000)
    y = (rng.uniform(size=20000) < p).astype(float)
    assert ftm.debiased_ece(p, y) < 0.02
    assert ftm.debiased_ece(np.full(20000, 0.9), np.zeros(20000)) == pytest.approx(0.9, abs=1e-3)


# -- isolation -----------------------------------------------------------------------


def test_ranker_scores_only_complete_rows() -> None:
    data = _synthetic()
    rows = data.family == "fa"
    guard = ftm.IsolationGuard(np.zeros(len(data), bool), "none")
    model = ftm.fit_pooled(
        data.X[75], data.y, data.unit, data.family, rows, 1.0, (0, 1, 2), guard
    )
    probe = data.X[75].copy()
    probe[0, 1] = np.nan
    scores = model.score(probe)
    assert np.isnan(scores[0])
    assert np.isfinite(scores[1:]).all()


def test_scaler_is_fitted_on_training_rows_only():
    data = _synthetic()
    X = data.X[75].copy()
    rows = data.family == "fa"
    X[~rows] += 1e6
    guard = ftm.IsolationGuard(np.zeros(len(data), bool), "none")
    model = ftm.fit_pairwise(X, data.y, data.unit, data.family, rows, 1.0, (0, 1, 2), guard)
    np.testing.assert_allclose(model.scaler.mean_, data.X[75][rows].mean(axis=0))


def test_guard_rejects_target_rows_at_every_stage():
    data = _synthetic()
    target = data.family == "fd"
    guard = ftm.IsolationGuard(target, "target")
    with pytest.raises(ftm.IsolationError):
        ftm.fit_pairwise(data.X[75], data.y, data.unit, data.family, np.ones(len(data), bool),
                         1.0, (0, 1, 2), guard)
    with pytest.raises(ftm.IsolationError):
        guard.check(np.flatnonzero(target)[:1], "threshold_selection")


def test_target_rows_cannot_influence_source_fitted_quantities():
    data = _synthetic()
    clean = ftm.outer_fold(data, 75, "fd", SPEC)
    poisoned = _synthetic()
    tgt = poisoned.family == "fd"
    poisoned.X[75][tgt] = poisoned.X[75][tgt] * -50 + 1e4
    poisoned.y[tgt] = 1 - poisoned.y[tgt]
    dirty = ftm.outer_fold(poisoned, 75, "fd", SPEC)
    for key in ("C", "coefficients", "calibration", "threshold"):
        assert clean[key] == dirty[key]
    assert {"C_selection", "calibration", "pairwise_fit", "scaler_fit",
            "threshold_selection"} <= set(clean["isolation_stages_checked"])
    assert clean["C_selection"]["held_out"] == ["fa", "fb", "fc"]


def test_outer_fold_recovers_synthetic_signal_and_is_deterministic():
    data = _synthetic()
    a, b = ftm.outer_fold(data, 75, "fb", SPEC), ftm.outer_fold(data, 75, "fb", SPEC)
    assert a["target_ranking"]["within_unit_auroc"] > 0.8
    assert a["coefficients"] == b["coefficients"] and a["threshold"] == b["threshold"]
    assert a["target_all_runs"]["false_alarm_rate"] is not None
    only = ftm.outer_fold(data, 75, "fb", SPEC, columns=("call_count",))
    assert list(only["coefficients"]) == ["call_count"]


def test_within_family_reference_isolates_test_fold():
    data = _synthetic()
    ref = ftm.within_family_reference(data, 75, "fa", SPEC)
    assert set(ref["C_by_fold"]) == {0, 1, 2, 3, 4}
    assert ref["mixed_units"] == 30 and ref["within_unit_auroc"] > 0.8
    poisoned = _synthetic()
    other = poisoned.family != "fa"
    poisoned.X[75][other] = 1e5
    assert ftm.within_family_reference(poisoned, 75, "fa", SPEC)["C_by_fold"] == ref["C_by_fold"]


def test_shuffle_touches_source_rows_only_and_keeps_unit_counts():
    data = _synthetic()
    rows = data.family != "fd"
    s = ftm.shuffle_within_units(data.y, data.unit, rows, 1729)
    assert (s[~rows] == data.y[~rows]).all()
    for u in set(data.unit[rows]):
        m = data.unit == u
        assert s[m].sum() == data.y[m].sum()


# -- counts, grouping, hashes ---------------------------------------------------------


def test_complete_case_exclusion_recomputes_mixed_units():
    data = _synthetic()
    before = ftm.family_counts(data, 75)["fa"]
    data.X[75][0, 1] = np.nan
    data.X[75][2, 1] = np.nan  # both failures of fa:u0
    after = ftm.family_counts(data, 75)["fa"]
    assert before == {"runs": 120, "mixed_units": 30}
    assert after == {"runs": 118, "mixed_units": 29}
    assert ftm.family_counts(data, 50)["fa"] == before


def test_frozen_counts_must_match():
    data = _synthetic()
    spec = {"primary_progress": 75, "primary_families": [
        {"id": f, "accepted_runs": 120, "strict_mixed_units": 30, "complete_75_runs": 120,
         "complete_75_mixed_units": 30} for f in FAMILIES]}
    ftm.check_frozen_counts(data, spec)
    spec["primary_families"][2]["complete_75_mixed_units"] = 29
    with pytest.raises(ftm.FrozenInputError, match="fc.complete_75_mixed_units"):
        ftm.check_frozen_counts(data, spec)


def test_grouping_leaks_detect_fold_crossing():
    data = _synthetic()
    assert not any(ftm.grouping_leaks(data).values())
    data.fold[0] = (data.fold[0] + 1) % 5
    leaks = ftm.grouping_leaks(data)
    assert leaks["unit_across_fold"] == 1 and leaks["cluster_across_fold"] == 1


def test_hash_refusal(tmp_path):
    (tmp_path / "manifests").mkdir()
    real = (ROOT / ftm.PREREG_PATH).read_bytes()
    (tmp_path / ftm.PREREG_PATH).write_bytes(real + b" ")
    with pytest.raises(ftm.FrozenInputError, match="raw"):
        ftm.load_prereg(tmp_path)
    prereg = json.loads(real)
    (tmp_path / ftm.PREREG_PATH).write_bytes(real)
    with pytest.raises(ftm.FrozenInputError):  # frozen input files absent or different
        (tmp_path / "manifests/failure_transfer_dataset_manifest.json").write_text("{}")
        ftm.verify_frozen_inputs(tmp_path, prereg)
    assert ftm.load_prereg(ROOT)["primary_progress"] == 75


# -- statistics and branches ----------------------------------------------------------


def test_bootstrap_and_holm_are_deterministic():
    credits = {f"u{i}": (0.6 + 0.01 * i, 1) for i in range(10)}
    clusters = {f"u{i}": f"c{i // 2}" for i in range(10)}
    a = ftm.cluster_bootstrap(credits, clusters, resamples=500)
    assert a == ftm.cluster_bootstrap(credits, clusters, resamples=500)
    assert a["point"] == pytest.approx(0.645) and a["clusters"] == 5
    base = {u: (0.5, 1) for u in credits}
    d = ftm.cluster_bootstrap(credits, clusters, other=base, resamples=500)
    assert d["p_one_sided_le_zero"] == 0.0
    assert ftm.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06})


def _fam(transfer, call_count, within, dev):
    return {"transfer": transfer, "call_count": call_count, "within": within,
            "fpr_deviation": dev}


def test_branch_decisions():
    portable = {f: _fam(0.66, 0.55, 0.70, 0.02) for f in FAMILIES}
    assert ftm.classify_branch(portable)["branch"] == "portable"
    ranking = dict(portable, fa=_fam(0.66, 0.55, 0.70, 0.08), fb=_fam(0.66, 0.55, 0.70, 0.09))
    assert ftm.classify_branch(ranking)["branch"] == "ranking_only"
    specific = {f: _fam(0.54, 0.52, 0.70, 0.02) for f in FAMILIES}
    assert ftm.classify_branch(specific)["branch"] == "benchmark_specific"
    none = {f: _fam(0.52, 0.51, 0.60, 0.02) for f in FAMILIES}
    out = ftm.classify_branch(none)
    assert out["branch"] == "no_signal" and out["stop_model_development"]
    both = {f: _fam(0.62, 0.50, 0.80, 0.02) for f in FAMILIES}  # portable and specific
    assert ftm.classify_branch(both) == {**ftm.classify_branch(both), "branch": "mixed"}
    assert set(ftm.classify_branch(both)["holding"]) == {"portable", "benchmark_specific"}
    split = dict(none, fa=portable["fa"], fb=portable["fb"])
    assert ftm.classify_branch(split)["branch"] == "mixed"
    edge = {f: _fam(0.60, 0.55, 0.68, 0.05) for f in FAMILIES}
    assert ftm.classify_branch(edge)["branch"] == "portable"


# -- dry run --------------------------------------------------------------------------


def _runner():
    path = ROOT / "scripts/run_failure_transfer.py"
    spec = importlib.util.spec_from_file_location("run_failure_transfer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dry_run_writes_plan_without_fitting(tmp_path, monkeypatch):
    runner = _runner()
    data = _synthetic()
    prereg = json.loads((ROOT / ftm.PREREG_PATH).read_text())
    prereg["primary_families"] = [{"id": f} for f in FAMILIES]
    monkeypatch.setattr(runner, "prepare", lambda: (prereg, data, {
        "hashes": {}, "counts": {}, "grouping_leaks": {}}))

    def forbidden(*_a, **_k):
        raise AssertionError("dry run fitted a model")

    for name in ("fit_pairwise", "fit_pooled", "fit_tree", "fit_calibration", "outer_fold",
                 "within_family_reference"):
        monkeypatch.setattr(ftm, name, forbidden)
    plan_path, results = tmp_path / "plan.json", tmp_path / "results.json"
    monkeypatch.setattr(sys, "argv", ["run", "--plan", str(plan_path),
                                      "--results", str(results)])
    runner.main()
    assert not results.exists()
    plan = json.loads(plan_path.read_text())
    assert plan["execute"] is False and plan["model_scores"] is None
    text = plan_path.read_text()
    for key in ("within_unit_auroc", "coefficients", "slope", "pooled_auroc", "point"):
        assert f'"{key}"' not in text
    fold = plan["matrices"]["by_progress"]["75"]["outer_folds"]["hold_out_fa"]
    assert fold["target"]["complete_runs"] == 120 and fold["target"]["mixed_units"] == 30
    assert fold["source"]["fit"]["mirrored_examples"] == 2 * fold["source"]["fit"][
        "within_unit_pairs"]
    assert len(plan["grids"]["tree"]) == 16
    assert plan["not_implemented_yet"] == []
    assert plan["implementation_clarifications"]["sha256"] == ftm.sha256_file(
        ROOT / ftm.CLARIFICATIONS_PATH)


def test_execute_refuses_to_overwrite(tmp_path, monkeypatch):
    runner = _runner()
    results = tmp_path / "results.json"
    results.write_text("{}")
    monkeypatch.setattr(sys, "argv", ["run", "--execute", "--results", str(results)])
    with pytest.raises(SystemExit):
        runner.main()


# -- secondary analyses ---------------------------------------------------------------


from agentpile import ATIF_VERSION, EXT, Run  # noqa: E402

from trace_slicing import target_assisted_baselines as tab  # noqa: E402


def test_calibration_is_nondecreasing_with_fallback():
    scores = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    slope, intercept, fallback = ftm.fit_calibration(scores, np.array([1, 1, 0, 1, 0, 0]),
                                                     np.ones(6))
    assert fallback and slope == 0.0 and intercept == pytest.approx(0.0)
    slope, intercept, fallback = ftm.fit_calibration(scores, np.array([0, 0, 1, 0, 1, 1]),
                                                     np.ones(6))
    assert slope > 0 and not fallback
    with pytest.raises(ValueError):
        ftm.fit_calibration(scores, np.zeros(6, int), np.ones(6))


def test_negative_slope_fallback_uses_weighted_prevalence():
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1, 1, 0, 0])
    w = np.array([3.0, 1.0, 1.0, 1.0])
    slope, intercept, fallback = ftm.fit_calibration(scores, y, w)
    assert fallback and slope == 0.0
    assert intercept == pytest.approx(math.log(4 / 2))


def test_ablation_groups_are_the_frozen_ones():
    assert ftm.ABLATIONS["without_count_length"] == (
        "call_count", "unique_tool_count", "longest_same_tool_run")
    assert set(ftm.ABLATIONS["without_repetition"]) == {
        "repeated_tool_fraction", "immediate_retry_rate", "longest_same_tool_run",
        "longest_same_tool_run_fraction", "top_tool_share", "first_tool_share",
        "revisit_fraction", "last_new_tool_position"}
    data = _synthetic()
    kept = [f for f in data.features if f not in ftm.ABLATIONS["without_count_length"]]
    fold = ftm.outer_fold(data, 75, "fa", SPEC, columns=kept)
    assert list(fold["coefficients"]) == kept


def test_selection_order_is_deterministic_and_seeded():
    ids = [f"r{i}" for i in range(50)]
    a = ftm.selection_order(ids, 1729)
    assert a == ftm.selection_order(ids, 1729) != ftm.selection_order(ids, 2718)
    assert sorted(a) == list(range(50))
    first = min(ids, key=lambda r: hashlib.sha256(f"1729|{r}".encode()).hexdigest())
    assert ids[a[0]] == first


def test_target_recalibration_fixed_ranker_exact_n_and_one_class():
    data = _synthetic()
    scores = data.X[75][:, 0].copy()
    out = ftm.target_recalibration(data, 75, "fb", scores, 0.5, (20, 100), (1729,))
    r = out["n20_seed1729"]
    assert r["available"] and r["labelled"] == 20 and r["evaluated"] == 100
    assert r["evaluated_runs_sharing_unit_with_labelled"] > 0
    assert out["n100_seed1729"]["evaluated"] == 20
    poisoned = _synthetic()
    poisoned.y[poisoned.family != "fb"] = 1
    poisoned.X[75][poisoned.family != "fb"] = 1e6
    again = ftm.target_recalibration(poisoned, 75, "fb", scores, 0.5, (20,), (1729,))
    assert again["n20_seed1729"] == r
    one = _synthetic()
    one.y[one.family == "fb"] = 1
    assert ftm.target_recalibration(one, 75, "fb", scores, 0.5, (20,), (1729,))[
        "n20_seed1729"] == {"available": False, "reason": "selected runs have one class",
                            "labelled": 20}
    assert not ftm.target_recalibration(data, 75, "fb", scores, 0.5, (500,), (1,))[
        "n500_seed1"]["available"]


def test_difficulty_oracle_is_half_within_units():
    data = _synthetic()
    out = ftm.difficulty_oracle(data, 75, "fc")
    assert out["within_unit_auroc"] == 0.5
    assert "not zero-target" in out["comparator"]


def test_lineage_rules_and_holdout_isolation():
    assert [ftm.lineage(k) for k in ("claude-3-7-sonnet", "o4-mini", "gpt-oss-120b",
                                     "gemma-4-31b-it", "gelato-30b", "gta1-32b-baseline",
                                     "kimi-k2-0905")] == [
        "anthropic", "openai", "openai", "google", None, None, "moonshot"]
    data = _synthetic(meta=True)
    keep, shared = ftm.lineage_holdout_keep(data, "fb")
    assert shared == ["anthropic", "google"]
    dropped = ~keep
    assert set(data.model_key[dropped]) == {"claude-a"}
    assert keep[data.family == "fb"].all()
    assert ftm.lineage_source_families(data, "fb", keep) == ["fa", "fc", "fd"]
    clean = ftm.outer_fold(data, 75, "fb", SPEC, source_keep=keep)
    poisoned = _synthetic(meta=True)
    poisoned.X[75][dropped] = 1e6
    poisoned.y[dropped] = 1 - poisoned.y[dropped]
    dirty = ftm.outer_fold(poisoned, 75, "fb", SPEC, source_keep=keep)
    assert clean["coefficients"] == dirty["coefficients"]
    assert clean["threshold"] == dirty["threshold"]
    assert ftm.lineage_holdout_keep(data, "fd")[1] == []


def test_sensitivity_masks_touch_only_their_family():
    data = _synthetic(meta=True)
    for name, (family, _rule, _exp) in ftm.SENSITIVITIES.items():
        family = {"computer_use": "fd", "mcp": "fc"}[family]
        mask = ftm.sensitivity_mask(_relabel(data), name)
        assert mask[data.family != family].all()
        assert not mask[data.family == family].all()


def _relabel(data):
    out = data.subset(np.ones(len(data), bool))
    out.family = np.array([{"fd": "computer_use", "fc": "mcp"}.get(f, f) for f in data.family],
                          dtype=object)
    out.model_key = np.array(["gelato-30b" if k == "acme-1" else k for k in data.model_key],
                             dtype=object)
    return out


def test_sensitivity_counts_are_enforced(monkeypatch):
    data = _relabel(_synthetic(meta=True))
    real = dict(ftm.SENSITIVITIES)
    monkeypatch.setattr(ftm, "SENSITIVITIES", {
        k: (f, r, None) for k, (f, r, _e) in real.items()})
    got = ftm.check_sensitivity_counts(data)
    assert got["computer_use_gelato_30b_only"]["strict_mixed_units"] == 15
    monkeypatch.setattr(ftm, "SENSITIVITIES", dict(real))
    with pytest.raises(ftm.FrozenInputError, match="computer_use_exclude_harness_bug"):
        ftm.check_sensitivity_counts(data)


def test_restricted_subset_runs_transfer_and_reference():
    data = _relabel(_synthetic(meta=True))
    sub = data.subset(ftm.sensitivity_mask(data, "mcp_notion_postgres_only"))
    assert len(sub) == len(data) - 40
    fold = ftm.outer_fold(sub, 75, "mcp", SPEC)
    assert fold["target_ranking"]["mixed_units"] == 20
    assert ftm.within_family_reference(sub, 75, "mcp", SPEC)["mixed_units"] == 20


def test_breakdown_by_flag():
    data = _synthetic(meta=True)
    credits = {"fc:u0": (1.0, 4), "fc:u1": (0.5, 4), "fc:u3": (0.0, 4)}
    assert ftm.breakdown(credits, data, "mcp_service") == {
        "notion": {"within_unit_auroc": 0.5, "mixed_units": 2},
        "postgres": {"within_unit_auroc": 0.5, "mixed_units": 1}}


def _tool_run(rid, names):
    steps = [{"step_id": 1, "source": "user", "message": "x"}]
    for k, n in enumerate(names):
        steps.append({"step_id": k + 2, "source": "agent", "message": "",
                      "tool_calls": [{"tool_call_id": f"c{k}", "function_name": n,
                                      "arguments": {}}]})
    return Run({"schema_version": ATIF_VERSION, "session_id": rid, "trajectory_id": rid,
                "agent": {"name": "a", "version": "1"}, "steps": steps,
                "extra": {EXT: {"version": "0", "task": {"id": "t1"},
                                "dataset": {"service": "notion"}}}})


def test_canonical_tool_names_prefix_and_task_key():
    run = _tool_run("r", ["a", "b", "", "c"])
    assert tab.tool_names(run) == (frozenset({"a", "b"}), frozenset({"a", "b", "c"}))
    assert tab.task_key(run, "mcpmark") == "mcpmark:notion/t1"
    assert tab.task_key(run, "swe_smith") == "swe_smith:t1"
    assert tab.consensus([frozenset("ab"), frozenset("ac"), frozenset("ad")]) == {"a"}
    assert tab.consensus([frozenset("ab"), frozenset("ab"), frozenset("c"),
                          frozenset("c")]) == frozenset()
    assert tab.jaccard(frozenset(), frozenset()) == 1.0


def _records():
    rec = {}
    names = {"m1": "ab", "m2": "ab", "m3": "ac", "m4": "ab"}
    model, failed = {}, {}
    for m, s in names.items():
        for r in range(3):
            rid = f"{m}:{r}"
            rec[rid] = tab.ToolRecord(rid, "task", frozenset(s if r else "xyz"), frozenset(s))
            model[rid], failed[rid] = m, int(r == 0)
    every = dict.fromkeys(rec, True)
    return rec, model, failed, every


def test_canonical_references_exclude_own_model_and_require_three():
    rec, model, failed, every = _records()
    out = tab.scores(rec, model, failed, every, every)
    assert out["m1:0"]["references"] == 6 and out["m1:0"]["eligible"]
    assert out["m1:0"]["score"] == pytest.approx(1 - 0 / 4)  # {x,y,z} vs {a,b}
    assert out["m1:1"]["score"] == 0.0
    flipped = dict(failed, **{"m1:1": 1, "m1:2": 1})
    assert tab.scores(rec, model, flipped, every, every)["m1:0"] == out["m1:0"]
    assert tab.scores(rec, model, failed, every, every, min_references=7)["m1:0"] == {
        "eligible": False, "references": 6, "score": None}
    none100 = dict.fromkeys(rec, False)
    assert not tab.scores(rec, model, failed, every, none100)["m1:0"]["eligible"]


def test_canonical_evaluate_counts_eligibility():
    data = _synthetic()
    ids = data.run_id[data.family == "fa"].tolist()
    results = {r: {"eligible": i < 60, "score": float(data.y[data.run_id.tolist().index(r)])}
               for i, r in enumerate(ids)}
    out = tab.evaluate(data, "fa", results)
    assert out["eligible_runs"] == 60 and out["mixed_units_eligible"] == 15
    assert out["within_unit_auroc"] == 1.0 and "not zero-target" in out["comparator"]


def test_clarification_record_matches_code(tmp_path):
    runner = _runner()
    record, digest = runner.load_clarifications()
    assert record["model_results_included"] is False
    assert {d["id"] for d in record["decisions"]} >= {
        "nondecreasing_calibration", "canonical_path", "lineage_holdout", "holm_scope"}
    bad = json.loads((ROOT / ftm.CLARIFICATIONS_PATH).read_text())
    bad["encoded_constants"]["recalibration_sizes"] = [20]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ftm.FrozenInputError, match="recalibration_sizes"):
        runner.load_clarifications(path)
