from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import feature_table as ft
from trace_slicing import phase3_checkpoint as pc
from trace_slicing import structural_features as sf

RESEARCH = Path(__file__).resolve().parents[1]
OUT = RESEARCH / "reports/phase3/3B"


def _script():
    path = RESEARCH / "scripts/run_phase3b_checkpoint.py"
    spec = importlib.util.spec_from_file_location("run_phase3b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seq(run_id, sequence, truncated=False):
    return {"run_id": run_id, "placeholder_sequence": list(sequence),
            "final_call_count": len(sequence), "truncated": truncated}


# -- features ---------------------------------------------------------------------------


def test_checkpoint_features_equal_frozen_extractor_on_event_prefix() -> None:
    seq = [1, 1, 2, 3, 1, 2, 4, 4]
    stream = []
    for i, k in enumerate(seq):
        stream += [sf.OperationEvent("message"), sf.OperationEvent("call", f"tool_{k}", i),
                   sf.OperationEvent("result", None, i)]
    for k in (3, 5):
        end = [i for i, e in enumerate(stream) if e.kind == "call"][k]
        frozen = sf.features_from_stream(stream[:end], 0).core
        got = pc.prefix_values(seq, k)
        assert got == {n: frozen[n] for n in pc.FROZEN_FEATURES}
        assert got["call_count"] == float(k)
    assert "call_count" not in pc.CHECKPOINT_FEATURES and len(pc.CHECKPOINT_FEATURES) == 12
    assert pc.CHECKPOINT_FEATURES == tuple(f for f in ft.FEATURES if f != "call_count")


def test_cohort_status_order_and_missing_names_only_in_first_k() -> None:
    assert pc.status_at(_seq("a", [1, 2]), 3) == "not_reaching"
    assert pc.status_at(_seq("b", [1, 2, 3], truncated=True), 3) == "truncated"
    assert pc.status_at(_seq("c", [1, None, 2]), 3) == "name_missing_first_k"
    assert pc.status_at(_seq("d", [1, 2, 1, None]), 3) is None  # unnamed call after k
    status, values = pc.checkpoint_row(_seq("d", [1, 2, 1, None]), 3)
    assert status is None and values["call_count"] == 3.0
    assert values["unique_tool_count"] == 2.0
    # a short truncated run is "not_reaching" first (cohort is N >= k)
    assert pc.status_at(_seq("e", [1], truncated=True), 3) == "not_reaching"


def test_frozen_rows_rebuilt_from_sequence_use_ceiling_prefix() -> None:
    rows = pc.frozen_rows_from_sequence(_seq("r", [1, 2, 2, 3, None]))
    assert [r["progress"] for r in rows] == [25, 50, 75, 100]
    assert [r["call_count"] for r in rows[:3]] == [2.0, 3.0, 4.0]  # ceil(p*5/100)
    assert rows[3]["unavailable_reason"] == "tool_name_missing"
    assert rows[3]["call_count"] == 5.0 and rows[3]["unique_tool_count"] is None
    trunc = pc.frozen_rows_from_sequence(_seq("t", [1, 2], truncated=True))
    assert all(r["unavailable_reason"] == "trace_truncated" and r["call_count"] is None
               for r in trunc)
    assert all(tuple(r) == ft.COLUMNS for r in rows + trunc)


# -- synthetic data ---------------------------------------------------------------------


def _data(seed: int = 0, target_units: int = 60) -> tuple[ftm.Data, list[dict]]:
    """Source families A, B, C and target T; four runs per unit; grouped partitions."""

    rng = np.random.default_rng(seed)
    rows, table, seqs = [], [], []
    parts = ("fit", "fit", "fit", "calibration", "source_eval")
    rid = 0
    for fam, units in (("A", 30), ("B", 30), ("C", 30), ("T", target_units)):
        for u in range(units):
            model = f"m{u % 3}"
            unit = f"{fam}:{model}|{u}"
            part = parts[u % len(parts)] if fam != "T" else "fit"
            for r in range(4):
                n = int(rng.integers(2, 12))
                fail = r % 2 == 0
                seq = [1] + [int(x) for x in rng.integers(1, 4 if fail else 2, size=n - 1)]
                top = 0
                for i, x in enumerate(seq):  # first-occurrence order
                    seq[i] = min(x, top + 1)
                    top = max(top, seq[i])
                run = f"{fam}{rid:05d}"
                rid += 1
                rows.append([run, f"d{fam}", fam, unit, f"cl-{fam}-{u // 2}", not fail, part,
                             u % 5, model, {}])
                seqs.append(_seq(run, seq))
    for s in seqs:
        for row in pc.frozen_rows_from_sequence(s):
            table.append(row)
    return ftm.build_data(rows, table, ft.FEATURES), seqs


SPEC = {"models": {"primary_pairwise_linear": {"C_grid": [0.01, 0.1, 1.0, 10.0],
                                               "max_iter": 2000}}}
FEAS = {"calibration_must_have_both_outcomes": True,
        "failed_family_action": "coverage only; never move k",
        "source_families_with_fit_mixed_units_min": 2, "target_configurations_min": 2,
        "target_mixed_units_min": 50}


def _checkpoint(data, seqs, k, columns):
    by_run = {s["run_id"]: s for s in seqs}
    X, status = pc.checkpoint_matrix(by_run, data.run_id.tolist(), k, columns)
    return pc.with_matrix(data, k, X, columns), status


def test_constant_call_count_changes_no_fitted_quantity() -> None:
    data, seqs = _data()
    k = 3
    d12, _ = _checkpoint(data, seqs, k, pc.CHECKPOINT_FEATURES)
    d13, _ = _checkpoint(data, seqs, k, pc.FROZEN_FEATURES)
    f12 = ftm.outer_fold(d12, k, "T", SPEC)
    f13 = ftm.outer_fold(d13, k, "T", SPEC)
    assert f12["C"] == f13["C"]
    assert f13["coefficients"]["call_count"] == 0.0
    t = data.family == "T"
    assert np.allclose(f12["_scores"][t], f13["_scores"][t], rtol=1e-9, atol=1e-12,
                       equal_nan=True)
    assert math.isclose(f12["threshold"], f13["threshold"], rel_tol=1e-9, abs_tol=1e-12)
    assert set(f12["isolation_stages_checked"]) == {
        "C_selection", "calibration", "pairwise_fit", "scaler_fit", "threshold_selection"}


def test_isolation_guard_still_rejects_target_rows() -> None:
    data, seqs = _data()
    d12, _ = _checkpoint(data, seqs, 3, pc.CHECKPOINT_FEATURES)
    guard = ftm.IsolationGuard(d12.family == "T", "target T")
    with pytest.raises(ftm.IsolationError):
        guard.check(d12.family == "T", "pairwise_fit")


def test_feasibility_gates_and_coverage_counts() -> None:
    from trace_slicing import phase3_lineage_controls as plc

    data, seqs = _data(target_units=60)
    d, status = _checkpoint(data, seqs, 3, pc.CHECKPOINT_FEATURES)
    config = plc.configuration_of(d)
    feas = pc.feasibility(d, 3, "T", config, FEAS)
    final_n = np.array([s["final_call_count"] for s in seqs])
    cov = pc.coverage(d, status, final_n, 3, "T", config)
    assert cov["starting_runs"] == 240
    assert cov["reaching_runs"] == int(((data.family == "T") & (final_n >= 3)).sum())
    assert cov["scored_runs"] + sum(cov["excluded"].values()) == cov["starting_runs"]
    assert feas["checks"]["target_mixed_units"]["value"] == cov["mixed_units"]
    assert feas["feasible"] == (cov["mixed_units"] >= 50)
    small, s_seqs = _data(target_units=20)
    ds, _ = _checkpoint(small, s_seqs, 3, pc.CHECKPOINT_FEATURES)
    bad = pc.feasibility(ds, 3, "T", plc.configuration_of(ds), FEAS)
    assert not bad["feasible"] and not bad["checks"]["target_mixed_units"]["pass"]
    # one configuration only fails the configuration gate
    one = ftm.Data(ds.run_id, ds.dataset, ds.family, ds.unit, ds.cluster, ds.partition, ds.fold,
                   ds.y, ds.X, ds.features, np.array(["m0"] * len(ds), dtype=object), ds.flags)
    cfg = pc.feasibility(one, 3, "T", np.array(["x"] * len(ds), dtype=object), FEAS)
    assert cfg["checks"]["target_configurations"]["value"] == 1
    assert not cfg["checks"]["target_configurations"]["pass"]


def test_alarm_metrics_two_denominators() -> None:
    y = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    start = np.ones(8, bool)
    scored = np.array([1, 1, 1, 1, 0, 0, 1, 1], bool)
    alarm = np.array([1, 0, 1, 0, 0, 0, 0, 1], bool)
    m = pc.alarm_metrics(alarm, y, scored, start)
    assert m["alert_volume"] == 3 and m["precision"] == pytest.approx(2 / 3)
    co, st = m["conditional_on_cohort"], m["over_starting_runs"]
    assert co["recall"] == pytest.approx(2 / 3) and st["recall"] == pytest.approx(2 / 4)
    assert co["fpr"] == pytest.approx(1 / 3) and st["fpr"] == pytest.approx(1 / 4)
    with pytest.raises(pc.CheckpointError):
        pc.alarm_metrics(alarm | ~scored, y, scored, start)


def test_terminal_share() -> None:
    n = np.array([5, 5, 6, 9])
    y = np.array([1, 0, 1, 0])
    out = pc.terminal_share(n, 5, np.ones(4, bool), y, np.array([1, 0, 0, 0], bool))
    assert out["share"] == 0.5 and out["share_failures"] == 0.5 and out["share_alarms"] == 1.0


def test_joint_bootstrap_recomputes_both_populations() -> None:
    a = {f"u{i}": (0.8, 1) for i in range(10)}
    b = {f"u{i}": (0.6, 1) for i in range(20)}
    cluster = {f"u{i}": f"c{i // 2}" for i in range(20)}
    out = pc.joint_cluster_bootstrap(a, b, cluster, resamples=500, seed=1)
    assert out["point"] == pytest.approx(0.2)
    assert out["ci95"] == pytest.approx([0.2, 0.2])
    assert out["clusters"] == 10 and out["p_one_sided_le_zero"] == 0.0
    same = pc.joint_cluster_bootstrap(b, b, cluster, resamples=200, seed=1)
    assert same["point"] == 0.0 and same["ci95"] == [0.0, 0.0]


def test_common_support_effects_sum_to_total() -> None:
    data, seqs = _data()
    k = 3
    d, status = _checkpoint(data, seqs, k, pc.CHECKPOINT_FEATURES)
    fold = ftm.outer_fold(d, k, "T", SPEC)
    rng = np.random.default_rng(3)
    frozen = np.where(ftm.complete(data, 75) & (data.family == "T"),
                      rng.normal(size=len(data)), np.nan)
    scored = (data.family == "T") & np.array([s is None for s in status])
    cs = pc.common_support(fold["_scores"], frozen, d, scored, "T", pc.unit_clusters(d),
                           resamples=300, seed=31415)
    assert cs["available"]
    w = cs["wu_auroc"]
    assert cs["information_effect"]["point"] == pytest.approx(
        w["checkpoint_on_support"] - w["frozen75_on_support"])
    assert cs["population_effect"]["point"] == pytest.approx(
        w["frozen75_on_support"] - w["frozen75_original"])
    assert cs["information_effect"]["units"] == cs["support_units"]


def test_versus_constant_reference() -> None:
    credits = {"u1": (1.0, 1), "u2": (0.5, 2)}
    out = pc.versus_constant(credits, {"u1": "a", "u2": "b"}, 0.5, resamples=100, seed=1)
    assert out["point"] == pytest.approx(0.25)


# -- runner -----------------------------------------------------------------------------


def test_runner_pins_and_protocol_values() -> None:
    m = _script()
    protocol, common = m.load_protocol()
    m.check_protocol(protocol, common)
    assert protocol["sequence_input"]["sha256"] == m.S0_PINNED["sha256"]
    assert m.MAX_WORKERS == 8
    changed = dict(protocol, primary_checkpoint=10)
    with pytest.raises(SystemExit):
        m.check_protocol(changed, common)


def test_runner_refuses_overwrite(tmp_path: Path) -> None:
    m = _script()
    m.ensure_new(tmp_path)
    (tmp_path / m.OUTPUT_NAMES[0]).write_text("{}")
    with pytest.raises(SystemExit):
        m.ensure_new(tmp_path)
    with pytest.raises(FileExistsError):
        m.write_exclusive(tmp_path / m.OUTPUT_NAMES[0], "x")


# -- checked outputs (run only after execution) ------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.skipif(not (OUT / "MANIFEST.json").exists(), reason="3B not executed")
def test_checked_outputs() -> None:
    m = _script()
    manifest = json.loads((OUT / "MANIFEST.json").read_text())
    for name, h in manifest["outputs_sha256"].items():
        assert _sha(OUT / name) == h
    assert manifest["protocol"]["sha256"] == m.PROTOCOL_SHA256
    assert manifest["s0"]["logical_sha256"] == m.S0_PINNED["logical_sha256"]
    assert manifest["s0"]["rebuilt_frozen_feature_logical_sha256"] == m.FEATURE_LOGICAL_SHA256
    assert manifest["workers"] <= 8 and manifest["threads_per_worker"] == 1
    doc = json.loads((OUT / "phase3b_checkpoint.json").read_text())
    res = doc["results"]
    assert res["primary_checkpoint"] == 5 and sorted(res["checkpoints"], key=int) == \
        ["3", "5", "10", "20"]
    g = res["gates"]
    assert g["frozen_75_reproduction"]["pass"] and g["isolation_stages_checked_every_fit"]
    assert g["convention_12_vs_13_all_fitted_cells"]
    for k, cells in res["checkpoints"].items():
        for t, c in cells.items():
            cov = c["coverage"]
            assert cov["scored_runs"] + sum(cov["excluded"].values()) == cov["starting_runs"]
            if not c["feasibility"]["feasible"]:
                assert c["result"] is None
                continue
            r = c["result"]
            assert r["model"]["features"] == list(pc.CHECKPOINT_FEATURES)
            assert c["convention_12_vs_13"]["pass"]
            a = r["alarms"]
            assert a["conditional_on_cohort"]["runs"] == cov["scored_runs"]
            assert a["over_starting_runs"]["runs"] == cov["starting_runs"]
            assert r["target_ranking"]["mixed_units"] == cov["mixed_units"]
            assert r["wu_auroc_bootstrap"]["resamples"] == 2000
            assert r["wu_auroc_bootstrap"]["seed"] == 31415
    assert set(res["holm_primary"]["holm_adjusted"]) == {
        t for t, c in res["checkpoints"]["5"].items() if c["feasibility"]["feasible"]}
