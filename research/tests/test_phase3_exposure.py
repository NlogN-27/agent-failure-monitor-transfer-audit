from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import phase3_exposure as px

RESEARCH = Path(__file__).resolve().parents[1]


def test_exposure_bins_and_rejects_bad_counts() -> None:
    got = px.exposure_bin(np.array([0, 1, 2, 3, 4, 17]))
    assert got.tolist() == ["0", "1", "2", "3", ">=4", ">=4"]
    for bad in ([np.nan], [-1], [1.5]):
        with pytest.raises(px.ExposureAssertionError):
            px.exposure_bin(np.array(bad))


def test_ceil_identity_holds_and_detects_violation() -> None:
    n100 = np.arange(0, 200, dtype=float)
    n75 = np.array([math.ceil(0.75 * v) for v in n100], float)
    assert (n75[:4] == n100[:4]).all() and n75[4] == 3  # full exposure iff N <= 3
    out = px.check_ceil_identity(np.append(n75, np.nan), np.append(n100, 5))
    assert out == {"eligible_rows": 200, "violations": 0, "rows_missing_either_count": 1}
    n75[10] += 1
    with pytest.raises(px.ExposureAssertionError):
        px.check_ceil_identity(n75, n100)


def test_short_feature_agreement() -> None:
    X100 = np.array([[1.0, np.nan], [2.0, 0.5], [5.0, 0.1]])
    X75 = np.array([[1.0, np.nan], [2.0, 0.5], [4.0, 0.2]])  # N=5 row may differ
    n = np.array([1.0, 2.0, 5.0])
    assert px.check_short_feature_agreement(X75, X100, n, ("a", "b"))["rows"] == 2
    X75[1, 1] = 0.6
    with pytest.raises(px.ExposureAssertionError):
        px.check_short_feature_agreement(X75, X100, n, ("a", "b"))


def test_counts_and_shares_use_both_denominators() -> None:
    fam = np.array(["a"] * 6 + ["b"] * 2, dtype=object)
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    n = np.array([0, 1, 2, 3, 4, 9, 0, 5], float)
    bins = px.exposure_bin(n)
    table = px.count_table(fam, y, bins, np.ones(8, bool))
    assert table["a"]["failure"] == {"0": 1, "1": 0, "2": 1, "3": 0, ">=4": 1, "total": 3}
    assert table["b"]["all"]["total"] == 2
    shares = px.exposure_shares(fam, y, n, np.ones(8, bool))
    a = shares["a"]["all"]
    assert a["primary_share_1_to_3_of_all"] == pytest.approx(3 / 6)
    assert a["full_exposure_share_of_all"] == pytest.approx(4 / 6)
    assert a["full_exposure_share_of_positive_calls"] == pytest.approx(3 / 5)
    assert shares["b"]["all"]["full_exposure_share_of_positive_calls"] == 0.0


def test_sensitivity_masks_and_mixed_units_recomputed() -> None:
    n = np.array([0, 2, 5, 6, 1, 7], float)
    assert px.sensitivity_keep(n, "drop_n_le_3").tolist() == [0, 0, 1, 1, 0, 1]
    assert px.sensitivity_keep(n, "drop_n_1_to_3_keep_zero").tolist() == [1, 0, 1, 1, 0, 1]
    unit = np.array(["u1", "u1", "u1", "u2", "u2", "u2"], dtype=object)
    y = np.array([1, 0, 0, 1, 0, 1])
    keep = px.sensitivity_keep(n, "drop_n_le_3")
    # u1 keeps only a success -> no longer mixed; u2 keeps failure+failure -> lost
    assert not px.remaining_mixed(unit, y, keep).any()
    keep0 = px.sensitivity_keep(n, "drop_n_1_to_3_keep_zero")
    assert px.remaining_mixed(unit, y, keep0).tolist() == [1, 0, 1, 0, 0, 0]


def _toy():
    cluster = np.array(["c1"] * 4 + ["c2"] * 4, dtype=object)
    unit = np.array(["u1", "u1", "u2", "u2", "u3", "u3", "u3", "u4"], dtype=object)
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    score = np.array([0.9, 0.1, 0.2, 0.8, 0.5, 0.5, 0.1, 0.3])
    alarm = np.array([1, 0, 0, 1, 1, 0, 0, 0], bool)
    n = np.array([10, 10, 2, 10, 10, 10, 1, 10], float)
    return cluster, unit, y, score, alarm, n


def test_unchanged_score_metrics_point_values() -> None:
    cluster, unit, y, score, alarm, n = _toy()
    clusters = ["c1", "c2"]
    base = px.cluster_stats(clusters, cluster, unit, y, alarm, score, np.ones(8, bool))
    keep = px.sensitivity_keep(n, "drop_n_le_3")
    sens = px.cluster_stats(clusters, cluster, unit, y, alarm, score, keep)
    ones = np.ones(2)
    b = px.metrics(base, base, ones)
    s = px.metrics(sens, base, ones)
    # baseline credits: u1 1.0, u2 0.0, u3 (0.5 tie + 1.0)/2 = 0.75
    assert float(b["wu_auroc"]) == pytest.approx((1.0 + 0.0 + 0.75) / 3)
    assert float(b["mixed_units"]) == 3
    # sensitivity drops rows 2 and 6: u2 loses its failure, u3 credit -> 0.5
    assert float(s["wu_auroc"]) == pytest.approx((1.0 + 0.5) / 2)
    assert float(s["units_lost"]) == 1
    assert float(s["coverage"]) == pytest.approx(6 / 8)
    assert float(s["all_runs.fpr"]) == pytest.approx(1 / 4)
    assert float(s["all_runs.recall"]) == pytest.approx(2 / 2)
    assert float(s["all_runs.precision"]) == pytest.approx(2 / 3)
    assert float(s["all_runs.alert_rate"]) == pytest.approx(3 / 6)
    assert float(s["mixed_unit_runs"]) == 4
    assert float(s["mixed_unit_runs.fpr"]) == pytest.approx(0 / 2)


def test_joint_bootstrap_is_deterministic_and_marks_changes() -> None:
    cluster, unit, y, score, alarm, n = _toy()
    clusters = ["c1", "c2"]
    base = px.cluster_stats(clusters, cluster, unit, y, alarm, score, np.ones(8, bool))
    sens = px.cluster_stats(clusters, cluster, unit, y, alarm, score,
                            px.sensitivity_keep(n, "drop_n_le_3"))
    w1 = px.bootstrap_draws(2, 200, 31415)
    w2 = px.bootstrap_draws(2, 200, 31415)
    assert np.array_equal(w1, w2) and (w1.sum(axis=1) == 2).all()
    out = px.compare(base, sens, w1)
    assert out["wu_auroc"]["changed"] and "delta_bootstrap" in out["wu_auroc"]
    same = px.compare(base, base, w1)
    assert not any(v["changed"] for v in same.values())
    assert all("delta_bootstrap" not in v for v in same.values())


def test_unit_spanning_clusters_is_rejected() -> None:
    cluster = np.array(["c1", "c2"], dtype=object)
    unit = np.array(["u", "u"], dtype=object)
    with pytest.raises(px.ExposureAssertionError):
        px.cluster_stats(["c1", "c2"], cluster, unit, np.array([1, 0]),
                         np.array([0, 0], bool), np.array([0.1, 0.2]), np.ones(2, bool))


def test_paired_common_units_and_share_bootstrap() -> None:
    out = px.paired_common_units({"u1": 1.0, "u2": 0.5, "u3": 0.0}, {"u1": 1.0, "u2": 0.0},
                                 {"u1": "c1", "u2": "c2", "u3": "c2"}, 100, 31415)
    assert out["units"] == 2 and out["delta"] == pytest.approx(-0.25)
    assert out["units_with_changed_credit"] == 1
    assert px.paired_common_units({"u1": 1.0}, {}, {"u1": "c"}, 10, 1)["feasible"] is False
    flag = np.array([1, 0, 1, 1], bool)
    cl = np.array(["a", "a", "b", "b"], dtype=object)
    s = px.share_bootstrap(flag, cl, np.ones(4, bool), 100, 31415)
    assert s["point"] == pytest.approx(0.75) and s["clusters"] == 2


def test_runner_refuses_overwrite(tmp_path, monkeypatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "run_phase3a_exposure", RESEARCH / "scripts/run_phase3a_exposure.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.os.environ["OMP_NUM_THREADS"] == "1"
    existing = tmp_path / "3A"
    existing.mkdir()
    monkeypatch.setattr(module, "OUT", existing)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        module.preflight()
