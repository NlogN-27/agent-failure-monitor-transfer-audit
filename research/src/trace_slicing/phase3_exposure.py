"""Phase 3A full-sequence exposure audit (post-result exploratory).

Protocol: ``phase3_prep_2026-12-31/PROTOCOL_3A.json`` with ``COMMON.json``.

``N`` is the frozen 100%-progress ``call_count`` (final call count). At 75%
progress the frozen prefix length is ``ceil(0.75 * N)``, which equals ``N`` for
``N <= 3``: such runs expose their full sequence at the primary checkpoint.

This module fits no model and never alters a frozen score, calibrated risk,
threshold or alarm. Sensitivities drop runs, recompute mixed units on the
remaining runs, and re-evaluate the unchanged frozen scores and alarms.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

BINS = ("0", "1", "2", "3", ">=4")
OUTCOMES = ("failure", "success")  # y = 1 failure, y = 0 success
METRICS = ("coverage", "units_lost", "wu_auroc", "fpr", "recall", "precision", "alert_rate")
SENSITIVITIES = {
    "drop_n_le_3": "drop complete runs with 0 <= N <= 3, recompute mixed units",
    "drop_n_1_to_3_keep_zero": "drop complete runs with 1 <= N <= 3, keep N == 0, "
                               "recompute mixed units",
}
CHANGE_TOL = 1e-12


class ExposureAssertionError(RuntimeError):
    """A protocol assertion or a frozen reproduction check failed; stop."""


# -- exposure counts --------------------------------------------------------------------


def exposure_bin(n: np.ndarray) -> np.ndarray:
    """Map final call counts to the protocol bins 0, 1, 2, 3, >=4."""

    n = np.asarray(n, float)
    if np.isnan(n).any() or (n < 0).any() or (n != np.round(n)).any():
        raise ExposureAssertionError("final call count must be a nonnegative integer")
    out = np.empty(len(n), dtype=object)
    for value in range(4):
        out[n == value] = str(value)
    out[n >= 4] = ">=4"
    return out


def check_ceil_identity(n75: np.ndarray, n100: np.ndarray) -> dict[str, int]:
    """Assert ``call_count_75 == ceil(0.75 * call_count_100)`` on rows where both exist."""

    n75, n100 = np.asarray(n75, float), np.asarray(n100, float)
    eligible = ~np.isnan(n75) & ~np.isnan(n100)
    # integer arithmetic: ceil(3N/4) == (3N + 3) // 4 for nonnegative integers
    want = (3 * n100[eligible].astype(np.int64) + 3) // 4
    bad = int((n75[eligible] != want).sum())
    if bad:
        raise ExposureAssertionError(f"{bad} eligible rows break call_count_75 == ceil(.75 N)")
    float_want = np.array([math.ceil(0.75 * v) for v in n100[eligible]])
    if not np.array_equal(float_want, want):
        raise ExposureAssertionError("integer and float ceil(.75 N) disagree")
    return {"eligible_rows": int(eligible.sum()), "violations": 0,
            "rows_missing_either_count": int((~eligible).sum())}


def check_short_feature_agreement(X75: np.ndarray, X100: np.ndarray, n100: np.ndarray,
                                  features: Sequence[str]) -> dict[str, Any]:
    """Assert every feature agrees exactly between 75% and 100% when ``1 <= N <= 3``."""

    n100 = np.asarray(n100, float)
    rows = ~np.isnan(n100) & (n100 >= 1) & (n100 <= 3)
    a, b = X75[rows], X100[rows]
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    if not same.all():
        bad = {f: int((~same[:, j]).sum()) for j, f in enumerate(features)
               if (~same[:, j]).any()}
        raise ExposureAssertionError(f"75/100 feature disagreement for 1<=N<=3: {bad}")
    return {"rows": int(rows.sum()), "features": len(features), "disagreements": 0}


def count_table(families: np.ndarray, y: np.ndarray, bins: np.ndarray,
                mask: np.ndarray) -> dict[str, Any]:
    """Counts of N bins by family and outcome, with family totals and shares."""

    out = {}
    for fam in sorted(set(families[mask])):
        fm = mask & (families == fam)
        row: dict[str, Any] = {}
        for name, lab in (("failure", 1), ("success", 0), ("all", None)):
            om = fm if lab is None else fm & (y == lab)
            row[name] = {b: int((om & (bins == b)).sum()) for b in BINS}
            row[name]["total"] = int(om.sum())
        out[fam] = row
    return out


def exposure_shares(families: np.ndarray, y: np.ndarray, n100: np.ndarray,
                    mask: np.ndarray) -> dict[str, Any]:
    """Primary share (1<=N<=3) and full-exposure shares (N<=3) by family and outcome."""

    n = np.asarray(n100, float)
    short = (n >= 1) & (n <= 3)
    full = n <= 3
    positive = n >= 1
    out = {}
    for fam in sorted(set(families[mask])):
        row = {}
        for name, lab in (("all", None), ("failure", 1), ("success", 0)):
            m = mask & (families == fam) & (True if lab is None else (y == lab))
            mp = m & positive
            row[name] = {
                "runs": int(m.sum()),
                "positive_call_runs": int(mp.sum()),
                "short_1_to_3_runs": int((m & short).sum()),
                "full_exposure_runs": int((m & full).sum()),
                "primary_share_1_to_3_of_all": _ratio((m & short).sum(), m.sum()),
                "full_exposure_share_of_all": _ratio((m & full).sum(), m.sum()),
                "full_exposure_share_of_positive_calls": _ratio((mp & full).sum(), mp.sum()),
            }
        out[fam] = row
    return out


def _ratio(a, b) -> float | None:
    return float(a) / float(b) if b else None


# -- unchanged-score evaluation -----------------------------------------------------------


def sensitivity_keep(n100: np.ndarray, name: str) -> np.ndarray:
    n = np.asarray(n100, float)
    if name == "drop_n_le_3":
        return n >= 4
    if name == "drop_n_1_to_3_keep_zero":
        return (n == 0) | (n >= 4)
    raise KeyError(name)


def remaining_mixed(units: np.ndarray, y: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Rows of ``keep`` whose unit still has a failure and a success among kept rows."""

    seen: dict[Any, set] = defaultdict(set)
    for u, lab in zip(units[keep], y[keep]):
        seen[u].add(int(lab))
    mixed = {u for u, labels in seen.items() if labels == {0, 1}}
    return keep & np.array([u in mixed for u in units], bool)


def unit_credits(scores: np.ndarray, y: np.ndarray, units: np.ndarray,
                 mask: np.ndarray) -> dict[Any, float]:
    """Mixed unit -> mean failure-over-success pair credit (ties 0.5)."""

    groups: dict[Any, list[int]] = defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[units[i]].append(i)
    out = {}
    for u, idx in groups.items():
        s, lab = scores[idx], y[idx]
        f, k = s[lab == 1], s[lab == 0]
        if len(f) and len(k):
            diff = f[:, None] - k[None, :]
            out[u] = float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)
    return out


@dataclass
class ClusterStats:
    """Per-cluster sums from which every metric is a ratio of resampled totals."""

    clusters: list
    runs: np.ndarray
    neg: np.ndarray
    pos: np.ndarray
    fp: np.ndarray
    tp: np.ndarray
    flags: np.ndarray
    mixed_runs: np.ndarray
    mixed_neg: np.ndarray
    mixed_pos: np.ndarray
    mixed_fp: np.ndarray
    mixed_tp: np.ndarray
    mixed_flags: np.ndarray
    units: np.ndarray
    credit: np.ndarray


def cluster_stats(clusters: Sequence, cluster: np.ndarray, unit: np.ndarray, y: np.ndarray,
                  alarm: np.ndarray, scores: np.ndarray, keep: np.ndarray) -> ClusterStats:
    """Sums over the cluster list for the population ``keep`` (mixed units recomputed)."""

    index = {c: i for i, c in enumerate(clusters)}
    k = len(clusters)
    mixed = remaining_mixed(unit, y, keep)
    credits = unit_credits(scores, y, unit, mixed)
    cluster_of_unit = {}
    for u, c in zip(unit[mixed], cluster[mixed]):
        if cluster_of_unit.setdefault(u, c) != c:
            raise ExposureAssertionError(f"unit {u} spans clusters")

    def add(mask):
        out = np.zeros(k)
        np.add.at(out, [index[c] for c in cluster[mask]], 1.0)
        return out

    neg, pos, flag = y == 0, y == 1, alarm.astype(bool)
    units = np.zeros(k)
    credit = np.zeros(k)
    for u, value in credits.items():
        i = index[cluster_of_unit[u]]
        units[i] += 1
        credit[i] += value
    return ClusterStats(
        list(clusters), add(keep), add(keep & neg), add(keep & pos), add(keep & neg & flag),
        add(keep & pos & flag), add(keep & flag), add(mixed), add(mixed & neg),
        add(mixed & pos), add(mixed & neg & flag), add(mixed & pos & flag),
        add(mixed & flag), units, credit)


def _div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    out = np.full(np.broadcast(a, b).shape, np.nan)
    np.divide(a, b, out=out, where=b > 0)
    return out


def metrics(stats: ClusterStats, base: ClusterStats, weights: np.ndarray) -> dict[str, Any]:
    """Metric arrays for cluster multiplicity ``weights`` (shape (R, K) or (K,))."""

    def tot(v):
        return weights @ v

    out = {
        "coverage": _div(tot(stats.runs), tot(base.runs)),
        "mixed_unit_coverage": _div(tot(stats.units), tot(base.units)),
        "units_lost": tot(base.units) - tot(stats.units),
        "mixed_units": tot(stats.units),
        "runs": tot(stats.runs),
        "mixed_unit_runs": tot(stats.mixed_runs),
        "wu_auroc": _div(tot(stats.credit), tot(stats.units)),
    }
    for prefix, (neg, pos, fp, tp, flags, runs) in {
        "all_runs": (stats.neg, stats.pos, stats.fp, stats.tp, stats.flags, stats.runs),
        "mixed_unit_runs": (stats.mixed_neg, stats.mixed_pos, stats.mixed_fp, stats.mixed_tp,
                            stats.mixed_flags, stats.mixed_runs),
    }.items():
        out[f"{prefix}.fpr"] = _div(tot(fp), tot(neg))
        out[f"{prefix}.recall"] = _div(tot(tp), tot(pos))
        out[f"{prefix}.precision"] = _div(tot(tp), tot(flags))
        out[f"{prefix}.alert_rate"] = _div(tot(flags), tot(runs))
    return out


def _scalar(v) -> float | None:
    v = float(v)
    return None if math.isnan(v) else v


def bootstrap_draws(n_clusters: int, resamples: int, seed: int) -> np.ndarray:
    """Cluster multiplicities (R, K) from the frozen draw scheme (seed per family)."""

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(resamples, n_clusters))
    weights = np.zeros((resamples, n_clusters))
    rows = np.repeat(np.arange(resamples), n_clusters)
    np.add.at(weights, (rows, draws.ravel()), 1.0)
    return weights


def _interval(values: np.ndarray) -> dict[str, Any]:
    finite = values[~np.isnan(values)]
    return {"ci95": [float(np.quantile(finite, 0.025)), float(np.quantile(finite, 0.975))]
            if len(finite) else None,
            "undefined_resamples": int(np.isnan(values).sum())}


def compare(base: ClusterStats, sens: ClusterStats, weights: np.ndarray) -> dict[str, Any]:
    """Point values, deltas and joint cluster-bootstrap intervals for changed metrics.

    Each resample draws task clusters once and recomputes both populations on
    them (cross-population resampling of both populations).
    """

    ones = np.ones(len(base.clusters))
    point_b, point_s = metrics(base, base, ones), metrics(sens, base, ones)
    boot_b, boot_s = metrics(base, base, weights), metrics(sens, base, weights)
    out = {}
    for key in point_b:
        b, s = _scalar(point_b[key]), _scalar(point_s[key])
        changed = (b is None) != (s is None) or (
            b is not None and s is not None and abs(s - b) > CHANGE_TOL)
        row: dict[str, Any] = {"baseline": b, "sensitivity": s,
                               "delta": None if b is None or s is None else s - b,
                               "changed": bool(changed)}
        if changed:
            row["sensitivity_bootstrap"] = _interval(boot_s[key])
            row["delta_bootstrap"] = _interval(boot_s[key] - boot_b[key])
        out[key] = row
    return out


def paired_common_units(base_credits: Mapping[Any, float], sens_credits: Mapping[Any, float],
                        cluster_of: Mapping[Any, Any], resamples: int, seed: int
                        ) -> dict[str, Any]:
    """Equal-unit WU-AUROC change on units mixed in both populations (cluster bootstrap)."""

    common = sorted(set(base_credits) & set(sens_credits), key=str)
    if not common:
        return {"units": 0, "feasible": False}
    by_cluster: dict[Any, list[float]] = defaultdict(list)
    for u in common:
        by_cluster[cluster_of[u]].append(sens_credits[u] - base_credits[u])
    clusters = sorted(by_cluster, key=str)
    sums = np.array([sum(by_cluster[c]) for c in clusters])
    sizes = np.array([len(by_cluster[c]) for c in clusters], float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(resamples, len(clusters)))
    stats = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    changed = sum(abs(sens_credits[u] - base_credits[u]) > CHANGE_TOL for u in common)
    return {"feasible": True, "units": len(common), "clusters": len(clusters),
            "units_with_changed_credit": int(changed),
            "baseline_wu_auroc": float(np.mean([base_credits[u] for u in common])),
            "sensitivity_wu_auroc": float(np.mean([sens_credits[u] for u in common])),
            "delta": float(sums.sum() / sizes.sum()),
            "delta_ci95": [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))],
            "resamples": resamples, "seed": seed}


def share_bootstrap(flag: np.ndarray, cluster: np.ndarray, mask: np.ndarray,
                    resamples: int, seed: int) -> dict[str, Any]:
    """Task-cluster bootstrap interval for a run share within one family."""

    clusters = sorted(set(cluster[mask]), key=str)
    index = {c: i for i, c in enumerate(clusters)}
    num, den = np.zeros(len(clusters)), np.zeros(len(clusters))
    np.add.at(den, [index[c] for c in cluster[mask]], 1.0)
    np.add.at(num, [index[c] for c in cluster[mask & flag]], 1.0)
    weights = bootstrap_draws(len(clusters), resamples, seed)
    stats = _div(weights @ num, weights @ den)
    return {"point": float(num.sum() / den.sum()), "clusters": len(clusters),
            **_interval(stats), "resamples": resamples, "seed": seed}
