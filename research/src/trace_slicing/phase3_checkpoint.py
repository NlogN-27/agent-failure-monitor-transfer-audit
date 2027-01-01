"""Phase 3B: observable fixed-call checkpoint (post-result exploratory).

Protocol: ``phase3_prep_2026-12-31/PROTOCOL_3B.json`` with ``COMMON.json``. This
module holds the model-free pieces: checkpoint features from the S0 placeholder
sequences, the frozen-row reproduction from those sequences, the cohort and
feasibility bookkeeping, operating metrics under both denominators and the
joint cross-population cluster bootstrap. Model fitting reuses the frozen
``failure_transfer_model.outer_fold`` unchanged (grouped partitions, frozen C
grid, source-only calibration and threshold, isolation guard).

Implementation clarifications (fixed before any Phase 3B outcome is computed;
the protocol text does not fix them):

B1. Cohort at checkpoint ``k``: manifest runs with final call count ``N >= k``
    ("runs reaching call k"). Inside it, frozen truncated traces are excluded
    first, then runs with an unnamed call among calls ``1..k`` (an unnamed call
    after ``k`` is not looked at). The remaining runs are the *scored cohort*.
B2. Features: the frozen ``structural_features.features_from_stream`` on the
    first ``k`` calls of the placeholder sequence, as call events with tool
    ``tool_<i>``. Only calls enter tool-identity features, so this equals the
    frozen extractor on the event prefix that ends just after call ``k``.
    ``call_count`` equals ``k`` for every cohort run and is dropped, giving the
    12 remaining frozen primary features in frozen order. The 12-vs-13
    convention is verified numerically: every fitted checkpoint fold is refitted
    with the constant ``call_count`` column added, and C, threshold, target
    scores and target WU-AUROC must agree within the COMMON reproduction
    tolerance; the added coefficient must be 0 within ``atol``.
B3. Sequence validity gate: the same extractor on the frozen progress prefixes
    (``ceil(p * N / 100)`` calls) rebuilds all 25/50/75/100 rows and must give the
    frozen feature-table logical SHA-256.
B4. Feasibility per (k, target), from the scored cohort: source calibration
    rows hold both outcomes; at least two source families keep a fit mixed unit;
    at least 50 target mixed units; at least two target *configurations*, a
    configuration being the 3C ``(dataset, model_key)`` definition with alias
    merge, counted over target mixed-unit runs. A failed gate reports coverage
    only; no model is fitted for that cell and ``k`` never moves.
B5. Rates. "Conditional on cohort": denominators are scored-cohort target
    runs. "Over starting runs": denominators are all manifest target runs;
    runs not reaching ``k``, and reaching runs excluded by B1, raise no alarm.
    Precision is the same under both. Alert volume is the alarm count, also
    reported per starting run. Terminal-at-k share is the share of scored
    cohort runs with ``N == k`` (overall, failures, successes, alarms).
B6. Common support at ``k``: target runs in the scored cohort that are also
    complete at 75% (they carry a frozen 75% primary score in the frozen
    predictions file); its mixed units are the common-support units. Information
    effect: checkpoint minus frozen 75% equal-unit WU-AUROC on those identical
    runs and units (paired task-cluster bootstrap). Population effect: frozen
    75% WU-AUROC on the common-support units minus frozen 75% WU-AUROC on the
    original 75% target units (joint task-cluster bootstrap that resamples the
    family's clusters once and recomputes both populations). Their sum equals
    checkpoint-on-common-support minus frozen original.
B7. Primary contrast (Holm scope, k = 5 only): checkpoint WU-AUROC minus the
    tied call-count reference 0.5, one-sided task-cluster bootstrap p-value of
    ``difference <= 0`` over feasible families. No advantage criterion is
    applied (protocol ``call_count_reference``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import failure_transfer_model as ftm
from . import feature_table as ft
from . import structural_features as sf

FROZEN_FEATURES = tuple(ft.FEATURES)
CHECKPOINT_FEATURES = tuple(f for f in FROZEN_FEATURES if f != "call_count")
EXCLUSIONS = ("not_reaching", "truncated", "name_missing_first_k")


class CheckpointError(RuntimeError):
    """A Phase 3B invariant failed; nothing may be fitted or written."""


# -- features ---------------------------------------------------------------------------


def _call_events(sequence: Sequence[int | None]) -> list[sf.OperationEvent]:
    return [sf.OperationEvent("call", None if k is None else f"tool_{k}") for k in sequence]


def prefix_values(sequence: Sequence[int | None], calls: int) -> dict[str, float | None]:
    """The 13 frozen primary features of the first ``calls`` calls."""

    row = sf.features_from_stream(_call_events(sequence[:calls]), 0)
    return {name: row.core.get(name) for name in FROZEN_FEATURES}


def status_at(seq_row: Mapping[str, Any], k: int) -> str | None:
    """``None`` for a scored cohort run, else the B1 exclusion reason."""

    if seq_row["final_call_count"] < k:
        return "not_reaching"
    if seq_row["truncated"]:
        return "truncated"
    if any(t is None for t in seq_row["placeholder_sequence"][:k]):
        return "name_missing_first_k"
    return None


def checkpoint_row(seq_row: Mapping[str, Any], k: int) -> tuple[str | None, dict | None]:
    status = status_at(seq_row, k)
    if status is not None:
        return status, None
    values = prefix_values(seq_row["placeholder_sequence"], k)
    if values["call_count"] != float(k) or any(v is None for v in values.values()):
        raise CheckpointError(f"{seq_row['run_id']}: checkpoint {k} features undefined")
    return None, values


def frozen_rows_from_sequence(seq_row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The four frozen feature-table rows rebuilt from one sequence row (B3)."""

    n, out = seq_row["final_call_count"], []
    for p in ft.PROGRESS_LEVELS:
        row: dict[str, Any] = {"run_id": seq_row["run_id"], "progress": p}
        if seq_row["truncated"]:
            row.update(dict.fromkeys(FROZEN_FEATURES))
            row["unavailable_reason"] = "trace_truncated"
        else:
            keep = -(-p * n // 100)
            values = prefix_values(seq_row["placeholder_sequence"], keep)
            row.update({k: None if v is None else float(v) for k, v in values.items()})
            missing = any(v is None for v in values.values())
            row["unavailable_reason"] = "tool_name_missing" if missing else None
        out.append(row)
    return out


def rebuilt_feature_logical_sha256(seq_rows: Sequence[Mapping[str, Any]]) -> str:
    rows = [r for s in seq_rows for r in frozen_rows_from_sequence(s)]
    rows.sort(key=lambda r: (r["run_id"], r["progress"]))
    return ft.logical_sha256(rows)


def checkpoint_matrix(seq_by_run: Mapping[str, Mapping[str, Any]], run_ids: Sequence[str],
                      k: int, columns: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(n, d) matrix with NaN rows outside the scored cohort, and the status array."""

    X = np.full((len(run_ids), len(columns)), np.nan)
    status = np.empty(len(run_ids), dtype=object)
    for i, rid in enumerate(run_ids):
        st, values = checkpoint_row(seq_by_run[rid], k)
        status[i] = st
        if values is not None:
            X[i] = [values[c] for c in columns]
    return X, status


def with_matrix(data: ftm.Data, k: int, X: np.ndarray, features: Sequence[str]) -> ftm.Data:
    """The frozen ``Data`` with one checkpoint matrix keyed by ``k`` (outcomes untouched)."""

    return ftm.Data(data.run_id, data.dataset, data.family, data.unit, data.cluster,
                    data.partition, data.fold, data.y, {k: X}, tuple(features),
                    data.model_key, data.flags)


# -- cohort and feasibility -------------------------------------------------------------


def coverage(data: ftm.Data, status: np.ndarray, final_n: np.ndarray, k: int,
             target: str, configuration: np.ndarray) -> dict[str, Any]:
    """Counts of the starting, reaching and scored target runs (labels: counts only)."""

    t = data.family == target
    scored = t & np.array([s is None for s in status])
    y = data.y
    mixed = ftm.mixed_units(data.unit, y, scored)
    in_mixed = scored & np.isin(data.unit, list(mixed))
    reasons = Counter(s for s in status[t] if s is not None)
    start = int(t.sum())
    reaching = int((t & (final_n >= k)).sum())
    return {
        "starting_runs": start,
        "starting_failures": int(y[t].sum()),
        "starting_successes": int((t & (y == 0)).sum()),
        "reaching_runs": reaching,
        "reaching_share": reaching / start if start else None,
        "excluded": {r: int(reasons.get(r, 0)) for r in EXCLUSIONS},
        "scored_runs": int(scored.sum()),
        "scored_share_of_starting": int(scored.sum()) / start if start else None,
        "scored_failures": int(y[scored].sum()),
        "scored_successes": int((scored & (y == 0)).sum()),
        "scored_units": len(set(data.unit[scored])),
        "mixed_units": len(mixed),
        "mixed_unit_runs": int(in_mixed.sum()),
        "mixed_unit_clusters": len(set(data.cluster[in_mixed])),
        "configurations_scored": len(set(configuration[scored])),
        "configurations_mixed": len(set(configuration[in_mixed])),
        "terminal_at_k": terminal_share(final_n, k, scored, y),
    }


def terminal_share(final_n: np.ndarray, k: int, rows: np.ndarray, y: np.ndarray,
                   alarm: np.ndarray | None = None) -> dict[str, Any]:
    term = final_n == k

    def share(m: np.ndarray) -> float | None:
        return float(term[m].mean()) if m.any() else None

    out = {"runs": int((rows & term).sum()), "share": share(rows),
           "share_failures": share(rows & (y == 1)), "share_successes": share(rows & (y == 0))}
    if alarm is not None:
        out["share_alarms"] = share(rows & alarm)
    return out


def feasibility(data: ftm.Data, k: int, target: str, configuration: np.ndarray,
                spec: Mapping[str, Any]) -> dict[str, Any]:
    """The protocol gates (B4); ``feasible`` is their conjunction."""

    ok = ftm.complete(data, k)
    src = ok & (data.family != target)
    cal = src & (data.partition == "calibration")
    cal_outcomes = sorted(set(data.y[cal].tolist()))
    fit = src & (data.partition == "fit")
    fams = sorted(f for f in set(data.family[fit])
                  if ftm.mixed_units(data.unit, data.y, fit & (data.family == f)))
    tgt = ok & (data.family == target)
    mixed = ftm.mixed_units(data.unit, data.y, tgt)
    configs = sorted(set(configuration[tgt & np.isin(data.unit, list(mixed))]))
    checks = {
        "calibration_both_outcomes": {"value": cal_outcomes,
                                      "pass": cal_outcomes == [0, 1]
                                      or not spec["calibration_must_have_both_outcomes"]},
        "source_families_with_fit_mixed_units": {
            "value": fams, "min": spec["source_families_with_fit_mixed_units_min"],
            "pass": len(fams) >= spec["source_families_with_fit_mixed_units_min"]},
        "target_mixed_units": {"value": len(mixed), "min": spec["target_mixed_units_min"],
                               "pass": len(mixed) >= spec["target_mixed_units_min"]},
        "target_configurations": {"value": len(configs), "min": spec["target_configurations_min"],
                                  "pass": len(configs) >= spec["target_configurations_min"]},
    }
    return {"feasible": all(c["pass"] for c in checks.values()), "checks": checks,
            "failed_action": spec["failed_family_action"]}


# -- operating metrics ------------------------------------------------------------------


def alarm_metrics(alarm: np.ndarray, y: np.ndarray, scored: np.ndarray, start: np.ndarray
                  ) -> dict[str, Any]:
    """FPR, recall, precision and alert volume under both denominators (B5)."""

    if (alarm & ~scored).any():
        raise CheckpointError("an alarm outside the scored cohort")

    def rate(num: np.ndarray, den: np.ndarray) -> float | None:
        return float(num.sum() / den.sum()) if den.any() else None

    alerts = int((alarm & start).sum())
    tp = alarm & start & (y == 1)
    fp = alarm & start & (y == 0)
    out = {"alert_volume": alerts, "true_alarms": int(tp.sum()), "false_alarms": int(fp.sum()),
           "precision": float(tp.sum() / alerts) if alerts else None}
    for name, den in (("conditional_on_cohort", scored & start), ("over_starting_runs", start)):
        out[name] = {"runs": int(den.sum()), "failures": int((den & (y == 1)).sum()),
                     "successes": int((den & (y == 0)).sum()),
                     "fpr": rate(fp, den & (y == 0)), "recall": rate(tp, den & (y == 1)),
                     "alert_rate": rate(alarm & den, den)}
    return out


# -- common support and bootstraps ------------------------------------------------------


def joint_cluster_bootstrap(a: Mapping[Any, tuple[float, int]], b: Mapping[Any, tuple[float, int]],
                            cluster_of: Mapping[Any, Any], *, resamples: int, seed: int
                            ) -> dict[str, Any]:
    """Equal-unit mean of ``a`` minus that of ``b`` on possibly different unit sets.

    The clusters of both populations are resampled once per draw and both means
    are recomputed from that draw; a draw with no unit of either population is
    dropped and counted.
    """

    clusters = sorted({cluster_of[u] for u in list(a) + list(b)}, key=str)
    index = {c: i for i, c in enumerate(clusters)}
    sums = np.zeros((2, len(clusters)))
    sizes = np.zeros((2, len(clusters)))
    for j, credits in enumerate((a, b)):
        for u, (credit, _) in credits.items():
            sums[j, index[cluster_of[u]]] += credit
            sizes[j, index[cluster_of[u]]] += 1
    if not sizes[0].sum() or not sizes[1].sum():
        raise CheckpointError("joint bootstrap needs units in both populations")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(resamples, len(clusters)))
    sa, na = sums[0][draws].sum(axis=1), sizes[0][draws].sum(axis=1)
    sb, nb = sums[1][draws].sum(axis=1), sizes[1][draws].sum(axis=1)
    valid = (na > 0) & (nb > 0)
    stats = sa[valid] / na[valid] - sb[valid] / nb[valid]
    point = float(sums[0].sum() / sizes[0].sum() - sums[1].sum() / sizes[1].sum())
    return {"point": point,
            "ci95": [float(np.quantile(stats, 0.025)), float(np.quantile(stats, 0.975))],
            "p_one_sided_le_zero": float(np.mean(stats <= 0.0)),
            "p_one_sided_ge_zero": float(np.mean(stats >= 0.0)),
            "clusters": len(clusters), "units_a": len(a), "units_b": len(b),
            "dropped_draws": int((~valid).sum()), "resamples": resamples, "seed": seed}


def paired_cluster_bootstrap(a: Mapping[Any, tuple[float, int]], b: Mapping[Any, tuple[float, int]],
                             cluster_of: Mapping[Any, Any], *, resamples: int, seed: int
                             ) -> dict[str, Any]:
    """Frozen paired task-cluster bootstrap of ``a - b`` on identical units."""

    return ftm.cluster_bootstrap(a, cluster_of, other=b, resamples=resamples, seed=seed)


def versus_constant(credits: Mapping[Any, tuple[float, int]], cluster_of: Mapping[Any, Any],
                    value: float, *, resamples: int, seed: int) -> dict[str, Any]:
    """WU-AUROC minus a constant reference (B7) with the frozen paired bootstrap."""

    ref = {u: (value, n) for u, (_, n) in credits.items()}
    return ftm.cluster_bootstrap(credits, cluster_of, other=ref, resamples=resamples, seed=seed)


def common_support(scores_k: np.ndarray, frozen_score: np.ndarray, data: ftm.Data,
                   scored: np.ndarray, target: str, cluster_of: Mapping[Any, Any], *,
                   resamples: int, seed: int) -> dict[str, Any]:
    """Information and population effects (B6)."""

    t = data.family == target
    original = t & ~np.isnan(frozen_score)
    support = scored & original
    y, units = data.y, data.unit
    frozen_original = ftm.unit_credits(frozen_score, y, units, original)
    frozen_support = ftm.unit_credits(frozen_score, y, units, support)
    ckpt_support = ftm.unit_credits(scores_k, y, units, support)
    if set(frozen_support) != set(ckpt_support):
        raise CheckpointError("common-support units differ between scores")
    if not set(frozen_support) <= set(frozen_original):
        raise CheckpointError("common-support units are not original units")

    def mean(c):
        return float(np.mean([v for v, _ in c.values()])) if c else None

    out = {
        "support_runs": int(support.sum()), "original_runs": int(original.sum()),
        "scored_runs_without_frozen_score": int((scored & t & ~original).sum()),
        "support_units": len(frozen_support), "original_units": len(frozen_original),
        "wu_auroc": {"checkpoint_on_support": mean(ckpt_support),
                     "frozen75_on_support": mean(frozen_support),
                     "frozen75_original": mean(frozen_original)},
    }
    if not frozen_support:
        out["available"] = False
        return out
    out["available"] = True
    out["information_effect"] = paired_cluster_bootstrap(
        ckpt_support, frozen_support, cluster_of, resamples=resamples, seed=seed)
    out["population_effect"] = joint_cluster_bootstrap(
        frozen_support, frozen_original, cluster_of, resamples=resamples, seed=seed)
    total = out["wu_auroc"]["checkpoint_on_support"] - out["wu_auroc"]["frozen75_original"]
    parts = out["information_effect"]["point"] + out["population_effect"]["point"]
    if not math.isclose(total, parts, rel_tol=0, abs_tol=1e-12):
        raise CheckpointError("information + population effects do not sum to the total")
    out["total_on_support_minus_frozen_original"] = total
    return out


def unit_clusters(data: ftm.Data) -> dict[Any, Any]:
    out: dict[Any, Any] = {}
    for u, c in zip(data.unit, data.cluster):
        if out.setdefault(u, c) != c:
            raise CheckpointError(f"unit {u} spans clusters")
    return out


def close(a: Any, b: Any, rtol: float, atol: float) -> bool:
    """Recursive numeric comparison (COMMON reproduction tolerance)."""

    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(close(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None \
            or isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))


def arrays_close(a: np.ndarray, b: np.ndarray, rtol: float, atol: float) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
