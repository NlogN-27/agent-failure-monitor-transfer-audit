"""Phase 3D: source-only worst-family threshold (post-result exploratory).

Protocol
    ``phase3_prep_2026-12-31/PROTOCOL_3D.json`` with ``COMMON.json``. Nothing here
    can alter the original ``no_signal`` branch, primary feature set, frozen
    thresholds or claims.

Order of work
    The four frozen 75%-progress outer folds are refitted with the unchanged
    ``ftm.outer_fold`` and verified with the unchanged
    ``source_eval_operating_audit.verify_all`` (``manuscript_analysis.verify_fold``
    plus rebuilt-mask checks) before any threshold is derived. The scorer and the
    calibration map of every fold are used exactly as refitted; only the alert
    threshold changes.

Selection
    Candidates are the unique calibrated risks of the successful source-calibration
    runs plus ``nextafter`` above their maximum, exactly the frozen
    ``ftm.select_threshold`` candidate set; alert means ``risk >= t`` (frozen tie
    convention). Inside each source calibration family the false-alarm share is
    computed under the primary weighting (equal strict unit, then equal run within
    unit) or the secondary weighting (equal run). The selected threshold is the
    smallest candidate whose share is ``<= 0.10 + 1e-12`` in every source
    calibration family. No other ceiling is examined.

Evaluation
    The unchanged frozen threshold and the worst-source thresholds are applied with
    the same calibrated risk to the unused source-evaluation runs and to all and
    mixed-unit runs of the held-out target family. Paired bootstraps hold every
    threshold fixed and resample task clusters (within source family for source
    evaluation; within the target family for the target), so both policies are
    always scored on the same draw.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import failure_transfer_model as ftm
from . import manuscript_analysis as ma
from . import source_eval_operating_audit as soea

STUDY = "3D"
STATUS = "post-result exploratory"
PROGRESS = 75
CEILING = 0.10
TOLERANCE = 1e-12
MIN_CALIBRATION_SUCCESSES = 50
RESAMPLES = 2000
SEED = 31415
OUT_DIR = "reports/phase3/3D"
JSON_NAME = "phase3d_worst_source_threshold.json"
MD_NAME = "phase3d_worst_source_threshold.md"
MANIFEST_NAME = "MANIFEST.json"
OUTPUT_NAMES = (JSON_NAME, MD_NAME, MANIFEST_NAME)
SCHEMES = ("primary", "secondary")
SCHEME_TEXT = {"primary": "within-family equal unit, then equal run within unit",
               "secondary": "within-family equal run"}
POLICIES = ("unchanged", "worst_source_primary", "worst_source_secondary")
CONTRASTS = ("worst_source_primary", "worst_source_secondary")
QUANTILES = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0)
PROTOCOL_EXPECT = {
    "study": "3D", "fpr_ceiling": 0.1, "tolerance": 1e-12, "no_ceiling_sweep": True,
    "candidate_set": "unique calibrated risks plus nextafter candidates",
    "primary_weighting": "equal unit, then equal run within each source family",
    "secondary_weighting": "equal run within each source family",
    "selection": "smallest threshold satisfying the ceiling in every source calibration family",
    "feasibility": "each source calibration family has at least 50 successful runs",
}

ReproductionError = ma.ReproductionError


class ProtocolError(RuntimeError):
    """The protocol or an input differs from what this implementation encodes."""


def check_protocol(protocol: Mapping[str, Any], common: Mapping[str, Any]) -> None:
    bad = [k for k, v in PROTOCOL_EXPECT.items() if protocol.get(k) != v]
    if bad:
        raise ProtocolError(f"PROTOCOL_3D fields differ from implementation: {bad}")
    u = common["uncertainty"]
    if (u["bootstrap_resamples"], u["bootstrap_seed"]) != (RESAMPLES, SEED):
        raise ProtocolError("COMMON bootstrap settings differ from implementation")
    if STUDY not in common["scope"]:
        raise ProtocolError("3D not in COMMON scope")


# -- selection ------------------------------------------------------------------------


def candidates(risk: np.ndarray) -> np.ndarray:
    """Frozen candidate set: unique risks plus nextafter above the maximum."""

    values = np.unique(np.asarray(risk, float))
    if len(values) == 0:
        raise ValueError("no successful calibration runs")
    return np.append(values, math.nextafter(float(values[-1]), math.inf))


def within_family_weights(units: np.ndarray, scheme: str) -> np.ndarray:
    """Normalised run weights inside one family (sum 1)."""

    units = np.asarray(units, dtype=object)
    n = len(units)
    if n == 0:
        return np.zeros(0)
    if scheme == "secondary":
        return np.full(n, 1.0 / n)
    if scheme != "primary":
        raise ValueError(scheme)
    w = np.zeros(n)
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        groups[u].append(i)
    for idx in groups.values():
        w[idx] = 1.0 / len(groups) / len(idx)
    return w / w.sum()


def exceed_share(risk: np.ndarray, w: np.ndarray, cands: np.ndarray) -> np.ndarray:
    """Weighted share of ``risk >= t`` for every candidate ``t`` (vectorised)."""

    order = np.argsort(risk, kind="stable")
    r, ww = np.asarray(risk, float)[order], np.asarray(w, float)[order]
    suffix = np.append(np.cumsum(ww[::-1])[::-1], 0.0)
    return suffix[np.searchsorted(r, cands, side="left")]


def direct_share(risk: np.ndarray, w: np.ndarray, t: float) -> float:
    """The frozen summation, ``w[risk >= t].sum()`` with ``w`` normalised."""

    w = np.asarray(w, float) / np.sum(w)
    return float(w[np.asarray(risk) >= t].sum())


def select_worst_source(risk: np.ndarray, units: np.ndarray, families: np.ndarray,
                        scheme: str, *, ceiling: float = CEILING,
                        tolerance: float = TOLERANCE) -> dict[str, Any]:
    """Smallest candidate with within-family FPR <= ceiling in every family.

    ``risk``, ``units`` and ``families`` are the successful source-calibration runs.
    The vectorised scan is confirmed with the frozen direct summation at the chosen
    candidate and at the one before it.
    """

    risk = np.asarray(risk, float)
    units, families = np.asarray(units, dtype=object), np.asarray(families, dtype=object)
    cands = candidates(risk)
    fams = sorted(set(families.tolist()), key=str)
    weights = {f: within_family_weights(units[families == f], scheme) for f in fams}
    shares = {f: exceed_share(risk[families == f], weights[f], cands) for f in fams}
    ok = np.all(np.vstack([shares[f] <= ceiling + tolerance for f in fams]), axis=0)
    if not ok.any():
        raise AssertionError("unreachable: top candidate flags nothing")
    k = int(np.argmax(ok))
    t = float(cands[k])

    def all_ok(tt: float) -> bool:
        return all(direct_share(risk[families == f], weights[f], tt) <= ceiling + tolerance
                   for f in fams)

    if not all_ok(t) or (k > 0 and all_ok(float(cands[k - 1]))):
        raise ReproductionError(f"{scheme}: vectorised and direct selection disagree")
    per_family = {}
    for f in fams:
        own = int(np.argmax(shares[f] <= ceiling + tolerance))
        per_family[f] = {
            "successes": int((families == f).sum()),
            "units": len(set(units[families == f].tolist())),
            "achieved_false_alarm_rate": direct_share(risk[families == f], weights[f], t),
            "own_smallest_threshold": float(cands[own]),
        }
    binding = sorted(f for f in fams if per_family[f]["own_smallest_threshold"] == t)
    return {"scheme": scheme, "weighting": SCHEME_TEXT[scheme], "threshold": t,
            "candidate_index": k, "candidates": int(len(cands)),
            "binding_families": binding, "per_family": per_family,
            "worst_achieved_false_alarm_rate":
                max(v["achieved_false_alarm_rate"] for v in per_family.values())}


def feasibility(families: np.ndarray) -> dict[str, Any]:
    fams = np.asarray(families, dtype=object)
    counts = {f: int((fams == f).sum()) for f in sorted(set(fams.tolist()), key=str)}
    return {"minimum_successes": MIN_CALIBRATION_SUCCESSES, "successes": counts,
            "feasible": bool(counts) and min(counts.values()) >= MIN_CALIBRATION_SUCCESSES}


# -- point metrics ------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def _unit_mean(values: np.ndarray, units: np.ndarray) -> float | None:
    """Equal-unit, equal-run-within-unit mean."""

    if len(values) == 0:
        return None
    groups: dict[Any, list[float]] = defaultdict(list)
    for v, u in zip(values, units):
        groups[u].append(float(v))
    return float(np.mean([np.mean(g) for g in groups.values()]))


def family_metrics(alarm: np.ndarray, y: np.ndarray, units: np.ndarray) -> dict[str, Any]:
    """One family's counts and rates under both within-family weightings."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    units = np.asarray(units, dtype=object)
    c = ma.confusion(alarm, y)
    neg, pos = y == 0, y == 1
    alerts = c["tp"] + c["fp"]
    return {
        "runs": int(len(y)), "successes": int(neg.sum()), "failures": int(pos.sum()),
        "units": len(set(units.tolist())), "confusion": c, "alerts": int(alerts),
        "no_alerts": alerts == 0,
        "secondary": {"false_alarm_rate": _ratio(c["fp"], c["fp"] + c["tn"]),
                      "recall": _ratio(c["tp"], c["tp"] + c["fn"]),
                      "precision": _ratio(c["tp"], alerts),
                      "alert_rate": _ratio(alerts, len(y))},
        "primary": {"false_alarm_rate": _unit_mean(alarm[neg], units[neg]),
                    "recall": _unit_mean(alarm[pos], units[pos]),
                    "alert_rate": _unit_mean(alarm, units)},
    }


def set_metrics(alarm: np.ndarray, y: np.ndarray, units: np.ndarray,
                families: np.ndarray) -> dict[str, Any]:
    """Per-family metrics, worst family and aggregates for one run set and policy."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    units, families = np.asarray(units, dtype=object), np.asarray(families, dtype=object)
    fams = sorted(set(families.tolist()), key=str)
    by = {f: family_metrics(alarm[families == f], y[families == f], units[families == f])
          for f in fams}
    pooled = family_metrics(alarm, y, units)
    out: dict[str, Any] = {"by_family": by, "pooled_runs": {
        k: pooled[k] for k in ("runs", "successes", "failures", "confusion", "alerts",
                               "no_alerts")} | {"rates": pooled["secondary"]}}
    for scheme in SCHEMES:
        fpr = {f: by[f][scheme]["false_alarm_rate"] for f in fams}
        defined = {f: v for f, v in fpr.items() if v is not None}
        worst = max(defined, key=lambda f: (defined[f], f)) if defined else None
        mean = lambda key: (lambda vals: float(np.mean(vals)) if vals else None)(  # noqa: E731
            [by[f][scheme][key] for f in fams if by[f][scheme][key] is not None])
        out[scheme] = {"worst_family": worst,
                       "worst_family_false_alarm_rate": defined.get(worst),
                       "equal_family_false_alarm_rate": mean("false_alarm_rate"),
                       "equal_family_recall": mean("recall"),
                       "equal_family_alert_rate": mean("alert_rate")}
    return out


def score_distribution(risk: np.ndarray, y: np.ndarray, families: np.ndarray,
                       thresholds: Mapping[str, float]) -> dict[str, Any]:
    """Calibrated-risk quantiles by family and outcome, and shares at each threshold."""

    risk, y = np.asarray(risk, float), np.asarray(y, int)
    families = np.asarray(families, dtype=object)
    out = {}
    for f in sorted(set(families.tolist()), key=str):
        out[f] = {}
        for name, lab in (("success", 0), ("failure", 1)):
            r = risk[(families == f) & (y == lab)]
            out[f][name] = {
                "runs": int(len(r)),
                "mean": float(r.mean()) if len(r) else None,
                "quantiles": {f"{q:g}": float(np.quantile(r, q)) for q in QUANTILES}
                if len(r) else None,
                "share_at_or_above": {p: float((r >= t).mean()) if len(r) else None
                                      for p, t in thresholds.items()}}
    return out


# -- paired bootstrap ------------------------------------------------------------------


def cluster_sums(alarms: Mapping[str, np.ndarray], y: np.ndarray, units: np.ndarray,
                 clusters: np.ndarray) -> dict[str, Any]:
    """Per-cluster sufficient statistics shared by every policy."""

    y = np.asarray(y, int)
    units, clusters = np.asarray(units, dtype=object), np.asarray(clusters, dtype=object)
    names = sorted(set(clusters.tolist()), key=str)
    index = {c: i for i, c in enumerate(names)}
    unit_cluster: dict[Any, Any] = {}
    for u, c in zip(units, clusters):
        if unit_cluster.setdefault(u, c) != c:
            raise ValueError(f"unit {u} spans clusters")
    k = len(names)
    t: dict[str, Any] = {"clusters": names, "neg": np.zeros(k), "pos": np.zeros(k),
                         "neg_units": np.zeros(k), "pos_units": np.zeros(k),
                         "all_units": np.zeros(k)}
    unit_rows: dict[Any, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        unit_rows[u].append(i)
    for p in alarms:
        for key in ("fp", "tp", "neg_share", "pos_share", "all_share"):
            t[f"{p}.{key}"] = np.zeros(k)
    for u, idx in unit_rows.items():
        i = index[unit_cluster[u]]
        lab = y[idx]
        n_neg, n_pos = int((lab == 0).sum()), int((lab == 1).sum())
        t["neg"][i] += n_neg
        t["pos"][i] += n_pos
        t["neg_units"][i] += n_neg > 0
        t["pos_units"][i] += n_pos > 0
        t["all_units"][i] += 1
        for p, a in alarms.items():
            a = np.asarray(a, bool)[idx]
            fp, tp = int((a & (lab == 0)).sum()), int((a & (lab == 1)).sum())
            t[f"{p}.fp"][i] += fp
            t[f"{p}.tp"][i] += tp
            if n_neg:
                t[f"{p}.neg_share"][i] += fp / n_neg
            if n_pos:
                t[f"{p}.pos_share"][i] += tp / n_pos
            t[f"{p}.all_share"][i] += a.mean()
    return t


def _nr(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.asarray(num, float), np.asarray(den, float)
    out = np.full(num.shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _family_stats(s: Mapping[str, np.ndarray], policies: Sequence[str]) -> dict[str, Any]:
    out = {}
    for p in policies:
        fp, tp = s[f"{p}.fp"], s[f"{p}.tp"]
        out[p] = {
            "secondary.false_alarm_rate": _nr(fp, s["neg"]),
            "secondary.recall": _nr(tp, s["pos"]),
            "secondary.precision": _nr(tp, fp + tp),
            "secondary.alert_rate": _nr(fp + tp, s["neg"] + s["pos"]),
            "alerts": fp + tp,
            "primary.false_alarm_rate": _nr(s[f"{p}.neg_share"], s["neg_units"]),
            "primary.recall": _nr(s[f"{p}.pos_share"], s["pos_units"]),
            "primary.alert_rate": _nr(s[f"{p}.all_share"], s["all_units"]),
        }
    return out


def _nanmean_rows(stack: np.ndarray) -> np.ndarray:
    defined = ~np.isnan(stack)
    count = defined.sum(axis=0)
    total = np.where(defined, stack, 0.0).sum(axis=0)
    return _nr(total, count)


def _nanmax_rows(stack: np.ndarray) -> np.ndarray:
    defined = ~np.isnan(stack)
    out = np.where(defined, stack, -np.inf).max(axis=0)
    return np.where(defined.any(axis=0), out, np.nan)


def _aggregate(sums: Mapping[str, Mapping[str, np.ndarray]], fams: Sequence[str],
               policies: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
    per = {f: _family_stats(sums[f], policies) for f in fams}
    pooled_keys = ["neg", "pos"] + [f"{p}.{k}" for p in policies for k in ("fp", "tp")]
    pooled = {k: sum(sums[f][k] for f in fams) for k in pooled_keys}
    out = {}
    for p in policies:
        fp, tp = pooled[f"{p}.fp"], pooled[f"{p}.tp"]
        d = {"pooled.false_alarm_rate": _nr(fp, pooled["neg"]),
             "pooled.recall": _nr(tp, pooled["pos"]),
             "pooled.precision": _nr(tp, fp + tp),
             "pooled.alert_rate": _nr(fp + tp, pooled["neg"] + pooled["pos"]),
             "pooled.alerts": fp + tp}
        for scheme in SCHEMES:
            fpr = np.vstack([per[f][p][f"{scheme}.false_alarm_rate"] for f in fams])
            d[f"{scheme}.worst_family_false_alarm_rate"] = _nanmax_rows(fpr)
            d[f"{scheme}.equal_family_false_alarm_rate"] = _nanmean_rows(fpr)
            d[f"{scheme}.equal_family_recall"] = _nanmean_rows(
                np.vstack([per[f][p][f"{scheme}.recall"] for f in fams]))
        for f in fams:
            for key, v in per[f][p].items():
                d[f"family.{f}.{key}"] = v
        out[p] = d
    return out


def _interval(point: float, values: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(values)
    return {"point": None if math.isnan(point) else float(point),
            "ci95": [float(np.quantile(values[ok], 0.025)),
                     float(np.quantile(values[ok], 0.975))] if ok.any() else None,
            "undefined_resamples": int((~ok).sum())}


def _p_two_sided(values: np.ndarray) -> float | None:
    v = values[~np.isnan(values)]
    if not len(v):
        return None
    if np.all(v == 0):
        return 1.0
    return float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())))


def paired_bootstrap(alarms: Mapping[str, np.ndarray], y: np.ndarray, units: np.ndarray,
                     clusters: np.ndarray, families: np.ndarray, *, resamples: int = RESAMPLES,
                     seed: int = SEED) -> dict[str, Any]:
    """Task-cluster bootstrap within family, all policies on the same draws.

    One ``default_rng(seed)`` draws families in sorted order. Thresholds are fixed;
    drawn unit copies count as separate units. Differences are policy minus
    ``unchanged``.
    """

    policies = list(alarms)
    families = np.asarray(families, dtype=object)
    soea.check_clusters_within_families(np.asarray(clusters, dtype=object), families)
    fams = sorted(set(families.tolist()), key=str)
    if not fams:
        raise ValueError("no runs")
    rng = np.random.default_rng(seed)
    point_sums, boot_sums, sizes = {}, {}, {}
    for f in fams:
        m = families == f
        table = cluster_sums({p: np.asarray(a)[m] for p, a in alarms.items()},
                             np.asarray(y)[m], np.asarray(units, dtype=object)[m],
                             np.asarray(clusters, dtype=object)[m])
        k = len(table["clusters"])
        draws = rng.integers(0, k, size=(resamples, k))
        keys = [key for key in table if key != "clusters"]
        point_sums[f] = {key: np.array([table[key].sum()]) for key in keys}
        boot_sums[f] = {key: table[key][draws].sum(axis=1) for key in keys}
        sizes[f] = {"clusters": k, "runs": int(m.sum())}
    point = _aggregate(point_sums, fams, policies)
    boot = _aggregate(boot_sums, fams, policies)
    out: dict[str, Any] = {"resamples": resamples, "seed": seed, "families": sizes,
                           "unit": "task cluster", "within": "family",
                           "conditional_on": "fixed thresholds and frozen calibration map",
                           "interval": "percentile 2.5/97.5, numpy.quantile linear",
                           "policies": {}, "paired_differences": {}}
    for p in policies:
        out["policies"][p] = {k: _interval(float(point[p][k][0]), boot[p][k])
                              for k in point[p]}
    for p in policies:
        if p == "unchanged":
            continue
        out["paired_differences"][f"{p}_minus_unchanged"] = {
            k: {**_interval(float(point[p][k][0] - point["unchanged"][k][0]),
                            boot[p][k] - boot["unchanged"][k]),
                "p_two_sided": _p_two_sided(boot[p][k] - boot["unchanged"][k])}
            for k in point[p]}
    return out


# -- per fold ------------------------------------------------------------------------


def fold_masks(data: ftm.Data, target: str) -> dict[str, np.ndarray]:
    m = soea.masks(data, target)
    mixed = ftm.mixed_units(data.unit, data.y, m["target"])
    m["target_mixed"] = m["target"] & np.isin(data.unit, list(mixed))
    return m


def derive_fold(data: ftm.Data, target: str, fold: Mapping[str, Any], *,
                resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Worst-source thresholds and their evaluation for one verified outer fold."""

    m = fold_masks(data, target)
    risk = soea.fold_risk(fold)
    unchanged = float(fold["threshold"])
    cal_ok = m["source_calibration"] & (data.y == 0)
    # Frozen convention reproduces the frozen threshold on the same candidate set.
    again = ftm.select_threshold(risk[cal_ok], ftm.run_weights(data.unit[cal_ok],
                                                               data.family[cal_ok]))
    if again != unchanged:
        raise ReproductionError(f"{target}: frozen threshold not reproduced ({again!r})")
    feas = feasibility(data.family[cal_ok])
    base = {"status": STATUS, "held_out_family": target, "C": fold["C"],
            "calibration": dict(fold["calibration"]), "feasibility": feas,
            "unchanged_threshold": unchanged}
    if not feas["feasible"]:
        return {**base, "infeasible": True}
    selection = {s: select_worst_source(risk[cal_ok], data.unit[cal_ok], data.family[cal_ok], s)
                 for s in SCHEMES}
    thresholds = {"unchanged": unchanged,
                  "worst_source_primary": selection["primary"]["threshold"],
                  "worst_source_secondary": selection["secondary"]["threshold"]}
    for s in SCHEMES:
        if thresholds[f"worst_source_{s}"] < unchanged:
            raise ReproductionError(f"{target}: worst-source {s} below frozen threshold")
    alarms = {p: risk >= t for p, t in thresholds.items()}
    sets = {}
    for name, mask in m.items():
        sets[name] = {p: set_metrics(alarms[p][mask], data.y[mask], data.unit[mask],
                                     data.family[mask]) for p in POLICIES}
    # Unchanged policy must reproduce the frozen operating metrics exactly.
    for name, key in (("target", "target_all_runs"), ("target_mixed", "target_mixed_unit_runs"),
                      ("source_calibration", "source_calibration")):
        mask = m[name]
        got = ftm.operating_metrics(risk[mask], data.y[mask], unchanged)
        problems = ma.compare(ma.jsonable(fold[key]), ma.jsonable(got), f"{target}.{key}")
        pooled = sets[name]["unchanged"]["pooled_runs"]["rates"]
        problems += ma.compare(got["false_alarm_rate"], pooled["false_alarm_rate"], "fpr")
        problems += ma.compare(got["detection_rate"], pooled["recall"], "recall")
        if problems:
            raise ReproductionError("; ".join(problems[:10]))
    for s in SCHEMES:  # achieved calibration rates agree with the selection scan
        for f, v in selection[s]["per_family"].items():
            got = sets["source_calibration"][f"worst_source_{s}"]["by_family"][f][s]
            if ma.compare(v["achieved_false_alarm_rate"], got["false_alarm_rate"]):
                raise ReproductionError(f"{target}.{s}.{f}: achieved rate differs")
    boots = {}
    for name in ("source_eval", "target", "target_mixed"):
        mask = m[name]
        boots[name] = paired_bootstrap({p: a[mask] for p, a in alarms.items()}, data.y[mask],
                                       data.unit[mask], data.cluster[mask],
                                       data.family[mask], resamples=resamples, seed=seed)
    no_alert = {name: {p: sets[name][p]["pooled_runs"]["no_alerts"] for p in POLICIES}
                for name in ("target", "target_mixed", "source_eval")}
    cost = {}
    for name in ("target", "target_mixed", "source_eval"):
        u = sets[name]["unchanged"]["pooled_runs"]
        cost[name] = {}
        for p in CONTRASTS:
            w = sets[name][p]["pooled_runs"]
            cost[name][p] = {
                "additional_missed_failures": u["confusion"]["tp"] - w["confusion"]["tp"],
                "false_alarms_removed": u["confusion"]["fp"] - w["confusion"]["fp"],
                "alerts_removed": u["alerts"] - w["alerts"],
                "recall_change": _diff(w["rates"]["recall"], u["rates"]["recall"]),
                "false_alarm_rate_change": _diff(w["rates"]["false_alarm_rate"],
                                                 u["rates"]["false_alarm_rate"])}
    dists = {name: score_distribution(risk[m[name]], data.y[m[name]], data.family[m[name]],
                                      thresholds)
             for name in ("source_calibration", "source_eval", "target", "target_mixed")}
    return {**base, "infeasible": False, "thresholds": thresholds, "selection": selection,
            "candidate_set": "unique calibrated risks of successful source-calibration runs "
                             "plus nextafter above the maximum; alert = risk >= t",
            "sets": sets, "bootstrap": boots, "no_alert": no_alert, "detection_cost": cost,
            "score_distributions": dists}


def _diff(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def holm_table(per_fold: Mapping[str, Mapping[str, Any]], set_name: str, key: str,
               contrast: str) -> dict[str, Any]:
    """Holm adjustment over the four held-out-family contrasts."""

    raw = {}
    for t, v in per_fold.items():
        if v.get("infeasible"):
            continue
        d = v["bootstrap"][set_name]["paired_differences"][f"{contrast}_minus_unchanged"][key]
        if d["p_two_sided"] is not None:
            raw[t] = d["p_two_sided"]
    return {"set": set_name, "statistic": key, "contrast": f"{contrast}_minus_unchanged",
            "raw_p": raw, "holm_p": ftm.holm(raw) if raw else {}}


def analyze(prereg: Mapping[str, Any], data: ftm.Data, frozen: Mapping[str, Any], *,
            fold_fn=None, resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Verify all four folds first (raises on mismatch), then derive."""

    folds, verification = soea.verify_all(prereg, data, frozen, fold_fn=fold_fn)
    per_fold = {t: derive_fold(data, t, f, resamples=resamples, seed=seed)
                for t, f in folds.items()}
    holm = {
        "primary_contrast": holm_table(per_fold, "target", "pooled.false_alarm_rate",
                                       "worst_source_primary"),
        "detection_cost_contrast": holm_table(per_fold, "target", "pooled.recall",
                                              "worst_source_primary"),
        "secondary_weighting_contrast": holm_table(per_fold, "target",
                                                   "pooled.false_alarm_rate",
                                                   "worst_source_secondary"),
    }
    return {"per_fold": per_fold, "verification": verification, "holm": holm,
            "summary": summary(per_fold)}


def summary(per_fold: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for t, v in per_fold.items():
        if v.get("infeasible"):
            out[t] = {"infeasible": True}
            continue
        row = {"thresholds": v["thresholds"],
               "binding_source_families": {s: v["selection"][s]["binding_families"]
                                           for s in SCHEMES}}
        for p in POLICIES:
            se = v["sets"]["source_eval"][p]
            tg = v["sets"]["target"][p]["pooled_runs"]
            tm = v["sets"]["target_mixed"][p]["pooled_runs"]
            row[p] = {
                "source_eval_worst_family_fpr_primary":
                    se["primary"]["worst_family_false_alarm_rate"],
                "source_eval_worst_family": se["primary"]["worst_family"],
                "source_eval_equal_family_fpr_primary":
                    se["primary"]["equal_family_false_alarm_rate"],
                "source_eval_pooled_fpr": se["pooled_runs"]["rates"]["false_alarm_rate"],
                "target_fpr": tg["rates"]["false_alarm_rate"],
                "target_recall": tg["rates"]["recall"],
                "target_precision": tg["rates"]["precision"],
                "target_alerts": tg["alerts"], "target_runs": tg["runs"],
                "target_no_alerts": tg["no_alerts"],
                "target_mixed_fpr": tm["rates"]["false_alarm_rate"],
                "target_mixed_recall": tm["rates"]["recall"],
                "target_mixed_alerts": tm["alerts"]}
        out[t] = row
    return out


# -- report -----------------------------------------------------------------------------

FAMILY_NAMES = ma.FAMILY_NAMES
POLICY_NAMES = {"unchanged": "Unchanged (frozen)", "worst_source_primary": "Worst-source primary",
                "worst_source_secondary": "Worst-source secondary"}


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.2f}%"


def _pp(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:+.2f} pp"


def _ci(e: Mapping[str, Any], fmt=_pct) -> str:
    return "n/a" if e["ci95"] is None else f"[{fmt(e['ci95'][0])}, {fmt(e['ci95'][1])}]"


def _n(f: str) -> str:
    return FAMILY_NAMES.get(f, f)


METHOD = (
    "Post-result exploratory (Phase 3D). The original no_signal branch, primary features, "
    "frozen thresholds and claims are unchanged.",
    "All four 75%-progress outer folds were refitted with the unchanged ftm.outer_fold and "
    "verified with source_eval_operating_audit.verify_all (manuscript_analysis.verify_fold "
    "plus rebuilt-mask checks, rtol 1e-09, atol 1e-12) before any threshold was derived. "
    "Scorer and calibration map are those refitted values; only the threshold changes.",
    "Candidates: unique calibrated risks of successful source-calibration runs plus nextafter "
    "above the maximum (frozen candidate set); alert = risk >= t (frozen tie convention). "
    "Applying ftm.select_threshold to the same candidates reproduces each frozen threshold.",
    "Worst-source threshold: smallest candidate with false-alarm share <= 0.10 + 1e-12 in "
    "every source calibration family. Primary within-family weighting: equal strict unit, "
    "then equal run within unit. Secondary: equal run. No other ceiling was evaluated.",
    "Feasibility: every source calibration family needs at least 50 successful runs.",
    "Evaluation sets: unused source_eval runs of the source families; all complete held-out "
    "target runs; target runs in units with both outcomes (mixed). Pooled = every run once. "
    "Worst family = maximum per-family FPR; equal-family = mean over families.",
    "Paired bootstraps: 2,000 task-cluster resamples within family (source_eval: each source "
    "family in sorted order from one default_rng(31415); target: one family, same seed), "
    "thresholds fixed, all policies on identical draws; percentile intervals; two-sided "
    "bootstrap p = 2*min(P(d<=0), P(d>=0)).",
    "Holm adjustment over the four held-out families for the designated contrast: target "
    "all-run pooled FPR, worst-source primary minus unchanged. Recall (detection cost) and the "
    "secondary-weighting contrast are Holm-adjusted separately and are descriptive.",
    "Detection cost is reported as additional missed failures and recall change. Fewer alerts "
    "are reported as counts only; no cost-savings claim is made.",
)


def markdown(doc: Mapping[str, Any]) -> str:
    per = doc["per_fold"]
    lines = [
        "# Phase 3D: source-only worst-family threshold (post-result exploratory)", "",
        f"Original branch `{doc['frozen_result_branch']}` and every frozen artifact are "
        "unchanged. All quantities are post-result exploratory and carry no confirmatory "
        "weight. No savings claim is made; detection cost is reported.", "",
        f"- Verification: {len(doc['verification'])} outer folds reproduced the frozen results "
        "before derivation.",
        "- Infeasible folds: " + (", ".join(_n(t) for t, v in per.items() if v["infeasible"])
                                  or "none"), "",
        "## Thresholds", "",
        "| Held-out family | Unchanged | Worst-source primary | Binding family (primary) "
        "| Worst-source secondary | Binding family (secondary) |",
        "|---|---:|---:|---|---:|---|"]
    feasible = [t for t, v in per.items() if not v["infeasible"]]
    for t in feasible:
        v = per[t]
        th, s = v["thresholds"], v["selection"]
        lines.append(
            f"| {_n(t)} | {th['unchanged']:.6f} | {th['worst_source_primary']:.6f} | "
            f"{', '.join(_n(f) for f in s['primary']['binding_families'])} | "
            f"{th['worst_source_secondary']:.6f} | "
            f"{', '.join(_n(f) for f in s['secondary']['binding_families'])} |")
    lines += ["", "## Source calibration FPR by family (primary weighting)", "",
              "| Held-out family | Source family | Successes | Unchanged | Worst-source primary |",
              "|---|---|---:|---:|---:|"]
    for t in feasible:
        sc = per[t]["sets"]["source_calibration"]
        for f in sc["unchanged"]["by_family"]:
            lines.append(
                f"| {_n(t)} | {_n(f)} | {sc['unchanged']['by_family'][f]['successes']:,} | "
                f"{_pct(sc['unchanged']['by_family'][f]['primary']['false_alarm_rate'])} | "
                f"{_pct(sc['worst_source_primary']['by_family'][f]['primary']['false_alarm_rate'])}"
                " |")
    lines += ["", "## Unused source evaluation", "",
              "| Held-out family | Policy | Worst-family FPR (primary) [95% CI] | Worst family "
              "| Equal-family FPR (primary) | Pooled FPR | Pooled recall | Pooled precision "
              "| Alerts |", "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for t in feasible:
        v = per[t]
        b = v["bootstrap"]["source_eval"]["policies"]
        for p in POLICIES:
            se = v["sets"]["source_eval"][p]
            r = se["pooled_runs"]["rates"]
            wf = b[p]["primary.worst_family_false_alarm_rate"]
            lines.append(
                f"| {_n(t)} | {POLICY_NAMES[p]} | {_pct(wf['point'])} {_ci(wf)} | "
                f"{_n(se['primary']['worst_family'] or 'n/a')} | "
                f"{_pct(se['primary']['equal_family_false_alarm_rate'])} | "
                f"{_pct(r['false_alarm_rate'])} | {_pct(r['recall'])} | "
                f"{_pct(r['precision'])} | {se['pooled_runs']['alerts']:,} |")
    for name, title in (("target", "Held-out target, all runs"),
                        ("target_mixed", "Held-out target, mixed-unit runs")):
        lines += ["", f"## {title}", "",
                  "| Held-out family | Policy | Runs | Alerts | FPR [95% CI] | Recall [95% CI] "
                  "| Precision | FPR (primary) | Recall (primary) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for t in feasible:
            v = per[t]
            b = v["bootstrap"][name]["policies"]
            for p in POLICIES:
                pr = v["sets"][name][p]["pooled_runs"]
                fam = v["sets"][name][p]["by_family"][t]["primary"]
                note = " (no alerts)" if pr["no_alerts"] else ""
                lines.append(
                    f"| {_n(t)} | {POLICY_NAMES[p]} | {pr['runs']:,} | {pr['alerts']:,}{note} | "
                    f"{_pct(pr['rates']['false_alarm_rate'])} "
                    f"{_ci(b[p]['pooled.false_alarm_rate'])} | {_pct(pr['rates']['recall'])} "
                    f"{_ci(b[p]['pooled.recall'])} | {_pct(pr['rates']['precision'])} | "
                    f"{_pct(fam['false_alarm_rate'])} | {_pct(fam['recall'])} |")
    lines += ["", "## Paired differences, worst-source primary minus unchanged", "",
              "Fixed thresholds; same bootstrap draws for both policies.", "",
              "| Held-out family | Set | FPR diff [95% CI] | Recall diff [95% CI] "
              "| Precision diff [95% CI] | Alert-rate diff [95% CI] |",
              "|---|---|---:|---:|---:|---:|"]
    for t in feasible:
        for name in ("source_eval", "target", "target_mixed"):
            d = per[t]["bootstrap"][name]["paired_differences"][
                "worst_source_primary_minus_unchanged"]
            cells = [f"{_pp(d[k]['point'])} {_ci(d[k], _pp)}" for k in
                     ("pooled.false_alarm_rate", "pooled.recall", "pooled.precision",
                      "pooled.alert_rate")]
            lines.append(f"| {_n(t)} | {name} | " + " | ".join(cells) + " |")
    lines += ["", "## Holm-adjusted bootstrap p-values (target all runs)", "",
              "| Contrast | Statistic | " + " | ".join(_n(t) for t in feasible) + " |",
              "|---|---|" + "---:|" * len(feasible)]
    for key, h in doc["holm"].items():
        cells = [f"{h['raw_p'].get(t, float('nan')):.4f} / {h['holm_p'].get(t, float('nan')):.4f}"
                 if t in h["raw_p"] else "n/a" for t in feasible]
        lines.append(f"| {key}: {h['contrast']} | {h['statistic']} | " + " | ".join(cells)
                     + " |")
    lines += ["", "Cells: raw / Holm.", "", "## Detection cost and no-alert policies", "",
              "| Held-out family | Set | Policy | Additional missed failures | False alarms "
              "removed | Alerts removed | Recall change | No alerts |",
              "|---|---|---|---:|---:|---:|---:|---|"]
    for t in feasible:
        v = per[t]
        for name in ("target", "target_mixed", "source_eval"):
            for p in CONTRASTS:
                c = v["detection_cost"][name][p]
                lines.append(
                    f"| {_n(t)} | {name} | {POLICY_NAMES[p]} | "
                    f"{c['additional_missed_failures']:,} | {c['false_alarms_removed']:,} | "
                    f"{c['alerts_removed']:,} | {_pp(c['recall_change'])} | "
                    f"{v['no_alert'][name][p]} |")
    lines += ["", "## Calibrated-risk distributions by outcome (target, all runs)", "",
              "| Held-out family | Outcome | Runs | Median | P90 | Share >= unchanged "
              "| Share >= worst primary |", "|---|---|---:|---:|---:|---:|---:|"]
    for t in feasible:
        d = per[t]["score_distributions"]["target"][t]
        for o in ("success", "failure"):
            e = d[o]
            q = e["quantiles"] or {}
            lines.append(
                f"| {_n(t)} | {o} | {e['runs']:,} | "
                f"{q.get('0.5', float('nan')):.4f} | {q.get('0.9', float('nan')):.4f} | "
                f"{_pct(e['share_at_or_above']['unchanged'])} | "
                f"{_pct(e['share_at_or_above']['worst_source_primary'])} |")
    lines += ["", "Full quantiles for every run set, family and policy are in the JSON.",
              "", "## Reading", "", doc["reading_text"], "", "## Method", ""]
    lines += [f"- {m}" for m in doc["method"]]
    return "\n".join(lines) + "\n"


def reading_text(doc: Mapping[str, Any]) -> str:
    """Plain summary computed from the numbers."""

    per = doc["per_fold"]
    parts = []
    for t, v in per.items():
        if v["infeasible"]:
            parts.append(f"{_n(t)}: infeasible (a source calibration family has < 50 "
                         "successful runs)")
            continue
        u = v["sets"]["target"]["unchanged"]["pooled_runs"]
        w = v["sets"]["target"]["worst_source_primary"]["pooled_runs"]
        se_u = v["sets"]["source_eval"]["unchanged"]["primary"]
        se_w = v["sets"]["source_eval"]["worst_source_primary"]["primary"]
        c = v["detection_cost"]["target"]["worst_source_primary"]
        parts.append(
            f"{_n(t)} held out: threshold {v['thresholds']['unchanged']:.4f} -> "
            f"{v['thresholds']['worst_source_primary']:.4f}; unused-source worst-family FPR "
            f"{_pct(se_u['worst_family_false_alarm_rate'])} -> "
            f"{_pct(se_w['worst_family_false_alarm_rate'])}; target FPR "
            f"{_pct(u['rates']['false_alarm_rate'])} -> {_pct(w['rates']['false_alarm_rate'])}, "
            f"recall {_pct(u['rates']['recall'])} -> {_pct(w['rates']['recall'])}, alerts "
            f"{u['alerts']:,} -> {w['alerts']:,}"
            + (" (no target alerts)" if w["no_alerts"] else "")
            + f"; {c['additional_missed_failures']:,} additional missed failures")
    within = [t for t, v in per.items() if not v["infeasible"] and
              (v["sets"]["target"]["worst_source_primary"]["pooled_runs"]["rates"]
               ["false_alarm_rate"] or 0) <= CEILING + TOLERANCE]
    return ("; ".join(parts) + f". Target all-run FPR is at or below 0.10 under the "
            f"worst-source primary threshold in {len(within)} of {len(per)} folds "
            f"({', '.join(_n(t) for t in within) or 'none'}). Post-result exploratory; no "
            "savings claim.")
