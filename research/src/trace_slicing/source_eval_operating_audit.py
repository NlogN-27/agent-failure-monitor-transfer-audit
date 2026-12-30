"""Post-result descriptive audit of operating rates on the unused source-evaluation split.

Scope
    A deterministic reproduction of the frozen 75%-progress primary pairwise model,
    not a new prediction experiment. Every quantity this module derives is
    post-result descriptive: it was not preregistered, it changes no frozen
    quantity (branch, threshold, calibration, features, partitions) and it carries
    no confirmatory weight.

Question
    At the exact frozen threshold of each outer fold, how do false-alarm and
    detection rates compare across three run sets?

    * source calibration: complete source-family ``calibration`` runs, the runs on
      which the calibration map and threshold were fitted;
    * source evaluation: complete source-family ``source_eval`` runs, which no
      fitting, selection, calibration or threshold stage used (the frozen run
      only scored them for ranking);
    * held-out target: every complete run of the held-out family.

Order of work
    All four outer folds are refitted with the unchanged ``ftm.outer_fold`` and
    each is verified against ``reports/failure_transfer_results.json`` with the
    unchanged ``manuscript_analysis.verify_fold`` (C, C-selection table,
    coefficients, calibration, threshold, source row counts, isolation stages,
    target ranking, operating metrics, source-calibration metrics, source-eval
    ranking, primary metrics and the frozen transfer AUROC bootstrap), plus the
    partition masks rebuilt here, before any rate is derived. Any mismatch raises
    ``ReproductionError`` and nothing is returned.

Weighting schemes
    ``deployment_run``: every run counts once (the preregistered deployment rate
    for the target, clarification 8). ``equal_family_unit_run``: ``ftm.run_weights``
    (equal family, equal strict unit within family, equal run within unit),
    computed over the successful runs for false-alarm rates and over the failed
    runs for detection rates; this is the scheme that chose the frozen threshold,
    so on source calibration it gives the achieved weighted calibration rate,
    ``<= 0.10`` by construction. With one target family it reduces to equal unit,
    equal run within unit.

Source-evaluation bootstrap
    Task clusters (which nest strict units, and lie in one family) are resampled
    with replacement within each source family, keeping each family's cluster
    count, so every resample contains every source family. One
    ``numpy.random.default_rng(31415)`` is created per outer fold and draws the
    families in sorted order, so draws are independent across families. All
    statistics of a fold share the same draws. Inside each resample every drawn
    copy of a unit is its own unit and the weights are recomputed: the
    equal-family rate is the mean over source families of the family's mean,
    over drawn unit copies with a run of the relevant class, of the unit's alarm
    share, which is ``ftm.run_weights`` applied to the expanded resample. The
    threshold and calibration map are held at their frozen values, so intervals
    are conditional on the frozen operating point. 2,000 resamples; percentile
    2.5/97.5 intervals (``numpy.quantile``, linear); point estimates are the
    original-sample values.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import failure_transfer_model as ftm
from . import manuscript_analysis as ma

RESULTS_PATH = ma.RESULTS_PATH
RESULTS_SHA256 = ma.RESULTS_SHA256
PRIOR_AUDIT_PATH = ma.AUDIT_JSON_PATH
PRIOR_AUDIT_SHA256 = "6afd897b1d5102cab72b80c89b0a0fba6e745eac9eaf7b8b034f9942edd5c52c"
REUSED_CODE_SHA256 = {
    "src/trace_slicing/manuscript_analysis.py":
        "eedce874afcfcd13405189d3983b7091f84437258a9e78eea44a47d43392cb47",
}
AUDIT_JSON_PATH = "reports/source_eval_operating_audit.json"
AUDIT_MD_PATH = "reports/source_eval_operating_audit.md"
OUTPUT_PATHS = (AUDIT_JSON_PATH, AUDIT_MD_PATH)
PROGRESS = ma.PROGRESS
RESAMPLES = 2000
SEED = 31415
TARGET_FPR = ftm.MAX_FPR
TOLERANCE = ma.CALIBRATION_TOLERANCE  # frozen |FPR - 0.10| <= 0.05 reference band
RTOL, ATOL = ma.RTOL, ma.ATOL
STATUS = "post-result descriptive"
SETS = ("source_calibration", "source_eval", "target")
SCHEMES = ("deployment_run", "equal_family_unit_run")
STATS = ("false_alarm_rate", "false_alarm_rate_minus_target", "detection_rate")
_KEYS = ("neg", "fp", "pos", "tp", "neg_units", "neg_share", "pos_units", "pos_share")

ReproductionError = ma.ReproductionError


# -- point rates ----------------------------------------------------------------------


def _minus(rate: float | None) -> float | None:
    return None if rate is None else rate - TARGET_FPR


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def rates(alarm: np.ndarray, y: np.ndarray, units: np.ndarray, clusters: np.ndarray,
          families: np.ndarray) -> dict[str, Any]:
    """Denominators, confusion counts and both schemes' rates for one run set."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    units, families = np.asarray(units, dtype=object), np.asarray(families, dtype=object)
    clusters = np.asarray(clusters, dtype=object)
    c = ma.confusion(alarm, y)
    neg, pos = y == 0, y == 1
    fpr = _ratio(c["fp"], c["fp"] + c["tn"])
    tpr = _ratio(c["tp"], c["tp"] + c["fn"])
    wfpr = ma.weighted_rate(alarm[neg], units[neg], families[neg])
    wtpr = ma.weighted_rate(alarm[pos], units[pos], families[pos])

    def den(mask):
        return {"runs": int(mask.sum()), "units": len(set(units[mask].tolist())),
                "families": len(set(families[mask].tolist()))}

    return {
        "runs": int(len(y)), "failures": int(pos.sum()), "successes": int(neg.sum()),
        "units": len(set(units.tolist())), "clusters": len(set(clusters.tolist())),
        "families": sorted(set(families.tolist()), key=str),
        "confusion": c,
        "deployment_run": {
            "false_alarm_rate": fpr, "false_alarm_rate_minus_target": _minus(fpr),
            "detection_rate": tpr,
            "false_alarm_denominator_runs": c["fp"] + c["tn"],
            "detection_denominator_runs": c["tp"] + c["fn"]},
        "equal_family_unit_run": {
            "false_alarm_rate": wfpr, "false_alarm_rate_minus_target": _minus(wfpr),
            "detection_rate": wtpr,
            "false_alarm_denominator": den(neg), "detection_denominator": den(pos)},
    }


def set_summary(alarm, y, units, clusters, families) -> dict[str, Any]:
    """``rates`` for the whole set plus one entry per family inside it."""

    families = np.asarray(families, dtype=object)
    out = rates(alarm, y, units, clusters, families)
    out["by_family"] = {}
    for fam in out["families"]:
        m = families == fam
        out["by_family"][fam] = rates(np.asarray(alarm)[m], np.asarray(y)[m],
                                      np.asarray(units, dtype=object)[m],
                                      np.asarray(clusters, dtype=object)[m], families[m])
    return out


# -- bootstrap ------------------------------------------------------------------------


def check_clusters_within_families(clusters: np.ndarray, families: np.ndarray) -> None:
    seen: dict[Any, Any] = {}
    for c, f in zip(clusters, families):
        if seen.setdefault(c, f) != f:
            raise ValueError(f"cluster {c} spans families")


def _nan_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(len(num), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _family_rates(s: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "deployment_run": {"false_alarm_rate": _nan_ratio(s["fp"], s["neg"]),
                           "detection_rate": _nan_ratio(s["tp"], s["pos"])},
        "equal_family_unit_run": {
            "false_alarm_rate": _nan_ratio(s["neg_share"], s["neg_units"]),
            "detection_rate": _nan_ratio(s["pos_share"], s["pos_units"])},
    }


def _equal_family_mean(per_family: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Mean over families with a defined rate; also the count of such families."""

    stack = np.vstack(per_family)
    defined = ~np.isnan(stack)
    count = defined.sum(axis=0)
    total = np.where(defined, stack, 0.0).sum(axis=0)
    return _nan_ratio(total, count.astype(float)), count


def _with_minus(d: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {"false_alarm_rate": d["false_alarm_rate"],
            "false_alarm_rate_minus_target": d["false_alarm_rate"] - TARGET_FPR,
            "detection_rate": d["detection_rate"]}


def _interval(point: np.ndarray, values: np.ndarray) -> dict[str, Any]:
    ok = ~np.isnan(values)
    p = float(point[0])
    return {"point": None if math.isnan(p) else p,
            "ci95": [float(np.quantile(values[ok], 0.025)),
                     float(np.quantile(values[ok], 0.975))] if ok.any() else None,
            "undefined_resamples": int((~ok).sum())}


def bootstrap_source_eval(alarm: np.ndarray, y: np.ndarray, units: np.ndarray,
                          clusters: np.ndarray, families: np.ndarray, *,
                          resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Task-cluster bootstrap within source family with equal-family aggregation."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    units = np.asarray(units, dtype=object)
    clusters = np.asarray(clusters, dtype=object)
    families = np.asarray(families, dtype=object)
    check_clusters_within_families(clusters, families)
    fams = sorted(set(families.tolist()), key=str)
    if not fams:
        raise ValueError("no source-evaluation runs")
    rng = np.random.default_rng(seed)
    point_sums: dict[str, dict[str, np.ndarray]] = {}
    boot_sums: dict[str, dict[str, np.ndarray]] = {}
    sizes = {}
    for fam in fams:  # sorted order fixes the draw sequence
        m = families == fam
        table = ma.cluster_table(alarm[m], y[m], units[m], clusters[m])
        k = len(table["clusters"])
        draws = rng.integers(0, k, size=(resamples, k))
        point_sums[fam] = {key: np.array([table[key].sum()]) for key in _KEYS}
        boot_sums[fam] = {key: table[key][draws].sum(axis=1) for key in _KEYS}
        sizes[fam] = {"clusters": k, "units": len(set(units[m].tolist())),
                      "runs": int(m.sum())}

    def aggregate(sums: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, Any]:
        per = {f: _family_rates(sums[f]) for f in fams}
        pooled = {key: sum(sums[f][key] for f in fams) for key in ("neg", "fp", "pos", "tp")}
        eq_fpr, n_fpr = _equal_family_mean(
            [per[f]["equal_family_unit_run"]["false_alarm_rate"] for f in fams])
        eq_tpr, n_tpr = _equal_family_mean(
            [per[f]["equal_family_unit_run"]["detection_rate"] for f in fams])
        return {
            "deployment_run": _with_minus(
                {"false_alarm_rate": _nan_ratio(pooled["fp"], pooled["neg"]),
                 "detection_rate": _nan_ratio(pooled["tp"], pooled["pos"])}),
            "equal_family_unit_run": _with_minus(
                {"false_alarm_rate": eq_fpr, "detection_rate": eq_tpr}),
            "families_defined": {"false_alarm_rate": n_fpr, "detection_rate": n_tpr},
            "by_family": {f: {s: _with_minus(per[f][s]) for s in SCHEMES} for f in fams},
        }

    point, boot = aggregate(point_sums), aggregate(boot_sums)
    out: dict[str, Any] = {
        "status": STATUS, "resamples": resamples, "seed": seed,
        "rng": "one numpy.random.default_rng(seed) per outer fold; source families drawn "
               "in sorted order",
        "unit": "task cluster", "within": "source family", "aggregation":
            "deployment_run pools runs; equal_family_unit_run averages families equally",
        "interval": "percentile 2.5/97.5, numpy.quantile linear",
        "conditional_on": "frozen threshold and calibration map",
        "families": sizes,
        "resamples_missing_a_family": {
            k: int((boot["families_defined"][k] < len(fams)).sum())
            for k in ("false_alarm_rate", "detection_rate")},
    }
    for scheme in SCHEMES:
        out[scheme] = {s: _interval(point[scheme][s], boot[scheme][s]) for s in STATS}
    out["by_family"] = {
        f: {scheme: {s: _interval(point["by_family"][f][scheme][s],
                                  boot["by_family"][f][scheme][s]) for s in STATS}
            for scheme in SCHEMES} for f in fams}
    return out


# -- verification ----------------------------------------------------------------------


def masks(data: ftm.Data, target: str) -> dict[str, np.ndarray]:
    """Run sets of one outer fold, built exactly as ``ftm.outer_fold`` builds them."""

    ok = ftm.complete(data, PROGRESS)
    source = ok & (data.family != target)
    return {"source_calibration": source & (data.partition == "calibration"),
            "source_eval": source & (data.partition == "source_eval"),
            "target": ok & (data.family == target)}


def fold_risk(fold: Mapping[str, Any]) -> np.ndarray:
    cal = fold["calibration"]
    return ftm.calibrate(np.asarray(fold["_scores"], float), cal["slope"], cal["intercept"])


def verify_masks(frozen_results: Mapping[str, Any], target: str, fold: Mapping[str, Any],
                 data: ftm.Data) -> dict[str, Any]:
    """The rebuilt run sets give the frozen counts and frozen metrics exactly."""

    frozen = frozen_results["by_progress"][str(PROGRESS)]["transfer"][target]
    m = masks(data, target)
    risk = fold_risk(fold)
    scores = np.asarray(fold["_scores"], float)
    threshold = frozen["threshold"]
    problems = []
    if fold["threshold"] != threshold:
        problems.append(f"threshold {fold['threshold']!r} != frozen {threshold!r}")
    want_rows = {"calibration": m["source_calibration"].sum(),
                 "source_eval": m["source_eval"].sum()}
    for key, n in want_rows.items():
        if int(n) != frozen["source_rows"][key]:
            problems.append(f"{key} rows {int(n)} != frozen {frozen['source_rows'][key]}")
    for name, mask in m.items():
        if not np.isfinite(scores[mask]).all():
            problems.append(f"non-finite score in {name}")
    got = {
        "source_calibration": ftm.operating_metrics(
            risk[m["source_calibration"]], data.y[m["source_calibration"]], threshold),
        "target_all_runs": ftm.operating_metrics(risk[m["target"]], data.y[m["target"]],
                                                 threshold),
        "source_eval_ranking": ftm.family_auroc(scores, data.y, data.unit, data.family,
                                                m["source_eval"]),
    }
    problems += ma.compare(ma.jsonable({k: frozen[k] for k in got}), ma.jsonable(got),
                           f"masks.{target}")
    if problems:
        raise ReproductionError("; ".join(problems[:20]))
    return {"rebuilt_masks_reproduce": sorted(got) + ["source_rows", "threshold"]}


def verify_all(prereg: Mapping[str, Any], data: ftm.Data, frozen: Mapping[str, Any], *,
               fold_fn=None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Refit and verify every outer fold; nothing is derived until all pass."""

    if prereg["primary_progress"] != PROGRESS:
        raise ReproductionError("primary progress is not 75")
    fold_fn = fold_fn or ftm.outer_fold
    cluster_of = dict(zip(data.unit, data.cluster))
    folds, verification = {}, {}
    for target in [f["id"] for f in prereg["primary_families"]]:
        fold = fold_fn(data, PROGRESS, target, prereg)
        verification[target] = ma.verify_fold(frozen, target, fold, cluster_of)
        verification[target].update(verify_masks(frozen, target, fold, data))
        folds[target] = fold
    return folds, verification


# -- derivation ------------------------------------------------------------------------


def derive_fold(data: ftm.Data, target: str, fold: Mapping[str, Any], *,
                resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Operating rates of the three run sets of one verified outer fold."""

    m = masks(data, target)
    threshold = float(fold["threshold"])
    alarm = fold_risk(fold) >= threshold
    sets = {name: set_summary(alarm[mask], data.y[mask], data.unit[mask], data.cluster[mask],
                              data.family[mask]) for name, mask in m.items()}
    achieved = sets["source_calibration"]["equal_family_unit_run"]["false_alarm_rate"]
    if achieved is None or achieved > TARGET_FPR + 1e-12:
        raise ReproductionError(f"{target}: achieved weighted calibration FPR exceeds 0.10")
    ev = m["source_eval"]
    boot = bootstrap_source_eval(alarm[ev], data.y[ev], data.unit[ev], data.cluster[ev],
                                 data.family[ev], resamples=resamples, seed=seed)
    for scheme in SCHEMES:  # bootstrap point estimates are the original-sample values
        for s in STATS:
            if ma.compare(sets["source_eval"][scheme][s], boot[scheme][s]["point"]):
                raise ReproductionError(f"{target}: bootstrap point {scheme}.{s} differs")
    differences = {}
    for scheme in SCHEMES:
        r = {k: sets[k][scheme] for k in SETS}
        differences[scheme] = {
            f"{a}_minus_{b}_{s}": (None if r[a][s] is None or r[b][s] is None
                                   else r[a][s] - r[b][s])
            for a, b in (("source_eval", "source_calibration"), ("target", "source_eval"),
                         ("target", "source_calibration"))
            for s in ("false_alarm_rate", "detection_rate")}
    return {"status": STATUS, "held_out_family": target, "threshold": threshold,
            "C": fold["C"], "calibration": dict(fold["calibration"]),
            "achieved_weighted_calibration_false_alarm_rate": achieved,
            "achieved_weighted_calibration_minus_target": achieved - TARGET_FPR,
            **sets, "differences": differences, "source_eval_bootstrap": boot}


def _within(rate: float | None) -> bool | None:
    return None if rate is None else abs(rate - TARGET_FPR) <= TOLERANCE + 1e-12


def _contains(ci: Sequence[float] | None, value: float) -> bool | None:
    return None if ci is None else ci[0] - 1e-12 <= value <= ci[1] + 1e-12


def descriptive_reading(per_fold: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Reference flags against the frozen ±5 pp band; descriptive, no test."""

    out = {}
    for target, v in per_fold.items():
        b = v["source_eval_bootstrap"]
        out[target] = {}
        for scheme in SCHEMES:
            ci = b[scheme]["false_alarm_rate"]["ci95"]
            tgt = v["target"][scheme]["false_alarm_rate"]
            out[target][scheme] = {
                "source_calibration_within_band": _within(
                    v["source_calibration"][scheme]["false_alarm_rate"]),
                "source_eval_within_band": _within(v["source_eval"][scheme]["false_alarm_rate"]),
                "target_within_band": _within(tgt),
                "source_eval_ci95_contains_0_10": _contains(ci, TARGET_FPR),
                "source_eval_ci95_contains_target_rate":
                    None if tgt is None else _contains(ci, tgt),
            }
    return {"status": STATUS,
            "band": "|FPR - 0.10| <= 0.05, the frozen calibration criterion used as a "
                    "descriptive reference only",
            "by_fold": out}


def analyze(prereg: Mapping[str, Any], data: ftm.Data, frozen: Mapping[str, Any], *,
            fold_fn=None, resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, Any]:
    """Verify all folds first, then derive; raises before returning on any mismatch."""

    folds, verification = verify_all(prereg, data, frozen, fold_fn=fold_fn)
    per_fold = {t: derive_fold(data, t, fold, resamples=resamples, seed=seed)
                for t, fold in folds.items()}
    return {"per_fold": per_fold, "verification": verification,
            "descriptive_reading": descriptive_reading(per_fold)}


def cross_check_prior(prior: Mapping[str, Any], per_fold: Mapping[str, Any]) -> list[str]:
    """Mismatches against the earlier calibration weighting audit (read only)."""

    pairs = []
    for target, v in per_fold.items():
        p = prior["per_family"][target]
        pc, pt = p["source_calibration"], p["target_all_runs"]
        sc, tg = v["source_calibration"], v["target"]
        pairs += [
            (f"{target}.threshold", p["threshold"], v["threshold"]),
            (f"{target}.source_calibration.confusion", pc["confusion"], sc["confusion"]),
            (f"{target}.source_calibration.weighted_fpr", pc["weighted_false_alarm_rate"],
             sc["equal_family_unit_run"]["false_alarm_rate"]),
            (f"{target}.source_calibration.weighted_tpr", pc["weighted_detection_rate"],
             sc["equal_family_unit_run"]["detection_rate"]),
            (f"{target}.target.confusion", pt["confusion"], tg["confusion"]),
            (f"{target}.target.weighted_fpr", pt["weighted_false_alarm_rate"],
             tg["equal_family_unit_run"]["false_alarm_rate"]),
            (f"{target}.target.weighted_tpr", pt["weighted_detection_rate"],
             tg["equal_family_unit_run"]["detection_rate"])]
    out = []
    for path, want, got in pairs:
        out += ma.compare(want, got, path)
    return out


def existing_outputs(root: Path, paths: Sequence[str] = OUTPUT_PATHS) -> list[str]:
    return [p for p in paths if (Path(root) / p).exists()]


# -- report ---------------------------------------------------------------------------

FAMILY_NAMES = ma.FAMILY_NAMES
SET_NAMES = {"source_calibration": "Source calibration", "source_eval": "Source evaluation",
             "target": "Held-out target"}
SCHEME_NAMES = {"deployment_run": "deployment/run",
                "equal_family_unit_run": "equal-family/equal-unit/run"}


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.2f}%"


def _pp(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:+.2f} pp"


def _ci(entry: Mapping[str, Any], fmt=_pct) -> str:
    ci = entry["ci95"]
    return "n/a" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"


def _name(f: str) -> str:
    return FAMILY_NAMES.get(f, f)


def reading_text(audit: Mapping[str, Any]) -> str:
    """Plain summary computed from the numbers; descriptive only."""

    per, reading = audit["per_fold"], audit["descriptive_reading"]["by_fold"]
    parts = []
    for t, v in per.items():
        e, tg = v["source_eval"], v["target"]
        b = v["source_eval_bootstrap"]["equal_family_unit_run"]["false_alarm_rate"]
        parts.append(
            f"{_name(t)} held out: achieved weighted calibration FPR "
            f"{_pct(v['achieved_weighted_calibration_false_alarm_rate'])}; source-evaluation "
            f"FPR {_pct(e['equal_family_unit_run']['false_alarm_rate'])} equal-family "
            f"{_ci(b)} / {_pct(e['deployment_run']['false_alarm_rate'])} deployment; target "
            f"FPR {_pct(tg['equal_family_unit_run']['false_alarm_rate'])} equal-unit / "
            f"{_pct(tg['deployment_run']['false_alarm_rate'])} deployment")
    eq = "equal_family_unit_run"
    contains = [t for t in per if reading[t][eq]["source_eval_ci95_contains_0_10"]]
    eval_band = [t for t in per if reading[t][eq]["source_eval_within_band"]]
    tgt_band = [t for t in per if reading[t][eq]["target_within_band"]]
    tgt_in_ci = [t for t in per if reading[t][eq]["source_eval_ci95_contains_target_rate"]]
    n = len(per)

    def names(ts):
        return ", ".join(_name(t) for t in ts) if ts else "none"

    summary = (
        f"Under the threshold's own equal-family/equal-unit/run weighting, the "
        f"source-evaluation 95% interval contains 0.10 in {len(contains)} of {n} folds "
        f"({names(contains)}), the source-evaluation point lies within ±5 pp of 0.10 in "
        f"{len(eval_band)} of {n} ({names(eval_band)}), and the held-out target rate lies "
        f"within ±5 pp in {len(tgt_band)} of {n} ({names(tgt_band)}); the target rate falls "
        f"inside the source-evaluation interval in {len(tgt_in_ci)} of {n} "
        f"({names(tgt_in_ci)}).")
    return "; ".join(parts) + ". " + summary + " These are post-result descriptive " \
        "quantities, not preregistered tests."


METHOD = (
    "Every quantity in this report is post-result descriptive: computed after the frozen "
    "result, not preregistered, and it changes no frozen quantity or the no_signal branch.",
    "The four outer folds are refitted with the unchanged ftm.outer_fold (primary pairwise "
    "linear model at 75% progress); tree, pooled, ablation and shuffle analyses are not run.",
    "Before any rate is derived, all four folds are verified with the unchanged "
    "manuscript_analysis.verify_fold (C, C-selection table, coefficients, calibration, "
    "threshold, source row counts, isolation stages, target ranking, operating metrics, "
    "source-calibration metrics, source-eval ranking, primary_metrics and the frozen transfer "
    "AUROC bootstrap) and the rebuilt calibration, source-evaluation and target masks must "
    "reproduce the frozen source row counts, source-calibration and target operating metrics "
    "and source-eval ranking (rtol 1e-09, atol 1e-12).",
    "After derivation the source-calibration and target confusion counts, threshold and "
    "weighted rates must equal reports/calibration_weighting_audit.json, which is read only.",
    "Alarm = calibrated risk >= frozen threshold of the fold; the same map and threshold "
    "are applied to all three run sets.",
    "Source calibration = complete source-family calibration-partition runs; source "
    "evaluation = complete source-family source_eval-partition runs, unused by any fitting, "
    "selection, calibration or threshold stage; target = all complete held-out-family runs.",
    "deployment/run: every run counts once. equal-family/equal-unit/run: ftm.run_weights over "
    "the successful runs (false-alarm) or failed runs (detection) of the set; on source "
    "calibration this is the achieved weighted calibration rate, <= 0.10 by construction; "
    "with one target family it is equal unit, equal run within unit.",
    "Source-evaluation bootstrap: task clusters resampled with replacement within each source "
    "family at its own cluster count; one numpy.random.default_rng(31415) per outer fold "
    "drawing families in sorted order; 2,000 resamples; drawn unit copies are separate units "
    "when weights are recomputed; equal-family aggregation retained in every resample; "
    "threshold and calibration held at their frozen values; percentile intervals; point "
    "estimates are the original-sample values.",
    "The ±5 pp band around 0.10 is the frozen calibration criterion, used here as a "
    "descriptive reference, not a test.",
)


def markdown(audit: Mapping[str, Any]) -> str:
    per = audit["per_fold"]
    folds = list(per)
    lines = [
        "# Source-evaluation operating-rate audit (post-result descriptive)",
        "",
        "Deterministic reproduction of the frozen 75%-progress primary pairwise linear model; "
        "not a new prediction experiment. All rates below are post-result descriptive. The "
        f"frozen result branch (`{audit['frozen_result_branch']}`), thresholds, calibration "
        "maps and every frozen artifact are unchanged.",
        "",
        f"- Frozen results: `{RESULTS_PATH}` SHA-256 `{audit['inputs']['results_sha256']}`",
        f"- Reproduction: all {len(folds)} outer folds matched the frozen C, C-selection table, "
        "coefficients, calibration, threshold, source row counts and metrics (rtol "
        f"{RTOL:g}, atol {ATOL:g}) before any rate was derived; source-calibration and target "
        "counts and weighted rates also equal `reports/calibration_weighting_audit.json`.",
        "",
        "## Denominators and confusion counts at the frozen threshold",
        "",
        "Units and families count those with a successful run (FPR denominator) / a failed run "
        "(TPR denominator).",
        "",
        "| Held-out family | Run set | Families | Clusters | Runs | Successes | Failures "
        "| Units (succ./fail.) | TP | FP | TN | FN |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in folds:
        for s in SETS:
            r = per[t][s]
            c = r["confusion"]
            w = r["equal_family_unit_run"]
            lines.append(
                f"| {_name(t)} | {SET_NAMES[s]} | {len(r['families'])} | {r['clusters']:,} | "
                f"{r['runs']:,} | {r['successes']:,} | {r['failures']:,} | "
                f"{w['false_alarm_denominator']['units']:,} / "
                f"{w['detection_denominator']['units']:,} | {c['tp']:,} | {c['fp']:,} | "
                f"{c['tn']:,} | {c['fn']:,} |")
    lines += ["", "## False-alarm rate (source target 0.10)", "",
              "Parentheses: difference from 0.10. Equal-family on the target is equal-unit/"
              "equal-run (one family).", "",
              "| Held-out family | Threshold | Achieved weighted cal. FPR | Scheme | Source "
              "calibration | Source evaluation | Source eval. 95% CI | Held-out target |",
              "|---|---:|---:|---|---:|---:|---:|---:|"]
    for t in folds:
        v = per[t]
        b = v["source_eval_bootstrap"]
        for scheme in SCHEMES:
            r = {s: v[s][scheme] for s in SETS}
            lines.append(
                f"| {_name(t)} | {v['threshold']:.6f} | "
                f"{_pct(v['achieved_weighted_calibration_false_alarm_rate'])} "
                f"({_pp(v['achieved_weighted_calibration_minus_target'])}) | "
                f"{SCHEME_NAMES[scheme]} | " + " | ".join(
                    [f"{_pct(r[s]['false_alarm_rate'])} "
                     f"({_pp(r[s]['false_alarm_rate_minus_target'])})"
                     for s in ("source_calibration", "source_eval")]
                    + [_ci(b[scheme]["false_alarm_rate"]),
                       f"{_pct(r['target']['false_alarm_rate'])} "
                       f"({_pp(r['target']['false_alarm_rate_minus_target'])})"]) + " |")
    lines += ["", "## Detection rate at the frozen threshold", "",
              "| Held-out family | Scheme | Source calibration | Source evaluation "
              "| Source eval. 95% CI | Held-out target |",
              "|---|---|---:|---:|---:|---:|"]
    for t in folds:
        v = per[t]
        for scheme in SCHEMES:
            lines.append(
                f"| {_name(t)} | {SCHEME_NAMES[scheme]} | "
                f"{_pct(v['source_calibration'][scheme]['detection_rate'])} | "
                f"{_pct(v['source_eval'][scheme]['detection_rate'])} | "
                f"{_ci(v['source_eval_bootstrap'][scheme]['detection_rate'])} | "
                f"{_pct(v['target'][scheme]['detection_rate'])} |")
    lines += ["", "## Source-evaluation bootstrap of FPR - 0.10", "",
              f"{RESAMPLES:,} task-cluster resamples within source family, seed {SEED}, "
              "equal-family aggregation retained; conditional on the frozen threshold.", "",
              "| Held-out family | Source clusters (by family) | Deployment FPR - 0.10 "
              "| Equal-family FPR - 0.10 | Resamples missing a family (FPR/TPR) |",
              "|---|---|---:|---:|---:|"]
    for t in folds:
        b = per[t]["source_eval_bootstrap"]
        sizes = ", ".join(f"{_name(f)} {s['clusters']:,}" for f, s in b["families"].items())
        miss = b["resamples_missing_a_family"]
        lines.append(
            f"| {_name(t)} | {sizes} | "
            f"{_pp(b['deployment_run']['false_alarm_rate_minus_target']['point'])} "
            f"{_ci(b['deployment_run']['false_alarm_rate_minus_target'], _pp)} | "
            f"{_pp(b['equal_family_unit_run']['false_alarm_rate_minus_target']['point'])} "
            f"{_ci(b['equal_family_unit_run']['false_alarm_rate_minus_target'], _pp)} | "
            f"{miss['false_alarm_rate']} / {miss['detection_rate']} |")
    lines += ["", "## Per source family (equal-unit/run FPR)", "",
              "| Held-out family | Source family | Cal. successes | Cal. FPR | Eval. successes "
              "| Eval. FPR | Eval. 95% CI | Eval. deployment FPR |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in folds:
        v = per[t]
        for f in v["source_eval"]["families"]:
            cal = v["source_calibration"]["by_family"].get(f)
            ev = v["source_eval"]["by_family"][f]
            bf = v["source_eval_bootstrap"]["by_family"][f]["equal_family_unit_run"]
            lines.append(
                f"| {_name(t)} | {_name(f)} | {cal['successes'] if cal else 0:,} | "
                f"{_pct(cal['equal_family_unit_run']['false_alarm_rate'] if cal else None)} | "
                f"{ev['successes']:,} | {_pct(ev['equal_family_unit_run']['false_alarm_rate'])} "
                f"| {_ci(bf['false_alarm_rate'])} | "
                f"{_pct(ev['deployment_run']['false_alarm_rate'])} |")
    reading = audit["descriptive_reading"]
    lines += ["", "## Descriptive reading", "", f"Reference band: {reading['band']}.", "",
              "| Held-out family | Scheme | Cal. within band | Eval. within band | Eval. CI "
              "contains 0.10 | Target within band | Eval. CI contains target rate |",
              "|---|---|---|---|---|---|---|"]
    for t in folds:
        for scheme in SCHEMES:
            r = reading["by_fold"][t][scheme]
            lines.append(
                f"| {_name(t)} | {SCHEME_NAMES[scheme]} | "
                f"{r['source_calibration_within_band']} | {r['source_eval_within_band']} | "
                f"{r['source_eval_ci95_contains_0_10']} | {r['target_within_band']} | "
                f"{r['source_eval_ci95_contains_target_rate']} |")
    lines += ["", audit["reading_text"], "", "## Method", ""]
    lines += [f"- {m}" for m in audit["method"]]
    return "\n".join(lines) + "\n"
