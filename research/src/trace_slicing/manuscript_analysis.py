"""Manuscript-only analysis of the frozen 75%-progress primary pairwise model.

This is a deterministic reproduction, not a new prediction experiment. For each
of the four frozen outer folds it calls the unchanged
``failure_transfer_model.outer_fold`` (primary pairwise linear model only: no
tree grid, no pooled diagnostic, no ablation), checks that C, the C-selection
table, coefficients, calibration, threshold and every primary aggregate metric
equal ``reports/failure_transfer_results.json`` to ``RTOL``/``ATOL``, and only
then derives:

* one prediction row per complete target run (identifiers, label, raw score,
  calibrated risk, frozen threshold, alarm, mixed-unit membership, declared
  sensitivity memberships; no trace content);
* exact TP/FP/TN/FN;
* the preregistered unweighted target rates, equal-unit/equal-run weighted
  target rates, and unweighted and frozen-weighted source-calibration
  false-alarm rates, each with its difference from the 0.10 source target;
* task-cluster bootstrap intervals (2,000 resamples, seed 31415).

Weighting (descriptive; it changes no frozen quantity)
    The frozen threshold was chosen on successful source-calibration runs with
    ``run_weights``: equal family, equal strict unit within family, equal run
    within unit, computed over the successful runs only. The weighted
    false-alarm rate applies the same scheme to the evaluated successful runs;
    the weighted detection rate applies it to the evaluated failed runs. One
    target family reduces the scheme to equal unit, equal run within unit, so
    the "equal-unit" and "source-scheme" target rates of the readiness audit
    are the same number.

Bootstrap
    Within each held-out family, task clusters (which nest strict units) are
    drawn with replacement, ``numpy.random.default_rng(31415)`` freshly per
    family, clusters ordered by ``str`` as in the frozen ranking bootstrap.
    All statistics of a family share the same draws. Weights are recomputed
    inside every resample, treating each drawn copy of a unit as its own unit:
    the weighted rate of a resample is the mean, over drawn unit copies with at
    least one run of the relevant class, of that unit's alarm share. This is
    exactly ``run_weights`` applied to the expanded resample. Intervals are the
    2.5% and 97.5% ``numpy.quantile`` (linear) percentiles. Resamples in which a
    rate is undefined (no run of the class) are counted and excluded.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import failure_transfer_model as ftm

RESULTS_PATH = "reports/failure_transfer_results.json"
RESULTS_SHA256 = "ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9"
PREDICTIONS_PATH = "reports/failure_transfer_primary_predictions.parquet"
PREDICTIONS_SHA_PATH = PREDICTIONS_PATH + ".sha256"
PREDICTIONS_MANIFEST_PATH = "reports/failure_transfer_primary_predictions_manifest.json"
AUDIT_JSON_PATH = "reports/calibration_weighting_audit.json"
AUDIT_MD_PATH = "reports/calibration_weighting_audit.md"
OUTPUT_PATHS = (PREDICTIONS_PATH, PREDICTIONS_SHA_PATH, PREDICTIONS_MANIFEST_PATH,
                AUDIT_JSON_PATH, AUDIT_MD_PATH)
PROGRESS = 75
RESAMPLES = 2000
SEED = 31415
TARGET_FPR = ftm.MAX_FPR
CALIBRATION_TOLERANCE = 0.05  # frozen |FPR - 0.10| criterion (ftm.v_ok)
RTOL = 1e-9
ATOL = 1e-12
SENSITIVITY_COLUMNS = {name: f"keep_{name}" for name in ftm.SENSITIVITIES}
COLUMNS = ("run_id", "family", "unit_id", "cluster_id", "label", "raw_score",
           "calibrated_risk", "threshold", "alarm", "mixed_unit",
           *SENSITIVITY_COLUMNS.values(), "swe_source")
FOLD_KEYS = ("target", "progress", "features", "C", "C_selection", "coefficients",
             "calibration", "threshold", "source_rows", "isolation_stages_checked",
             "target_ranking", "target_all_runs", "target_mixed_unit_runs",
             "source_calibration", "source_eval_ranking")
BOOTSTRAP_STATS = ("false_alarm_rate", "detection_rate", "false_alarm_rate_minus_target",
                   "weighted_false_alarm_rate", "weighted_false_alarm_rate_minus_target",
                   "weighted_detection_rate")


class ReproductionError(RuntimeError):
    """A frozen quantity was not reproduced; no output may be written."""


# -- comparison ---------------------------------------------------------------------


def jsonable(value: Any) -> Any:
    """The JSON round trip the frozen runner applied before writing results."""

    return json.loads(json.dumps(value, sort_keys=True))


def compare(expected: Any, got: Any, path: str = "", *, rtol: float = RTOL,
            atol: float = ATOL) -> list[str]:
    """Mismatches between two JSON values; floats within tolerance, all else exact."""

    if isinstance(expected, bool) or isinstance(got, bool):
        return [] if expected is got else [f"{path}: {got!r} != {expected!r}"]
    if isinstance(expected, (int, float)) and isinstance(got, (int, float)):
        if isinstance(expected, int) and isinstance(got, int):
            return [] if expected == got else [f"{path}: {got} != {expected}"]
        if math.isclose(float(expected), float(got), rel_tol=rtol, abs_tol=atol):
            return []
        return [f"{path}: {got!r} != {expected!r}"]
    if isinstance(expected, dict) and isinstance(got, dict):
        out = [f"{path}: keys {sorted(set(expected) ^ set(got))} differ"] \
            if set(expected) != set(got) else []
        for k in sorted(set(expected) & set(got)):
            out += compare(expected[k], got[k], f"{path}.{k}", rtol=rtol, atol=atol)
        return out
    if isinstance(expected, list) and isinstance(got, list):
        if len(expected) != len(got):
            return [f"{path}: length {len(got)} != {len(expected)}"]
        out = []
        for i, (a, b) in enumerate(zip(expected, got)):
            out += compare(a, b, f"{path}[{i}]", rtol=rtol, atol=atol)
        return out
    return [] if expected == got else [f"{path}: {got!r} != {expected!r}"]


def fold_view(fold: Mapping[str, Any]) -> dict[str, Any]:
    """Frozen-comparable part of an outer-fold result (no diagnostics, no private keys)."""

    missing = [k for k in FOLD_KEYS if k not in fold]
    if missing:
        raise ReproductionError(f"outer-fold result lacks {missing}")
    return jsonable({k: fold[k] for k in FOLD_KEYS})


def verify_fold(frozen_results: Mapping[str, Any], target: str, fold: Mapping[str, Any],
                cluster_of: Mapping[Any, Any]) -> dict[str, Any]:
    """All frozen primary quantities of one outer fold; raises on any mismatch."""

    frozen = frozen_results["by_progress"][str(PROGRESS)]["transfer"][target]
    problems = compare(fold_view(frozen), fold_view(fold), f"transfer.{target}")
    pm = frozen_results["primary_metrics"][target]
    got_pm = {"transfer": fold["target_ranking"]["within_unit_auroc"],
              "fpr_deviation": fold["target_all_runs"]["false_alarm_deviation"],
              "fpr_deviation_mixed_unit_runs":
                  fold["target_mixed_unit_runs"]["false_alarm_deviation"]}
    problems += compare({k: pm[k] for k in got_pm}, got_pm, f"primary_metrics.{target}")
    boot = ftm.cluster_bootstrap(fold["_unit_credits"], cluster_of)
    problems += compare(frozen_results["bootstrap"][target]["transfer"], jsonable(boot),
                        f"bootstrap.{target}.transfer")
    if problems:
        raise ReproductionError("; ".join(problems[:20]))
    return {"fold_keys": list(FOLD_KEYS), "primary_metrics": sorted(got_pm),
            "bootstrap_transfer": True, "mismatches": 0}


# -- rates --------------------------------------------------------------------------


def confusion(alarm: np.ndarray, y: np.ndarray) -> dict[str, int]:
    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    return {"tp": int((alarm & (y == 1)).sum()), "fp": int((alarm & (y == 0)).sum()),
            "tn": int((~alarm & (y == 0)).sum()), "fn": int((~alarm & (y == 1)).sum())}


def weighted_rate(alarm: np.ndarray, units: np.ndarray, families: np.ndarray) -> float | None:
    """Alarm share under ``ftm.run_weights`` (equal family, unit, run) over the given runs."""

    if len(alarm) == 0:
        return None
    w = ftm.run_weights(np.asarray(units, dtype=object), np.asarray(families, dtype=object))
    return float(np.sum(w * np.asarray(alarm, float)) / np.sum(w))


def _minus(rate: float | None) -> float | None:
    return None if rate is None else rate - TARGET_FPR


def operating_summary(alarm: np.ndarray, y: np.ndarray, units: np.ndarray,
                      families: np.ndarray) -> dict[str, Any]:
    """Counts, unweighted and weighted rates, and differences from the 0.10 target."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    c = confusion(alarm, y)
    neg, pos = y == 0, y == 1
    fpr = c["fp"] / (c["fp"] + c["tn"]) if neg.any() else None
    tpr = c["tp"] / (c["tp"] + c["fn"]) if pos.any() else None
    wfpr = weighted_rate(alarm[neg], units[neg], families[neg])
    wtpr = weighted_rate(alarm[pos], units[pos], families[pos])
    return {"runs": int(len(y)), "failures": int(pos.sum()), "successes": int(neg.sum()),
            "confusion": c,
            "false_alarm_rate": fpr, "false_alarm_rate_minus_target": _minus(fpr),
            "detection_rate": tpr,
            "weighted_false_alarm_rate": wfpr,
            "weighted_false_alarm_rate_minus_target": _minus(wfpr),
            "weighted_detection_rate": wtpr,
            "weighted_units": {"successes": len(set(units[neg].tolist())),
                               "failures": len(set(units[pos].tolist()))}}


# -- bootstrap ------------------------------------------------------------------------


def cluster_table(alarm: np.ndarray, y: np.ndarray, units: np.ndarray,
                  clusters: np.ndarray) -> dict[str, Any]:
    """Per-cluster sufficient statistics; each unit must lie in one cluster."""

    alarm, y = np.asarray(alarm, bool), np.asarray(y, int)
    unit_cluster: dict[Any, Any] = {}
    for u, c in zip(units, clusters):
        if unit_cluster.setdefault(u, c) != c:
            raise ValueError(f"unit {u} spans clusters")
    per_unit: dict[Any, list[int]] = defaultdict(lambda: [0, 0, 0, 0])  # neg, fp, pos, tp
    for a, lab, u in zip(alarm, y, units):
        s = per_unit[u]
        s[2 * int(lab)] += 1
        s[2 * int(lab) + 1] += int(a)
    names = sorted(set(unit_cluster.values()), key=str)
    index = {c: i for i, c in enumerate(names)}
    k = len(names)
    t = {key: np.zeros(k) for key in ("neg", "fp", "pos", "tp", "neg_units", "neg_share",
                                      "pos_units", "pos_share")}
    for u, (neg, fp, pos, tp) in per_unit.items():
        i = index[unit_cluster[u]]
        t["neg"][i] += neg
        t["fp"][i] += fp
        t["pos"][i] += pos
        t["tp"][i] += tp
        if neg:
            t["neg_units"][i] += 1
            t["neg_share"][i] += fp / neg
        if pos:
            t["pos_units"][i] += 1
            t["pos_share"][i] += tp / pos
    t["clusters"] = names
    return t


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(len(num), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def resample_stats(table: Mapping[str, Any], draws: np.ndarray) -> dict[str, np.ndarray]:
    """Every bootstrap statistic for each row of cluster indices in ``draws``."""

    s = {k: table[k][draws].sum(axis=1) for k in ("neg", "fp", "pos", "tp", "neg_units",
                                                  "neg_share", "pos_units", "pos_share")}
    fpr = _ratio(s["fp"], s["neg"])
    wfpr = _ratio(s["neg_share"], s["neg_units"])
    return {"false_alarm_rate": fpr, "detection_rate": _ratio(s["tp"], s["pos"]),
            "false_alarm_rate_minus_target": fpr - TARGET_FPR,
            "weighted_false_alarm_rate": wfpr,
            "weighted_false_alarm_rate_minus_target": wfpr - TARGET_FPR,
            "weighted_detection_rate": _ratio(s["pos_share"], s["pos_units"])}


def bootstrap_operating(alarm: np.ndarray, y: np.ndarray, units: np.ndarray,
                        clusters: np.ndarray, *, resamples: int = RESAMPLES,
                        seed: int = SEED) -> dict[str, Any]:
    """Task-cluster percentile bootstrap of operating rates for one family."""

    table = cluster_table(alarm, y, units, clusters)
    k = len(table["clusters"])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(resamples, k))
    point = resample_stats(table, np.arange(k)[None, :])
    stats = resample_stats(table, draws)
    out: dict[str, Any] = {"clusters": k, "units": len(set(np.asarray(units).tolist())),
                           "resamples": resamples, "seed": seed,
                           "interval": "percentile 2.5/97.5, numpy.quantile linear"}
    for name in BOOTSTRAP_STATS:
        v = stats[name]
        ok = ~np.isnan(v)
        p = float(point[name][0])
        out[name] = {
            "point": None if math.isnan(p) else p,
            "ci95": [float(np.quantile(v[ok], 0.025)), float(np.quantile(v[ok], 0.975))]
            if ok.any() else None,
            "undefined_resamples": int((~ok).sum())}
    return out


# -- predictions ----------------------------------------------------------------------


def sensitivity_memberships(data: ftm.Data) -> dict[str, np.ndarray]:
    """Per declared sensitivity: kept by its rule (bool) inside its family, None elsewhere."""

    out = {}
    for name, column in SENSITIVITY_COLUMNS.items():
        family = ftm.SENSITIVITIES[name][0]
        keep = ftm.sensitivity_mask(data, name)
        col = np.empty(len(data), dtype=object)
        col[:] = None
        inside = data.family == family
        col[inside] = [bool(v) for v in keep[inside]]
        out[column] = col
    swe = np.empty(len(data), dtype=object)
    swe[:] = None
    for i in np.flatnonzero(data.family == "swe"):
        swe[i] = data.flags[i].get("swe_source")
    out["swe_source"] = swe
    return out


def target_records(data: ftm.Data, target: str, fold: Mapping[str, Any],
                   memberships: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """One record per complete target run, sorted by run id."""

    ok = ftm.complete(data, PROGRESS) & (data.family == target)
    cal = fold["calibration"]
    scores = np.asarray(fold["_scores"], float)
    risk = ftm.calibrate(scores, cal["slope"], cal["intercept"])
    threshold = float(fold["threshold"])
    mixed = ftm.mixed_units(data.unit, data.y, ok)
    rows = []
    for i in np.flatnonzero(ok):
        if not math.isfinite(scores[i]):
            raise ReproductionError(f"non-finite score for complete target run {i}")
        row = {"run_id": str(data.run_id[i]), "family": str(data.family[i]),
               "unit_id": str(data.unit[i]), "cluster_id": str(data.cluster[i]),
               "label": int(data.y[i]), "raw_score": float(scores[i]),
               "calibrated_risk": float(risk[i]), "threshold": threshold,
               "alarm": bool(risk[i] >= threshold), "mixed_unit": data.unit[i] in mixed}
        row.update({c: memberships[c][i] for c in (*SENSITIVITY_COLUMNS.values(),
                                                    "swe_source")})
        rows.append(row)
    rows.sort(key=lambda r: r["run_id"])
    return rows


def _arrays(rows: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    return {"y": np.array([r["label"] for r in rows], int),
            "score": np.array([r["raw_score"] for r in rows], float),
            "risk": np.array([r["calibrated_risk"] for r in rows], float),
            "alarm": np.array([r["alarm"] for r in rows], bool),
            "mixed": np.array([r["mixed_unit"] for r in rows], bool),
            "unit": np.array([r["unit_id"] for r in rows], dtype=object),
            "cluster": np.array([r["cluster_id"] for r in rows], dtype=object),
            "family": np.array([r["family"] for r in rows], dtype=object)}


def verify_records(frozen_fold: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
                   ) -> None:
    """Aggregates recomputed from saved per-run records equal the frozen ones."""

    a = _arrays(rows)
    threshold = frozen_fold["threshold"]
    if {r["threshold"] for r in rows} != {threshold}:
        raise ReproductionError("per-run threshold differs from the frozen threshold")
    got = {"target_all_runs": ftm.operating_metrics(a["risk"], a["y"], threshold),
           "target_mixed_unit_runs": ftm.operating_metrics(a["risk"][a["mixed"]],
                                                           a["y"][a["mixed"]], threshold),
           "within_unit_auroc": ftm.within_unit_auroc(a["score"], a["y"], a["unit"])}
    want = {k: frozen_fold[k] for k in ("target_all_runs", "target_mixed_unit_runs")}
    want["within_unit_auroc"] = frozen_fold["target_ranking"]["within_unit_auroc"]
    problems = compare(want, jsonable(got), f"records.{frozen_fold['target']}")
    c = confusion(a["alarm"], a["y"])
    fpr = frozen_fold["target_all_runs"]["false_alarm_rate"]
    tpr = frozen_fold["target_all_runs"]["detection_rate"]
    if c["fp"] / (c["fp"] + c["tn"]) != fpr or c["tp"] / (c["tp"] + c["fn"]) != tpr:
        problems.append("confusion counts do not give the frozen rates exactly")
    if problems:
        raise ReproductionError("; ".join(problems[:20]))


# -- logical hash and parquet -----------------------------------------------------------


def _canonical(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value {value!r}")
        return repr(value)
    return value


def logical_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """SHA-256 of canonical JSON lines in ``COLUMNS`` order (float ``repr``)."""

    digest = hashlib.sha256()
    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError(f"columns {sorted(set(row) ^ set(COLUMNS))} differ from schema")
        line = json.dumps([[k, _canonical(row[k])] for k in COLUMNS], separators=(",", ":"),
                          ensure_ascii=True)
        digest.update(line.encode("ascii") + b"\n")
    return digest.hexdigest()


def arrow_schema():
    import pyarrow as pa

    fields = [pa.field("run_id", pa.string(), nullable=False),
              pa.field("family", pa.string(), nullable=False),
              pa.field("unit_id", pa.string(), nullable=False),
              pa.field("cluster_id", pa.string(), nullable=False),
              pa.field("label", pa.int8(), nullable=False),
              pa.field("raw_score", pa.float64(), nullable=False),
              pa.field("calibrated_risk", pa.float64(), nullable=False),
              pa.field("threshold", pa.float64(), nullable=False),
              pa.field("alarm", pa.bool_(), nullable=False),
              pa.field("mixed_unit", pa.bool_(), nullable=False)]
    fields += [pa.field(c, pa.bool_(), nullable=True) for c in SENSITIVITY_COLUMNS.values()]
    fields.append(pa.field("swe_source", pa.string(), nullable=True))
    return pa.schema(fields)


def parquet_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .feature_table import PARQUET_SETTINGS

    for row in rows:
        if tuple(row) != COLUMNS:
            raise ValueError(f"columns {sorted(set(row) ^ set(COLUMNS))} differ from schema")
    table = pa.Table.from_pydict({c: [r[c] for r in rows] for c in COLUMNS},
                                 schema=arrow_schema())
    buffer = io.BytesIO()
    pq.write_table(table, buffer, **PARQUET_SETTINGS)
    return buffer.getvalue()


def read_predictions(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if tuple(table.column_names) != COLUMNS:
        raise ValueError(f"parquet columns {table.column_names} != declared")
    return table.to_pylist()


def write_new(path: Path, data: bytes) -> str:
    """Create ``path`` exclusively (never overwrite); return its SHA-256."""

    with open(path, "xb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def existing_outputs(root: Path, paths: Sequence[str] = OUTPUT_PATHS) -> list[str]:
    return [p for p in paths if (Path(root) / p).exists()]


# -- analysis -------------------------------------------------------------------------


def interpretation(per_family: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Does equal-unit weighting flip any family's frozen calibration verdict?"""

    out, flips = {}, []
    for fam, v in per_family.items():
        t = v["target_all_runs"]
        unweighted = t["false_alarm_rate"]
        weighted = t["weighted_false_alarm_rate"]
        u_ok = ftm.v_ok(None if unweighted is None else abs(unweighted - TARGET_FPR))
        w_ok = ftm.v_ok(None if weighted is None else abs(weighted - TARGET_FPR))
        ci = v["bootstrap"]["weighted_false_alarm_rate"]["ci95"]
        lo, hi = TARGET_FPR - CALIBRATION_TOLERANCE, TARGET_FPR + CALIBRATION_TOLERANCE
        source = v["source_calibration"]["false_alarm_rate"]
        out[fam] = {"unweighted_within_tolerance": u_ok, "weighted_within_tolerance": w_ok,
                    "verdict_changes": u_ok != w_ok,
                    "source_unweighted_within_tolerance": ftm.v_ok(
                        None if source is None else abs(source - TARGET_FPR)),
                    "weighted_ci95_overlaps_tolerance_band":
                        ci is not None and ci[1] >= lo - 1e-12 and ci[0] <= hi + 1e-12}
        if u_ok != w_ok:
            flips.append(fam)
    return {"rule": "a family is calibrated when |FPR - 0.10| <= 0.05 (frozen criterion); "
            "weighting changes the interpretation if any family's verdict flips",
            "by_family": out, "families_with_changed_verdict": sorted(flips),
            "changes_calibration_collapse_interpretation": bool(flips)}


def analyze(prereg: Mapping[str, Any], data: ftm.Data, frozen: Mapping[str, Any], *,
            fold_fn=None, resamples: int = RESAMPLES, seed: int = SEED
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Refit, verify, and derive records and the audit; raises before returning on mismatch."""

    if prereg["primary_progress"] != PROGRESS:
        raise ReproductionError("primary progress is not 75")
    fold_fn = fold_fn or ftm.outer_fold
    families = [f["id"] for f in prereg["primary_families"]]
    cluster_of = dict(zip(data.unit, data.cluster))
    memberships = sensitivity_memberships(data)
    ok = ftm.complete(data, PROGRESS)
    records: list[dict[str, Any]] = []
    per_family: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    for target in families:
        fold = fold_fn(data, PROGRESS, target, prereg)
        verification[target] = verify_fold(frozen, target, fold, cluster_of)
        frozen_fold = frozen["by_progress"][str(PROGRESS)]["transfer"][target]
        rows = target_records(data, target, fold, memberships)
        verify_records(frozen_fold, rows)
        verification[target]["records_reproduce_aggregates"] = True
        records += rows
        a = _arrays(rows)
        risk = ftm.calibrate(np.asarray(fold["_scores"], float), fold["calibration"]["slope"],
                             fold["calibration"]["intercept"])
        cal = ok & (data.family != target) & (data.partition == "calibration")
        src_alarm = risk[cal] >= fold["threshold"]
        source = operating_summary(src_alarm, data.y[cal], data.unit[cal], data.family[cal])
        if compare(frozen_fold["source_calibration"]["false_alarm_rate"],
                   source["false_alarm_rate"]):
            raise ReproductionError(f"{target}: source calibration FPR not reproduced")
        if source["weighted_false_alarm_rate"] > TARGET_FPR + 1e-12:
            raise ReproductionError(f"{target}: frozen-weighted source FPR exceeds 0.10")
        mixed = a["mixed"]
        per_family[target] = {
            "threshold": fold["threshold"], "C": fold["C"],
            "calibration": fold["calibration"],
            "target_all_runs": operating_summary(a["alarm"], a["y"], a["unit"], a["family"]),
            "target_mixed_unit_runs": operating_summary(a["alarm"][mixed], a["y"][mixed],
                                                        a["unit"][mixed], a["family"][mixed]),
            "source_calibration": {**source, "source_families": sorted(
                set(data.family[cal].tolist()))},
            "bootstrap": bootstrap_operating(a["alarm"], a["y"], a["unit"], a["cluster"],
                                             resamples=resamples, seed=seed),
        }
    records.sort(key=lambda r: (r["family"], r["run_id"]))
    audit = {"per_family": per_family, "verification": verification,
             "interpretation": interpretation(per_family)}
    return records, audit


# -- report ---------------------------------------------------------------------------


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.2f}%"


def _pp(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:+.2f} pp"


def _ci(b: Mapping[str, Any], name: str, fmt=_pct) -> str:
    ci = b[name]["ci95"]
    return "n/a" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"


FAMILY_NAMES = {"swe": "SWE", "mcp": "MCP", "general_assistant": "General assistant",
                "computer_use": "Computer use"}


def markdown(audit: Mapping[str, Any]) -> str:
    fams = list(audit["per_family"])
    name = {f: FAMILY_NAMES.get(f, f) for f in fams}
    lines = [
        "# Calibration weighting audit (post-result diagnostic)",
        "",
        "Deterministic reproduction of the frozen 75%-progress primary pairwise linear "
        "model; not a new prediction experiment. The frozen result branch "
        f"(`{audit['frozen_result_branch']}`), threshold, calibration and every frozen "
        "artifact are unchanged. Weighted rates are descriptive.",
        "",
        f"- Frozen results: `{RESULTS_PATH}` SHA-256 `{audit['inputs']['results_sha256']}`",
        f"- Predictions: `{PREDICTIONS_PATH}` SHA-256 "
        f"`{audit['predictions']['sha256']}`, logical SHA-256 "
        f"`{audit['predictions']['logical_sha256']}`, {audit['predictions']['rows']:,} rows",
        f"- Reproduction: all four outer folds matched C, C-selection table, coefficients, "
        f"calibration, threshold and aggregate metrics (rtol {RTOL:g}, atol {ATOL:g}); "
        "aggregates recomputed from the saved per-run rows also match.",
        "",
        "## Exact confusion counts (all complete target runs, frozen threshold)",
        "",
        "| Family | Runs | Failures | Successes | TP | FP | TN | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in fams:
        t = audit["per_family"][f]["target_all_runs"]
        c = t["confusion"]
        lines.append(f"| {name[f]} | {t['runs']:,} | {t['failures']:,} | {t['successes']:,} | "
                     f"{c['tp']:,} | {c['fp']:,} | {c['tn']:,} | {c['fn']:,} |")
    lines += ["", "Mixed-unit target runs:", "",
              "| Family | Runs | TP | FP | TN | FN | FPR | TPR |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f in fams:
        t = audit["per_family"][f]["target_mixed_unit_runs"]
        c = t["confusion"]
        lines.append(f"| {name[f]} | {t['runs']:,} | {c['tp']:,} | {c['fp']:,} | {c['tn']:,} "
                     f"| {c['fn']:,} | {_pct(t['false_alarm_rate'])} | "
                     f"{_pct(t['detection_rate'])} |")
    lines += ["", "## False-alarm transport (source target 10%)", "",
              "| Held-out family | Source cal. FPR unweighted | Source cal. FPR frozen-weighted "
              "| Target FPR unweighted | Target FPR equal-unit | Target TPR unweighted "
              "| Target TPR equal-unit |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for f in fams:
        v = audit["per_family"][f]
        s, t = v["source_calibration"], v["target_all_runs"]
        lines.append(
            f"| {name[f]} | {_pct(s['false_alarm_rate'])} "
            f"({_pp(s['false_alarm_rate_minus_target'])}) | "
            f"{_pct(s['weighted_false_alarm_rate'])} "
            f"({_pp(s['weighted_false_alarm_rate_minus_target'])}) | "
            f"{_pct(t['false_alarm_rate'])} ({_pp(t['false_alarm_rate_minus_target'])}) | "
            f"{_pct(t['weighted_false_alarm_rate'])} "
            f"({_pp(t['weighted_false_alarm_rate_minus_target'])}) | "
            f"{_pct(t['detection_rate'])} | {_pct(t['weighted_detection_rate'])} |")
    lines += ["", "Parentheses: difference from 0.10. With one target family the frozen "
              "equal-family/equal-unit scheme reduces to equal-unit/equal-run weighting, so the "
              "equal-unit column is also the source-scheme target rate.", "",
              "## Task-cluster bootstrap 95% intervals", "",
              f"{RESAMPLES:,} resamples, seed {SEED}, clusters resampled within family; "
              "weights recomputed in every resample.", "",
              "| Family | Clusters | Target FPR | Target TPR | FPR - 0.10 | Weighted FPR "
              "| Weighted FPR - 0.10 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for f in fams:
        b = audit["per_family"][f]["bootstrap"]
        lines.append(f"| {name[f]} | {b['clusters']:,} | {_ci(b, 'false_alarm_rate')} | "
                     f"{_ci(b, 'detection_rate')} | "
                     f"{_ci(b, 'false_alarm_rate_minus_target', _pp)} | "
                     f"{_ci(b, 'weighted_false_alarm_rate')} | "
                     f"{_ci(b, 'weighted_false_alarm_rate_minus_target', _pp)} |")
    interp = audit["interpretation"]
    lines += ["", "## Interpretation", "", f"Rule: {interp['rule']}.", "",
              "| Family | Unweighted within ±5 pp | Weighted within ±5 pp | Verdict changes "
              "| Weighted CI overlaps 5–15% |", "|---|---|---|---|---|"]
    for f in fams:
        v = interp["by_family"][f]
        lines.append(f"| {name[f]} | {v['unweighted_within_tolerance']} | "
                     f"{v['weighted_within_tolerance']} | {v['verdict_changes']} | "
                     f"{v['weighted_ci95_overlaps_tolerance_band']} |")
    lines += ["", audit["interpretation_text"], "", "## Method", ""]
    lines += [f"- {m}" for m in audit["method"]]
    return "\n".join(lines) + "\n"


METHOD = (
    "Each outer fold is refitted with the unchanged ftm.outer_fold (primary pairwise linear "
    "model, frozen C grid and leave-one-source-family-out C selection); tree, pooled, "
    "ablation and shuffle analyses are not run.",
    "Before any output is written, C, the C-selection table, coefficients, calibration "
    "slope/intercept/fallback, threshold, source row counts, isolation stages, target ranking, "
    "all-run and mixed-unit operating metrics, source-calibration metrics, source-eval ranking, "
    "primary_metrics entries and the frozen transfer AUROC bootstrap must equal "
    "failure_transfer_results.json within the stated tolerance.",
    "Alarm = calibrated risk >= frozen threshold, the frozen operating rule.",
    "Unweighted target rates are the preregistered deployment rates (clarification 8).",
    "Weighted false-alarm rates use ftm.run_weights over the evaluated successful runs, the "
    "scheme used to choose the frozen threshold; weighted detection rates use it over the "
    "evaluated failed runs.",
    "Source calibration rates use the complete source-family calibration-partition runs of "
    "the outer fold; the frozen-weighted source FPR is <= 0.10 by construction of the "
    "threshold.",
    "Bootstrap: within family, task clusters drawn with replacement using a fresh "
    "numpy.random.default_rng(31415) per family; 2,000 resamples; every statistic shares "
    "the draws; each drawn unit copy is its own unit when weights are recomputed; percentile "
    "intervals; point estimates are the original-sample values and stay primary.",
    "The prediction file holds identifiers, label, scores, threshold, alarm, mixed-unit "
    "membership and declared sensitivity memberships only; no task, message, tool, argument "
    "or output text.",
)


def interpretation_text(audit: Mapping[str, Any]) -> str:
    interp = audit["interpretation"]
    parts = []
    for fam, v in audit["per_family"].items():
        t, s = v["target_all_runs"], v["source_calibration"]
        parts.append(f"{FAMILY_NAMES.get(fam, fam)}: source {_pct(s['false_alarm_rate'])} "
                     f"unweighted / {_pct(s['weighted_false_alarm_rate'])} weighted; target "
                     f"{_pct(t['false_alarm_rate'])} unweighted / "
                     f"{_pct(t['weighted_false_alarm_rate'])} equal-unit")
    verdict = ("Equal-unit weighting changes the calibration verdict for "
               + ", ".join(interp["families_with_changed_verdict"]) + "."
               if interp["changes_calibration_collapse_interpretation"] else
               "Equal-unit weighting does not change the calibration-collapse interpretation: "
               "no family's verdict under the frozen ±5 pp criterion flips. This check rules "
               "out the tested aggregate weighting explanation; prevalence, unit composition, "
               "and other dataset shifts may still contribute.")
    return "; ".join(parts) + ". " + verdict


def code_sha256(root: Path, paths: Sequence[str]) -> dict[str, str]:
    return {p: ftm.sha256_file(Path(root) / p) for p in paths}
