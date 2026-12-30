"""Failure-transfer experiment under the frozen preregistration.

Spec: ``manifests/failure_transfer_preregistration.json`` (raw and canonical SHA-256
pinned below). This module implements the frozen analysis; the runner
(``scripts/run_failure_transfer.py``) defaults to a dry run that fits nothing.

Notation
    ``y`` is 1 for a failed run and 0 for a successful run, so higher scores mean
    higher predicted failure risk. A *mixed unit* is a strict unit with at least
    one complete failed and one complete successful run, recomputed after
    complete-case exclusion at each progress point.

Implementation clarifications (the frozen text does not fix these; each choice
is made before any model result and recorded in the plan):

1. Pair weights. Each source family carries total weight ``U / F`` (``U`` mixed
   units over ``F`` families in the fit set); a unit gets an equal share of its
   family; its success-failure pairs share the unit weight equally; each pair's
   two mirrored examples get half. Total weight is ``U``. The pairwise model has
   no intercept because mirrored examples make the optimal intercept zero.
2. Run weights (pooled model, calibration, threshold): equal family, equal unit
   within family, equal run within unit, normalized to mean 1.
3. C ties: mean validation AUROC values equal after rounding to 12 decimals are
   ties; the smaller C wins. The same rule selects the tree configuration, with
   the grid order (simplest first) breaking ties.
4. Threshold: false-alarm rate is the run-weighted share of successful source
   calibration runs with calibrated risk ``>= t``. Candidates are the distinct
   risks plus one value above the maximum; the smallest candidate with
   rate ``<= 0.10`` is chosen, so a tied risk group is flagged entirely or not
   at all (the high threshold wins on ties).
5. Target ranking always uses raw rank scores. The calibration sigmoid must be
   nondecreasing: if the unconstrained slope is negative it is replaced by slope
   0 and the logit of the weighted source prevalence (``calibration_fallback``).
6. Within-family reference: outer loop over the five manifest folds of the
   family; C is chosen by leave-one-fold-out over the four training folds only,
   then refit on all four. Each unit lies in one fold, so pooled out-of-fold
   unit credits give the family AUROC. This is the non-leaky reading of
   "five grouped folds".
7. Logistic-regression models are deterministic (lbfgs); they are fitted once and
   reported as seed-invariant. Seeds drive the tree diagnostic, the
   within-unit outcome shuffle and the bootstrap (seed 31415).
8. Target realized false-alarm and detection rates are unweighted (deployment
   prevalence); ranking metrics are equal-unit.
9. Debiased ECE: 15 equal-mass bins, squared calibration error minus the
   per-bin label-variance bias term, square root of the clipped value.
10. Holm correction is applied to one-sided paired task-cluster bootstrap
    p-values of (primary AUROC - call_count-only AUROC) per held-out family.

The full decision record, with code paths, is
``manifests/failure_transfer_implementation_clarifications.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PREREG_PATH = "manifests/failure_transfer_preregistration.json"
PREREG_RAW_SHA256 = "9a967136977ebf6ccc2b1531e22cd43431c5f31e87110212587089d1330d3fad"
PREREG_CANONICAL_SHA256 = "9b00c6dc37a584edd0239d6b89a092da2c91d81fb1ddb612ba2b20593be35e59"
PROGRESS_LEVELS = (25, 50, 75, 100)
MAX_FPR = 0.10
TIE_DECIMALS = 12
ECE_BINS = 15
MANIFEST_COLUMNS = ("run_id", "dataset", "family", "unit_id", "cluster_id", "success",
                    "partition", "fold", "model_key", "flags")
CLARIFICATIONS_PATH = "manifests/failure_transfer_implementation_clarifications.json"
ABLATIONS = {
    "without_call_count": ("call_count",),
    "without_count_length": ("call_count", "unique_tool_count", "longest_same_tool_run"),
    "without_repetition": ("repeated_tool_fraction", "immediate_retry_rate",
                           "longest_same_tool_run", "longest_same_tool_run_fraction",
                           "top_tool_share", "first_tool_share", "revisit_fraction",
                           "last_new_tool_position"),
}
RECALIBRATION_SIZES = (20, 100)
# (pattern on normalized model key, lineage); first match wins; no match = unidentified
LINEAGE_RULES = (
    (r"^claude", "anthropic"),
    (r"^(gpt|o\d)", "openai"),
    (r"^(gemini|gemma)", "google"),
    (r"^qwen", "qwen"),
    (r"^deepseek", "deepseek"),
    (r"^glm", "zhipu"),
    (r"^grok", "xai"),
    (r"^kimi", "moonshot"),
)
# name -> (family, rule, frozen expected strict mixed units on all accepted runs or None)
SENSITIVITIES = {
    "computer_use_exclude_harness_bug": ("computer_use", "flags.harness_bug is false", 107),
    "computer_use_gelato_30b_only": ("computer_use", "model_key == gelato-30b", 76),
    "computer_use_exclude_status_only": ("computer_use", "flags.status_only is false", None),
    "computer_use_exclude_step_counter_gap": (
        "computer_use", "flags.step_counter_gap is false", None),
    "mcp_notion_postgres_only": ("mcp", "flags.mcp_service in {notion, postgres}", 208),
}
BREAKDOWNS = {"mcp": "mcp_service", "swe": "swe_source"}


class FrozenInputError(RuntimeError):
    """A frozen hash or complete-case count is not reproduced; nothing may run."""


class IsolationError(RuntimeError):
    """Held-out rows reached a fitting or selection stage."""


# -- frozen inputs ------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prereg(root: Path, *, raw: str = PREREG_RAW_SHA256,
                canonical: str = PREREG_CANONICAL_SHA256) -> dict[str, Any]:
    path = Path(root) / PREREG_PATH
    if sha256_file(path) != raw:
        raise FrozenInputError(f"preregistration raw sha256 != {raw}")
    prereg = json.loads(path.read_text())
    if canonical_sha256(prereg) != canonical:
        raise FrozenInputError(f"preregistration canonical sha256 != {canonical}")
    return prereg


def verify_frozen_inputs(root: Path, prereg: Mapping[str, Any],
                         logical_sha256: Callable[[Path], str] | None = None) -> dict[str, str]:
    """Every frozen file hash; the feature table's logical hash when a hasher is given."""

    checked = {}
    for name, spec in prereg["frozen_inputs"].items():
        if "path" not in spec:
            continue
        got = sha256_file(Path(root) / spec["path"])
        if got != spec["sha256"]:
            raise FrozenInputError(f"{name}: {spec['path']} sha256 {got} != {spec['sha256']}")
        checked[name] = got
    table = prereg["frozen_inputs"]["feature_table"]
    if logical_sha256 is not None:
        got = logical_sha256(Path(root) / table["path"])
        if got != table["logical_sha256"]:
            raise FrozenInputError(f"feature table logical sha256 {got} != frozen")
        checked["feature_table_logical"] = got
    return checked


# -- data -----------------------------------------------------------------------------


@dataclass
class Data:
    """Manifest rows aligned with feature matrices per progress level."""

    run_id: np.ndarray
    dataset: np.ndarray
    family: np.ndarray
    unit: np.ndarray
    cluster: np.ndarray
    partition: np.ndarray
    fold: np.ndarray
    y: np.ndarray  # 1 = failure
    X: dict[int, np.ndarray]  # progress -> (n, d) float with NaN
    features: tuple[str, ...]
    model_key: np.ndarray | None = None
    flags: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.run_id)

    def subset(self, mask: np.ndarray) -> Data:
        """Rows in ``mask``; used for predeclared family-restriction sensitivities."""

        def take(a):
            return None if a is None else a[mask]

        return Data(self.run_id[mask], self.dataset[mask], self.family[mask], self.unit[mask],
                    self.cluster[mask], self.partition[mask], self.fold[mask], self.y[mask],
                    {p: x[mask] for p, x in self.X.items()}, self.features,
                    take(self.model_key), take(self.flags))


def load_data(manifest_path: Path, table_rows: Sequence[Mapping[str, Any]],
              features: Sequence[str]) -> Data:
    """Join manifest outcomes and assignments to feature rows by run id."""

    manifest = json.loads(Path(manifest_path).read_text())
    columns = manifest["runs"]["columns"]
    pos = [columns.index(c) for c in MANIFEST_COLUMNS]
    rows = [[r[i] for i in pos] for r in manifest["runs"]["rows"]]
    del manifest
    return build_data(rows, table_rows, features)


def build_data(rows: Sequence[Sequence[Any]], table_rows: Sequence[Mapping[str, Any]],
               features: Sequence[str]) -> Data:
    cols = list(zip(*rows))
    run_id = np.array(cols[0], dtype=object)
    index = {rid: i for i, rid in enumerate(run_id)}
    if len(index) != len(run_id):
        raise FrozenInputError("duplicate manifest run ids")
    X = {p: np.full((len(run_id), len(features)), np.nan) for p in PROGRESS_LEVELS}
    filled = {p: np.zeros(len(run_id), bool) for p in PROGRESS_LEVELS}
    for row in table_rows:
        i = index.get(row["run_id"])
        if i is None:
            raise FrozenInputError(f"table run not in manifest: {row['run_id']}")
        p = int(row["progress"])
        if filled[p][i]:
            raise FrozenInputError(f"duplicate table row {row['run_id']}@{p}")
        filled[p][i] = True
        X[p][i] = [np.nan if row[f] is None else float(row[f]) for f in features]
    for p in PROGRESS_LEVELS:
        if not filled[p].all():
            raise FrozenInputError(f"progress {p}: {int((~filled[p]).sum())} runs lack rows")
    success = np.array(cols[5], dtype=object)
    if not all(isinstance(v, bool) for v in success):
        raise FrozenInputError("non-boolean outcome in manifest")
    model_key = np.array(cols[8], dtype=object) if len(cols) > 8 else None
    flags = np.empty(len(run_id), dtype=object)
    flags[:] = [dict(f or {}) for f in cols[9]] if len(cols) > 9 else [{}] * len(run_id)
    return Data(run_id, np.array(cols[1], dtype=object), np.array(cols[2], dtype=object),
                np.array(cols[3], dtype=object), np.array(cols[4], dtype=object),
                np.array(cols[6], dtype=object), np.array(cols[7], dtype=int),
                (~success.astype(bool)).astype(int), X, tuple(features), model_key, flags)


def complete(data: Data, progress: int) -> np.ndarray:
    return ~np.isnan(data.X[progress]).any(axis=1)


def mixed_units(units: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> set:
    mask = np.ones(len(units), bool) if mask is None else mask
    seen: dict[Any, set] = defaultdict(set)
    for u, label in zip(units[mask], y[mask]):
        seen[u].add(int(label))
    return {u for u, labels in seen.items() if labels == {0, 1}}


def family_counts(data: Data, progress: int | None = None) -> dict[str, dict[str, int]]:
    mask = np.ones(len(data), bool) if progress is None else complete(data, progress)
    out = {}
    for fam in sorted(set(data.family)):
        m = mask & (data.family == fam)
        out[fam] = {"runs": int(m.sum()), "mixed_units": len(mixed_units(data.unit, data.y, m))}
    return out


def check_frozen_counts(data: Data, prereg: Mapping[str, Any]) -> dict[str, Any]:
    """Accepted runs, strict mixed units and 75% complete-case counts per family."""

    progress = prereg["primary_progress"]
    every = family_counts(data)
    at = family_counts(data, progress)
    problems = []
    for spec in prereg["primary_families"]:
        fam = spec["id"]
        want = {"accepted_runs": spec["accepted_runs"],
                "strict_mixed_units": spec["strict_mixed_units"],
                f"complete_{progress}_runs": spec[f"complete_{progress}_runs"],
                f"complete_{progress}_mixed_units": spec[f"complete_{progress}_mixed_units"]}
        got = {"accepted_runs": every.get(fam, {}).get("runs"),
               "strict_mixed_units": every.get(fam, {}).get("mixed_units"),
               f"complete_{progress}_runs": at.get(fam, {}).get("runs"),
               f"complete_{progress}_mixed_units": at.get(fam, {}).get("mixed_units")}
        problems += [f"{fam}.{k}: {got[k]} != {v}" for k, v in want.items() if got[k] != v]
    extra = set(data.family) - {s["id"] for s in prereg["primary_families"]}
    if extra:
        problems.append(f"undeclared families {sorted(extra)}")
    if problems:
        raise FrozenInputError("; ".join(problems))
    return {"all": every, f"complete_{progress}": at}


def grouping_leaks(data: Data) -> dict[str, int]:
    out = {}
    for key, groups in (("unit", data.unit), ("cluster", data.cluster)):
        for name, values in (("fold", data.fold), ("partition", data.partition),
                             ("family", data.family)):
            spans: dict[Any, set] = defaultdict(set)
            for g, v in zip(groups, values):
                spans[g].add(v)
            out[f"{key}_across_{name}"] = sum(len(v) > 1 for v in spans.values())
    return out


# -- isolation guard ------------------------------------------------------------------


class IsolationGuard:
    """Rejects any row of ``forbidden`` at fitting and selection stages."""

    def __init__(self, forbidden: np.ndarray, label: str) -> None:
        self.forbidden = np.asarray(forbidden, bool)
        self.label = label
        self.stages: list[str] = []

    def check(self, rows: np.ndarray, stage: str) -> np.ndarray:
        rows = np.asarray(rows)
        mask = rows if rows.dtype == bool else np.isin(np.arange(len(self.forbidden)), rows)
        if (mask & self.forbidden).any():
            raise IsolationError(f"{self.label} rows reached {stage}")
        self.stages.append(stage)
        return mask


# -- metrics ------------------------------------------------------------------------


def unit_credits(scores: np.ndarray, y: np.ndarray, units: np.ndarray,
                 mask: np.ndarray | None = None) -> dict[Any, tuple[float, int]]:
    """Mixed unit -> (mean pair credit, pair count): 1 if failure scores higher, 0.5 tie."""

    mask = np.ones(len(units), bool) if mask is None else mask
    groups: dict[Any, list[int]] = defaultdict(list)
    for i in np.flatnonzero(mask):
        groups[units[i]].append(i)
    out = {}
    for u, idx in groups.items():
        s, lab = scores[idx], y[idx]
        f, k = s[lab == 1], s[lab == 0]
        if len(f) and len(k):
            diff = f[:, None] - k[None, :]
            credit = (diff > 0).sum() + 0.5 * (diff == 0).sum()
            out[u] = (float(credit / diff.size), int(diff.size))
    return out


def within_unit_auroc(scores, y, units, mask=None) -> float | None:
    credits = unit_credits(np.asarray(scores, float), np.asarray(y), np.asarray(units), mask)
    return float(np.mean([c for c, _ in credits.values()])) if credits else None


def family_auroc(scores, y, units, families, mask=None) -> dict[str, Any]:
    """Equal-unit AUROC per family and the equal-family mean."""

    mask = np.ones(len(units), bool) if mask is None else mask
    per = {}
    for fam in sorted(set(families[mask])):
        per[fam] = within_unit_auroc(scores, y, units, mask & (families == fam))
    valid = [v for v in per.values() if v is not None]
    return {"by_family": per, "family_mean": float(np.mean(valid)) if valid else None}


def pair_counts(y, units, mask) -> dict[str, int]:
    groups: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
    for u, lab in zip(units[mask], y[mask]):
        groups[u][int(lab)] += 1
    within = sum(a * b for a, b in groups.values())
    fails = int(y[mask].sum())
    total = fails * (int(mask.sum()) - fails)
    return {"within_unit_pairs": within, "pooled_pairs": total,
            "mixed_units": sum(a > 0 and b > 0 for a, b in groups.values())}


def debiased_ece(prob: np.ndarray, y: np.ndarray, bins: int = ECE_BINS) -> float | None:
    n = len(prob)
    if n < 2 * bins:
        return None
    order = np.argsort(prob, kind="stable")
    total = 0.0
    for part in np.array_split(order, bins):
        m = len(part)
        if m < 2:
            continue
        p, t = prob[part].mean(), y[part].mean()
        total += m / n * ((t - p) ** 2 - t * (1 - t) / (m - 1))
    return float(math.sqrt(max(total, 0.0)))


def pooled_metrics(prob: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Threshold-free run-level metrics for diagnostic models."""

    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    both = (y == 1).any() and (y == 0).any()
    return {"runs": int(len(y)),
            "pooled_auroc": float(roc_auc_score(y, prob)) if both else None,
            "auprc": float(average_precision_score(y, prob)) if both else None,
            "brier": float(brier_score_loss(y, prob)) if len(y) else None,
            "debiased_ece": debiased_ece(prob, y.astype(float))}


def operating_metrics(risk: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

    flag = risk >= threshold
    neg, pos = y == 0, y == 1
    both = pos.any() and neg.any()
    fpr = float(flag[neg].mean()) if neg.any() else None
    return {
        "runs": int(len(y)), "failures": int(pos.sum()),
        "false_alarm_rate": fpr,
        "false_alarm_deviation": None if fpr is None else abs(fpr - MAX_FPR),
        "detection_rate": float(flag[pos].mean()) if pos.any() else None,
        "pooled_auroc": float(roc_auc_score(y, risk)) if both else None,
        "auprc": float(average_precision_score(y, risk)) if both else None,
        "brier": float(brier_score_loss(y, risk)) if len(y) else None,
        "debiased_ece": debiased_ece(risk, y.astype(float)),
    }


# -- weights and examples ---------------------------------------------------------------


def run_weights(units: np.ndarray, families: np.ndarray) -> np.ndarray:
    """Equal family, equal unit within family, equal run within unit; mean 1."""

    w = np.zeros(len(units))
    fams = sorted(set(families))
    for fam in fams:
        fm = families == fam
        us = sorted(set(units[fm]))
        for u in us:
            um = fm & (units == u)
            w[um] = 1.0 / len(fams) / len(us) / um.sum()
    return w * len(w) / w.sum() if len(w) else w


def pair_examples(X: np.ndarray, y: np.ndarray, units: np.ndarray, families: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirrored failure-minus-success differences and weights (clarification 1)."""

    by_fam: dict[str, dict[Any, tuple[np.ndarray, np.ndarray]]] = defaultdict(dict)
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, u in enumerate(units):
        groups[u].append(i)
    for u, idx in groups.items():
        idx = np.array(idx)
        f, s = idx[y[idx] == 1], idx[y[idx] == 0]
        if len(f) and len(s):
            fam = families[idx[0]]
            if (families[idx] != fam).any():
                raise ValueError(f"unit {u} spans families")
            by_fam[fam][u] = (f, s)
    total_units = sum(len(v) for v in by_fam.values())
    diffs, labels, weights = [], [], []
    for fam in sorted(by_fam):
        fam_weight = total_units / len(by_fam)
        for u in sorted(by_fam[fam], key=str):
            f, s = by_fam[fam][u]
            d = (X[f][:, None, :] - X[s][None, :, :]).reshape(-1, X.shape[1])
            w = fam_weight / len(by_fam[fam]) / len(d) / 2.0
            diffs += [d, -d]
            labels += [np.ones(len(d)), np.zeros(len(d))]
            weights += [np.full(len(d), w), np.full(len(d), w)]
    if not diffs:
        raise ValueError("no mixed units to build pairs from")
    return np.vstack(diffs), np.concatenate(labels), np.concatenate(weights)


# -- models -----------------------------------------------------------------------------


def _scaler(X: np.ndarray):
    from sklearn.preprocessing import StandardScaler

    return StandardScaler().fit(X)


@dataclass
class Ranker:
    """A fitted score function with its own source-fitted scaler."""

    kind: str
    scaler: Any
    model: Any
    columns: tuple[int, ...]
    params: dict[str, Any] = field(default_factory=dict)

    def score(self, X: np.ndarray) -> np.ndarray:
        selected = X[:, list(self.columns)]
        complete_rows = ~np.isnan(selected).any(axis=1)
        scores = np.full(len(X), np.nan)
        Z = self.scaler.transform(selected[complete_rows])
        if self.kind == "pairwise":
            scores[complete_rows] = Z @ self.model.coef_.ravel()
        else:
            scores[complete_rows] = self.model.predict_proba(Z)[:, 1]
        return scores


def fit_pairwise(X, y, units, families, rows, C, columns, guard, max_iter=2000) -> Ranker:
    from sklearn.linear_model import LogisticRegression

    mask = guard.check(rows, "pairwise_fit")
    Xc = X[mask][:, list(columns)]
    scaler = _scaler(Xc)
    guard.check(mask, "scaler_fit")
    D, lab, w = pair_examples(scaler.transform(Xc), y[mask], units[mask], families[mask])
    model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=max_iter,
                               fit_intercept=False)
    model.fit(D, lab, sample_weight=w)
    return Ranker("pairwise", scaler, model, tuple(columns), {"C": C})


def fit_pooled(X, y, units, families, rows, C, columns, guard, max_iter=2000) -> Ranker:
    from sklearn.linear_model import LogisticRegression

    mask = guard.check(rows, "pooled_fit")
    Xc = X[mask][:, list(columns)]
    scaler = _scaler(Xc)
    model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=max_iter)
    model.fit(scaler.transform(Xc), y[mask], sample_weight=run_weights(units[mask],
                                                                        families[mask]))
    return Ranker("pooled", scaler, model, tuple(columns), {"C": C})


def fit_tree(X, y, units, families, rows, params, columns, guard, seed) -> Ranker:
    from sklearn.ensemble import HistGradientBoostingClassifier

    mask = guard.check(rows, "tree_fit")
    Xc = X[mask][:, list(columns)]
    scaler = _scaler(Xc)  # monotone; keeps one scoring path
    model = HistGradientBoostingClassifier(early_stopping=False, random_state=seed, **params)
    model.fit(scaler.transform(Xc), y[mask], sample_weight=run_weights(units[mask],
                                                                        families[mask]))
    return Ranker("tree", scaler, model, tuple(columns), dict(params, seed=seed))


def choose(scores: Sequence[tuple[Any, float | None]]) -> Any:
    """Highest score; ties (12 decimals) go to the earliest grid entry (smaller C)."""

    best, best_value = None, -math.inf
    for option, value in scores:
        if value is None:
            continue
        v = round(value, TIE_DECIMALS)
        if v > best_value:
            best, best_value = option, v
    if best is None:
        raise ValueError("no grid option produced a validation score")
    return best


def leave_one_group_out(fit: Callable[[np.ndarray, Any], Ranker], X, y, units, groups,
                        rows, grid, guard, stage: str) -> dict[str, Any]:
    """Mean equal-unit AUROC over held-out groups (families or folds) for every option."""

    mask = guard.check(rows, stage)
    held = sorted(set(groups[mask]), key=str)
    table = []
    for option in grid:
        values = []
        for g in held:
            train, val = mask & (groups != g), mask & (groups == g)
            model = fit(train, option)
            values.append(within_unit_auroc(model.score(X), y, units, val))
        valid = [v for v in values if v is not None]
        table.append((option, float(np.mean(valid)) if valid else None, values))
    chosen = choose([(o, m) for o, m, _ in table])
    return {"chosen": chosen, "held_out": [str(g) for g in held],
            "table": [{"option": o, "mean": m, "per_group": v} for o, m, v in table]}


# -- calibration and threshold ----------------------------------------------------------


def fit_calibration(scores: np.ndarray, y: np.ndarray, w: np.ndarray
                    ) -> tuple[float, float, bool]:
    """Nondecreasing sigmoid: (slope, intercept, fallback used).

    A negative unconstrained slope is replaced by slope 0 and the logit of the
    weighted prevalence of failures (clarification 5).
    """

    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y)
    if len(set(y.tolist())) < 2:
        raise ValueError("calibration needs both outcomes")
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=2000)
    model.fit(scores.reshape(-1, 1), y, sample_weight=w)
    slope, intercept = float(model.coef_[0, 0]), float(model.intercept_[0])
    if slope >= 0:
        return slope, intercept, False
    prevalence = float(np.sum(w * y) / np.sum(w))
    return 0.0, math.log(prevalence / (1 - prevalence)), True


def calibrate(scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(slope * scores + intercept)))


def select_threshold(risk: np.ndarray, w: np.ndarray, max_fpr: float = MAX_FPR) -> float:
    """Smallest candidate with weighted share of ``risk >= t`` at most ``max_fpr``."""

    if len(risk) == 0:
        raise ValueError("no successful calibration runs")
    w = np.asarray(w, float) / np.sum(w)
    values = np.unique(risk)
    candidates = list(values) + [math.nextafter(float(values[-1]), math.inf)]
    for t in candidates:
        if w[risk >= t].sum() <= max_fpr + 1e-12:
            return float(t)
    raise AssertionError("unreachable: top candidate flags nothing")


# -- outer folds ------------------------------------------------------------------------


def _columns(data: Data, names: Sequence[str]) -> tuple[int, ...]:
    return tuple(data.features.index(n) for n in names)


def outer_fold(data: Data, progress: int, target: str, spec: Mapping[str, Any], *,
               columns: Sequence[str] | None = None, diagnostics: bool = False,
               seeds: Sequence[int] = (), source_labels: np.ndarray | None = None,
               source_keep: np.ndarray | None = None) -> dict[str, Any]:
    """Primary transfer for one held-out family (zero target data).

    ``source_labels`` replaces outcomes for source rows only (falsification
    shuffle); target metrics always use the true outcomes. ``source_keep``
    restricts the source rows (lineage holdout); target rows are unaffected.
    """

    X, units, fams = data.X[progress], data.unit, data.family
    y_true = data.y
    y = y_true if source_labels is None else np.where(fams == target, y_true, source_labels)
    ok = complete(data, progress)
    target_rows = fams == target
    guard = IsolationGuard(target_rows, f"target family {target}")
    keep = np.ones(len(data), bool) if source_keep is None else np.asarray(source_keep, bool)
    fit_rows = ok & ~target_rows & keep & (data.partition == "fit")
    cal_rows = ok & ~target_rows & keep & (data.partition == "calibration")
    eval_rows = ok & ~target_rows & keep & (data.partition == "source_eval")
    names = tuple(columns or data.features)
    cols = _columns(data, names)
    model_spec = spec["models"]["primary_pairwise_linear"]

    def pairwise(rows, C):
        return fit_pairwise(X, y, units, fams, rows, C, cols, guard, model_spec["max_iter"])

    selection = leave_one_group_out(pairwise, X, y, units, fams, fit_rows,
                                    model_spec["C_grid"], guard, "C_selection")
    ranker = pairwise(fit_rows, selection["chosen"])
    scores = ranker.score(X)
    guard.check(cal_rows, "calibration")
    slope, intercept, fallback = fit_calibration(
        scores[cal_rows], y[cal_rows], run_weights(units[cal_rows], fams[cal_rows]))
    risk = calibrate(scores, slope, intercept)
    ok_success = cal_rows & (y == 0)
    guard.check(ok_success, "threshold_selection")
    threshold = select_threshold(risk[ok_success], run_weights(units[ok_success],
                                                               fams[ok_success]))
    tgt = ok & target_rows
    y = y_true  # target evaluation only from here on
    mixed = mixed_units(units, y, tgt)
    tgt_mixed = tgt & np.isin(units, list(mixed))
    credits = unit_credits(scores, y, units, tgt)
    pc = pair_counts(y, units, tgt)
    result = {
        "target": target, "progress": progress, "features": list(names),
        "C_selection": selection, "C": selection["chosen"],
        "coefficients": dict(zip(names, ranker.model.coef_.ravel().tolist())),
        "calibration": {"slope": slope, "intercept": intercept,
                        "calibration_fallback": fallback},
        "source_rows": {"fit": int(fit_rows.sum()), "calibration": int(cal_rows.sum()),
                        "source_eval": int(eval_rows.sum())},
        "threshold": threshold,
        "isolation_stages_checked": sorted(set(guard.stages)),
        "target_ranking": {
            "within_unit_auroc": within_unit_auroc(scores, y, units, tgt),
            "mixed_units": len(credits), **pc,
            "pooled_pairs_crossing_units_share":
                1 - pc["within_unit_pairs"] / pc["pooled_pairs"] if pc["pooled_pairs"] else None},
        "target_all_runs": operating_metrics(risk[tgt], y[tgt], threshold),
        "target_mixed_unit_runs": operating_metrics(risk[tgt_mixed], y[tgt_mixed], threshold),
        "source_calibration": operating_metrics(risk[cal_rows], y_true[cal_rows], threshold),
        "source_eval_ranking": family_auroc(scores, y_true, units, fams, eval_rows),
        "_unit_credits": credits,
        "_scores": scores,
    }
    if diagnostics:
        result["diagnostics"] = _diagnostics(data, progress, spec, guard, fit_rows, tgt, cols,
                                             seeds)
    return result


def _diagnostics(data, progress, spec, guard, fit_rows, tgt, cols, seeds):
    X, y, units, fams = data.X[progress], data.y, data.unit, data.family
    pooled = spec["models"]["secondary_pooled_linear"]

    def lin(rows, C):
        return fit_pooled(X, y, units, fams, rows, C, cols, guard, pooled["max_iter"])

    sel = leave_one_group_out(lin, X, y, units, fams, fit_rows, pooled["C_grid"], guard,
                              "pooled_C_selection")
    scores = lin(fit_rows, sel["chosen"]).score(X)
    out = {"pooled_linear": {"C": sel["chosen"], "C_selection": sel,
                             "target_within_unit_auroc": within_unit_auroc(scores, y, units, tgt),
                             "target_pooled": pooled_metrics(scores[tgt], y[tgt])}}
    tree = spec["models"]["secondary_tree"]
    grid = tree_grid(tree)
    out["tree"] = {}
    for seed in seeds:
        def hgb(rows, params, seed=seed):
            return fit_tree(X, y, units, fams, rows, params, cols, guard, seed)
        sel = leave_one_group_out(hgb, X, y, units, fams, fit_rows, grid, guard,
                                  "tree_selection")
        scores = hgb(fit_rows, sel["chosen"]).score(X)
        out["tree"][str(seed)] = {
            "params": sel["chosen"], "selection": sel,
            "target_within_unit_auroc": within_unit_auroc(scores, y, units, tgt),
            "target_pooled": pooled_metrics(scores[tgt], y[tgt])}
    return out


def tree_grid(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    keys = ("learning_rate", "max_leaf_nodes", "max_iter", "l2_regularization")
    grid = [{}]
    for k in keys:
        grid = [dict(g, **{k: v}) for g in grid for v in sorted(spec[k])]
    return sorted(grid, key=lambda g: (g["max_iter"], g["max_leaf_nodes"],
                                       -g["l2_regularization"], g["learning_rate"]))


def within_family_reference(data: Data, progress: int, family: str, spec: Mapping[str, Any],
                            columns: Sequence[str] | None = None) -> dict[str, Any]:
    """Nested grouped reference inside one family (clarification 6)."""

    X, y, units, fams, folds = data.X[progress], data.y, data.unit, data.family, data.fold
    ok = complete(data, progress) & (fams == family)
    names = tuple(columns or data.features)
    cols = _columns(data, names)
    model_spec = spec["models"]["primary_pairwise_linear"]
    scores = np.full(len(data), np.nan)
    chosen = {}
    for k in sorted(set(folds[ok])):
        test = ok & (folds == k)
        guard = IsolationGuard(test | (fams != family), f"{family} fold {k}")
        train = ok & (folds != k)

        def pairwise(rows, C, guard=guard):
            return fit_pairwise(X, y, units, fams, rows, C, cols, guard, model_spec["max_iter"])

        sel = leave_one_group_out(pairwise, X, y, units, folds, train, model_spec["C_grid"],
                                  guard, "inner_C_selection")
        chosen[int(k)] = sel["chosen"]
        scores[test] = pairwise(train, sel["chosen"]).score(X)[test]
    credits = unit_credits(scores, y, units, ok)
    return {"family": family, "progress": progress, "C_by_fold": chosen,
            "within_unit_auroc": float(np.mean([c for c, _ in credits.values()]))
            if credits else None,
            "mixed_units": len(credits), "_unit_credits": credits}


# -- statistics -------------------------------------------------------------------------


def cluster_bootstrap(credits: Mapping[Any, tuple[float, int]], cluster_of: Mapping[Any, Any],
                      *, other: Mapping[Any, tuple[float, int]] | None = None,
                      resamples: int = 2000, seed: int = 31415) -> dict[str, Any]:
    """Task-cluster bootstrap of equal-unit AUROC, or of a paired difference."""

    units = sorted(credits, key=str)
    if other is not None and set(other) != set(units):
        raise ValueError("paired bootstrap needs the same units")
    by_cluster: dict[Any, list[float]] = defaultdict(list)
    for u in units:
        value = credits[u][0] - (other[u][0] if other is not None else 0.0)
        by_cluster[cluster_of[u]].append(value)
    clusters = sorted(by_cluster, key=str)
    sums = np.array([sum(by_cluster[c]) for c in clusters])
    sizes = np.array([len(by_cluster[c]) for c in clusters])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(resamples, len(clusters)))
    stats = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    point = float(sums.sum() / sizes.sum())
    return {"point": point, "ci95": [float(np.quantile(stats, 0.025)),
                                     float(np.quantile(stats, 0.975))],
            "p_one_sided_le_zero": float(np.mean(stats <= 0.0)) if other is not None else None,
            "clusters": len(clusters), "units": len(units), "resamples": resamples,
            "seed": seed}


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[key]))
        out[key] = running
    return out


def shuffle_within_units(y: np.ndarray, units: np.ndarray, rows: np.ndarray,
                         seed: int) -> np.ndarray:
    """Falsification: permute outcomes inside each unit over ``rows`` only."""

    out = y.copy()
    rng = np.random.default_rng(seed)
    groups: dict[Any, list[int]] = defaultdict(list)
    for i in np.flatnonzero(rows):
        groups[units[i]].append(i)
    for u in sorted(groups, key=str):
        idx = np.array(groups[u])
        out[idx] = y[rng.permutation(idx)]
    return out


# -- result branches --------------------------------------------------------------------


def classify_branch(per_family: Mapping[str, Mapping[str, float | None]]) -> dict[str, Any]:
    """Frozen branches; several holding at once or none gives ``mixed``.

    Each family needs ``transfer``, ``call_count``, ``within`` (AUROC) and
    ``fpr_deviation``.
    """

    def ge(a, b):
        return a is not None and b is not None and a >= b - 1e-12

    ranking = [f for f, v in per_family.items()
               if ge(v["transfer"], 0.60) and v["call_count"] is not None
               and ge(v["transfer"] - v["call_count"], 0.05)]
    calibrated = [f for f in ranking if v_ok(per_family[f]["fpr_deviation"])]
    specific = [f for f, v in per_family.items()
                if ge(v["within"], 0.65) and v["transfer"] is not None
                and (ge(v["within"] - v["transfer"], 0.10) or v["transfer"] <= 0.55 + 1e-12)]
    no_signal = [f for f, v in per_family.items()
                 if v["within"] is not None and v["within"] < 0.65 - 1e-12]
    holds = []
    if len(ranking) >= 3:
        holds.append("portable" if len(calibrated) >= 3 else "ranking_only")
    if len(specific) >= 3:
        holds.append("benchmark_specific")
    if len(no_signal) >= 3:
        holds.append("no_signal")
    return {"branch": holds[0] if len(holds) == 1 else "mixed", "holding": holds,
            "families_meeting": {"ranking": sorted(ranking), "ranking_and_calibration":
                                 sorted(calibrated), "benchmark_specific": sorted(specific),
                                 "no_signal": sorted(no_signal)},
            "stop_model_development": holds == ["no_signal"]}


def v_ok(deviation: float | None) -> bool:
    return deviation is not None and deviation <= 0.05 + 1e-12


# -- plan -------------------------------------------------------------------------------


def plan(data: Data, spec: Mapping[str, Any]) -> dict[str, Any]:
    """Counts and grids only; fits nothing and computes no score."""

    families = [f["id"] for f in spec["primary_families"]]
    out: dict[str, Any] = {"by_progress": {}}
    for p in PROGRESS_LEVELS:
        ok = complete(data, p)
        folds = {}
        for target in families:
            src = ok & (data.family != target)
            parts = {}
            for part in ("fit", "calibration", "source_eval"):
                m = src & (data.partition == part)
                pc = pair_counts(data.y, data.unit, m)
                parts[part] = {"runs": int(m.sum()), "mixed_units": pc["mixed_units"],
                               "within_unit_pairs": pc["within_unit_pairs"],
                               "mirrored_examples": 2 * pc["within_unit_pairs"],
                               "successful_runs": int((m & (data.y == 0)).sum())}
            tgt = ok & (data.family == target)
            pc = pair_counts(data.y, data.unit, tgt)
            mixed = mixed_units(data.unit, data.y, tgt)
            folds[f"hold_out_{target}"] = {
                "source_families": [f for f in families if f != target],
                "source": parts,
                "target": {"complete_runs": int(tgt.sum()), "mixed_units": pc["mixed_units"],
                           "mixed_unit_runs": int((tgt & np.isin(data.unit,
                                                                 list(mixed))).sum()),
                           "within_unit_pairs": pc["within_unit_pairs"],
                           "pooled_pairs": pc["pooled_pairs"]}}
        reference = {}
        for fam in families:
            m = ok & (data.family == fam)
            reference[fam] = {str(k): {"runs": int((m & (data.fold == k)).sum()),
                                       "mixed_units": len(mixed_units(
                                           data.unit, data.y, m & (data.fold == k)))}
                              for k in sorted(set(data.fold[m]))}
        out["by_progress"][str(p)] = {"complete_case_counts": family_counts(data, p),
                                      "outer_folds": folds,
                                      "within_family_reference_folds": reference}
    lin = spec["models"]["primary_pairwise_linear"]["C_grid"]
    n_tree = len(tree_grid(spec["models"]["secondary_tree"]))
    out["sensitivities"] = check_sensitivity_counts(data) if data.flags is not None and \
        data.model_key is not None else {}
    if data.model_key is not None:
        out["lineage_holdout"] = {}
        for target in families:
            keep, shared = lineage_holdout_keep(data, target)
            src = complete(data, 75) & (data.family != target)
            out["lineage_holdout"][target] = {
                "shared_lineages": shared,
                "source_runs_dropped": int((src & ~keep).sum()),
                "source_fit_runs_kept": int((src & keep & (data.partition == "fit")).sum()),
                "source_fit_mixed_units_kept": len(mixed_units(
                    data.unit, data.y, src & keep & (data.partition == "fit"))),
                "source_families_with_fit_mixed_units": lineage_source_families(
                    data, target, keep),
                "identifiable": bool(shared)}
    out["ablations"] = {k: list(v) for k, v in ABLATIONS.items()}
    out["recalibration"] = {"sizes": list(RECALIBRATION_SIZES),
                            "selection": "sha256(f'{seed}|{run_id}') ascending over complete "
                            "target runs, first n"}
    out["fit_counts"] = {
        "primary_pairwise_per_outer_fold": len(lin) * 3 + 1,
        "within_family_reference_per_family": 5 * (len(lin) * 4 + 1),
        "pooled_linear_per_outer_fold": len(lin) * 3 + 1,
        "tree_per_outer_fold_per_seed": n_tree * 3 + 1,
        "calibration_maps_per_outer_fold": 1,
    }
    return out


# -- secondary analyses ---------------------------------------------------------------


def selection_order(run_ids: Sequence[str], seed: int) -> list[int]:
    """Indices ordered by sha256(f"{seed}|{run_id}") (hex), then run id."""

    keys = [(hashlib.sha256(f"{seed}|{rid}".encode()).hexdigest(), rid, i)
            for i, rid in enumerate(run_ids)]
    return [i for _, _, i in sorted(keys)]


def target_recalibration(data: Data, progress: int, target: str, scores: np.ndarray,
                         threshold: float, sizes: Sequence[int], seeds: Sequence[int]
                         ) -> dict[str, Any]:
    """Refit only the sigmoid on ``n`` hash-selected target runs; ranker fixed.

    Metrics are on the remaining complete target runs at the unchanged source
    threshold. Labelled and evaluated runs can share units and clusters; their
    counts are reported. One-class selections are reported unavailable.
    """

    ok = complete(data, progress) & (data.family == target)
    idx = np.flatnonzero(ok)
    out: dict[str, Any] = {}
    for n in sizes:
        for seed in seeds:
            key = f"n{n}_seed{seed}"
            order = idx[selection_order(data.run_id[idx].tolist(), seed)]
            if len(order) <= n:
                out[key] = {"available": False, "reason": "fewer complete target runs than n"}
                continue
            chosen, rest = order[:n], order[n:]
            labels = data.y[chosen]
            if len(set(labels.tolist())) < 2:
                out[key] = {"available": False, "reason": "selected runs have one class",
                            "labelled": n}
                continue
            slope, intercept, fallback = fit_calibration(scores[chosen], labels,
                                                         np.ones(n))
            risk = calibrate(scores[rest], slope, intercept)
            rest_mask = np.zeros(len(data), bool)
            rest_mask[rest] = True
            mixed = mixed_units(data.unit, data.y, rest_mask)
            in_mixed = np.isin(data.unit[rest], list(mixed))
            out[key] = {
                "available": True, "labelled": n, "evaluated": int(len(rest)),
                "calibration": {"slope": slope, "intercept": intercept,
                                "calibration_fallback": fallback},
                "evaluated_runs_sharing_unit_with_labelled": int(
                    np.isin(data.unit[rest], data.unit[chosen]).sum()),
                "evaluated_runs_sharing_cluster_with_labelled": int(
                    np.isin(data.cluster[rest], data.cluster[chosen]).sum()),
                "remaining_all_runs": operating_metrics(risk, data.y[rest], threshold),
                "remaining_mixed_unit_runs": operating_metrics(
                    risk[in_mixed], data.y[rest][in_mixed], threshold),
                "caveat": "target labels used: not zero-target; labelled and evaluated "
                "runs may share units and clusters",
            }
    return out


def difficulty_oracle(data: Data, progress: int, target: str) -> dict[str, Any]:
    """Unit failure rate as a score: constant within unit, so within-unit AUROC is 0.5."""

    ok = complete(data, progress) & (data.family == target)
    score = np.full(len(data), np.nan)
    for u in set(data.unit[ok]):
        m = ok & (data.unit == u)
        score[m] = data.y[m].mean()
    return {"comparator": "task-difficulty oracle (target labels; not zero-target)",
            "within_unit_auroc": within_unit_auroc(np.nan_to_num(score), data.y, data.unit, ok),
            "target_pooled": pooled_metrics(score[ok], data.y[ok])}


def lineage(model_key: str | None) -> str | None:
    for pattern, name in LINEAGE_RULES:
        if model_key and re.search(pattern, model_key):
            return name
    return None


def lineage_source_families(data: Data, target: str, keep: np.ndarray) -> list[str]:
    """Source families that keep at least one complete fit mixed unit at 75%."""

    rows = keep & complete(data, 75) & (data.family != target) & (data.partition == "fit")
    return sorted(f for f in set(data.family[rows])
                  if mixed_units(data.unit, data.y, rows & (data.family == f)))


def lineage_holdout_keep(data: Data, target: str) -> tuple[np.ndarray, list[str]]:
    """Source rows to keep: drop runs whose identified lineage also occurs in the target."""

    lineages = np.array([lineage(k) for k in data.model_key], dtype=object)
    shared = sorted({v for v in lineages[data.family == target] if v is not None})
    keep = ~np.isin(lineages, shared) | (data.family == target)
    return keep, shared


def sensitivity_mask(data: Data, name: str) -> np.ndarray:
    """Rows kept by a predeclared family restriction; other families untouched."""

    family = SENSITIVITIES[name][0]
    flags = data.flags
    if name == "computer_use_exclude_harness_bug":
        keep = np.array([not f.get("harness_bug") for f in flags])
    elif name == "computer_use_gelato_30b_only":
        keep = data.model_key == "gelato-30b"
    elif name == "computer_use_exclude_status_only":
        keep = np.array([not f.get("status_only") for f in flags])
    elif name == "computer_use_exclude_step_counter_gap":
        keep = np.array([not f.get("step_counter_gap") for f in flags])
    elif name == "mcp_notion_postgres_only":
        keep = np.array([f.get("mcp_service") in ("notion", "postgres") for f in flags])
    else:
        raise KeyError(name)
    return keep | (data.family != family)


def check_sensitivity_counts(data: Data) -> dict[str, Any]:
    out = {}
    for name, (family, rule, expected) in SENSITIVITIES.items():
        m = sensitivity_mask(data, name) & (data.family == family)
        got = {"runs": int(m.sum()), "strict_mixed_units": len(mixed_units(data.unit, data.y, m)),
               "complete_75_runs": int((m & complete(data, 75)).sum()),
               "complete_75_mixed_units": len(mixed_units(data.unit, data.y,
                                                          m & complete(data, 75)))}
        if expected is not None and got["strict_mixed_units"] != expected:
            raise FrozenInputError(f"{name}: {got['strict_mixed_units']} mixed units != {expected}")
        out[name] = {"family": family, "rule": rule, "frozen_expected_mixed_units": expected,
                     **got}
    return out


def breakdown(credits: Mapping[Any, tuple[float, int]], data: Data, flag: str
              ) -> dict[str, Any]:
    """Equal-unit AUROC of unit credits split by a manifest flag (service, dataset)."""

    group_of = {u: f.get(flag) for u, f in zip(data.unit, data.flags)}
    groups: dict[str, list[float]] = defaultdict(list)
    for u, (c, _) in credits.items():
        groups[str(group_of.get(u))].append(c)
    return {g: {"within_unit_auroc": float(np.mean(v)), "mixed_units": len(v)}
            for g, v in sorted(groups.items())}


def code_sha256(paths: Iterable[Path]) -> dict[str, str]:
    return {str(p): sha256_file(p) for p in paths}
