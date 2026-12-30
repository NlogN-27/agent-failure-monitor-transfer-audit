"""Pre-freeze diagnostic: can the benchmark family be predicted from structure alone?

The probe predicts each run's benchmark family from the intended primary
structural features (``structural_features.INTENDED_PRIMARY_FEATURES``) at 75%
operation progress. It uses no evaluation labels of any kind.

Data path
    * ``load_assignments`` reads the dataset manifest, checks its SHA-256 and
      keeps only the columns in ``ASSIGNMENT_COLUMNS`` (identifiers, family and
      fold). Every other manifest column is dropped by position before any row
      object exists.
    * ``FeatureView`` wraps a loaded run and exposes only what feature
      extraction reads: the event stream, the steps and the reader's truncation
      flag. Any other attribute raises ``ProbeAccessError``.
    * ``feature_vector`` returns the intended features at 75%, or the reason a
      run is not a complete case.

Model
    Per manifest fold: ``StandardScaler`` fitted on the training folds, then an
    L2 multinomial logistic regression with fixed ``C=1`` and class-balanced
    sample weights. Out-of-fold predictions are pooled for balanced accuracy,
    macro-F1, the confusion matrix and per-family recall.

Predeclared reading: pooled balanced accuracy above ``EASY_THRESHOLD`` (0.80)
means family identity is easily recoverable from structure. That mandates a
within-family rank-normalization sensitivity analysis; it does not stop the
transfer study.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import structural_features as sf

PROGRESS = 75
FEATURES = sf.INTENDED_PRIMARY_FEATURES
WITHOUT_CALL_COUNT = tuple(name for name in FEATURES if name != "call_count")
ASSIGNMENT_COLUMNS = ("run_id", "dataset", "family", "unit_id", "cluster_id", "fold")
EXPECTED_MANIFEST_SHA256 = "f149a285f6a6345a93488b725dd208079519a82b902912f65fab3434183bc15b"
EASY_THRESHOLD = 0.80
C = 1.0
MAX_ITER = 2000


class ProbeAccessError(AttributeError):
    """The probe tried to read a run field outside the structural view."""


class ManifestError(ValueError):
    """The manifest does not match the pinned hash or breaks a grouping invariant."""


@dataclass(frozen=True)
class Assignment:
    run_id: str
    dataset: str
    family: str
    unit_id: str
    cluster_id: str
    fold: int


def load_assignments(
    path: Path, *, expected_sha256: str | None = EXPECTED_MANIFEST_SHA256
) -> tuple[dict[str, Assignment], dict[str, Any]]:
    """Run id -> assignment, keeping only ``ASSIGNMENT_COLUMNS``; plus manifest facts."""

    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ManifestError(f"manifest sha256 {digest} != pinned {expected_sha256}")
    manifest = json.loads(data)
    columns = manifest["runs"]["columns"]
    missing = [name for name in ASSIGNMENT_COLUMNS if name not in columns]
    if missing:
        raise ManifestError(f"manifest lacks columns {missing}")
    positions = [columns.index(name) for name in ASSIGNMENT_COLUMNS]
    out: dict[str, Assignment] = {}
    for raw in manifest["runs"]["rows"]:
        values = [raw[i] for i in positions]
        values[-1] = int(values[-1])
        row = Assignment(*values)
        if row.run_id in out:
            raise ManifestError(f"duplicate run id {row.run_id}")
        out[row.run_id] = row
    facts = {
        "sha256": digest,
        "primary_families": list(manifest["primary_families"]),
        "intended_primary_features": list(manifest["intended_primary_features"]),
        "folds": int(manifest["partitioning"]["folds"]),
    }
    del manifest, data
    return out, facts


def grouping_leaks(assignments: Iterable[Assignment]) -> dict[str, int]:
    """Units and clusters that span more than one fold or family (all must be 0)."""

    spans: dict[str, dict[str, set[Any]]] = {
        "unit_fold": defaultdict(set), "cluster_fold": defaultdict(set),
        "unit_family": defaultdict(set), "cluster_family": defaultdict(set),
    }
    for row in assignments:
        spans["unit_fold"][row.unit_id].add(row.fold)
        spans["cluster_fold"][row.cluster_id].add(row.fold)
        spans["unit_family"][row.unit_id].add(row.family)
        spans["cluster_family"][row.cluster_id].add(row.family)
    return {f"{key}_crossings": sum(len(v) > 1 for v in groups.values())
            for key, groups in spans.items()}


class FeatureView:
    """Read-only structural view of a run: events, steps and the truncation flag only."""

    __slots__ = ("_run",)

    def __init__(self, run: Any) -> None:
        object.__setattr__(self, "_run", run)

    @property
    def id(self) -> Any:
        return self._run.id

    @property
    def steps(self) -> list[dict[str, Any]]:
        return self._run.steps

    def events(self):
        return self._run.events()

    @property
    def dataset(self) -> dict[str, Any]:
        flag = self._run.dataset.get("events_truncated")
        return {"events_truncated": flag} if flag is not None else {}

    @property
    def labels(self) -> list[dict[str, Any]]:
        return [label for label in self._run.labels if label.get("name") == "events_truncated"]

    def __getattr__(self, name: str) -> Any:
        raise ProbeAccessError(f"structural view does not expose {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise ProbeAccessError("structural view is read-only")


def feature_vector(run: Any) -> tuple[list[float] | None, str | None]:
    """Intended features at 75%, or ``(None, reason)`` when any is unavailable."""

    view = run if isinstance(run, FeatureView) else FeatureView(run)
    (row,) = sf.extract_features(view, progress_levels=(PROGRESS,))
    values = [row.core.get(name) for name in FEATURES]
    if any(value is None for value in values):
        reasons = sorted({row.unavailable.get(name, "undefined")
                          for name, value in zip(FEATURES, values) if value is None})
        return None, "+".join(reasons)
    return [float(value) for value in values], None


# -- evaluation -------------------------------------------------------------------


def _metrics(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str]) -> dict:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score

    labels = list(classes)
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "recall_by_family": dict(zip(labels, map(float, recall_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0)))),
        "confusion_matrix": {
            "rows_true_columns_predicted": labels,
            "counts": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
    }


def grouped_logistic(
    X: Any, y: Sequence[str], folds: Sequence[int], feature_names: Sequence[str]
) -> dict[str, Any]:
    """Out-of-fold multinomial L2 logistic regression over the manifest folds."""

    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.class_weight import compute_sample_weight

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    folds = np.asarray(folds)
    classes = sorted(set(y.tolist()))
    predicted = np.empty(len(y), dtype=object)
    per_fold, coefficients, converged = [], [], True
    for fold in sorted(set(folds.tolist())):
        test = folds == fold
        train = ~test
        if set(y[train].tolist()) != set(classes):
            raise ValueError(f"fold {fold}: training folds lack a family")
        scaler = StandardScaler().fit(X[train])
        model = LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=MAX_ITER)
        model.fit(scaler.transform(X[train]), y[train],
                  sample_weight=compute_sample_weight("balanced", y[train]))
        converged &= bool(np.all(model.n_iter_ < MAX_ITER))
        predicted[test] = model.predict(scaler.transform(X[test]))
        per_fold.append({"fold": int(fold), "test_rows": int(test.sum()),
                         **_metrics(y[test], predicted[test], classes)})
        coefficients.append({str(c): model.coef_[k].tolist()
                             for k, c in enumerate(model.classes_)})
    mean = {family: {name: float(np.mean([fold[family][j] for fold in coefficients]))
                     for j, name in enumerate(feature_names)} for family in classes}
    spread = {family: {name: float(np.std([fold[family][j] for fold in coefficients]))
                       for j, name in enumerate(feature_names)} for family in classes}
    return {
        "features": list(feature_names),
        "pooled_out_of_fold": _metrics(y, predicted.tolist(), classes),
        "per_fold": per_fold,
        "balanced_accuracy_fold_mean": float(np.mean([f["balanced_accuracy"] for f in per_fold])),
        "balanced_accuracy_fold_std": float(np.std([f["balanced_accuracy"] for f in per_fold])),
        "converged": converged,
        "standardized_coefficients": {
            "note": "multinomial L2 coefficients on standardized features, mean and std "
            "over the 5 training-fold fits",
            "mean": mean,
            "std_over_folds": spread,
        },
    }


def stratified_chance(y: Sequence[str]) -> dict[str, Any]:
    """Balanced accuracy of predicting a family drawn from the training prevalence: 1/K."""

    classes = sorted(set(y))
    return {"balanced_accuracy": 1.0 / len(classes), "families": len(classes),
            "rule": "expected balanced accuracy of a prevalence-stratified random guess = 1/K"}


def interpret(balanced_accuracy: float) -> dict[str, Any]:
    easy = balanced_accuracy > EASY_THRESHOLD
    return {
        "threshold": EASY_THRESHOLD,
        "family_identity_easily_recoverable": easy,
        "within_family_rank_normalization_sensitivity_mandated": easy,
        "stops_transfer_study": False,
        "reading": (
            "family identity is easily recoverable from structure; within-family "
            "rank-normalization sensitivity is mandatory; the transfer study continues"
            if easy else
            "family identity is not easily recoverable at the predeclared threshold; the "
            "transfer study continues"
        ),
    }


@dataclass
class ProbeData:
    """Complete-case matrix with family and fold, plus per-family accounting."""

    X: list[list[float]]
    families: list[str]
    folds: list[int]
    seen: Counter[str]
    complete: Counter[str]
    excluded: dict[str, Counter[str]]
    not_in_manifest: Counter[str]
    manifest_runs_not_streamed: Counter[str]


def collect(
    streams: Iterable[tuple[str, Iterable[Any]]], assignments: Mapping[str, Assignment]
) -> ProbeData:
    """Join streamed runs to manifest assignments by ``<dataset>:<run id>``."""

    data = ProbeData([], [], [], Counter(), Counter(), defaultdict(Counter), Counter(), Counter())
    streamed: set[str] = set()
    for dataset, runs in streams:
        for run in runs:
            view = FeatureView(run)
            key = f"{dataset}:{view.id}"
            row = assignments.get(key)
            if row is None:
                data.not_in_manifest[dataset] += 1
                continue
            if key in streamed:
                raise ManifestError(f"run streamed twice: {key}")
            streamed.add(key)
            data.seen[row.family] += 1
            vector, reason = feature_vector(view)
            if vector is None:
                data.excluded[row.family][reason] += 1
                continue
            data.complete[row.family] += 1
            data.X.append(vector)
            data.families.append(row.family)
            data.folds.append(row.fold)
    for key, row in assignments.items():
        if key not in streamed:
            data.manifest_runs_not_streamed[row.dataset] += 1
    return data


def run_probe(data: ProbeData) -> dict[str, Any]:
    """Primary probe and its baselines on the complete cases."""

    import numpy as np

    X = np.asarray(data.X, dtype=float)
    index = {name: j for j, name in enumerate(FEATURES)}
    primary = grouped_logistic(X, data.families, data.folds, FEATURES)
    call_only = grouped_logistic(X[:, [index["call_count"]]], data.families, data.folds,
                                 ("call_count",))
    rest = grouped_logistic(X[:, [index[n] for n in WITHOUT_CALL_COUNT]], data.families,
                            data.folds, WITHOUT_CALL_COUNT)
    ba = primary["pooled_out_of_fold"]["balanced_accuracy"]
    families = sorted(data.seen)
    return {
        "counts": {
            "streamed_by_family": {f: data.seen[f] for f in families},
            "complete_cases_by_family": {f: data.complete[f] for f in families},
            "excluded_by_family": {f: dict(data.excluded.get(f, {})) for f in families},
            "complete_cases_by_family_and_fold": {
                f: {str(k): sum(1 for fam, fold in zip(data.families, data.folds)
                                if fam == f and fold == k) for k in sorted(set(data.folds))}
                for f in families
            },
            "streamed_runs_not_in_manifest": dict(data.not_in_manifest),
            "manifest_runs_not_streamed": dict(data.manifest_runs_not_streamed),
        },
        "primary": primary,
        "baselines": {
            "stratified_chance": stratified_chance(data.families),
            "call_count_only": call_only,
            "intended_without_call_count": rest,
        },
        "interpretation": interpret(ba),
    }
