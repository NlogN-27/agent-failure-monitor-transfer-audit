"""Phase 3E: placeholder bigram/trigram fractions (post-result exploratory).

Protocol: ``phase3_prep_2026-12-31/PROTOCOL_3E.json`` with ``COMMON.json``. This
module adds one fixed anonymized sequence representation to the frozen 13
structural summaries and leaves every frozen model choice unchanged.

Representation (fixed by the protocol)
    The S0 placeholder sequence of a run is cut at the frozen 75% call prefix
    (``k = ceil(75 * N / 100)`` calls, the clock of ``structural_features``).
    Placeholders ``tool_1``..``tool_4`` keep their index; every placeholder above
    4 becomes the overflow token ``tool_5+`` (encoded 5). For n = 2 and n = 3 the
    feature of an n-gram is its count over the prefix's n-gram windows divided by
    the number of n-gram windows of that order (``k - n + 1``); a prefix with no
    window of that order maps every n-gram of that order to 0. The candidate set
    is all 25 bigrams and 125 trigrams over the five tokens (150 = the cap).

Vocabulary (fold-local, label-free)
    For each held-out target family, the vocabulary is the candidates whose
    document frequency (share of runs whose prefix contains the n-gram at least
    once) is at least 1% in at least two source families, computed on that
    fold's source-fit rows only (complete at 75%, partition ``fit``, family not
    the target). Outcomes are never read. The vocabulary must hold at least five
    entries in every fold or nothing is fitted.

Implementation clarifications (fixed before any outcome-bearing output):

1. Rows with a truncated trace or an unnamed call inside the 75% prefix get NaN
   n-gram features. Those rows are already excluded by the frozen complete-case
   rule, and the runner asserts that the augmented complete-case mask equals the
   frozen one, so every comparison uses identical rows and units.
2. Document frequency is an unweighted share of runs in each source family.
3. Within-family secondary: the within-family reference of family F uses the
   vocabulary of the transfer fold that holds out F (built from the other
   families' source-fit runs only). The protocol's two-source-family rule cannot
   be applied inside one family, and this choice reads no row of F.
4. The n-gram-only secondary model is the frozen pairwise logistic with the same
   C grid, selection, calibration and threshold on the vocabulary columns only,
   on the frozen complete-case rows.
5. Paired contrasts are task-cluster bootstraps of unit-credit differences on
   identical units (``ftm.cluster_bootstrap``, 2000 resamples, seed 31415);
   both one-sided p-values are reported. Holm is applied over the four primary
   family contrasts, separately for each direction.
6. Decision wording: a family is an ``improvement`` when the Holm-adjusted
   p-value for (augmented - frozen <= 0) is at most 0.05; otherwise ``null``.
   The study uses the protocol's improvement wording only if at least one family
   is an improvement, and the null wording otherwise. Neither alters the original
   ``no_signal`` branch.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import failure_transfer_model as ftm

PROGRESS = 75
NGRAMS = (2, 3)
PLACEHOLDER_CAP = 4
OVERFLOW = PLACEHOLDER_CAP + 1
MIN_DF = 0.01
MIN_FAMILIES = 2
MAX_CANDIDATES = 150
MIN_VOCABULARY = 5
ALPHA = 0.05


class Phase3EError(RuntimeError):
    """A protocol invariant failed; nothing outcome-bearing may be written."""


def token(k: int) -> int:
    """Placeholder index -> token 1..4, or 5 for ``tool_5+``."""

    if k < 1:
        raise Phase3EError(f"placeholder index must be positive: {k}")
    return k if k <= PLACEHOLDER_CAP else OVERFLOW


def token_name(t: int) -> str:
    return "tool_5+" if t == OVERFLOW else f"tool_{t}"


def candidates() -> list[tuple[int, ...]]:
    """All bigrams then all trigrams over the five tokens, lexicographic."""

    out = [g for n in NGRAMS for g in itertools.product(range(1, OVERFLOW + 1), repeat=n)]
    if len(out) > MAX_CANDIDATES:
        raise Phase3EError(f"{len(out)} candidates exceed the cap {MAX_CANDIDATES}")
    return out


CANDIDATES = candidates()
INDEX = {g: i for i, g in enumerate(CANDIDATES)}


def feature_name(gram: Sequence[int]) -> str:
    return "ngram:" + ">".join(token_name(t) for t in gram)


def prefix_length(n_calls: int, progress: int = PROGRESS) -> int:
    """``ceil(progress * N / 100)``, the frozen operation clock."""

    return -(-progress * n_calls // 100)


def fractions(sequence: Sequence[int | None], progress: int = PROGRESS) -> np.ndarray:
    """N-gram window fractions of one run's prefix; NaN if an unnamed call is in it."""

    cut = list(sequence[:prefix_length(len(sequence), progress)])
    out = np.zeros(len(CANDIDATES))
    if any(k is None for k in cut):
        out[:] = np.nan
        return out
    toks = [token(k) for k in cut]
    for n in NGRAMS:
        windows = len(toks) - n + 1
        if windows <= 0:
            continue  # zero windows map to zero
        for i in range(windows):
            out[INDEX[tuple(toks[i:i + n])]] += 1.0 / windows
    return out


def feature_matrix(rows: Sequence[Mapping[str, Any]], run_ids: Sequence[str]) -> np.ndarray:
    """(runs, 150) matrix aligned with ``run_ids``; truncated runs are NaN."""

    by_id = {r["run_id"]: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(run_ids):
        raise Phase3EError("sequence table runs differ from the dataset manifest runs")
    out = np.empty((len(run_ids), len(CANDIDATES)))
    for i, rid in enumerate(run_ids):
        row = by_id[rid]
        if row["truncated"]:
            out[i] = np.nan
        else:
            out[i] = fractions(row["placeholder_sequence"])
    return out


def build_vocabulary(F: np.ndarray, families: np.ndarray, fit_rows: np.ndarray
                     ) -> dict[str, Any]:
    """Label-free fold vocabulary from source-fit rows (no outcome is passed in)."""

    fit_rows = np.asarray(fit_rows, bool)
    if np.isnan(F[fit_rows]).any():
        raise Phase3EError("source-fit rows have incomplete n-gram features")
    fams = sorted(set(families[fit_rows]))
    df, passes = {}, []
    for fam in fams:
        m = fit_rows & (families == fam)
        count, n = (F[m] > 0).sum(axis=0), int(m.sum())
        df[fam] = count / n
        passes.append(count * round(1 / MIN_DF) >= n)  # exact DF >= 1%
    support = np.sum(passes, axis=0)
    keep = [i for i in range(len(CANDIDATES)) if support[i] >= MIN_FAMILIES]
    if len(keep) > MAX_CANDIDATES:
        raise Phase3EError("vocabulary exceeds the candidate cap")
    return {
        "indices": keep,
        "names": [feature_name(CANDIDATES[i]) for i in keep],
        "size": len(keep),
        "size_by_order": {str(n): sum(len(CANDIDATES[i]) == n for i in keep) for n in NGRAMS},
        "source_families": fams,
        "source_fit_runs": {f: int((fit_rows & (families == f)).sum()) for f in fams},
        "document_frequency": {feature_name(CANDIDATES[i]): {f: float(df[f][i]) for f in fams}
                               for i in keep},
    }


def fold_fit_rows(data: ftm.Data, target: str, progress: int = PROGRESS) -> np.ndarray:
    """The exact source-fit rows that ``ftm.outer_fold`` fits on for ``target``."""

    return ftm.complete(data, progress) & (data.family != target) & (data.partition == "fit")


def augmented_data(data: ftm.Data, F: np.ndarray, vocabulary: Mapping[str, Any],
                   progress: int = PROGRESS) -> ftm.Data:
    """Frozen 13 columns followed by the fold vocabulary columns, at one progress."""

    idx = list(vocabulary["indices"])
    names = tuple(data.features) + tuple(vocabulary["names"])
    if len(set(names)) != len(names):
        raise Phase3EError("duplicate feature names")
    X = np.hstack([data.X[progress], F[:, idx]])
    return ftm.Data(data.run_id, data.dataset, data.family, data.unit, data.cluster,
                    data.partition, data.fold, data.y, {progress: X}, names,
                    data.model_key, data.flags)


def same_complete_case(data: ftm.Data, aug: ftm.Data, progress: int = PROGRESS) -> bool:
    return bool(np.array_equal(ftm.complete(data, progress), ftm.complete(aug, progress)))


def paired_contrast(a: Mapping[Any, tuple[float, int]], b: Mapping[Any, tuple[float, int]],
                    cluster_of: Mapping[Any, Any], resamples: int, seed: int) -> dict[str, Any]:
    """a - b on identical units; task-cluster bootstrap in both directions."""

    if set(a) != set(b):
        raise Phase3EError("paired contrast needs identical units")
    fwd = ftm.cluster_bootstrap(a, cluster_of, other=b, resamples=resamples, seed=seed)
    rev = ftm.cluster_bootstrap(b, cluster_of, other=a, resamples=resamples, seed=seed)
    return {"difference": fwd["point"], "ci95": fwd["ci95"],
            "p_one_sided_difference_le_zero": fwd["p_one_sided_le_zero"],
            "p_one_sided_difference_ge_zero": rev["p_one_sided_le_zero"],
            "clusters": fwd["clusters"], "units": fwd["units"],
            "resamples": resamples, "seed": seed}


def decide(holm_le_zero: Mapping[str, float], differences: Mapping[str, float],
           alpha: float = ALPHA) -> dict[str, Any]:
    """Clarification 6: per-family label and the study wording key."""

    per = {f: "improvement" if holm_le_zero[f] <= alpha + 1e-12 and differences[f] > 0
           else "null" for f in sorted(holm_le_zero)}
    return {"by_family": per, "alpha": alpha,
            "study": "improvement" if "improvement" in per.values() else "null"}


def close(a: Any, b: Any, rtol: float, atol: float) -> bool:
    """Recursive numeric comparison for the reproduction gate (string-keyed dicts)."""

    if isinstance(a, Mapping) and isinstance(b, Mapping):
        a = {str(k): v for k, v in a.items()}
        b = {str(k): v for k, v in b.items()}
        return set(a) == set(b) and all(close(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None \
            or isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))
