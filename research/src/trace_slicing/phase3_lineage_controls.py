"""Phase 3C: shared-lineage exclusion with matched controls (post-result exploratory).

Protocol: ``phase3_prep_2026-12-31/PROTOCOL_3C.json`` with ``COMMON.json``. This
module holds the label-light, model-free pieces: the configuration inventory,
Control A, exhaustive whole-configuration matching for Control B, the
deterministic draw order, the empirical rank and paired unit contrasts. Model
fitting reuses the frozen ``failure_transfer_model.outer_fold`` unchanged.

Implementation clarifications (fixed before any Phase 3C outcome is computed;
the protocol text does not fix them):

C1. A *configuration* is one ``(dataset, model_key)`` pair inside a source
    family; model keys whose runs share a strict unit (the manifest's MCPMark
    ``kimi-k2-0905`` alias pair) are merged into one configuration. Lineage is a function of ``model_key``, so the observed lineage
    removal is itself a set of whole configurations. Removing a configuration
    removes every row of it in every partition (fit, calibration, source_eval),
    exactly as ``lineage_holdout_keep`` does.
C2. Family roles come from the observed removal: *emptied* (every
    configuration removed), *untouched* (none removed) and *partly affected*.
    Control A drops the emptied families and keeps every configuration of the
    others. Control B drops the emptied families, keeps the untouched ones
    whole, and inside each partly affected family keeps a set of whole
    configurations chosen by matching (C3).
C3. Matching quantities are, per partly affected family, the kept fit-partition
    runs complete at 75% progress and the kept fit mixed units (strict units
    with both outcomes among those runs). A candidate family set matches when
    ``|kept - observed_kept| <= tol * observed_kept`` for both quantities
    (runs tol 0.15, mixed units tol 0.10). Mixed units are additive over
    configurations because a strict unit lies in one configuration (checked).
    A joint Control B set is one matching set per partly affected family; the
    joint set equal to the observed lineage set is excluded.
C4. Draw order: every distinct joint set gets the key
    ``sha256("failure-transfer/phase3/3C/control-b/v1|" + target + "|" + kept)``
    where ``kept`` is the sorted ``family/dataset/model_key`` list joined by
    ``";"``; sets are taken in ascending key order. If there are more than R
    (200) sets the first R are used, otherwise all are enumerated. No random
    number generator is involved.
C5. Primary statistic: rank of the observed lineage WU-AUROC among the Control B
    WU-AUROC values: counts below, equal (|diff| <= 1e-12) and above; mid-rank
    fraction ``(below + equal / 2) / R``; and the one-sided empirical
    ``p_low = (1 + below + equal) / (R + 1)``.
C6. Paired contrasts are on the common target mixed units (target rows are
    fixed). The Control B comparator per unit is the mean unit credit over the
    used draws. Uncertainty is the frozen task-cluster bootstrap (2000
    resamples, seed 31415). Spread over Control B draws is reported separately
    from that cluster uncertainty; the pairwise model is deterministic
    (frozen clarification 7), so no fitting seed enters Phase 3C.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from trace_slicing import failure_transfer_model as ftm

KEY_SALT = "failure-transfer/phase3/3C/control-b/v1"
TIE = 1e-12
MAX_ENUMERATION_BITS = 26


@dataclass(frozen=True)
class Configuration:
    family: str
    dataset: str
    model_key: str
    lineage: str | None
    fit_runs: int
    fit_mixed_units: int
    all_runs: int

    @property
    def name(self) -> str:
        return f"{self.family}/{self.dataset}/{self.model_key}"


def configuration_of(data: ftm.Data) -> np.ndarray:
    """Row -> configuration name (C1).

    Model keys of one dataset whose runs share a strict unit (manifest model
    aliases) are merged into one configuration, named by their sorted keys
    joined with ``+``; a merged configuration must have one lineage.
    """

    base = [f"{f}/{d}/{m}" for f, d, m in zip(data.family, data.dataset, data.model_key)]
    parent: dict[str, str] = {b: b for b in base}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first: dict[Any, str] = {}
    for u, b in zip(data.unit, base):
        if u in first:
            a, c = find(first[u]), find(b)
            if a != c:
                parent[max(a, c)] = min(a, c)
        else:
            first[u] = b
    members: dict[str, set] = defaultdict(set)
    for b in set(base):
        members[find(b)].add(b)
    name = {}
    for root, group in members.items():
        fam, dataset, _ = root.split("/", 2)
        keys = sorted(g.split("/", 2)[2] for g in group)
        if len({ftm.lineage(k) for k in keys}) != 1:
            raise ftm.FrozenInputError(f"merged configuration spans lineages: {keys}")
        for g in group:
            name[g] = f"{fam}/{dataset}/" + "+".join(keys)
    return np.array([name[b] for b in base], dtype=object)


def inventory(data: ftm.Data, target: str, progress: int = 75) -> dict[str, list[Configuration]]:
    """Source family -> its configurations with fit runs and fit mixed units."""

    ok = ftm.complete(data, progress)
    fit = ok & (data.partition == "fit")
    names = configuration_of(data)
    out: dict[str, list[Configuration]] = {}
    unit_config: dict[Any, set] = defaultdict(set)
    for u, c in zip(data.unit, names):
        unit_config[u].add(c)
    spans = [u for u, c in unit_config.items() if len(c) > 1]
    if spans:
        raise ftm.FrozenInputError(f"{len(spans)} strict units span configurations")
    for fam in sorted(set(data.family) - {target}):
        fm = data.family == fam
        configs = []
        for name in sorted(set(names[fm])):
            cm = fm & (names == name)
            i = int(np.flatnonzero(cm)[0])
            configs.append(Configuration(
                family=fam, dataset=str(data.dataset[i]), model_key=name.split("/", 2)[2],
                lineage=ftm.lineage(data.model_key[i]),
                fit_runs=int((cm & fit).sum()),
                fit_mixed_units=len(ftm.mixed_units(data.unit, data.y, cm & fit)),
                all_runs=int(cm.sum())))
        out[fam] = configs
    return out


@dataclass(frozen=True)
class Roles:
    shared_lineages: tuple[str, ...]
    emptied: tuple[str, ...]
    untouched: tuple[str, ...]
    partly: tuple[str, ...]
    observed_kept: Mapping[str, frozenset]  # partly affected family -> kept names


def roles(configs: Mapping[str, Sequence[Configuration]], shared: Iterable[str]) -> Roles:
    shared = tuple(sorted(shared))
    emptied, untouched, partly, kept = [], [], [], {}
    for fam, cs in sorted(configs.items()):
        keep = frozenset(c.name for c in cs if c.lineage not in shared)
        if not keep:
            emptied.append(fam)
        elif len(keep) == len(cs):
            untouched.append(fam)
        else:
            partly.append(fam)
            kept[fam] = keep
    return Roles(shared, tuple(emptied), tuple(untouched), tuple(partly), kept)


def keep_mask(data: ftm.Data, target: str, kept_names: Iterable[str]) -> np.ndarray:
    """Source rows of kept configurations plus every target row."""

    names = configuration_of(data)
    return np.isin(names, list(kept_names)) | (data.family == target)


def control_a_kept(configs: Mapping[str, Sequence[Configuration]], r: Roles) -> list[str]:
    return sorted(c.name for fam, cs in configs.items() if fam not in r.emptied for c in cs)


def observed_kept(configs: Mapping[str, Sequence[Configuration]], r: Roles) -> list[str]:
    names = [c.name for fam in r.untouched for c in configs[fam]]
    names += [n for fam in r.partly for n in r.observed_kept[fam]]
    return sorted(names)


def family_matches(cs: Sequence[Configuration], observed: frozenset, runs_tol: float,
                   units_tol: float) -> tuple[list[frozenset], dict[str, int]]:
    """Every subset of ``cs`` matching the observed kept runs and mixed units (C3)."""

    n = len(cs)
    if n > MAX_ENUMERATION_BITS:
        raise ValueError(f"{n} configurations exceed exhaustive enumeration limit")
    runs = np.array([c.fit_runs for c in cs], dtype=np.int64)
    units = np.array([c.fit_mixed_units for c in cs], dtype=np.int64)
    obs_runs = int(sum(c.fit_runs for c in cs if c.name in observed))
    obs_units = int(sum(c.fit_mixed_units for c in cs if c.name in observed))
    masks = np.arange(1 << n, dtype=np.int64)
    r_sum = np.zeros(len(masks), dtype=np.int64)
    u_sum = np.zeros(len(masks), dtype=np.int64)
    for j in range(n):
        bit = (masks >> j) & 1
        r_sum += bit * runs[j]
        u_sum += bit * units[j]
    ok = (np.abs(r_sum - obs_runs) <= runs_tol * obs_runs + 1e-9) & \
         (np.abs(u_sum - obs_units) <= units_tol * obs_units + 1e-9) & (u_sum > 0)
    sets = [frozenset(cs[j].name for j in range(n) if (m >> j) & 1)
            for m in masks[ok].tolist()]
    return sets, {"observed_kept_fit_runs": obs_runs, "observed_kept_fit_mixed_units": obs_units,
                  "subsets_examined": int(len(masks)), "matching_subsets": len(sets),
                  "matching_subsets_including_observed": int(observed in set(sets))}


def draw_key(target: str, kept: Iterable[str]) -> str:
    text = f"{KEY_SALT}|{target}|" + ";".join(sorted(kept))
    return hashlib.sha256(text.encode()).hexdigest()


def control_b_sets(configs: Mapping[str, Sequence[Configuration]], r: Roles, target: str,
                   draws: int, runs_tol: float, units_tol: float) -> dict[str, Any]:
    """Distinct matched joint sets, the observed set excluded, in key order (C3, C4)."""

    per_family, stats = {}, {}
    for fam in r.partly:
        sets, info = family_matches(configs[fam], r.observed_kept[fam], runs_tol, units_tol)
        per_family[fam], stats[fam] = sets, info
    fixed = [c.name for fam in r.untouched for c in configs[fam]]
    observed = frozenset(observed_kept(configs, r))
    keyed = []
    for combo in product(*(per_family[f] for f in r.partly)) if r.partly else ():
        kept = frozenset(fixed).union(*combo)
        if kept == observed:
            continue
        keyed.append((draw_key(target, kept), kept))
    keyed.sort(key=lambda kv: kv[0])
    distinct = len({k for k, _ in keyed})
    if distinct != len(keyed):
        raise AssertionError("duplicate joint sets")
    enumerate_all = distinct <= draws
    used = keyed if enumerate_all else keyed[:draws]
    return {"per_family": stats, "distinct_matching_sets": distinct,
            "enumerated_all": enumerate_all, "used": [(k, sorted(s)) for k, s in used]}


def feasibility(distinct: int, minimum: int) -> dict[str, Any]:
    if distinct == 0:
        return {"status": "unavailable", "reason": "zero matching sets; confounding caveat kept"}
    if distinct < minimum:
        return {"status": "below_minimum", "reason": f"{distinct} < {minimum}: exact coarse "
                "enumeration reported"}
    return {"status": "feasible"}


def empirical_rank(observed: float, controls: Sequence[float]) -> dict[str, Any]:
    """Rank of the observed value among control values (C5)."""

    c = np.asarray(controls, float)
    if not len(c):
        return {"available": False}
    equal = int((np.abs(c - observed) <= TIE).sum())
    below = int((c < observed - TIE).sum())
    above = int(len(c) - equal - below)
    return {"available": True, "controls": int(len(c)), "below": below, "equal": equal,
            "above": above, "mid_rank_fraction": (below + equal / 2) / len(c),
            "p_low_one_sided": (1 + below + equal) / (len(c) + 1),
            "p_high_one_sided": (1 + above + equal) / (len(c) + 1)}


def draw_spread(values: Sequence[float]) -> dict[str, Any]:
    v = np.asarray(values, float)
    if not len(v):
        return {"available": False}
    q = np.quantile(v, [0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0]).tolist()
    return {"available": True, "draws": int(len(v)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
            "quantiles": dict(zip(["min", "q025", "q25", "median", "q75", "q975", "max"], q))}


def mean_credits(draws: Sequence[Mapping[Any, tuple[float, int]]]
                 ) -> dict[Any, tuple[float, int]]:
    """Per-unit mean credit across draws; every draw must cover the same units."""

    units = set(draws[0])
    if any(set(d) != units for d in draws):
        raise ValueError("control draws cover different target units")
    return {u: (float(np.mean([d[u][0] for d in draws])), draws[0][u][1]) for u in units}


def paired_contrast(a: Mapping[Any, tuple[float, int]], b: Mapping[Any, tuple[float, int]],
                    cluster_of: Mapping[Any, Any], resamples: int, seed: int) -> dict[str, Any]:
    """Task-cluster bootstrap of mean(a - b) over common units, both directions."""

    forward = ftm.cluster_bootstrap(a, cluster_of, other=b, resamples=resamples, seed=seed)
    reverse = ftm.cluster_bootstrap(b, cluster_of, other=a, resamples=resamples, seed=seed)
    return {"difference": forward["point"], "ci95": forward["ci95"],
            "p_one_sided_difference_le_zero": forward["p_one_sided_le_zero"],
            "p_one_sided_difference_ge_zero": reverse["p_one_sided_le_zero"],
            "clusters": forward["clusters"], "units": forward["units"],
            "resamples": resamples, "seed": seed}


def close(a: Any, b: Any, rtol: float, atol: float) -> bool:
    """Recursive numeric comparison for the reproduction gate."""

    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(close(a[k], b[k], rtol, atol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, rtol, atol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None \
            or isinstance(a, str) or isinstance(b, str):
        return a == b
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol))
