"""Gate D preparation: a deterministic, content-free run manifest for failure transfer.

Each accepted primary run becomes one metadata row: run ID, dataset, family,
strict unit ID, normalized model/agent key, task cluster ID, boolean outcome,
deterministic source-workflow partition, within-family grouped fold, and the
declared sensitivity flags. No task, message, tool, argument or output text is
stored.

Grouping
    A strict unit lies inside one task node (``dataset:task_id``), and every task
    node lies in one duplicate cluster from the family-independence audit. The
    cluster is therefore the grouping atom: every run of a cluster, and so every
    run of each of its units, gets the same partition and the same fold.

Partitions (within each family, independently)
    Clusters are split into two strata: those holding at least one strict mixed
    unit and those holding none. Within a stratum, clusters are ordered by
    ``sha256(salt | family | cluster)``. Walking that order, a cluster's run-weight
    midpoint ``(runs before + runs / 2) / stratum runs`` places it in ``fit``
    (< 0.70), ``calibration`` (< 0.85) or ``source_eval``. Folds use the same rule
    with a second salt and five equal bins. Outcomes are used only to decide
    whether a cluster holds a mixed unit, never to choose features or thresholds.

Outer folds
    Four leave-one-family-out folds, named by target family; run lists are not
    copied. Sensitivity families (AgentDojo, Terminal-Bench 2) are listed with
    counts and never enter a fold.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

SCHEMA = "failure-transfer-dataset-manifest/0.1"
STATUS = "preparation artifact; not the frozen preregistration"
PRIMARY_FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")
SENSITIVITY_FAMILIES = ("injection", "terminal")
PARTITIONS = (("fit", 0.70), ("calibration", 0.85), ("source_eval", 1.0))
FOLDS = 5
PARTITION_SALT = "failure-transfer/partition/v1"
FOLD_SALT = "failure-transfer/fold/v1"
COLUMNS = ("run_id", "dataset", "family", "unit_id", "model_key", "cluster_id", "success",
           "partition", "fold", "flags")
# Flag names a row may carry; values are booleans or short identifiers, never text.
FLAG_NAMES = ("swe_source", "mcp_service", "mcp_config", "harness_bug", "status_only",
              "step_counter_gap", "events_truncated")


class ManifestError(ValueError):
    """A manifest invariant or a reproduced gate count does not hold."""


@dataclass(frozen=True)
class RunRecord:
    run_id: str
    dataset: str
    family: str
    unit_id: str
    model_key: str
    task_node: str
    success: bool
    flags: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.flags) - set(FLAG_NAMES)
        if unknown:
            raise ManifestError(f"undeclared flags {sorted(unknown)}")
        if not isinstance(self.success, bool):
            raise ManifestError(f"{self.run_id}: outcome is not boolean")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"


def cluster_id_of(members: Iterable[str]) -> str:
    """The family-independence audit's cluster ID rule."""

    return "cl-" + sha256_text("\n".join(sorted(members)))[:12]


def cluster_index(clusters: Mapping[str, Any], nodes: Iterable[str]) -> dict[str, str]:
    """Task node -> cluster ID, reproducing the audit's assignment hash exactly."""

    index: dict[str, str] = {}
    for cluster in clusters["multi_task_cluster_members"]:
        for member in cluster["members"]:
            index[member] = cluster["id"]
    nodes = set(nodes)
    for node in nodes:
        index.setdefault(node, cluster_id_of([node]))
    index = {n: index[n] for n in nodes}
    assignment = sha256_text("\n".join(sorted(f"{n}\t{c}" for n, c in index.items())))
    if assignment != clusters["assignment_sha256"]:
        raise ManifestError(
            f"cluster assignment hash {assignment} != audit {clusters['assignment_sha256']}")
    if len(index) != clusters["task_nodes"]:
        raise ManifestError(f"{len(index)} task nodes != audit {clusters['task_nodes']}")
    return index


def mixed_units(records: Iterable[RunRecord]) -> set[str]:
    outcomes: dict[str, set[bool]] = defaultdict(set)
    for record in records:
        outcomes[record.unit_id].add(record.success)
    return {unit for unit, values in outcomes.items() if len(values) == 2}


def _order(salt: str, family: str, cluster: str) -> str:
    return sha256_text(f"{salt}|{family}|{cluster}")


def _assign(weights: Mapping[str, int], key: Any, bins: list[tuple[Any, float]]) -> dict:
    """Midpoint-of-cumulative-weight assignment over clusters ordered by ``key``."""

    total = sum(weights.values())
    out, before = {}, 0
    for cluster in sorted(weights, key=key):
        midpoint = (before + weights[cluster] / 2) / total
        out[cluster] = next(name for name, edge in bins if midpoint < edge)
        before += weights[cluster]
    return out


def assign_groups(
    records: list[RunRecord], clusters: Mapping[str, str], *,
    partition_salt: str = PARTITION_SALT, fold_salt: str = FOLD_SALT,
) -> tuple[dict[str, str], dict[str, int]]:
    """Cluster -> partition and cluster -> fold, within family and mixed stratum."""

    mixed = mixed_units(records)
    weights: dict[tuple[str, bool], Counter[str]] = defaultdict(Counter)
    has_mixed: dict[str, bool] = defaultdict(bool)
    family_of: dict[str, str] = {}
    for record in records:
        cluster = clusters[record.task_node]
        if family_of.setdefault(cluster, record.family) != record.family:
            raise ManifestError(f"cluster {cluster} spans families")
        has_mixed[cluster] |= record.unit_id in mixed
    for record in records:
        cluster = clusters[record.task_node]
        weights[(record.family, has_mixed[cluster])][cluster] += 1
    partition: dict[str, str] = {}
    fold: dict[str, int] = {}
    fold_bins = [(k, (k + 1) / FOLDS) for k in range(FOLDS)]
    fold_bins[-1] = (FOLDS - 1, 1.0 + 1e-12)
    part_bins = list(PARTITIONS[:-1]) + [(PARTITIONS[-1][0], 1.0 + 1e-12)]
    for (family, _), stratum in sorted(weights.items()):
        partition.update(_assign(stratum, lambda c, f=family: _order(partition_salt, f, c),
                                 part_bins))
        fold.update(_assign(stratum, lambda c, f=family: _order(fold_salt, f, c), fold_bins))
    return partition, fold


def build_rows(records: list[RunRecord], clusters: Mapping[str, str],
               partition: Mapping[str, str], fold: Mapping[str, int]) -> list[list[Any]]:
    rows = []
    for r in sorted(records, key=lambda r: r.run_id):
        cluster = clusters[r.task_node]
        rows.append([r.run_id, r.dataset, r.family, r.unit_id, r.model_key, cluster, r.success,
                     partition[cluster], fold[cluster], dict(sorted(r.flags.items()))])
    return rows


def check_invariants(rows: list[list[Any]]) -> dict[str, Any]:
    """No duplicate run IDs; every unit and cluster in one partition and one fold."""

    col = {name: k for k, name in enumerate(COLUMNS)}
    ids = Counter(row[col["run_id"]] for row in rows)
    duplicates = sorted(k for k, v in ids.items() if v > 1)
    if duplicates:
        raise ManifestError(f"duplicate run IDs: {duplicates[:5]}")
    leaks = {}
    for group in ("unit_id", "cluster_id"):
        for target in ("partition", "fold", "family"):
            seen: dict[str, set[Any]] = defaultdict(set)
            for row in rows:
                seen[row[col[group]]].add(row[col[target]])
            leaked = sorted(k for k, v in seen.items() if len(v) > 1)
            if leaked:
                raise ManifestError(f"{group} leaks across {target}: {leaked[:5]}")
            leaks[f"{group}_across_{target}"] = 0
    units: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        units[row[col["unit_id"]]].add(row[col["cluster_id"]])
    if any(len(v) > 1 for v in units.values()):
        raise ManifestError("a strict unit spans clusters")
    return {"duplicate_run_ids": 0, **leaks}


def summarize(rows: list[list[Any]]) -> dict[str, Any]:
    col = {name: k for k, name in enumerate(COLUMNS)}
    out: dict[str, Any] = {}
    for scope, key in (("family", "family"), ("dataset", "dataset")):
        groups: dict[str, list[list[Any]]] = defaultdict(list)
        for row in rows:
            groups[row[col[key]]].append(row)
        section = {}
        for name, members in sorted(groups.items()):
            outcomes: dict[str, set[bool]] = defaultdict(set)
            for row in members:
                outcomes[row[col["unit_id"]]].add(row[col["success"]])
            mixed = {u for u, v in outcomes.items() if len(v) == 2}
            by_part: dict[str, Any] = {}
            for part, _ in PARTITIONS:
                sub = [r for r in members if r[col["partition"]] == part]
                by_part[part] = {
                    "runs": len(sub),
                    "units": len({r[col["unit_id"]] for r in sub}),
                    "clusters": len({r[col["cluster_id"]] for r in sub}),
                    "strict_mixed_units": len({r[col["unit_id"]] for r in sub} & mixed),
                }
            by_fold = {}
            for k in range(FOLDS):
                sub = [r for r in members if r[col["fold"]] == k]
                by_fold[str(k)] = {"runs": len(sub),
                                   "strict_mixed_units": len({r[col["unit_id"]] for r in sub}
                                                             & mixed)}
            flags: Counter[str] = Counter()
            for row in members:
                for flag, value in row[col["flags"]].items():
                    flags[f"{flag}={value}" if not isinstance(value, bool) else flag] += (
                        1 if value is not False else 0)
            section[name] = {
                "runs": len(members),
                "success_runs": sum(r[col["success"]] for r in members),
                "units": len(outcomes),
                "strict_mixed_units": len(mixed),
                "clusters": len({r[col["cluster_id"]] for r in members}),
                "models": len({r[col["model_key"]] for r in members}),
                "partitions": by_part,
                "folds": by_fold,
                "flags": dict(sorted((k, v) for k, v in flags.items() if v)),
            }
        out[scope] = section
    return out


def outer_folds(families: Iterable[str] = PRIMARY_FAMILIES) -> dict[str, Any]:
    families = tuple(families)
    return {f"hold_out_{t}": {"target_family": t,
                              "source_families": [f for f in families if f != t],
                              "selection": "rows where family == target_family"}
            for t in families}


def check_counts(summary: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """Reproduce gate counts: accepted runs per dataset and strict mixed units per family."""

    problems = []
    for dataset, runs in expected["runs_by_dataset"].items():
        got = summary["dataset"].get(dataset, {}).get("runs", 0)
        if got != runs:
            problems.append(f"{dataset}: {got} runs != expected {runs}")
    for family, units in expected["strict_mixed_units_by_family"].items():
        got = summary["family"].get(family, {}).get("strict_mixed_units", 0)
        if got != units:
            problems.append(f"{family}: {got} strict mixed units != expected {units}")
    extra = set(summary["family"]) - set(expected["strict_mixed_units_by_family"])
    if extra and expected["strict_mixed_units_by_family"]:
        problems.append(f"unexpected families {sorted(extra)}")
    if problems:
        raise ManifestError("; ".join(problems))


def build_manifest(records: list[RunRecord], audit_clusters: Mapping[str, Any],
                   expected: Mapping[str, Any], provenance: Mapping[str, Any]) -> dict[str, Any]:
    if {r.family for r in records} - set(PRIMARY_FAMILIES):
        raise ManifestError("non-primary family in the primary run stream")
    clusters = cluster_index(audit_clusters, {r.task_node for r in records})
    partition, fold = assign_groups(records, clusters)
    rows = build_rows(records, clusters, partition, fold)
    invariants = check_invariants(rows)
    summary = summarize(rows)
    check_counts(summary, expected)
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "primary_families": list(PRIMARY_FAMILIES),
        "sensitivity_families": list(SENSITIVITY_FAMILIES),
        "partitioning": {
            "atom": "duplicate task cluster (contains every run of its strict units)",
            "strata": "within family: clusters with >=1 strict mixed unit vs none",
            "order": "sha256(salt|family|cluster_id)",
            "rule": "run-weight midpoint of cumulative order; fit <0.70, calibration <0.85, "
            "source_eval otherwise; folds: 5 equal bins with a second salt",
            "partition_salt": PARTITION_SALT,
            "fold_salt": FOLD_SALT,
            "targets": {name: edge for name, edge in PARTITIONS},
            "folds": FOLDS,
        },
        "outer_folds": outer_folds(),
        "invariants": invariants,
        "cluster_assignment_sha256": audit_clusters["assignment_sha256"],
        "expected_counts": dict(expected),
        "summary": summary,
        **provenance,
        "runs": {"columns": list(COLUMNS), "rows": rows},
    }
