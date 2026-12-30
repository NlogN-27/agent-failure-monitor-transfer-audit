from __future__ import annotations

import hashlib
import json
import random

import pytest

from trace_slicing.experiment_manifest import (
    COLUMNS,
    PRIMARY_FAMILIES,
    ManifestError,
    RunRecord,
    assign_groups,
    build_manifest,
    canonical_json,
    check_counts,
    cluster_id_of,
    cluster_index,
    outer_folds,
)

SECRET = "Please fix the zeta parser crash"


def _clusters(nodes, groups=()):
    index = {n: cluster_id_of([n]) for n in nodes}
    members = []
    for group in groups:
        cid = cluster_id_of(group)
        members.append({"id": cid, "members": sorted(group)})
        index.update({n: cid for n in group})
    assignment = hashlib.sha256("\n".join(sorted(
        f"{n}\t{c}" for n, c in index.items())).encode()).hexdigest()
    return {"multi_task_cluster_members": members, "assignment_sha256": assignment,
            "task_nodes": len(index)}


def _records(n_tasks=200, families=PRIMARY_FAMILIES, runs=3, seed=0):
    rng = random.Random(seed)
    out = []
    for family in families:
        dataset = f"ds_{family}"
        for t in range(n_tasks):
            for m in ("a", "b"):
                for r in range(runs):
                    out.append(RunRecord(
                        run_id=f"{dataset}:{m}/{t}/{r}", dataset=dataset, family=family,
                        unit_id=f"{dataset}:{m}|{t}", model_key=m, task_node=f"{dataset}:{t}",
                        success=rng.random() < 0.5))
    return out


def _expected(records):
    datasets, units = {}, {}
    for r in records:
        datasets[r.dataset] = datasets.get(r.dataset, 0) + 1
    for family in {r.family for r in records}:
        outcomes = {}
        for r in records:
            if r.family == family:
                outcomes.setdefault(r.unit_id, set()).add(r.success)
        units[family] = sum(len(v) == 2 for v in outcomes.values())
    return {"runs_by_dataset": datasets, "strict_mixed_units_by_family": units}


def _manifest(records, groups=()):
    clusters = _clusters({r.task_node for r in records}, groups)
    return build_manifest(records, clusters, _expected(records), {"provenance": "test"})


def _column(manifest, name):
    k = COLUMNS.index(name)
    return [row[k] for row in manifest["runs"]["rows"]]


def test_cluster_groups_units_and_duplicate_tasks_together() -> None:
    records = _records(n_tasks=50)
    group = ["ds_swe:1", "ds_swe:2", "ds_swe:3"]
    manifest = _manifest(records, [group])
    rows = manifest["runs"]["rows"]
    col = {c: k for k, c in enumerate(COLUMNS)}
    grouped = {(row[col["partition"]], row[col["fold"]]) for row in rows
               if row[col["unit_id"]].split("|")[1] in {"1", "2", "3"}
               and row[col["family"]] == "swe"}
    assert len(grouped) == 1
    assert manifest["invariants"]["cluster_id_across_partition"] == 0


def test_deterministic_and_order_independent() -> None:
    records = _records()
    first = canonical_json(_manifest(records))
    shuffled = list(records)
    random.Random(4).shuffle(shuffled)
    assert canonical_json(_manifest(shuffled)) == first


def test_partition_ratios_and_folds_are_balanced() -> None:
    manifest = _manifest(_records(n_tasks=400))
    for family in PRIMARY_FAMILIES:
        parts = manifest["summary"]["family"][family]["partitions"]
        total = sum(p["runs"] for p in parts.values())
        assert abs(parts["fit"]["runs"] / total - 0.70) < 0.02
        assert abs(parts["calibration"]["runs"] / total - 0.15) < 0.02
        assert abs(parts["source_eval"]["runs"] / total - 0.15) < 0.02
        folds = manifest["summary"]["family"][family]["folds"]
        assert all(abs(f["runs"] / total - 0.2) < 0.02 for f in folds.values())


def test_midpoint_boundaries() -> None:
    records = [RunRecord(f"d:{k}", "d", "swe", f"d:u{k}", "m", f"d:{k}", True)
               for k in range(20)]
    clusters = {r.task_node: r.task_node for r in records}
    partition, fold = assign_groups(records, clusters)
    counts = {name: list(partition.values()).count(name)
              for name in ("fit", "calibration", "source_eval")}
    assert counts == {"fit": 14, "calibration": 3, "source_eval": 3}
    assert sorted(list(fold.values()).count(k) for k in range(5)) == [4] * 5
    single = [records[0]]
    assert assign_groups(single, {"d:0": "d:0"})[0] == {"d:0": "fit"}


def test_no_raw_text_and_flags_are_declared() -> None:
    records = _records(n_tasks=5)
    manifest = _manifest(records)
    assert SECRET.casefold() not in canonical_json(manifest).casefold()
    with pytest.raises(ManifestError, match="undeclared flags"):
        RunRecord("x", "d", "swe", "u", "m", "d:t", True, {"task_text": SECRET})


def test_hash_changes_with_salt_or_label() -> None:
    records = _records(n_tasks=100)
    clusters = {r.task_node: r.task_node for r in records}
    base = assign_groups(records, clusters)
    assert assign_groups(records, clusters, partition_salt="other")[0] != base[0]
    flipped = list(records)
    flipped[0] = RunRecord(**{**flipped[0].__dict__, "success": not flipped[0].success})
    assert canonical_json(_manifest(flipped)) != canonical_json(_manifest(records))


def test_count_validation_and_cluster_hash() -> None:
    records = _records(n_tasks=10)
    manifest = _manifest(records)
    expected = _expected(records)
    bad = {**expected, "strict_mixed_units_by_family": {
        **expected["strict_mixed_units_by_family"], "swe": 10**6}}
    with pytest.raises(ManifestError, match="strict mixed units"):
        check_counts(manifest["summary"], bad)
    clusters = _clusters({r.task_node for r in records})
    clusters["assignment_sha256"] = "0" * 64
    with pytest.raises(ManifestError, match="assignment hash"):
        cluster_index(clusters, {r.task_node for r in records})


def test_duplicate_run_ids_and_non_primary_family_rejected() -> None:
    records = _records(n_tasks=5)
    with pytest.raises(ManifestError, match="duplicate run IDs"):
        _manifest(records + [records[0]])
    other = [RunRecord("t:1", "terminalbench2", "terminal", "u", "m", "terminalbench2:1", True)]
    with pytest.raises(ManifestError, match="non-primary"):
        _manifest(records + other)


def test_outer_folds_name_targets_without_run_lists() -> None:
    folds = outer_folds()
    assert set(folds) == {f"hold_out_{f}" for f in PRIMARY_FAMILIES}
    assert folds["hold_out_mcp"]["source_families"] == ["swe", "general_assistant",
                                                        "computer_use"]
    assert all(set(f) == {"target_family", "source_families", "selection"}
               for f in folds.values())
    assert len(json.dumps(folds)) < 2000
