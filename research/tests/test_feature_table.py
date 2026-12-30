from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from agentpile import ATIF_VERSION, EXT, Run

from trace_slicing import feature_table as ft
from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
CODE = (ROOT / "src/trace_slicing/feature_table.py",
        ROOT / "scripts/build_structural_feature_table.py")
TABLE_MANIFEST = ROOT / "manifests/structural_feature_table_manifest.json"
FORBIDDEN = re.compile(r"success|outcome", re.IGNORECASE)
PROHIBITED_COLUMNS = {"family", "dataset", "unit_id", "cluster_id", "model", "model_key",
                      "success", "outcome", "task", "text", "tool", "message", "arguments",
                      "output", "actor", "format", "pairing", "fold", "partition"}


def _run(run_id, tools, *, won=True, truncated=False, unnamed_at=None):
    steps = [{"step_id": 1, "source": "user", "message": "PRIVATE TASK"}]
    for k, tool in enumerate(tools):
        cid = f"c{k}"
        steps.append({"step_id": k + 2, "source": "agent", "message": "",
                      "tool_calls": [{"tool_call_id": cid,
                                      "function_name": "" if k == unnamed_at else tool,
                                      "arguments": {"secret": k}}],
                      "observation": {"results": [{"source_call_id": cid,
                                                   "content": "SECRET OUT"}]}})
    ext = {"version": "0", "outcome": {"success": won}, "task": {"id": "t", "text": "x"},
           "dataset": {"events_truncated": truncated}}
    return Run({"schema_version": ATIF_VERSION, "session_id": run_id, "trajectory_id": run_id,
                "agent": {"name": "a", "version": "1", "model_name": "model-x"},
                "steps": steps, "extra": {EXT: ext}})


def _streams():
    a = [_run("r2", ["x", "y", "x", "z"]), _run("r1", ["x"] * 5, truncated=True)]
    b = [_run("q1", ["s", "s", "t", "u", "s"], unnamed_at=4), _run("q0", [])]
    return [("ds_b", b), ("ds_a", a)]


IDS = ["ds_a:r1", "ds_a:r2", "ds_b:q0", "ds_b:q1"]


def _manifest(tmp_path, ids=IDS):
    rows = [[i, "ds", "fam", "u", "m", "cl", True, "fit", 0, {}] for i in ids]
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"runs": {"columns": [
        "run_id", "dataset", "family", "unit_id", "model_key", "cluster_id", "success",
        "partition", "fold", "flags"], "rows": rows}}))
    return path


def test_code_never_names_evaluation_labels():
    for path in CODE:
        hits = [line for line in path.read_text().splitlines() if FORBIDDEN.search(line)]
        assert not hits, f"{path.name}: {hits}"


def test_generated_manifest_has_no_evaluation_labels():
    if not TABLE_MANIFEST.is_file():
        pytest.skip("table not built")
    assert not FORBIDDEN.search(TABLE_MANIFEST.read_text())


def test_columns_are_declared_and_free_of_prohibited_fields():
    assert ft.COLUMNS == ("run_id", "progress", *sf.INTENDED_PRIMARY_FEATURES,
                          "unavailable_reason")
    assert len(ft.FEATURES) == 13
    assert not {c.lower() for c in ft.COLUMNS} & PROHIBITED_COLUMNS
    rows = ft.table_rows(_streams(), IDS)
    assert all(tuple(r) == ft.COLUMNS for r in rows)
    dumped = json.dumps(rows)
    for secret in ("PRIVATE", "SECRET", "model-x", "\"x\"", "fam", "True"):
        assert secret not in dumped


def test_load_run_ids_reads_only_run_id_and_checks_hash(tmp_path):
    path = _manifest(tmp_path)
    with pytest.raises(ft.ManifestError):
        ft.load_run_ids(path)
    ids, digest = ft.load_run_ids(path, expected_sha256=None)
    assert ids == IDS and digest == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ft.ManifestError):
        ft.load_run_ids(_manifest(tmp_path, IDS + IDS[:1]), expected_sha256=None)


def test_rows_are_sorted_and_cover_every_run_at_every_level():
    rows = ft.table_rows(_streams(), IDS)
    keys = [(r["run_id"], r["progress"]) for r in rows]
    assert keys == [(i, p) for i in sorted(IDS) for p in (25, 50, 75, 100)]
    counts = ft.validate(rows, IDS)
    assert counts == {"rows": 16, "runs": 4, "rows_by_progress": dict.fromkeys(
        ("25", "50", "75", "100"), 4)}


def test_nulls_and_reasons_are_preserved_through_parquet(tmp_path):
    rows = ft.table_rows(_streams(), IDS)
    truncated = [r for r in rows if r["run_id"] == "ds_a:r1"]
    assert all(r["unavailable_reason"] == "trace_truncated" for r in truncated)
    assert all(r[n] is None for r in truncated for n in ft.FEATURES)
    unnamed = {r["progress"]: r for r in rows if r["run_id"] == "ds_b:q1"}
    assert unnamed[75]["unavailable_reason"] is None and unnamed[75]["unique_tool_count"] == 3
    assert unnamed[100]["unavailable_reason"] == "tool_name_missing"
    assert unnamed[100]["call_count"] == 5 and unnamed[100]["unique_tool_count"] is None
    empty = [r for r in rows if r["run_id"] == "ds_b:q0"]
    assert all(r["call_count"] == 0 and r["unavailable_reason"] is None for r in empty)
    ft.write_parquet(rows, tmp_path / "t.parquet")
    assert ft.read_parquet(tmp_path / "t.parquet") == rows
    nulls = ft.null_counts(rows)
    assert nulls["100"]["unique_tool_count"] == 2 and nulls["100"]["call_count"] == 1
    assert ft.reason_counts(rows)["100"] == {"none": 2, "tool_name_missing": 1,
                                             "trace_truncated": 1}


def test_build_is_deterministic_bytes_and_logical(tmp_path):
    rows = ft.table_rows(_streams(), IDS)
    again = ft.table_rows(list(reversed(_streams())), IDS)
    assert ft.logical_sha256(rows) == ft.logical_sha256(again)
    one = ft.write_parquet(rows, tmp_path / "a.parquet")
    two = ft.write_parquet(again, tmp_path / "b.parquet")
    assert one == two
    assert ft.logical_sha256(ft.read_parquet(tmp_path / "a.parquet")) == ft.logical_sha256(rows)


def test_logical_hash_is_sensitive_to_values_nulls_and_order():
    rows = ft.table_rows(_streams(), IDS)
    base = ft.logical_sha256(rows)
    changed = [dict(r) for r in rows]
    changed[5]["tool_entropy"] = (changed[5]["tool_entropy"] or 0.0) + 1e-12
    nulled = [dict(r) for r in rows]
    nulled[5]["call_count"] = None
    assert len({base, ft.logical_sha256(changed), ft.logical_sha256(nulled),
                ft.logical_sha256(rows[::-1])}) == 4


def test_label_flip_does_not_change_rows():
    won = ft.run_rows("k", _run("k", ["a", "b", "a"], won=True))
    lost = ft.run_rows("k", _run("k", ["a", "b", "a"], won=False))
    assert won == lost


def test_count_invariants_fail_loudly():
    rows = ft.table_rows(_streams(), IDS)
    with pytest.raises(ft.TableError):
        ft.validate(rows[:-1], IDS)
    with pytest.raises(ft.TableError):
        ft.validate(rows[1:] + rows[:1], IDS)
    extra = [dict(r) for r in rows]
    extra[0]["family"] = "swe"
    with pytest.raises(ft.TableError):
        ft.validate(extra, IDS)
    with pytest.raises(ft.TableError):
        ft.table_rows(_streams(), IDS[:-1])
    with pytest.raises(ft.TableError):
        ft.table_rows(_streams(), IDS + ["ds_a:never"])
    duplicated = _streams() + [("ds_a", [_run("r2", ["x"])])]
    with pytest.raises(ft.TableError):
        ft.table_rows(duplicated, IDS)


def test_feature_view_blocks_outcome_access():
    view = ft.FeatureView(_run("k", ["a"]))
    with pytest.raises(AttributeError):
        _ = view.outcome
