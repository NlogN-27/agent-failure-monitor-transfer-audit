from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from agentpile import ATIF_VERSION, EXT, Run

from trace_slicing import feature_table as ft
from trace_slicing import phase3_sequence as ps
from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
CODE = (ROOT / "src/trace_slicing/phase3_sequence.py",
        ROOT / "scripts/build_phase3_sequence_table.py")
TABLE = ROOT / "manifests/phase3_sequence_table.parquet"
TABLE_MANIFEST = ROOT / "manifests/phase3_sequence_table_manifest.json"
FROZEN_TABLE = ROOT / "manifests/structural_feature_table.parquet"
FORBIDDEN = re.compile(r"success|outcome", re.IGNORECASE)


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


def _streams(won=True):
    a = [_run("r2", ["x", "y", "x", "z"], won=won),
         _run("r1", ["x"] * 5, truncated=True, won=won)]
    b = [_run("q1", ["s", "s", "t", "u", "s"], unnamed_at=4, won=won), _run("q0", [], won=won)]
    return [("ds_b", b), ("ds_a", a)]


IDS = ["ds_a:r1", "ds_a:r2", "ds_b:q0", "ds_b:q1"]


def test_code_never_names_evaluation_labels():
    for path in CODE:
        hits = [line for line in path.read_text().splitlines() if FORBIDDEN.search(line)]
        assert not hits, f"{path.name}: {hits}"


def test_synthetic_sequences_follow_first_occurrence():
    seqs, _ = ps.collect(_streams(), IDS)
    by_id = {r["run_id"]: r for r in seqs}
    assert [r["run_id"] for r in seqs] == IDS
    assert by_id["ds_a:r2"] == {"run_id": "ds_a:r2", "placeholder_sequence": [1, 2, 1, 3],
                                "final_call_count": 4, "truncated": False}
    assert by_id["ds_a:r1"]["placeholder_sequence"] == [1] * 5
    assert by_id["ds_a:r1"]["truncated"] is True
    assert by_id["ds_b:q0"]["placeholder_sequence"] == []
    assert by_id["ds_b:q0"]["final_call_count"] == 0
    # an unnamed call is a null element, never merged with a named tool
    assert by_id["ds_b:q1"]["placeholder_sequence"] == [1, 1, 2, 3, None]
    assert ps.validate(seqs, IDS)["unnamed_calls"] == 1


def test_rows_hold_no_names_or_content():
    seqs, _ = ps.collect(_streams(), IDS)
    assert all(tuple(r) == ps.COLUMNS for r in seqs)
    dumped = json.dumps(seqs)
    for secret in ("PRIVATE", "SECRET", "model-x", '"x"', '"s"', "tool_"):
        assert secret not in dumped


def test_feature_rows_equal_frozen_table_rows():
    _, features = ps.collect(_streams(), IDS)
    assert features == ft.table_rows(_streams(), IDS)


def test_evaluation_label_does_not_change_any_output():
    a_seq, a_feat = ps.collect(_streams(won=True), IDS)
    b_seq, b_feat = ps.collect(_streams(won=False), IDS)
    assert ps.logical_sha256(a_seq) == ps.logical_sha256(b_seq)
    assert ft.logical_sha256(a_feat) == ft.logical_sha256(b_feat)


def test_coverage_errors():
    with pytest.raises(ps.SequenceError, match="not streamed"):
        ps.collect(_streams(), IDS + ["ds_a:extra"])
    with pytest.raises(ps.SequenceError, match="not in manifest"):
        ps.collect(_streams(), IDS[1:])
    streams = _streams()
    with pytest.raises(ps.SequenceError, match="twice"):
        ps.collect(streams + [("ds_a", [_run("r2", ["x"])])], IDS)


def test_sequence_from_stream_and_placeholder_rules():
    stream = [sf.OperationEvent("message"), sf.OperationEvent("call", "tool_1", 0),
              sf.OperationEvent("result", None, 0), sf.OperationEvent("call", "tool_2", 1),
              sf.OperationEvent("call", None, 2), sf.OperationEvent("call", "tool_1", 3)]
    assert ps.sequence_from_stream(stream) == [1, 2, None, 1]
    with pytest.raises(ps.SequenceError):
        ps.placeholder_index("bash")
    with pytest.raises(ps.SequenceError):
        ps.check_first_occurrence([1, 3])
    ps.check_first_occurrence([None, 1, 1, 2, None, 3])


def test_consistency_check_catches_disagreement():
    seq, rows = ps.run_records("ds:r", _run("r", ["x", "y"]))
    bad = dict(seq, final_call_count=3, placeholder_sequence=[1, 2, 1])
    with pytest.raises(ps.SequenceError, match="call_count"):
        ps.check_consistency(bad, rows)


def test_validate_rejects_bad_rows():
    seqs, _ = ps.collect(_streams(), IDS)
    with pytest.raises(ps.SequenceError):
        ps.validate(list(reversed(seqs)), IDS)
    broken = [dict(r) for r in seqs]
    broken[0]["final_call_count"] += 1
    with pytest.raises(ps.SequenceError):
        ps.validate(broken, IDS)


def test_parquet_is_deterministic_and_round_trips(tmp_path):
    seqs, _ = ps.collect(_streams(), IDS)
    one = ps.write_parquet(seqs, tmp_path / "a.parquet")
    two = ps.write_parquet(seqs, tmp_path / "b.parquet")
    assert one == two
    back = ps.read_parquet(tmp_path / "a.parquet")
    assert back == seqs
    assert ps.logical_sha256(back) == ps.logical_sha256(seqs)


# -- checked-in output ---------------------------------------------------------------


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def built():
    if not TABLE.is_file() or not TABLE_MANIFEST.is_file():
        pytest.skip("S0 sequence table not built (local-only output)")
    return json.loads(TABLE_MANIFEST.read_text()), ps.read_parquet(TABLE)


def test_checked_in_hashes_and_sidecars(built):
    manifest, rows = built
    for path in (TABLE, TABLE_MANIFEST):
        sidecar = path.with_name(path.name + ".sha256").read_text().split()
        assert sidecar == [_sha(path), path.name]
    assert manifest["parquet"]["sha256"] == _sha(TABLE)
    assert manifest["logical_sha256"] == ps.logical_sha256(rows)
    assert manifest["feature_reproduction"]["logical_sha256"] == (
        "b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113")
    assert not FORBIDDEN.search(TABLE_MANIFEST.read_text())


def test_checked_in_table_matches_manifest_and_frozen_features(built):
    manifest, rows = built
    ids, _ = ft.load_run_ids(ROOT / "manifests/failure_transfer_dataset_manifest.json")
    assert ps.validate(rows, ids) == manifest["counts"]
    assert len(rows) == 105576
    full = {r["run_id"]: r for r in ft.read_parquet(FROZEN_TABLE) if r["progress"] == 100}
    for row in rows:
        f = full[row["run_id"]]
        if row["truncated"]:
            assert f["unavailable_reason"] == "trace_truncated"
            continue
        assert f["call_count"] == float(row["final_call_count"])
        if None not in row["placeholder_sequence"]:
            assert f["unique_tool_count"] == float(len(set(row["placeholder_sequence"])))
        else:
            assert f["unavailable_reason"] == "tool_name_missing"
