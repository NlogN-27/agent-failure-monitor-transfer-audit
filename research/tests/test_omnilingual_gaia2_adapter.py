from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from agentpile import EXT, Run, validate

from trace_slicing.omnilingual_gaia2_adapter import (
    REVISION,
    ExcludedRow,
    audit_conversion,
    compare_to_source,
    convert_row,
    iter_runs,
    run_id,
    unit_id,
)

SNAPSHOT = (
    Path(__file__).resolve().parents[1]
    / ".cache/huggingface/hub/datasets--facebook--omnilingual-gaia2-results/snapshots"
    / REVISION
)
SUBMISSION = "acme__model-x__openclaw"


def _event(app, fn, args, ret, *, write=False, turn=0, is_agent=False):
    return {
        "app": app,
        "fn": fn,
        "args": args,
        "ret": ret,
        "write": write,
        "turn": turn,
        "is_agent": is_agent,
    }


def _events():
    return [
        _event(
            "AgentUserInterface", "send_message_to_agent", {"content": "Book it."}, "Message sent."
        ),
        _event("Contacts", "search_contacts", {"query": "Ana"}, "[{'id': 'c1'}]"),
        _event(
            "Calendar", "add_calendar_event", {"title": "Trip"}, "evt1", write=True, is_agent=True
        ),
        _event(
            "MessagingAppV2",
            "create_and_add_message",
            {"conversation_id": "k", "sender_id": "+1", "content": "hi"},
            "k",
            write=True,
        ),
        _event(
            "AgentUserInterface",
            "send_message_to_agent",
            {"content": "[Notifications]\n- messages: new"},
            "Message sent.",
            turn=1,
        ),
        _event("Shopping", "cancel_order", {"order_id": "o"}, "None", write=True, turn=1),
        _event(
            "Shopping", "cancel_order", {"order_id": "o"}, "None", write=True, turn=1, is_agent=True
        ),
        _event(
            "AgentUserInterface",
            "send_message_to_user",
            {"content": "Done."},
            "Message sent.",
            write=True,
            turn=1,
            is_agent=True,
        ),
    ]


def _row(**changes):
    row = {
        "submission": SUBMISSION,
        "scenario_id": "scenario_a",
        "capability": "execution",
        "lang": "eng_Latn",
        "run": 1,
        "success": True,
        "num_agent_events": 8,
        "failure_reason": "",
        "trace_published": True,
        "harness": "openclaw",
        "judge_model": "gpt-oss-120b",
        "judge_prompt_version": "omnilingual-gaia2",
        "num_oracle_events": 2,
        "n_turns": 2,
        "n_events": 8,
        "agent_response": "Done.",
        "model": "model-x",
        "started_at": None,
        "pass_at": "3",
        "judgments": "[]",
        "events": json.dumps(_events()),
        "reasoning": None,
    }
    row.update(changes)
    return row


def _convert(row):
    return convert_row(row, file=f"data/{SUBMISSION}__eng_Latn.parquet", row_index=0)


def _ext(step):
    return step["extra"][EXT]


def test_conversion_is_valid_and_preserves_order_and_roles():
    row = _row()
    run = _convert(row)
    assert validate(run) == []
    assert run.id == run_id(row) == f"omnilingual_gaia2/eng_Latn/{SUBMISSION}/scenario_a/run1"
    roles = [(_ext(s)["role"], _ext(s)["actor"]) for s in run.steps]
    assert roles == [
        ("user", "user"),
        ("unattributed", None),
        ("agent", "agent"),
        ("environment", "environment"),
        ("user", "user"),
        ("environment", "environment"),
        ("agent", "agent"),
        ("agent", "agent"),
    ]
    assert [s["source"] for s in run.steps] == [
        "user",
        "agent",
        "agent",
        "agent",
        "user",
        "agent",
        "agent",
        "agent",
    ]
    assert [_ext(s)["source_ref"] for s in run.steps] == list(range(8))
    assert run.steps[4]["message"].startswith("[Notifications]")
    assert compare_to_source(run, row) == []


def test_calls_bind_only_to_their_own_event_with_generated_ids():
    run = _convert(_row())
    step = run.steps[2]
    call = step["tool_calls"][0]
    assert call == {
        "tool_call_id": "ev2",
        "function_name": "Calendar__add_calendar_event",
        "arguments": {"title": "Trip"},
    }
    assert step["observation"]["results"] == [{"source_call_id": "ev2", "content": "evt1"}]
    sx = _ext(step)
    assert sx["calls"]["ev2"]["id_generated"] is True
    assert sx["calls"]["ev2"]["source_fields"] == {
        "app": "Calendar",
        "fn": "add_calendar_event",
        "write": True,
        "turn": 0,
        "is_agent": True,
    }
    assert sx["result_fields"] == [
        {"name": "Calendar__add_calendar_event", "paired_by": "same_source_event"}
    ]
    assert all(len(s.get("tool_calls", [])) <= 1 for s in run.steps)
    pairs = [(e.kind, e.call_id) for e in run.events() if e.kind != "message"]
    assert all(pairs[i][1] == pairs[i + 1][1] for i in range(0, len(pairs), 2))


def test_user_step_keeps_source_fields_without_inventing_a_call():
    step = _convert(_row()).steps[0]
    assert "tool_calls" not in step and "observation" not in step
    assert _ext(step)["source_fields"] == {
        "app": "AgentUserInterface",
        "fn": "send_message_to_agent",
        "ret": "Message sent.",
        "write": False,
        "turn": 0,
        "is_agent": False,
    }


def test_metadata_outcome_unit_and_provenance():
    row = _row(success=False, failure_reason="missed write", reasoning='[{"seq": 1}]')
    run = _convert(row)
    assert run.outcome["success"] is False
    assert run.outcome["raw"]["label_field"] == "success"
    assert run.outcome["raw"]["failure_reason"] == "missed write"
    assert run.task == {"id": "scenario_a", "text": None}
    assert run.dataset["unit_id"] == unit_id(row)
    assert run.dataset["unit"]["task_id"] == "scenario_a"
    assert run.dataset["submission"] == SUBMISSION and run.dataset["run"] == 1
    assert run.source["revision"] == REVISION
    assert run.source["file"] == f"data/{SUBMISSION}__eng_Latn.parquet"
    assert run.source["row"] == 0
    assert run.record["agent"] == {
        "name": "openclaw",
        "version": "unknown",
        "model_name": "model-x",
    }
    columns = run.dataset["source_columns"]
    assert columns["reasoning"]["present"] and len(columns["reasoning"]["sha256"]) == 64
    assert "reasoning" in run.source["lost_fields"]
    assert "failure_reason" not in run.dataset and "judgments" not in run.dataset
    assert {label["name"]: label["value"] for label in run.labels} == {
        "success": False,
        "events_truncated": False,
    }


def test_truncated_prefix_is_accepted_and_flagged():
    run = _convert(_row(n_events=200))
    assert run.dataset["events_truncated"] is True
    assert len(run.steps) == 8


def test_non_string_and_null_returns_round_trip():
    events = _events()
    events[1]["ret"] = None
    events[2]["ret"] = {"id": 1}
    row = _row(events=json.dumps(events))
    run = _convert(row)
    assert validate(run) == []
    results = [e for e in run.events() if e.kind == "result"]
    assert results[0].content is None and results[1].content == {"id": 1}
    assert compare_to_source(run, row) == []


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"lang": "fra_Latn"}, "non_english"),
        ({"trace_published": False}, "trace_not_published"),
        ({"success": None}, "outcome_null"),
        ({"events": None}, "events_null"),
        ({"events": "{not json"}, "events_unparseable"),
        ({"events": "{}"}, "events_not_list"),
        ({"events": "[]"}, "events_empty"),
        ({"events": json.dumps([{"app": "A", "fn": "f"}])}, "malformed_event"),
        ({"events": json.dumps([_event("A", "f", {}, "x", turn="0")])}, "malformed_event"),
        (
            {
                "events": json.dumps(
                    [
                        _event(
                            "AgentUserInterface",
                            "send_message_to_agent",
                            {"text": "x"},
                            "Message sent.",
                        )
                    ]
                )
            },
            "malformed_event",
        ),
        (
            {
                "events": json.dumps(
                    [
                        _event(
                            "AgentUserInterface",
                            "send_message_to_agent",
                            {"content": "x"},
                            "ok",
                            is_agent=True,
                        )
                    ]
                )
            },
            "conflicting_actor_evidence",
        ),
    ],
)
def test_exclusions_are_named(changes, reason):
    with pytest.raises(ExcludedRow) as caught:
        _convert(_row(**changes))
    assert caught.value.reason == reason


def test_compare_detects_order_role_and_binding_corruption():
    row = _row()
    run = _convert(row)
    swapped = run.to_dict()
    for index, step in ((2, swapped["steps"][2]), (3, swapped["steps"][3])):
        _ext(step)["source_ref"] = 5 - index
        _ext(step)["result_refs"] = [5 - index]
    assert any(p.startswith("order") for p in compare_to_source(Run(swapped), row))

    relabelled = run.to_dict()
    _ext(relabelled["steps"][1])["role"] = "agent"
    _ext(relabelled["steps"][1])["actor"] = "agent"
    assert any(p.startswith("role") for p in compare_to_source(Run(relabelled), row))

    rebound = run.to_dict()
    rebound["steps"][2]["observation"]["results"][0]["content"] = "other"
    assert any(p.startswith("result") for p in compare_to_source(Run(rebound), row))

    flipped = copy.deepcopy(run.record)
    flipped["extra"][EXT]["outcome"]["success"] = False
    assert "outcome: success differs from source" in compare_to_source(Run(flipped), row)


def _write_parquet(path: Path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(rows), path)


def test_parquet_reader_counts_exclusions_and_duplicates(tmp_path):
    from trace_slicing.external_dataset_audit import audit_omnilingual

    path = tmp_path / f"{SUBMISSION}__eng_Latn.parquet"
    rows = [
        _row(run=1, success=True),
        _row(run=2, success=False),
        _row(run=3, success=None),
        _row(run=4, trace_published=False, events=None, success=False),
        _row(scenario_id="scenario_b", run=1),
    ]
    _write_parquet(path, rows)
    summary = audit_conversion([path], root=tmp_path, compare=True)
    reference = audit_omnilingual([path])
    assert summary["runs_emitted"] == reference["rows_with_published_traces"] == 3
    assert summary["mixed_model_task_units"] == reference["mixed_model_task_units"] == 1
    assert summary["exclusions"] == {"outcome_null": 1, "trace_not_published": 1}
    assert summary["source_mismatch_runs"] == 0

    duplicate = tmp_path / "dup" / f"{SUBMISSION}__eng_Latn.parquet"
    duplicate.parent.mkdir()
    _write_parquet(duplicate, [_row(), _row()])
    assert audit_conversion([duplicate])["exclusions"] == {"duplicate_run_id": 1}


def test_reader_rejects_rows_in_the_wrong_shard(tmp_path):
    path = tmp_path / "other__model__openclaw__eng_Latn.parquet"
    _write_parquet(path, [_row()])
    with pytest.raises(ValueError, match="belongs to"):
        list(iter_runs([path]))


needs_snapshot = pytest.mark.skipif(
    not (SNAPSHOT / "data").is_dir(), reason="Omnilingual-GAIA2 snapshot not downloaded"
)


def _english_paths():
    return sorted((SNAPSHOT / "data").glob("*__eng_Latn.parquet"))


@needs_snapshot
def test_downloaded_stratified_sample_matches_source():
    sample = {}
    for run, row in iter_runs(_english_paths(), root=SNAPSHOT):
        stratum = (row["submission"], row["success"], run.dataset["events_truncated"])
        bucket = sample.setdefault(stratum, [])
        if len(bucket) < 2:
            bucket.append((run, row))
    runs = [pair for bucket in sample.values() for pair in bucket]
    assert len(runs) >= 25
    assert {row["submission"] for _, row in runs} >= {
        "anthropic__claude-4.7-opus__openclaw",
        "openai__gpt-5.4__openclaw",
    }
    for run, row in runs:
        assert validate(run) == []
        assert compare_to_source(run, row) == [], run.id


@needs_snapshot
def test_downloaded_english_conversion_reproduces_metadata_audit():
    from trace_slicing.external_dataset_audit import audit_omnilingual

    paths = _english_paths()
    summary = audit_conversion(paths, root=SNAPSHOT, compare=True)
    reference = audit_omnilingual(paths)
    assert summary["runs_emitted"] == reference["rows_with_published_traces"] == 11513
    assert summary["duplicate_run_ids"] == 0
    assert summary["source_mismatch_runs"] == 0
    for key in (
        "outcomes",
        "model_task_units",
        "mixed_model_task_units",
        "unit_run_counts",
        "submissions",
    ):
        assert summary[key] == reference[key], key
    assert summary["mixed_model_task_units"] == 1296
    assert sum(summary["exclusions"].values()) == summary["rows_seen"] - summary["runs_emitted"]
