from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentpile import EXT, MISSING, Run, validate

from trace_slicing.mcpmark_adapter import (
    NAME_STAND_IN,
    REVISION,
    MCPMarkAdapterError,
    RunPath,
    compare_to_source,
    convert_items,
    convert_run_dir,
    read_mcpmark,
    summarize,
)

SAMPLE = (
    Path(__file__).resolve().parents[1]
    / ".cache/huggingface/hub/datasets--Jakumetsu--mcpmark-trajectory-log/snapshots"
    / REVISION
    / "mcpmark-v1-0905"
)
SAMPLE_RUN = SAMPLE / "claude-sonnet-4__notion/run-1/company_in_a_box__goals_restructure"

PATH = RunPath("mcpmark-v1-0905", "model-x__notion", "model-x", "notion", "run-2", "cat__task")


def _assistant(text: str) -> dict:
    return {
        "id": "__fake_id__",
        "content": [{"annotations": [], "text": text, "type": "output_text"}],
        "role": "assistant",
        "status": "completed",
        "type": "message",
    }


def _call(cid: str, name: str = "API-post-search", arguments: str = '{"query": "x"}') -> dict:
    return {"arguments": arguments, "call_id": cid, "name": name, "type": "function_call",
            "id": "__fake_id__"}


def _output(cid: str, output: str = "ok") -> dict:
    return {"call_id": cid, "output": output, "type": "function_call_output"}


def _meta(success: bool = False, error: str | None = None, **extra) -> dict:
    return {
        "task_name": "cat__task",
        "model_name": "model-x-2025",
        "actual_model_name": "model-x-2025",
        "mcp": "notion",
        "execution_result": {"success": success, "error_message": error},
        "turn_count": 2,
        **extra,
    }


def _items() -> list:
    return [
        {"content": "Do the task.", "role": "user"},
        _assistant("Searching."),
        _call("c1"),
        _output("c1", "first"),
        _assistant("Two calls."),
        _call("c2", arguments="{}"),
        _call("c3", arguments="not json"),
        _output("c3", "third"),
        _output("c2", "second"),
        _assistant("Done."),
    ]


def test_order_text_calls_results_and_metadata_are_preserved() -> None:
    items = _items()
    run = convert_items(items, _meta(), PATH)
    assert validate(run) == []
    assert compare_to_source(items, run) == []
    assert [s["source"] for s in run.steps] == ["user", "agent", "agent", "agent"]
    kinds = [(e.kind, e.call_id) for e in run.events()]
    assert kinds == [
        ("message", None), ("message", None), ("call", "c1"), ("result", "c1"),
        ("message", None), ("call", "c2"), ("call", "c3"), ("result", "c3"),
        ("result", "c2"), ("message", None),
    ]
    step = run.steps[2]
    assert step["message"] == [{"type": "text", "text": "Two calls."}]
    assert [c["tool_call_id"] for c in step["tool_calls"]] == ["c2", "c3"]
    assert [r["source_call_id"] for r in step["observation"]["results"]] == ["c3", "c2"]
    sx = step["extra"][EXT]
    assert sx["result_refs"] == [7, 8]
    assert sx["calls"]["c3"] == {"source_ref": 6, "arguments_raw": "not json",
                                 "arguments_state": "unparsed", "source_fields": {"id": "__fake_id__"}}
    assert sx["message_raw"] == items[4]["content"]
    assert run.id == "model-x__notion/run-2/cat__task"
    assert run.task == {"id": "cat__task", "text": "Do the task."}
    assert run.outcome["success"] is False
    assert run.source["revision"] == REVISION
    assert run.agents[0]["model"] == "model-x-2025"
    assert run.dataset["unit_id"] == "model-x__notion/cat__task"
    assert run.dataset["service"] == "notion"
    assert run.dataset["run_name"] == "run-2"
    assert run.dataset["exclusion_reason"] is None
    assert run.dataset["provenance"]["item_count"] == len(items)


def test_call_without_preceding_message_opens_agent_step_without_message() -> None:
    items = [{"content": "go", "role": "user"}, _call("c1"), _output("c1")]
    run = convert_items(items, _meta(True), PATH)
    assert run.steps[1]["extra"][EXT]["message_state"] == "missing"
    assert [e.kind for e in run.events()] == ["message", "call", "result"]
    assert run.outcome["success"] is True


def test_unmatched_output_stays_unpaired_with_its_id() -> None:
    items = [{"content": "go", "role": "user"}, _assistant("a"), _output("ghost")]
    run = convert_items(items, _meta(), PATH)
    result = run.steps[1]["observation"]["results"][0]
    assert result["source_call_id"] is None
    assert run.steps[1]["extra"][EXT]["result_fields"] == [{"tool_call_id": "ghost"}]
    assert compare_to_source(items, run) == []


def test_reasoning_item_is_its_own_step() -> None:
    reasoning = {"id": "r1", "type": "reasoning",
                 "summary": [{"type": "summary_text", "text": "think"}]}
    items = [{"content": "go", "role": "user"}, reasoning, _call("c1"), _output("c1")]
    run = convert_items(items, _meta(), PATH)
    assert run.steps[1]["reasoning_content"] == "think"
    assert run.steps[1]["extra"][EXT]["source_fields"] == reasoning
    assert "tool_calls" not in run.steps[1]
    assert run.steps[2]["tool_calls"][0]["tool_call_id"] == "c1"


def test_null_and_missing_values_are_distinguished() -> None:
    items = [
        {"content": "go", "role": "user"},
        {"call_id": "c1", "name": "f", "type": "function_call"},
        {"call_id": "c1", "output": None, "type": "function_call_output"},
    ]
    run = convert_items(items, _meta(), PATH)
    events = list(run.events())
    assert events[1].content is MISSING
    assert compare_to_source(items, run) == []


def test_reused_call_ids_get_occurrence_qualified_ids() -> None:
    items = [
        {"content": "go", "role": "user"},
        _assistant("first"),
        _call("c1"),
        _call("c2"),
        _output("c1", "a1"),
        _output("c2", "b1"),
        _call("c1", arguments='{"query": "again"}'),
        _output("c1", "a2"),
        _assistant("third"),
        _call("c1"),
        _output("c1", "a3"),
    ]
    run = convert_items(items, _meta(), PATH)
    assert validate(run) == []
    assert compare_to_source(items, run) == []
    calls = [(c["tool_call_id"], s["step_id"]) for s in run.steps for c in s.get("tool_calls") or []]
    assert calls == [("c1#1", 2), ("c2", 2), ("c1#2", 3), ("c1#3", 4)]
    ext = run.steps[1]["extra"][EXT]
    assert ext["calls"]["c1#1"] == {"source_ref": 2, "id_generated": True, "source_id": "c1",
                                    "source_occurrence": 1, "source_fields": {"id": "__fake_id__"}}
    assert "id_generated" not in ext["calls"]["c2"]
    assert [r["source_call_id"] for r in run.steps[1]["observation"]["results"]] == ["c1#1", "c2"]
    assert ext["result_fields"] == [{"source_call_id": "c1", "source_occurrence": 1}, None]
    step3 = run.steps[2]
    assert step3["observation"]["results"] == [{"source_call_id": "c1#2", "content": "a2"}]
    assert step3["tool_calls"][0]["arguments"] == {"query": "again"}
    assert run.steps[3]["extra"][EXT]["result_fields"] == [
        {"source_call_id": "c1", "source_occurrence": 3}]
    pairs = [(e.kind, e.call_id) for e in run.events() if e.kind != "message"]
    assert pairs == [("call", "c1#1"), ("call", "c2"), ("result", "c1#1"), ("result", "c2"),
                     ("call", "c1#2"), ("result", "c1#2"), ("call", "c1#3"), ("result", "c1#3")]


def test_compare_detects_swapped_occurrence_pairing() -> None:
    items = [{"content": "go", "role": "user"}, _call("c1"), _output("c1", "a1"),
             _call("c1"), _output("c1", "a2")]
    run = convert_items(items, _meta(), PATH)
    record = run.to_dict()
    record["steps"][1]["observation"]["results"][0]["source_call_id"] = "c1#2"
    assert compare_to_source(items, Run(record)) != []


def test_null_and_absent_function_names_get_stand_in() -> None:
    items = [
        {"content": "go", "role": "user"},
        {"arguments": "{}", "call_id": "c1", "name": None, "type": "function_call"},
        _output("c1", "Error: name should be a valid string"),
        {"arguments": "{}", "call_id": "c2", "type": "function_call"},
        _output("c2"),
    ]
    run = convert_items(items, _meta(), PATH)
    assert validate(run) == []
    assert compare_to_source(items, run) == []
    names = [c["function_name"] for s in run.steps for c in s.get("tool_calls") or []]
    assert names == [NAME_STAND_IN, NAME_STAND_IN]
    calls = {cid: cx for s in run.steps for cid, cx in (s["extra"][EXT].get("calls") or {}).items()}
    assert calls["c1"] == {"source_ref": 1, "function_name_raw": None}
    assert calls["c2"] == {"source_ref": 3, "function_name_state": "missing"}
    record = run.to_dict()
    del record["steps"][1]["extra"][EXT]["calls"]["c1"]["function_name_raw"]
    assert compare_to_source(items, Run(record)) != []


@pytest.mark.parametrize(
    ("items", "reason"),
    [
        ([{"content": "go", "role": "user"}, {"type": "computer_call"}], "unsupported_item:computer_call"),
        ([{"content": "go", "role": "user"}, _call("c1"), _call("c1"), _output("c1")],
         "ambiguous_reused_call_id"),
        ([{"content": "go", "role": "user"}, _call("c1"), _output("c1"), _call("c1#2"),
          _call("c1")], "call_id_collision"),
        ([{"content": "go", "role": "user"}, _call("c1"), _output("c1"), _output("c1")],
         "duplicate_call_output"),
        ([{"content": "go", "role": "user"}, _output("c1")], "output_before_agent_step"),
        ([{"content": [{"type": "input_image", "image_url": "x"}], "role": "user"}],
         "unsupported_content_part:input_image"),
        ([{"content": "x", "role": "tool"}], "unsupported_role:tool"),
        ([], "empty_trajectory"),
    ],
)
def test_unsupported_sources_fail_with_named_reason(items: list, reason: str) -> None:
    with pytest.raises(MCPMarkAdapterError) as caught:
        convert_items(items, _meta(), PATH)
    assert caught.value.reason == reason


def _write(root: Path, model_service: str, run: str, task: str, meta: dict, items=None) -> None:
    directory = root / model_service / run / task
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps(meta))
    if items is not None:
        (directory / "messages.json").write_text(json.dumps(items))


def test_reader_counts_exclusions_and_failures_by_reason(tmp_path: Path) -> None:
    root = tmp_path / "mcpmark-v1-0905"
    _write(root, "model-x__notion", "run-1", "cat__task", _meta(True), _items())
    _write(root, "model-x__notion", "run-2", "cat__task", _meta(False, "Execution timed out"), _items())
    _write(root, "k2__notion", "run-1", "cat__task", _meta(True), _items())
    _write(root, "model-x__notion", "run-3", "cat__task", _meta(False))
    summary = summarize(read_mcpmark(root))
    assert summary == {
        "converted": 3,
        "adapter_failures": {"missing_trajectory": 1},
        "exclusions": {"accepted": 1, "api_or_timeout_error": 1, "model_alias": 1},
        "duplicate_run_ids": [],
    }
    run = convert_run_dir(root / "model-x__notion/run-1/cat__task", root)
    assert run.source["file"] == "mcpmark-v1-0905/model-x__notion/run-1/cat__task/messages.json"
    assert set(run.dataset["provenance"]["sha256"]) == {"messages.json", "meta.json"}


@pytest.mark.skipif(not (SAMPLE_RUN / "messages.json").is_file(), reason="MCPMark sample not downloaded")
def test_downloaded_sample_converts_with_full_fidelity() -> None:
    items = json.loads((SAMPLE_RUN / "messages.json").read_text())
    meta = json.loads((SAMPLE_RUN / "meta.json").read_text())
    run = convert_run_dir(SAMPLE_RUN, SAMPLE)
    assert validate(run) == []
    assert compare_to_source(items, run) == []
    assert run.id == "claude-sonnet-4__notion/run-1/company_in_a_box__goals_restructure"
    assert run.task["id"] == meta["task_name"]
    assert run.task["text"] == items[0]["content"]
    assert run.outcome["success"] is meta["execution_result"]["success"]
    assert run.agents[0]["model"] == meta["actual_model_name"]
    assert run.dataset["unit_id"] == "claude-sonnet-4__notion/company_in_a_box__goals_restructure"
    assert run.dataset["exclusion_reason"] is None
    agent_messages = [s for s in run.steps if s["source"] == "agent" and s["message"]]
    assert len(agent_messages) == meta["turn_count"]
    calls = [c["tool_call_id"] for s in run.steps for c in s.get("tool_calls") or []]
    results = [r["source_call_id"] for s in run.steps
               for r in (s.get("observation") or {}).get("results") or []]
    source_calls = [i["call_id"] for i in items if i.get("type") == "function_call"]
    assert calls == source_calls
    assert sorted(results) == sorted(source_calls)
