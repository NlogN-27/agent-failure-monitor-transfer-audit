from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentpile import EXT, MISSING, Run, validate

from trace_slicing.gelato_osworld_adapter import (
    LICENSE,
    PAIRING_RULE,
    REVISION,
    ExcludedRun,
    Location,
    audit_conversion,
    compare_to_source,
    convert_run,
    iter_runs,
    run_id,
    step_counter,
    unit_id,
)

SNAPSHOT = (
    Path(__file__).resolve().parents[1]
    / ".cache/huggingface/hub/datasets--mlfoundations--gelato-osworld-agent-trajectories/snapshots"
    / REVISION
)
TASK = "0a0faba3-5580-44df-965d-f562a99b291c"
LOC = Location("gelato-30b", 2, "chrome", TASK)


def _out(step):
    return f"Action (tool call) is executed. current step is {step} out of 50."


def _call(cid, name="click", step=1, **changes):
    item = {
        "call_id": cid,
        "name": name,
        "arguments": {"instruction": "the OK button", "num_clicks": 1},
        "reasoning": f"why {cid}",
        "command": "import pyautogui; pyautogui.click(1, 2)",
        "tool_output": _out(step),
    }
    item.update(changes)
    return item


def _items():
    return [
        _call("call_a", step=1),
        _call("call_b", "hotkey", step=2, arguments={"keys": ["ctrl", "l"]}, reasoning=None),
        _call("call_c", "type", step=3, tool_output="Error: local variable 'resp' referenced"),
        _call("call_d", step=5),
        {"type": "TERMINATE"},
    ]


def _convert(items=None, result="1.0\n", loc=LOC):
    text = json.dumps(_items() if items is None else items)
    return convert_run(loc, result, text), text


def _ext(step):
    return step["extra"][EXT]


def test_conversion_is_valid_and_preserves_order_ids_and_bindings():
    run, text = _convert()
    assert validate(run) == []
    assert compare_to_source(run, LOC, "1.0\n", text) == []
    assert run.id == run_id(LOC) == f"gelato_osworld/gelato-30b|chrome|{TASK}|run_2"
    assert [_ext(s)["source_ref"] for s in run.steps] == [0, 1, 2, 3, 4]
    events = [(e.kind, e.call_id, e.source_ref) for e in run.events()]
    assert events == [
        ("call", "call_a", 0),
        ("result", "call_a", 0),
        ("call", "call_b", 1),
        ("result", "call_b", 1),
        ("call", "call_c", 2),
        ("result", "call_c", 2),
        ("call", "call_d", 3),
        ("result", "call_d", 3),
    ]
    first = run.steps[0]
    assert first["reasoning_content"] == "why call_a"
    assert _ext(first)["result_fields"] == [{"paired_by": PAIRING_RULE}]
    assert _ext(first)["calls"]["call_a"]["source_fields"]["command"].startswith("import")
    assert "reasoning_content" not in run.steps[1]
    assert _ext(run.steps[1])["source_fields"] == {"reasoning_state": "null"}
    assert _ext(run.steps[2])["calls"]["call_c"]["error"]["rule"] == "tool_output_prefix"
    assert run.dataset["error_outputs"] == 1


def test_termination_is_a_status_step_without_a_call():
    run, _ = _convert()
    last = run.steps[-1]
    assert "tool_calls" not in last and "observation" not in last
    assert _ext(last)["role"] == "status" and _ext(last)["message_state"] == "missing"
    assert _ext(last)["source_fields"] == {"status": "TERMINATE"}
    assert {lab["name"]: lab["value"] for lab in run.labels}["termination"] == "TERMINATE"
    only, text = _convert([{"type": "INFEASIBLE"}], result="0")
    assert validate(only) == [] and compare_to_source(only, LOC, "0", text) == []
    assert not any(e.kind == "call" for e in only.events())


def test_identity_outcome_and_provenance():
    run, _ = _convert(result="0.9595887245")
    assert run.outcome["success"] is False and run.outcome["score"] == 0.9595887245
    assert run.outcome["raw"]["text"] == "0.9595887245"
    assert _convert(result="1\n")[0].outcome["success"] is True
    assert run.dataset["unit_id"] == unit_id(LOC) == f"gelato_osworld/gelato-30b|chrome|{TASK}"
    assert run.dataset["unit"] == {"agent": "gelato-30b", "domain": "chrome", "task_id": TASK}
    assert run.dataset["license"] == LICENSE and run.source["revision"] == REVISION
    assert run.source["file"] == f"gelato-30b/run_2/chrome/{TASK}/traj.jsonl"
    assert run.agents == [{"id": "agent", "name": "gelato-30b", "model": None, "tools": []}]
    other = unit_id(Location("gelato-30b", 2, "multi_apps", TASK))
    assert other != run.dataset["unit_id"]


def test_step_counter_gaps_are_counted_not_filled():
    run, _ = _convert()
    assert run.dataset["step_counter"] == {
        "stated": 3,
        "unstated": 1,
        "gaps": 1,
        "unrecorded_steps_at_least": 1,
    }
    assert len(run.steps) == 5
    assert step_counter([_call("x", step=3)])["gaps"] == 1


def test_missing_repeated_and_variant_fields_get_marked_stand_ins():
    items = [
        _call("dup", step=1),
        _call("dup", step=2),
        {k: v for k, v in _call("x", step=3).items() if k not in ("call_id", "name", "command")},
        _call(7, step=4, arguments=["raw"], extra_key=True),
        {k: v for k, v in _call("y", step=5).items() if k not in ("arguments", "tool_output")},
    ]
    run, text = _convert(items)
    assert validate(run) == []
    assert compare_to_source(run, LOC, "1.0\n", text) == []
    ids = [s["tool_calls"][0]["tool_call_id"] for s in run.steps]
    assert ids == ["dup", "item1", "item2", "item3", "y"]
    second = _ext(run.steps[1])["calls"]["item1"]
    assert second["id_generated"] and second["source_id"] == "dup"
    assert second["source_fields"]["call_id_state"] == "repeated"
    assert second["source_fields"]["call_id_occurrence"] == 2
    absent = _ext(run.steps[2])["calls"]["item2"]
    assert absent["source_fields"]["call_id_state"] == "absent" and "source_id" not in absent
    assert absent["source_fields"]["name_state"] == "absent"
    assert absent["source_fields"]["command_state"] == "absent"
    assert run.steps[2]["tool_calls"][0]["function_name"] == ""
    odd = _ext(run.steps[3])["calls"]["item3"]
    assert odd["source_id"] == 7 and odd["arguments_state"] == "unparsed"
    assert odd["source_fields"]["extra_item_fields"] == {"extra_key": True}
    calls = [e for e in run.events() if e.kind == "call"]
    assert calls[3].content == ["raw"] and calls[4].content is MISSING
    last = run.steps[4]
    assert "observation" not in last
    assert _ext(last)["source_fields"]["tool_output_state"] == "absent"
    assert run.dataset["generated_call_ids"] == 3


@pytest.mark.parametrize(
    ("result", "traj", "reason"),
    [
        (None, "[]", "result_missing"),
        ("pass", json.dumps(_items()), "result_unparseable"),
        ("nan", json.dumps(_items()), "result_not_finite"),
        ("inf", json.dumps(_items()), "result_not_finite"),
        ("1.0", None, "traj_missing"),
        ("1.0", "\n", "traj_empty"),
        ("1.0", "[]\n[]", "traj_multiline"),
        ("1.0", "[oops", "traj_unparseable"),
        ("1.0", "{}", "traj_not_list"),
        ("1.0", "[]", "traj_empty_list"),
        ("1.0", "[1]", "item_not_object"),
        ("1.0", json.dumps([{"type": "TERMINATE", "call_id": "c"}]), "item_mixed_form"),
    ],
)
def test_exclusions_are_named(result, traj, reason):
    with pytest.raises(ExcludedRun) as caught:
        convert_run(LOC, result, traj)
    assert caught.value.reason == reason


def test_compare_detects_order_binding_and_outcome_corruption():
    run, text = _convert()

    swapped = run.to_dict()
    steps = swapped["steps"]
    steps[0]["tool_calls"], steps[1]["tool_calls"] = steps[1]["tool_calls"], steps[0]["tool_calls"]
    assert compare_to_source(Run(swapped), LOC, "1.0\n", text)

    rebound = run.to_dict()
    rebound["steps"][0]["observation"]["results"][0]["content"] = _out(2)
    assert compare_to_source(Run(rebound), LOC, "1.0\n", text)

    relabelled = run.to_dict()
    relabelled["extra"][EXT]["outcome"]["success"] = False
    assert compare_to_source(Run(relabelled), LOC, "1.0\n", text)

    moved = Location("gelato-30b", 3, "chrome", TASK)
    assert compare_to_source(run, moved, "1.0\n", text)


def _tree(root: Path, agent: str, run: int, task: str, score: str, items) -> None:
    path = root / agent / f"run_{run}" / "os" / task
    path.mkdir(parents=True)
    (path / "result.txt").write_text(score)
    if items is not None:
        (path / "traj.jsonl").write_text(json.dumps(items))


def test_directory_audit_counts_units_and_exclusions(tmp_path):
    for run, score in ((1, "1.0"), (2, "0"), (3, "0.5")):
        _tree(tmp_path, "a", run, "t1", score, _items())
    for run in (1, 2, 3):
        _tree(tmp_path, "a", run, "t2", "1", _items())
    _tree(tmp_path, "b", 1, "t1", "1.0", None)
    (tmp_path / "b" / "extra").mkdir()
    (tmp_path / "b" / "extra" / "x" / "y").mkdir(parents=True)
    (tmp_path / "b" / "extra" / "x" / "y" / "result.txt").write_text("1")
    summary = audit_conversion(tmp_path)
    assert summary["runs_emitted"] == 6 and summary["source_mismatch_runs"] == 0
    assert summary["exclusions"] == {"traj_missing": 1, "bad_path": 1}
    assert summary["model_task_units"] == 2 and summary["mixed_model_task_units"] == 1
    assert summary["score_kinds"] == {"1.0": 4, "0.0": 1, "partial": 1}
    assert len(list(iter_runs(tmp_path))) == 6


needs_snapshot = pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="Gelato snapshot not downloaded")


@needs_snapshot
def test_full_snapshot_audit():
    s = audit_conversion(SNAPSHOT)
    assert s["run_dirs_seen"] == s["runs_emitted"] == 2166
    assert s["exclusions"] == {}
    assert s["duplicate_run_ids"] == 0 and s["duplicate_call_ids_across_runs"] == 0
    assert s["generated_call_ids"] == 0
    assert s["source_mismatch_runs"] == 0
    assert s["outcomes"] == {"success": 1208, "failure": 958}
    assert s["score_kinds"] == {"1.0": 1208, "0.0": 909, "partial": 49}
    assert s["agents"] == {"gelato-30b": 1083, "gta1-32b_baseline": 1083}
    assert s["tasks"] == 361 and len(s["domains"]) == 10
    assert s["model_task_units"] == 722 and s["unit_run_counts"] == {3: 722}
    assert s["mixed_model_task_units"] == 150
    assert s["mixed_units_by_agent"] == {"gelato-30b": 76, "gta1-32b_baseline": 74}
    assert s["item_forms"] == {"call": 32432, "status": 2166}
    assert s["statuses"] == {"TERMINATE": 1652, "INFEASIBLE": 514}


@needs_snapshot
def test_full_snapshot_every_run_validates():
    for run, loc, result_text, traj_text in iter_runs(SNAPSHOT):
        assert validate(run) == [], run.id
        assert compare_to_source(run, loc, result_text, traj_text) == [], run.id
        assert sum("type" in i for i in json.loads(traj_text)) == 1
        assert run.steps[-1]["extra"][EXT]["role"] == "status"
