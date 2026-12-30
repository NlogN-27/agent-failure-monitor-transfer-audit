from __future__ import annotations

import json
from pathlib import Path

import pytest
from agentpile import EXT, Run, validate

from trace_slicing.terminalbench_adapter import (
    BINDING,
    LICENSE,
    REVISION,
    ExcludedRow,
    audit_conversion,
    compare_to_source,
    convert_row,
    iter_runs,
    run_id,
    unit_id,
    value_state,
)

SNAPSHOT = (
    Path(__file__).resolve().parents[1]
    / ".cache/huggingface/hub/datasets--yoonholee--terminalbench-trajectories/snapshots"
    / REVISION
)


def _steps():
    return [
        {"src": "system", "msg": "You are an agent.", "tools": None, "obs": None},
        {"src": "user", "msg": "Fix the build.", "tools": None, "obs": None},
        {
            "src": "agent",
            "msg": "Look around.",
            "tools": [{"fn": "bash_command", "cmd": "ls\n"}, {"fn": "bash_command", "cmd": "pwd"}],
            "obs": "a.txt\n/app",
        },
        {
            "src": "agent",
            "msg": "",
            "tools": [{"fn": "shell", "cmd": ["bash", "-lc", "make"]}],
            "obs": "ok",
        },
        {"src": "agent", "msg": "$3a", "tools": [{"fn": "", "cmd": 7}, {"cmd": ""}], "obs": None},
        {"src": "agent", "msg": "Done.", "tools": None, "obs": "late output"},
        {"src": "agent", "msg": "x", "tools": [{"fn": "finish"}], "obs": "$$5 cost"},
    ]


def _row(**changes):
    row = {
        "task_name": "fix-build",
        "agent": "terminus-2",
        "model": "m@provider",
        "reward": 1,
        "duration_seconds": 10.0,
        "input_tokens": None,
        "output_tokens": None,
        "cache_tokens": None,
        "cost_cents": 1.0,
        "trial_name": "fix-build__abc",
        "trial_id": "uuid-1",
        "started_at": "2025-11-01T00:00:00+00:00",
        "ended_at": "2025-11-01T00:01:00+00:00",
        "steps": json.dumps(_steps()),
    }
    row.update(changes)
    return row


def _convert(row, **kwargs):
    return convert_row(row, file="data/train-00000-of-00002.parquet", row_index=3, **kwargs)


def _ext(step):
    return step["extra"][EXT]


def test_conversion_is_valid_and_preserves_order_roles_and_values():
    row = _row()
    run = _convert(row)
    assert validate(run) == []
    assert compare_to_source(run, row) == []
    assert run.id == run_id(row) == "terminalbench2/terminus-2|m@provider|fix-build__abc"
    assert [s["source"] for s in run.steps] == ["system", "user"] + ["agent"] * 5
    assert [_ext(s)["actor"] for s in run.steps] == ["system", "user"] + ["agent"] * 5
    assert [_ext(s)["source_ref"] for s in run.steps] == list(range(7))
    calls = [e for e in run.events() if e.kind == "call"]
    assert [e.call_id for e in calls] == ["s2c0", "s2c1", "s3c0", "s4c0", "s4c1", "s6c0"]
    assert [e.content for e in calls][:4] == ["ls\n", "pwd", ["bash", "-lc", "make"], 7]


def test_combined_observation_is_one_unpaired_result():
    run = _convert(_row())
    multi = run.steps[2]
    assert len(multi["tool_calls"]) == 2
    assert multi["observation"]["results"] == [{"source_call_id": None, "content": "a.txt\n/app"}]
    assert _ext(multi)["result_fields"] == [{"binding": BINDING, "call_count": 2}]
    single = run.steps[3]
    assert single["observation"]["results"][0]["source_call_id"] is None
    assert "observation" not in run.steps[4]
    no_call = run.steps[5]
    assert "tool_calls" not in no_call
    assert no_call["observation"]["results"] == [{"source_call_id": None, "content": "late output"}]
    assert all(e.call_id is None for e in run.events() if e.kind == "result")


def test_stand_ins_and_scrape_artifacts_are_marked_not_rewritten():
    run = _convert(_row())
    step = run.steps[4]
    assert step["message"] == "$3a"
    assert _ext(step)["source_fields"]["msg_state"] == "unresolved_reference"
    blank, absent = step["tool_calls"]
    assert blank == {"tool_call_id": "s4c0", "function_name": "", "arguments": {"cmd": 7}}
    cx = _ext(step)["calls"]
    assert (
        cx["s4c0"]["function_name_raw"] == "" and cx["s4c0"]["source_fields"]["fn_state"] == "empty"
    )
    assert cx["s4c1"]["source_fields"] == {"fn_state": "absent", "cmd_state": "empty"}
    assert cx["s4c1"]["function_name_raw"] is None
    finish = _ext(run.steps[6])["calls"]["s6c0"]
    assert (
        finish["arguments_state"] == "missing" and run.steps[6]["tool_calls"][0]["arguments"] == {}
    )
    assert _ext(run.steps[6])["source_fields"]["obs_state"] == "dollar_escaped"
    marked = run.dataset["content_fidelity"]["marked_fields"]
    assert marked == {"unresolved_reference": 1, "empty": 2, "absent": 1, "dollar_escaped": 1}
    assert value_state(["bash", "$32"]) == "contains_unresolved_reference"
    assert value_state("echo $HOME") is None


def test_metadata_outcome_unit_and_provenance():
    row = _row(reward=0, trial_id="", started_at="", ended_at="")
    run = _convert(row)
    assert run.outcome == {
        "success": False,
        "score": 0.0,
        "raw": {"label_field": "reward", "mapping": "reward == 1 -> success", "reward": 0},
    }
    assert run.task == {"id": "fix-build", "text": None}
    assert (
        run.dataset["unit_id"] == unit_id(row) == "terminalbench2/terminus-2|m@provider|fix-build"
    )
    assert run.dataset["unit"] == {
        "agent": "terminus-2",
        "model": "m@provider",
        "task_id": "fix-build",
    }
    assert run.dataset["license"] == LICENSE
    assert run.dataset["content_fidelity"]["scrape_form"] == "without_trial_metadata"
    assert run.source["revision"] == REVISION and run.source["row"] == 3
    assert run.record["agent"] == {
        "name": "terminus-2",
        "version": "unknown",
        "model_name": "m@provider",
    }
    assert "steps" not in run.dataset


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"reward": None}, "reward_null"),
        ({"reward": 2}, "reward_not_binary"),
        ({"reward": True}, "reward_not_binary"),
        ({"steps": None}, "steps_column_null"),
        ({"steps": "null"}, "steps_json_null"),
        ({"steps": "[oops"}, "steps_unparseable"),
        ({"steps": "{}"}, "steps_not_list"),
        ({"steps": "[]"}, "steps_empty"),
        ({"steps": json.dumps([{"src": "agent", "msg": "x"}])}, "malformed_step"),
        (
            {"steps": json.dumps([{"src": "bot", "msg": "x", "tools": None, "obs": None}])},
            "malformed_step",
        ),
        (
            {"steps": json.dumps([{"src": "agent", "msg": "x", "tools": "ls", "obs": None}])},
            "malformed_step",
        ),
        (
            {
                "steps": json.dumps(
                    [{"src": "user", "msg": "x", "tools": [{"fn": "a", "cmd": "b"}], "obs": None}]
                )
            },
            "tools_on_non_agent_step",
        ),
        (
            {"steps": json.dumps([{"src": "agent", "msg": "x", "tools": None, "obs": "y"}])},
            "no_tool_call",
        ),
    ],
)
def test_exclusions_are_named(changes, reason):
    with pytest.raises(ExcludedRow) as caught:
        _convert(_row(**changes))
    assert caught.value.reason == reason


def test_compare_detects_order_content_binding_and_outcome_corruption():
    row = _row()
    run = _convert(row)

    swapped = run.to_dict()
    calls = swapped["steps"][2]["tool_calls"]
    calls[0], calls[1] = calls[1], calls[0]
    assert compare_to_source(Run(swapped), row)

    bound = run.to_dict()
    bound["steps"][3]["observation"]["results"][0]["source_call_id"] = "s3c0"
    assert compare_to_source(Run(bound), row)

    edited = run.to_dict()
    _ext(edited["steps"][2])["calls"]["s2c0"]["arguments_raw"] = "ls"
    assert compare_to_source(Run(edited), row)

    flipped = run.to_dict()
    flipped["extra"][EXT]["outcome"]["success"] = False
    assert "outcome: success differs from reward" in compare_to_source(Run(flipped), row)


def _write(path: Path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_dedupe_keeps_the_ranked_copy_and_records_the_dropped_one(tmp_path):
    lossy = _steps()
    lossy[2]["obs"] = "$3f"
    rows = [
        _row(trial_id="", started_at="", ended_at="", steps=json.dumps(lossy)),
        _row(),
        _row(trial_name="fix-build__def", reward=0),
    ]
    _write(tmp_path / "data" / "train-0.parquet", rows)
    summary = audit_conversion(
        sorted((tmp_path / "data").glob("*.parquet")), root=tmp_path, compare=True
    )
    assert summary["runs_emitted"] == 2 and summary["duplicate_groups"] == 1
    assert summary["exclusions"] == {"duplicate_dropped": 1}
    assert summary["mixed_model_task_units"] == 1 and summary["source_mismatch_runs"] == 0
    runs = {
        run.id: run for run, _ in iter_runs([tmp_path / "data" / "train-0.parquet"], root=tmp_path)
    }
    kept = runs[run_id(_row())]
    assert kept.dataset["trial_id"] == "uuid-1" and kept.source["row"] == 1
    assert kept.dataset["duplicates"] == [
        {
            "file": "data/train-0.parquet",
            "row": 0,
            "trial_id": "",
            "unresolved_references": 2,
            "steps_sha256": kept.dataset["duplicates"][0]["steps_sha256"],
        }
    ]


def test_conflicting_duplicates_are_excluded_whole(tmp_path):
    different = _steps()[:4]
    rows = [
        _row(),
        _row(reward=0, trial_id=""),
        _row(trial_name="t2"),
        _row(trial_name="t2", trial_id="", steps=json.dumps(different)),
        _row(trial_name="t3"),
    ]
    path = tmp_path / "data" / "train-0.parquet"
    _write(path, rows)
    summary = audit_conversion([path], root=tmp_path)
    assert summary["runs_emitted"] == 1
    assert summary["conflicting_duplicate_groups"] == {
        "conflicting_duplicate_reward": 1,
        "conflicting_duplicate_trajectory": 1,
    }
    assert summary["exclusions"] == {
        "conflicting_duplicate_reward": 2,
        "conflicting_duplicate_trajectory": 2,
    }


needs_snapshot = pytest.mark.skipif(
    not (SNAPSHOT / "data").is_dir(), reason="Terminal-Bench 2 snapshot not downloaded"
)


@pytest.fixture(scope="module")
def snapshot_summary():
    paths = sorted((SNAPSHOT / "data").glob("*.parquet"))
    return audit_conversion(paths, root=SNAPSHOT, compare=True)


@needs_snapshot
def test_full_snapshot_conversion_counts(snapshot_summary):
    s = snapshot_summary
    assert s["rows_seen"] == 52104
    assert s["runs_emitted"] == 29103
    assert s["duplicate_run_ids"] == 0
    assert s["source_mismatch_runs"] == 0
    assert s["duplicate_groups"] == 4952 and s["conflicting_duplicate_groups"] == {}
    assert s["exclusions"] == {
        "steps_json_null": 17642,
        "no_tool_call": 407,
        "duplicate_dropped": 4952,
    }
    assert sum(s["exclusions"].values()) == s["rows_seen"] - s["runs_emitted"]
    assert s["outcomes"] == {"failure": 19095, "success": 10008}
    assert (s["configurations"], s["agents"], s["models"], s["tasks"]) == (70, 9, 33, 89)
    assert s["model_task_units"] == 6158
    assert s["mixed_model_task_units"] == 1968
    assert s["scrape_forms"] == {"without_trial_metadata": 24173, "with_trial_metadata": 4930}


@needs_snapshot
def test_full_snapshot_stratified_sample_validates():
    paths = sorted((SNAPSHOT / "data").glob("*.parquet"))
    sample: dict[tuple, list] = {}
    for run, row in iter_runs(paths, root=SNAPSHOT):
        stratum = (row["agent"], row["reward"], bool(row["trial_id"]))
        bucket = sample.setdefault(stratum, [])
        if len(bucket) < 2:
            bucket.append((run, row))
    pairs = [pair for bucket in sample.values() for pair in bucket]
    assert len(pairs) >= 25
    for run, row in pairs:
        assert validate(run) == []
        assert compare_to_source(run, row) == [], run.id
        assert all(
            res["source_call_id"] is None
            for step in run.steps
            for res in (step.get("observation") or {}).get("results") or []
        )
