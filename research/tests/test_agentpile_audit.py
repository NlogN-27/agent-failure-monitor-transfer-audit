from __future__ import annotations

from types import SimpleNamespace

from trace_slicing.agentpile_audit import audit_runs, evaluate_gate, primary_model


def _run(run_id, task, success, *, model="m", text="task", steps=1, dataset=None):
    return SimpleNamespace(
        id=run_id,
        task={"id": task, "text": text},
        outcome={"success": success},
        agents=[{"id": "assistant", "name": model, "model": model}],
        steps=[{}] * steps,
        source={"format": "fixture", "revision": "abc"},
        dataset=dataset or {},
    )


def test_primary_model_ignores_user_simulator() -> None:
    run = _run("r", "t", True)
    run.agents = [
        {"id": "user", "name": "user_simulator", "model": "user-model"},
        {"id": "assistant", "name": "agent", "model": "executor"},
    ]
    assert primary_model(run, "tau2_bench") == "executor"


def test_dataset_specific_model_fields() -> None:
    assert primary_model(_run("r", "t", True, dataset={"model": "claude"}), "swe_smith") == "claude"
    assert primary_model(
        _run("r", "t", True, dataset={"pipeline_name": "qwen"}), "agentdojo"
    ) == "qwen"


def test_audit_counts_only_mixed_model_task_units() -> None:
    runs = [
        _run("1", "a", True),
        _run("2", "a", False),
        _run("3", "b", True),
        _run("4", "c", None),
    ]
    summary, fingerprints = audit_runs("tau2_bench", "tau", runs)
    assert summary["runs_seen"] == 4
    assert summary["runs_used"] == 3
    assert summary["mixed_model_task_units"] == 1
    assert summary["mixed_tasks_ignoring_model"] == 1
    assert summary["runs_in_mixed_units"] == 2
    assert summary["outcomes"] == {"success": 2, "failure": 1, "null": 1}
    assert len(fingerprints) == 1  # fixture text is identical


def test_tau_empty_placeholder_is_dropped() -> None:
    summary, _ = audit_runs("tau_bench", "tau", [_run("1", "a", False, steps=1, text="")])
    assert summary["runs_used"] == 0
    assert summary["dropped_zero_step"] == 1


def test_gate_aggregates_datasets_into_families() -> None:
    rows = [
        {"family": "tau", "mixed_model_task_units": 30},
        {"family": "tau", "mixed_model_task_units": 25},
        {"family": "swe", "mixed_model_task_units": 100},
        {"family": "web", "mixed_model_task_units": 10},
    ]
    gate = evaluate_gate(rows, minimum_units=50, minimum_families=2)
    assert gate["passed"]
    assert gate["passing_families"] == ["swe", "tau"]
