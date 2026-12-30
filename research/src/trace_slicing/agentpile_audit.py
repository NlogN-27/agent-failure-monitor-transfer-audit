"""Dataset-feasibility summaries for AgentPile outcome-labelled trajectories."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

SPACE = re.compile(r"\s+")


def primary_model(run: Any, dataset: str) -> str:
    """Return a stable executor key without using outcome-adjacent fields."""

    if dataset == "swe_rebench_openhands":
        return "Qwen3-Coder-480B-A35B-Instruct"
    if dataset == "swe_gym_openhands":
        run_id = str(run.dataset.get("run_id") or "")
        return run_id.split("_maxiter_", 1)[0] or "unknown"
    if dataset == "swe_smith":
        return str(run.dataset.get("model") or "unknown")
    if dataset == "agentdojo":
        return str(run.dataset.get("pipeline_name") or "unknown")
    if dataset == "agent_reward_bench":
        parts = str(run.id).split("/", 2)
        return parts[1] if len(parts) > 2 else "unknown"
    for agent in run.agents:
        if agent.get("id") == "user" or agent.get("name") == "user_simulator":
            continue
        value = agent.get("model") or agent.get("name") or agent.get("id")
        if value:
            return str(value)
    return str(run.id).split("/", 1)[0] if "/" in str(run.id) else "unknown"


def task_fingerprint(run: Any) -> str | None:
    """Hash normalized source task text for exact cross-source overlap checks."""

    text = run.task.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    normalized = SPACE.sub(" ", text).strip().casefold()
    return hashlib.sha256(normalized.encode()).hexdigest()


def audit_runs(dataset: str, family: str, runs: Iterable[Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Summarize labels and repeated mixed outcomes without retaining trajectories."""

    outcome = Counter()
    models = Counter()
    formats = Counter()
    units: dict[tuple[str, str], Counter] = defaultdict(Counter)
    task_outcomes: dict[str, Counter] = defaultdict(Counter)
    fingerprints: dict[str, str] = {}
    runs_seen = runs_used = zero_step = missing_task = 0
    revisions: set[str] = set()

    for run in runs:
        runs_seen += 1
        success = run.outcome.get("success")
        if dataset == "tau_bench" and (
            not run.steps
            or not isinstance(run.task.get("text"), str)
            or not run.task["text"].strip()
        ):
            zero_step += 1
            continue
        if not isinstance(success, bool):
            outcome["null"] += 1
            continue
        task = run.task.get("id")
        if task is None:
            missing_task += 1
            continue
        runs_used += 1
        label = "success" if success else "failure"
        outcome[label] += 1
        model = primary_model(run, dataset)
        models[model] += 1
        units[(model, str(task))][label] += 1
        task_outcomes[str(task)][label] += 1
        formats[str(run.source.get("format") or "unknown")] += 1
        if run.source.get("revision"):
            revisions.add(str(run.source["revision"]))
        fingerprint = task_fingerprint(run)
        if fingerprint:
            fingerprints.setdefault(fingerprint, f"{dataset}:{task}")

    mixed = {key: counts for key, counts in units.items() if counts["success"] and counts["failure"]}
    mixed_tasks = {
        task: counts
        for task, counts in task_outcomes.items()
        if counts["success"] and counts["failure"]
    }
    mixed_runs = sum(sum(counts.values()) for counts in mixed.values())
    return {
        "dataset": dataset,
        "family": family,
        "runs_seen": runs_seen,
        "runs_used": runs_used,
        "outcomes": dict(outcome),
        "tasks": len(task_outcomes),
        "mixed_tasks_ignoring_model": len(mixed_tasks),
        "model_task_units": len(units),
        "mixed_model_task_units": len(mixed),
        "runs_in_mixed_units": mixed_runs,
        "mixed_unit_run_fraction": mixed_runs / runs_used if runs_used else None,
        "models": dict(models.most_common()),
        "formats": dict(formats),
        "source_revisions": sorted(revisions),
        "dropped_zero_step": zero_step,
        "dropped_missing_task": missing_task,
        "task_text_fingerprints": len(fingerprints),
    }, fingerprints


def evaluate_gate(summaries: list[Mapping[str, Any]], minimum_units: int, minimum_families: int) -> dict[str, Any]:
    """Aggregate mixed-unit counts by preregistered benchmark family."""

    family_units: Counter[str] = Counter()
    for summary in summaries:
        family_units[str(summary["family"])] += int(summary["mixed_model_task_units"])
    passing = sorted(family for family, count in family_units.items() if count >= minimum_units)
    return {
        "mixed_model_task_units_by_family": dict(sorted(family_units.items())),
        "minimum_units_per_family": minimum_units,
        "minimum_families": minimum_families,
        "passing_families": passing,
        "passed": len(passing) >= minimum_families,
    }
