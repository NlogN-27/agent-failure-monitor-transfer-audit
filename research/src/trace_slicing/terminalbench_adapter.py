"""Terminal-Bench 2.0 trajectories as provenance-preserving AgentPile/ATIF runs.

Source: ``yoonholee/terminalbench-trajectories`` (Apache-2.0) at a pinned
revision, two parquet shards, one row per trial. ``steps`` is a JSON list of
``{src, msg, tools, obs}``; ``tools`` is null or a list of ``{fn, cmd}``. The
conversion states only what the source states.

Identity
    Run: ``agent | model | trial_name``. Unit: ``agent | model | task_name``.
    ``agent`` and ``model`` are the only configuration columns the source has
    (no harness version, submission id or run date on most rows), so both are
    always part of the unit and spelling variants are never merged.

Duplicates
    Rows sharing ``(agent, model, task_name, trial_name)`` are copies of one
    trial. A group whose rewards differ, or whose parseable step lists differ in
    structure (step count, ``src``, tool names, observation presence), is
    excluded whole and counted, so a conflict is never hidden. Otherwise one
    copy is kept by a fixed rank: has ``trial_id``, has a parseable non-empty
    step list, fewest unresolved references, then file and row. Dropped copies
    are listed in ``dataset.duplicates``.

Scrape forms
    Rows without ``trial_id`` also lack timestamps, and their text fields often
    hold unresolved serialization references (``$3a``) or ``$$``-escaped
    strings. Commands may have lost trailing newlines or be emptied. Values are
    kept exactly as given; every such field is marked in ``source_fields``
    (``*_state``), and the run carries ``dataset.content_fidelity``.

Steps
    One ATIF step per source step, in source order (``source_ref`` = step
    index). ``src`` becomes the ATIF step source and the actor. Each tool entry
    becomes one call, in order, with id ``s<step>c<k>`` (``id_generated``).
    ATIF arguments are ``{"cmd": <cmd>}``; the raw ``cmd`` (string, list or int)
    is in ``arguments_raw``, so ``Run.events()`` returns it unchanged. A missing
    or empty ``fn`` gets the stand-in name ``""`` with ``function_name_raw`` and
    ``fn_state``.

Observations
    A step has one combined ``obs`` for all its calls. The source never says
    which call produced it, so it is stored as one unpaired result
    (``source_call_id`` null, ``binding="unpaired_step_observation"``), never
    copied or bound to a call, including on single-call steps. A null ``obs``
    produces no result.

Exclusions
    Null/unparseable/non-list/empty ``steps``, malformed steps, tools on a
    non-agent step, a non-binary reward, and trajectories without a tool call.
    The source records no infrastructure-failure field; rows whose upstream
    trial lacked a result appear here only as ``steps`` = ``null`` and are
    excluded under that reason. No text heuristic is applied.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentpile import ATIF_VERSION, EXT, MISSING, Run, validate

DATASET = "yoonholee/terminalbench-trajectories"
REVISION = "04e8940f5b6736a7ce8d22224fe2f2af74163ed2"
LICENSE = "Apache-2.0"
FORMAT = "terminalbench2-parquet"
READER = "trace_slicing.terminalbench_adapter"
READER_VERSION = "1"
OUTCOME_FIELD = "reward"

CONFIG_FIELDS = ("agent", "model")
METADATA_COLUMNS = (
    "task_name",
    "agent",
    "model",
    "reward",
    "duration_seconds",
    "input_tokens",
    "output_tokens",
    "cache_tokens",
    "cost_cents",
    "trial_name",
    "trial_id",
    "started_at",
    "ended_at",
)
STEP_KEYS = frozenset({"src", "msg", "tools", "obs"})
STEP_SOURCES = ("system", "user", "agent")
BINDING = "unpaired_step_observation"
REFERENCE = re.compile(r"^\$[0-9a-f]+$")

EXCLUSION_REASONS = (
    "conflicting_duplicate_reward",
    "conflicting_duplicate_trajectory",
    "duplicate_dropped",
    "reward_null",
    "reward_not_binary",
    "steps_column_null",
    "steps_json_null",
    "steps_unparseable",
    "steps_not_list",
    "steps_empty",
    "malformed_step",
    "tools_on_non_agent_step",
    "no_tool_call",
)


class ExcludedRow(Exception):
    """A row the adapter does not accept, with a named reason from ``EXCLUSION_REASONS``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in EXCLUSION_REASONS:
            raise ValueError(f"unknown exclusion reason {reason!r}")
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def trial_key(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return (row["agent"], row["model"], row["task_name"], row["trial_name"])


def run_id(row: Mapping[str, Any]) -> str:
    return f"terminalbench2/{row['agent']}|{row['model']}|{row['trial_name']}"


def unit_id(row: Mapping[str, Any]) -> str:
    return "terminalbench2/" + "|".join(
        [str(row[name]) for name in CONFIG_FIELDS] + [str(row["task_name"])]
    )


def value_state(value: Any) -> str | None:
    """Marks a scrape artifact without changing the value: references and ``$$`` escapes."""

    if isinstance(value, list):
        states = {value_state(item) for item in value} - {None}
        return "contains_" + "_and_".join(sorted(states)) if states else None
    if not isinstance(value, str):
        return None
    if REFERENCE.match(value):
        return "unresolved_reference"
    if value.startswith("$$"):
        return "dollar_escaped"
    return None


def parse_steps(raw: Any) -> list[dict[str, Any]]:
    """The validated step list of a row, or ``ExcludedRow``."""

    if raw is None:
        raise ExcludedRow("steps_column_null")
    try:
        steps = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise ExcludedRow("steps_unparseable", str(exc)) from exc
    if steps is None:
        raise ExcludedRow("steps_json_null")
    if not isinstance(steps, list):
        raise ExcludedRow("steps_not_list", type(steps).__name__)
    if not steps:
        raise ExcludedRow("steps_empty")
    for index, step in enumerate(steps):
        if not isinstance(step, dict) or set(step) != STEP_KEYS:
            raise ExcludedRow("malformed_step", f"step {index} keys")
        if step["src"] not in STEP_SOURCES or not isinstance(step["msg"], str):
            raise ExcludedRow("malformed_step", f"step {index} src/msg")
        if step["obs"] is not None and not isinstance(step["obs"], str):
            raise ExcludedRow("malformed_step", f"step {index} obs")
        tools = step["tools"]
        if tools is None:
            continue
        if not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools):
            raise ExcludedRow("malformed_step", f"step {index} tools")
        if tools and step["src"] != "agent":
            raise ExcludedRow("tools_on_non_agent_step", f"step {index}")
    return steps


def skeleton(steps: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    """Content-free structure used to decide whether duplicate copies agree."""

    return [
        (
            s["src"],
            s["obs"] is None,
            None if s["tools"] is None else tuple(t.get("fn") for t in s["tools"]),
        )
        for s in steps
    ]


def reference_count(steps: list[dict[str, Any]]) -> int:
    count = 0
    for step in steps:
        values = [step["msg"], step["obs"]] + [t.get("cmd") for t in step["tools"] or []]
        count += sum(value_state(v) not in (None, "dollar_escaped") for v in values)
    return count


def _sha(text: Any) -> str:
    data = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _call(step_index: int, k: int, tool: Mapping[str, Any]) -> tuple[dict, dict]:
    cid = f"s{step_index}c{k}"
    cx: dict[str, Any] = {"id_generated": True, "source_ref": [step_index, k]}
    fields: dict[str, Any] = {}
    fn = tool.get("fn")
    if isinstance(fn, str) and fn:
        name = fn
    else:
        name = ""
        cx["function_name_raw"] = fn
        fields["fn_state"] = "absent" if "fn" not in tool else "empty" if fn == "" else "non_string"
    if "cmd" in tool:
        args: dict[str, Any] = {"cmd": tool["cmd"]}
        cx["arguments_raw"] = tool["cmd"]
        state = value_state(tool["cmd"]) or ("empty" if tool["cmd"] == "" else None)
        if state:
            fields["cmd_state"] = state
    else:
        args = {}
        cx["arguments_state"] = "missing"
    extra = {key: value for key, value in tool.items() if key not in ("fn", "cmd")}
    if extra:
        fields["extra_tool_fields"] = extra
    if fields:
        cx["source_fields"] = fields
    return {"tool_call_id": cid, "function_name": name, "arguments": args}, cx


def _step(step_id: int, index: int, step: Mapping[str, Any]) -> dict[str, Any]:
    sx: dict[str, Any] = {"actor": step["src"], "role": step["src"], "source_ref": index}
    fields = {}
    for key in ("msg", "obs"):
        state = value_state(step[key])
        if state:
            fields[f"{key}_state"] = state
    if step["obs"] is None:
        fields["obs_state"] = "null"
    if step["tools"] is None:
        fields["tools_state"] = "null"
    out: dict[str, Any] = {"step_id": step_id, "source": step["src"], "message": step["msg"]}
    if step["tools"]:
        calls, exts = [], {}
        for k, tool in enumerate(step["tools"]):
            call, cx = _call(index, k, tool)
            calls.append(call)
            exts[call["tool_call_id"]] = cx
        out["tool_calls"] = calls
        sx["calls"] = exts
    if step["obs"] is not None:
        out["observation"] = {"results": [{"source_call_id": None, "content": step["obs"]}]}
        sx["result_refs"] = [index]
        sx["result_fields"] = [{"binding": BINDING, "call_count": len(step["tools"] or [])}]
    if fields:
        sx["source_fields"] = fields
    out["extra"] = {EXT: sx}
    return out


def _reward(row: Mapping[str, Any]) -> bool:
    reward = row.get("reward")
    if reward is None:
        raise ExcludedRow("reward_null")
    if isinstance(reward, bool) or not isinstance(reward, int) or reward not in (0, 1):
        raise ExcludedRow("reward_not_binary", repr(reward))
    return reward == 1


def convert_row(
    row: Mapping[str, Any],
    *,
    file: str,
    row_index: int,
    duplicates: list[dict[str, Any]] | None = None,
    revision: str = REVISION,
) -> Run:
    """One accepted row as an ATIF v1.7 run; raises ``ExcludedRow`` otherwise."""

    success = _reward(row)
    steps = parse_steps(row.get("steps"))
    if not any(s["tools"] for s in steps):
        raise ExcludedRow("no_tool_call")
    key = run_id(row)
    atif_steps = [_step(i + 1, i, step) for i, step in enumerate(steps)]
    states: Counter[str] = Counter()
    for step in atif_steps:
        sx = step["extra"][EXT]
        states.update(v for k, v in (sx.get("source_fields") or {}).items() if k != "tools_state")
        for cx in (sx.get("calls") or {}).values():
            states.update((cx.get("source_fields") or {}).values())
    states.pop("null", None)
    calls = sum(len(s["tools"] or []) for s in steps)
    meta = {name: row.get(name) for name in METADATA_COLUMNS}
    target = {"kind": "run", "address": {"trajectory": key}}
    ext = {
        "version": "0",
        "source": {
            "format": FORMAT,
            "dataset": DATASET,
            "revision": revision,
            "config": "default",
            "split": "train",
            "file": file,
            "row": row_index,
            "record_key": key,
            "reader": READER,
            "reader_version": READER_VERSION,
            "lost_fields": [],
        },
        "task": {"id": row["task_name"], "text": None},
        "outcome": {
            "success": success,
            "score": float(row["reward"]),
            "raw": {
                "label_field": OUTCOME_FIELD,
                "mapping": "reward == 1 -> success",
                OUTCOME_FIELD: row["reward"],
            },
        },
        "labels": [
            {
                "name": OUTCOME_FIELD,
                "target": target,
                "value": row["reward"],
                "label_source": "terminal_bench_verifier",
                "source_ref": {"field": OUTCOME_FIELD},
            }
        ],
        "agents": [{"id": "agent", "name": row["agent"], "model": row["model"], "tools": []}],
        "tools": {},
        "dataset": {
            **meta,
            "license": LICENSE,
            "unit_id": unit_id(row),
            "unit": {name: row[name] for name in CONFIG_FIELDS} | {"task_id": row["task_name"]},
            "step_count": len(steps),
            "call_count": calls,
            "steps_sha256": _sha(row["steps"]),
            "duplicates": duplicates or [],
            "content_fidelity": {
                "scrape_form": "with_trial_metadata"
                if row.get("trial_id")
                else "without_trial_metadata",
                "marked_fields": dict(states),
            },
            "conversion": {
                "step_per_source_step": True,
                "call_id_rule": "s<step index>c<tool index>",
                "arguments_rule": '{"cmd": cmd}; raw cmd in arguments_raw',
                "observation_rule": BINDING,
                "dedupe_key": ["agent", "model", "task_name", "trial_name"],
            },
        },
    }
    record = {
        "schema_version": ATIF_VERSION,
        "session_id": key,
        "trajectory_id": key,
        "agent": {"name": row["agent"], "version": "unknown", "model_name": row["model"]},
        "steps": atif_steps,
        "extra": {EXT: ext},
    }
    run = Run(record)
    problems = validate(run)
    if problems:
        raise ValueError(f"{key}: invalid ATIF record: {problems[:3]}")
    return run


@dataclass
class Copy:
    file: str
    row: int
    reward: Any
    trial_id: str
    parsed: bool
    skeleton: str | None
    references: int
    steps_sha256: str | None

    def rank(self) -> tuple[Any, ...]:
        return (not self.trial_id, not self.parsed, self.references, self.file, self.row)

    def describe(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "row": self.row,
            "trial_id": self.trial_id,
            "steps_sha256": self.steps_sha256,
            "unresolved_references": self.references,
        }


@dataclass
class Conversion:
    """Streaming state: named exclusions, duplicate groups and accepted counts."""

    exclusions: Counter[str] = field(default_factory=Counter)
    rows_seen: int = 0
    accepted: int = 0
    duplicate_groups: int = 0
    conflict_groups: Counter[str] = field(default_factory=Counter)


def _relative(path: Path, root: Path | None) -> str:
    return path.relative_to(root).as_posix() if root else f"data/{path.name}"


def iter_rows(
    parquet_paths: Iterable[Path], *, root: Path | None = None, columns: list[str] | None = None
) -> Iterator[tuple[dict[str, Any], str, int]]:
    import pyarrow.parquet as pq

    for path in parquet_paths:
        path = Path(path)
        file, index = _relative(path, root), 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512, columns=columns):
            for row in batch.to_pylist():
                yield row, file, index
                index += 1


def plan_duplicates(
    parquet_paths: list[Path], *, root: Path | None = None, conversion: Conversion
) -> dict[tuple[str, int], Any]:
    """Map ``(file, row)`` of every row in a duplicate group to its decision.

    The value is the list of dropped copies for the kept row, or an exclusion
    reason for every other member.
    """

    groups: dict[tuple, list[tuple[str, int]]] = defaultdict(list)
    for row, file, index in iter_rows(
        parquet_paths, root=root, columns=["agent", "model", "task_name", "trial_name"]
    ):
        groups[trial_key(row)].append((file, index))
    wanted = {loc: key for key, locs in groups.items() if len(locs) > 1 for loc in locs}
    copies: dict[tuple, list[Copy]] = defaultdict(list)
    for row, file, index in iter_rows(parquet_paths, root=root):
        if (file, index) not in wanted:
            continue
        try:
            steps = parse_steps(row["steps"])
            shape, refs, ok = json.dumps(skeleton(steps)), reference_count(steps), True
        except ExcludedRow:
            shape, refs, ok = None, 0, False
        copies[wanted[(file, index)]].append(
            Copy(
                file,
                index,
                row.get("reward"),
                row.get("trial_id") or "",
                ok,
                shape,
                refs,
                None if row["steps"] is None else _sha(row["steps"]),
            )
        )
    plan: dict[tuple[str, int], Any] = {}
    for members in copies.values():
        conversion.duplicate_groups += 1
        shapes = {c.skeleton for c in members if c.parsed}
        if len({repr(c.reward) for c in members}) > 1:
            reason = "conflicting_duplicate_reward"
        elif len(shapes) > 1:
            reason = "conflicting_duplicate_trajectory"
        else:
            reason = None
        if reason:
            conversion.conflict_groups[reason] += 1
            for c in members:
                plan[(c.file, c.row)] = reason
            continue
        ordered = sorted(members, key=Copy.rank)
        plan[(ordered[0].file, ordered[0].row)] = [c.describe() for c in ordered[1:]]
        for c in ordered[1:]:
            plan[(c.file, c.row)] = "duplicate_dropped"
    return plan


def iter_runs(
    parquet_paths: Iterable[Path],
    *,
    root: Path | None = None,
    revision: str = REVISION,
    conversion: Conversion | None = None,
) -> Iterator[tuple[Run, dict[str, Any]]]:
    """Accepted ``(run, source row)`` pairs; exclusions are counted on ``conversion``."""

    paths = [Path(p) for p in parquet_paths]
    state = conversion if conversion is not None else Conversion()
    plan = plan_duplicates(paths, root=root, conversion=state)
    for row, file, index in iter_rows(paths, root=root):
        state.rows_seen += 1
        decision = plan.get((file, index))
        if isinstance(decision, str):
            state.exclusions[decision] += 1
            continue
        try:
            run = convert_row(
                row, file=file, row_index=index, duplicates=decision, revision=revision
            )
        except ExcludedRow as exc:
            state.exclusions[exc.reason] += 1
            continue
        state.accepted += 1
        yield run, row


def compare_to_source(run: Run, row: Mapping[str, Any]) -> list[str]:
    """Critical order, role, call, observation, outcome and identity mismatches against the row.

    Uses ``Run.events()`` and the raw JSON, independent of the construction code.
    """

    problems: list[str] = []
    source = json.loads(row["steps"])
    expected: list[tuple[Any, ...]] = []
    for j, step in enumerate(source):
        expected.append(("message", j, step["src"], step["msg"]))
        for tool in step["tools"] or []:
            fn = tool.get("fn")
            name = fn if isinstance(fn, str) and fn else ""
            cmd = tool["cmd"] if "cmd" in tool else MISSING
            expected.append(("call", None, step["src"], name, cmd))
        if step["obs"] is not None:
            expected.append(("result", j, "tool", step["obs"], None))
    got: list[tuple[Any, ...]] = []
    for e in run.events():
        if e.kind == "message":
            got.append(("message", e.source_ref, e.role, e.content))
            if e.actor != e.role:
                problems.append(f"role: step {e.source_ref} actor {e.actor} != {e.role}")
        elif e.kind == "call":
            got.append(("call", None, e.role, e.name, e.content))
            if e.source_ref[0] != got_step(got):
                problems.append(f"order: call {e.call_id} on the wrong step")
        else:
            got.append(("result", e.source_ref, e.role, e.content, e.call_id))
    if got != expected:
        problems.append("order/content: events differ from the source step sequence")
    if run.outcome.get("success") is not (row["reward"] == 1):
        problems.append("outcome: success differs from reward")
    if run.task.get("id") != row["task_name"] or run.dataset.get("unit_id") != unit_id(row):
        problems.append("unit: task or unit id differs from source")
    if run.id != run_id(row):
        problems.append("run id differs from source")
    return problems


def got_step(events: list[tuple[Any, ...]]) -> int | None:
    """Source step index of the latest message event in ``events``."""

    for item in reversed(events):
        if item[0] == "message":
            return item[1]
    return None


def audit_conversion(
    parquet_paths: Iterable[Path],
    *,
    root: Path | None = None,
    revision: str = REVISION,
    compare: bool = False,
) -> dict[str, Any]:
    """Adapter-gate counts for Terminal-Bench 2."""

    conversion = Conversion()
    ids: Counter[str] = Counter()
    units: dict[str, list[bool]] = defaultdict(list)
    outcomes: Counter[str] = Counter()
    forms: Counter[str] = Counter()
    marked: Counter[str] = Counter()
    configs: set[tuple[str, str]] = set()
    tasks: set[str] = set()
    calls = results = multi_call_steps = 0
    mismatched = 0
    for run, row in iter_runs(parquet_paths, root=root, revision=revision, conversion=conversion):
        ids[run.id] += 1
        units[run.dataset["unit_id"]].append(run.outcome["success"])
        outcomes["success" if run.outcome["success"] else "failure"] += 1
        fidelity = run.dataset["content_fidelity"]
        forms[fidelity["scrape_form"]] += 1
        marked.update(fidelity["marked_fields"])
        configs.add((row["agent"], row["model"]))
        tasks.add(row["task_name"])
        calls += run.dataset["call_count"]
        for step in run.steps:
            results += len((step.get("observation") or {}).get("results") or [])
            multi_call_steps += len(step.get("tool_calls") or []) > 1
        if compare and compare_to_source(run, row):
            mismatched += 1
    mixed = sum(any(v) and not all(v) for v in units.values())
    return {
        "dataset": "terminalbench2",
        "repository": DATASET,
        "revision": revision,
        "license": LICENSE,
        "rows_seen": conversion.rows_seen,
        "runs_emitted": conversion.accepted,
        "duplicate_run_ids": sum(count > 1 for count in ids.values()),
        "duplicate_groups": conversion.duplicate_groups,
        "conflicting_duplicate_groups": dict(conversion.conflict_groups),
        "exclusions": dict(conversion.exclusions),
        "outcomes": dict(outcomes),
        "configurations": len(configs),
        "agents": len({a for a, _ in configs}),
        "models": len({m for _, m in configs}),
        "tasks": len(tasks),
        "model_task_units": len(units),
        "mixed_model_task_units": mixed,
        "unit_run_counts": dict(Counter(len(v) for v in units.values())),
        "scrape_forms": dict(forms),
        "marked_fields": dict(marked),
        "calls": calls,
        "unpaired_step_observations": results,
        "multi_call_steps": multi_call_steps,
        "infrastructure_failure_rule": "not identifiable in source; no heuristic applied",
        "source_mismatch_runs": mismatched if compare else None,
    }
