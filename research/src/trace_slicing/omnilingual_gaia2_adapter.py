"""English Omnilingual-GAIA2 rows as provenance-preserving AgentPile/ATIF runs.

Source: ``facebook/omnilingual-gaia2-results`` at a pinned revision, one parquet
shard per ``(submission, lang)``. A row is one graded rollout; its ``events``
column is a JSON list of ``{app, fn, args, ret, write, turn, is_agent}`` records
in recorded order. The conversion states only what the source states:

Order
    One ATIF step per source event, in source order. ``source_ref`` and
    ``result_refs`` hold the integer event index, so ``Run.events()`` reproduces
    the source order exactly.

Actors (``step.extra.agentpile.role`` / ``actor``), decided per event
    1. ``AgentUserInterface.send_message_to_agent`` with ``is_agent=false`` is a
       user-channel message: an ATIF ``user`` step whose message is
       ``args.content``. Later turns also deliver environment notifications on
       this channel; the text is kept as given and not reclassified.
    2. ``is_agent=true`` is an agent action (``actor="agent"``).
    3. ``is_agent=false`` with ``write=true`` is an environment-originated write
       (``actor="environment"``; e.g. ``create_and_add_message``).
       ``Shopping.cancel_order`` occurs with both flags, so the flag, not the
       function name, decides.
    4. ``is_agent=false`` with ``write=false`` is ``role="unattributed"`` with a
       null actor. In the pinned data ``is_agent`` is never true for a read, so
       the source does not say whether the agent or the environment issued a
       read. This reader does not guess.

    Every non-user event is a function invocation. ATIF allows tool calls on
    agent steps only, so those events sit on ATIF ``agent`` steps (the
    AgentPile tau2 convention for non-agent tool callers). Use ``role``/``actor``,
    never the ATIF step ``source``, to count agent versus environment events.

Calls and results
    The source has no call ids. Each event record holds the arguments and the
    return value of one invocation, so the result is bound to the call of the
    same event (``paired_by="same_source_event"``). No binding crosses events.
    The call id is generated as ``ev<index>`` (``id_generated=true``). The
    function name is ``<app>__<fn>``, the form the GAIA2 judge uses; ``app`` and
    ``fn`` are also kept separately with ``write``, ``turn`` and ``is_agent``.

Not converted into steps
    ``reasoning`` (its ``seq`` numbering does not align with event indices),
    ``agent_response`` (not positioned in the event list) and ``judgments``
    (grader output). Their SHA-256, length and presence are recorded under
    ``dataset.source_columns`` so the run points back to them without carrying
    them as trajectory content. ``failure_reason`` and the judge identity sit in
    ``outcome.raw``, apart from the trajectory.

Truncation
    The ``events`` blob is capped at 150 entries; a row with
    ``len(events) < n_events`` is accepted, flagged ``events_truncated=true`` and
    labelled, never padded.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentpile import ATIF_VERSION, EXT, Run, validate

DATASET = "facebook/omnilingual-gaia2-results"
REVISION = "a40f8b318cc2267b8916c8cdc7d2b4f778e4e382"
ENGLISH = "eng_Latn"
FORMAT = "omnilingual-gaia2-parquet"
READER = "trace_slicing.omnilingual_gaia2_adapter"
READER_VERSION = "1"
LABEL_SOURCE = "omnilingual_gaia2"
OUTCOME_FIELD = "success"
PAIRING_RULE = "same_source_event"
CALL_ID_RULE = "ev<event index>"

EVENT_KEYS = frozenset({"app", "fn", "args", "ret", "write", "turn", "is_agent"})
USER_CHANNEL = ("AgentUserInterface", "send_message_to_agent")
TEXT_COLUMNS = ("reasoning", "agent_response", "judgments")
METADATA_COLUMNS = (
    "submission",
    "scenario_id",
    "capability",
    "lang",
    "run",
    "harness",
    "model",
    "judge_model",
    "judge_prompt_version",
    "num_oracle_events",
    "n_turns",
    "n_events",
    "num_agent_events",
    "started_at",
    "pass_at",
    "trace_published",
)
UNIT_FIELDS = ("submission", "harness", "model", "lang", "judge_model", "judge_prompt_version")

EXCLUSION_REASONS = (
    "non_english",
    "trace_not_published",
    "outcome_null",
    "events_null",
    "events_unparseable",
    "events_not_list",
    "events_empty",
    "malformed_event",
    "conflicting_actor_evidence",
    "duplicate_run_id",
)


class ExcludedRow(Exception):
    """A row the adapter does not accept, with a named reason from ``EXCLUSION_REASONS``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in EXCLUSION_REASONS:
            raise ValueError(f"unknown exclusion reason {reason!r}")
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


def run_id(row: Mapping[str, Any]) -> str:
    return (
        f"omnilingual_gaia2/{row['lang']}/{row['submission']}/{row['scenario_id']}/run{row['run']}"
    )


def unit_id(row: Mapping[str, Any]) -> str:
    """Repeated-run unit: exact task plus every recorded configuration field."""

    parts = [str(row.get(name)) for name in UNIT_FIELDS] + [str(row["scenario_id"])]
    return "omnilingual_gaia2/" + "|".join(parts)


def classify_event(event: Mapping[str, Any]) -> tuple[str, str | None]:
    """(role, actor) of one source event under the documented attribution rules."""

    is_user_channel = (event["app"], event["fn"]) == USER_CHANNEL
    if is_user_channel:
        if event["is_agent"]:
            raise ExcludedRow("conflicting_actor_evidence", "user channel marked is_agent=true")
        return "user", "user"
    if event["is_agent"]:
        return "agent", "agent"
    if event["write"]:
        return "environment", "environment"
    return "unattributed", None


def _check_event(index: int, event: Any) -> None:
    if not isinstance(event, dict) or set(event) != EVENT_KEYS:
        keys = sorted(event) if isinstance(event, dict) else type(event).__name__
        raise ExcludedRow("malformed_event", f"event {index} has keys {keys}")
    checks = (
        isinstance(event["app"], str) and bool(event["app"]),
        isinstance(event["fn"], str) and bool(event["fn"]),
        isinstance(event["args"], dict),
        isinstance(event["write"], bool),
        isinstance(event["is_agent"], bool),
        isinstance(event["turn"], int) and not isinstance(event["turn"], bool),
    )
    if not all(checks):
        raise ExcludedRow("malformed_event", f"event {index} has an unexpected field type")
    if (event["app"], event["fn"]) == USER_CHANNEL:
        if set(event["args"]) != {"content"} or not isinstance(event["args"]["content"], str):
            raise ExcludedRow("malformed_event", f"event {index} user message is not args.content")


def _digest(value: Any) -> dict[str, Any]:
    if value is None:
        return {"present": False}
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return {
        "present": True,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "chars": len(text),
    }


def _result_content(ret: Any) -> tuple[str, dict[str, Any]]:
    """ATIF result content plus the fields that restore a non-string source value."""

    if isinstance(ret, str):
        return ret, {}
    if ret is None:
        return "", {"content_state": "null"}
    return json.dumps(ret, ensure_ascii=False), {"content_raw": ret}


def _user_step(step_id: int, index: int, event: Mapping[str, Any]) -> dict[str, Any]:
    source_fields = {k: event[k] for k in ("app", "fn", "ret", "write", "turn", "is_agent")}
    sx = {"actor": "user", "role": "user", "source_ref": index, "source_fields": source_fields}
    return {
        "step_id": step_id,
        "source": "user",
        "message": event["args"]["content"],
        "extra": {EXT: sx},
    }


def _call_step(
    step_id: int, index: int, event: Mapping[str, Any], role: str, actor: str | None
) -> dict[str, Any]:
    cid = f"ev{index}"
    content, fields = _result_content(event["ret"])
    fields = {"name": f"{event['app']}__{event['fn']}", "paired_by": PAIRING_RULE, **fields}
    sx: dict[str, Any] = {
        "role": role,
        "actor": actor,
        "message_state": "missing",
        "source_ref": index,
        "calls": {
            cid: {
                "id_generated": True,
                "source_ref": index,
                "source_fields": {k: event[k] for k in ("app", "fn", "write", "turn", "is_agent")},
            }
        },
        "result_refs": [index],
        "result_fields": [fields],
    }
    return {
        "step_id": step_id,
        "source": "agent",
        "message": "",
        "tool_calls": [
            {
                "tool_call_id": cid,
                "function_name": f"{event['app']}__{event['fn']}",
                "arguments": event["args"],
            }
        ],
        "observation": {"results": [{"source_call_id": cid, "content": content}]},
        "extra": {EXT: sx},
    }


def parse_events(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The row's events after the acceptance checks, or ``ExcludedRow``."""

    if row.get("lang") != ENGLISH:
        raise ExcludedRow("non_english", str(row.get("lang")))
    if row.get("trace_published") is not True:
        raise ExcludedRow("trace_not_published")
    if not isinstance(row.get("success"), bool):
        raise ExcludedRow("outcome_null")
    raw = row.get("events")
    if raw is None:
        raise ExcludedRow("events_null")
    try:
        events = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError as exc:
        raise ExcludedRow("events_unparseable", str(exc)) from exc
    if not isinstance(events, list):
        raise ExcludedRow("events_not_list", type(events).__name__)
    if not events:
        raise ExcludedRow("events_empty")
    for index, event in enumerate(events):
        _check_event(index, event)
        classify_event(event)
    return events


def convert_row(
    row: Mapping[str, Any], *, file: str, row_index: int, revision: str = REVISION
) -> Run:
    """One accepted source row as an ATIF v1.7 run; raises ``ExcludedRow`` otherwise."""

    events = parse_events(row)
    key = run_id(row)
    steps = []
    roles: Counter[str] = Counter()
    for index, event in enumerate(events):
        role, actor = classify_event(event)
        roles[role] += 1
        step_id = len(steps) + 1
        if role == "user":
            steps.append(_user_step(step_id, index, event))
        else:
            steps.append(_call_step(step_id, index, event, role, actor))

    n_events = row.get("n_events")
    truncated = isinstance(n_events, int) and len(events) < n_events
    success = row["success"]
    meta = {name: row.get(name) for name in METADATA_COLUMNS}
    unit = {name: row.get(name) for name in UNIT_FIELDS} | {"task_id": row["scenario_id"]}
    labels = [
        {
            "name": OUTCOME_FIELD,
            "target": {"kind": "run", "address": {"trajectory": key}},
            "value": success,
            "label_source": f"{LABEL_SOURCE}_judge",
            "source_ref": {
                "field": OUTCOME_FIELD,
                "judge_model": row.get("judge_model"),
                "judge_prompt_version": row.get("judge_prompt_version"),
            },
        },
        {
            "name": "events_truncated",
            "target": {"kind": "run", "address": {"trajectory": key}},
            "value": truncated,
            "label_source": READER,
            "source_ref": {
                "fields": ["events", "n_events"],
                "events_len": len(events),
                "n_events": n_events,
            },
        },
    ]
    ext = {
        "version": "0",
        "source": {
            "format": FORMAT,
            "dataset": DATASET,
            "revision": revision,
            "config": f"{row['submission']}/{row['lang']}",
            "split": "train",
            "file": file,
            "row": row_index,
            "record_key": key,
            "reader": READER,
            "reader_version": READER_VERSION,
            "lost_fields": list(TEXT_COLUMNS),
        },
        "task": {"id": str(row["scenario_id"]), "text": None},
        "outcome": {
            "success": success,
            "score": None,
            "raw": {
                "label_field": OUTCOME_FIELD,
                "mapping": "source success bool -> outcome.success",
                OUTCOME_FIELD: success,
                "failure_reason": row.get("failure_reason"),
                "judge_model": row.get("judge_model"),
                "judge_prompt_version": row.get("judge_prompt_version"),
            },
        },
        "labels": labels,
        "agents": [
            {"id": "agent", "name": row.get("harness"), "model": row.get("model"), "tools": []}
        ],
        "tools": {},
        "dataset": {
            **meta,
            "unit_id": unit_id(row),
            "unit": unit,
            "event_count": len(events),
            "events_truncated": truncated,
            "role_counts": dict(roles),
            "conversion": {
                "step_per_event": True,
                "pairing_rule": PAIRING_RULE,
                "call_id_rule": CALL_ID_RULE,
                "function_name_rule": "<app>__<fn>",
                "actor_rules": [
                    "AgentUserInterface.send_message_to_agent & !is_agent -> user",
                    "is_agent -> agent",
                    "!is_agent & write -> environment",
                    "!is_agent & !write -> unattributed (null actor)",
                ],
                "atif_source_note": "non-user events are ATIF agent steps because ATIF "
                "allows tool calls only there; use role/actor",
            },
            "source_columns": {name: _digest(row.get(name)) for name in TEXT_COLUMNS},
        },
    }
    record = {
        "schema_version": ATIF_VERSION,
        "session_id": key,
        "trajectory_id": key,
        "agent": {
            "name": str(row.get("harness") or "unknown"),
            "version": "unknown",
            "model_name": str(row.get("model") or "unknown"),
        },
        "steps": steps,
        "extra": {EXT: ext},
    }
    run = Run(record)
    problems = validate(run)
    if problems:
        raise ValueError(f"{key}: invalid ATIF record: {problems[:3]}")
    return run


@dataclass
class Conversion:
    """Streaming outcome of reading parquet shards: accepted runs and named exclusions."""

    exclusions: Counter[str] = field(default_factory=Counter)
    accepted: int = 0
    rows_seen: int = 0


def iter_rows(
    parquet_paths: Iterable[Path], *, root: Path | None = None
) -> Iterator[tuple[dict[str, Any], str, int]]:
    """(row, relative file, row index within the file) for every row of the shards."""

    import pyarrow.parquet as pq

    for path in parquet_paths:
        path = Path(path)
        relative = path.relative_to(root).as_posix() if root else f"data/{path.name}"
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                stem = f"{row['submission']}__{row['lang']}"
                if path.stem != stem:
                    raise ValueError(f"{path.name}: row {index} belongs to {stem}")
                yield row, relative, index
                index += 1


def iter_runs(
    parquet_paths: Iterable[Path],
    *,
    root: Path | None = None,
    revision: str = REVISION,
    conversion: Conversion | None = None,
) -> Iterator[tuple[Run, dict[str, Any]]]:
    """Accepted ``(run, source row)`` pairs; exclusions are counted on ``conversion``."""

    state = conversion if conversion is not None else Conversion()
    seen: set[str] = set()
    for row, file, index in iter_rows(parquet_paths, root=root):
        state.rows_seen += 1
        try:
            run = convert_row(row, file=file, row_index=index, revision=revision)
            if run.id in seen:
                raise ExcludedRow("duplicate_run_id", run.id)
        except ExcludedRow as exc:
            state.exclusions[exc.reason] += 1
            continue
        seen.add(run.id)
        state.accepted += 1
        yield run, row


def compare_to_source(run: Run, row: Mapping[str, Any]) -> list[str]:
    """Critical role, order, call-result, outcome and unit mismatches of a run against its row.

    Derived from ``Run.events()`` and the raw JSON independently of the
    construction code paths, so it can serve as the deterministic fidelity check.
    """

    problems: list[str] = []
    source = json.loads(row["events"]) if isinstance(row["events"], str) else row["events"]
    events = list(run.events())
    expected_kinds: list[tuple[str, int]] = []
    for index, event in enumerate(source):
        if (event["app"], event["fn"]) == USER_CHANNEL:
            expected_kinds.append(("message", index))
        else:
            expected_kinds.extend([("call", index), ("result", index)])
    got_kinds = [(e.kind, e.source_ref) for e in events]
    if got_kinds != expected_kinds:
        problems.append("order: event kinds/source refs differ from source order")
        return problems
    steps = {s["step_id"]: s for s in run.steps}
    calls: dict[str, int] = {}
    for event in events:
        src = source[event.source_ref]
        sx = steps[event.address["step"]]["extra"][EXT]
        if event.kind == "message":
            if event.role != "user" or event.actor != "user":
                problems.append(f"role: event {event.source_ref} user message mislabelled")
            if event.content != src["args"]["content"]:
                problems.append(f"content: event {event.source_ref} user text differs")
            continue
        if event.kind == "call":
            calls[event.call_id] = event.source_ref
            if event.name != f"{src['app']}__{src['fn']}" or event.content != src["args"]:
                problems.append(f"call: event {event.source_ref} name/arguments differ")
            want = "agent" if src["is_agent"] else "environment" if src["write"] else "unattributed"
            if sx.get("role") != want or event.actor != (None if want == "unattributed" else want):
                problems.append(f"role: event {event.source_ref} is {sx.get('role')}, want {want}")
            fields = sx["calls"][event.call_id]["source_fields"]
            if any(fields[k] != src[k] for k in ("app", "fn", "write", "turn", "is_agent")):
                problems.append(f"fields: event {event.source_ref} source fields differ")
            continue
        if calls.get(event.call_id) != event.source_ref:
            problems.append(f"call-result: result {event.source_ref} bound to another event")
        if event.content != src["ret"]:
            problems.append(f"result: event {event.source_ref} return value differs")
    if run.outcome.get("success") is not row["success"]:
        problems.append("outcome: success differs from source")
    if run.task.get("id") != row["scenario_id"] or run.dataset.get("unit_id") != unit_id(row):
        problems.append("unit: task or unit id differs from source")
    if run.id != run_id(row):
        problems.append("run id differs from source")
    return problems


def audit_conversion(
    parquet_paths: Iterable[Path],
    *,
    root: Path | None = None,
    revision: str = REVISION,
    compare: bool = False,
) -> dict[str, Any]:
    """Gate B counts for the adapter, comparable with ``audit_omnilingual``."""

    conversion = Conversion()
    ids: Counter[str] = Counter()
    units: dict[str, list[bool]] = defaultdict(list)
    outcomes: Counter[str] = Counter()
    roles: Counter[str] = Counter()
    submissions: Counter[str] = Counter()
    truncated = mismatched = 0
    for run, row in iter_runs(parquet_paths, root=root, revision=revision, conversion=conversion):
        ids[run.id] += 1
        units[run.dataset["unit_id"]].append(run.outcome["success"])
        outcomes["success" if run.outcome["success"] else "failure"] += 1
        roles.update(run.dataset["role_counts"])
        submissions[row["submission"]] += 1
        truncated += bool(run.dataset["events_truncated"])
        if compare and compare_to_source(run, row):
            mismatched += 1
    return {
        "dataset": "omnilingual_gaia2",
        "revision": revision,
        "rows_seen": conversion.rows_seen,
        "runs_emitted": conversion.accepted,
        "duplicate_run_ids": sum(count > 1 for count in ids.values()),
        "exclusions": dict(conversion.exclusions),
        "outcomes": dict(outcomes),
        "model_task_units": len(units),
        "mixed_model_task_units": sum(any(v) and not all(v) for v in units.values()),
        "unit_run_counts": dict(Counter(len(v) for v in units.values())),
        "submissions": dict(submissions),
        "events_truncated_runs": truncated,
        "event_roles": dict(roles),
        "source_mismatch_runs": mismatched if compare else None,
    }
