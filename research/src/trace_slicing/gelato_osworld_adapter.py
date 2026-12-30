"""Gelato OSWorld computer-use trajectories as provenance-preserving AgentPile/ATIF runs.

Source: ``mlfoundations/gelato-osworld-agent-trajectories`` (MIT) at a pinned
revision. Layout ``<agent>/run_<N>/<domain>/<task UUID>/{result.txt,traj.jsonl}``.
The conversion states only what the source states.

Identity
    Unit: exact ``agent | domain | task UUID``. Run: unit plus ``run_<N>``. The
    agent directory name is the only configuration evidence; no model or planner
    name is recorded, so ``model`` is null rather than guessed.

Outcome
    ``result.txt`` must parse as one finite number. ``success`` is ``score == 1.0``
    exactly; the raw text and the float are kept. Partial scores are failures.

Trajectory
    ``traj.jsonl`` holds one non-empty line, a JSON list, read in order. Two
    item forms occur:

    * call item ``{call_id, name, arguments, reasoning, command, tool_output}``:
      one ATIF agent step with one call and its result. Call and result come
      from the same item, which names the call id, so the result is bound to it
      (``paired_by="same_source_item"``). ``reasoning`` goes to
      ``reasoning_content`` (absent for null, marked ``reasoning_state``);
      ``command`` (the executed pyautogui code) stays in the call's
      ``source_fields``. The source ``call_id`` is the ATIF id; a missing,
      non-string, empty or repeated id is replaced by ``item<index>`` with
      ``id_generated``, ``source_id`` and its occurrence number.
    * status item ``{type: <string>}`` (``TERMINATE``, ``INFEASIBLE``): an agent
      step with no message (``message_state="missing"``) and no call, carrying
      ``status`` in ``source_fields``. No tool call is invented for it.

    Missing call fields get ATIF stand-ins marked in the extension: name ``""``
    with ``function_name_raw``; ``{}`` arguments with ``arguments_state``;
    missing ``tool_output`` gives no result and ``tool_output_state="missing"``.
    Unknown item keys are kept in ``source_fields``. A non-object item, or an
    item that mixes ``type`` with call fields, is a named exclusion.

Error marking
    A result whose ``tool_output`` starts with ``Error:`` carries
    ``error={"rule": "tool_output_prefix"}``. Text, reasoning and commands are
    content for provenance only, never primary features.

Step counter
    Harness outputs often state ``current step is K out of M``. Gaps in that
    counter mean harness steps that the list does not record; they are counted
    in ``dataset.step_counter`` and never filled in.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentpile import ATIF_VERSION, EXT, MISSING, Run, validate

DATASET = "mlfoundations/gelato-osworld-agent-trajectories"
REVISION = "b9495a8eca361b16d564e62cc0041ed3aecef618"
LICENSE = "MIT"
FORMAT = "gelato-osworld-dir"
READER = "trace_slicing.gelato_osworld_adapter"
READER_VERSION = "1"
OUTCOME_FIELD = "result.txt"
PAIRING_RULE = "same_source_item"

CALL_KEYS = ("call_id", "name", "arguments", "reasoning", "command", "tool_output")
RUN_DIR = re.compile(r"^run_(\d+)$")
STEP_COUNTER = re.compile(r"current step is (\d+) out of (\d+)")

EXCLUSION_REASONS = (
    "bad_path",
    "result_missing",
    "result_unparseable",
    "result_not_finite",
    "traj_missing",
    "traj_empty",
    "traj_multiline",
    "traj_unparseable",
    "traj_not_list",
    "traj_empty_list",
    "item_not_object",
    "item_mixed_form",
)


class ExcludedRun(Exception):
    """A run the adapter does not accept, with a named reason from ``EXCLUSION_REASONS``."""

    def __init__(self, reason: str, detail: str = "") -> None:
        if reason not in EXCLUSION_REASONS:
            raise ValueError(f"unknown exclusion reason {reason!r}")
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Location:
    agent: str
    run: int
    domain: str
    task: str

    @property
    def relative(self) -> str:
        return f"{self.agent}/run_{self.run}/{self.domain}/{self.task}"


def locate(task_dir: Path, root: Path) -> Location:
    parts = task_dir.relative_to(root).parts
    if len(parts) != 4 or not RUN_DIR.match(parts[1]):
        raise ExcludedRun("bad_path", "/".join(parts))
    return Location(parts[0], int(RUN_DIR.match(parts[1]).group(1)), parts[2], parts[3])


def unit_id(loc: Location) -> str:
    return f"gelato_osworld/{loc.agent}|{loc.domain}|{loc.task}"


def run_id(loc: Location) -> str:
    return f"{unit_id(loc)}|run_{loc.run}"


def parse_score(text: str | None) -> float:
    if text is None:
        raise ExcludedRun("result_missing")
    try:
        score = float(text.strip())
    except ValueError as exc:
        raise ExcludedRun("result_unparseable", repr(text[:40])) from exc
    if not math.isfinite(score):
        raise ExcludedRun("result_not_finite", repr(text[:40]))
    return score


def parse_items(text: str | None) -> list[Any]:
    if text is None:
        raise ExcludedRun("traj_missing")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ExcludedRun("traj_empty")
    if len(lines) > 1:
        raise ExcludedRun("traj_multiline", str(len(lines)))
    try:
        items = json.loads(lines[0])
    except ValueError as exc:
        raise ExcludedRun("traj_unparseable", str(exc)) from exc
    if not isinstance(items, list):
        raise ExcludedRun("traj_not_list", type(items).__name__)
    if not items:
        raise ExcludedRun("traj_empty_list")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ExcludedRun("item_not_object", f"item {index}")
        if "type" in item and any(key in item for key in CALL_KEYS):
            raise ExcludedRun("item_mixed_form", f"item {index}")
    return items


def item_form(item: Mapping[str, Any]) -> str:
    return "status" if "type" in item else "call"


def assign_call_ids(items: list[dict[str, Any]]) -> list[str | None]:
    """ATIF id per item (None for status items): the source id unless unusable or repeated."""

    seen: Counter[str] = Counter()
    ids: list[str | None] = []
    for index, item in enumerate(items):
        if item_form(item) == "status":
            ids.append(None)
            continue
        source = item.get("call_id")
        usable = isinstance(source, str) and source != ""
        if usable:
            seen[source] += 1
        ids.append(source if usable and seen[source] == 1 else f"item{index}")
    return ids


def _status_step(step_id: int, index: int, item: Mapping[str, Any]) -> dict[str, Any]:
    fields: dict[str, Any] = {"status": item["type"]}
    extra = {k: v for k, v in item.items() if k != "type"}
    if extra:
        fields["extra_item_fields"] = extra
    sx = {
        "actor": "agent",
        "role": "status",
        "message_state": "missing",
        "source_ref": index,
        "source_fields": fields,
    }
    return {"step_id": step_id, "source": "agent", "message": "", "extra": {EXT: sx}}


def _call_step(
    step_id: int, index: int, item: Mapping[str, Any], cid: str, occurrence: int
) -> dict[str, Any]:
    cx: dict[str, Any] = {"source_ref": index}
    fields: dict[str, Any] = {}
    source_id = item.get("call_id", MISSING)
    if cid != source_id:
        cx["id_generated"] = True
        fields["call_id_state"] = (
            "absent"
            if source_id is MISSING
            else "repeated"
            if isinstance(source_id, str) and source_id
            else "unusable"
        )
        if source_id is not MISSING:
            cx["source_id"] = source_id
            fields["call_id_occurrence"] = occurrence
    name = item.get("name", MISSING)
    if not isinstance(name, str) or not name:
        cx["function_name_raw"] = None if name is MISSING else name
        fields["name_state"] = "absent" if name is MISSING else "empty_or_non_string"
        name = ""
    if "arguments" not in item:
        args: Any = {}
        cx["arguments_state"] = "missing"
    elif isinstance(item["arguments"], dict):
        args = item["arguments"]
    else:
        args = {}
        cx["arguments_raw"] = item["arguments"]
        if item["arguments"] is not None:
            cx["arguments_state"] = "unparsed"
    fields["command"] = item.get("command")
    if "command" not in item:
        fields["command_state"] = "absent"
    extra = {k: v for k, v in item.items() if k not in CALL_KEYS}
    if extra:
        fields["extra_item_fields"] = extra
    cx["source_fields"] = fields

    sx: dict[str, Any] = {
        "actor": "agent",
        "role": "agent",
        "message_state": "missing",
        "source_ref": index,
        "calls": {cid: cx},
    }
    step: dict[str, Any] = {
        "step_id": step_id,
        "source": "agent",
        "message": "",
        "tool_calls": [{"tool_call_id": cid, "function_name": name, "arguments": args}],
    }
    reasoning = item.get("reasoning", MISSING)
    if isinstance(reasoning, str):
        step["reasoning_content"] = reasoning
    else:
        sx["source_fields"] = {
            "reasoning_state": "absent"
            if reasoning is MISSING
            else "null"
            if reasoning is None
            else "non_string",
        }
        if reasoning is not MISSING and reasoning is not None:
            sx["source_fields"]["reasoning_raw"] = reasoning
    if "tool_output" in item:
        output = item["tool_output"]
        rf: dict[str, Any] = {"paired_by": PAIRING_RULE}
        if output is None:
            content, rf["content_state"] = "", "null"
        elif isinstance(output, str):
            content = output
            if output.startswith("Error:"):
                cx["error"] = {"rule": "tool_output_prefix", "prefix": "Error:"}
        else:
            content, rf["content_raw"] = json.dumps(output, ensure_ascii=False), output
        step["observation"] = {"results": [{"source_call_id": cid, "content": content}]}
        sx["result_refs"] = [index]
        sx["result_fields"] = [rf]
    else:
        sx.setdefault("source_fields", {})["tool_output_state"] = "absent"
    step["extra"] = {EXT: sx}
    return step


def step_counter(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Harness step numbers stated in outputs; a gap means unrecorded harness steps."""

    numbers = []
    for item in items:
        output = item.get("tool_output")
        match = STEP_COUNTER.search(output) if isinstance(output, str) else None
        numbers.append(int(match.group(1)) if match else None)
    calls = [i for i, item in enumerate(items) if item_form(item) == "call"]
    known = [(k, numbers[i]) for k, i in enumerate(calls) if numbers[i] is not None]
    gaps = sum(1 for (k, a), (m, b) in zip(known, known[1:]) if b - a != m - k)
    unrecorded = sum(max(0, (b - a) - (m - k)) for (k, a), (m, b) in zip(known, known[1:]))
    if known and known[0][1] != known[0][0] + 1:
        gaps += 1
        unrecorded += max(0, known[0][1] - known[0][0] - 1)
    return {
        "stated": len(known),
        "unstated": len(calls) - len(known),
        "gaps": gaps,
        "unrecorded_steps_at_least": unrecorded,
    }


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def convert_run(
    loc: Location,
    result_text: str | None,
    traj_text: str | None,
    *,
    revision: str = REVISION,
) -> Run:
    """One accepted run as an ATIF v1.7 record; raises ``ExcludedRun`` otherwise."""

    score = parse_score(result_text)
    items = parse_items(traj_text)
    ids = assign_call_ids(items)
    occurrences: Counter[Any] = Counter()
    steps = []
    for index, item in enumerate(items):
        step_id = len(steps) + 1
        if ids[index] is None:
            steps.append(_status_step(step_id, index, item))
            continue
        source_id = item.get("call_id", MISSING)
        if isinstance(source_id, (str, int, float, bool)) or source_id is None:
            occurrences[source_id] += 1
        steps.append(_call_step(step_id, index, item, ids[index], occurrences[source_id]))

    key = run_id(loc)
    success = score == 1.0
    forms = Counter(item_form(item) for item in items)
    statuses = [item["type"] for item in items if item_form(item) == "status"]
    errors = sum(
        1
        for item in items
        if isinstance(item.get("tool_output"), str) and item["tool_output"].startswith("Error:")
    )
    generated = sum(
        bool(c.get("id_generated"))
        for s in steps
        for c in (s["extra"][EXT].get("calls") or {}).values()
    )
    target = {"kind": "run", "address": {"trajectory": key}}
    ext = {
        "version": "0",
        "source": {
            "format": FORMAT,
            "dataset": DATASET,
            "revision": revision,
            "config": loc.agent,
            "split": None,
            "file": f"{loc.relative}/traj.jsonl",
            "record_key": key,
            "reader": READER,
            "reader_version": READER_VERSION,
            "lost_fields": ["screenshots (not in the source subset)"],
        },
        "task": {"id": loc.task, "text": None},
        "outcome": {
            "success": success,
            "score": score,
            "raw": {
                "label_field": OUTCOME_FIELD,
                "mapping": "float(result.txt) == 1.0 -> success",
                "text": result_text,
            },
        },
        "labels": [
            {
                "name": "score",
                "target": target,
                "value": score,
                "label_source": "osworld_evaluator",
                "source_ref": {"file": f"{loc.relative}/result.txt"},
            },
            {
                "name": "termination",
                "target": target,
                "value": statuses[-1] if statuses else None,
                "label_source": "gelato_osworld_trajectory",
                "source_ref": {"item_form": "status"},
            },
        ],
        "agents": [{"id": "agent", "name": loc.agent, "model": None, "tools": []}],
        "tools": {},
        "dataset": {
            "license": LICENSE,
            "agent": loc.agent,
            "run": loc.run,
            "domain": loc.domain,
            "task_uuid": loc.task,
            "unit_id": unit_id(loc),
            "unit": {"agent": loc.agent, "domain": loc.domain, "task_id": loc.task},
            "item_count": len(items),
            "item_forms": dict(forms),
            "statuses": statuses,
            "generated_call_ids": generated,
            "error_outputs": errors,
            "step_counter": step_counter(items),
            "result_sha256": _sha(result_text),
            "traj_sha256": _sha(traj_text),
            "conversion": {
                "step_per_item": True,
                "pairing_rule": PAIRING_RULE,
                "call_id_rule": "source call_id; item<index> when absent, unusable or repeated",
                "status_rule": "status item -> agent step without message or call",
                "error_rule": "tool_output startswith 'Error:'",
                "content_not_features": ["reasoning", "command", "tool_output", "arguments"],
            },
        },
    }
    record = {
        "schema_version": ATIF_VERSION,
        "session_id": key,
        "trajectory_id": key,
        "agent": {"name": loc.agent, "version": "unknown"},
        "steps": steps,
        "extra": {EXT: ext},
    }
    run = Run(record)
    problems = validate(run)
    if problems:
        raise ValueError(f"{key}: invalid ATIF record: {problems[:3]}")
    return run


def task_dirs(root: Path) -> list[Path]:
    """Every directory holding a ``result.txt`` or ``traj.jsonl``, in a fixed order."""

    found = {
        p.parent for name in ("result.txt", "traj.jsonl") for p in root.glob(f"*/*/*/*/{name}")
    }
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def _read(path: Path) -> str | None:
    return path.read_text(encoding="utf-8") if path.is_file() else None


@dataclass
class Conversion:
    exclusions: Counter[str] = field(default_factory=Counter)
    seen: int = 0
    accepted: int = 0


def iter_runs(
    root: Path, *, revision: str = REVISION, conversion: Conversion | None = None
) -> Iterator[tuple[Run, Location, str | None, str | None]]:
    """Accepted ``(run, location, result text, traj text)``; exclusions counted on ``conversion``."""

    state = conversion if conversion is not None else Conversion()
    for task_dir in task_dirs(Path(root)):
        state.seen += 1
        result_text = _read(task_dir / "result.txt")
        traj_text = _read(task_dir / "traj.jsonl")
        try:
            loc = locate(task_dir, Path(root))
            run = convert_run(loc, result_text, traj_text, revision=revision)
        except ExcludedRun as exc:
            state.exclusions[exc.reason] += 1
            continue
        state.accepted += 1
        yield run, loc, result_text, traj_text


def compare_to_source(run: Run, loc: Location, result_text: str, traj_text: str) -> list[str]:
    """Critical order, call, result, status, outcome and identity mismatches against the files."""

    problems: list[str] = []
    items = json.loads(traj_text.strip())
    if len(run.steps) != len(items):
        return ["order: step count differs from item count"]
    events = list(run.events())
    calls = {e.call_id: e for e in events if e.kind == "call"}
    results = {e.call_id: e for e in events if e.kind == "result"}
    order = [(e.kind, e.source_ref) for e in events]
    expected_order = []
    for index, (item, step) in enumerate(zip(items, run.steps)):
        sx = step["extra"][EXT]
        if sx.get("source_ref") != index:
            problems.append(f"order: step {step['step_id']} is not item {index}")
        if "type" in item:
            if step.get("tool_calls") or sx.get("source_fields", {}).get("status") != item["type"]:
                problems.append(f"status: item {index} differs")
            continue
        (call,) = step["tool_calls"]
        cid = call["tool_call_id"]
        event = calls.get(cid)
        expected_order.append(("call", index))
        cx = sx.get("calls", {}).get(cid)
        if cx is None:
            problems.append(f"call: item {index} call extension missing for {cid}")
            continue
        source_id = cx.get("source_id", cid) if cx.get("id_generated") else cid
        if item.get("call_id", MISSING) is MISSING:
            id_ok = cx.get("id_generated") and "source_id" not in cx
        else:
            id_ok = source_id == item["call_id"]
        if not id_ok:
            problems.append(f"call: item {index} source id lost")
        name = item.get("name")
        want_name = name if isinstance(name, str) and name else ""
        want_args = item["arguments"] if "arguments" in item else MISSING
        if event is None or event.name != want_name or event.content != want_args:
            problems.append(f"call: item {index} name/arguments differ")
        if cx["source_fields"].get("command") != item.get("command"):
            problems.append(f"call: item {index} command differs")
        if step.get("reasoning_content", None) != (
            item.get("reasoning") if isinstance(item.get("reasoning"), str) else None
        ):
            problems.append(f"reasoning: item {index} differs")
        if "tool_output" in item:
            expected_order.append(("result", index))
            res = results.get(cid)
            if res is None or res.content != item["tool_output"] or res.source_ref != index:
                problems.append(f"result: item {index} output or binding differs")
    if order != expected_order:
        problems.append("order: call/result sequence differs from source")
    score = float(result_text.strip())
    if run.outcome.get("score") != score or run.outcome.get("success") is not (score == 1.0):
        problems.append("outcome: score or success differs from result.txt")
    if run.id != run_id(loc) or run.dataset.get("unit_id") != unit_id(loc):
        problems.append("identity: run or unit id differs from path")
    if run.task.get("id") != loc.task:
        problems.append("identity: task id differs from path")
    return problems


def audit_conversion(
    root: Path, *, revision: str = REVISION, compare: bool = True
) -> dict[str, Any]:
    """Adapter-gate counts for Gelato OSWorld."""

    conversion = Conversion()
    ids: Counter[str] = Counter()
    units: dict[str, list[bool]] = defaultdict(list)
    outcomes: Counter[str] = Counter()
    scores: Counter[str] = Counter()
    statuses: Counter[str] = Counter()
    forms: Counter[str] = Counter()
    by_agent: Counter[str] = Counter()
    domains: Counter[str] = Counter()
    tasks: set[str] = set()
    runs_per_agent: dict[str, set[int]] = defaultdict(set)
    generated = errors = error_runs = gap_runs = unrecorded = mismatched = 0
    source_ids: Counter[str] = Counter()
    for run, loc, result_text, traj_text in iter_runs(
        Path(root), revision=revision, conversion=conversion
    ):
        ids[run.id] += 1
        units[run.dataset["unit_id"]].append(run.outcome["success"])
        outcomes["success" if run.outcome["success"] else "failure"] += 1
        score = run.outcome["score"]
        scores["1.0" if score == 1.0 else "0.0" if score == 0.0 else "partial"] += 1
        statuses.update(run.dataset["statuses"])
        forms.update(run.dataset["item_forms"])
        by_agent[loc.agent] += 1
        domains[loc.domain] += 1
        tasks.add(loc.task)
        runs_per_agent[loc.agent].add(loc.run)
        generated += run.dataset["generated_call_ids"]
        errors += run.dataset["error_outputs"]
        error_runs += run.dataset["error_outputs"] > 0
        counter = run.dataset["step_counter"]
        gap_runs += counter["gaps"] > 0
        unrecorded += counter["unrecorded_steps_at_least"]
        for step in run.steps:
            source_ids.update((step["extra"][EXT].get("calls") or {}).keys())
        if compare and compare_to_source(run, loc, result_text, traj_text):
            mismatched += 1
    mixed = {k for k, v in units.items() if any(v) and not all(v)}
    return {
        "dataset": "gelato_osworld",
        "repository": DATASET,
        "revision": revision,
        "license": LICENSE,
        "run_dirs_seen": conversion.seen,
        "runs_emitted": conversion.accepted,
        "exclusions": dict(conversion.exclusions),
        "duplicate_run_ids": sum(v > 1 for v in ids.values()),
        "duplicate_call_ids_across_runs": sum(v > 1 for v in source_ids.values()),
        "generated_call_ids": generated,
        "outcomes": dict(outcomes),
        "score_kinds": dict(scores),
        "agents": dict(by_agent),
        "models_recorded": 0,
        "runs_per_agent": {k: sorted(v) for k, v in runs_per_agent.items()},
        "domains": dict(domains),
        "tasks": len(tasks),
        "model_task_units": len(units),
        "mixed_model_task_units": len(mixed),
        "mixed_units_by_agent": dict(Counter(u.split("/", 1)[1].split("|")[0] for u in mixed)),
        "unit_run_counts": dict(Counter(len(v) for v in units.values())),
        "item_forms": dict(forms),
        "statuses": dict(statuses),
        "error_outputs": errors,
        "runs_with_error_outputs": error_runs,
        "runs_with_step_counter_gaps": gap_runs,
        "unrecorded_harness_steps_at_least": unrecorded,
        "source_mismatch_runs": mismatched if compare else None,
    }
