"""MCPMark trajectory reader: Responses-style item streams to AgentPile/ATIF runs.

Source layout (``Jakumetsu/mcpmark-trajectory-log``)::

    mcpmark-v1-0905/<model>__<service>/<run>/<task dir>/{meta.json,messages.json}

``messages.json`` is an OpenAI Agents SDK input list (``to_input_list``). The
reader maps it item by item, in source order, and never infers what the source
does not state:

- A user/system/developer input message (``{"role", "content"}``, with or
  without ``type: "message"``) becomes a user or system step.
- An assistant ``message`` item becomes an agent step. Its ``output_text`` and
  ``refusal`` parts become ATIF text parts; the original part list stays in
  ``message_raw`` so the exact source content is recoverable.
- A ``function_call`` item joins the agent step opened by the item directly
  before it when that item is an assistant message or another function call;
  otherwise it opens a new agent step with no message (``message_state:
  "missing"``). Each call keeps its item index in ``source_ref``.
- Some sources reuse a ``call_id`` after the earlier call with that id was
  answered. Every occurrence of a reused id gets the deterministic ATIF id
  ``<call_id>#<n>`` (``n`` counts occurrences from 1 in item order); the call
  extension keeps ``id_generated: true``, ``source_id`` (the original id) and
  ``source_occurrence`` (``n``). Ids used once stay unchanged. A qualified id
  that equals another source id stops the run (``call_id_collision``).
- A call whose ``name`` is null or absent gets the stand-in function name
  ``NAME_STAND_IN``; the extension keeps ``function_name_raw`` (the source
  value, null) or ``function_name_state: "missing"`` (no ``name`` member), the
  AgentPile name-stand-in convention.
- A ``function_call_output`` item is a result on the step holding the call with
  the same ``call_id``, bound to that id's single unanswered occurrence. Binding
  is by ``call_id`` only. Two unanswered occurrences of one id are ambiguous and
  stop the run (``ambiguous_reused_call_id``). An output whose id matches no
  open call stays unpaired (``source_call_id`` null) on the latest agent step,
  with the id kept in ``result_fields``; an output for an id whose every
  occurrence is answered stops the run (``duplicate_call_output``). A paired
  result of a reused id keeps ``source_call_id`` and ``source_occurrence`` in
  ``result_fields``.
- A ``reasoning`` item becomes its own agent step with no message and the
  summary text in ``reasoning_content``; the raw item stays in
  ``source_fields``.
- Any other item type or content part type raises :class:`MCPMarkAdapterError`
  with a named reason. Nothing is dropped silently.

Every step and result stores its item index (``source_ref`` / ``result_refs``),
so ``Run.events()`` reproduces the source order. ``compare_to_source`` checks a
run against its source items deterministically.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentpile import ATIF_VERSION, EXT, MISSING, Run, validate
from agentpile.record import EXT_VERSION, TRAJECTORY

from .external_dataset_audit import MCP_ALIASES, is_mcp_infrastructure_error

REPOSITORY = "Jakumetsu/mcpmark-trajectory-log"
REVISION = "e50578f0ab904d8e6a7c576c387c1e76ae482c89"
READER = "trace_slicing.mcpmark_adapter"
READER_VERSION = "2"
FORMAT = "mcpmark-responses-items"
OUTCOME_FIELD = "meta.json.execution_result.success"

INPUT_ROLES = {"user": "user", "system": "system", "developer": "system"}
TEXT_PARTS = {"output_text": "text", "input_text": "text", "refusal": "refusal"}
SUPPORTED_ITEM_TYPES = (
    "message (user/system/developer input)",
    "message (assistant output)",
    "function_call",
    "function_call_output",
    "reasoning",
)
GROUPING_RULE = (
    "function_call items join the agent step of the directly preceding assistant message "
    "or function_call item; otherwise they open an agent step with no message"
)
PAIRING_RULE = (
    "function_call_output binds by call_id only, to the single unanswered occurrence of that "
    "call_id; every occurrence of a reused call_id gets the ATIF id <call_id>#<n>"
)
NAME_STAND_IN = "[mcpmark: no function name in source]"

_MESSAGE_KEYS = {"type", "role", "content"}
_CALL_KEYS = {"type", "call_id", "name", "arguments"}
_OUTPUT_KEYS = {"type", "call_id", "output"}


class MCPMarkAdapterError(ValueError):
    """A source record the adapter cannot convert without losing fidelity."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


@dataclass(frozen=True)
class RunPath:
    """Identity of one MCPMark run, taken from its directory path."""

    benchmark_version: str
    model_service: str
    model_slug: str
    service: str
    run_name: str
    task_dir: str

    @property
    def run_id(self) -> str:
        return f"{self.model_service}/{self.run_name}/{self.task_dir}"

    @property
    def unit_id(self) -> str:
        return f"{self.model_service}/{self.task_dir}"


def parse_run_path(run_dir: Path, root: Path) -> RunPath:
    """Split ``<root>/<model>__<service>/<run>/<task>`` into its parts."""

    parts = run_dir.relative_to(root).parts
    if len(parts) != 3:
        raise MCPMarkAdapterError("unexpected_path", str(run_dir))
    model_service, run_name, task_dir = parts
    model_slug, separator, service = model_service.partition("__")
    if not separator or not model_slug or not service:
        raise MCPMarkAdapterError("unexpected_path", f"missing model/service delimiter: {run_dir}")
    return RunPath(root.name, model_service, model_slug, service, run_name, task_dir)


def exclusion_reason(path: RunPath, meta: dict[str, Any]) -> str | None:
    """Named exclusion reason for analysis; the run is still converted and kept."""

    if path.model_slug in MCP_ALIASES:
        return "model_alias"
    result = meta.get("execution_result") or {}
    if is_mcp_infrastructure_error(result.get("error_message")):
        return "api_or_timeout_error"
    if not isinstance(result.get("success"), bool):
        return "missing_outcome"
    return None


# -- content ------------------------------------------------------------------


def _text_parts(content: list[Any], where: str) -> list[dict[str, str]]:
    parts = []
    for k, part in enumerate(content):
        kind = part.get("type") if isinstance(part, dict) else None
        field = TEXT_PARTS.get(kind) if isinstance(kind, str) else None
        if field is None or not isinstance(part.get(field), str):
            raise MCPMarkAdapterError(f"unsupported_content_part:{kind}", f"{where}[{k}]")
        parts.append({"type": "text", "text": part[field]})
    return parts


def _message_content(item: dict[str, Any], sx: dict[str, Any], where: str) -> Any:
    if "content" not in item:
        sx["message_state"] = "missing"
        return ""
    content = item["content"]
    if content is None:
        sx["message_state"] = "null"
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        sx["message_raw"] = content
        return _text_parts(content, where)
    raise MCPMarkAdapterError("unsupported_content", f"{where}: {type(content).__name__}")


def _output_content(item: dict[str, Any], fields: dict[str, Any], where: str) -> Any:
    if "output" not in item:
        fields["content_state"] = "missing"
        return ""
    output = item["output"]
    if output is None:
        fields["content_state"] = "null"
        return ""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        fields["content_raw"] = output
        return _text_parts(output, where)
    raise MCPMarkAdapterError("unsupported_output", f"{where}: {type(output).__name__}")


def _arguments(raw: Any, cx: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    cx["arguments_raw"] = raw
    if raw is not None:
        cx["arguments_state"] = "unparsed"
    return {}


def _reasoning_text(item: dict[str, Any]) -> str | None:
    texts = []
    for key in ("summary", "content"):
        for part in item.get(key) or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                texts.append(part["text"])
    return "\n\n".join(texts) if texts else None


def _item_kind(item: Any, index: int) -> str:
    if not isinstance(item, dict):
        raise MCPMarkAdapterError("unsupported_item:non_object", f"item {index}")
    kind = item.get("type")
    role = item.get("role")
    if kind in (None, "message"):
        if role == "assistant":
            return "assistant"
        if role in INPUT_ROLES:
            return "input"
        raise MCPMarkAdapterError(f"unsupported_role:{role}", f"item {index}")
    if kind in ("function_call", "function_call_output", "reasoning"):
        return kind
    raise MCPMarkAdapterError(f"unsupported_item:{kind}", f"item {index}")


# -- items to steps -------------------------------------------------------------


def items_to_steps(items: list[Any]) -> list[dict[str, Any]]:
    """Convert a Responses-style item list into ATIF steps in source order."""

    if not isinstance(items, list):
        raise MCPMarkAdapterError("unsupported_messages", f"top level is {type(items).__name__}")
    steps: list[dict[str, Any]] = []
    source_ids = Counter(
        item.get("call_id") for item in items
        if isinstance(item, dict) and item.get("type") == "function_call"
    )
    seen: Counter[str] = Counter()  # source call_id -> occurrences so far
    call_step: dict[str, int] = {}  # ATIF call id -> index in steps
    open_calls: dict[str, list[tuple[str, int]]] = {}  # source id -> unanswered (ATIF id, n)
    answered: set[str] = set()  # source ids with at least one answered occurrence
    last_agent: int | None = None
    previous: str | None = None

    def new_step(source: str, message: Any, sx: dict[str, Any]) -> dict[str, Any]:
        step = {"step_id": len(steps) + 1, "source": source, "message": message,
                "extra": {EXT: sx}}
        steps.append(step)
        return step

    for i, item in enumerate(items):
        kind = _item_kind(item, i)
        where = f"item {i}"
        if kind in ("input", "assistant"):
            sx: dict[str, Any] = {"source_ref": i}
            if kind == "assistant":
                source = "agent"
                sx["actor"] = "assistant"
            else:
                source = INPUT_ROLES[item["role"]]
            if item.get("role") == "developer" or "type" in item:
                sx["role"] = item.get("role")
            message = _message_content(item, sx, f"{where}.content")
            unknown = {k: v for k, v in item.items() if k not in _MESSAGE_KEYS}
            if "type" in item:
                unknown["type"] = item["type"]
            if unknown:
                sx["source_fields"] = unknown
            new_step(source, message, sx)
            if source == "agent":
                last_agent = len(steps) - 1
        elif kind == "reasoning":
            sx = {"source_ref": i, "actor": "assistant", "message_state": "missing",
                  "source_fields": dict(item)}
            step = new_step("agent", "", sx)
            text = _reasoning_text(item)
            if text is not None:
                step["reasoning_content"] = text
            last_agent = len(steps) - 1
        elif kind == "function_call":
            cid = item.get("call_id")
            if not isinstance(cid, str) or not cid:
                raise MCPMarkAdapterError("missing_call_id", where)
            seen[cid] += 1
            occurrence = seen[cid]
            atif_id = cid if source_ids[cid] == 1 else f"{cid}#{occurrence}"
            if atif_id != cid and (atif_id in source_ids or atif_id in call_step):
                raise MCPMarkAdapterError("call_id_collision", f"{where}: {atif_id}")
            cx: dict[str, Any] = {"source_ref": i}
            if atif_id != cid:
                cx.update(id_generated=True, source_id=cid, source_occurrence=occurrence)
            if "name" not in item:
                name = NAME_STAND_IN
                cx["function_name_state"] = "missing"
            elif not isinstance(item["name"], str):
                name = NAME_STAND_IN
                cx["function_name_raw"] = item["name"]
            else:
                name = item["name"]
            if previous in ("assistant", "function_call") and last_agent == len(steps) - 1:
                step = steps[last_agent]
            else:
                step = new_step("agent", "", {"source_ref": i, "actor": "assistant",
                                              "message_state": "missing"})
                last_agent = len(steps) - 1
            if "arguments" not in item:
                cx["arguments_state"] = "missing"
                arguments: dict[str, Any] = {}
            else:
                arguments = _arguments(item["arguments"], cx)
            unknown = {k: v for k, v in item.items() if k not in _CALL_KEYS}
            if unknown:
                cx["source_fields"] = unknown
            step.setdefault("tool_calls", []).append(
                {"tool_call_id": atif_id, "function_name": name, "arguments": arguments})
            step["extra"][EXT].setdefault("calls", {})[atif_id] = cx
            call_step[atif_id] = last_agent
            open_calls.setdefault(cid, []).append((atif_id, occurrence))
        else:  # function_call_output
            cid = item.get("call_id")
            fields: dict[str, Any] = {k: v for k, v in item.items() if k not in _OUTPUT_KEYS}
            content = _output_content(item, fields, f"{where}.output")
            pending = open_calls.get(cid, []) if isinstance(cid, str) else []
            if len(pending) > 1:
                raise MCPMarkAdapterError("ambiguous_reused_call_id", f"{where}: {cid}")
            if pending:
                atif_id, occurrence = pending.pop()
                answered.add(cid)
                target: int | None = call_step[atif_id]
                if atif_id != cid:
                    fields.update(source_call_id=cid, source_occurrence=occurrence)
            elif cid in answered:
                raise MCPMarkAdapterError("duplicate_call_output", f"{where}: {cid}")
            else:
                atif_id = None
                fields["tool_call_id"] = cid
                target = last_agent
            if target is None:
                raise MCPMarkAdapterError("output_before_agent_step", where)
            step = steps[target]
            step.setdefault("observation", {"results": []})["results"].append(
                {"source_call_id": atif_id, "content": content})
            sx = step["extra"][EXT]
            sx.setdefault("result_refs", []).append(i)
            sx.setdefault("result_fields", []).append(fields or None)
        previous = kind

    if not steps:
        raise MCPMarkAdapterError("empty_trajectory", "no items")
    return steps


# -- runs ---------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def convert_items(
    items: list[Any],
    meta: dict[str, Any],
    path: RunPath,
    *,
    revision: str = REVISION,
    files: dict[str, str] | None = None,
    hashes: dict[str, str] | None = None,
) -> Run:
    """Build one validated AgentPile run from source items and ``meta.json``."""

    steps = items_to_steps(items)
    result = meta.get("execution_result") or {}
    success = result.get("success")
    model = meta.get("actual_model_name") or meta.get("model_name")
    model_from = "actual_model_name" if meta.get("actual_model_name") else "model_name"
    task_text = items[0].get("content") if items and _item_kind(items[0], 0) == "input" else None
    files = files or {}
    reason = exclusion_reason(path, meta)
    ext = {
        "version": EXT_VERSION,
        "source": {
            "format": FORMAT, "dataset": REPOSITORY, "revision": revision, "config": None,
            "split": None, "file": files.get("messages"), "record_key": path.run_id,
            "reader": READER, "reader_version": READER_VERSION, "lost_fields": [],
        },
        "task": {"id": path.task_dir, "text": task_text if isinstance(task_text, str) else None},
        "outcome": {"success": success if isinstance(success, bool) else None, "score": None,
                    "raw": result or None},
        "labels": [],
        "agents": [{"id": "assistant", "name": path.model_slug, "instructions": None,
                    "model": model if isinstance(model, str) else None, "tools": [], "handoffs": []}],
        "tools": {},
        "dataset": {
            "family": "mcp",
            "benchmark_version": path.benchmark_version,
            "model_service": path.model_service,
            "model_slug": path.model_slug,
            "service": path.service,
            "mcp": meta.get("mcp"),
            "run_name": path.run_name,
            "task_dir": path.task_dir,
            "task_name": meta.get("task_name"),
            "task_name_matches_dir": meta.get("task_name") == path.task_dir,
            "unit_id": path.unit_id,
            "model_from": model_from,
            "outcome_field": OUTCOME_FIELD,
            "exclusion_reason": reason,
            "meta": meta,
            "provenance": {
                "files": files,
                "sha256": hashes or {},
                "item_count": len(items),
                "grouping_rule": GROUPING_RULE,
                "pairing_rule": PAIRING_RULE,
                "not_in_source": ["system prompt", "tool definitions", "per-item timestamps"],
            },
        },
    }
    agent: dict[str, Any] = {"name": path.model_slug, "version": path.benchmark_version}
    if isinstance(model, str):
        agent["model_name"] = model
    record = {"schema_version": ATIF_VERSION, "session_id": path.run_id,
              "trajectory_id": path.run_id, "agent": agent, "steps": steps,
              "extra": {EXT: ext}}
    run = Run(record, TRAJECTORY)
    problems = validate(run)
    if problems:
        raise MCPMarkAdapterError("invalid_atif", "; ".join(problems[:5]))
    mismatches = compare_to_source(items, run)
    if mismatches:
        raise MCPMarkAdapterError("source_mismatch", "; ".join(mismatches[:5]))
    return run


def convert_run_dir(run_dir: Path, root: Path, *, revision: str = REVISION) -> Run:
    """Convert ``<root>/<model>__<service>/<run>/<task>`` (root is ``mcpmark-v1-0905``)."""

    path = parse_run_path(run_dir, root)
    meta_path = run_dir / "meta.json"
    messages_path = run_dir / "messages.json"
    if not meta_path.is_file():
        raise MCPMarkAdapterError("missing_meta", str(run_dir))
    if not messages_path.is_file():
        raise MCPMarkAdapterError("missing_trajectory", str(run_dir))
    meta_bytes = meta_path.read_bytes()
    messages_bytes = messages_path.read_bytes()
    prefix = f"{root.name}/{run_dir.relative_to(root).as_posix()}"
    return convert_items(
        json.loads(messages_bytes), json.loads(meta_bytes), path, revision=revision,
        files={"messages": f"{prefix}/messages.json", "meta": f"{prefix}/meta.json"},
        hashes={"messages.json": _sha256(messages_bytes), "meta.json": _sha256(meta_bytes)},
    )


def read_mcpmark(root: Path, *, revision: str = REVISION) -> Iterator[Run | MCPMarkAdapterError]:
    """Yield a run, or the error that stopped it, for every ``meta.json`` under root."""

    for meta_path in sorted(root.glob("*/*/*/meta.json")):
        try:
            yield convert_run_dir(meta_path.parent, root, revision=revision)
        except MCPMarkAdapterError as error:
            yield error


def summarize(results: Iterator[Run | MCPMarkAdapterError]) -> dict[str, Any]:
    """Count converted runs, adapter failures and analysis exclusions by named reason."""

    converted = 0
    failures: Counter[str] = Counter()
    exclusions: Counter[str] = Counter()
    run_ids: Counter[str] = Counter()
    for result in results:
        if isinstance(result, MCPMarkAdapterError):
            failures[result.reason] += 1
            continue
        converted += 1
        run_ids[result.id] += 1
        exclusions[result.dataset.get("exclusion_reason") or "accepted"] += 1
    return {"converted": converted, "adapter_failures": dict(failures),
            "exclusions": dict(exclusions),
            "duplicate_run_ids": sorted(k for k, v in run_ids.items() if v > 1)}


# -- deterministic source comparison ------------------------------------------


def _expected_events(items: list[Any]) -> list[tuple[str, Any, Any, Any]]:
    """Source events; calls and results carry ``(source call_id, occurrence)``.

    A result's occurrence is that of the latest preceding call with its id, a
    rule computed here independently of the adapter's pairing.
    """

    expected = []
    seen: Counter[Any] = Counter()
    for i, item in enumerate(items):
        kind = _item_kind(item, i)
        if kind == "input":
            role = INPUT_ROLES[item["role"]]
            expected.append(("message", role, item.get("content", MISSING), None))
        elif kind == "assistant":
            expected.append(("message", "agent", item.get("content", MISSING), None))
        elif kind == "function_call":
            raw = item.get("arguments", MISSING)
            if isinstance(raw, str):
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    parsed = raw
                raw = parsed if isinstance(parsed, dict) else raw
            cid = item.get("call_id")
            seen[cid] += 1
            expected.append(("call", item.get("name", MISSING), raw, (cid, seen[cid])))
        elif kind == "function_call_output":
            cid = item.get("call_id")
            ref = (cid, seen[cid]) if seen[cid] else (cid, None)
            expected.append(("result", "tool", item.get("output", MISSING), ref))
    return expected


def compare_to_source(items: list[Any], run: Run) -> list[str]:
    """Role, order, text, name and call/result mismatches between source items and a run."""

    mismatches = []
    expected = _expected_events(items)
    origin: dict[str, tuple[Any, Any, int]] = {}  # ATIF id -> (source id, occurrence, step id)
    count: Counter[Any] = Counter()
    for step in run.steps:
        calls_ext = ((step.get("extra") or {}).get(EXT) or {}).get("calls") or {}
        for call in step.get("tool_calls") or []:
            cx = calls_ext.get(call["tool_call_id"]) or {}
            cid = cx["source_id"] if cx.get("id_generated") else call["tool_call_id"]
            count[cid] += 1
            occurrence = cx.get("source_occurrence", count[cid])
            if occurrence != count[cid]:
                mismatches.append(f"call {call['tool_call_id']}: occurrence {occurrence} "
                                  f"!= position {count[cid]}")
            origin[call["tool_call_id"]] = (cid, occurrence, step["step_id"])
    actual = []
    for event in run.events():
        step = run.steps[event.address["step"] - 1]
        sx = (step.get("extra") or {}).get(EXT) or {}
        if event.kind == "message":
            actual.append(("message", event.role, event.content, None))
        elif event.kind == "call":
            cx = (sx.get("calls") or {}).get(event.call_id) or {}
            if cx.get("function_name_state") == "missing":
                name: Any = MISSING
            else:
                name = cx.get("function_name_raw", event.name)
            cid, occurrence, _ = origin[event.call_id]
            actual.append(("call", name, event.content, (cid, occurrence)))
        else:
            if event.call_id is None:
                fields = (sx.get("result_fields") or [])[event.address["result"]] or {}
                ref = (fields.get("tool_call_id"), None)
            else:
                cid, occurrence, call_step = origin[event.call_id]
                ref = (cid, occurrence)
                if call_step != step["step_id"]:
                    mismatches.append(f"result for {event.call_id} not on its call's step")
            actual.append(("result", event.role, event.content, ref))
    if len(expected) != len(actual):
        mismatches.append(f"event count {len(actual)} != source {len(expected)}")
    for k, (want, got) in enumerate(zip(expected, actual)):
        if want != got:
            mismatches.append(f"event {k}: {got[0]} {got[3]} != source {want[0]} {want[3]}")
    return mismatches
