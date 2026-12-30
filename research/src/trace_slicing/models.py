"""Typed records used by Phase 1 trace interventions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

EventKind = Literal["system", "message", "tool_call", "tool_result", "handoff"]
ActionKind = Literal["message", "tool_call", "handoff", "stop"]


@dataclass(frozen=True)
class TraceEvent:
    """One immutable, addressable event before a target decision."""

    event_id: str
    kind: EventKind
    role: str
    content: Any = None
    tool_name: str | None = None
    call_id: str | None = None
    source_ref: str | int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        if self.kind in {"tool_call", "tool_result"} and not self.call_id:
            raise ValueError(f"{self.kind} requires call_id")
        if self.kind == "tool_call" and not self.tool_name:
            raise ValueError("tool_call requires tool_name")


@dataclass(frozen=True)
class Action:
    """A normalized agent action used for replay comparison."""

    kind: ActionKind
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    content: str | None = None

    def __post_init__(self) -> None:
        if self.kind == "tool_call" and not self.tool_name:
            raise ValueError("tool_call action requires tool_name")
        if self.kind != "tool_call" and self.arguments is not None:
            raise ValueError("only tool_call actions may carry arguments")
