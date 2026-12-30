"""Pure context interventions; environment replay is implemented by an adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from .models import TraceEvent

InterventionType = Literal["remove", "retain"]


@dataclass(frozen=True)
class Intervention:
    """A declared change to the visible pre-decision event history."""

    kind: InterventionType
    event_ids: frozenset[str]
    preserve_system: bool = True

    def __post_init__(self) -> None:
        if not self.event_ids and self.kind == "retain":
            raise ValueError("retain intervention requires at least one event_id")


def _validate_history(events: Sequence[TraceEvent]) -> None:
    ids = [event.event_id for event in events]
    if len(ids) != len(set(ids)):
        raise ValueError("event IDs must be unique within a trajectory prefix")


def apply_intervention(
    events: Sequence[TraceEvent], intervention: Intervention
) -> list[TraceEvent]:
    """Return a new history after a removal or retention intervention.

    Event order is preserved. Unknown IDs are rejected so that a misspelled
    intervention cannot silently become a negative control.
    """

    _validate_history(events)
    known = {event.event_id for event in events}
    unknown = intervention.event_ids - known
    if unknown:
        raise KeyError(f"intervention names unknown event IDs: {sorted(unknown)}")

    def selected(event: TraceEvent) -> bool:
        if intervention.preserve_system and event.kind == "system":
            return True
        if intervention.kind == "remove":
            return event.event_id not in intervention.event_ids
        return event.event_id in intervention.event_ids

    return [event for event in events if selected(event)]


def tool_exchange_groups(events: Sequence[TraceEvent]) -> dict[str, frozenset[str]]:
    """Group tool calls with every result carrying the same source call ID."""

    _validate_history(events)
    groups: dict[str, set[str]] = {}
    for event in events:
        if event.call_id:
            groups.setdefault(event.call_id, set()).add(event.event_id)
    return {call_id: frozenset(ids) for call_id, ids in groups.items()}
