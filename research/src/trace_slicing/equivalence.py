"""Deterministic action equivalence for the Phase 1 pilot."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from .models import Action


@dataclass(frozen=True)
class ActionFidelity:
    """Hierarchical fidelity result; later fields are meaningful if earlier ones pass."""

    action_type: bool
    tool: bool | None
    required_arguments: bool | None
    all_arguments: bool | None
    content_exact: bool | None

    @property
    def strict(self) -> bool:
        if not self.action_type:
            return False
        if self.tool is not None and not self.tool:
            return False
        if self.all_arguments is not None and not self.all_arguments:
            return False
        if self.content_exact is not None and not self.content_exact:
            return False
        return True


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        try:
            number = Decimal(stripped)
        except InvalidOperation:
            return " ".join(stripped.split())
        return number.normalize()
    return value


def normalize_json(value: Any) -> Any:
    """Normalize JSON-like values without erasing list order or key identity."""

    if isinstance(value, Mapping):
        return {str(key): normalize_json(val) for key, val in sorted(value.items())}
    if isinstance(value, list):
        return [normalize_json(item) for item in value]
    return _normalize_scalar(value)


def parse_arguments(value: dict[str, Any] | str | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, str):
        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError("tool arguments must decode to an object")
        return parsed
    return dict(value)


def compare_actions(
    reference: Action,
    candidate: Action,
    required_keys: frozenset[str] | None = None,
) -> ActionFidelity:
    """Compare action identity before any environment-dependent evaluation."""

    if reference.kind != candidate.kind:
        return ActionFidelity(False, None, None, None, None)

    if reference.kind == "tool_call":
        same_tool = reference.tool_name == candidate.tool_name
        if not same_tool:
            return ActionFidelity(True, False, None, None, None)
        ref_args = normalize_json(reference.arguments or {})
        got_args = normalize_json(candidate.arguments or {})
        required = required_keys if required_keys is not None else frozenset(ref_args)
        required_equal = all(key in got_args and got_args[key] == ref_args.get(key) for key in required)
        return ActionFidelity(True, True, required_equal, ref_args == got_args, None)

    return ActionFidelity(True, None, None, None, reference.content == candidate.content)
