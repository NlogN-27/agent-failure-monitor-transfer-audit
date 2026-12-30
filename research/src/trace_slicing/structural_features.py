"""Actor-agnostic, content-free structural features of AgentPile runs (Gate C).

The primary representation is the **operation stream**: the ordered tool calls
that ``Run.events()`` yields, whoever issued them. Omnilingual-GAIA2 does not say
who issued a read, so no actor is inferred and no actor-specific count is a
primary feature.

Progress clock
    Progress is measured in operations. For ``N`` calls and progress ``p`` (25,
    50, 75, 100), the prefix keeps the first ``k = ceil(p * N / 100)`` calls and
    every event before call ``k + 1``; ``p = 100`` keeps the whole run. Messages
    are not a usable clock: Omnilingual-GAIA2 has no agent message events and
    MCPMark reasoning items carry none.

Tool identity
    Each tool name becomes a within-run placeholder by first occurrence
    (``tool_1``, ``tool_2``, ...). Raw names never leave this module. A call whose
    source gave no name makes every tool-identity feature of that prefix
    unavailable (``tool_name_missing``) instead of treating unnamed calls as one
    tool.

Feature tiers (``FEATURES``)
    ``core``
        Defined from the operation stream alone, so every family supplies the
        same evidence. Candidates for the primary feature set.
    ``sensitivity``
        Computed, but they depend on how a source represents messages, pairs
        results with calls, or flags errors. They go to a source-specific
        sensitivity table and never into the primary set.
    ``unavailable``
        Not computed: no equivalent evidence in every family, or they would need
        content (arguments, outputs, text). Listed with the reason.

Pairing-dependent sensitivity features (group ``pairing``) are unavailable for a
prefix that holds a result bound to no call (``unpaired_results_in_source``):
Terminal-Bench 2 stores one combined observation per step, and binding it to a
call would be a guess. ``unpaired_result_fraction`` itself stays computed.

Symbol-bigram features (``ngram_*`` and ``symbol_bigram_entropy``) are listed in
``SYMBOL_BIGRAM_FEATURES``; the coverage gate counts features without them.

Rates whose denominator is zero (no calls, or fewer than two calls for
transition features) take the value 0, uniformly in every family; rows record
which features hit that convention in ``zero_denominator`` so coverage audits can
report it. Entropies of empty distributions are 0.

A row never holds message text, raw tool or model names, arguments, outputs,
dataset or source-format names, pairing methods, actor counts or outcomes.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agentpile import EXT, Run

PROGRESS_LEVELS = (25, 50, 75, 100)
COVERAGE_THRESHOLD = 0.95
MINIMUM_CORE_FEATURES = 12
SYMBOLS = ("N", "S", "R")  # new tool, same tool as previous call, revisit of an earlier tool
SYMBOL_BIGRAMS = tuple(a + b for a in SYMBOLS for b in SYMBOLS)

_TOOL_IDENTITY = "tool_identity"
_COUNT = "count"

# name -> (tier, group, definition or exclusion reason)
FEATURES: dict[str, tuple[str, str, str]] = {
    "call_count": ("core", _COUNT, "calls in the prefix"),
    "unique_tool_count": ("core", _TOOL_IDENTITY, "distinct tool placeholders"),
    "repeated_tool_fraction": (
        "core", _TOOL_IDENTITY, "(calls - distinct tools) / calls"),
    "immediate_retry_rate": (
        "core", _TOOL_IDENTITY, "adjacent call pairs using the same tool / (calls - 1)"),
    "longest_same_tool_run": ("core", _TOOL_IDENTITY, "longest run of one tool in a row"),
    "longest_same_tool_run_fraction": (
        "core", _TOOL_IDENTITY, "longest same-tool run / calls"),
    "top_tool_share": ("core", _TOOL_IDENTITY, "calls of the most used tool / calls"),
    "first_tool_share": ("core", _TOOL_IDENTITY, "calls of tool_1 / calls"),
    "tool_entropy": ("core", _TOOL_IDENTITY, "Shannon entropy (bits) of tool frequencies"),
    "tool_transition_entropy": (
        "core", _TOOL_IDENTITY, "Shannon entropy (bits) of placeholder bigrams"),
    "distinct_transition_ratio": (
        "core", _TOOL_IDENTITY, "distinct placeholder bigrams / bigrams"),
    "revisit_fraction": (
        "core", _TOOL_IDENTITY, "calls returning to an earlier, non-adjacent tool / calls"),
    "last_new_tool_position": (
        "core", _TOOL_IDENTITY, "1-based index of the last first-use call / calls"),
    "mean_reuse_distance": (
        "core", _TOOL_IDENTITY, "mean gap in calls between consecutive uses of one tool"),
    "symbol_bigram_entropy": (
        "core", _TOOL_IDENTITY, "Shannon entropy (bits) of N/S/R symbol bigrams"),
    **{
        f"ngram_{bigram}": (
            "core", _TOOL_IDENTITY,
            f"fraction of call transitions with abstract symbols {bigram[0]}->{bigram[1]} "
            "(N new tool, S same as previous call, R revisit)")
        for bigram in SYMBOL_BIGRAMS
    },
    # -- sensitivity: depends on a source's message, pairing or error conventions --
    "message_count": (
        "sensitivity", "message",
        "message events; Omnilingual-GAIA2 has no agent messages and MCPMark reasoning "
        "items have none, so counts are not equivalent"),
    "event_kind_transition_entropy": (
        "sensitivity", "message",
        "entropy of message/call/result bigrams; depends on message representation and "
        "on whether a source can batch calls"),
    "result_count": (
        "sensitivity", "pairing", "result events; result placement follows the pairing rule"),
    "call_result_ratio": (
        "sensitivity", "pairing",
        "results / calls; Omnilingual-GAIA2 pairs by construction (same source event)"),
    "unresolved_call_fraction": (
        "sensitivity", "pairing",
        "calls without a result in the prefix / calls; zero by construction under "
        "same-event pairing"),
    "open_calls_at_cutoff": (
        "sensitivity", "pairing", "calls without a result at the prefix end"),
    "unpaired_result_fraction": (
        "sensitivity", "pairing", "results bound to no call / results"),
    "alternation_violations": (
        "sensitivity", "pairing",
        "adjacent call-call or result-result pairs in the call/result stream; impossible "
        "under same-event pairing"),
    "explicit_error_result_fraction": (
        "sensitivity", "error",
        "results the source explicitly flags as errors / results; computed only when the "
        "caller declares the source records error flags"),
    # -- unavailable: not computed --------------------------------------------------
    "trajectory_depth": (
        "unavailable", "clock",
        "normalized depth equals the progress level under the operation clock"),
    "exact_retry_rate": (
        "unavailable", "content",
        "needs argument equality; arguments are excluded from the primary set"),
    "dependency_graph_tool_call_id": (
        "unavailable", "dependency",
        "tool_call_id_v1 edges follow ATIF step grouping and pairing; Omnilingual-GAIA2 "
        "places every operation on its own agent step and Terminal-Bench 2 binds no "
        "observation to a call"),
    "dependency_graph_resource": (
        "unavailable", "dependency",
        "resource_chain/last_writer/prior_reads need family-specific extractors "
        "(file paths, shell commands, URLs); no extractor covers every family"),
    "dependency_graph_value_flow": (
        "unavailable", "dependency",
        "value_flow_v1 matches values inside arguments and outputs, which are content"),
    "actor_counts": (
        "unavailable", "actor",
        "Omnilingual-GAIA2 does not attribute read operations; actor counts are excluded"),
}

SYMBOL_BIGRAM_FEATURES = tuple(f"ngram_{bigram}" for bigram in SYMBOL_BIGRAMS) + (
    "symbol_bigram_entropy",)
PAIRING_DEPENDENT = (
    "call_result_ratio", "unresolved_call_fraction", "open_calls_at_cutoff",
    "alternation_violations",
)
# Non-bigram core features minus mean_reuse_distance, whose zero-denominator
# convention conflates "no reuse" with a measured distance.
CONVENTION_SENSITIVE = ("mean_reuse_distance",)
CORE_FEATURES = tuple(name for name, (tier, _, _) in FEATURES.items() if tier == "core")
INTENDED_PRIMARY_FEATURES = tuple(
    name for name in CORE_FEATURES
    if name not in SYMBOL_BIGRAM_FEATURES and name not in CONVENTION_SENSITIVE)
SENSITIVITY_FEATURES = tuple(
    name for name, (tier, _, _) in FEATURES.items() if tier == "sensitivity")
UNAVAILABLE_FEATURES = tuple(
    name for name, (tier, _, _) in FEATURES.items() if tier == "unavailable")


@dataclass(frozen=True)
class OperationEvent:
    """One content-free event: kind, tool placeholder (calls) and pairing facts."""

    kind: str  # message | call | result
    tool: str | None = None  # placeholder, calls only; None when the source gave no name
    call_key: Any = None  # opaque within-run key binding a result to its call
    error: bool = False


def is_truncated(run: Run) -> bool:
    """Whether the reader marked the trace as cut short (label or dataset flag)."""

    if run.dataset.get("events_truncated") is True:
        return True
    return any(
        label.get("name") == "events_truncated" and label.get("value") is True
        for label in run.labels
    )


def _call_extensions(run: Run) -> dict[tuple[Any, Any], dict[str, Any]]:
    out: dict[tuple[Any, Any], dict[str, Any]] = {}
    for step in run.steps:
        calls = (((step.get("extra") or {}).get(EXT) or {}).get("calls")) or {}
        for cid, cx in calls.items():
            out[(step.get("step_id"), cid)] = cx or {}
    return out


def _name_missing(name: Any, cx: Mapping[str, Any]) -> bool:
    if cx.get("function_name_state") == "missing" or "function_name_raw" in cx:
        return True
    return not isinstance(name, str) or not name


def operation_stream(run: Run) -> list[OperationEvent]:
    """Content-free events in source order with first-occurrence tool placeholders."""

    extensions = _call_extensions(run)
    placeholders: dict[str, str] = {}
    keys: dict[tuple[Any, Any], int] = {}
    stream: list[OperationEvent] = []
    for event in run.events():
        step = event.address.get("step")
        if event.kind == "message":
            stream.append(OperationEvent("message"))
        elif event.kind == "call":
            cx = extensions.get((step, event.call_id), {})
            if _name_missing(event.name, cx):
                tool = None
            else:
                tool = placeholders.setdefault(event.name, f"tool_{len(placeholders) + 1}")
            key = keys.setdefault((step, event.call_id), len(keys))
            stream.append(OperationEvent("call", tool, key))
        elif event.kind == "result":
            key = keys.get((step, event.call_id)) if event.call_id is not None else None
            stream.append(OperationEvent("result", None, key, event.error not in (None, False)))
    return stream


def prefix(stream: list[OperationEvent], progress: int) -> list[OperationEvent]:
    """Events up to ``progress`` percent of the calls (see the module docstring)."""

    if progress not in PROGRESS_LEVELS:
        raise ValueError(f"progress must be one of {PROGRESS_LEVELS}, got {progress}")
    positions = [i for i, event in enumerate(stream) if event.kind == "call"]
    keep = -(-progress * len(positions) // 100)
    end = positions[keep] if keep < len(positions) else len(stream)
    return stream[:end]


def _entropy(counts: Iterable[int]) -> float:
    values = [c for c in counts if c > 0]
    total = sum(values)
    if total == 0:
        return 0.0
    return -sum(c / total * math.log2(c / total) for c in values) + 0.0


def _ratio(numerator: float, denominator: float, name: str, zero: set[str]) -> float:
    if denominator == 0:
        zero.add(name)
        return 0.0
    return numerator / denominator


def _symbols(tools: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i, tool in enumerate(tools):
        if tool not in seen:
            out.append("N")
            seen.add(tool)
        elif tools[i - 1] == tool:
            out.append("S")
        else:
            out.append("R")
    return out


def _tool_features(tools: list[str], zero: set[str]) -> dict[str, float]:
    n = len(tools)
    counts = Counter(tools)
    pairs = list(zip(tools, tools[1:]))
    same = sum(a == b for a, b in pairs)
    longest = run = 0
    for i, tool in enumerate(tools):
        run = run + 1 if i and tools[i - 1] == tool else 1
        longest = max(longest, run)
    symbols = _symbols(tools)
    symbol_pairs = Counter(a + b for a, b in zip(symbols, symbols[1:]))
    last_seen: dict[str, int] = {}
    gaps = []
    for i, tool in enumerate(tools):
        if tool in last_seen:
            gaps.append(i - last_seen[tool])
        last_seen[tool] = i
    last_new = max((i + 1 for i, s in enumerate(symbols) if s == "N"), default=0)
    out = {
        "unique_tool_count": float(len(counts)),
        "repeated_tool_fraction": _ratio(n - len(counts), n, "repeated_tool_fraction", zero),
        "immediate_retry_rate": _ratio(same, len(pairs), "immediate_retry_rate", zero),
        "longest_same_tool_run": float(longest),
        "longest_same_tool_run_fraction": _ratio(
            longest, n, "longest_same_tool_run_fraction", zero),
        "top_tool_share": _ratio(max(counts.values(), default=0), n, "top_tool_share", zero),
        "first_tool_share": _ratio(counts.get("tool_1", 0), n, "first_tool_share", zero),
        "tool_entropy": _entropy(counts.values()),
        "tool_transition_entropy": _entropy(Counter(pairs).values()),
        "distinct_transition_ratio": _ratio(
            len(set(pairs)), len(pairs), "distinct_transition_ratio", zero),
        "revisit_fraction": _ratio(symbols.count("R"), n, "revisit_fraction", zero),
        "last_new_tool_position": _ratio(last_new, n, "last_new_tool_position", zero),
        "mean_reuse_distance": _ratio(sum(gaps), len(gaps), "mean_reuse_distance", zero),
        "symbol_bigram_entropy": _entropy(symbol_pairs.values()),
    }
    for bigram in SYMBOL_BIGRAMS:
        name = f"ngram_{bigram}"
        out[name] = _ratio(symbol_pairs.get(bigram, 0), len(pairs), name, zero)
    return out


def _sensitivity(
    events: list[OperationEvent], explicit_errors: bool, zero: set[str]
) -> tuple[dict[str, float], dict[str, str]]:
    calls = [e for e in events if e.kind == "call"]
    results = [e for e in events if e.kind == "result"]
    answered = {e.call_key for e in results if e.call_key is not None}
    unresolved = sum(e.call_key not in answered for e in calls)
    kinds = [e.kind for e in events]
    operations = [k for k in kinds if k != "message"]
    violations = sum(a == b for a, b in zip(operations, operations[1:]))
    out = {
        "message_count": float(kinds.count("message")),
        "event_kind_transition_entropy": _entropy(Counter(zip(kinds, kinds[1:])).values()),
        "result_count": float(len(results)),
        "call_result_ratio": _ratio(len(results), len(calls), "call_result_ratio", zero),
        "unresolved_call_fraction": _ratio(
            unresolved, len(calls), "unresolved_call_fraction", zero),
        "open_calls_at_cutoff": float(unresolved),
        "unpaired_result_fraction": _ratio(
            sum(e.call_key is None for e in results), len(results),
            "unpaired_result_fraction", zero),
        "alternation_violations": float(violations),
    }
    missing: dict[str, str] = {}
    if any(e.call_key is None for e in results):
        for name in PAIRING_DEPENDENT:
            missing[name] = "unpaired_results_in_source"
            out.pop(name)
            zero.discard(name)
    if explicit_errors:
        out["explicit_error_result_fraction"] = _ratio(
            sum(e.error for e in results), len(results), "explicit_error_result_fraction", zero)
    else:
        missing["explicit_error_result_fraction"] = "source_records_no_error_flags"
    return out, missing


@dataclass
class FeatureRow:
    """Features of one run prefix. ``None`` values are listed in ``unavailable``."""

    progress: int
    core: dict[str, float | None] = field(default_factory=dict)
    sensitivity: dict[str, float | None] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    zero_denominator: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "progress": self.progress,
            "core": self.core,
            "sensitivity": self.sensitivity,
            "unavailable": self.unavailable,
            "zero_denominator": self.zero_denominator,
        }


def features_from_stream(
    events: list[OperationEvent], progress: int, *, explicit_errors: bool = False
) -> FeatureRow:
    """Core and sensitivity features of an already cut prefix."""

    zero: set[str] = set()
    row = FeatureRow(progress)
    calls = [e for e in events if e.kind == "call"]
    row.core["call_count"] = float(len(calls))
    tools = [e.tool for e in calls]
    identity = [name for name in CORE_FEATURES if FEATURES[name][1] == _TOOL_IDENTITY]
    if any(tool is None for tool in tools):
        for name in identity:
            row.core[name] = None
            row.unavailable[name] = "tool_name_missing"
    else:
        row.core.update(_tool_features(tools, zero))  # type: ignore[arg-type]
    row.sensitivity, missing = _sensitivity(events, explicit_errors, zero)
    row.sensitivity.update(dict.fromkeys(missing))
    row.unavailable.update(missing)
    row.zero_denominator = sorted(zero)
    return row


def extract_features(
    run: Run,
    *,
    explicit_errors: bool = False,
    progress_levels: Iterable[int] = PROGRESS_LEVELS,
    stream: list[OperationEvent] | None = None,
) -> list[FeatureRow]:
    """Feature rows of one run at each progress level.

    ``stream`` may pass a precomputed ``operation_stream(run)``.

    ``explicit_errors`` declares that the source records an explicit per-result
    error flag (absence then means no error). It is a property of the source,
    set by the caller, never inferred from a single run.
    """

    levels = tuple(progress_levels)
    if is_truncated(run):
        rows = []
        for level in levels:
            row = FeatureRow(level)
            for name in CORE_FEATURES:
                row.core[name] = None
                row.unavailable[name] = "trace_truncated"
            for name in SENSITIVITY_FEATURES:
                row.sensitivity[name] = None
                row.unavailable[name] = "trace_truncated"
            rows.append(row)
        return rows
    if stream is None:
        stream = operation_stream(run)
    return [
        features_from_stream(prefix(stream, level), level, explicit_errors=explicit_errors)
        for level in levels
    ]


# -- coverage audit -------------------------------------------------------------


@dataclass
class _Stat:
    defined: int = 0
    zero_denominator: int = 0
    minimum: float = math.inf
    maximum: float = -math.inf
    total: float = 0.0
    total_sq: float = 0.0
    reasons: Counter[str] = field(default_factory=Counter)

    def add(self, value: float | None, zero: bool, reason: str | None) -> None:
        if value is None:
            self.reasons[reason or "undefined"] += 1
            return
        self.defined += 1
        self.zero_denominator += zero
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.total += value
        self.total_sq += value * value

    def summary(self, runs: int) -> dict[str, Any]:
        mean = self.total / self.defined if self.defined else None
        var = (self.total_sq / self.defined - mean * mean) if self.defined else None
        return {
            "coverage": self.defined / runs if runs else 0.0,
            "defined": self.defined,
            "zero_denominator_fraction": self.zero_denominator / runs if runs else 0.0,
            "constant": bool(self.defined) and self.minimum == self.maximum,
            "min": self.minimum if self.defined else None,
            "max": self.maximum if self.defined else None,
            "mean": mean,
            "std": math.sqrt(max(var, 0.0)) if var is not None else None,
            "unavailable_reasons": dict(self.reasons),
        }


def stream_diagnostics(
    stream: list[OperationEvent], progress_levels: Iterable[int] = PROGRESS_LEVELS
) -> dict[str, Any]:
    """Content-free counts behind the missing-name and zero-denominator conventions."""

    calls = [e for e in stream if e.kind == "call"]
    by_level = {}
    for level in progress_levels:
        cut = [e for e in prefix(stream, level) if e.kind == "call"]
        by_level[level] = {
            "calls": len(cut),
            "missing_name": any(e.tool is None for e in cut),
        }
    return {
        "calls": len(calls),
        "calls_missing_name": sum(e.tool is None for e in calls),
        "by_level": by_level,
    }


@dataclass
class CoverageAccumulator:
    """Streaming per-feature coverage for one family; holds no rows and no outcomes."""

    runs: int = 0
    explicit_error_flags: int = 0
    stats: dict[tuple[int, str], _Stat] = field(default_factory=dict)
    diagnostics: Counter[str] = field(default_factory=Counter)

    def add(
        self,
        rows: list[FeatureRow],
        *,
        error_flags: int = 0,
        diagnostics: Mapping[str, Any] | None = None,
        truncated: bool = False,
    ) -> None:
        self.runs += 1
        self.explicit_error_flags += error_flags
        if truncated:
            self.diagnostics["truncated_runs"] += 1
        elif diagnostics is not None:
            d = self.diagnostics
            d["diagnosed_runs"] += 1
            d["calls"] += diagnostics["calls"]
            d["calls_missing_name"] += diagnostics["calls_missing_name"]
            d["runs_with_missing_name"] += diagnostics["calls_missing_name"] > 0
            for level, info in diagnostics["by_level"].items():
                d[f"{level}:zero_calls"] += info["calls"] == 0
                d[f"{level}:one_call"] += info["calls"] == 1
                d[f"{level}:missing_name"] += info["missing_name"]
        for row in rows:
            zero = set(row.zero_denominator)
            for tier in (row.core, row.sensitivity):
                for name, value in tier.items():
                    stat = self.stats.setdefault((row.progress, name), _Stat())
                    stat.add(value, name in zero, row.unavailable.get(name))

    def merge(self, other: CoverageAccumulator) -> None:
        self.runs += other.runs
        self.explicit_error_flags += other.explicit_error_flags
        self.diagnostics.update(other.diagnostics)
        for key, stat in other.stats.items():
            mine = self.stats.setdefault(key, _Stat())
            mine.defined += stat.defined
            mine.zero_denominator += stat.zero_denominator
            mine.minimum = min(mine.minimum, stat.minimum)
            mine.maximum = max(mine.maximum, stat.maximum)
            mine.total += stat.total
            mine.total_sq += stat.total_sq
            mine.reasons.update(stat.reasons)

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for (progress, name), stat in sorted(self.stats.items()):
            out.setdefault(str(progress), {})[name] = stat.summary(self.runs)
        return {"runs": self.runs, "explicit_error_flags": self.explicit_error_flags,
                "conventions": self._conventions(), "by_progress": out}

    def _conventions(self) -> dict[str, Any]:
        d, runs = self.diagnostics, self.runs

        def share(count: int) -> float:
            return count / runs if runs else 0.0

        levels = sorted({int(k.split(":")[0]) for k in d if ":" in k})
        return {
            "truncated_runs": d["truncated_runs"],
            "calls": d["calls"],
            "calls_missing_name": d["calls_missing_name"],
            "call_missing_name_fraction": d["calls_missing_name"] / d["calls"]
            if d["calls"] else 0.0,
            "runs_with_missing_name": d["runs_with_missing_name"],
            "by_progress": {
                str(level): {
                    "zero_call_run_fraction": share(d[f"{level}:zero_calls"]),
                    "one_call_run_fraction": share(d[f"{level}:one_call"]),
                    "missing_name_run_fraction": share(d[f"{level}:missing_name"]),
                }
                for level in levels
            },
            "note": "zero calls: every call-denominator rate is 0; fewer than two calls: every "
            "transition rate is 0; missing name: all tool-identity features unavailable",
        }


def evaluate_coverage_gate(
    families: Mapping[str, Mapping[str, Any]],
    *,
    threshold: float = COVERAGE_THRESHOLD,
    minimum: int = MINIMUM_CORE_FEATURES,
    progress_levels: Iterable[int] = PROGRESS_LEVELS,
) -> dict[str, Any]:
    """Accept a core feature when every family covers it at every progress level.

    A feature constant across a family at any progress level carries no
    within-family variation there and is rejected as degenerate; that check
    uses feature values only, never outcomes. The pass count excludes every
    symbol-bigram feature (``SYMBOL_BIGRAM_FEATURES``).
    """

    levels = [str(level) for level in progress_levels]
    per_feature: dict[str, Any] = {}
    for name in CORE_FEATURES:
        failures = []
        for family, summary in sorted(families.items()):
            by_progress = summary["by_progress"]
            stats = [by_progress.get(level, {}).get(name) for level in levels]
            if any(stat is None for stat in stats):
                failures.append(f"{family}: not computed")
                continue
            low = min(stat["coverage"] for stat in stats)
            if low < threshold:
                failures.append(f"{family}: coverage {low:.4f} < {threshold}")
            constant = [lv for lv, stat in zip(levels, stats) if stat["constant"]]
            if summary["runs"] > 1 and constant:
                failures.append(f"{family}: constant within family at {','.join(constant)}%")
        per_feature[name] = {"accepted": not failures, "failures": failures}
    accepted = [name for name, result in per_feature.items() if result["accepted"]]
    by_family = {}
    for family, summary in sorted(families.items()):
        count = 0
        for name in CORE_FEATURES:
            stats = [summary["by_progress"].get(level, {}).get(name) for level in levels]
            if all(stat is not None and stat["coverage"] >= threshold for stat in stats):
                count += 1
        by_family[family] = count
    ngram = [name for name in accepted if name in SYMBOL_BIGRAM_FEATURES]
    return {
        "threshold": threshold,
        "minimum_core_features": minimum,
        "progress_levels": [int(level) for level in levels],
        "core_features_covered_by_family": by_family,
        "accepted_core_features": accepted,
        "accepted_count": len(accepted),
        "accepted_count_excluding_symbol_ngrams": len(accepted) - len(ngram),
        "accepted_excluding_symbol_ngrams": [n for n in accepted if n not in ngram],
        "intended_primary_features": list(INTENDED_PRIMARY_FEATURES),
        "intended_primary_accepted": [n for n in INTENDED_PRIMARY_FEATURES if n in accepted],
        "intended_primary_rejected": [n for n in INTENDED_PRIMARY_FEATURES if n not in accepted],
        "passed_without_convention_sensitive": sum(
            n in accepted for n in INTENDED_PRIMARY_FEATURES) >= minimum and bool(families),
        "per_feature": per_feature,
        "passed": len(accepted) - len(ngram) >= minimum and bool(families),
    }
