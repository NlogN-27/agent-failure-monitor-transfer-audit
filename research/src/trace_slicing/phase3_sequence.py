"""Phase 3 S0: label-free per-call placeholder sequences.

One row per manifest run with four columns (``COLUMNS``):

``run_id``
    ``<dataset>:<run id>``, the same key as the frozen structural feature table.
``placeholder_sequence``
    The tool placeholder of every call in the frozen operation stream
    (``structural_features.operation_stream``), in source order, as integers:
    ``tool_k`` becomes ``k`` (first-occurrence numbering within the run). A call
    whose source gave no tool name is a null element; it is never merged with a
    named tool.
``final_call_count``
    ``N``, the number of calls in the whole stream (the sequence length).
``truncated``
    ``structural_features.is_truncated``. Truncated runs keep the sequence the
    reader produced; the frozen feature extractor treats them as unavailable,
    and consumers must apply the flag.

Runs are read only through ``source_identity_probe.FeatureView`` (events, steps
and the truncation flag). Nothing else about a run is touched, so no evaluation
label, raw tool name, argument, output or message text can reach a row.

``logical_sha256`` hashes canonical JSON lines (keys in ``COLUMNS`` order), as the
frozen feature table does, so it is independent of the Parquet encoding.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import feature_table as ft
from . import structural_features as sf
from .source_identity_probe import FeatureView

COLUMNS = ("run_id", "placeholder_sequence", "final_call_count", "truncated")
PARQUET_SETTINGS = dict(ft.PARQUET_SETTINGS)
PLACEHOLDER_PREFIX = "tool_"


class SequenceError(ValueError):
    """A sequence-table invariant failed."""


def placeholder_index(tool: str | None) -> int | None:
    """``tool_k`` -> ``k``; ``None`` (no source name) stays ``None``."""

    if tool is None:
        return None
    if not tool.startswith(PLACEHOLDER_PREFIX):
        raise SequenceError(f"not a placeholder: {tool!r}")
    k = int(tool[len(PLACEHOLDER_PREFIX):])
    if k < 1:
        raise SequenceError(f"placeholder index must be positive: {tool!r}")
    return k


def sequence_from_stream(stream: Sequence[sf.OperationEvent]) -> list[int | None]:
    """Integer placeholders of the calls in an operation stream."""

    return [placeholder_index(event.tool) for event in stream if event.kind == "call"]


def check_first_occurrence(sequence: Sequence[int | None]) -> None:
    """Named placeholders must appear in first-occurrence order 1, 2, 3, ..."""

    top = 0
    for k in sequence:
        if k is None:
            continue
        if k > top + 1:
            raise SequenceError(f"placeholder {k} appears before {top + 1}")
        top = max(top, k)


def sequence_row(run_id: str, run: Any) -> dict[str, Any]:
    """The sequence row of one run (read through ``FeatureView``)."""

    view = run if isinstance(run, FeatureView) else FeatureView(run)
    sequence = sequence_from_stream(sf.operation_stream(view))
    check_first_occurrence(sequence)
    return {"run_id": run_id, "placeholder_sequence": sequence,
            "final_call_count": len(sequence), "truncated": bool(sf.is_truncated(view))}


def run_records(run_id: str, run: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sequence row and the four frozen feature rows of one run, from one view."""

    view = run if isinstance(run, FeatureView) else FeatureView(run)
    seq = sequence_row(run_id, view)
    rows = ft.run_rows(run_id, view)
    check_consistency(seq, rows)
    return seq, rows


def check_consistency(seq: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> None:
    """The sequence must agree with the frozen 100% feature row of the same run."""

    full = [r for r in rows if r["progress"] == 100]
    if len(full) != 1:
        raise SequenceError(f"{seq['run_id']}: expected one 100% feature row")
    full = full[0]
    if seq["truncated"]:
        if full["unavailable_reason"] != "trace_truncated":
            raise SequenceError(f"{seq['run_id']}: truncation flag disagrees with features")
        return
    if full["call_count"] != float(seq["final_call_count"]):
        raise SequenceError(f"{seq['run_id']}: N {seq['final_call_count']} != "
                            f"call_count {full['call_count']}")
    named = [k for k in seq["placeholder_sequence"] if k is not None]
    if len(named) == len(seq["placeholder_sequence"]):
        if full["unique_tool_count"] != float(len(set(named))):
            raise SequenceError(f"{seq['run_id']}: distinct placeholders disagree")
    elif full["unavailable_reason"] != "tool_name_missing":
        raise SequenceError(f"{seq['run_id']}: unnamed call without tool_name_missing")


def collect(
    streams: Iterable[tuple[str, Iterable[Any]]], run_ids: Sequence[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sequence rows and feature rows for exactly the manifest runs, both sorted.

    Mirrors ``feature_table.table_rows``: every streamed run must be in the
    manifest, none may stream twice and none may be missing.
    """

    return merge([records(streams, run_ids)], run_ids)


def records(
    streams: Iterable[tuple[str, Iterable[Any]]], wanted: Iterable[str]
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Per-run records of the given streams; rejects runs outside ``wanted``."""

    wanted = set(wanted)
    out = []
    for dataset, runs in streams:
        for run in runs:
            view = FeatureView(run)
            key = f"{dataset}:{view.id}"
            if key not in wanted:
                raise SequenceError(f"streamed run not in manifest: {key}")
            out.append(run_records(key, view))
    return out


def merge(
    parts: Iterable[Sequence[tuple[dict[str, Any], list[dict[str, Any]]]]],
    run_ids: Sequence[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Join per-source records, check manifest coverage, sort deterministically."""

    wanted = set(run_ids)
    seen: set[str] = set()
    sequences: list[dict[str, Any]] = []
    features: list[dict[str, Any]] = []
    for part in parts:
        for seq, rows in part:
            key = seq["run_id"]
            if key not in wanted:
                raise SequenceError(f"streamed run not in manifest: {key}")
            if key in seen:
                raise SequenceError(f"run streamed twice: {key}")
            seen.add(key)
            sequences.append(seq)
            features.extend(rows)
    missing = wanted - seen
    if missing:
        raise SequenceError(f"{len(missing)} manifest runs not streamed, e.g. {min(missing)}")
    sequences.sort(key=lambda r: r["run_id"])
    features.sort(key=lambda r: (r["run_id"], r["progress"]))
    return sequences, features


def validate(rows: Sequence[Mapping[str, Any]], run_ids: Sequence[str]) -> dict[str, Any]:
    """Row count, unique sorted keys, declared columns, N equals sequence length."""

    if len(rows) != len(run_ids):
        raise SequenceError(f"{len(rows)} rows != {len(run_ids)} runs")
    keys = [r["run_id"] for r in rows]
    if keys != sorted(keys) or len(set(keys)) != len(keys) or set(keys) != set(run_ids):
        raise SequenceError("rows are not unique, sorted and equal to the manifest runs")
    for row in rows:
        if tuple(row) != COLUMNS:
            raise SequenceError(f"undeclared or missing columns: {sorted(set(row) ^ set(COLUMNS))}")
        seq = row["placeholder_sequence"]
        if row["final_call_count"] != len(seq):
            raise SequenceError(f"{row['run_id']}: final_call_count != sequence length")
        if not isinstance(row["truncated"], bool):
            raise SequenceError(f"{row['run_id']}: truncated is not bool")
        check_first_occurrence(seq)
    return summary(rows)


def summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calls = [r["final_call_count"] for r in rows]
    ordered = sorted(calls)
    unnamed = [sum(k is None for k in r["placeholder_sequence"]) for r in rows]
    return {
        "rows": len(rows),
        "truncated_runs": sum(r["truncated"] for r in rows),
        "zero_call_runs": sum(n == 0 for n in calls),
        "total_calls": sum(calls),
        "max_final_call_count": max(calls, default=0),
        "median_final_call_count": ordered[len(ordered) // 2] if ordered else 0,
        "unnamed_calls": sum(unnamed),
        "runs_with_unnamed_call": sum(u > 0 for u in unnamed),
    }


def logical_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of canonical JSON lines ``[[column, value], ...]`` in ``COLUMNS`` order."""

    digest = hashlib.sha256()
    for row in rows:
        line = json.dumps([[name, row[name]] for name in COLUMNS],
                          separators=(",", ":"), ensure_ascii=True)
        digest.update(line.encode("ascii") + b"\n")
    return digest.hexdigest()


def arrow_table(rows: Sequence[Mapping[str, Any]]):
    import pyarrow as pa

    schema = pa.schema([
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("placeholder_sequence",
                 pa.list_(pa.field("item", pa.int32(), nullable=True)), nullable=False),
        pa.field("final_call_count", pa.int32(), nullable=False),
        pa.field("truncated", pa.bool_(), nullable=False),
    ])
    columns = {name: [row[name] for row in rows] for name in COLUMNS}
    return pa.Table.from_pydict(columns, schema=schema)


def write_parquet(rows: Sequence[Mapping[str, Any]], path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    pq.write_table(arrow_table(rows), path, **PARQUET_SETTINGS)
    data = Path(path).read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def read_parquet(path: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    if tuple(table.column_names) != COLUMNS:
        raise SequenceError(f"parquet columns {table.column_names} != declared")
    return table.to_pylist()
