"""Immutable structural feature table for Gate D.

One row per ``(run_id, progress)`` for progress 25/50/75/100. Columns are fixed
by ``COLUMNS``: ``run_id``, ``progress``, the intended primary structural
features (nullable float64, in ``INTENDED_PRIMARY_FEATURES`` order) and one
enumerated ``unavailable_reason``. Nothing else is written.

Data path
    * ``load_run_ids`` reads only the ``run_id`` column of the dataset manifest
      after checking its SHA-256; every other column is dropped by position.
    * Runs are read through ``source_identity_probe.FeatureView`` (events,
      steps and the truncation flag only).
    * ``table_rows`` returns rows sorted by ``(run_id, progress)``.

Hashes
    ``logical_sha256`` hashes a canonical JSON-lines stream of the rows (keys
    in ``COLUMNS`` order, floats as ``repr``), independent of the Parquet
    encoding. The Parquet file is written with fixed settings and its physical
    hash is recorded separately.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from . import structural_features as sf
from .source_identity_probe import EXPECTED_MANIFEST_SHA256, FeatureView, ManifestError

FEATURES = sf.INTENDED_PRIMARY_FEATURES
PROGRESS_LEVELS = sf.PROGRESS_LEVELS
REASONS = ("trace_truncated", "tool_name_missing")
COLUMNS = ("run_id", "progress", *FEATURES, "unavailable_reason")
EXPECTED_FEATURE_CODE_SHA256 = (
    "a03c442f3f42176bc9a5aa482262e6872d82bcc0170a0903d5469c9e269d5057")
PARQUET_SETTINGS = {
    "compression": "zstd",
    "compression_level": 9,
    "use_dictionary": False,
    "write_statistics": True,
    "data_page_version": "2.0",
    "version": "2.6",
    "row_group_size": 65536,
}


class TableError(ValueError):
    """A table invariant failed."""


def load_run_ids(
    path: Path, *, expected_sha256: str | None = EXPECTED_MANIFEST_SHA256
) -> tuple[list[str], str]:
    """Manifest run ids (only that column) and the manifest SHA-256."""

    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ManifestError(f"manifest sha256 {digest} != pinned {expected_sha256}")
    manifest = json.loads(data)
    position = manifest["runs"]["columns"].index("run_id")
    ids = [row[position] for row in manifest["runs"]["rows"]]
    del manifest, data
    if len(set(ids)) != len(ids):
        raise ManifestError("duplicate run ids in manifest")
    return ids, digest


def run_rows(run_id: str, run: Any) -> list[dict[str, Any]]:
    """The four progress rows of one run."""

    view = run if isinstance(run, FeatureView) else FeatureView(run)
    rows = []
    for row in sf.extract_features(view, progress_levels=PROGRESS_LEVELS):
        values = {name: row.core.get(name) for name in FEATURES}
        reasons = {row.unavailable[name] for name, value in values.items() if value is None}
        if len(reasons) > 1 or not reasons <= set(REASONS):
            raise TableError(f"{run_id}@{row.progress}: unexpected reasons {sorted(reasons)}")
        out = {"run_id": run_id, "progress": row.progress}
        out.update({name: None if v is None else float(v) for name, v in values.items()})
        out["unavailable_reason"] = next(iter(reasons), None)
        rows.append(out)
    return rows


def table_rows(
    streams: Iterable[tuple[str, Iterable[Any]]], run_ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Rows for exactly the manifest runs, keyed ``<dataset>:<run id>``, sorted."""

    wanted = set(run_ids)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for dataset, runs in streams:
        for run in runs:
            view = FeatureView(run)
            key = f"{dataset}:{view.id}"
            if key not in wanted:
                raise TableError(f"streamed run not in manifest: {key}")
            if key in seen:
                raise TableError(f"run streamed twice: {key}")
            seen.add(key)
            rows.extend(run_rows(key, view))
    missing = wanted - seen
    if missing:
        raise TableError(f"{len(missing)} manifest runs not streamed, e.g. {min(missing)}")
    rows.sort(key=lambda r: (r["run_id"], r["progress"]))
    return rows


def _canonical(value: Any) -> Any:
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableError(f"non-finite value {value!r}")
        return repr(value)
    return value


def logical_sha256(rows: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of canonical JSON lines, keys in ``COLUMNS`` order."""

    digest = hashlib.sha256()
    for row in rows:
        line = json.dumps([[name, _canonical(row[name])] for name in COLUMNS],
                          separators=(",", ":"), ensure_ascii=True)
        digest.update(line.encode("ascii") + b"\n")
    return digest.hexdigest()


def validate(rows: Sequence[Mapping[str, Any]], run_ids: Sequence[str]) -> dict[str, Any]:
    """Row count, key uniqueness, order, coverage of every run at every level, columns."""

    expected = len(run_ids) * len(PROGRESS_LEVELS)
    if len(rows) != expected:
        raise TableError(f"{len(rows)} rows != {expected}")
    keys = [(r["run_id"], r["progress"]) for r in rows]
    if keys != sorted(keys) or len(set(keys)) != len(keys):
        raise TableError("rows are not unique and sorted by (run_id, progress)")
    for row in rows:
        if tuple(row) != COLUMNS:
            raise TableError(f"undeclared or missing columns: {sorted(set(row) ^ set(COLUMNS))}")
    per_level = Counter(r["progress"] for r in rows)
    ids = set(run_ids)
    for level in PROGRESS_LEVELS:
        level_ids = {r["run_id"] for r in rows if r["progress"] == level}
        if per_level[level] != len(run_ids) or level_ids != ids:
            raise TableError(f"progress {level} does not hold every manifest run exactly once")
    return {"rows": len(rows), "runs": len(run_ids), "rows_by_progress": {
        str(level): per_level[level] for level in PROGRESS_LEVELS}}


def null_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out = {str(level): dict.fromkeys(FEATURES, 0) for level in PROGRESS_LEVELS}
    for row in rows:
        level = out[str(row["progress"])]
        for name in FEATURES:
            level[name] += row[name] is None
    return out


def reason_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = {str(level): Counter() for level in PROGRESS_LEVELS}
    for row in rows:
        out[str(row["progress"])][row["unavailable_reason"] or "none"] += 1
    return {level: dict(sorted(c.items())) for level, c in out.items()}


def expected_null_counts(
    coverage: Mapping[str, Any], families: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Per-level null counts implied by the coverage report: runs - defined, summed."""

    out = {str(level): dict.fromkeys(FEATURES, 0) for level in PROGRESS_LEVELS}
    for family in families:
        summary = coverage["families"][family]
        for level in out:
            for name in FEATURES:
                stat = summary["by_progress"][level][name]
                out[level][name] += summary["runs"] - stat["defined"]
    return out


def arrow_table(rows: Sequence[Mapping[str, Any]]):
    import pyarrow as pa

    fields = [pa.field("run_id", pa.string(), nullable=False),
              pa.field("progress", pa.int16(), nullable=False)]
    fields += [pa.field(name, pa.float64(), nullable=True) for name in FEATURES]
    fields.append(pa.field("unavailable_reason", pa.string(), nullable=True))
    schema = pa.schema(fields)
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
        raise TableError(f"parquet columns {table.column_names} != declared")
    return table.to_pylist()
