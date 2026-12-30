"""Metadata-only feasibility audits for external repeated-run agent datasets."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

MCP_ALIASES = frozenset({"k2", "k2-0905"})
MCP_INFRA_MARKERS = (
    "api",
    "error code",
    "litellm",
    "timed out",
    "timeout",
)


def is_mcp_infrastructure_error(message: Any) -> bool:
    """Classify only explicit API and timeout failures as infrastructure errors."""

    if not isinstance(message, str) or not message:
        return False
    lowered = message.casefold()
    return any(marker in lowered for marker in MCP_INFRA_MARKERS)


def _mixed(units: dict[tuple[str, str], list[bool]]) -> int:
    return sum(any(values) and not all(values) for values in units.values())


def audit_mcpmark(root: Path) -> dict[str, Any]:
    """Audit downloaded MCPMark meta.json files without reading trajectories."""

    raw = kept = aliases = infrastructure = 0
    outcomes = Counter()
    units: dict[tuple[str, str], list[bool]] = defaultdict(list)
    services = Counter()
    models = Counter()
    run_counts = Counter()

    for path in root.glob("**/meta.json"):
        raw += 1
        parts = path.relative_to(root).parts
        if len(parts) != 4:
            raise ValueError(f"unexpected MCPMark path: {path}")
        model_service, run_name, task_dir, _ = parts
        model_slug, separator, service = model_service.partition("__")
        if not separator:
            raise ValueError(f"missing model/service delimiter: {path}")
        if model_slug in MCP_ALIASES:
            aliases += 1
            continue
        row = json.loads(path.read_text())
        result = row.get("execution_result") or {}
        if is_mcp_infrastructure_error(result.get("error_message")):
            infrastructure += 1
            continue
        success = result.get("success")
        if not isinstance(success, bool):
            continue
        kept += 1
        task = task_dir
        unit = (model_service, task)
        units[unit].append(success)
        outcomes["success" if success else "failure"] += 1
        services[service] += 1
        models[model_slug] += 1
        run_counts[run_name] += 1

    return {
        "dataset": "mcpmark",
        "raw_meta_files": raw,
        "dropped_alias_rows": aliases,
        "dropped_api_timeout_rows": infrastructure,
        "rows_used": kept,
        "outcomes": dict(outcomes),
        "model_task_units": len(units),
        "mixed_model_task_units": _mixed(units),
        "unit_run_counts": dict(Counter(len(values) for values in units.values())),
        "services": dict(services),
        "models": len(models),
        "run_names": dict(run_counts),
        "task_identity": "directory name; meta task_name retained separately by adapter",
        "infrastructure_filter": list(MCP_INFRA_MARKERS),
    }


def audit_omnilingual(parquet_paths: Iterable[Path]) -> dict[str, Any]:
    """Audit English Omnilingual-GAIA2 rows with published traces."""

    import pyarrow.parquet as pq

    rows = kept = 0
    units: dict[tuple[str, str], list[bool]] = defaultdict(list)
    outcomes = Counter()
    submissions = Counter()
    for path in parquet_paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(
            columns=["submission", "scenario_id", "run", "success", "trace_published"]
        ):
            for row in batch.to_pylist():
                rows += 1
                if not row["trace_published"] or not isinstance(row["success"], bool):
                    continue
                kept += 1
                submission = str(row["submission"])
                units[(submission, str(row["scenario_id"]))].append(row["success"])
                outcomes["success" if row["success"] else "failure"] += 1
                submissions[submission] += 1
    return {
        "dataset": "omnilingual_gaia2",
        "language": "eng_Latn",
        "files": len(list(parquet_paths)) if not isinstance(parquet_paths, list) else len(parquet_paths),
        "rows_seen": rows,
        "rows_with_published_traces": kept,
        "outcomes": dict(outcomes),
        "model_task_units": len(units),
        "mixed_model_task_units": _mixed(units),
        "unit_run_counts": dict(Counter(len(values) for values in units.values())),
        "submissions": dict(submissions),
    }


def tree_sha256(paths: Iterable[Path], root: Path) -> str:
    """Hash relative paths and bytes in stable order for an acquired subset."""

    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()
