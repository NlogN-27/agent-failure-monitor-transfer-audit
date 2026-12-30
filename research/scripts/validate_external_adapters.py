"""Run Gate B full-corpus validation for both external adapters."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from agentpile import validate

from trace_slicing.gelato_osworld_adapter import REVISION as GELATO_REVISION
from trace_slicing.gelato_osworld_adapter import audit_conversion as audit_gelato
from trace_slicing.mcpmark_adapter import REVISION as MCP_REVISION
from trace_slicing.mcpmark_adapter import (
    MCPMarkAdapterError,
    convert_run_dir,
    exclusion_reason,
    parse_run_path,
)
from trace_slicing.omnilingual_gaia2_adapter import REVISION as OMNI_REVISION
from trace_slicing.omnilingual_gaia2_adapter import audit_conversion
from trace_slicing.terminalbench_adapter import REVISION as TERMINAL_REVISION
from trace_slicing.terminalbench_adapter import audit_conversion as audit_terminal

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/huggingface/hub"
MCP_SNAPSHOT = (
    CACHE
    / "datasets--Jakumetsu--mcpmark-trajectory-log"
    / "snapshots"
    / MCP_REVISION
)
MCP_ROOT = MCP_SNAPSHOT / "mcpmark-v1-0905"
OMNI_SNAPSHOT = (
    CACHE
    / "datasets--facebook--omnilingual-gaia2-results"
    / "snapshots"
    / OMNI_REVISION
)
TERMINAL_SNAPSHOT = (
    CACHE
    / "datasets--yoonholee--terminalbench-trajectories"
    / "snapshots"
    / TERMINAL_REVISION
)
GELATO_SNAPSHOT = (
    CACHE
    / "datasets--mlfoundations--gelato-osworld-agent-trajectories"
    / "snapshots"
    / GELATO_REVISION
)
OUTPUT = ROOT / "reports/external_adapter_full_validation.json"


def validate_mcpmark() -> dict:
    failures = Counter()
    outcomes = Counter()
    services = Counter()
    models = Counter()
    unit_outcomes: dict[str, list[bool]] = defaultdict(list)
    ids = Counter()
    events = Counter()
    accepted_meta = converted = 0

    for meta_path in sorted(MCP_ROOT.glob("*/*/*/meta.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text())
        identity = parse_run_path(run_dir, MCP_ROOT)
        if exclusion_reason(identity, meta) is not None:
            continue
        accepted_meta += 1
        try:
            run = convert_run_dir(run_dir, MCP_ROOT)
        except MCPMarkAdapterError as error:
            failures[error.reason] += 1
            continue
        problems = validate(run)
        if problems:
            failures["invalid_atif_after_conversion"] += 1
            continue
        converted += 1
        ids[run.id] += 1
        success = run.outcome["success"]
        outcomes["success" if success else "failure"] += 1
        unit_outcomes[run.dataset["unit_id"]].append(success)
        services[run.dataset["service"]] += 1
        models[run.dataset["model_slug"]] += 1
        events.update(event.kind for event in run.events())

    mixed = sum(any(values) and not all(values) for values in unit_outcomes.values())
    duplicates = sorted(run_id for run_id, count in ids.items() if count > 1)
    return {
        "revision": MCP_REVISION,
        "accepted_metadata_rows": accepted_meta,
        "converted_runs": converted,
        "adapter_failures": dict(failures),
        "duplicate_run_ids": len(duplicates),
        "outcomes": dict(outcomes),
        "model_task_units": len(unit_outcomes),
        "mixed_model_task_units": mixed,
        "services": dict(services),
        "models": len(models),
        "events": dict(events),
        "passed": accepted_meta == converted == 9652
        and not failures
        and not duplicates
        and mixed == 474,
    }


def validate_omnilingual() -> dict:
    paths = sorted((OMNI_SNAPSHOT / "data").glob("*__eng_Latn.parquet"))
    result = audit_conversion(paths, root=OMNI_SNAPSHOT, compare=True)
    result["passed"] = (
        result["runs_emitted"] == 11513
        and result["mixed_model_task_units"] == 1296
        and result["duplicate_run_ids"] == 0
        and result["source_mismatch_runs"] == 0
    )
    return result


def validate_terminalbench() -> dict:
    paths = sorted((TERMINAL_SNAPSHOT / "data").glob("*.parquet"))
    result = audit_terminal(paths, root=TERMINAL_SNAPSHOT, compare=True)
    result["passed"] = (
        result["runs_emitted"] == 29103
        and result["mixed_model_task_units"] == 1968
        and result["duplicate_run_ids"] == 0
        and not result["conflicting_duplicate_groups"]
        and result["source_mismatch_runs"] == 0
    )
    return result


def validate_gelato() -> dict:
    result = audit_gelato(GELATO_SNAPSHOT, compare=True)
    result["passed"] = (
        result["runs_emitted"] == 2166
        and result["mixed_model_task_units"] == 150
        and result["duplicate_run_ids"] == 0
        and result["source_mismatch_runs"] == 0
        and not result["exclusions"]
    )
    return result


def main() -> None:
    result = {
        "schema": "external-adapter-full-validation/0.3",
        "mcpmark": validate_mcpmark(),
        "omnilingual_gaia2": validate_omnilingual(),
        "terminalbench2": validate_terminalbench(),
        "gelato_osworld": validate_gelato(),
    }
    result["passed"] = all(
        result[name]["passed"]
        for name in ("mcpmark", "omnilingual_gaia2", "terminalbench2", "gelato_osworld")
    )
    OUTPUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "passed": result["passed"],
        "mcpmark": {
            key: result["mcpmark"][key]
            for key in ("accepted_metadata_rows", "converted_runs", "mixed_model_task_units", "adapter_failures", "passed")
        },
        "omnilingual_gaia2": {
            key: result["omnilingual_gaia2"][key]
            for key in ("runs_emitted", "mixed_model_task_units", "source_mismatch_runs", "passed")
        },
        "terminalbench2": {
            key: result["terminalbench2"][key]
            for key in (
                "runs_emitted",
                "mixed_model_task_units",
                "source_mismatch_runs",
                "passed",
            )
        },
        "gelato_osworld": {
            key: result["gelato_osworld"][key]
            for key in (
                "runs_emitted",
                "mixed_model_task_units",
                "source_mismatch_runs",
                "passed",
            )
        },
    }, sort_keys=True))


if __name__ == "__main__":
    main()
