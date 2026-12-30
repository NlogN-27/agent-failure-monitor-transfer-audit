"""Build the Gate D preparation manifest from the final family-independence loaders.

Streams every accepted primary run (SWE, MCP, general assistant, computer use)
through the loaders and strict identities of ``audit_family_independence.py``,
keeps only content-free metadata, and writes the manifest plus a sibling
``.sha256`` of its canonical bytes. Sensitivity families are listed from the
audit report and never streamed into folds.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import agentpile as ap

from trace_slicing.experiment_manifest import (
    PRIMARY_FAMILIES,
    RunRecord,
    build_manifest,
    canonical_json,
)
from trace_slicing.external_dataset_audit import tree_sha256
from trace_slicing.family_independence import (
    DATASET_FAMILY,
    HARNESS_BUG_MARKER,
    content_text,
    normalize_model,
)
from trace_slicing.structural_features import INTENDED_PRIMARY_FEATURES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "manifests/failure_transfer_dataset_manifest.json"
AUDIT_REPORT = ROOT / "reports/family_independence_audit.json"
AGENTPILE_CACHE = Path.home() / ".cache/agentpile"

PRIMARY_DATASETS = ("swe_rebench_openhands", "swe_gym_openhands", "swe_smith", "mcpmark",
                    "omnilingual_gaia2", "gelato_osworld")
SENSITIVITY_DATASETS = ("agentdojo", "terminalbench2")
EXPECTED = {
    "runs_by_dataset": {"swe_rebench_openhands": 67074, "swe_gym_openhands": 6055,
                        "swe_smith": 9116, "mcpmark": 9652, "omnilingual_gaia2": 11513,
                        "gelato_osworld": 2166},
    "strict_mixed_units_by_family": {"swe": 2205, "mcp": 462, "general_assistant": 1296,
                                     "computer_use": 150},
}
CODE_FILES = {
    "adapters": ["src/trace_slicing/mcpmark_adapter.py",
                 "src/trace_slicing/omnilingual_gaia2_adapter.py",
                 "src/trace_slicing/gelato_osworld_adapter.py",
                 "src/trace_slicing/terminalbench_adapter.py",
                 "src/trace_slicing/external_dataset_audit.py",
                 "src/trace_slicing/agentpile_audit.py"],
    "features": ["src/trace_slicing/structural_features.py"],
    "independence": ["src/trace_slicing/family_independence.py",
                     "scripts/audit_family_independence.py"],
    "manifest": ["src/trace_slicing/experiment_manifest.py",
                 "scripts/build_failure_transfer_manifest.py"],
}
EXCLUSION_POLICIES = {
    "swe_rebench_openhands": "AgentPile reader; runs with non-boolean resolved or no task ID "
    "dropped (none at the pinned revision)",
    "swe_gym_openhands": "AgentPile reader; same rule; strict unit adds the run_id "
    "configuration with the trailing run index removed",
    "swe_smith": "AgentPile native structured-call rows only; same rule",
    "mcpmark": "model aliases k2/k2-0905, explicit API/timeout errors and missing outcomes "
    "excluded; strict unit adds reasoning_effort|timeout",
    "omnilingual_gaia2": "English only, trace_published, boolean success, parseable events; "
    "truncated traces kept and flagged",
    "gelato_osworld": "adapter exclusions (bad path, unparseable result/trajectory); "
    "harness-bug, status-only and step-gap runs kept and flagged, never filtered",
    "agentdojo": "sensitivity only: 0 strict mixed units (attack configurations differ)",
    "terminalbench2": "sensitivity only: failed predeclared independence from SWE",
    "general": "no post-hoc filtering; flags are for declared sensitivity analyses only",
}


def _load_audit_module() -> Any:
    path = ROOT / "scripts/audit_family_independence.py"
    spec = importlib.util.spec_from_file_location("audit_family_independence", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data_files(root: Path) -> list[Path]:
    """Source files under a cache root, excluding HF bookkeeping and locks."""

    return [p for p in root.rglob("*")
            if p.is_file() and ".cache" not in p.relative_to(root).parts
            and not p.name.endswith(".lock")]


def subset_hashes(audit: Any, spec: dict) -> dict[str, Any]:
    revisions = {row["name"]: row["source_revision"] for row in spec["datasets"]}
    roots = {name: AGENTPILE_CACHE / name for name in ("swe_rebench_openhands",
                                                       "swe_gym_openhands", "swe_smith",
                                                       "agentdojo")}
    roots |= {"mcpmark": audit.MCP_ROOT.parent, "omnilingual_gaia2": audit.OMNI_SNAPSHOT,
              "terminalbench2": audit.TERMINAL_SNAPSHOT, "gelato_osworld": audit.GELATO_SNAPSHOT}
    full = {"mcpmark": audit.MCP_REVISION, "omnilingual_gaia2": audit.OMNI_REVISION,
            "terminalbench2": audit.TERMINAL_REVISION, "gelato_osworld": audit.GELATO_REVISION}
    out = {}
    for name, root in sorted(roots.items()):
        if name in full:
            revision = full[name]
        else:
            pinned = sorted(p.name for p in root.iterdir() if p.is_dir()
                            and p.name.startswith(revisions[name]))
            if len(pinned) != 1:
                raise SystemExit(f"{name}: expected one cached revision, found {pinned}")
            revision, root = pinned[0], root / pinned[0]
        files = data_files(root)
        out[name] = {"revision": revision, "files": len(files),
                     "bytes": sum(p.stat().st_size for p in files),
                     "tree_sha256": tree_sha256(files, root),
                     "family": DATASET_FAMILY[name],
                     "role": "primary" if name in PRIMARY_DATASETS else "sensitivity"}
    return out


def flags_for(run: Any, identity: Any, events: list[Any]) -> dict[str, Any]:
    dataset = identity.dataset
    family = DATASET_FAMILY[dataset]
    if family == "swe":
        return {"swe_source": dataset}
    if family == "mcp":
        return {"mcp_service": identity.service, "mcp_config": identity.config}
    if family == "general_assistant":
        return {"events_truncated": bool(run.dataset.get("events_truncated"))}
    forms = run.dataset.get("item_forms") or {}
    return {
        "harness_bug": any(e.kind == "result" and HARNESS_BUG_MARKER in content_text(e.content)
                           for e in events),
        "status_only": not forms.get("call"),
        "step_counter_gap": ((run.dataset.get("step_counter") or {}).get("gaps") or 0) > 0,
    }


def stream_records(audit: Any, options: dict, limit: int | None) -> list[RunRecord]:
    records = []
    for name in PRIMARY_DATASETS:
        start = time.monotonic()
        if name in audit.AGENTPILE_DATASETS:
            source = audit.agentpile_runs(name, options[name], limit)
        elif name == "mcpmark":
            source = audit.mcpmark_runs(limit)
        elif name == "omnilingual_gaia2":
            source = audit.omnilingual_runs(limit)
        else:
            source = audit.gelato_runs(limit)
        count = 0
        for run, identity in source:
            success, task = run.outcome.get("success"), run.task.get("id")
            if not isinstance(success, bool) or task is None:
                continue
            events = list(run.events()) if DATASET_FAMILY[name] == "computer_use" else []
            unit = identity.unit_id if identity.config is None else (
                f"{identity.unit_id}|{identity.config}")
            records.append(RunRecord(
                run_id=f"{name}:{run.id}", dataset=name, family=DATASET_FAMILY[name],
                unit_id=f"{name}:{unit}", model_key=normalize_model(identity.model),
                task_node=f"{name}:{task}", success=success,
                flags=flags_for(run, identity, events)))
            count += 1
        print(f"{name}: {count} runs in {time.monotonic() - start:.0f}s", file=sys.stderr,
              flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, help="smoke test only; count checks will fail")
    parser.add_argument("--skip-subset-hashes", action="store_true", help="smoke test only")
    args = parser.parse_args()
    audit = _load_audit_module()
    spec = json.loads(audit.SPEC.read_text())
    if ap.__version__ != spec["agentpile"]["version"]:
        raise SystemExit(f"AgentPile version mismatch: {ap.__version__}")
    report = json.loads(AUDIT_REPORT.read_text())
    if report["primary_families"] != list(PRIMARY_FAMILIES) or not report["gate"]["passed"]:
        raise SystemExit("family-independence report is not the passing four-family audit")

    records = stream_records(audit, {r["name"]: r["options"] for r in spec["datasets"]},
                             args.limit)
    expected = EXPECTED
    if args.limit is not None:
        expected = {"runs_by_dataset": {}, "strict_mixed_units_by_family": {}}
    provenance = {
        "agentpile": spec["agentpile"],
        "agentpile_spec_sha256": file_sha256(audit.SPEC),
        "family_independence_report_sha256": file_sha256(AUDIT_REPORT),
        "family_independence_gate": report["gate"]["criteria"],
        "source_revisions": {row["name"]: row["source_revision"] for row in spec["datasets"]}
        | report["revisions"],
        "acquired_subsets": {} if args.skip_subset_hashes else subset_hashes(audit, spec),
        "code_sha256": {group: {p: file_sha256(ROOT / p) for p in paths}
                        for group, paths in CODE_FILES.items()},
        "intended_primary_features": list(INTENDED_PRIMARY_FEATURES),
        "exclusion_policies": EXCLUSION_POLICIES,
        "sensitivity": {
            "datasets": list(SENSITIVITY_DATASETS),
            "in_folds": False,
            "reasons": report["sensitivity"]["reasons"],
            "units": report["sensitivity"]["units"],
        },
        "content_policy": "metadata only: identifiers, booleans, partitions and declared "
        "flags; no task, message, tool, argument or output text",
    }
    if args.limit is not None:
        from trace_slicing import experiment_manifest as em

        em.cluster_index = lambda clusters, nodes: {n: em.cluster_id_of([n]) for n in nodes}
    manifest = build_manifest(records, report["clusters"], expected, provenance)
    text = canonical_json(manifest)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    args.output.write_text(text, encoding="utf-8")
    args.output.with_name(args.output.name + ".sha256").write_text(
        f"{digest}  {args.output.name}\n")
    print(json.dumps({"output": str(args.output), "sha256": digest, "rows": len(records),
                      "families": {f: {k: v[k] for k in ("runs", "strict_mixed_units",
                                                          "clusters")}
                                   for f, v in manifest["summary"]["family"].items()}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
