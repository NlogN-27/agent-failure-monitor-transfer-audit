"""Run the Gate C family-independence and overlap audit.

Primary families: SWE, MCP, general assistant (English Omnilingual-GAIA2) and
computer use (Gelato OSWorld). AgentDojo and Terminal-Bench 2 are read as separate
sensitivity families.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

import agentpile as ap

from trace_slicing.agentpile_audit import primary_model
from trace_slicing.family_independence import (
    DECLARED_HARNESS,
    FamilyIndependenceAudit,
    RunIdentity,
    full_report,
)
from trace_slicing.gelato_osworld_adapter import REVISION as GELATO_REVISION
from trace_slicing.gelato_osworld_adapter import iter_runs as iter_gelato_runs
from trace_slicing.mcpmark_adapter import REVISION as MCP_REVISION
from trace_slicing.mcpmark_adapter import convert_run_dir, exclusion_reason, parse_run_path
from trace_slicing.omnilingual_gaia2_adapter import REVISION as OMNI_REVISION
from trace_slicing.omnilingual_gaia2_adapter import iter_runs
from trace_slicing.terminalbench_adapter import REVISION as TERMINAL_REVISION
from trace_slicing.terminalbench_adapter import iter_runs as iter_terminal_runs

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "manifests/agentpile_failure_datasets.json"
CACHE = ROOT / ".cache/huggingface/hub"
MCP_ROOT = (CACHE / "datasets--Jakumetsu--mcpmark-trajectory-log/snapshots" / MCP_REVISION
            / "mcpmark-v1-0905")
OMNI_SNAPSHOT = CACHE / "datasets--facebook--omnilingual-gaia2-results/snapshots" / OMNI_REVISION
TERMINAL_SNAPSHOT = (CACHE / "datasets--yoonholee--terminalbench-trajectories/snapshots"
                     / TERMINAL_REVISION)
GELATO_SNAPSHOT = (CACHE / "datasets--mlfoundations--gelato-osworld-agent-trajectories/snapshots"
                   / GELATO_REVISION)
OUTPUT = ROOT / "reports/family_independence_audit.json"
AGENTPILE_DATASETS = ("swe_rebench_openhands", "swe_gym_openhands", "swe_smith", "agentdojo")
ALL_DATASETS = AGENTPILE_DATASETS + ("mcpmark", "omnilingual_gaia2", "terminalbench2",
                                     "gelato_osworld")
_RUN_SUFFIX = re.compile(r"[-_]run_?\d+$")


def agentpile_runs(name: str, options: dict, limit: int | None) -> Iterator[tuple[Any, RunIdentity]]:
    for run in ap.load(name, limit=limit, **options):
        model = primary_model(run, name)
        task = run.task.get("id")
        config = None
        if name == "swe_gym_openhands":
            config = _RUN_SUFFIX.sub("", str(run.dataset.get("run_id") or ""))
        elif name == "agentdojo":
            config = f"{run.dataset.get('injection_task_id')}|{run.dataset.get('attack_type')}"
        yield run, RunIdentity(name, model, DECLARED_HARNESS[name], f"{model}|{task}", config)


def mcpmark_runs(limit: int | None) -> Iterator[tuple[Any, RunIdentity]]:
    paths = sorted(MCP_ROOT.glob("*/*/*/meta.json"))
    accepted = (p for p in paths
                if exclusion_reason(parse_run_path(p.parent, MCP_ROOT),
                                    json.loads(p.read_text())) is None)
    for meta_path in islice(accepted, limit):
        run = convert_run_dir(meta_path.parent, MCP_ROOT)
        meta = run.dataset["meta"]
        model = meta.get("actual_model_name") or meta.get("model_name") or "unknown"
        config = f"{meta.get('reasoning_effort')}|{meta.get('timeout')}"
        yield run, RunIdentity("mcpmark", str(model), DECLARED_HARNESS["mcpmark"],
                               run.dataset["unit_id"], config, run.dataset["service"])


def omnilingual_runs(limit: int | None) -> Iterator[tuple[Any, RunIdentity]]:
    paths = sorted((OMNI_SNAPSHOT / "data").glob("*__eng_Latn.parquet"))
    for run, row in islice(iter_runs(paths, root=OMNI_SNAPSHOT), limit):
        yield run, RunIdentity("omnilingual_gaia2", str(row.get("model")),
                               str(row.get("harness")), run.dataset["unit_id"])


def terminal_runs(limit: int | None) -> Iterator[tuple[Any, RunIdentity]]:
    """Strict unit = adapter ``agent|model|task``; duplicate trials already grouped."""

    paths = sorted((TERMINAL_SNAPSHOT / "data").glob("*.parquet"))
    for run, row in islice(iter_terminal_runs(paths, root=TERMINAL_SNAPSHOT), limit):
        yield run, RunIdentity("terminalbench2", str(row["model"]), str(row["agent"]),
                               run.dataset["unit_id"])


def gelato_runs(limit: int | None) -> Iterator[tuple[Any, RunIdentity]]:
    """Strict unit = adapter ``agent|domain|task UUID``; the agent directory is the model key."""

    for run, loc, _, _ in islice(iter_gelato_runs(GELATO_SNAPSHOT), limit):
        yield run, RunIdentity("gelato_osworld", loc.agent, DECLARED_HARNESS["gelato_osworld"],
                               run.dataset["unit_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--datasets", default=",".join(ALL_DATASETS))
    parser.add_argument("--limit", type=int, help="per-dataset run limit (smoke tests only)")
    args = parser.parse_args()
    names = args.datasets.split(",")
    unknown = sorted(set(names) - set(ALL_DATASETS))
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}")
    spec = json.loads(SPEC.read_text())
    if ap.__version__ != spec["agentpile"]["version"]:
        raise SystemExit(f"AgentPile version mismatch: {ap.__version__}")
    options = {row["name"]: row["options"] for row in spec["datasets"]}

    audit = FamilyIndependenceAudit()
    counts = {}
    for name in names:
        start = time.monotonic()
        if name in AGENTPILE_DATASETS:
            source = agentpile_runs(name, options[name], args.limit)
        elif name == "mcpmark":
            source = mcpmark_runs(args.limit)
        elif name == "terminalbench2":
            source = terminal_runs(args.limit)
        elif name == "gelato_osworld":
            source = gelato_runs(args.limit)
        else:
            source = omnilingual_runs(args.limit)
        seen = 0
        for run, identity in source:
            audit.add(run, identity)
            seen += 1
            if seen % 5000 == 0:
                print(f"{name}: {seen} runs", file=sys.stderr, flush=True)
        counts[name] = seen
        print(f"{name}: {seen} runs in {time.monotonic() - start:.0f}s", file=sys.stderr,
              flush=True)

    report = {
        "agentpile_version": ap.__version__,
        "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
        "revisions": {"mcpmark": MCP_REVISION, "omnilingual_gaia2": OMNI_REVISION,
                      "terminalbench2": TERMINAL_REVISION, "gelato_osworld": GELATO_REVISION},
        "datasets": names,
        "limit": args.limit,
        "runs_read": counts,
        **full_report(audit),
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "gate": report["gate"],
                      "computer_use": {k: (report["computer_use"] or {}).get(k) for k in (
                          "criteria", "strict_mixed_units", "harness_bug_runs",
                          "strict_mixed_units_without_harness_bug_runs", "agents")},
                      "mcp_primary_mixed_units": report["units"]["mcp_primary_mixed_units"]},
                     sort_keys=True))


if __name__ == "__main__":
    main()
