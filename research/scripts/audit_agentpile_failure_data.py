"""Run Phase 0 mixed-outcome feasibility audit through AgentPile."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import agentpile as ap

from trace_slicing.agentpile_audit import audit_runs, evaluate_gate

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPEC = ROOT / "manifests/agentpile_failure_datasets.json"
DEFAULT_OUTPUT = ROOT / "reports/agentpile_failure_data_audit.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, default=DEFAULT_SPEC)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--datasets", help="comma-separated subset; default all non-conditional datasets")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1")

    spec = json.loads(args.spec.read_text())
    if ap.__version__ != spec["agentpile"]["version"]:
        raise SystemExit(f"AgentPile version mismatch: {ap.__version__}")
    declared = {row["name"]: row for row in spec["datasets"]}
    if args.datasets:
        names = args.datasets.split(",")
        unknown = sorted(set(names) - set(declared))
        if unknown:
            raise SystemExit(f"unknown datasets: {unknown}")
        selected = [declared[name] for name in names]
    else:
        selected = [row for row in spec["datasets"] if not row["status"].startswith("conditional")]

    plan = {
        "schema": "agentpile-failure-data-audit-plan/0.1",
        "agentpile_version": ap.__version__,
        "spec_sha256": hashlib.sha256(args.spec.read_bytes()).hexdigest(),
        "execute": args.execute,
        "limit": args.limit,
        "datasets": [row["name"] for row in selected],
    }
    plan_path = args.output.with_name(args.output.stem + "_plan.json")
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps(plan, sort_keys=True))
    if not args.execute:
        return

    summaries = []
    seen_fingerprints: dict[str, list[str]] = defaultdict(list)
    for row in selected:
        print(f"loading {row['name']}...", flush=True)
        runs = ap.load(row["name"], limit=args.limit, **row["options"])
        summary, fingerprints = audit_runs(row["name"], row["family"], runs)
        expected = row["source_revision"]
        summary["revision_matches_spec"] = all(
            revision.startswith(expected) or expected.startswith(revision)
            for revision in summary["source_revisions"]
        )
        summaries.append(summary)
        for fingerprint, task in fingerprints.items():
            seen_fingerprints[fingerprint].append(task)
        print(
            row["name"], summary["runs_used"],
            "mixed units", summary["mixed_model_task_units"], flush=True,
        )

    overlaps = [tasks for tasks in seen_fingerprints.values() if len({t.split(":", 1)[0] for t in tasks}) > 1]
    gate_spec = spec["gate"]
    output = {
        "schema": "agentpile-failure-data-audit/0.1",
        **plan,
        "summaries": summaries,
        "exact_cross_dataset_task_text_overlaps": overlaps,
        "gate": evaluate_gate(
            summaries,
            gate_spec["minimum_mixed_model_task_units_per_family"],
            gate_spec["minimum_families"],
        ),
    }
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output["gate"], sort_keys=True))


if __name__ == "__main__":
    main()
