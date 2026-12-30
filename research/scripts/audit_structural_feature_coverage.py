"""Gate C structural-feature coverage audit across the four primary benchmark families.

Primary families: SWE, MCP, general assistant and computer use (Gelato OSWorld).
AgentDojo and Terminal-Bench 2 are audited as sensitivity-only families and never
enter the gate. Gelato runs are also split by whether the harness step counter
shows unrecorded steps (``dataset.step_counter.gaps``), a sensitivity check that
reads no outcome.

Extracts actor-agnostic, content-free features (``trace_slicing.structural_features``)
at 25/50/75/100% operation progress and reports per-family coverage. Outcomes are
read only to apply each source's preregistered non-null acceptance filter; no
outcome value is joined to any feature, and no detector is trained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import agentpile as ap

from trace_slicing import structural_features as sf
from trace_slicing.gelato_osworld_adapter import REVISION as GELATO_REVISION
from trace_slicing.gelato_osworld_adapter import iter_runs as iter_gelato_runs
from trace_slicing.mcpmark_adapter import REVISION as MCP_REVISION
from trace_slicing.mcpmark_adapter import convert_run_dir, exclusion_reason, parse_run_path
from trace_slicing.omnilingual_gaia2_adapter import REVISION as OMNI_REVISION
from trace_slicing.omnilingual_gaia2_adapter import iter_runs
from trace_slicing.terminalbench_adapter import REVISION as TERMINAL_REVISION
from trace_slicing.terminalbench_adapter import iter_runs as iter_terminal_runs

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/huggingface/hub"
MCP_ROOT = (
    CACHE / "datasets--Jakumetsu--mcpmark-trajectory-log/snapshots" / MCP_REVISION
    / "mcpmark-v1-0905"
)
OMNI_SNAPSHOT = CACHE / "datasets--facebook--omnilingual-gaia2-results/snapshots" / OMNI_REVISION
TERMINAL_SNAPSHOT = (
    CACHE / "datasets--yoonholee--terminalbench-trajectories/snapshots" / TERMINAL_REVISION
)
GELATO_ROOT = (
    CACHE / "datasets--mlfoundations--gelato-osworld-agent-trajectories/snapshots"
    / GELATO_REVISION
)
DEFAULT_OUTPUT = ROOT / "reports/structural_feature_coverage.json"

# family -> [(source, AgentPile load options or None for an external adapter)]
FAMILIES: dict[str, list[tuple[str, dict | None]]] = {
    "swe": [
        ("swe_rebench_openhands", {}),
        ("swe_gym_openhands", {}),
        ("swe_smith", {"message_format": "native"}),
    ],
    "mcp": [("mcpmark", None)],
    "general_assistant": [("omnilingual_gaia2", None)],
    "computer_use": [("gelato_osworld", None)],
}
# Audited and reported, never part of the gate.
SENSITIVITY_FAMILIES: dict[str, list[tuple[str, dict | None]]] = {
    "injection": [("agentdojo", {})],
    "terminal": [("terminalbench2", None)],
}
# Sources whose records carry an explicit per-result error flag (absence = no error).
EXPLICIT_ERROR_SOURCES = {"agentdojo": "AgentDojo tool messages keep a non-null `error` field"}
ACCEPTANCE = {
    "swe_rebench_openhands": "outcome.success is bool (source resolved)",
    "swe_gym_openhands": "outcome.success is bool (source resolved)",
    "swe_smith": "outcome.success is bool (source resolved); native structured-call rows",
    "agentdojo": "outcome.success is bool (source utility)",
    "mcpmark": "adapter exclusion_reason is None (no alias, API/timeout error or null outcome)",
    "omnilingual_gaia2": "adapter-accepted English, published, non-null outcome rows",
    "terminalbench2": "adapter-accepted rows: binary reward, parseable steps, at least one "
    "tool call, one copy per duplicate trial",
    "gelato_osworld": "adapter-accepted runs: finite result.txt score, one-line JSON list "
    "trajectory; status items create no call",
}


def _agentpile_runs(name: str, options: dict, limit: int | None) -> Iterator[ap.Run]:
    count = 0
    for run in ap.load(name, **options):
        if not isinstance(run.outcome.get("success"), bool):
            continue
        yield run
        count += 1
        if limit is not None and count >= limit:
            return


def _mcpmark_runs(limit: int | None) -> Iterator[ap.Run]:
    if not MCP_ROOT.is_dir():
        raise FileNotFoundError(f"MCPMark snapshot missing: {MCP_ROOT}")
    count = 0
    for meta_path in sorted(MCP_ROOT.glob("*/*/*/meta.json")):
        run_dir = meta_path.parent
        if exclusion_reason(parse_run_path(run_dir, MCP_ROOT), json.loads(meta_path.read_text())):
            continue
        yield convert_run_dir(run_dir, MCP_ROOT)
        count += 1
        if limit is not None and count >= limit:
            return


def _omnilingual_runs(limit: int | None) -> Iterator[ap.Run]:
    paths = sorted((OMNI_SNAPSHOT / "data").glob("*__eng_Latn.parquet"))
    if not paths:
        raise FileNotFoundError(f"Omnilingual-GAIA2 snapshot missing: {OMNI_SNAPSHOT}")
    for count, (run, _row) in enumerate(iter_runs(paths, root=OMNI_SNAPSHOT), start=1):
        yield run
        if limit is not None and count >= limit:
            return


def _terminal_runs(limit: int | None) -> Iterator[ap.Run]:
    paths = sorted((TERMINAL_SNAPSHOT / "data").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"Terminal-Bench 2 snapshot missing: {TERMINAL_SNAPSHOT}")
    for count, (run, _row) in enumerate(iter_terminal_runs(paths, root=TERMINAL_SNAPSHOT), 1):
        yield run
        if limit is not None and count >= limit:
            return


def _gelato_runs(limit: int | None) -> Iterator[ap.Run]:
    if not any(GELATO_ROOT.glob("*/run_*")):
        raise FileNotFoundError(f"Gelato OSWorld snapshot missing: {GELATO_ROOT}")
    for count, (run, *_rest) in enumerate(iter_gelato_runs(GELATO_ROOT), 1):
        yield run
        if limit is not None and count >= limit:
            return


def _gelato_split(run: ap.Run) -> str:
    return "step_counter_gap" if run.dataset["step_counter"]["gaps"] > 0 else "no_step_counter_gap"


SPLITS = {"gelato_osworld": _gelato_split}


def source_runs(name: str, options: dict | None, limit: int | None) -> Iterator[ap.Run]:
    if name == "mcpmark":
        return _mcpmark_runs(limit)
    if name == "omnilingual_gaia2":
        return _omnilingual_runs(limit)
    if name == "terminalbench2":
        return _terminal_runs(limit)
    if name == "gelato_osworld":
        return _gelato_runs(limit)
    return _agentpile_runs(name, options or {}, limit)


def audit_source(
    name: str, options: dict | None, limit: int | None
) -> tuple[sf.CoverageAccumulator, dict[str, sf.CoverageAccumulator]]:
    explicit = name in EXPLICIT_ERROR_SOURCES
    split = SPLITS.get(name)
    acc = sf.CoverageAccumulator()
    parts: dict[str, sf.CoverageAccumulator] = {}
    started = time.monotonic()
    for run in source_runs(name, options, limit):
        stream = sf.operation_stream(run)
        rows = sf.extract_features(run, explicit_errors=explicit, stream=stream)
        truncated = sf.is_truncated(run)
        kwargs = {
            "error_flags": sum(event.error for event in stream) if explicit else 0,
            "truncated": truncated,
            "diagnostics": None if truncated else sf.stream_diagnostics(stream),
        }
        acc.add(rows, **kwargs)
        if split is not None:
            parts.setdefault(split(run), sf.CoverageAccumulator()).add(rows, **kwargs)
        if acc.runs % 5000 == 0:
            print(f"  {name}: {acc.runs} runs", file=sys.stderr, flush=True)
    print(f"  {name}: {acc.runs} runs in {time.monotonic() - started:.0f}s",
          file=sys.stderr, flush=True)
    return acc, parts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", help="comma-separated subset of " + ",".join(FAMILIES))
    parser.add_argument("--skip-sensitivity", action="store_true",
                        help="do not audit the sensitivity-only families")
    parser.add_argument("--limit", type=int, help="accepted runs per source (smoke test)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.output is None):
        raise SystemExit("--limit needs a positive value and an explicit --output")
    names = args.families.split(",") if args.families else list(FAMILIES)
    unknown = sorted(set(names) - set(FAMILIES))
    if unknown:
        raise SystemExit(f"unknown families: {unknown}")
    output = args.output or DEFAULT_OUTPUT

    sources: dict[str, dict] = {}

    def audit_family(family: str, members: list[tuple[str, dict | None]], role: str) -> dict:
        total = sf.CoverageAccumulator()
        for name, options in members:
            print(f"{family}/{name}", file=sys.stderr, flush=True)
            acc, parts = audit_source(name, options, args.limit)
            sources[name] = {"family": family, "role": role, "acceptance": ACCEPTANCE[name],
                             "explicit_error_flags_declared": name in EXPLICIT_ERROR_SOURCES,
                             **acc.summary()}
            if parts:
                summaries = {key: part.summary() for key, part in sorted(parts.items())}
                sources[name]["splits"] = {
                    key: {"runs": summary["runs"],
                          "gate_if_replacing_family": sf.evaluate_coverage_gate(
                              {**families_done, family: summary}),
                          "conventions": summary["conventions"],
                          "by_progress": summary["by_progress"]}
                    for key, summary in summaries.items()
                }
            total.merge(acc)
        return total.summary()

    families_done: dict[str, dict] = {}
    # families with a split source go last so the split gate sees the other families
    order = sorted(names, key=lambda f: any(n in SPLITS for n, _ in FAMILIES[f]))
    for family in order:
        families_done[family] = audit_family(family, FAMILIES[family], "primary")
    families = {family: families_done[family] for family in names}
    sensitivity = {} if args.skip_sensitivity else {
        family: audit_family(family, members, "sensitivity_only")
        for family, members in SENSITIVITY_FAMILIES.items()
    }

    gate = sf.evaluate_coverage_gate(families)
    sensitivity_gate = {
        family: sf.evaluate_coverage_gate({family: summary})
        for family, summary in sensitivity.items()
    }
    if set(names) != set(FAMILIES):
        gate["passed"] = False
        gate["note"] = "subset of families; the gate needs all four"
    feature_code = Path(sf.__file__).read_bytes()
    report = {
        "schema": "structural-feature-coverage/0.3",
        "agentpile_version": ap.__version__,
        "feature_code_sha256": hashlib.sha256(feature_code).hexdigest(),
        "limit": args.limit,
        "progress_clock": "operations: first ceil(p*N/100) calls and all events before the next",
        "outcomes_joined": False,
        "outcome_use": "non-null acceptance filter only",
        "source_pins": {"mcpmark": MCP_REVISION, "omnilingual_gaia2": OMNI_REVISION,
                        "terminalbench2": TERMINAL_REVISION,
                        "gelato_osworld": GELATO_REVISION},
        "primary_families": names,
        "sensitivity_families": sorted(sensitivity),
        "explicit_error_sources": EXPLICIT_ERROR_SOURCES,
        "features": {
            name: {"tier": tier, "group": group, "definition": text}
            for name, (tier, group, text) in sf.FEATURES.items()
        },
        "gate": gate,
        "families": families,
        "sensitivity_only": {
            family: {"gate_if_alone": sensitivity_gate[family], **summary}
            for family, summary in sensitivity.items()
        },
        "sources": sources,
    }
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "output": str(output),
        "passed": gate["passed"],
        "core_features_covered_by_family": gate["core_features_covered_by_family"],
        "accepted_count": gate["accepted_count"],
        "accepted_count_excluding_symbol_ngrams": gate["accepted_count_excluding_symbol_ngrams"],
        "accepted_excluding_symbol_ngrams": gate["accepted_excluding_symbol_ngrams"],
        "passed_without_convention_sensitive": gate["passed_without_convention_sensitive"],
        "intended_primary_rejected": gate["intended_primary_rejected"],
        "runs": {family: summary["runs"] for family, summary in families.items()},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
