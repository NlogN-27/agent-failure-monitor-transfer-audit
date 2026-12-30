"""Target-assisted canonical-path comparator (NOT zero-target).

Following the reviewed canonical-path-adherence baseline: for each target task,
the consensus tool set is every raw tool name used by more than half of the
reference traces, where the references are successful target-family traces of
the same task from OTHER normalized model/agent keys. A run needs at least
``MIN_REFERENCES`` references to be eligible. Its failure-risk score is
``1 - Jaccard(tools used in its 75% prefix, consensus set)``.

This comparator reads raw tool names and target outcomes; it is reported
separately and never enters zero-target results or branch decisions. Raw names
stay in memory and are never written.

Choices fixed before results (also in the clarification record):
* task key: ``<dataset>:<service or domain>/<task id>`` for MCPMark and Gelato,
  ``<dataset>:<task id>`` otherwise (exact source task, no cross-dataset merge);
* references are successful runs complete at 100% progress; the scored run must
  be complete at 75%; its prefix uses the operation clock (first
  ``ceil(0.75 * N)`` calls);
* calls with no source name are left out of every name set;
* ``Jaccard(empty, empty) = 1``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import structural_features as sf

THRESHOLD = 0.5
MIN_REFERENCES = 3
PROGRESS = 75
LABEL = "target-assisted canonical-path adherence (uses target outcomes; not zero-target)"


@dataclass(frozen=True)
class ToolRecord:
    """Raw-name sets of one run; kept in memory only."""

    run_id: str
    task: str
    prefix: frozenset[str]
    full: frozenset[str]


def task_key(run: Any, dataset: str) -> str:
    task = str(run.task.get("id"))
    extra = run.dataset.get("service") if dataset == "mcpmark" else (
        run.dataset.get("domain") if dataset == "gelato_osworld" else None)
    return f"{dataset}:{extra}/{task}" if extra else f"{dataset}:{task}"


def tool_names(run: Any, progress: int = PROGRESS) -> tuple[frozenset[str], frozenset[str]]:
    """(names in the progress prefix, names in the whole run), unnamed calls dropped."""

    extensions = sf._call_extensions(run)
    names: list[str | None] = []
    for event in run.events():
        if event.kind != "call":
            continue
        cx = extensions.get((event.address.get("step"), event.call_id), {})
        names.append(None if sf._name_missing(event.name, cx) else event.name)
    keep = math.ceil(progress * len(names) / 100)
    prefix = frozenset(n for n in names[:keep] if n is not None)
    return prefix, frozenset(n for n in names if n is not None)


def collect(streams: Iterable[tuple[str, Iterable[Any]]], wanted: set[str]
            ) -> dict[str, ToolRecord]:
    out: dict[str, ToolRecord] = {}
    for dataset, runs in streams:
        for run in runs:
            key = f"{dataset}:{run.id}"
            if key not in wanted:
                continue
            prefix, full = tool_names(run)
            out[key] = ToolRecord(key, task_key(run, dataset), prefix, full)
    return out


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def consensus(references: Sequence[frozenset[str]], threshold: float = THRESHOLD
              ) -> frozenset[str]:
    counts: dict[str, int] = defaultdict(int)
    for names in references:
        for n in names:
            counts[n] += 1
    return frozenset(n for n, c in counts.items() if c > threshold * len(references))


def scores(records: Mapping[str, ToolRecord], model_key: Mapping[str, str],
           failed: Mapping[str, int], complete_75: Mapping[str, bool],
           complete_100: Mapping[str, bool], *, min_references: int = MIN_REFERENCES
           ) -> dict[str, dict[str, Any]]:
    """Run id -> {eligible, references, score}; references never share the run's model."""

    by_task: dict[str, list[str]] = defaultdict(list)
    for rid, rec in records.items():
        by_task[rec.task].append(rid)
    cache: dict[tuple[str, str], tuple[int, frozenset[str]]] = {}
    out = {}
    for rid, rec in sorted(records.items()):
        key = (rec.task, model_key[rid])
        if key not in cache:
            refs = [records[o].full for o in sorted(by_task[rec.task])
                    if model_key[o] != model_key[rid] and failed[o] == 0 and complete_100[o]]
            cache[key] = (len(refs), consensus(refs))
        n_refs, path = cache[key]
        eligible = complete_75[rid] and n_refs >= min_references
        out[rid] = {"eligible": eligible, "references": n_refs,
                    "score": 1.0 - jaccard(rec.prefix, path) if eligible else None}
    return out


def evaluate(data: Any, family: str, results: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Within-unit AUROC over eligible runs of one family, with eligibility counts."""

    import numpy as np

    from . import failure_transfer_model as ftm

    fam = data.family == family
    ok = ftm.complete(data, PROGRESS) & fam
    eligible = np.array([bool(results.get(r, {}).get("eligible")) for r in data.run_id]) & ok
    score = np.array([results[r]["score"] if eligible[i] else 0.0
                      for i, r in enumerate(data.run_id)], dtype=float)
    all_mixed = ftm.mixed_units(data.unit, data.y, ok)
    credits = ftm.unit_credits(score, data.y, data.unit, eligible)
    return {
        "comparator": LABEL,
        "family": family,
        "complete_runs": int(ok.sum()),
        "eligible_runs": int(eligible.sum()),
        "mixed_units_complete": len(all_mixed),
        "mixed_units_eligible": len(credits),
        "within_unit_auroc": float(np.mean([c for c, _ in credits.values()]))
        if credits else None,
        "threshold": THRESHOLD,
        "min_references": MIN_REFERENCES,
    }
