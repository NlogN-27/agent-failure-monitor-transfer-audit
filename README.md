# Agent failure-monitor transfer audit

How well can tool-call patterns distinguish failed attempts on the same task? Does an alarm threshold selected on three benchmark families keep its false-positive rate on the fourth?

This repository contains the code, protocols and aggregate results for 105,576 trajectories across software engineering, MCP tool use, general assistance and computer use. The primary audit compares repeated attempts within an agent configuration and task. It uses 13 features computed at a retrospective 75% call prefix.

## Start here

- [Primary findings](research/reports/failure_transfer_findings.md) and [model details](docs/methods.md)
- [Population, precision and recall](research/reports/phase1_revision_audit.md)
- [Unused-source alarm rates](research/reports/source_eval_operating_audit.md) and [decision-rule sensitivity](research/reports/decision_threshold_sensitivity.md)
- [Reproduction guide](docs/reproducing-results.md), [data licenses](docs/data-and-licenses.md) and [withheld inputs](WITHHELD.md)

## Exploratory analyses

The following studies were specified after the primary results. The [protocols and execution records](research/phase3_protocols/) use stable study identifiers. See the [summary](research/reports/phase3/phase3_summary.md) for all five comparisons.

| Question | Report |
| --- | --- |
| How often does the 75% prefix expose every call? | [Short trajectories](research/reports/phase3/3A/phase3a_exposure.md) |
| What can be predicted immediately after a fixed number of calls? | [Observable checkpoints](research/reports/phase3/3B/phase3b_checkpoint.md) |
| How sensitive are scores to the training configurations? | [Matched lineage controls](research/reports/phase3/3C/REPORT.md) |
| What does tighter source control cost in missed failures? | [Per-family thresholds](research/reports/phase3/3D/phase3d_worst_source_threshold.md) |
| Do anonymous tool sequences improve ranking? | [Bigram and trigram features](research/reports/phase3/3E/REPORT.md) |

## Audit history

The public protocol package uses date-free names and omits calendar metadata from the exploratory records. The [original timestamped snapshot](https://github.com/NlogN-27/agent-failure-monitor-transfer-audit/tree/a04c4005c10e7a680c2017b72ba8cdf4979432db) preserves the original files, execution times and checksums. The current checksums identify the repackaged files. The study settings and numerical results are unchanged.

## Verify the release

Run these offline checks from the repository root with Python 3.12.

```sh
python verify_release.py
python research/scripts/report_decision_threshold_sensitivity.py --check
python research/scripts/summarize_phase3_results.py --check
```

The verifier checks the files listed in [the release manifest](PUBLIC_MANIFEST.json). The other checks reproduce aggregate reports without fitting models. For the [implementation](research/src/trace_slicing/), [runners](research/scripts/) and [tests](research/tests/), see the [documentation](docs/).

Raw trajectories, restricted per-run derivatives and manuscript materials are excluded. The [MIT license](LICENSE) covers the authors' code and documentation. Original datasets retain their own terms.
