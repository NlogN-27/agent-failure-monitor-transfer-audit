# Agent Failure-Monitor Transfer Audit

This release contains the code, frozen design records, aggregate results,
audits, and tests for **Weak Structural Ranking,
Unstable Alarm Transfer: A Four-Family Audit of Language-Model Agents**.

## Included

- adapters and content-free structural feature extraction;
- frozen analysis plan, source revisions, and hashes;
- model, calibration, and audit runners;
- aggregate results and post-result diagnostic reports;
- focused tests and locked Python environment;
- reproduction and data-license documentation.

## Data

Raw trajectories are not redistributed. Acquire each corpus from its original
host at the revision recorded in `research/manifests/`, then run the documented
adapter and feature-table builders. See
`research/artifact_release/DATA_AND_LICENSES.md` and `WITHHELD.md`.

Per-run derived tables and manifests whose source-license status is unclear are
also withheld from this public core. Their schemas, builders, aggregate results,
and expected hashes remain available.

## Verify

```bash
python3 verify_public_release.py
```

The verifier uses only the Python standard library and performs no network or
file writes.

## Reproduce

Start with `research/artifact_release/REPRODUCTION.md`. Commands that need the
withheld feature table first rebuild it from user-acquired source snapshots.

## License

Original code and documentation in this release use the MIT License. Dataset
licenses and restrictions remain separate and are not replaced by this license.
