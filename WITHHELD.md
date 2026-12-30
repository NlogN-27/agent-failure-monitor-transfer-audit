# Withheld from the Public Core

The public core excludes raw trajectories, caches, screenshots, credentials,
private links, and local-path-bearing records.

## Source-Derived Files Pending License Review

- `research/manifests/failure_transfer_dataset_manifest.json`
- `research/manifests/structural_feature_table.parquet`
- `research/reports/external_adapter_full_validation.json`
- `research/reports/failure_transfer_primary_predictions.parquet`
- `research/reports/family_independence_audit.json`
- `research/reports/mcpmark_accepted_messages_plan.json`
- `research/reports/source_identity_probe.json`
- `research/reports/structural_feature_coverage.json`

These files can be rebuilt from user-acquired source corpora. Their builders,
schemas, aggregate reports, and expected hashes remain in the release.

## Local or Review-Only Files

- `research/reports/failure_transfer_method_details.md`
- `research/reports/failure_transfer_plan.json`

The unsanitized method audit is replaced by
`research/artifact_release/METHOD_DETAILS.md`.

Raw source records are never part of this package.
