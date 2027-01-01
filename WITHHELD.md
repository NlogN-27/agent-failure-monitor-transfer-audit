# Withheld from the Public Core

The public repository excludes raw trajectories, caches, screenshots,
credentials, private links, local-path-bearing records, and manuscript or
submission assets.

## Source-Derived Files Pending License Review

- `research/manifests/failure_transfer_dataset_manifest.json`
- `research/manifests/phase3_sequence_table.parquet`
- `research/manifests/structural_feature_table.parquet`
- `research/reports/external_adapter_full_validation.json`
- `research/reports/failure_transfer_primary_predictions.parquet`
- `research/reports/family_independence_audit.json`
- `research/reports/mcpmark_accepted_messages_plan.json`
- `research/reports/source_identity_probe.json`
- `research/reports/structural_feature_coverage.json`

These files can be rebuilt from user-acquired source corpora. Their builders,
schemas, aggregate reports, and expected hashes remain in the release.

## Manuscript and Submission Assets

- `agentslice_acl/` (entire directory)
- `research/AGENTPILE_FAILURE_TRANSFER_PLAN.md`
- `research/AGENTPILE_SHORT_PAPER_EXPERIMENT.md`
- `research/SHORT_PAPER_OBJECTIVES.md`

These files belong to the paper submission workspace rather than the reusable
technical reference repository.

## Additional Files Excluded from the Public Core

- `research/artifact_release/build_public_release.py`
- `research/artifact_release/verify_artifacts.py`
- `research/reports/failure_transfer_method_details.md`
- `research/reports/failure_transfer_plan.json`

The unsanitized method audit is replaced by
`docs/methods.md`. The confidential artifact
verifier and public-release builder are excluded; use
`verify_release.py` for this package.

Raw source records are never part of this package.
