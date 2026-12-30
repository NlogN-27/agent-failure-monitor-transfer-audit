# Review artifact package

This directory documents the review artifact for the four-family structural failure-monitor audit. It does not contain raw trajectory corpora, credentials, customer data, or an independently timestamped registration.

## What is included

The manifest covers:

- the prospectively frozen plan and implementation clarification;
- pinned dataset, split, and feature manifests;
- the outcome-free feature table;
- frozen model code and the sole frozen result;
- adapter, independence, coverage, and source-identity audits;
- per-run primary predictions containing identifiers, labels, scores, and declared flags but no trajectory content;
- post-result calibration-weighting and source-evaluation operating audits;
- tests and environment locks.

Run the read-only verifier from the workspace root:

```bash
python3 research/artifact_release/verify_artifacts.py
```

A successful run reports `status: ok` and zero failures. The verifier performs no network access and modifies no file.

## Reproduction levels

1. **No source corpora:** verify every packaged hash; inspect the frozen result and reports; regenerate the manuscript figures from their checked-in constants.
2. **Derived manifests and feature table:** reproduce frozen counts, split isolation, model fits, tables, and post-result audits. Raw message or tool content is not needed for model execution.
3. **Pinned source corpora:** rebuild adapters, the dataset manifest, and the outcome-free feature table, then compare byte and logical hashes.

See `REPRODUCTION.md` for commands and `DATA_AND_LICENSES.md` for acquisition and redistribution boundaries.

## Anonymous-review packaging checklist

The current collaborator manuscript contains author names. Before submission, create a separate review bundle and verify that it contains none of:

- author names, affiliations, personal email addresses, local home paths, repository-owner identities, credentials, or private links;
- Git metadata that reveals authorship;
- raw restricted trajectories or screenshots;
- stale predecessor-project reports.

Keep the frozen artifact hashes unchanged. Sanitization should alter only review-facing metadata and documentation, not frozen scientific files. The package does not claim that an anonymous or public bundle has already been uploaded.

## Integrity boundary

`MANIFEST.json` is an inventory of the current local artifact, not proof of an external timestamp. The original result remains `reports/failure_transfer_results.json`; post-result reports are clearly labeled descriptive and cannot change the `no_signal` branch.
