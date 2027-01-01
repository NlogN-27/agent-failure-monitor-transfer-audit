# Public-core reproduction guide

The public repository contains author-written code, frozen aggregate results,
audit reports, tests, and reproduction documentation. It withholds per-run
dataset manifests, feature tables, predictions, and other files whose
source-license status is unresolved. Manuscript and submission assets are not
part of this repository.

## Verify the public core

From the release root:

```bash
python3 verify_release.py
python3 research/scripts/report_decision_threshold_sensitivity.py --check
python3 research/scripts/summarize_phase3_results.py --check
```

The first command checks every payload against `PUBLIC_MANIFEST.json`. The
second recomputes the post-result decision-rule report from included aggregate
artifacts without fitting a model. The third verifies the aggregate exploratory summary. The manuscript table is only generated in a separate author workspace.

## Checks that require rebuilding withheld files

Model refits, the zero-call sensitivity, source-evaluation operating audit,
per-run prediction audit, and corpus-dependent tests require the withheld
dataset manifest, feature table, or predictions. Acquire the corpora at the
revisions in `research/manifests/`, then run the builders under
`research/scripts/` before those checks. `data-and-licenses.md` records the
source restrictions and explains why the per-run files are absent.

The frozen primary result remains
`research/reports/failure_transfer_results.json` with SHA-256
`ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`.
