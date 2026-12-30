# Reproduction guide

All paths are relative to the package root (the directory holding `research/`). Commands that start with `cd research` run inside the Python project.

## What can be reproduced, and from what

| Output | Needs source corpora? | How | Observed on 2026-11-27 |
|---|---|---|---|
| Packaged file hashes | No | `verify_artifacts.py` (standard library) | All required files pass after the final manifest refresh |
| Family and complete-case counts | No | `run_failure_transfer.py.prepare` loads the hashed dataset manifest and feature table | 105,576 accepted runs; 105,255 complete 75% runs; frozen mixed-unit counts reproduced |
| Frozen primary fits and results | No | `run_failure_transfer.py --execute` in a disposable copy | Frozen runner and inputs are packaged; authoritative result remains hash-pinned |
| Per-run predictions and weighting audit | No | `run_manuscript_analysis.py` in a disposable copy | Existing manifest records zero reproduction mismatches |
| Source-evaluation operating audit | No | `run_source_eval_operating_audit.py --check` | All four frozen folds and both reports reproduce exactly |
| Focused review-artifact test suite | No | explicit 14-file command in step 3 | 241 passed |
| Full local project suite | No | full `pytest` command in step 3 | 302 passed, one third-party deprecation warning |
| Adapter validation, independence, feature table | Yes | acquire pinned corpora, then run step 8 | Existing reports and acquired-subset hashes are packaged; raw corpora are not |

“No corpora” means the dataset manifest (run IDs, labels, units, clusters, partitions, folds) and outcome-free feature table are enough. Both are packaged and hash-checked.

## 1. Clean setup

Requirements: Linux x86-64, Python 3.12 (the frozen run used CPython 3.12.14), [uv](https://docs.astral.sh/uv/) (0.12.13 was used here), network access to PyPI and GitHub, and about 2 GB of disk for the environment. The verifier alone needs only Python 3.8+.

```bash
python3 research/artifact_release/verify_artifacts.py          # 1a. hashes before anything runs

cd research
uv sync --frozen --extra dev --extra ml --extra parquet --extra agentpile
#   add --extra data to download source corpora (step 2)
```

`--frozen` installs exactly the versions in `uv.lock`. All registry sources in the lock are `pypi.org` and two public GitHub commits. AgentPile is needed even without corpora, because `trace_slicing.structural_features` imports it at module load. The `tau2` and `bedrock` extras belong to the closed predecessor study and are not needed.

To keep the environment outside the tree, set `UV_PROJECT_ENVIRONMENT=/some/dir` before `uv sync`, then use `/some/dir/bin/python` instead of `uv run python`.

## 2. Acquire sources at pinned revisions (only for corpus-dependent steps)

None of the corpora are packaged. All are public Hugging Face datasets. AgentPile's corpus manifests record the three SWE datasets and AgentDojo as not gated; the gating status of the four external repositories was not recorded, so check it when you download. Licenses and use restrictions are in `DATA_AND_LICENSES.md`. Read them before downloading.

| Dataset (role) | Repository | Revision | Files to fetch | Files | Bytes | Recorded tree SHA-256 |
|---|---|---|---|---:|---:|---|
| `swe_rebench_openhands` (primary) | `nebius/SWE-rebench-openhands-trajectories` | `35455389ab51bf5e2306bfd436ef72d0f98bf882` | via AgentPile | 5 | 2,079,536,250 | `22e5283a…` |
| `swe_gym_openhands` (primary) | `SWE-Gym/OpenHands-Sampled-Trajectories` | `baf3a4e4bff514d48ddc08a93a2ade5c126212c7` | via AgentPile | 4 | 301,095,776 | `36aa01fc…` |
| `swe_smith` (primary) | `SWE-bench/SWE-smith-trajectories` | `08e109b4a59eaeebf80e4675cd125d42e7ac99a4` | via AgentPile (`message_format="native"`) | 9 | 1,077,272,010 | `69f40a8e…` |
| `mcpmark` (primary) | `Jakumetsu/mcpmark-trajectory-log` | `e50578f0ab904d8e6a7c576c387c1e76ae482c89` | `README.md`, `LICENSE*`, `**/meta.json`, then the 9,652 accepted `messages.json` | 20,967 | 1,698,764,029 | `c8fb0228…` |
| `omnilingual_gaia2` (primary) | `facebook/omnilingual-gaia2-results` | `a40f8b318cc2267b8916c8cdc7d2b4f778e4e382` | `README.md`, `data/*__eng_Latn.parquet` | 8 | 19,744,374 | `f6d433e7…` |
| `gelato_osworld` (primary) | `mlfoundations/gelato-osworld-agent-trajectories` | `b9495a8eca361b16d564e62cc0041ed3aecef618` | `README.md`, `**/result.txt`, `**/traj.jsonl` (no screenshots) | 4,333 | 25,111,333 | `7571f552…` |
| `agentdojo` (sensitivity) | `sungjuncho/agentdojo-trajectories` | `43df1b8d8ea3b2c17d9820fad1c7452c387e45c9` | via AgentPile | 15,096 | 180,083,007 | `c6ba43e9…` |
| `terminalbench2` (sensitivity) | `yoonholee/terminalbench-trajectories` | `04e8940f5b6736a7ce8d22224fe2f2af74163ed2` | `README.md`, `data/*.parquet` | 3 | 221,001,059 | `6afde7af…` |

Full tree hashes are in `research/manifests/failure_transfer_dataset_manifest.json` under `acquired_subsets`. The tree hash covers the sorted relative path and bytes of every file under the snapshot root. Hugging Face bookkeeping (`.cache/`) and `*.lock` files are left out.

The scripts expect the four external datasets in `research/.cache/huggingface/hub/` and the AgentPile datasets in the AgentPile cache (`$AGENTPILE_CACHE`, else `$XDG_CACHE_HOME/agentpile`, else `~/.cache/agentpile`, laid out as `<root>/<dataset>/<revision>/`).

```bash
cd research
# MCPMark metadata and English Omnilingual-GAIA2 parquet files
uv run --frozen python scripts/audit_external_failure_data.py --execute --download
# MCPMark messages for accepted runs only (rewrites reports/mcpmark_accepted_messages_*.json;
# compare path_list_sha256 and the content-tree hash with the packaged copies)
uv run --frozen python scripts/acquire_mcpmark_messages.py --execute
# Terminal-Bench 2 and Gelato OSWorld (this step was not scripted in the study)
uv run --frozen python - <<'EOF'
from huggingface_hub import snapshot_download
hub = ".cache/huggingface/hub"
snapshot_download("yoonholee/terminalbench-trajectories", repo_type="dataset", cache_dir=hub,
                  revision="04e8940f5b6736a7ce8d22224fe2f2af74163ed2",
                  allow_patterns=["README.md", "data/*.parquet"])
snapshot_download("mlfoundations/gelato-osworld-agent-trajectories", repo_type="dataset", cache_dir=hub,
                  revision="b9495a8eca361b16d564e62cc0041ed3aecef618",
                  allow_patterns=["README.md", "**/result.txt", "**/traj.jsonl"])
EOF
# SWE and AgentDojo through AgentPile (downloads the pinned revisions on first load)
uv run --frozen python -c "import agentpile as ap
for name, opts in [('swe_rebench_openhands', {}), ('swe_gym_openhands', {}),
                   ('swe_smith', {'message_format': 'native'}), ('agentdojo', {})]:
    next(iter(ap.load(name, limit=1, **opts)))"
cd ..
python3 research/artifact_release/verify_artifacts.py \
  --hf-hub research/.cache/huggingface/hub --agentpile-cache ~/.cache/agentpile
```

Notes:

- `audit_external_failure_data.py` and `acquire_mcpmark_messages.py` rewrite their reports under `research/reports/`. Run them in a scratch copy of the package if you want to keep the packaged copies intact. The MANIFEST hashes of the packaged copies make any rewrite visible.
- `audit_external_failure_data.py` was run before Terminal-Bench 2 and Gelato were added to `manifests/external_failure_datasets.json`. Its packaged plan records spec SHA-256 `4bec0875…`, while the frozen spec is `36bc4638…`. A rerun will record the current spec hash.
- The tree-hash check covers whole snapshot directories. If you later download extra files into the same snapshot, the check will fail.
- The AgentPile one-liner above is an acquisition convenience. Whether AgentPile's `load` with `limit=1` fetches every allowed file depends on AgentPile 0.3.1, so confirm with the `--agentpile-cache` check that follows it.

Observed here: the snapshots already acquired on this machine all reproduce the recorded file counts, byte counts and tree hashes (see the log at the end).

## 3. Tests

Run the 14 focused test files inventoried in the anonymous review artifact:

```bash
cd research
.venv/bin/python -m pytest -q \
  tests/test_{agentpile_audit,experiment_manifest,external_dataset_audit,failure_transfer_model,family_independence,feature_table,gelato_osworld_adapter,manuscript_analysis,mcpmark_adapter,omnilingual_gaia2_adapter,source_eval_operating_audit,source_identity_probe,structural_features,terminalbench_adapter}.py
```

Observed: 241 passed. To validate the surrounding local project as well:

```bash
TAU2_DATA_DIR=.cache/tau2-bench/data .venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Observed on 2026-11-27: 302 tests passed; Ruff was clean. The only warning came from the third-party `tau2` package importing Python's deprecated `audioop` module. In a reduced anonymous bundle, corpus-dependent tests may skip with an explicit reason if snapshots are absent.

## 4. Per-run predictions and the calibration-weighting audit (no corpora)

`scripts/run_manuscript_analysis.py` refits the four frozen 75% outer folds with the unchanged frozen code. Before it writes anything, it checks every primary quantity against `reports/failure_transfer_results.json` (relative tolerance 1e-9, absolute 1e-12). It refuses to start if any of its five outputs exists, and it writes only under `research/reports/`. Run it in a scratch copy. The simplest scratch copy is the anonymous bundle assembled as in `README.md` with `OUT=/tmp/repro`; it holds no corpora or caches:

```bash
cd /tmp/repro/research
mkdir -p ../frozen && mv reports/failure_transfer_primary_predictions.parquet{,.sha256} \
  reports/failure_transfer_primary_predictions_manifest.json \
  reports/calibration_weighting_audit.{json,md} ../frozen/
uv run --frozen python scripts/run_manuscript_analysis.py
for f in failure_transfer_primary_predictions.parquet{,.sha256} failure_transfer_primary_predictions_manifest.json \
         calibration_weighting_audit.{json,md}; do cmp -s ../frozen/$f reports/$f && echo "same $f" || echo "DIFF $f"; done
```

Expected: the parquet (SHA-256 `ae791cdf…`, logical `98d35830…`), its sidecar, the predictions manifest and the Markdown audit are byte-identical. The audit JSON differs only in `runtime_seconds`, which is wall-clock time.

## 5. Source-evaluation operating audit (no corpora)

The post-result audit refits each unchanged frozen 75% outer fold, verifies every frozen quantity before deriving rates, applies the exact frozen map and threshold to source calibration, unused source evaluation, and the target, and checks its JSON and Markdown reports byte-for-byte:

```bash
cd research
PYTHONPATH=src .venv/bin/python scripts/run_source_eval_operating_audit.py --check
```

Expected: `status: ok`. Relative tolerance is `1e-9`, absolute tolerance `1e-12`, and counts/categorical fields are exact. Source-evaluation intervals use 2,000 task-cluster resamples within source family with seed 31415 and retain equal-family aggregation.

The reviewer-requested zero-call sensitivity is also deterministic:

```bash
cd research
PYTHONPATH=src .venv/bin/python scripts/run_zero_call_sensitivity.py --check
```

Expected: both `reports/zero_call_sensitivity.{json,md}` match exactly. This sensitivity changes no frozen result.

The prefix-boundary check verifies the frozen code hash and a distinguishing call-versus-event example:

```bash
cd research
PYTHONPATH=src .venv/bin/python scripts/verify_prefix_boundary.py --check
```

Expected: both `reports/prefix_boundary_verification.{json,md}` match exactly and report three calls under the frozen 75% call clock versus one under a hypothetical event clock.

## 6. Frozen primary experiment (no corpora)

`scripts/run_failure_transfer.py --execute` verifies every frozen input hash. It then runs all preregistered analyses: four outer folds at four progress levels, comparators, falsifications, sensitivities and bootstrap. It writes the plan and results to the paths given. In the original study it ran as a background process after a foreground attempt timed out at 30 minutes (`reports/failure_transfer_execution_attempts.json`).

```bash
cd /tmp/repro/research
uv run --frozen python scripts/run_failure_transfer.py --execute \
  --plan /tmp/rerun/failure_transfer_plan.json --results /tmp/rerun/failure_transfer_results.json
sha256sum /tmp/rerun/failure_transfer_results.json   # frozen: ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9
```

The plan's `outputs` field records the absolute paths you pass, so the regenerated plan differs from the packaged plan in that field only. Compare the remaining fields as parsed JSON.

Observed result of this step on 2026-11-27: a delegated clean rerun did not finish before its worker runtime ended and wrote no result file. The authoritative frozen result remains hash-pinned; execute this step in a persistent external environment before claiming an end-to-end clean rerun.

## 7. Manuscript figures

The public research release excludes the manuscript source, figure assets, and manuscript plotting scripts. Aggregate results used by the paper remain in `research/reports/`.

## 8. Corpus-dependent pipeline (requires step 2)

These steps rebuild the frozen inputs from the sources. They were run once, before the freeze, and were not re-executed for this package. Run them in a scratch copy, because several write to fixed paths under `research/reports/` or `research/manifests/`.

| Order | Command (in `research/`) | Output to compare | Frozen SHA-256 |
|---|---|---|---|
| 1 | `python scripts/validate_external_adapters.py` | `reports/external_adapter_full_validation.json` | `60569580…` |
| 2 | `python scripts/audit_structural_feature_coverage.py --output <scratch>/coverage.json` | `reports/structural_feature_coverage.json` | `361b06e7…` |
| 3 | `python scripts/audit_family_independence.py --output <scratch>/independence.json` | `reports/family_independence_audit.json` | `6ba2787a…` |
| 4 | `python scripts/run_source_identity_probe.py --output <scratch>/probe.json` | `reports/source_identity_probe.json` | `d99b1b3f…` |
| 5 | `python scripts/build_failure_transfer_manifest.py --output <scratch>/manifest.json` | `manifests/failure_transfer_dataset_manifest.json` | `f149a285…` |
| 6 | `python scripts/build_structural_feature_table.py --scratch <scratch>` | `manifests/structural_feature_table.parquet` (byte-stable) | `bf8338b6…`, logical `b68b87f3…` |

Prefix each command with `uv run --frozen`. Step 6 writes the Parquet file twice and requires identical bytes. It never overwrites an existing table with different content. Report JSON may include run-time metadata. If a file hash differs, compare the parsed JSON and record which fields differ.

## Versions and tolerances

| Item | Value |
|---|---|
| Python | CPython 3.12.14 |
| Locked numerical stack | numpy 2.2.6, scipy 1.15.1, scikit-learn 1.6.1, pyarrow 18.1.0 (from `uv.lock`; recorded in the predictions manifest) |
| AgentPile | 0.3.1 at `c8095e2d96e83271f9acd7701ad20cbdca6b399f`, ATIF 1.7 |
| Seeds | Bootstrap seed 31415, 2,000 task-cluster resamples; shuffle seeds as in the preregistration (`seeds`) |
| Reproduction tolerance in the frozen code | rtol 1e-9, atol 1e-12 for every primary quantity (`run_manuscript_analysis.py`) |
| Verifier behavior | Exact SHA-256 and file existence for every inventoried artifact; scientific count and tolerance checks are performed by the frozen/audit runners above |
| Hardware note | All reruns here used the same Linux x86-64 host type as the frozen run. On other CPUs or BLAS builds, low-order floating-point bits can differ. The tolerance checks above are the acceptance test there, not byte identity |

## Mapping from manuscript numbers to sources

| Manuscript quantity | Source (JSON path) |
|---|---|
| Runs, successes, configurations, strict mixed units | `research/manifests/failure_transfer_dataset_manifest.json` → `summary.family` (recomputed from `runs.rows` by the verifier) |
| Complete mixed units at 75% | `research/reports/failure_transfer_results.json` → `frozen_counts_reproduced.complete_75` |
| Within, transfer and transfer-minus-count with intervals | `results` → `bootstrap.<family>` |
| Call-count AUROC | `results` → `primary_metrics.<family>.call_count` |
| Shuffled range | `results` → `falsification.<family>.shuffled_within_source_units.<seed>.within_unit_auroc` |
| Oracle pooled AUROC | `results` → `comparators.difficulty_oracle.<family>.target_pooled.pooled_auroc` |
| Source and deployment-weighted target false-alarm rate | `results` → `by_progress.75.transfer.<family>.{source_calibration,target_all_runs}.false_alarm_rate` |
| Source calibration, unused source-evaluation, and target operating rates | `research/reports/source_eval_operating_audit.json` → `per_fold.<family>.{source_calibration,source_eval,target}` |
| Equal-unit target false-alarm rate with interval | `research/reports/calibration_weighting_audit.json` → `per_family.<family>.bootstrap.weighted_false_alarm_rate` |
| Holm p-values | `results` → `holm_adjusted_p_transfer_minus_call_count` |
| Result branch | `results` → `result_branch.branch` (`no_signal`) |
| Source-identity probe (0.662) | `research/reports/source_identity_probe.json` |

The post-result source-family calibration/evaluation table in `main.tex` (`tab:source-fpr`) is derived from `reports/source_eval_operating_audit.json`, which is inventoried and deterministically checked by step 5.

## Not available

- The compute used and wall-clock time of the original frozen run were not recorded. The timings below come from this session's reruns on a 48-core host, not from the original run.
- Corpus-dependent rebuilds (step 8) were not re-executed for this package.
- The tau leaderboard source listed in `manifests/external_failure_datasets.json` was never acquired and is not part of the study.

## Reproduction log (2026-11-27, this host)

- Focused review-artifact tests: 241 passed across 14 inventoried test files.
- Full project tests: 302 passed; one third-party `audioop` deprecation warning.
- Full Ruff check: clean.
- Focused failure-transfer/audit tests: 76 passed.
- Source-evaluation audit `--check`: both reports regenerated exactly after all four frozen folds reproduced.
- Zero-call and prefix-boundary reports: deterministic `--check` passed.
- Manuscript figures: regenerated successfully from checked constants; PDFs validated as version 1.4.
- Artifact manifest verifier: 110 files checked; zero missing files, hash mismatches, or other failures.
