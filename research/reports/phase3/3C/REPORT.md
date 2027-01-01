# Phase 3C: shared-lineage exclusion with matched controls

Status: post-result exploratory. A decline is not evidence of leakage.

Runtime: 336 s with 8 workers (1 BLAS/OpenMP thread each).

## Gates

- Preflight: pass; frozen hashes and counts: pass
- Reproduction of frozen folds: pass
- Isolation stages checked in every fit: True
- Observed lineage set excluded from Control B: True

## Inventory and matching

### general_assistant

- Shared lineages: anthropic, google, openai, qwen
- Families emptied / untouched / partly affected: ['swe'] / ['computer_use'] / ['mcp']
- Fit runs: observed lineage 3415, Control A 8292
- Control B distinct matching sets (observed excluded): 33525; used 200; enumerated all: False; feasibility: feasible
- mcp: observed kept fit runs 1903, fit mixed units 107; matching subsets 33526 of 2097152

### swe

- Shared lineages: anthropic, openai, qwen
- Families emptied / untouched / partly affected: [] / ['computer_use'] / ['general_assistant', 'mcp']
- Fit runs: observed lineage 6695, Control A 16123
- Control B distinct matching sets (observed excluded): 1454623; used 200; enumerated all: False; feasibility: feasible
- general_assistant: observed kept fit runs 2564, fit mixed units 278; matching subsets 8 of 64
- mcp: observed kept fit runs 2619, fit mixed units 143; matching subsets 181828 of 2097152

## Results (75% progress, WU-AUROC)

| target | observed lineage | full source | Control A | Control B mean | Control B SD | rank below/equal/above | p_low |
|---|---|---|---|---|---|---|---|
| general_assistant | 0.4713 | 0.6001 | 0.5984 | 0.5670 | 0.0425 | 7/0/193 | 0.040 |
| swe | 0.5218 | 0.5275 | 0.5275 | 0.5251 | 0.0067 | 50/0/150 | 0.254 |

Paired target-unit contrasts (task-cluster bootstrap, 2000 resamples, seed 31415):

| target | contrast | difference | 95% CI | clusters |
|---|---|---|---|---|
| general_assistant | observed_minus_full_source | -0.1288 | [-0.1562, -0.1007] | 536 |
| general_assistant | observed_minus_control_a | -0.1272 | [-0.1544, -0.0995] | 536 |
| general_assistant | observed_minus_control_b_mean | -0.0957 | [-0.1159, -0.0741] | 536 |
| general_assistant | control_a_minus_control_b_mean | +0.0315 | [+0.0204, +0.0429] | 536 |
| swe | observed_minus_full_source | -0.0057 | [-0.0119, +0.0002] | 2105 |
| swe | observed_minus_control_a | -0.0057 | [-0.0119, +0.0002] | 2105 |
| swe | observed_minus_control_b_mean | -0.0033 | [-0.0097, +0.0027] | 2105 |
| swe | control_a_minus_control_b_mean | +0.0024 | [-0.0010, +0.0061] | 2105 |

Control B draw quantiles are matched-set variability; the cluster CIs above are target-sample uncertainty. The pairwise fit is deterministic, so seed spread is zero by construction.

## Caveats

- Post-result exploratory: cannot alter the original no_signal branch, primary feature set, thresholds or claims.
- A decline after lineage removal is not evidence of leakage, and no result here is a leakage claim.
- Lineage is a coarse vendor rule on model keys; configurations, harnesses and datasets remain confounded with lineage.
- Control B matches kept fit runs and fit mixed units per partly affected family only; it does not match pair counts, calibration or source_eval rows, outcome balance or benchmark composition.
- Only general_assistant and swe are available; computer_use (no identifiable target lineage) and mcp (fewer than two source families remain) are unavailable with no workaround.
- Control B draws share most configurations, so draw values are not independent; the empirical rank describes the matched set, not a sampling distribution of the world.
- For general_assistant the whole swe family is emptied by lineage removal; Control A separates that family loss from partial removal inside mcp.
