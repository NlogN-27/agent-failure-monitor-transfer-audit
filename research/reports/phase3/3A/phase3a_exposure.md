# Phase 3A: full-sequence exposure audit (post-result exploratory)

post-result exploratory; original no_signal branch, features, thresholds and claims unchanged; no model fitted.

`N` is the frozen 100% call count. Under `call_count_75 = ceil(0.75 N)` every run with `N <= 3` exposes its full sequence at the 75% checkpoint. Both protocol assertions passed: 105263 rows satisfy the ceil identity and 1863 rows with `1 <= N <= 3` have identical 75%/100% values on all 13 features.

## Primary: share of complete runs with 1 <= N <= 3

| Family | Runs | 1<=N<=3 | Share | 95% CI | Full-exposure share (all) | 95% CI | Full-exposure share (N>=1) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| computer_use | 2166 | 343 | 0.158 | [0.127, 0.192] | 0.184 | [0.150, 0.220] | 0.162 | [0.131, 0.195] |
| general_assistant | 11200 | 450 | 0.040 | [0.031, 0.050] | 0.040 | [0.031, 0.050] | 0.040 | [0.031, 0.050] |
| mcp | 9644 | 1007 | 0.104 | [0.090, 0.119] | 0.125 | [0.109, 0.142] | 0.107 | [0.092, 0.121] |
| swe | 82245 | 63 | 0.001 | [0.001, 0.001] | 0.001 | [0.001, 0.001] | 0.001 | [0.001, 0.001] |

## Counts by N: complete runs

| Family | Outcome | N=0 | N=1 | N=2 | N=3 | N>=4 | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| computer_use | failure | 5 | 37 | 18 | 19 | 879 | 958 |
| computer_use | success | 50 | 79 | 90 | 100 | 889 | 1208 |
| computer_use | all | 55 | 116 | 108 | 119 | 1768 | 2166 |
| general_assistant | failure | 0 | 85 | 71 | 109 | 5391 | 5656 |
| general_assistant | success | 0 | 2 | 86 | 97 | 5359 | 5544 |
| general_assistant | all | 0 | 87 | 157 | 206 | 10750 | 11200 |
| mcp | failure | 203 | 279 | 351 | 347 | 6696 | 7876 |
| mcp | success | 0 | 3 | 8 | 19 | 1738 | 1768 |
| mcp | all | 203 | 282 | 359 | 366 | 8434 | 9644 |
| swe | failure | 0 | 0 | 11 | 52 | 46078 | 46141 |
| swe | success | 0 | 0 | 0 | 0 | 36104 | 36104 |
| swe | all | 0 | 0 | 11 | 52 | 82182 | 82245 |

## Counts by N: mixed-unit runs

| Family | Outcome | N=0 | N=1 | N=2 | N=3 | N>=4 | Total |
|---|---|---:|---:|---:|---:|---:|---:|
| computer_use | failure | 0 | 18 | 5 | 6 | 173 | 202 |
| computer_use | success | 0 | 12 | 12 | 10 | 214 | 248 |
| computer_use | all | 0 | 30 | 17 | 16 | 387 | 450 |
| general_assistant | failure | 0 | 47 | 29 | 39 | 1678 | 1793 |
| general_assistant | success | 0 | 1 | 4 | 13 | 1807 | 1825 |
| general_assistant | all | 0 | 48 | 33 | 52 | 3485 | 3618 |
| mcp | failure | 16 | 34 | 24 | 29 | 857 | 960 |
| mcp | success | 0 | 1 | 4 | 11 | 809 | 825 |
| mcp | all | 16 | 35 | 28 | 40 | 1666 | 1785 |
| swe | failure | 0 | 0 | 0 | 0 | 9486 | 9486 |
| swe | success | 0 | 0 | 0 | 0 | 11534 | 11534 |
| swe | all | 0 | 0 | 0 | 0 | 21020 | 21020 |

## Sensitivity `drop_n_le_3`

drop complete runs with 0 <= N <= 3, recompute mixed units; frozen scores and alarms unchanged. Intervals: joint task-cluster bootstrap of the delta.

| Family | Dropped runs | Mixed units (base→sens) | Units lost | Coverage | WU-AUROC base | WU-AUROC sens | Δ | Δ 95% CI | FPR Δ (all) | Recall Δ (all) | Precision Δ (all) | Alert-rate Δ (all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| computer_use | 398 | 150→127 | 23 | 0.816 | 0.478 | 0.457 | -0.0216 | [-0.059, 0.011] | -0.1681 | -0.0732 | 0.0175 | -0.1399 |
| general_assistant | 450 | 1219→1154 | 65 | 0.960 | 0.600 | 0.588 | -0.0123 | [-0.019, -0.006] | -0.0002 | -0.0147 | -0.2178 | -0.0075 |
| mcp | 1210 | 461→429 | 32 | 0.875 | 0.531 | 0.509 | -0.0213 | [-0.034, -0.009] | -0.0017 | -0.0608 | -0.0854 | -0.0500 |
| swe | 63 | 2205→2205 | 0 | 0.999 | 0.528 | 0.528 | 0.0000 | unchanged | 0.0000 | 0.0012 | 0.0000 | 0.0007 |

Paired common-unit WU-AUROC change (units mixed in both populations):

| Family | Common units | Units with changed credit | Δ | 95% CI |
|---|---:|---:|---:|---:|
| computer_use | 127 | 8 | 0.0157 | [-0.0021, 0.0368] |
| general_assistant | 1154 | 17 | -0.0058 | [-0.0092, -0.0030] |
| mcp | 429 | 18 | -0.0116 | [-0.0192, -0.0045] |
| swe | 2205 | 0 | 0.0000 | [0.0000, 0.0000] |

## Sensitivity `drop_n_1_to_3_keep_zero`

drop complete runs with 1 <= N <= 3, keep N == 0, recompute mixed units; frozen scores and alarms unchanged. Intervals: joint task-cluster bootstrap of the delta.

| Family | Dropped runs | Mixed units (base→sens) | Units lost | Coverage | WU-AUROC base | WU-AUROC sens | Δ | Δ 95% CI | FPR Δ (all) | Recall Δ (all) | Precision Δ (all) | Alert-rate Δ (all) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| computer_use | 343 | 150→127 | 23 | 0.842 | 0.478 | 0.457 | -0.0216 | [-0.059, 0.011] | -0.1342 | -0.0682 | 0.0010 | -0.1169 |
| general_assistant | 450 | 1219→1154 | 65 | 0.960 | 0.600 | 0.588 | -0.0123 | [-0.019, -0.006] | -0.0002 | -0.0147 | -0.2178 | -0.0075 |
| mcp | 1007 | 461→435 | 26 | 0.896 | 0.531 | 0.521 | -0.0100 | [-0.022, 0.001] | -0.0017 | -0.0314 | 0.0010 | -0.0265 |
| swe | 63 | 2205→2205 | 0 | 0.999 | 0.528 | 0.528 | 0.0000 | unchanged | 0.0000 | 0.0012 | 0.0000 | 0.0007 |

Paired common-unit WU-AUROC change (units mixed in both populations):

| Family | Common units | Units with changed credit | Δ | 95% CI |
|---|---:|---:|---:|---:|
| computer_use | 127 | 8 | 0.0157 | [-0.0021, 0.0368] |
| general_assistant | 1154 | 17 | -0.0058 | [-0.0092, -0.0030] |
| mcp | 435 | 16 | -0.0053 | [-0.0123, 0.0016] |
| swe | 2205 | 0 | 0.0000 | [0.0000, 0.0000] |

Full per-metric values, mixed-unit-run operating metrics and bootstrap intervals are in `phase3a_exposure.json`. No run-level rows are written.

