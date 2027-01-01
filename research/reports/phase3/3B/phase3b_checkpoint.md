# Phase 3B: observable fixed-call checkpoint

Status: post-result exploratory. This study cannot alter the original no_signal branch, primary feature set, thresholds, or claims. Results are post-result exploratory.

Runtime 151 s; 8 workers, one numerical thread each. Decision instant: immediately after call k is issued. Cohort: runs reaching call k (N >= k), minus frozen truncated traces and runs with an unnamed call among calls 1..k. Features: the 12 frozen primary features on calls 1..k (constant call_count dropped; 12-vs-13 verified numerically).

## Gates

- package_preflight: pass
- protocol_and_common_pinned: pass
- s0_byte_manifest_logical_hashes: pass
- frozen_feature_rows_rebuilt_from_s0: pass
- frozen_hashes_counts_grouping: pass
- isolation_stages_checked_every_fit: True
- convention_12_vs_13_all_fitted_cells: True
- frozen 75% reproduction: swe pass (|Δthreshold| 0.0e+00, max |Δscore| 4.4e-16), mcp pass (|Δthreshold| 3.3e-15, max |Δscore| 8.9e-13), general_assistant pass (|Δthreshold| 6.9e-15, max |Δscore| 2.2e-11), computer_use pass (|Δthreshold| 3.6e-15, max |Δscore| 6.4e-13)

## Coverage and feasibility

| k | target | starting | reaching | truncated | unnamed ≤k | scored | share | fail/succ | mixed units | clusters | configs | terminal@k | feasible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5 | swe | 82245 | 80531 | 0 | 0 | 80531 | 0.979 | 44428/36103 | 2196 | 2098 | 5 | 0.004 | yes |
| 5 | mcp | 9652 | 7943 | 0 | 2 | 7941 | 0.823 | 6256/1685 | 415 | 98 | 19 | 0.056 | yes |
| 5 | general_assistant | 11513 | 10767 | 313 | 0 | 10454 | 0.908 | 5239/5215 | 1115 | 510 | 6 | 0.022 | yes |
| 5 | computer_use | 2166 | 1632 | 0 | 0 | 1632 | 0.753 | 842/790 | 119 | 88 | 2 | 0.078 | yes |
| 3 | swe | 82245 | 82234 | 0 | 0 | 82234 | 1.000 | 46130/36104 | 2205 | 2105 | 5 | 0.001 | yes |
| 3 | mcp | 9652 | 8808 | 0 | 1 | 8807 | 0.912 | 7050/1757 | 443 | 99 | 19 | 0.042 | yes |
| 3 | general_assistant | 11513 | 11269 | 313 | 0 | 10956 | 0.952 | 5500/5456 | 1180 | 524 | 6 | 0.019 | yes |
| 3 | computer_use | 2166 | 1887 | 0 | 0 | 1887 | 0.871 | 898/989 | 132 | 97 | 2 | 0.063 | yes |
| 10 | swe | 82245 | 79325 | 0 | 0 | 79325 | 0.964 | 43460/35865 | 2157 | 2070 | 5 | 0.005 | yes |
| 10 | mcp | 9652 | 5767 | 0 | 5 | 5762 | 0.597 | 4492/1270 | 290 | 87 | 18 | 0.065 | yes |
| 10 | general_assistant | 11513 | 9286 | 313 | 0 | 8973 | 0.779 | 4398/4575 | 946 | 453 | 6 | 0.047 | yes |
| 10 | computer_use | 2166 | 1096 | 0 | 0 | 1096 | 0.506 | 686/410 | 81 | 60 | 2 | 0.049 | yes |
| 20 | swe | 82245 | 75196 | 0 | 0 | 75196 | 0.914 | 40864/34332 | 1998 | 1957 | 5 | 0.005 | yes |
| 20 | mcp | 9652 | 2801 | 0 | 4 | 2797 | 0.290 | 2172/625 | 159 | 59 | 17 | 0.078 | yes |
| 20 | general_assistant | 11513 | 4946 | 313 | 0 | 4633 | 0.402 | 2220/2413 | 480 | 257 | 6 | 0.070 | yes |
| 20 | computer_use | 2166 | 575 | 0 | 0 | 575 | 0.265 | 436/139 | 36 | 30 | 2 | 0.037 | NO |

## Ranking and alarms (feasible cells)

| k | target | WU-AUROC [95% CI] | C | FPR cohort / start | recall cohort / start | precision | alerts (per start) | terminal@k alarms |
|---|---|---|---|---|---|---|---|---|
| 5 | swe | 0.5010 [0.4901, 0.5122] | 0.1 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 5 | mcp | 0.4967 [0.4718, 0.5224] | 0.01 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 5 | general_assistant | 0.4978 [0.4775, 0.5171] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 5 | computer_use | 0.5000 [0.4292, 0.5720] | 10.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 3 | swe | 0.5001 [0.4909, 0.5087] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 3 | mcp | 0.4819 [0.4628, 0.5012] | 0.01 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 3 | general_assistant | 0.4968 [0.4815, 0.5114] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 3 | computer_use | 0.4545 [0.4012, 0.5076] | 0.01 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 10 | swe | 0.5029 [0.4910, 0.5155] | 0.01 | 0.4113 / 0.4086 | 0.3881 / 0.3656 | 0.5334 | 31621 (0.3845) | 0.002 |
| 10 | mcp | 0.4754 [0.4371, 0.5129] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 10 | general_assistant | 0.4812 [0.4589, 0.5030] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 10 | computer_use | 0.4630 [0.3601, 0.5650] | 0.01 | 0.0268 / 0.0091 | 0.0466 / 0.0334 | 0.7442 | 43 (0.0199) | 0.047 |
| 20 | swe | 0.5063 [0.4931, 0.5191] | 1.0 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 20 | mcp | 0.4898 [0.4352, 0.5508] | 0.01 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |
| 20 | general_assistant | 0.4844 [0.4505, 0.5181] | 0.01 | 0.0000 / 0.0000 | 0.0000 / 0.0000 | n/a | 0 (0.0000) | n/a |

Primary contrast (k=5, checkpoint WU-AUROC minus tied call-count reference 0.5, feasible families ['computer_use', 'general_assistant', 'mcp', 'swe']): computer_use p=0.5070, Holm 1.0000, general_assistant p=0.5790, Holm 1.0000, mcp p=0.5915, Holm 1.0000, swe p=0.4385, Holm 1.0000

## Common support versus frozen 75% (task-cluster bootstrap, 2000 resamples, seed 31415)

| k | target | support units / original | checkpoint | frozen75 support | frozen75 original | Δinformation [CI] (paired) | Δpopulation [CI] (joint) |
|---|---|---|---|---|---|---|---|
| 5 | swe | 2196/2205 | 0.5010 | 0.5278 | 0.5275 | -0.0268 [-0.0448, -0.0080] | +0.0003 [-0.0010, +0.0017] |
| 5 | mcp | 415/461 | 0.4967 | 0.5042 | 0.5305 | -0.0075 [-0.0513, +0.0372] | -0.0263 [-0.0409, -0.0113] |
| 5 | general_assistant | 1115/1219 | 0.4978 | 0.5830 | 0.6001 | -0.0852 [-0.1178, -0.0520] | -0.0171 [-0.0262, -0.0079] |
| 5 | computer_use | 119/150 | 0.5000 | 0.4748 | 0.4783 | +0.0252 [-0.0903, +0.1366] | -0.0035 [-0.0508, +0.0412] |
| 3 | swe | 2205/2205 | 0.5001 | 0.5275 | 0.5275 | -0.0274 [-0.0421, -0.0127] | +0.0000 [+0.0000, +0.0000] |
| 3 | mcp | 442/461 | 0.4819 | 0.5114 | 0.5305 | -0.0295 [-0.0649, +0.0045] | -0.0191 [-0.0299, -0.0085] |
| 3 | general_assistant | 1180/1219 | 0.4968 | 0.5883 | 0.6001 | -0.0915 [-0.1195, -0.0628] | -0.0117 [-0.0169, -0.0065] |
| 3 | computer_use | 132/150 | 0.4545 | 0.4621 | 0.4783 | -0.0076 [-0.0996, +0.0852] | -0.0162 [-0.0435, +0.0107] |
| 10 | swe | 2157/2205 | 0.5029 | 0.5278 | 0.5275 | -0.0250 [-0.0412, -0.0095] | +0.0003 [-0.0023, +0.0030] |
| 10 | mcp | 290/461 | 0.4754 | 0.5358 | 0.5305 | -0.0603 [-0.1162, -0.0075] | +0.0052 [-0.0229, +0.0348] |
| 10 | general_assistant | 946/1219 | 0.4812 | 0.5439 | 0.6001 | -0.0626 [-0.0977, -0.0286] | -0.0562 [-0.0710, -0.0424] |
| 10 | computer_use | 81/150 | 0.4630 | 0.4784 | 0.4783 | -0.0154 [-0.1546, +0.1294] | +0.0001 [-0.0733, +0.0724] |
| 20 | swe | 1998/2205 | 0.5063 | 0.5308 | 0.5275 | -0.0245 [-0.0420, -0.0059] | +0.0033 [-0.0024, +0.0090] |
| 20 | mcp | 159/461 | 0.4898 | 0.5556 | 0.5305 | -0.0658 [-0.1434, +0.0076] | +0.0250 [-0.0290, +0.0798] |
| 20 | general_assistant | 480/1219 | 0.4844 | 0.5276 | 0.6001 | -0.0432 [-0.0903, -0.0005] | -0.0725 [-0.1013, -0.0428] |

## Null and unfavorable outcomes

- k=5 swe: WU-AUROC 0.5010, 95% CI [0.4901, 0.5122] includes or lies below 0.5
- k=5 swe: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=5 swe: information effect -0.0268 [-0.0448, -0.0080] (checkpoint below frozen 75% on identical units)
- k=5 mcp: WU-AUROC 0.4967, 95% CI [0.4718, 0.5224] includes or lies below 0.5
- k=5 mcp: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=5 mcp: information effect -0.0075 [-0.0513, +0.0372] (checkpoint below frozen 75% on identical units)
- k=5 general_assistant: WU-AUROC 0.4978, 95% CI [0.4775, 0.5171] includes or lies below 0.5
- k=5 general_assistant: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=5 general_assistant: information effect -0.0852 [-0.1178, -0.0520] (checkpoint below frozen 75% on identical units)
- k=5 computer_use: WU-AUROC 0.5000, 95% CI [0.4292, 0.5720] includes or lies below 0.5
- k=5 computer_use: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=5 computer_use: Holm-adjusted p 1.0000 >= 0.05 versus 0.5
- k=5 general_assistant: Holm-adjusted p 1.0000 >= 0.05 versus 0.5
- k=5 mcp: Holm-adjusted p 1.0000 >= 0.05 versus 0.5
- k=5 swe: Holm-adjusted p 1.0000 >= 0.05 versus 0.5
- k=3 swe: WU-AUROC 0.5001, 95% CI [0.4909, 0.5087] includes or lies below 0.5
- k=3 swe: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=3 swe: information effect -0.0274 [-0.0421, -0.0127] (checkpoint below frozen 75% on identical units)
- k=3 mcp: WU-AUROC 0.4819, 95% CI [0.4628, 0.5012] includes or lies below 0.5
- k=3 mcp: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=3 mcp: information effect -0.0295 [-0.0649, +0.0045] (checkpoint below frozen 75% on identical units)
- k=3 general_assistant: WU-AUROC 0.4968, 95% CI [0.4815, 0.5114] includes or lies below 0.5
- k=3 general_assistant: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=3 general_assistant: information effect -0.0915 [-0.1195, -0.0628] (checkpoint below frozen 75% on identical units)
- k=3 computer_use: WU-AUROC 0.4545, 95% CI [0.4012, 0.5076] includes or lies below 0.5
- k=3 computer_use: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=3 computer_use: information effect -0.0076 [-0.0996, +0.0852] (checkpoint below frozen 75% on identical units)
- k=10 swe: WU-AUROC 0.5029, 95% CI [0.4910, 0.5155] includes or lies below 0.5
- k=10 swe: cohort FPR 0.4113 deviates from 0.10 by more than 0.05
- k=10 swe: information effect -0.0250 [-0.0412, -0.0095] (checkpoint below frozen 75% on identical units)
- k=10 mcp: WU-AUROC 0.4754, 95% CI [0.4371, 0.5129] includes or lies below 0.5
- k=10 mcp: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=10 mcp: information effect -0.0603 [-0.1162, -0.0075] (checkpoint below frozen 75% on identical units)
- k=10 general_assistant: WU-AUROC 0.4812, 95% CI [0.4589, 0.5030] includes or lies below 0.5
- k=10 general_assistant: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=10 general_assistant: information effect -0.0626 [-0.0977, -0.0286] (checkpoint below frozen 75% on identical units)
- k=10 computer_use: WU-AUROC 0.4630, 95% CI [0.3601, 0.5650] includes or lies below 0.5
- k=10 computer_use: cohort FPR 0.0268 deviates from 0.10 by more than 0.05
- k=10 computer_use: information effect -0.0154 [-0.1546, +0.1294] (checkpoint below frozen 75% on identical units)
- k=20 swe: WU-AUROC 0.5063, 95% CI [0.4931, 0.5191] includes or lies below 0.5
- k=20 swe: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=20 swe: information effect -0.0245 [-0.0420, -0.0059] (checkpoint below frozen 75% on identical units)
- k=20 mcp: WU-AUROC 0.4898, 95% CI [0.4352, 0.5508] includes or lies below 0.5
- k=20 mcp: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=20 mcp: information effect -0.0658 [-0.1434, +0.0076] (checkpoint below frozen 75% on identical units)
- k=20 general_assistant: WU-AUROC 0.4844, 95% CI [0.4505, 0.5181] includes or lies below 0.5
- k=20 general_assistant: cohort FPR 0.0000 deviates from 0.10 by more than 0.05
- k=20 general_assistant: information effect -0.0432 [-0.0903, -0.0005] (checkpoint below frozen 75% on identical units)
- k=20 computer_use: infeasible (target_mixed_units); coverage only

## Caveats

- Post-result exploratory: cannot alter the original no_signal branch, primary feature set, thresholds or claims; 3A outcome-by-length patterns were known when 3B was run (3B was frozen before 3A).
- The cohort conditions on reaching call k, which is itself post-decision information for short runs; the over-starting-runs denominators charge non-reaching runs as unalarmed.
- call_count is constant at a fixed call, so the call-count comparator is tied at 0.5 by construction; no advantage criterion is applied.
- Common-support effects compare against the frozen 75% scores, which use information after call k for most runs; they describe population and information shifts, not a deployable comparison.
- No run-level output is written; unit credits stay in memory.
