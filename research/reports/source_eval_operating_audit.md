# Source-evaluation operating-rate audit (post-result descriptive)

Deterministic reproduction of the frozen 75%-progress primary pairwise linear model; not a new prediction experiment. All rates below are post-result descriptive. The frozen result branch (`no_signal`), thresholds, calibration maps and every frozen artifact are unchanged.

- Frozen results: `reports/failure_transfer_results.json` SHA-256 `ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`
- Reproduction: all 4 outer folds matched the frozen C, C-selection table, coefficients, calibration, threshold, source row counts and metrics (rtol 1e-09, atol 1e-12) before any rate was derived; source-calibration and target counts and weighted rates also equal `reports/calibration_weighting_audit.json`.

## Denominators and confusion counts at the frozen threshold

Units and families count those with a successful run (FPR denominator) / a failed run (TPR denominator).

| Held-out family | Run set | Families | Clusters | Runs | Successes | Failures | Units (succ./fail.) | TP | FP | TN | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SWE | Source calibration | 3 | 170 | 3,450 | 1,362 | 2,088 | 571 / 779 | 234 | 57 | 1,305 | 1,854 |
| SWE | Source evaluation | 3 | 168 | 3,437 | 1,346 | 2,091 | 573 / 789 | 161 | 42 | 1,304 | 1,930 |
| SWE | Held-out target | 1 | 13,377 | 82,245 | 36,104 | 46,141 | 7,069 / 13,197 | 40,281 | 34,880 | 1,224 | 5,860 |
| MCP | Source calibration | 3 | 2,095 | 14,349 | 6,331 | 8,018 | 1,489 / 2,487 | 2,543 | 1,554 | 4,777 | 5,475 |
| MCP | Source evaluation | 3 | 2,227 | 14,349 | 6,298 | 8,051 | 1,498 / 2,542 | 2,720 | 1,689 | 4,609 | 5,331 |
| MCP | Held-out target | 1 | 127 | 9,644 | 1,768 | 7,876 | 765 / 2,461 | 501 | 5 | 1,763 | 7,375 |
| General assistant | Source calibration | 3 | 2,018 | 14,103 | 5,865 | 8,238 | 1,268 / 2,456 | 2,994 | 1,759 | 4,106 | 5,244 |
| General assistant | Source evaluation | 3 | 2,149 | 14,090 | 5,826 | 8,264 | 1,272 / 2,484 | 3,175 | 1,852 | 3,974 | 5,089 |
| General assistant | Held-out target | 1 | 640 | 11,200 | 5,544 | 5,656 | 2,486 / 2,546 | 122 | 26 | 5,518 | 5,534 |
| Computer use | Source calibration | 3 | 2,059 | 15,456 | 6,500 | 8,956 | 1,553 / 2,771 | 834 | 144 | 6,356 | 8,122 |
| Computer use | Source evaluation | 3 | 2,191 | 15,452 | 6,462 | 8,990 | 1,565 / 2,816 | 831 | 133 | 6,329 | 8,159 |
| Computer use | Held-out target | 1 | 361 | 2,166 | 1,208 | 958 | 470 / 402 | 178 | 642 | 566 | 780 |

## False-alarm rate (source target 0.10)

Parentheses: difference from 0.10. Equal-family on the target is equal-unit/equal-run (one family).

| Held-out family | Threshold | Achieved weighted cal. FPR | Scheme | Source calibration | Source evaluation | Source eval. 95% CI | Held-out target |
|---|---:|---:|---|---:|---:|---:|---:|
| SWE | 0.582323 | 8.85% (-1.15 pp) | deployment/run | 4.19% (-5.81 pp) | 3.12% (-6.88 pp) | [1.89%, 4.67%] | 96.61% (+86.61 pp) |
| SWE | 0.582323 | 8.85% (-1.15 pp) | equal-family/equal-unit/run | 8.85% (-1.15 pp) | 7.00% (-3.00 pp) | [4.11%, 10.50%] | 90.31% (+80.31 pp) |
| MCP | 0.561230 | 9.99% (-0.01 pp) | deployment/run | 24.55% (+14.55 pp) | 26.82% (+16.82 pp) | [24.67%, 28.98%] | 0.28% (-9.72 pp) |
| MCP | 0.561230 | 9.99% (-0.01 pp) | equal-family/equal-unit/run | 9.99% (-0.01 pp) | 10.32% (+0.32 pp) | [8.36%, 12.94%] | 0.22% (-9.78 pp) |
| General assistant | 0.634024 | 9.99% (-0.01 pp) | deployment/run | 29.99% (+19.99 pp) | 31.79% (+21.79 pp) | [29.15%, 34.54%] | 0.47% (-9.53 pp) |
| General assistant | 0.634024 | 9.99% (-0.01 pp) | equal-family/equal-unit/run | 9.99% (-0.01 pp) | 10.10% (+0.10 pp) | [8.13%, 12.65%] | 0.66% (-9.34 pp) |
| Computer use | 0.709217 | 9.42% (-0.58 pp) | deployment/run | 2.22% (-7.78 pp) | 2.06% (-7.94 pp) | [0.93%, 3.40%] | 53.15% (+43.15 pp) |
| Computer use | 0.709217 | 9.42% (-0.58 pp) | equal-family/equal-unit/run | 9.42% (-0.58 pp) | 6.22% (-3.78 pp) | [2.84%, 9.93%] | 50.07% (+40.07 pp) |

## Detection rate at the frozen threshold

| Held-out family | Scheme | Source calibration | Source evaluation | Source eval. 95% CI | Held-out target |
|---|---|---:|---:|---:|---:|
| SWE | deployment/run | 11.21% | 7.70% | [5.52%, 10.42%] | 87.30% |
| SWE | equal-family/equal-unit/run | 16.67% | 13.24% | [9.66%, 17.08%] | 63.82% |
| MCP | deployment/run | 31.72% | 33.78% | [31.43%, 36.12%] | 6.36% |
| MCP | equal-family/equal-unit/run | 7.85% | 9.80% | [7.51%, 12.76%] | 6.24% |
| General assistant | deployment/run | 36.34% | 38.42% | [35.80%, 40.97%] | 2.16% |
| General assistant | equal-family/equal-unit/run | 9.85% | 11.19% | [8.90%, 14.31%] | 2.59% |
| Computer use | deployment/run | 9.31% | 9.24% | [7.82%, 10.79%] | 18.58% |
| Computer use | equal-family/equal-unit/run | 20.87% | 19.53% | [16.24%, 23.33%] | 20.19% |

## Source-evaluation bootstrap of FPR - 0.10

2,000 task-cluster resamples within source family, seed 31415, equal-family aggregation retained; conditional on the frozen threshold.

| Held-out family | Source clusters (by family) | Deployment FPR - 0.10 | Equal-family FPR - 0.10 | Resamples missing a family (FPR/TPR) |
|---|---|---:|---:|---:|
| SWE | Computer use 54, General assistant 96, MCP 18 | -6.88 pp [-8.11 pp, -5.33 pp] | -3.00 pp [-5.89 pp, +0.50 pp] | 0 / 0 |
| MCP | Computer use 54, General assistant 96, SWE 2,077 | +16.82 pp [+14.67 pp, +18.98 pp] | +0.32 pp [-1.64 pp, +2.94 pp] | 0 / 0 |
| General assistant | Computer use 54, MCP 18, SWE 2,077 | +21.79 pp [+19.15 pp, +24.54 pp] | +0.10 pp [-1.87 pp, +2.65 pp] | 0 / 0 |
| Computer use | General assistant 96, MCP 18, SWE 2,077 | -7.94 pp [-9.07 pp, -6.60 pp] | -3.78 pp [-7.16 pp, -0.07 pp] | 0 / 0 |

## Per source family (equal-unit/run FPR)

| Held-out family | Source family | Cal. successes | Cal. FPR | Eval. successes | Eval. FPR | Eval. 95% CI | Eval. deployment FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| SWE | Computer use | 186 | 21.85% | 182 | 18.08% | [9.70%, 28.07%] | 17.03% |
| SWE | General assistant | 821 | 1.07% | 818 | 0.64% | [0.09%, 1.42%] | 0.61% |
| SWE | MCP | 355 | 3.62% | 346 | 2.29% | [0.00%, 5.95%] | 1.73% |
| MCP | Computer use | 186 | 7.43% | 182 | 5.63% | [0.00%, 13.24%] | 5.49% |
| MCP | General assistant | 821 | 0.00% | 818 | 0.00% | [0.00%, 0.00%] | 0.00% |
| MCP | SWE | 5,324 | 22.53% | 5,298 | 25.34% | [23.13%, 27.54%] | 31.69% |
| General assistant | Computer use | 186 | 7.43% | 182 | 5.63% | [0.00%, 13.24%] | 5.49% |
| General assistant | MCP | 355 | 0.60% | 346 | 0.00% | [0.00%, 0.00%] | 0.00% |
| General assistant | SWE | 5,324 | 21.92% | 5,298 | 24.68% | [22.50%, 26.87%] | 34.77% |
| Computer use | General assistant | 821 | 8.12% | 818 | 9.75% | [4.00%, 16.35%] | 11.37% |
| Computer use | MCP | 355 | 19.38% | 346 | 8.45% | [0.96%, 18.51%] | 9.83% |
| Computer use | SWE | 5,324 | 0.76% | 5,298 | 0.44% | [0.03%, 1.08%] | 0.11% |

## Descriptive reading

Reference band: |FPR - 0.10| <= 0.05, the frozen calibration criterion used as a descriptive reference only.

| Held-out family | Scheme | Cal. within band | Eval. within band | Eval. CI contains 0.10 | Target within band | Eval. CI contains target rate |
|---|---|---|---|---|---|---|
| SWE | deployment/run | False | False | False | False | False |
| SWE | equal-family/equal-unit/run | True | True | True | False | False |
| MCP | deployment/run | False | False | False | False | False |
| MCP | equal-family/equal-unit/run | True | True | True | False | False |
| General assistant | deployment/run | False | False | False | False | False |
| General assistant | equal-family/equal-unit/run | True | True | True | False | False |
| Computer use | deployment/run | False | False | False | False | False |
| Computer use | equal-family/equal-unit/run | True | True | False | False | False |

SWE held out: achieved weighted calibration FPR 8.85%; source-evaluation FPR 7.00% equal-family [4.11%, 10.50%] / 3.12% deployment; target FPR 90.31% equal-unit / 96.61% deployment; MCP held out: achieved weighted calibration FPR 9.99%; source-evaluation FPR 10.32% equal-family [8.36%, 12.94%] / 26.82% deployment; target FPR 0.22% equal-unit / 0.28% deployment; General assistant held out: achieved weighted calibration FPR 9.99%; source-evaluation FPR 10.10% equal-family [8.13%, 12.65%] / 31.79% deployment; target FPR 0.66% equal-unit / 0.47% deployment; Computer use held out: achieved weighted calibration FPR 9.42%; source-evaluation FPR 6.22% equal-family [2.84%, 9.93%] / 2.06% deployment; target FPR 50.07% equal-unit / 53.15% deployment. Under the threshold's own equal-family/equal-unit/run weighting, the source-evaluation 95% interval contains 0.10 in 3 of 4 folds (SWE, MCP, General assistant), the source-evaluation point lies within ±5 pp of 0.10 in 4 of 4 (SWE, MCP, General assistant, Computer use), and the held-out target rate lies within ±5 pp in 0 of 4 (none); the target rate falls inside the source-evaluation interval in 0 of 4 (none). These are post-result descriptive quantities, not preregistered tests.

## Method

- Every quantity in this report is post-result descriptive: computed after the frozen result, not preregistered, and it changes no frozen quantity or the no_signal branch.
- The four outer folds are refitted with the unchanged ftm.outer_fold (primary pairwise linear model at 75% progress); tree, pooled, ablation and shuffle analyses are not run.
- Before any rate is derived, all four folds are verified with the unchanged manuscript_analysis.verify_fold (C, C-selection table, coefficients, calibration, threshold, source row counts, isolation stages, target ranking, operating metrics, source-calibration metrics, source-eval ranking, primary_metrics and the frozen transfer AUROC bootstrap) and the rebuilt calibration, source-evaluation and target masks must reproduce the frozen source row counts, source-calibration and target operating metrics and source-eval ranking (rtol 1e-09, atol 1e-12).
- After derivation the source-calibration and target confusion counts, threshold and weighted rates must equal reports/calibration_weighting_audit.json, which is read only.
- Alarm = calibrated risk >= frozen threshold of the fold; the same map and threshold are applied to all three run sets.
- Source calibration = complete source-family calibration-partition runs; source evaluation = complete source-family source_eval-partition runs, unused by any fitting, selection, calibration or threshold stage; target = all complete held-out-family runs.
- deployment/run: every run counts once. equal-family/equal-unit/run: ftm.run_weights over the successful runs (false-alarm) or failed runs (detection) of the set; on source calibration this is the achieved weighted calibration rate, <= 0.10 by construction; with one target family it is equal unit, equal run within unit.
- Source-evaluation bootstrap: task clusters resampled with replacement within each source family at its own cluster count; one numpy.random.default_rng(31415) per outer fold drawing families in sorted order; 2,000 resamples; drawn unit copies are separate units when weights are recomputed; equal-family aggregation retained in every resample; threshold and calibration held at their frozen values; percentile intervals; point estimates are the original-sample values.
- The ±5 pp band around 0.10 is the frozen calibration criterion, used here as a descriptive reference, not a test.
