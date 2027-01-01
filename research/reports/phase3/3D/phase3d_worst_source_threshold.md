# Phase 3D: source-only worst-family threshold (post-result exploratory)

Original branch `no_signal` and every frozen artifact are unchanged. All quantities are post-result exploratory and carry no confirmatory weight. No savings claim is made; detection cost is reported.

- Verification: 4 outer folds reproduced the frozen results before derivation.
- Infeasible folds: none

## Thresholds

| Held-out family | Unchanged | Worst-source primary | Binding family (primary) | Worst-source secondary | Binding family (secondary) |
|---|---:|---:|---|---:|---|
| SWE | 0.582323 | 0.602465 | Computer use | 0.600857 | Computer use |
| MCP | 0.561230 | 0.563863 | SWE | 0.564584 | SWE |
| General assistant | 0.634024 | 0.637505 | SWE | 0.638659 | SWE |
| Computer use | 0.709217 | 0.747155 | MCP | 0.735077 | MCP |

## Source calibration FPR by family (primary weighting)

| Held-out family | Source family | Successes | Unchanged | Worst-source primary |
|---|---|---:|---:|---:|
| SWE | Computer use | 186 | 21.85% | 8.78% |
| SWE | General assistant | 821 | 1.07% | 0.00% |
| SWE | MCP | 355 | 3.62% | 0.60% |
| MCP | Computer use | 186 | 7.43% | 7.43% |
| MCP | General assistant | 821 | 0.00% | 0.00% |
| MCP | SWE | 5,324 | 22.53% | 10.00% |
| General assistant | Computer use | 186 | 7.43% | 7.43% |
| General assistant | MCP | 355 | 0.60% | 0.60% |
| General assistant | SWE | 5,324 | 21.92% | 10.00% |
| Computer use | General assistant | 821 | 8.12% | 5.57% |
| Computer use | MCP | 355 | 19.38% | 9.66% |
| Computer use | SWE | 5,324 | 0.76% | 0.00% |

## Unused source evaluation

| Held-out family | Policy | Worst-family FPR (primary) [95% CI] | Worst family | Equal-family FPR (primary) | Pooled FPR | Pooled recall | Pooled precision | Alerts |
|---|---|---:|---|---:|---:|---:|---:|---:|
| SWE | Unchanged (frozen) | 18.08% [9.70%, 28.07%] | Computer use | 7.00% | 3.12% | 7.70% | 79.31% | 203 |
| SWE | Worst-source primary | 5.63% [0.00%, 13.24%] | Computer use | 1.88% | 0.74% | 4.11% | 89.58% | 96 |
| SWE | Worst-source secondary | 5.63% [0.00%, 13.24%] | Computer use | 1.88% | 0.74% | 4.16% | 89.69% | 97 |
| MCP | Unchanged (frozen) | 25.34% [23.13%, 27.54%] | SWE | 10.32% | 26.82% | 33.78% | 61.69% | 4,409 |
| MCP | Worst-source primary | 11.29% [9.89%, 13.51%] | SWE | 5.64% | 11.97% | 19.72% | 67.81% | 2,342 |
| MCP | Worst-source secondary | 8.72% [7.49%, 13.24%] | SWE | 4.78% | 9.24% | 16.37% | 69.37% | 1,900 |
| General assistant | Unchanged (frozen) | 24.68% [22.50%, 26.87%] | SWE | 10.10% | 31.79% | 38.42% | 63.16% | 5,027 |
| General assistant | Worst-source primary | 11.82% [10.32%, 13.85%] | SWE | 5.82% | 14.40% | 23.27% | 69.62% | 2,762 |
| General assistant | Worst-source secondary | 9.23% [7.88%, 13.24%] | SWE | 4.95% | 10.61% | 19.30% | 72.07% | 2,213 |
| Computer use | Unchanged (frozen) | 9.75% [5.74%, 18.89%] | General assistant | 6.22% | 2.06% | 9.24% | 86.20% | 964 |
| Computer use | Worst-source primary | 6.27% [2.76%, 12.17%] | General assistant | 3.29% | 1.21% | 7.71% | 89.88% | 771 |
| Computer use | Worst-source secondary | 6.68% [3.19%, 13.93%] | General assistant | 4.11% | 1.44% | 8.09% | 88.66% | 820 |

## Held-out target, all runs

| Held-out family | Policy | Runs | Alerts | FPR [95% CI] | Recall [95% CI] | Precision | FPR (primary) | Recall (primary) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SWE | Unchanged (frozen) | 82,245 | 75,161 | 96.61% [96.13%, 97.00%] | 87.30% [86.50%, 88.02%] | 53.59% | 90.31% | 63.82% |
| SWE | Worst-source primary | 82,245 | 47,200 | 57.72% [56.55%, 58.81%] | 57.13% [55.99%, 58.27%] | 55.85% | 42.77% | 32.14% |
| SWE | Worst-source secondary | 82,245 | 51,597 | 64.06% [62.92%, 65.13%] | 61.70% [60.58%, 62.79%] | 55.17% | 48.77% | 35.96% |
| MCP | Unchanged (frozen) | 9,644 | 506 | 0.28% [0.00%, 0.64%] | 6.36% [5.45%, 7.37%] | 99.01% | 0.22% | 6.24% |
| MCP | Worst-source primary | 9,644 | 498 | 0.23% [0.00%, 0.57%] | 6.27% [5.37%, 7.29%] | 99.20% | 0.17% | 6.17% |
| MCP | Worst-source secondary | 9,644 | 497 | 0.17% [0.00%, 0.50%] | 6.27% [5.37%, 7.29%] | 99.40% | 0.11% | 6.17% |
| General assistant | Unchanged (frozen) | 11,200 | 148 | 0.47% [0.22%, 0.80%] | 2.16% [1.67%, 2.68%] | 82.43% | 0.66% | 2.59% |
| General assistant | Worst-source primary | 11,200 | 111 | 0.27% [0.11%, 0.48%] | 1.70% [1.27%, 2.14%] | 86.49% | 0.38% | 2.04% |
| General assistant | Worst-source secondary | 11,200 | 103 | 0.20% [0.07%, 0.35%] | 1.63% [1.23%, 2.05%] | 89.32% | 0.24% | 1.95% |
| Computer use | Unchanged (frozen) | 2,166 | 820 | 53.15% [47.55%, 58.49%] | 18.58% [14.32%, 23.09%] | 21.71% | 50.07% | 20.19% |
| Computer use | Worst-source primary | 2,166 | 632 | 41.14% [35.46%, 46.73%] | 14.09% [10.23%, 18.51%] | 21.36% | 38.72% | 15.30% |
| Computer use | Worst-source secondary | 2,166 | 674 | 44.12% [38.56%, 49.54%] | 14.72% [10.83%, 19.10%] | 20.92% | 41.45% | 15.80% |

## Held-out target, mixed-unit runs

| Held-out family | Policy | Runs | Alerts | FPR [95% CI] | Recall [95% CI] | Precision | FPR (primary) | Recall (primary) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SWE | Unchanged (frozen) | 21,020 | 20,350 | 97.16% [96.42%, 97.76%] | 96.38% [95.42%, 97.17%] | 44.93% | 93.04% | 91.88% |
| SWE | Worst-source primary | 21,020 | 14,299 | 66.58% [64.61%, 68.31%] | 69.79% [67.82%, 71.67%] | 46.30% | 60.56% | 61.43% |
| SWE | Worst-source secondary | 21,020 | 15,285 | 71.64% [69.80%, 73.24%] | 74.02% [72.06%, 75.86%] | 45.94% | 65.29% | 65.87% |
| MCP | Unchanged (frozen) | 1,785 | 55 | 0.36% [0.00%, 0.76%] | 5.42% [3.59%, 7.40%] | 94.55% | 0.25% | 5.31% |
| MCP | Worst-source primary | 1,785 | 54 | 0.24% [0.00%, 0.58%] | 5.42% [3.59%, 7.40%] | 96.30% | 0.18% | 5.31% |
| MCP | Worst-source secondary | 1,785 | 53 | 0.12% [0.00%, 0.38%] | 5.42% [3.59%, 7.40%] | 98.11% | 0.07% | 5.31% |
| General assistant | Unchanged (frozen) | 3,618 | 66 | 0.49% [0.21%, 0.83%] | 3.18% [2.27%, 4.15%] | 86.36% | 0.66% | 3.36% |
| General assistant | Worst-source primary | 3,618 | 54 | 0.22% [0.05%, 0.45%] | 2.79% [1.96%, 3.70%] | 92.59% | 0.29% | 2.87% |
| General assistant | Worst-source secondary | 3,618 | 51 | 0.11% [0.00%, 0.28%] | 2.73% [1.91%, 3.65%] | 96.08% | 0.12% | 2.79% |
| Computer use | Unchanged (frozen) | 450 | 133 | 33.47% [25.40%, 42.37%] | 24.75% [17.27%, 33.00%] | 37.59% | 32.67% | 25.67% |
| Computer use | Worst-source primary | 450 | 101 | 25.00% [17.18%, 33.33%] | 19.31% [12.21%, 26.96%] | 38.61% | 24.67% | 19.67% |
| Computer use | Worst-source secondary | 450 | 103 | 25.81% [17.86%, 33.99%] | 19.31% [12.21%, 26.96%] | 37.86% | 25.67% | 19.67% |

## Paired differences, worst-source primary minus unchanged

Fixed thresholds; same bootstrap draws for both policies.

| Held-out family | Set | FPR diff [95% CI] | Recall diff [95% CI] | Precision diff [95% CI] | Alert-rate diff [95% CI] |
|---|---|---:|---:|---:|---:|
| SWE | source_eval | -2.38 pp [-3.68 pp, -1.37 pp] | -3.59 pp [-5.34 pp, -2.13 pp] | +10.27 pp [+2.10 pp, +19.11 pp] | -3.11 pp [-4.45 pp, -2.02 pp] |
| SWE | target | -38.88 pp [-39.86 pp, -37.94 pp] | -30.17 pp [-30.98 pp, -29.37 pp] | +2.25 pp [+1.75 pp, +2.80 pp] | -34.00 pp [-34.66 pp, -33.32 pp] |
| SWE | target_mixed | -30.59 pp [-32.32 pp, -29.08 pp] | -26.60 pp [-28.22 pp, -25.06 pp] | +1.37 pp [+0.71 pp, +2.09 pp] | -28.79 pp [-30.13 pp, -27.49 pp] |
| MCP | source_eval | -14.85 pp [-16.02 pp, -13.74 pp] | -14.06 pp [-15.17 pp, -12.97 pp] | +6.11 pp [+4.38 pp, +7.86 pp] | -14.41 pp [-15.22 pp, -13.63 pp] |
| MCP | target | -0.06 pp [-0.20 pp, +0.00 pp] | -0.09 pp [-0.19 pp, -0.01 pp] | +0.18 pp [-0.03 pp, +0.66 pp] | -0.08 pp [-0.17 pp, -0.02 pp] |
| MCP | target_mixed | -0.12 pp [-0.40 pp, +0.00 pp] | +0.00 pp [+0.00 pp, +0.00 pp] | +1.75 pp [+0.00 pp, +5.56 pp] | -0.06 pp [-0.18 pp, +0.00 pp] |
| General assistant | source_eval | -17.39 pp [-19.01 pp, -15.95 pp] | -15.15 pp [-16.42 pp, -13.95 pp] | +6.46 pp [+4.65 pp, +8.18 pp] | -16.08 pp [-17.08 pp, -15.17 pp] |
| General assistant | target | -0.20 pp [-0.37 pp, -0.07 pp] | -0.46 pp [-0.76 pp, -0.23 pp] | +4.05 pp [+0.23 pp, +8.08 pp] | -0.33 pp [-0.51 pp, -0.18 pp] |
| General assistant | target_mixed | -0.27 pp [-0.55 pp, -0.06 pp] | -0.39 pp [-0.75 pp, -0.11 pp] | +6.23 pp [+1.00 pp, +12.76 pp] | -0.33 pp [-0.60 pp, -0.11 pp] |
| Computer use | source_eval | -0.85 pp [-1.51 pp, -0.32 pp] | -1.54 pp [-1.89 pp, -1.18 pp] | +3.68 pp [+0.59 pp, +7.54 pp] | -1.25 pp [-1.59 pp, -0.94 pp] |
| Computer use | target | -12.00 pp [-15.01 pp, -9.29 pp] | -4.49 pp [-6.17 pp, -2.99 pp] | -0.35 pp [-2.46 pp, +1.79 pp] | -8.68 pp [-10.62 pp, -6.93 pp] |
| Computer use | target_mixed | -8.47 pp [-13.15 pp, -4.17 pp] | -5.45 pp [-9.14 pp, -2.44 pp] | +1.02 pp [-3.63 pp, +6.13 pp] | -7.11 pp [-10.67 pp, -4.08 pp] |

## Holm-adjusted bootstrap p-values (target all runs)

| Contrast | Statistic | SWE | MCP | General assistant | Computer use |
|---|---|---:|---:|---:|---:|
| primary_contrast: worst_source_primary_minus_unchanged | pooled.false_alarm_rate | 0.0000 / 0.0000 | 0.6980 / 0.6980 | 0.0010 / 0.0020 | 0.0000 / 0.0000 |
| detection_cost_contrast: worst_source_primary_minus_unchanged | pooled.recall | 0.0000 / 0.0000 | 0.0130 / 0.0130 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |
| secondary_weighting_contrast: worst_source_secondary_minus_unchanged | pooled.false_alarm_rate | 0.0000 / 0.0000 | 0.2560 / 0.2560 | 0.0000 / 0.0000 | 0.0000 / 0.0000 |

Cells: raw / Holm.

## Detection cost and no-alert policies

| Held-out family | Set | Policy | Additional missed failures | False alarms removed | Alerts removed | Recall change | No alerts |
|---|---|---|---:|---:|---:|---:|---|
| SWE | target | Worst-source primary | 13,922 | 14,039 | 27,961 | -30.17 pp | False |
| SWE | target | Worst-source secondary | 11,814 | 11,750 | 23,564 | -25.60 pp | False |
| SWE | target_mixed | Worst-source primary | 2,523 | 3,528 | 6,051 | -26.60 pp | False |
| SWE | target_mixed | Worst-source secondary | 2,121 | 2,944 | 5,065 | -22.36 pp | False |
| SWE | source_eval | Worst-source primary | 75 | 32 | 107 | -3.59 pp | False |
| SWE | source_eval | Worst-source secondary | 74 | 32 | 106 | -3.54 pp | False |
| MCP | target | Worst-source primary | 7 | 1 | 8 | -0.09 pp | False |
| MCP | target | Worst-source secondary | 7 | 2 | 9 | -0.09 pp | False |
| MCP | target_mixed | Worst-source primary | 0 | 1 | 1 | +0.00 pp | False |
| MCP | target_mixed | Worst-source secondary | 0 | 2 | 2 | +0.00 pp | False |
| MCP | source_eval | Worst-source primary | 1,132 | 935 | 2,067 | -14.06 pp | False |
| MCP | source_eval | Worst-source secondary | 1,402 | 1,107 | 2,509 | -17.41 pp | False |
| General assistant | target | Worst-source primary | 26 | 11 | 37 | -0.46 pp | False |
| General assistant | target | Worst-source secondary | 30 | 15 | 45 | -0.53 pp | False |
| General assistant | target_mixed | Worst-source primary | 7 | 5 | 12 | -0.39 pp | False |
| General assistant | target_mixed | Worst-source secondary | 8 | 7 | 15 | -0.45 pp | False |
| General assistant | source_eval | Worst-source primary | 1,252 | 1,013 | 2,265 | -15.15 pp | False |
| General assistant | source_eval | Worst-source secondary | 1,580 | 1,234 | 2,814 | -19.12 pp | False |
| Computer use | target | Worst-source primary | 43 | 145 | 188 | -4.49 pp | False |
| Computer use | target | Worst-source secondary | 37 | 109 | 146 | -3.86 pp | False |
| Computer use | target_mixed | Worst-source primary | 11 | 21 | 32 | -5.45 pp | False |
| Computer use | target_mixed | Worst-source secondary | 11 | 19 | 30 | -5.45 pp | False |
| Computer use | source_eval | Worst-source primary | 138 | 55 | 193 | -1.54 pp | False |
| Computer use | source_eval | Worst-source secondary | 104 | 40 | 144 | -1.16 pp | False |

## Calibrated-risk distributions by outcome (target, all runs)

| Held-out family | Outcome | Runs | Median | P90 | Share >= unchanged | Share >= worst primary |
|---|---|---:|---:|---:|---:|---:|
| SWE | success | 36,104 | 0.6043 | 0.6167 | 96.61% | 57.72% |
| SWE | failure | 46,141 | 0.6049 | 0.6207 | 87.30% | 57.13% |
| MCP | success | 1,768 | 0.5348 | 0.5456 | 0.28% | 0.23% |
| MCP | failure | 7,876 | 0.5371 | 0.5491 | 6.36% | 6.27% |
| General assistant | success | 5,544 | 0.6088 | 0.6152 | 0.47% | 0.27% |
| General assistant | failure | 5,656 | 0.6089 | 0.6154 | 2.16% | 1.70% |
| Computer use | success | 1,208 | 0.7149 | 0.9004 | 53.15% | 41.14% |
| Computer use | failure | 958 | 0.6252 | 0.7746 | 18.58% | 14.09% |

Full quantiles for every run set, family and policy are in the JSON.

## Reading

SWE held out: threshold 0.5823 -> 0.6025; unused-source worst-family FPR 18.08% -> 5.63%; target FPR 96.61% -> 57.72%, recall 87.30% -> 57.13%, alerts 75,161 -> 47,200; 13,922 additional missed failures; MCP held out: threshold 0.5612 -> 0.5639; unused-source worst-family FPR 25.34% -> 11.29%; target FPR 0.28% -> 0.23%, recall 6.36% -> 6.27%, alerts 506 -> 498; 7 additional missed failures; General assistant held out: threshold 0.6340 -> 0.6375; unused-source worst-family FPR 24.68% -> 11.82%; target FPR 0.47% -> 0.27%, recall 2.16% -> 1.70%, alerts 148 -> 111; 26 additional missed failures; Computer use held out: threshold 0.7092 -> 0.7472; unused-source worst-family FPR 9.75% -> 6.27%; target FPR 53.15% -> 41.14%, recall 18.58% -> 14.09%, alerts 820 -> 632; 43 additional missed failures. Target all-run FPR is at or below 0.10 under the worst-source primary threshold in 2 of 4 folds (MCP, General assistant). Post-result exploratory; no savings claim.

## Method

- Post-result exploratory (Phase 3D). The original no_signal branch, primary features, frozen thresholds and claims are unchanged.
- All four 75%-progress outer folds were refitted with the unchanged ftm.outer_fold and verified with source_eval_operating_audit.verify_all (manuscript_analysis.verify_fold plus rebuilt-mask checks, rtol 1e-09, atol 1e-12) before any threshold was derived. Scorer and calibration map are those refitted values; only the threshold changes.
- Candidates: unique calibrated risks of successful source-calibration runs plus nextafter above the maximum (frozen candidate set); alert = risk >= t (frozen tie convention). Applying ftm.select_threshold to the same candidates reproduces each frozen threshold.
- Worst-source threshold: smallest candidate with false-alarm share <= 0.10 + 1e-12 in every source calibration family. Primary within-family weighting: equal strict unit, then equal run within unit. Secondary: equal run. No other ceiling was evaluated.
- Feasibility: every source calibration family needs at least 50 successful runs.
- Evaluation sets: unused source_eval runs of the source families; all complete held-out target runs; target runs in units with both outcomes (mixed). Pooled = every run once. Worst family = maximum per-family FPR; equal-family = mean over families.
- Paired bootstraps: 2,000 task-cluster resamples within family (source_eval: each source family in sorted order from one default_rng(31415); target: one family, same seed), thresholds fixed, all policies on identical draws; percentile intervals; two-sided bootstrap p = 2*min(P(d<=0), P(d>=0)).
- Holm adjustment over the four held-out families for the designated contrast: target all-run pooled FPR, worst-source primary minus unchanged. Recall (detection cost) and the secondary-weighting contrast are Holm-adjusted separately and are descriptive.
- Detection cost is reported as additional missed failures and recall change. Fewer alerts are reported as counts only; no cost-savings claim is made.
