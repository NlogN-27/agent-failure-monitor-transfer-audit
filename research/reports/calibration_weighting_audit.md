# Calibration weighting audit (post-result diagnostic)

Deterministic reproduction of the frozen 75%-progress primary pairwise linear model; not a new prediction experiment. The frozen result branch (`no_signal`), threshold, calibration and every frozen artifact are unchanged. Weighted rates are descriptive.

- Frozen results: `reports/failure_transfer_results.json` SHA-256 `ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`
- Predictions: `reports/failure_transfer_primary_predictions.parquet` SHA-256 `ae791cdf3201403fbb516fb2e6c0ecfceb904164a350632f7e0a443cdfe53cf0`, logical SHA-256 `98d35830d9a312a699e95c150a822be67a2ab8e6a51565ce07cc17495eace64d`, 105,255 rows
- Reproduction: all four outer folds matched C, C-selection table, coefficients, calibration, threshold and aggregate metrics (rtol 1e-09, atol 1e-12); aggregates recomputed from the saved per-run rows also match.

## Exact confusion counts (all complete target runs, frozen threshold)

| Family | Runs | Failures | Successes | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWE | 82,245 | 46,141 | 36,104 | 40,281 | 34,880 | 1,224 | 5,860 |
| MCP | 9,644 | 7,876 | 1,768 | 501 | 5 | 1,763 | 7,375 |
| General assistant | 11,200 | 5,656 | 5,544 | 122 | 26 | 5,518 | 5,534 |
| Computer use | 2,166 | 958 | 1,208 | 178 | 642 | 566 | 780 |

Mixed-unit target runs:

| Family | Runs | TP | FP | TN | FN | FPR | TPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| SWE | 21,020 | 9,143 | 11,207 | 327 | 343 | 97.16% | 96.38% |
| MCP | 1,785 | 52 | 3 | 822 | 908 | 0.36% | 5.42% |
| General assistant | 3,618 | 57 | 9 | 1,816 | 1,736 | 0.49% | 3.18% |
| Computer use | 450 | 50 | 83 | 165 | 152 | 33.47% | 24.75% |

## False-alarm transport (source target 10%)

| Held-out family | Source cal. FPR unweighted | Source cal. FPR frozen-weighted | Target FPR unweighted | Target FPR equal-unit | Target TPR unweighted | Target TPR equal-unit |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 4.19% (-5.81 pp) | 8.85% (-1.15 pp) | 96.61% (+86.61 pp) | 90.31% (+80.31 pp) | 87.30% | 63.82% |
| MCP | 24.55% (+14.55 pp) | 9.99% (-0.01 pp) | 0.28% (-9.72 pp) | 0.22% (-9.78 pp) | 6.36% | 6.24% |
| General assistant | 29.99% (+19.99 pp) | 9.99% (-0.01 pp) | 0.47% (-9.53 pp) | 0.66% (-9.34 pp) | 2.16% | 2.59% |
| Computer use | 2.22% (-7.78 pp) | 9.42% (-0.58 pp) | 53.15% (+43.15 pp) | 50.07% (+40.07 pp) | 18.58% | 20.19% |

Parentheses: difference from 0.10. With one target family the frozen equal-family/equal-unit scheme reduces to equal-unit/equal-run weighting, so the equal-unit column is also the source-scheme target rate.

## Task-cluster bootstrap 95% intervals

2,000 resamples, seed 31415, clusters resampled within family; weights recomputed in every resample.

| Family | Clusters | Target FPR | Target TPR | FPR - 0.10 | Weighted FPR | Weighted FPR - 0.10 |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 13,377 | [96.13%, 97.00%] | [86.50%, 88.02%] | [+86.13 pp, +87.00 pp] | [89.07%, 91.36%] | [+79.07 pp, +81.36 pp] |
| MCP | 127 | [0.00%, 0.64%] | [5.45%, 7.37%] | [-10.00 pp, -9.36 pp] | [0.00%, 0.48%] | [-10.00 pp, -9.52 pp] |
| General assistant | 640 | [0.22%, 0.80%] | [1.67%, 2.68%] | [-9.78 pp, -9.20 pp] | [0.29%, 1.12%] | [-9.71 pp, -8.88 pp] |
| Computer use | 361 | [47.55%, 58.49%] | [14.32%, 23.09%] | [+37.55 pp, +48.49 pp] | [44.54%, 55.40%] | [+34.54 pp, +45.40 pp] |

## Interpretation

Rule: a family is calibrated when |FPR - 0.10| <= 0.05 (frozen criterion); weighting changes the interpretation if any family's verdict flips.

| Family | Unweighted within ±5 pp | Weighted within ±5 pp | Verdict changes | Weighted CI overlaps 5–15% |
|---|---|---|---|---|
| SWE | False | False | False | False |
| MCP | False | False | False | False |
| General assistant | False | False | False | False |
| Computer use | False | False | False | False |

SWE: source 4.19% unweighted / 8.85% weighted; target 96.61% unweighted / 90.31% equal-unit; MCP: source 24.55% unweighted / 9.99% weighted; target 0.28% unweighted / 0.22% equal-unit; General assistant: source 29.99% unweighted / 9.99% weighted; target 0.47% unweighted / 0.66% equal-unit; Computer use: source 2.22% unweighted / 9.42% weighted; target 53.15% unweighted / 50.07% equal-unit. Equal-unit weighting does not change the calibration-collapse interpretation: no family's verdict under the frozen ±5 pp criterion flips. This check rules out the tested aggregate weighting explanation; prevalence, unit composition, and other dataset shifts may still contribute.

## Method

- Each outer fold is refitted with the unchanged ftm.outer_fold (primary pairwise linear model, frozen C grid and leave-one-source-family-out C selection); tree, pooled, ablation and shuffle analyses are not run.
- Before any output is written, C, the C-selection table, coefficients, calibration slope/intercept/fallback, threshold, source row counts, isolation stages, target ranking, all-run and mixed-unit operating metrics, source-calibration metrics, source-eval ranking, primary_metrics entries and the frozen transfer AUROC bootstrap must equal failure_transfer_results.json within the stated tolerance.
- Alarm = calibrated risk >= frozen threshold, the frozen operating rule.
- Unweighted target rates are the preregistered deployment rates (clarification 8).
- Weighted false-alarm rates use ftm.run_weights over the evaluated successful runs, the scheme used to choose the frozen threshold; weighted detection rates use it over the evaluated failed runs.
- Source calibration rates use the complete source-family calibration-partition runs of the outer fold; the frozen-weighted source FPR is <= 0.10 by construction of the threshold.
- Bootstrap: within family, task clusters drawn with replacement using a fresh numpy.random.default_rng(31415) per family; 2,000 resamples; every statistic shares the draws; each drawn unit copy is its own unit when weights are recomputed; percentile intervals; point estimates are the original-sample values and stay primary.
- The prediction file holds identifiers, label, scores, threshold, alarm, mixed-unit membership and declared sensitivity memberships only; no task, message, tool, argument or output text.
