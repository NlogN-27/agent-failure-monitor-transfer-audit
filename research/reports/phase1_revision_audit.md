# Phase 1 revision audit

**Status:** Post-result descriptive. No model was fitted and no frozen result, score, calibration map, or threshold was changed.

## Population flow

| Family | Accepted | Complete | Mixed runs | Mixed units | Mixed clusters | Other complete |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 82,245 | 82,245 | 21,020 | 2,205 | 2,105 | 61,225 |
| MCP | 9,652 | 9,644 | 1,785 | 461 | 99 | 7,859 |
| Gen. assist. | 11,513 | 11,200 | 3,618 | 1,219 | 536 | 7,582 |
| Comp. use | 2,166 | 2,166 | 450 | 150 | 109 | 1,716 |
| **Total** | **105,576** | **105,255** | **26,873** | **4,035** | — | **78,382** |

## Operating point

| Family | TP | FP | FN | TN | Precision | Recall | Alert rate | Prevalence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SWE | 40,281 | 34,880 | 5,860 | 1,224 | 53.59% | 87.30% | 91.39% | 56.10% |
| MCP | 501 | 5 | 7,375 | 1,763 | 99.01% | 6.36% | 5.25% | 81.67% |
| Gen. assist. | 122 | 26 | 5,534 | 5,518 | 82.43% | 2.16% | 1.32% | 50.50% |
| Comp. use | 178 | 642 | 780 | 566 | 21.71% | 18.58% | 37.86% | 44.23% |

## Mixed versus other complete runs

| Family | All FPR/TPR | Mixed FPR/TPR | Other FPR/TPR |
|---|---:|---:|---:|
| SWE | 96.61/87.30 | 97.16/96.38 | 96.35/84.95 |
| MCP | 0.28/6.36 | 0.36/5.42 | 0.21/6.49 |
| Gen. assist. | 0.47/2.16 | 0.49/3.18 | 0.46/1.68 |
| Comp. use | 53.15/18.58 | 33.47/24.75 | 58.23/16.93 |

## Calibration policy

| Held out | Slope | Intercept | Threshold | Weighted calibration FPR |
|---|---:|---:|---:|---:|
| SWE | 0.1048 | 0.2445 | 0.5823 | 8.85% |
| MCP | 0.0537 | 0.2185 | 0.5612 | 9.99% |
| Gen. assist. | 0.0646 | 0.5312 | 0.6340 | 9.99% |
| Comp. use | 0.3673 | 0.5811 | 0.7092 | 9.42% |

## Comparator WU-AUROC

| Family | Transfer | Count | Pooled linear | Tree | Canonical | Canonical units |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 0.528 | 0.464 | 0.535 | 0.502 | 0.513 | 54/2205 |
| MCP | 0.531 | 0.424 | 0.471 | 0.468 | 0.576 | 437/461 |
| Gen. assist. | 0.600 | 0.364 | 0.378 | 0.433 | 0.622 | 1066/1219 |
| Comp. use | 0.478 | 0.423 | 0.415 | 0.432 | 0.536 | 49/150 |

## Recalibration fallback overlap

| Calibration | FPR <1% | FPR >95% | Not extreme |
|---|---:|---:|---:|
| Fallback | 12 | 4 | 0 |
| No fallback | 2 | 4 | 2 |

Frozen result SHA-256: `ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`.
