# Decision-Threshold Sensitivity

**Status:** Post-result descriptive. This report reads existing frozen results and operating audits. It fits no model, changes no feature, recalibrates no score, and selects no deployment threshold.

## Family Values

| Family | Within WU-AUROC | Transfer WU-AUROC | Call-count WU-AUROC | Transfer - count | Target deployment FPR | Target equal-unit FPR |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 0.5498 | 0.528 | 0.464 | 0.064 | 96.6% | 90.3% |
| MCP | 0.6025 | 0.531 | 0.424 | 0.107 | 0.3% | 0.2% |
| General assistance | 0.6304 | 0.600 | 0.364 | 0.236 | 0.5% | 0.7% |
| Computer use | 0.5817 | 0.478 | 0.423 | 0.055 | 53.1% | 50.1% |

## Single-Condition Sensitivity

| Condition | Setting | Families meeting | Count |
|---|---:|---|---:|
| Within-family WU-AUROC | >= 0.55 | MCP, General assistance, Computer use | 3 |
| Within-family WU-AUROC | >= 0.60 | MCP, General assistance | 2 |
| Within-family WU-AUROC | >= 0.65 | None | 0 |
| Transfer WU-AUROC | >= 0.50 | SWE, MCP, General assistance | 3 |
| Transfer WU-AUROC | >= 0.55 | General assistance | 1 |
| Transfer WU-AUROC | >= 0.60 | General assistance | 1 |
| Transfer - call count | >= 0.05 | SWE, MCP, General assistance, Computer use | 4 |
| Deployment target FPR deviation | <= 5 points | None | 0 |
| Deployment target FPR deviation | <= 10 points | MCP, General assistance | 2 |
| Deployment target FPR deviation | <= 20 points | MCP, General assistance | 2 |
| Equal-unit target FPR deviation | <= 5 points | None | 0 |
| Equal-unit target FPR deviation | <= 10 points | MCP, General assistance | 2 |
| Equal-unit target FPR deviation | <= 20 points | MCP, General assistance | 2 |
| Deployment target FPR band | 5-20% | None | 0 |
| Equal-unit target FPR band | 5-20% | None | 0 |

## Joint Portability Grid

Every cell also requires transfer minus call count >= 0.05. The frozen rule uses deployment FPR and needs at least three families; equal-unit FPR is an additional matched-weighting sensitivity.

| FPR weighting | Transfer bar | FPR tolerance | Families meeting all conditions | Count | Portable |
|---|---:|---:|---|---:|:---:|
| Deployment | 0.50 | +/-5 points | None | 0 | No |
| Deployment | 0.50 | +/-10 points | MCP, General assistance | 2 | No |
| Deployment | 0.50 | +/-20 points | MCP, General assistance | 2 | No |
| Deployment | 0.55 | +/-5 points | None | 0 | No |
| Deployment | 0.55 | +/-10 points | General assistance | 1 | No |
| Deployment | 0.55 | +/-20 points | General assistance | 1 | No |
| Deployment | 0.60 | +/-5 points | None | 0 | No |
| Deployment | 0.60 | +/-10 points | General assistance | 1 | No |
| Deployment | 0.60 | +/-20 points | General assistance | 1 | No |
| Equal-unit | 0.50 | +/-5 points | None | 0 | No |
| Equal-unit | 0.50 | +/-10 points | MCP, General assistance | 2 | No |
| Equal-unit | 0.50 | +/-20 points | MCP, General assistance | 2 | No |
| Equal-unit | 0.55 | +/-5 points | None | 0 | No |
| Equal-unit | 0.55 | +/-10 points | General assistance | 1 | No |
| Equal-unit | 0.55 | +/-20 points | General assistance | 1 | No |
| Equal-unit | 0.60 | +/-5 points | None | 0 | No |
| Equal-unit | 0.60 | +/-10 points | General assistance | 1 | No |
| Equal-unit | 0.60 | +/-20 points | General assistance | 1 | No |

## Reading

Changing the within-family bar changes how many families meet that single condition. Across both FPR weightings, at most 2 families meet transfer, gain, and alarm conditions jointly, below the required three. The direct 5-20% target-FPR band admits at most 0 families. The wider additive bands include zero and admit near-silent alarms. The frozen no_signal branch is unchanged.

Frozen result SHA-256: `ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`.
