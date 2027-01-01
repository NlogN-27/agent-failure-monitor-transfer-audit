# Failure-Transfer Experiment: Findings

**Date:** November 11, 2026  
**Preregistration:** raw SHA-256 `9a967136977ebf6ccc2b1531e22cd43431c5f31e87110212587089d1330d3fad`; canonical SHA-256 `9b00c6dc37a584edd0239d6b89a092da2c91d81fb1ddb612ba2b20593be35e59`.  
**Results:** `failure_transfer_results.json`, SHA-256 `ea9e1254a87985f03fa8bf241ca18ab32a68470bfa09019267515bdf6858a6c9`.  
**Preregistered branch:** **`no_signal`**; stop further model development.

## Question

Do 13 content-free structural features retain run-specific failure ranking and source-calibrated alarm thresholds when transferred to an unseen benchmark family?

The primary metric compares successful and failed runs only within the same strict model/configuration-task unit. It therefore does not reward a detector for learning that one task, model, or benchmark is generally harder than another.

## Data and frozen design

| Family | Complete runs at 75% | Complete mixed units |
|---|---:|---:|
| SWE | 82,245 | 2,205 |
| MCP | 9,644 | 461 |
| General assistant | 11,200 | 1,219 |
| Computer use | 2,166 | 150 |

A pairwise L2 linear ranker was trained on three source families and tested zero-shot on the fourth. Features describe only call counts and abstract tool-use repetition/transition structure. Tool names, text, arguments, results, model names, benchmark names, actors, source formats, pairing conventions, and outcome-adjacent fields are excluded. The threshold was fixed to 10% weighted false alarms on source calibration data.

## Primary 75% results

| Held-out family | Within-family AUROC | Zero-target transfer AUROC (95% CI) | Call-count AUROC | Transfer − count (95% CI) | Target false-alarm rate |
|---|---:|---:|---:|---:|---:|
| SWE | 0.550 | 0.528 [0.513, 0.542] | 0.464 | +0.064 [0.040, 0.089] | **0.966** |
| MCP | 0.602 | 0.531 [0.497, 0.563] | 0.424 | +0.107 [0.059, 0.154] | **0.003** |
| General assistant | 0.630 | 0.600 [0.575, 0.625] | 0.364 | +0.236 [0.200, 0.275] | **0.005** |
| Computer use | 0.582 | 0.478 [0.409, 0.545] | 0.423 | +0.055 [0.003, 0.109] | **0.531** |

All four transfer-minus-count comparisons have Holm-adjusted one-sided p ≤ 0.0225, but this does not establish useful prediction: three transfer scores are near chance, computer use is below chance, and every within-family score misses the 0.65 prerequisite.

### Preregistered decision

- Families meeting the transfer ranking criterion: **general assistant only** (required: at least 3/4).
- Families meeting ranking and calibration: **none**.
- Families below the within-family 0.65 threshold: **4/4**.
- Branch: **`no_signal`**.

The method is not a candidate portable failure monitor. Per the stop rule, no deeper model or post-result feature search is allowed.

## Progress over the trajectory

| Family | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| SWE | 0.527 | 0.528 | 0.528 | 0.546 |
| MCP | 0.537 | 0.518 | 0.531 | 0.561 |
| General assistant | 0.526 | 0.529 | 0.600 | 0.615 |
| Computer use | 0.463 | 0.450 | 0.478 | 0.477 |

Only general assistant develops a moderate late signal. MCP improves slightly at completion. Computer-use structure remains anti-predictive or chance-like throughout.

## Calibration failure

The source-selected threshold targets a 10% false-alarm rate. At 75% progress, realized target rates are:

- SWE: 96.6%;
- computer use: 53.1%;
- general assistant: 0.47%;
- MCP: 0.28%.

Thus calibration fails in both directions. The same rank score can lead to nearly every successful SWE run being flagged and nearly no successful MCP/general-assistant run being flagged. Twenty- and 100-label target sigmoid recalibration is unstable and often collapses to an all-or-none alarm; it does not repair weak ranking.

## Difficulty confound

A target-label task-difficulty oracle is constant within each strict unit, so its within-unit AUROC is exactly 0.5. Its pooled AUROC is nevertheless:

- SWE: 0.989;
- computer use: 0.985;
- MCP: 0.985;
- general assistant: 0.965.

This demonstrates why pooled failure-prediction results can look excellent while providing no evidence about which stochastic run of the same model-task unit will fail.

## Other models and comparators

- Pooled linear models give within-unit AUROC 0.535 (SWE), 0.471 (MCP), 0.378 (general assistant), and 0.415 (computer use).
- Gradient-boosted trees give 0.502, 0.468, 0.433, and 0.432 respectively; all three seeds agree.
- Target-assisted canonical-path adherence reaches 0.513 (SWE, 54 eligible units), 0.576 (MCP, 437), 0.622 (general assistant, 1,066), and 0.536 (computer use, 49). It uses target outcomes and is not a zero-shot comparator.
- Shared-lineage exclusion leaves SWE at 0.522 and general assistant at 0.471. MCP and computer use are unavailable under the predeclared feasibility rule.

## Ablations and sensitivities

The little transferable signal depends on repetition structure rather than call count alone. Removing the repetition group lowers transfer AUROC to 0.472 (SWE), 0.503 (MCP), 0.527 (general assistant), and 0.412 (computer use). Removing call count alone changes less.

No declared subset rescues computer use or MCP:

| Sensitivity | Transfer AUROC | Within-family AUROC |
|---|---:|---:|
| Computer use, harness-bug runs removed | 0.477 | 0.612 |
| Computer use, Gelato agent only | 0.474 | 0.572 |
| Computer use, status-only removed | 0.478 | 0.582 |
| Computer use, step-gap runs removed | 0.486 | 0.614 |
| MCP, Notion + PostgreSQL only | 0.562 | 0.596 |

MCP service transfer ranges from 0.459 (Playwright) to 0.622 (Notion). SWE-Rebench transfers at 0.540, SWE-Smith at 0.484, and the small 16-unit SWE-Gym subset at 0.438.

## Interpretation

Three conclusions are supported:

1. **Simple structural signatures are not strong run-specific failure predictors.** They miss the preregistered within-family bar in every family, before transfer is considered.
2. **The limited signal does not port consistently.** General assistance is the only held-out family at 0.60; MCP and computer-use intervals include chance.
3. **Alarm thresholds are highly deployment-specific.** Source-calibrated false-alarm rates range from 0.3% to 96.6% on new families.

The strongest empirical contribution is diagnostic rather than methodological: pooled and within-unit scores answer different questions, while content-free structural telemetry provides weak within-unit ranking and unusable cross-family calibration.

Post-result descriptive checks retain every fitted score and threshold. Computer-use all-run pooled AUROC is 0.268 overall and 0.264/0.272 within the two recorded agents, so agent mixing does not explain the low aggregate. Among 313 truncated general-assistance traces, 185 fail (59.1%) versus 50.5% of retained complete runs (Pearson $\chi^2=9.02$, $p=.0027$), so truncation exclusion may bias that family estimate.

## Development decision

Stop model development for this frozen study. Do not add a GNN, language-model monitor, semantic features, new thresholds, or post-hoc feature engineering.

The reusable takeaway is the evaluation design: report within-unit ranking across repeated attempts, audit complete-family transfer, and test locked alarm thresholds under deployment shift. The linear detector is an evaluated baseline, not a proposed deployment method.

## Execution and validation

- Attempt 1 stopped on an implementation error before any score was printed or saved; complete-case masking was fixed and frozen as implementation v2 without changing the design.
- Attempt 2 hit the foreground tool's 30-minute limit before any score was printed or saved.
- Attempt 3 ran unchanged in the background and wrote the only results artifact.
- Frozen hashes, grouping invariants, and result provenance were verified after completion.
- JSON contains no NaN/Infinity tokens.
- Current full validation: 302 tests passed; Ruff clean.
- Post-result agent-stratified pooled AUROC groups unchanged prediction rows by the agent prefix in `unit_id`; truncation counts come from the frozen dataset manifest's `events_truncated` flag.
