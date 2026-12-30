# Plan: Structural Failure Prediction Under Benchmark Shift

**Status:** steered for a major-venue main-track short paper. Literature, metadata, adapter, independence, and feature-coverage gates passed; preregistration preparation remains. No failure-prediction detector has been trained.  
**Working title:** *Do Agent Failure Monitors Travel? Structural Prediction Under Benchmark Shift*  
**Platform:** AgentPile 0.3.1 / ATIF v1.7.

## Objective

Measure whether content-free structural features that distinguish successful and failed runs of the same model on the same task retain ranking and calibration when an entire benchmark family is absent from training.

The contribution is the controlled transfer diagnosis, not a new detector architecture and not AgentPile itself.

## Primary design

Four intended primary benchmark families are:

- SWE: 2,205 strict mixed `(model, task, configuration)` units;
- MCP/MCPMark: 462 strict mixed units;
- general assistant/English Omnilingual-GAIA2: 1,296 strict mixed units;
- computer use/Gelato OSWorld: 150 strict mixed units.

AgentDojo is sensitivity-only because its nominal mixed units compare different attack configurations. Terminal-Bench 2 is sensitivity-only because it fails the predeclared structural-independence criterion against SWE.

Run four leave-one-family-out folds. The target family supplies no labels for feature selection, normalization, hyperparameter selection, or the primary alarm threshold. The primary metric is equal-unit within-unit AUROC at 75% trajectory progress. The primary threshold targets 10% false alarms on source validation.

## Paper questions

1. Does structural prediction work within each family?
2. How much ranking survives zero-target benchmark-family transfer?
3. Does source-selected calibration survive?
4. Are apparent gains explained by length, task difficulty, model identity, or source identity?

## Models

Primary models are L2 logistic regression and gradient-boosted trees over content-free structural features. A within-unit conditional or pairwise training objective is primary; pooled ERM is diagnostic. Group DRO or V-REx is secondary. No GNN or language-model monitor is planned unless the primary study first establishes transferable signal.

## Gates

1. **Literature:** passed narrowly. External transfer exists; complete zero-target structural transfer with within-unit controls remains open. Canonical Path Deviation occupies within-benchmark structural drift.
2. **Metadata:** passed. See `reports/external_failure_data_audit.json`.
3. **Adapters:** passed. MCPMark converts 9,652 accepted runs (474 mixed units), Omnilingual-GAIA2 converts 11,513 (1,296), and Terminal-Bench 2 converts 29,103 (1,968), with zero invalid records, duplicate IDs, conflicts, or source mismatches. See `reports/external_adapter_full_validation.json`.
4. **Independence:** passed with Gelato OSWorld. All 11 criteria pass: no cross-family task/trajectory/repository matches; strict mixed units are SWE 2,205, MCP 462, general assistant 1,296, and computer use 150; two computer-use agents contribute mixed units; removing every harness-bug run leaves 107; computer use is structurally separated from SWE. Separation from the one-dataset MCP and general-assistant families remains descriptive rather than testable against within-family variation.
5. **Feature coverage:** passed with Gelato OSWorld. All 24 candidates pass; the intended 13-feature set passes after excluding symbol bigrams and convention-sensitive `mean_reuse_distance`.
6. **Source identity:** passed the pre-freeze rule. The intended 13 features identify family at balanced accuracy 0.6624, below the 0.80 warning threshold; call count alone scores 0.4700. The probe has no outcome access.
7. **Preregistration:** frozen before any failure-prediction result. Raw SHA `9a967136...`, canonical SHA `9b00c6dc...`; dataset manifest `f149a285...`; feature table `bf8338b...`; 13 features and four families fixed.

## Result

The frozen experiment completed under canonical preregistration SHA `9b00c6dc...` and selected the preregistered **`no_signal`** branch. At 75% progress, zero-target transfer AUROC is 0.528 (SWE), 0.531 (MCP), 0.600 (general assistant), and 0.478 (computer use). Every within-family reference is below the required 0.65. Source-selected target false-alarm rates range from 0.3% to 96.6% instead of 10%. Per the stop rule, model development ends. See `reports/failure_transfer_findings.md`.

## Result interpretation

- Portable ranking and calibration;
- ranking transfers but calibration fails;
- benchmark-specific structural signal;
- no usable within-family signal;
- mixed family-dependent result.

The numerical branch conditions are in `SHORT_PAPER_OBJECTIVES.md` and `manifests/failure_transfer_preregistration_draft.json`.

## Execution order

1. Implement and validate external adapters.
2. Run overlap and family-independence audit.
3. Extract feature coverage without joining outcomes.
4. Freeze accepted features and grouped splits.
5. Freeze the preregistration.
6. Run trivial and shortcut baselines.
7. Run within-family references.
8. Run zero-target logistic and tree models.
9. Analyze calibration, falsifications, and sensitivity conditions.
10. Classify the result under the predeclared branch and write the short paper.

## Scope

Terminal-Bench 2 is sensitivity-only because it failed the frozen separation criterion. Multi-trial tau logs were not needed. The completed study excludes localization, repair, semantic reasoning analysis, causal claims, and post-result model proliferation.

Detailed protocol: `AGENTPILE_SHORT_PAPER_EXPERIMENT.md`. Literature boundary: `AGENTPILE_FAILURE_TRANSFER_LITERATURE_REVIEW.md`. Source discovery: `reports/external_failure_dataset_discovery.md`.
