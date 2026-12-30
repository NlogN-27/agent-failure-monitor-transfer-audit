# Experiment Protocol: Structural Failure Prediction Under Benchmark Shift

**Status:** design frozen conceptually, but the machine-readable preregistration remains a draft until adapter and overlap gates pass.  
**Primary analysis unit:** `(benchmark family, model/configuration, task)`.  
**Primary evaluation population:** units containing at least one successful and one failed independent run.

## 0. Identification principle

The paper concerns run-specific failure, not task difficulty or model capability. Therefore, its primary ranking statistic compares a successful and failed run only when model/configuration and task are identical.

For each eligible unit, construct all success-failure run pairs. If `s(r)` is predicted failure risk, pair credit is:

- 1 when `s(failure) > s(success)`;
- 0.5 for a tie;
- 0 otherwise.

Average pair credit within each unit, then average units equally within each held-out family. This **equal-unit within-unit AUROC** is the primary metric. It is not the pooled AUROC from arbitrary cross-task pairs.

## 1. Data acquisition and provenance

### 1.1 Pin sources

- Use AgentPile 0.3.1 at commit `c8095e2d96e83271f9acd7701ad20cbdca6b399f`.
- Pin all dataset revisions in source manifests.
- Store cryptographic hashes for acquired subsets.
- Keep downloaded corpora in caches, not in the repository.
- Do not redistribute source records when their license or terms prohibit it.

### 1.2 Outcome mappings

- SWE-Rebench, SWE-Gym, SWE-Smith: source `resolved` boolean.
- AgentDojo: source `utility`; exclude nulls and do not use `security` as a feature.
- MCPMark: `execution_result.success`; exclude explicit API and timeout failures before outcome analysis.
- Omnilingual-GAIA2: `success`; English only, `trace_published=true`, non-null outcome.

Keep the source label name and mapping in every derived row. Do not merge outcome semantics beyond binary prediction.

### 1.3 Unit identity

A repeated unit requires exact agreement on:

- canonical task ID;
- actual model or agent configuration;
- harness/configuration where available;
- benchmark version;
- user simulator and evaluation regime where applicable.

Do not merge translations, model aliases, regraded files, or changed harness configurations into one unit.

## 2. Adapter gate

Implement MCPMark and Omnilingual-GAIA2 readers that produce AgentPile/ATIF records.

For each reader:

1. preserve source ordering;
2. preserve actor roles;
3. bind calls and results only when the source supports the binding;
4. record generated IDs and pairing rules as provenance;
5. retain raw source references without exposing them as features;
6. attach task, model/configuration, outcome, dataset revision, and exclusion reason;
7. validate every emitted record against AgentPile/ATIF.

### Adapter pass criteria

- all accepted metadata rows resolve to exactly one trajectory;
- no duplicate run IDs;
- zero invalid ATIF records;
- outcome and unit IDs agree with source metadata on all rows;
- a stratified 25-run sample per family has zero critical role/order/call-result mismatches under manual or deterministic source comparison;
- all exclusions are counted by named reason;
- the emitted run count and mixed-unit count reproduce the metadata audit.

Any critical mismatch stops that adapter until fixed.

## 3. Independence and overlap gate

Before feature extraction:

1. exact-hash normalized task text;
2. MinHash task text and initial user instruction;
3. repository/issue identity for SWE, MCP filesystem/GitHub, and Terminal-Bench;
4. tool-schema and abstract event-alphabet similarity;
5. shared model/harness inventory;
6. duplicate trajectory-prefix hashes.

Cluster suspected duplicates across sources. Every cluster belongs wholly to one split. If MCPMark is structurally indistinguishable from SWE after tool-name removal, report service-specific results and make Notion/PostgreSQL the primary MCP subset. Terminal-Bench remains sensitivity-only unless it clears this gate.

### Independence pass criteria

- no exact task duplicate crosses families;
- all near-duplicate clusters are grouped;
- MCP Notion/PostgreSQL retain at least 50 mixed units;
- no family is defined solely by one model or one outcome-producing bug.

## 4. Structural feature specification

### 4.1 Core content-free features

The core representation is **actor-agnostic harness-visible structure** because Omnilingual-GAIA2 does not identify the issuer of read-only operations. No actor is inferred. Compute at 25%, 50%, 75%, and 100% of source event progress:

- total message, operation/call, and result event counts;
- call/result ratio and unresolved-call fraction;
- fraction of results explicitly marked as errors;
- unique abstract tool count and repeated-tool fraction;
- immediate retry rate;
- longest same-tool run;
- event-kind transition entropy and abstract transition n-grams;
- call-result alternation violations;
- normalized trajectory depth and remaining-open-call count;
- dependency graph node/edge count, maximum depth, width, fan-out, fan-in, orphan count, and cycle indicator where dependencies are supported.

Tool names become source-independent placeholders based on within-run first occurrence (`tool_1`, `tool_2`, ...). Raw names, message text, arguments, outputs, model names, benchmark names, pairing method, source format, and actor-specific counts are excluded from the primary feature set. Agent/user/environment counts appear only in a sensitivity table for sources with explicit attribution.

### 4.2 Coverage gate

A primary feature must be defined from equivalent source evidence in every family and have at least 95% coverage per family. Features that expose missingness or pairing conventions by source move to a source-specific sensitivity table.

### 4.3 Required comparators

- constant/prevalence;
- trajectory progress and length only;
- event counts only;
- error-keyword/content baseline, reported separately from content-free models;
- task-difficulty oracle using other runs, expected to score 0.5 under the within-unit metric;
- model-identity and dataset-identity baselines for pooled metrics only;
- canonical-path adherence using target successful traces as a clearly labeled **target-assisted comparator**, not a zero-target baseline.

## 5. Models

### Primary

1. L2-regularized logistic regression on core structural features.
2. Gradient-boosted trees on the same features.

### Training and calibration

- Train a pairwise L2 linear ranker on source-family mixed units. For every success-failure pair, include the feature difference in both directions with opposite labels; weight each unit and family equally.
- Fit a monotonic sigmoid calibration map on held-out **source-family validation runs only**. This supplies an absolute probability scale and the threshold that yields 10% source false alarms.
- Apply the ranker, calibration map, and threshold unchanged to the target family.
- Train a gradient-boosted ranker on source mixed units as the nonlinear comparison. Calibrate its scores under the same source-only procedure.
- Pooled run-level logistic regression is diagnostic, not primary, because it can learn stable task difficulty.

The primary ranking objective uses source-family within-unit pairwise differences. Source-only calibration converts rank scores into probabilities without using target labels.

### Secondary

- Group DRO or V-REx, only after primary models run.
- No GNN or language-model monitor unless the primary analysis reveals transferable signal and the short-paper schedule permits one bounded extension.

## 6. Splits and model selection

Run four outer folds after Gelato OSWorld passes its gates:

1. hold out SWE;
2. hold out computer use;
3. hold out MCP;
4. hold out general assistant.

Within each outer fold:

- keep tasks and near-duplicate clusters intact;
- choose hyperparameters using source families only;
- use leave-one-source-family-out validation and mean family score;
- never inspect target outcomes for feature selection, normalization, hyperparameters, or thresholds;
- fit preprocessing statistics on source runs only;
- run at least three fixed random seeds.

The primary operating threshold gives 10% false alarms on successful source-validation runs, with source families and model-task units weighted equally. Report target false-alarm and detection rates both (a) over all accepted target runs, which reflects deployment prevalence, and (b) over mixed units only, which holds model and task capability fixed.

## 7. Outcomes

### Primary

- equal-unit within-unit AUROC at 75% progress;
- difference between zero-target transfer AUROC and within-family grouped-CV AUROC;
- difference from the length-only baseline.

### Secondary

- within-unit AUROC at 25%, 50%, and 100%;
- per-family pooled AUROC and AUPRC;
- Brier score and debiased ECE;
- target true-positive rate and realized false-positive rate at the source threshold;
- worst-family and mean-family performance;
- target recalibration with 20 and 100 labeled target runs, explicitly separated from zero-target transfer.

### Statistical analysis

- task-cluster bootstrap confidence intervals;
- equal weight per eligible unit, then equal weight per family;
- report every family estimate;
- Holm correction across the four primary family contrasts;
- no pooled p-value claiming generalization from four families;
- three-seed mean, standard deviation, and all seed values.

## 8. Shortcut and falsification tests

1. Shuffle outcomes within each source unit: expected AUROC 0.5.
2. Predict benchmark family from primary features; report balanced accuracy.
3. Re-run without length/count features.
4. Re-run after within-family rank normalization of each continuous feature.
5. Compare pooled and within-unit AUROC and report the fraction of pooled pairs crossing units.
6. Remove error-related features.
7. Hold out model families that occur in multiple benchmark families.
8. Evaluate MCP services separately.

A high dataset-identity score does not invalidate the study by itself, but it limits any positive portability claim unless target ranking remains above the predefined threshold.

## 9. Execution gates

### Gate A: metadata — passed

The final primary families exceed 50 strict mixed units: SWE 2,205; MCP 462; general assistant 1,296; computer use 150.

### Gate B: adapters — passed

MCPMark, Omnilingual-GAIA2, Terminal-Bench 2, and Gelato OSWorld pass full-corpus validation. The primary families use MCPMark, Omnilingual-GAIA2, and Gelato alongside AgentPile's SWE sources.

### Gate C: independence and coverage — passed

AgentDojo has zero eligible same-configuration mixed units and Terminal-Bench 2 fails structural separation from SWE, so both are sensitivity-only. Gelato OSWorld passes all 11 independence criteria. The intended 13 features pass coverage across SWE, MCP, general assistant, and computer use.

### Gate D: frozen preregistration — passed

The final preregistration canonical SHA-256 is `9b00c6dc37a584edd0239d6b89a092da2c91d81fb1ddb612ba2b20593be35e59`; no failure-prediction result existed at freeze.

### Frozen experiment result — complete

The preregistered branch is **`no_signal`**. See `reports/failure_transfer_findings.md`.

## 10. Experiment sequence

1. Build and test the two adapters.
2. Run adapter fidelity and count checks.
3. Build overlap clusters and select primary MCP services.
4. Extract feature coverage only, without outcomes joined to features.
5. Freeze the accepted features.
6. Build grouped outer and inner splits.
7. Freeze the machine-readable preregistration.
8. Run trivial, length, count, and shortcut baselines.
9. Run within-family grouped references.
10. Run zero-target leave-one-family-out logistic regression.
11. Run gradient-boosted trees.
12. Run calibration and threshold-transfer analysis.
13. Execute falsification and sensitivity tests.
14. Classify the result using the predeclared branches in `SHORT_PAPER_OBJECTIVES.md`.
15. Write the short paper; do not add new model families after viewing primary results.

## 11. Stop rules

- Stop a source if license or terms do not permit research use.
- Stop an adapter on unresolved fidelity errors.
- Stop before training if fewer than four independent families retain 50 mixed units.
- Stop primary analysis if fewer than 12 equivalent core features survive coverage auditing.
- Stop model development if the “no usable structural signal” branch holds.
- Do not replace failed primary metrics with pooled AUROC.
