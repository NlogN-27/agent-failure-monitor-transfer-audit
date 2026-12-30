# Short-Paper Project Objectives

**Working title:** *Do Agent Failure Monitors Travel? Structural Prediction Under Benchmark Shift*  
**Target:** a main-track short paper at a major NLP or software-engineering venue.  
**Status:** design stage; the literature and metadata-feasibility gates pass; adapters and overlap checks precede preregistration freeze.

## One-sentence objective

Measure whether content-free structural signals that distinguish successful and failed runs of the same model on the same task retain their ranking and calibration when transferred to an unseen agent-benchmark family.

## Why this fits a short paper

The paper asks one question and can reach a useful conclusion without proposing a new model. Prior work already finds structural failure signals within a benchmark and partial transfer across models or corpora. The missing test is a controlled, zero-target-data, leave-one-family-out comparison that removes task-difficulty and source-identity shortcuts.

AgentPile is the research infrastructure: it normalizes heterogeneous trajectories into provenance-preserving ATIF records. It is not the research subject and does not limit data acquisition.

## Primary objectives

1. **Quantify transfer.** Compare within-family and leave-one-family-out run-specific ranking at 75% trajectory progress.
2. **Separate ranking from calibration.** Test both within-unit AUROC and the realized target false-alarm rate at a source-selected threshold.
3. **Expose shortcuts.** Measure how much task difficulty, model identity, trajectory length, and benchmark identity account for apparent performance.
4. **Produce a reproducible evaluation asset.** Release source manifests, AgentPile/ATIF adapters where licenses allow, feature definitions, grouped split manifests, and analysis code.

## Primary benchmark families

| Family | Source | Eligible mixed `(model, task)` units | Role |
|---|---|---:|---|
| SWE | SWE-Rebench, SWE-Gym, native SWE-Smith through AgentPile | 2,349 | software-engineering family |
| Computer use | Gelato OSWorld trajectories | 150 strict units | GUI/computer-use family |
| MCP | MCPMark external logs | 474 locally reproduced | stateful application/MCP family |
| General assistant | English Omnilingual-GAIA2 external traces | 1,296 locally reproduced | dynamic assistant family |

AgentDojo and Terminal-Bench 2 are sensitivity datasets. AgentDojo changes attack configuration within nominal units; Terminal-Bench is structurally too close to SWE under the predeclared independence criterion. Multi-trial tau logs are optional.

## Research questions

- **RQ1, within-family signal:** Can content-free structural features rank successful and failed runs within the same `(model, task)` unit when trained and tested inside a family?
- **RQ2, zero-target transfer:** How much run-specific ranking survives when the target family is absent from training and model selection?
- **RQ3, calibration transfer:** Does a threshold fixed to 10% false alarms on source-family validation preserve that rate on the unseen family?
- **RQ4, shortcuts:** Can simple length, model, difficulty, or dataset-identity baselines explain the observed performance?

## Outcome branches

These branches are fixed before training and prevent post-hoc reframing:

- **Portable signal:** zero-target within-unit AUROC ≥0.60 and at least 0.05 above the length baseline in at least three of four held-out families; target false-alarm deviation ≤5 percentage points in those families.
- **Ranking transfers, calibration fails:** the ranking criterion holds, but target false-alarm deviation exceeds 5 points.
- **Benchmark-specific signal:** within-family AUROC ≥0.65 but leave-one-family-out AUROC drops by ≥0.10 or falls to ≤0.55 in at least three families.
- **No usable structural signal:** within-family AUROC is below 0.65 in at least three families. Stop model development; report only if the shortcut or data-validity analysis yields a clear contribution.
- **Mixed result:** none of the branches dominates. Report every family and avoid a universal claim.

## Scope exclusions

The short paper will not claim:

- the first cross-dataset failure detector;
- a universal or causal failure mechanism;
- failure localization or repair;
- a new deep architecture;
- deployment-ready early stopping;
- semantic analysis of private reasoning text;
- equivalence of source-specific outcome labels.

## Deliverables

1. frozen source and exclusion manifest;
2. tested MCPMark and Omnilingual-GAIA2 adapters;
3. normalized structural feature table with provenance;
4. frozen grouped split and training manifest;
5. four leave-one-family-out results plus within-family references;
6. shortcut, calibration, and sensitivity analyses;
7. a concise paper organized around one transfer figure and one calibration figure.

## Decision authority

Scientific validity takes priority over preserving the topic. Adapter fidelity, family independence, feature coverage, and mixed-unit gates can stop or narrow the experiment before training. The result branches govern interpretation after training.
