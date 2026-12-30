# AgentPile Failure-Transfer Phase 0 Findings

**Date:** November 9, 2026  
**AgentPile:** 0.3.1, commit `c8095e2d96e83271f9acd7701ad20cbdca6b399f`  
**Result:** AgentPile-only feasibility gate failed; detector training is paused while external datasets are sought.

## Gate

The literature review required run-specific evaluation within the same `(model, task)` unit. The Phase 0 continuation rule required at least three benchmark families with at least 50 mixed-outcome `(model, task)` units each.

| Family | Dataset | Runs used | Tasks | Tasks mixed if model is ignored | Mixed `(model, task)` units |
|---|---|---:|---:|---:|---:|
| tau | tau_bench | 4,856 | 165 | 121 | **0** |
| tau | tau2_bench | 8,340 | 278 | 270 | **0** |
| SWE | swe_rebench_openhands | 67,074 | 6,306 | 1,741 | 1,741 |
| SWE | swe_gym_openhands | 6,055 | 2,438 | 188 | 160 |
| SWE | swe_smith (native) | 9,116 | 5,215 | 474 | 448 |
| injection | agentdojo | 15,082 | 138 | 96 | 104 |

Family totals:

- SWE: 2,349 mixed `(model, task)` units — passes.
- Injection: 104 — passes.
- Tau: 0 — fails.
- Web: not loaded; AgentRewardBench stores one trajectory per `(agent, task)` and therefore cannot add repeated outcomes within that unit. Its 106 duplicate annotation rows are annotations, not repeated runs.

Only two AgentPile-provided families pass the 50-unit bar; three were required. **The AgentPile-only gate failed. This does not stop the topic:** the next phase searches Hugging Face, benchmark repositories, and paper artifacts for another independent family with repeated same-model, same-task attempts. A qualifying source will be normalized through AgentPile/ATIF before the training preregistration is frozen.

## Why tau changes the conclusion

Tau-bench and tau2-bench each contain one run for every model-task pair: 30 models × 165 or 278 tasks. Most tasks have both successful and failed models (121 and 270 respectively), but no model attempts the same task twice. A task-stratified detector could therefore distinguish strong from weak models or exploit model-specific behavior; it cannot isolate why one stochastic run succeeds while another run from the same policy fails.

Ignoring model identity after seeing this result would weaken the estimand and recreate the confounding identified by the literature review. It is not adopted post hoc.

## Data-quality checks

- All six loaded datasets matched the source revisions in `manifests/agentpile_failure_datasets.json`.
- Tau-bench’s 94 empty placeholder failures were removed using AgentPile’s preserved empty task text; AgentPile represents them as one placeholder step, not zero steps.
- AgentDojo’s 13 null utility outcomes were excluded.
- The audit processed 110,523 usable runs across the six loaded datasets.
- Exact normalized task-text hashes found no cross-dataset matches, but this is incomplete: tau2 and several SWE sources lack clean `task.text`, so semantic/repository overlap remains unaudited.

## Decision

Pause detector training under the feasibility rule. Do not relax `(model, task)` to task-only evaluation or present a cross-family claim from only SWE and AgentDojo.

Continue data discovery beyond AgentPile's built-in catalog. A qualifying dataset needs an independent benchmark family, repeated stochastic attempts by the same agent/model on the same task, mixed outcomes, usable trajectory structure, and a license permitting research use. Convert qualifying data through a new AgentPile loader or ATIF adapter, rerun Phase 0, and freeze the training preregistration only if the three-family gate passes.

## Artifacts

- `AGENTPILE_FAILURE_TRANSFER_LITERATURE_REVIEW.md`
- `AGENTPILE_FAILURE_TRANSFER_PLAN.md`
- `manifests/agentpile_failure_datasets.json`
- `scripts/audit_agentpile_failure_data.py`
- `src/trace_slicing/agentpile_audit.py`
- `tests/test_agentpile_audit.py`
- `reports/agentpile_failure_data_audit.json`
- `reports/agentpile_failure_data_audit_plan.json`

Content based on AgentPile and linked publications was rephrased for compliance with licensing restrictions.
