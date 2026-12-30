# AgentPile Dataset Suitability Audit

**Version:** AgentPile 0.3.1, commit `c8095e2`, current upstream at review time.  
**Method:** README, 14 manifests, loader source, and full loader runs for 11 datasets. AgentRewardBench (about 30 GB) and gated TRAIL were not downloaded.  
**Evidence:** run counts below are loader-computed except AgentRewardBench and TRAIL, which come from manifests/listings.

## Outcome-labeled candidates

| Dataset | Runs | Positive / negative | Tasks and repeats | Structural calls | Decision |
|---|---:|---:|---|---:|---|
| tau_bench | 4,950 | 2,073 / 2,877 (`db_match`) | 165 × 30 | 34,758 | Core; drop 94 empty placeholders |
| tau2_bench | 8,340 | 3,984 / 4,356 (score=1) | 278 × 30 | 113,603 | Core |
| swe_rebench_openhands | 67,074 | 32,161 / 34,913 | 6,306; up to 34 | 4.32M | Core; model and source confounded |
| swe_gym_openhands | 6,055 | 491 / 5,564 | 2,438; up to 10 | 106,882 | Core; severe imbalance |
| swe_smith | 24,100 | 9,427 / 14,673 | 10,637; up to 21 | Native 9,116 rows only | Core native subset only |
| agent_reward_bench | 1,302 | unknown until annotation audit | 351 listed tasks across web benchmarks | One parsed action/step | Conditional core |
| agentdojo | 15,095 | utility 9,760 / 5,322; 13 null | 138; attack variants | 39,367 | Separate injection family |
| swe_agent_nebius | 80,036 | 13,389 / 66,647 | 3,591; up to 125 | No structured calls | Text-structure sensitivity only |

The seven core candidates contain **111,932 runs** using only the 9,116 native SWE-Smith rows.

## Excluded from binary run-outcome transfer

| Dataset | Reason |
|---|---|
| Who&When | All 184 runs fail; useful only for localization |
| TRAIL | No binary outcome; 148 traces; gold answers can leak |
| MAST | Failure-mode labels but no task ID; one raw-log step/run |
| ADP | No useful failure labels; apparent success-only duplicates of other datasets |
| Trace Commons | 28 sessions; no outcome or task ID |
| CatchBench PRE | Tool-configuration records with no trajectories |

## Families

- **tau:** tau_bench and tau2_bench; treat as one because tasks may overlap.
- **SWE:** SWE-Rebench/OpenHands, SWE-Gym/OpenHands, native SWE-Smith.
- **web:** AgentRewardBench.
- **injection:** AgentDojo, analyzed separately because its failures arise under adversarial variants.

## Hazards to resolve in Phase 0

1. Harmonize outcomes without pretending they have identical semantics.
2. Count mixed-outcome (model, task) units; total runs are insufficient.
3. Audit AgentRewardBench class balance and duplicate annotator rows from its annotation table before any large download.
4. Check task overlap between tau/tau2 and shared repositories/issues across SWE sources.
5. Remove source-specific outcome leakage (`finish_reason`, `exit_status`, test flags, security/looping/optimality labels).
6. Preserve call/result pairing provenance: IDs, positional matching, and next-record matching are not equivalent.
7. Measure dataset-identity prediction from every feature family.
8. Never pool apparent ADP copies with their source datasets.
9. Report AgentDojo separately and verify the polarity of its security field if used in a sensitivity analysis.
10. Treat model-held-out results carefully: several models appear in more than one family under different versions, while SWE-Rebench has only one.

## Phase 0 measured result

A full AgentPile audit of every locally available core source processed 110,523 usable runs. Mixed-outcome `(model, task)` units were: SWE 2,349, injection 104, tau 0. Tau has many mixed tasks across its 30 models but exactly one run per model-task pair. AgentRewardBench also has one trajectory per agent-task and cannot supply repeated outcomes. The preregistered requirement was three families with at least 50 mixed units; only two pass. See `agentpile_failure_data_audit_findings.md`. Detector training stopped.

## Feasibility conclusion

AgentPile provides enough nominal data and at least four families, but the decisive quantity is still unknown: the number of mixed-outcome (model, task) units after deduplication and leakage removal. Phase 0 should compute that number before detector implementation.
