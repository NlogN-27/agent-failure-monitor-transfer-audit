# Failure-transfer experiment: method audit

**Audience:** collaborators and reviewers who need the exact behavior of the frozen failure-transfer implementation.
**Audit date:** 2026-11-27. **Scope:** read-only. No code, frozen artifact or manuscript was changed. All re-execution ran from `<scratch>`, which imports the frozen modules unchanged and writes only to `<scratch>`.

Paths below are relative to `research/` (`<research-root>`). Every section separates:

- **Frozen behavior**: what the preregistration, the clarification record and the v2-frozen code do. Fixed before any model result.
- **Post-result explanation**: descriptive analysis written after the results existed. It changes no frozen quantity and must not be presented as preregistered.

Abbreviations: WU-AUROC = equal-unit within-unit AUROC; SWE, MCP, GA (general assistant, Omnilingual-GAIA2), CU (computer use, Gelato OSWorld); FA = false-alarm rate.

---

## 0. Frozen state verified for this audit

| Artifact | Current SHA-256 (prefix) | Frozen reference | Match |
|---|---|---|---|
| `manifests/failure_transfer_preregistration.json` | `9a967136…` | `PREREG_RAW_SHA256` in `failure_transfer_model.py` | yes |
| `manifests/failure_transfer_implementation_clarifications.json` | `0bdb0421…` | `failure_transfer_implementation_v2.frozen` | yes |
| `src/trace_slicing/failure_transfer_model.py` | `3056c1cb…` | v2 marker | yes |
| `scripts/run_failure_transfer.py` | `43e70e8e…` | v2 marker | yes |
| `src/trace_slicing/target_assisted_baselines.py` | `dcd84f18…` | v2 marker | yes |
| `src/trace_slicing/structural_features.py` | `a03c442f…` | prereg `frozen_inputs.feature_code` | yes |
| `manifests/structural_feature_table.parquet` | `bf8338b6…` | prereg `frozen_inputs.feature_table` | yes |
| `reports/failure_transfer_plan.json` | `11d3f051…` | v2 `dry_plan_sha256` | yes |
| `reports/failure_transfer_results.json` | `ea9e1254…` | attempt 3 in `failure_transfer_execution_attempts.json` | yes |
| `reports/failure_transfer_execution_attempts.json` | `9e57561e…` | v2 marker says `99713897…` | **no** (see A15) |

`runner.prepare()` re-ran every frozen hash check, the complete-case count check (`ftm.check_frozen_counts`), the grouping-leak check (all six leak counts 0) and the sensitivity count check, and passed.

Re-execution of `ftm.outer_fold` at 75% for all four held-out families, primary and call-count-only (8 fits), reproduced C, every coefficient, the calibration slope and intercept, the threshold, target WU-AUROC and target FA exactly (identical to every printed digit) against `failure_transfer_results.json`.

---

## 1. Strict units, clusters, partitions and folds

### 1.1 Strict unit (frozen behavior)

A strict unit is "model-or-agent configuration plus task" (prereg `evaluation_unit`). The manifest `unit_id` is built in `scripts/build_failure_transfer_manifest.py:stream_records` as `f"{dataset}:{identity.unit_id}"`, with `"|{config}"` appended when the identity has a configuration. Identities come from `scripts/audit_family_independence.py`.

| Dataset | Exact `unit_id` | Source of each field |
|---|---|---|
| `swe_rebench_openhands` | `swe_rebench_openhands:Qwen3-Coder-480B-A35B-Instruct\|<task id>` | Model key is a hard-coded constant (`agentpile_audit.py:primary_model`) |
| `swe_gym_openhands` | `swe_gym_openhands:<run_id before "_maxiter_">\|<task id>\|<run_id minus trailing [-_]run_?\d+>` | `primary_model`; config regex `_RUN_SUFFIX` in `audit_family_independence.py` |
| `swe_smith` | `swe_smith:<dataset.model>\|<task id>` | `primary_model` |
| `mcpmark` | `mcpmark:<model_slug>__<service>/<task_dir>\|<reasoning_effort>\|<timeout>` | Directory path (`mcpmark_adapter.py:RunPath.unit_id`); config from `meta.json` (`audit_family_independence.py:mcpmark_runs`) |
| `omnilingual_gaia2` | `omnilingual_gaia2:omnilingual_gaia2/<submission>\|<harness>\|<model>\|<lang>\|<judge_model>\|<judge_prompt_version>\|<scenario_id>` | `omnilingual_gaia2_adapter.py:unit_id`, fields `UNIT_FIELDS` |
| `gelato_osworld` | `gelato_osworld:gelato_osworld/<agent dir>\|<domain>\|<task UUID>` | `gelato_osworld_adapter.py:unit_id` |

A **mixed unit** has at least one complete failed run and one complete successful run. It is recomputed at each progress level after complete-case exclusion (`failure_transfer_model.py:mixed_units`, called with the `complete(data, p)` mask). `y = 1` means failure.

Mixed-unit counts on all accepted runs and on complete runs at 75% (reproduced by `check_frozen_counts`):

| Family | Accepted runs | Strict mixed units | Complete runs @75 | Mixed units @75 | Units @75 | Singleton units @75 |
|---|---:|---:|---:|---:|---:|---:|
| SWE | 82,245 | 2,205 | 82,245 | 2,205 | 18,061 | 9,510 |
| MCP | 9,652 | 462 | 9,644 | 461 | 2,765 | 305 |
| GA | 11,513 | 1,296 | 11,200 | 1,219 | 3,813 | 50 |
| CU | 2,166 | 150 | 2,166 | 150 | 722 | 0 |

Mixed-unit sizes at 75% (from `<scratch>`): every CU mixed unit has 3 runs (98 with 1 failure, 52 with 2). GA mixed units have 2 or 3 runs (39 with n=2; 606 + 574 with n=3). MCP mixed units have 2 to 4 runs. SWE mixed units range from 2 to 33 runs (223 have n=2). Every mixed unit counts once in WU-AUROC regardless of size.

### 1.2 Duplicate-task cluster (frozen behavior)

`family_independence.py:FamilyIndependenceAudit.cluster_section` builds union-find components over task nodes `"<dataset>:<task_id>"`. Two nodes are linked when they share any of:

1. the SHA-256 of the normalized first user message (`text:` link, `add`, line 513);
2. the SHA-256 of the normalized task text (`text:` link, line 520);
3. a MinHash/LSH near-duplicate group of the first user instruction (`near_duplicate_groups`: 64 permutations, 16 bands, 5-word shingles, estimated Jaccard ≥ 0.8, after boilerplate filtering);
4. the normalized task id (casefold, non-alphanumerics removed; `tid:` link, line 521).

The cluster id is `"cl-" + sha256("\n".join(sorted(members)))[:12]`. `experiment_manifest.py:cluster_index` reproduces the audit's assignment hash, and `assign_groups` raises if a cluster spans families. A strict unit lies inside one task node, so inside one cluster (`check_invariants` raises otherwise). Cluster counts: SWE 13,377; MCP 127; GA 640; CU 361 (manifest `summary.family`).

### 1.3 Partitions and folds (frozen behavior)

`experiment_manifest.py:assign_groups` works within each family and within two strata: clusters holding at least one strict mixed unit (computed on **all accepted runs**, not complete cases) and clusters holding none. Clusters are ordered by `sha256(f"{salt}|{family}|{cluster}")`. Walking that order, a cluster's run-weight midpoint `(runs before + runs/2) / stratum runs` assigns it to `fit` (< 0.70), `calibration` (< 0.85) or `source_eval`. Folds use the same rule with `FOLD_SALT` and five equal bins. Units and clusters never cross partition, fold or family (`grouping_leaks` = 0 for all six checks).

---

## 2. Event counting by adapter (frozen behavior)

All 13 primary features are functions of the ordered list of tool calls only. `structural_features.py:operation_stream` turns `Run.events()` into `OperationEvent`s. Each event of kind `call` becomes one call, and its tool name becomes a within-run placeholder (`tool_1`, `tool_2`, … by first occurrence). Messages and results enter the stream but affect no primary feature; they matter only for where a prefix ends (Section 3) and for the sensitivity features. So the question "what counts as a call" is answered by each adapter.

### MCPMark (`src/trace_slicing/mcpmark_adapter.py:items_to_steps`)

- **Counted as a call:** each `function_call` item of `messages.json`, in item order. A call joins the agent step opened by the directly preceding assistant message or function call; otherwise it opens a new agent step with no message. Grouping does not change call order.
- **Not calls:** user/system/developer messages, assistant `message` items, `reasoning` items (agent steps with no message event), and `function_call_output` items (results bound by `call_id`).
- **Reused call ids** get ATIF ids `<call_id>#<n>`; each occurrence is still one call.
- **Missing name:** a call without a `name` member, or with a non-string name, gets `NAME_STAND_IN` plus `function_name_state: "missing"` or `function_name_raw`. `structural_features.py:_name_missing` treats either marker as missing, so the run's prefix loses every tool-identity feature (Section 4).
- **Run acceptance:** `exclusion_reason` drops model aliases (`MCP_ALIASES`), explicit API/timeout errors and non-boolean `execution_result.success`.

### Omnilingual-GAIA2 (`src/trace_slicing/omnilingual_gaia2_adapter.py:convert_row`)

- One ATIF step per source event, in source order.
- **Counted as a call:** every event that is not `AgentUserInterface.send_message_to_agent` with `is_agent=false`. That covers agent actions (`is_agent=true`), environment-originated writes (`is_agent=false, write=true`) and unattributed reads (`is_agent=false, write=false`). The tool name is `<app>__<fn>`.
- **Not calls:** user-channel messages (ATIF user steps). `reasoning`, `agent_response` and `judgments` are not converted.
- Each call's result comes from the same source event (`paired_by="same_source_event"`).
- **Truncation:** the source caps `events` at 150 entries. A row with `len(events) < n_events` is flagged `events_truncated=true`. `structural_features.py:extract_features` then sets **all** core features, `call_count` included, to null at every progress level (`trace_truncated`).
- Event mix over accepted English rows (`reports/external_adapter_full_validation.json`, `omnilingual_gaia2.event_roles`): unattributed 224,238; agent 70,501; environment 4,682; user 13,743. So 74.9% of GA "calls" are unattributed reads, 23.5% are agent actions and 1.6% are environment writes. GA `call_count` is not an agent-only count.

### Gelato OSWorld (`src/trace_slicing/gelato_osworld_adapter.py:convert_run`)

- `traj.jsonl` must be one non-empty line holding a JSON list.
- **Counted as a call:** each call item (any item without a `type` key), one ATIF agent step with one call.
- **Not calls:** status items `{type: ...}` (`TERMINATE`, `INFEASIBLE`), which become agent steps with no message and no call.
- **Missing name:** a missing, empty or non-string `name` becomes `""` with `function_name_raw` set, which `_name_missing` treats as missing.
- **Outcome:** `float(result.txt) == 1.0`; partial scores are failures.
- Adapter-report counts: 32,432 call items and 2,166 status items (TERMINATE 1,652, INFEASIBLE 514).
- The 55 `status_only` runs have zero calls. They stay complete (Section 4).

### SWE (for completeness)

The AgentPile readers' `Run.events()` call events (`swe_smith` with `message_format="native"`, structured calls only).

---

## 3. Fractional-prefix rule (frozen behavior)

`structural_features.py:prefix(stream, progress)`:

```
positions = indices of call events in the stream
k   = ceil(progress * N / 100), computed exactly as -(-progress * N // 100)   # N = number of calls
end = positions[k] if k < N else len(stream)
return stream[:end]
```

The prefix keeps the first `k` calls and every event before call `k+1` (0-based `positions[k]`). That includes results and messages that follow call `k`. At 100%, or whenever `k == N`, the whole stream is kept. The ceiling is integer arithmetic, so it has no floating-point rounding. Progress is measured in **calls**, not in events, messages or steps.

Calls kept (`k`), checked with the frozen function:

| N calls | 25% | 50% | 75% | 100% |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 1 | 1 | 2 | 2 |
| 3 | 1 | 2 | 3 | 3 |
| 4 | 1 | 2 | 3 | 4 |
| 5 | 2 | 3 | 4 | 5 |
| 7 | 2 | 4 | 6 | 7 |
| 10 | 3 | 5 | 8 | 10 |

Consequences:

- For N ≤ 3 the 75% prefix equals the full run on every call-based feature. For N = 1, all four levels are identical.
- Zero-call runs keep the whole stream at every level.
- Example stream `[msg, call a, result, msg, call b, result, call a, call c, result]` (N = 4). At 25%, k = 1 and the prefix is `[msg, call a, result, msg]`, so the message after call 1 is kept. At 75%, k = 3 and the prefix ends just before `call c`.

---

## 4. Missing-feature handling (frozen behavior)

**Feature level** (`structural_features.py:features_from_stream`, `extract_features`):

- **Truncated trace:** all core features are null at all levels (`trace_truncated`). This affects only GA: 313 runs at every level.
- **Any unnamed call inside the prefix:** `call_count` is defined, and every tool-identity feature is null (`tool_name_missing`). This affects only MCP: 1, 7, 8 and 13 runs at 25/50/75/100%. Prefixes are nested, so a run missing at level p is missing at every later level.
- **Zero denominators:** with no calls, every rate is 0. With fewer than two calls, every transition rate is 0. Entropies of empty distributions are 0. These values are defined, not missing. In the frozen table, 55 CU runs and 203 MCP runs have `call_count = 0` at every level. All their features are 0, so their scores tie within a unit.
- `mean_reuse_distance` is excluded from the primary set because its zero convention conflates "no reuse" with a distance (prereg `excluded_features`).

**Table level** (`feature_table.py:run_rows`): nulls are stored with one `unavailable_reason`. More than one reason in a row raises `TableError`.

**Model level** (`failure_transfer_model.py`):

- `build_data` maps null to NaN.
- `complete(data, p)` is true only when all 13 features are non-NaN at level p. No imputation and no missingness indicators.
- The complete sets are nested: complete@100 ⊆ @75 ⊆ @50 ⊆ @25 (verified).
- Every fit, calibration, threshold and metric mask starts from `complete(data, p)`. This includes the call-count-only comparator, which therefore uses the same 13-feature complete-case population as the primary model, not a larger call-count-complete population.
- `Ranker.score` (the v2 bug fix) scores only rows complete on the ranker's own columns and returns NaN elsewhere. The metrics never read those rows.

**Effect on mixed units:** GA loses 77 mixed units (1,296 to 1,219) and MCP loses 1 (462 to 461) at 75%.

---

## 5. Ranking metric, training pairs and a worked mixed-unit example

### 5.1 Frozen behavior

`unit_credits(scores, y, units, mask)` computes, for each unit in `mask` with both outcomes, the mean over all failure-success pairs of 1 if `s_fail > s_succ`, 0.5 if equal, 0 otherwise. The pair count is recorded with it. `within_unit_auroc` is the unweighted mean of unit credits. Ties are exact float equality.

`pair_examples(X, y, units, families)` builds the training data. For every failure-success pair in a fit-set mixed unit it adds `x_f − x_s` with label 1 and `−(x_f − x_s)` with label 0. Weights:

- each family gets total weight `U/F` (U = fit mixed units across the F fit families);
- each unit gets an equal share of its family;
- each pair gets an equal share of its unit;
- each mirrored example gets half of its pair.

The logistic regression has no intercept (`fit_intercept=False`), L2 penalty and lbfgs.

### 5.2 Worked example: one mixed unit (verified with the frozen functions)

Unit *m* has five complete runs. Raw rank scores: failures A = 0.8 and B = 0.3; successes C = 0.5, D = 0.3, E = 0.1.

| Pair | Comparison | Credit |
|---|---|---:|
| A–C | 0.8 > 0.5 | 1 |
| A–D | 0.8 > 0.3 | 1 |
| A–E | 0.8 > 0.1 | 1 |
| B–C | 0.3 < 0.5 | 0 |
| B–D | 0.3 = 0.3 | 0.5 |
| B–E | 0.3 > 0.1 | 1 |

Unit credit = 4.5 / 6 = **0.75**, with 6 pairs. `ftm.unit_credits` returns `(0.75, 6)`. A unit with 30 runs and 200 pairs gets the same single vote in the family mean as this unit.

**Training weights for the same unit.** Suppose the fit set holds family A with only unit *m* and family B with three 1-failure-1-success units, so U = 4 and F = 2. Each family then carries 2.0. Unit *m* carries 2.0, each of its 6 pairs carries 1/3, and each of its 12 mirrored examples carries 1/6. Each family-B unit carries 2/3, split over 2 mirrored examples of 1/3. Total weight = 4 = U. `ftm.pair_examples` returned exactly these weights.

---

## 6. Outer-fold populations (frozen behavior)

`outer_fold(data, progress, target, ...)` with `ok = complete(data, progress)` and `src = ok & family != target`:

| Stage | Rows | Weighting | Code |
|---|---|---|---|
| Scaler | all complete source `fit` runs, mixed or not | unweighted `StandardScaler` | `fit_pairwise` → `_scaler` |
| C selection | complete source `fit` runs; leave-one-source-family-out, 3 validations per C; each inner fit refits its own scaler on 2 families | pair weights; validation = WU-AUROC on the held-out family's fit-partition mixed units, averaged equally over the 3 families | `leave_one_group_out` |
| Final ranker | complete source `fit` runs, 3 families | pair weights (F = 3) | `fit_pairwise` |
| Calibration sigmoid | all complete source `calibration` runs, mixed or not | `run_weights` (equal family, unit, run; mean 1) | `fit_calibration` |
| Threshold | successful complete source `calibration` runs | `run_weights` recomputed on that successful subset | `select_threshold` |
| Source evaluation | complete source `source_eval` runs | WU-AUROC per source family and equal-family mean; descriptive only, never used for selection | `family_auroc` |
| Target | all complete target-family runs, **all three partitions** | Section 7 | `operating_metrics`, `unit_credits` |

`IsolationGuard(target_rows)` rejects target rows at `C_selection`, `pairwise_fit`, `scaler_fit`, `calibration` and `threshold_selection`. Results record exactly these five stages for every fold. Target rows are scored during inner C selection (`model.score(X)` over all rows), but those scores are discarded.

Populations at 75% (`reports/failure_transfer_plan.json`; source row counts match `results.by_progress.75.transfer.*.source_rows`):

| Held out | Fit runs / mixed units / pairs | Calibration runs (successes) | Source-eval runs | Target runs / mixed units / mixed-unit runs / within-unit pairs |
|---|---|---|---|---|
| SWE | 16,123 / 1,296 / 2,908 | 3,450 (1,362) | 3,437 | 82,245 / 2,205 / 21,020 / 39,629 |
| MCP | 66,913 / 2,502 / 30,184 | 14,349 (6,331) | 14,349 | 9,644 / 461 / 1,785 / 1,419 |
| GA | 65,862 / 1,946 / 29,436 | 14,103 (5,865) | 14,090 | 11,200 / 1,219 / 3,618 / 2,399 |
| CU | 72,181 / 2,719 / 30,958 | 15,456 (6,500) | 15,452 | 2,166 / 150 / 450 / 300 |

Fits per outer fold: 4 C values × 3 validations + 1 refit = 13 (`plan.fit_counts`).

---

## 7. Ranking versus alarm populations (frozen behavior)

| Quantity | Population | Score | Weighting | Result key |
|---|---|---|---|---|
| Target WU-AUROC (branch input) | complete target runs in mixed units | raw rank score | equal unit | `target_ranking.within_unit_auroc` |
| Pooled pairs / crossing share | all complete target runs | — | counts | `target_ranking.pooled_pairs*` |
| Target FA and detection, all runs (branch input via `fpr_deviation`) | **all** complete target runs, including all-success, all-failure and singleton units | calibrated risk ≥ threshold | **unweighted** (clarification 8) | `target_all_runs` |
| Target FA and detection, mixed-unit runs | complete runs of target mixed units | same | unweighted | `target_mixed_unit_runs` |
| Source calibration FA in results | all complete source calibration runs | same | **unweighted** | `source_calibration.false_alarm_rate` |
| Threshold target (≤ 10%) | successful complete source calibration runs | same | **weighted** | not stored; recomputed below |

Ranking never uses calibrated risk. The sigmoid is nondecreasing, so whenever the slope is positive an alarm on calibrated risk equals an alarm on raw score above a cut-point. The branch rule (`classify_branch`) uses WU-AUROC for ranking and `|target_all_runs FA − 0.10|` for calibration.

---

## 8. Calibration, threshold and a weighted false-alarm example

### 8.1 Frozen behavior

- `fit_calibration` fits an unregularized 1-D logistic regression of `y` on the raw score with run weights.
- If the slope is negative, it is replaced by slope 0 and intercept `logit(weighted failure prevalence)`, and `calibration_fallback = true`.
- `select_threshold(risk, w)` normalizes `w` to sum 1. Candidates are the distinct risks in ascending order plus `nextafter(max, +inf)`. It returns the first (smallest) candidate whose weighted share of `risk ≥ t` is at most `0.10 + 1e-12`.
- Runs with equal risk are flagged together or not at all. Ties resolve toward the higher threshold.
- With a fallback, all risks are equal, so the only feasible candidate is `nextafter(max)` and nothing is flagged. This happens in the call-count-only SWE hold-out at every progress level: target FA = 0 and detection = 0.

### 8.2 Worked example (verified with `ftm.run_weights` and `ftm.select_threshold`)

The successful source calibration runs come from two families:

- Family P: 5 units with 2 successful runs each. Each run weighs ½ × ⅕ × ½ = 0.05.
- Family Q: 1 unit with 2 successful runs. Each run weighs ½ × 1 × ½ = 0.25.

| Unit | Risks | Weight per run |
|---|---|---:|
| p1 | 0.95, 0.90 | 0.05 |
| p2 | 0.80, 0.70 | 0.05 |
| p3 | 0.60, 0.55 | 0.05 |
| p4 | 0.50, 0.45 | 0.05 |
| p5 | 0.40, 0.35 | 0.05 |
| q1 | 0.50, 0.40 | 0.25 |

Weighted share of `risk ≥ t`: 0.15 at t = 0.80 and 0.10 at t = 0.90. The smallest feasible candidate is therefore **t = 0.90**.

- The code computes the weighted share at 0.90 as 0.10000000000000002 and accepts it because of the `1e-12` tolerance.
- At t = 0.90, the unweighted source FA is 2/12 = **16.7%**.
- An unweighted rule would have chosen t = 0.95 (1/12 = 8.3%).
- **Tie case:** if p2's 0.80 run is changed to 0.90, the share at 0.90 becomes 0.15. The code then returns t = 0.95 with weighted share 0.05, so the tied group is excluded as a whole.
- **Transfer to a target:** t = 0.90 is applied unchanged. Four successful target runs with risks 0.92, 0.91, 0.50 and 0.30 give an unweighted target FA of 2/4 = 50%.

### 8.3 Real folds at 75% (recomputed in `/tmp`, not stored in the frozen results)

| Held out | Threshold | Weighted source FA | Weighted FA at next lower candidate | Unweighted source FA (results) | Unweighted source FA by source family | Target FA (unweighted) |
|---|---:|---:|---:|---:|---|---:|
| SWE | 0.58232 | 0.0885 | 0.1011 | 0.0419 | CU 0.210, GA 0.007, MCP 0.034 | 0.966 |
| MCP | 0.56123 | 0.0999 | 0.1000 | 0.2455 | CU 0.086, GA 0.000, SWE 0.289 | 0.0028 |
| GA | 0.63402 | 0.0999 | 0.1000 | 0.2999 | CU 0.086, MCP 0.008, SWE 0.327 | 0.0047 |
| CU | 0.70922 | 0.0942 | 0.1028 | 0.0222 | GA 0.086, MCP 0.177, SWE 0.002 | 0.531 |

These weighted source FA values match `reports/calibration_weighting_audit.md` (8.85%, 9.99%, 9.99%, 9.42%).

**Post-result explanation.** Even within the source calibration set, a single threshold flags very different shares of each source family's successes. In the GA hold-out it flags 32.7% of SWE successes and 0.8% of MCP successes. The equal-family weighted average lands near 10%, but the per-family rates are already far apart before any transfer.

---

## 9. Call-count-only comparator

### 9.1 Frozen behavior

`execute` calls `outer_fold(..., columns=("call_count",))` at every progress level. The pipeline, partitions, weights, complete-case mask (all 13 features), C grid, calibration and threshold are the same as for the primary model. The ranker is one standardized feature times one coefficient, with no intercept.

**C does not affect the ranking.** With a single feature and mirrored examples, the L2-penalized objective is convex in the scalar w, and its gradient at w = 0 is proportional to the weighted mean failure-minus-success difference. The sign of w therefore does not depend on C. Only its magnitude changes (inner fits: e.g. −0.238, −0.340, −0.357, −0.359 for C = 0.01 … 10). The score is `sign(w) × z(call_count)`, so every C gives the same ranking.

The validation means are equal to all 12 decimals in every outer fold (e.g. 0.4708523593633709 for all four C in the CU hold-out). The tie rule picks C = 0.01 at all 16 (progress × hold-out) combinations. Calibration absorbs the scale, because an unregularized sigmoid is invariant to positive rescaling of the score.

As a result, call-count-only target WU-AUROC equals either the target's raw call-count WU-AUROC or one minus it, depending only on the sign learned from the sources. Ties get 0.5 under both orientations.

### 9.2 Coefficient signs by outer fold (frozen results; reproduced)

| Held out | Sources | Coefficient @75 | Sign @25 / 50 / 100 | Target raw call-count WU-AUROC @75 | Call-count-only target WU-AUROC @75 | Calibration fallback |
|---|---|---:|---|---:|---:|---|
| SWE | MCP, GA, CU | −0.0477 | − / − / − | 0.536 | 0.464 (= 1 − 0.536) | yes, at all levels |
| MCP | SWE, GA, CU | +0.0806 | + / + / + | 0.424 | 0.424 | no |
| GA | SWE, MCP, CU | +0.2047 | + / + / + | 0.364 | 0.364 | no |
| CU | SWE, MCP, GA | −0.1281 | − / − / − | 0.577 | 0.423 (= 1 − 0.577) | no |

The "raw call-count WU-AUROC" column is the WU-AUROC of the raw `call_count` value on complete target runs at 75%, recomputed in `/tmp`. Above 0.5 means failed runs make more calls than successful runs of the same unit.

Inner two-family fits used in C selection (C = 0.01; the sign is the same for all C):

| Fit families | Coefficient |
|---|---:|
| CU + SWE | +0.371 |
| CU + MCP | +0.089 |
| MCP + SWE | +0.055 |
| CU + GA | −0.017 |
| GA + SWE | −0.116 |
| GA + MCP | −0.238 |

### 9.3 Post-result explanation

The families split two against two on the within-unit direction of call count: SWE (0.536) and CU (0.577) above 0.5, MCP (0.424) and GA (0.364) below. Leaving out any one family leaves two source families with the opposite direction and one with the same direction. In all four outer folds the learned sign was the target's opposite.

So "call count is below 0.5 everywhere" means the comparator was oriented the wrong way for each target. In SWE and CU, call count oriented toward the target's own direction would score 0.536 and 0.577. The frozen comparison "primary − call-count-only" (+0.055 to +0.236) partly measures this orientation, not only extra signal from the other 12 features.

The primary model's call-count coefficient is positive in all four outer fits (+0.254, +0.276, +0.376, +0.578 for SWE, MCP, GA, CU held out). That is a conditional effect given the other 12 features and is not comparable to the one-feature sign.

---

## 10. Within-family reference: tuning and scaling boundaries (frozen behavior)

`within_family_reference(data, progress, family, spec)` (clarification 6):

1. **Rows:** complete runs of the family across **all three partitions** (`fit`, `calibration`, `source_eval`). The partition labels are ignored here; the five manifest folds define the split.
2. **Outer loop:** for each fold k, the test rows are fold k and the training rows are the other four folds. `IsolationGuard(test | other families)` rejects both at every fit and selection stage.
3. **Inner C selection:** leave-one-fold-out over the four training folds. Each C is fitted 4 times on 3 folds and validated by WU-AUROC on the 4th; the 4 values are averaged and ties go to the smaller C. Every inner fit refits its own scaler on its own 3 folds.
4. **Refit:** on all four training folds, with a new scaler fitted on those rows. Pair weights reduce to equal unit (F = 1).
5. **Scoring:** only the test fold's rows are kept from each refit. Unit credits are pooled over the five test folds, and each unit appears in exactly one fold.
6. No calibration or threshold is computed. The reference is ranking-only.
7. 5 × (4 × 4 + 1) = 85 fits per family per progress level.

Chosen C varies by fold. At 75%: CU {10, 0.01, 10, 0.01, 10}; GA {10, 1, 0.1, 10, 0.1}; MCP {0.1, 0.1, 10, 1, 0.1}; SWE {0.1, 0.1, 1, 0.1, 0.1}.

Fold sizes at 75% (runs / mixed units; `plan.matrices.by_progress.75.within_family_reference_folds`):

| Family | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|
| SWE | 16,443 / 451 | 16,458 / 440 | 16,451 / 433 | 16,443 / 425 | 16,450 / 456 |
| MCP | 1,918 / 94 | 1,937 / 96 | 1,931 / 83 | 1,904 / 94 | 1,954 / 94 |
| GA | 2,252 / 230 | 2,240 / 262 | 2,232 / 233 | 2,251 / 257 | 2,225 / 237 |
| CU | 432 / 30 | 438 / 27 | 426 / 31 | 438 / 29 | 432 / 33 |

The reference and the transfer ranker differ in training data: about 80% of one family versus the 70% fit partition of three other families. They also differ in weighting: equal unit versus equal family then equal unit.

---

## 11. Task-difficulty oracle

### 11.1 Frozen behavior

`failure_transfer_model.py:difficulty_oracle(data, 75, target)` assigns each complete target run its unit's failure rate over complete target runs at 75%, **including the run itself**: `score[m] = data.y[m].mean()`. It reports `within_unit_auroc` and `pooled_metrics` on all complete target runs (pooled AUROC, AUPRC, Brier, debiased ECE). The clarification record (`difficulty_oracle`) and the prereg comparator ("expected 0.5 within unit") mark it as using target labels and not zero-target. It never enters the branch rule.

### 11.2 Why its WU-AUROC is exactly 0.5

Every run in a unit receives the identical float, so every within-unit pair has `diff == 0` exactly. Each pair gets credit 0.5, each unit credit is 0.5, and the mean is 0.5. Floating-point error cannot enter, because the same value is assigned to all members.

The 0.5 depends on the score being **constant within the unit**, not on the score being a difficulty measure. In the example of Section 5.2 (2 failures, 3 successes), the self-inclusive oracle gives all five runs 0.4, and the unit credit is 0.5. A leave-one-run-out rate is no longer constant: failures get (2−1)/4 = 0.25 and successes get 2/4 = 0.5, so the unit credit would be **0**. `ftm.unit_credits` confirms both values.

### 11.3 Self-contribution in the pooled AUROC

The frozen pooled AUROC (SWE 0.989, MCP 0.985, CU 0.985, GA 0.965) includes each run's own label in its score.

- For a singleton unit the score is the label itself. There are 9,510 singleton SWE units at 75%, 305 MCP, 50 GA and 0 CU.
- For an all-success or all-failure unit the score is exactly 0 or 1.

**Post-result explanation (not frozen, not a preregistered comparator).** A leave-one-run-out unit failure rate, with singletons set to 0.5, gives pooled AUROC 0.950 (SWE), 0.900 (MCP), 0.840 (GA) and 0.908 (CU), computed in `<scratch>`. Task and configuration difficulty still explains most pooled separability without self-inclusion. However, 0.965–0.989 is an upper bound that contains label self-contribution and should be described that way.

---

## 12. Statistics notes (frozen behavior)

- `cluster_bootstrap` resamples task clusters that contain target mixed units: 2,000 resamples, seed 31415. The statistic is the sum of unit credits over drawn clusters divided by the number of drawn units. At 75% this covers 2,105 SWE clusters, 99 MCP, 536 GA and 109 CU.
- The paired version bootstraps (primary − call-count-only) unit-credit differences. `p_one_sided_le_zero` is the share of resamples ≤ 0.
- Raw p-values at 75%: CU 0.0225; SWE, MCP and GA 0.0. A value of 0.0 is the resampling floor and should be read as p < 1/2000 = 0.0005.
- Holm (`holm`) orders by p then by family name. The Holm-adjusted values are 0.0225 (CU) and 0.0 (others).

---

## 13. Unresolved ambiguities and reviewer risks

Each item is labeled F (frozen design property) or P (post-result observation).

- **A1 (F, wording).** `manuscript/main.tex` line 147 says features are computed "at 25%, 50%, 75%, and 100% of each run's source events". The code cuts at a fraction of **tool calls** (Section 3). The manuscript should say calls.
- **A2 (F).** The difficulty oracle includes each run's own label. Its pooled AUROC is therefore partly label self-contribution (Section 11.3). The frozen text does not say whether self-inclusion was intended. The within-unit 0.5 holds only because the score is constant within a unit; a leave-one-out version would give 0 within units.
- **A3 (F, naming).** `source_calibration.false_alarm_rate` in the results is **unweighted**, while the threshold is chosen on the **weighted** rate. The weighted source rate is not stored in the frozen results. The manuscript's table caption (line 215) already states this; anyone reading the JSON directly may not notice.
- **A4 (F).** The threshold tolerance `+1e-12` lets a weighted rate of 0.10000000000000002 count as ≤ 0.10. This has no material effect.
- **A5 (F).** The scaler is fitted unweighted on all complete source fit runs, including non-mixed units, while pair weights are equal by family. SWE dominates the scaler whenever it is a source. In the CU hold-out, SWE supplies 57,570 of the 72,181 fit runs (72,181 minus the 14,611 GA and MCP fit runs implied by the SWE hold-out's 16,123 fit runs less 1,512 CU fit runs). Scaling changes the L2 geometry and hence the fitted direction. This matches the prereg text ("StandardScaler fit on source fit runs only") but is not discussed there.
- **A6 (F).** The within-family reference trains on all partitions of the family (about 80% per fold). The transfer ranker trains only on the 70% `fit` partition of other families. The comparison "transfer − within" mixes domain shift with these differences in training set and weighting.
- **A7 (F).** Calibration and the alarm-rate denominators include runs from units that are not mixed (all-success, all-failure, singleton). Ranking uses mixed units only. Ranking and alarm metrics therefore describe different populations (Section 7).
- **A8 (F).** The SWE-rebench strict unit is task only, because its model key is a constant and no configuration field is recorded. "Strict configuration" for 67,074 SWE-rebench runs assumes the source used one configuration.
- **A9 (F).** GA "calls" include environment writes and unattributed reads, which are 76.5% of GA non-user events by adapter-report counts. GA `call_count` and the repetition features are therefore not agent-only, unlike the other families. The prereg treats the operation stream as actor-agnostic on purpose, but cross-family equivalence of "a call" is an assumption.
- **A10 (F).** All 313 truncated GA traces (source cap of 150 events) are excluded at every level. These are the longest traces, and the exclusion removes 77 GA mixed units. Its outcome dependence was not assessed.
- **A11 (F).** Zero-call runs (55 CU status-only, 203 MCP) are complete with all features 0, so they tie with each other within a unit. The CU status-only sensitivity covers this for CU. No MCP zero-call sensitivity was declared.
- **A12 (P).** The call-count comparator's orientation was opposite to every target's within-unit direction (Section 9.3). The "primary − call-count" gain should not be read as only the added value of the other 12 features.
- **A13 (P).** Within-source-unit shuffle falsification gives per-seed target WU-AUROC from 0.368 to 0.592. For example, GA seed 1729 gives 0.592, against 0.600 for the real fit. "Expected 0.5" holds over shuffles, not for single seeds: a shuffled ranker still has a random direction that can align with the target. Three seeds do not establish that the real result is outside the shuffle distribution.
- **A14 (F).** Bootstrap p = 0.0 is a floor (p < 0.0005), not zero (Section 12).
- **A15 (F, provenance).** `failure_transfer_implementation_v2.frozen` records `execution_attempts_sha256=99713897…`, but the current file hashes to `9e57561e…`. The file now holds attempt 3 ("completed", results SHA `ea9e1254…`), which can only have been appended after the v2 freeze. The predictions manifest records the current hash. This is consistent with an append-only log, but a reviewer re-checking the v2 marker will see a mismatch unless it is explained.
- **A16 (F).** The target population ignores the target family's partition labels, so all complete target runs are evaluated. This is consistent with zero-target transfer but differs from the source side, where `source_eval` is a separate 15% slice.

---

## 14. Validation log

| Statement | How verified |
|---|---|
| Frozen hashes and counts | sha256sum of the files in Section 0; `runner.prepare()` passed (hash, count, leak and sensitivity checks) |
| Outer-fold C, coefficients, calibration, threshold, WU-AUROC, target FA (primary and call-count-only, 75%) | `ftm.outer_fold` re-run in `/tmp`; equal to `failure_transfer_results.json` to every printed digit |
| Weighted source FA and next-candidate FA | recomputed from re-run risks with `ftm.run_weights`; matches `calibration_weighting_audit.md` |
| Call-count C invariance | results C-selection tables: all four C equal at every fold; inner fit coefficients in `<scratch>` |
| Call-count signs at 25/50/100 | `results.by_progress.*.call_count_only.*.coefficients` |
| Raw call-count WU-AUROC per family | `ftm.within_unit_auroc` on raw `call_count`, complete @75 |
| Oracle WU-AUROC 0.5 and pooled values | `ftm.difficulty_oracle` re-run; equal to frozen results |
| Leave-one-run-out oracle pooled AUROC | `/tmp` post-result computation (Section 11.3), not a frozen quantity |
| Unavailable-reason, zero-call and nesting counts | frozen parquet read with `feature_table.read_parquet` |
| Prefix table and stream example | `structural_features.prefix` on synthetic streams |
| Worked examples (Sections 5.2, 8.2, 11.2) | `ftm.unit_credits`, `ftm.pair_examples`, `ftm.run_weights`, `ftm.select_threshold` on the toy inputs |
| Population tables | `reports/failure_transfer_plan.json`; source rows cross-checked with results |
| GA event roles, Gelato item forms | `reports/external_adapter_full_validation.json` |
| Bootstrap p-values, recalibration fallbacks | `results.bootstrap`, `results.secondary.recalibration` (16 of 24 available draws used the fallback) |
