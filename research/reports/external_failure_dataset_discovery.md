# External Dataset Discovery for Failure-Transfer Study

**Date:** November 10, 2026  
**Scope:** public sources outside AgentPile's built-in catalog; no bulk trajectory download during discovery.  
**Unit:** a `(model/agent configuration, task)` pair with repeated runs containing both success and failure.

## Result

The AgentPile-only gate was a catalog limitation, not a data limitation. Three external sources meet the structural requirements strongly enough for ingestion, and released tau trajectories can repair the existing tau family.

| Priority | Source | Revision | License / terms | Repeated-run evidence | Clean mixed units | Decision |
|---:|---|---|---|---|---:|---|
| 1 | [MCPMark trajectory logs](https://huggingface.co/datasets/Jakumetsu/mcpmark-trajectory-log) | `e50578f0ab90` | MIT on dataset card | Four runs per model-task across MCP services | **474 locally reproduced** after alias and explicit API/timeout exclusions, using directory task identity | Ingest as new MCP family |
| 2 | [Omnilingual-GAIA2 results](https://huggingface.co/datasets/facebook/omnilingual-gaia2-results) | `a40f8b318cc2` | CC-BY-NC-4.0 | Three runs per submission-scenario-language | **1,296 English-only** with published traces | Ingest as general-assistant family; research only |
| 3 | [Terminal-Bench 2 trajectories](https://huggingface.co/datasets/yoonholee/terminalbench-trajectories) | `04e8940f5b67` | Apache-2.0 | Usually five trials per agent-model-task | **1,968** after dedupe, requiring a tool call | Sensitivity family; audit overlap with SWE |
| 4 | [τ-bench leaderboard trajectories](https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/) | submission/version specific | Code MIT; trajectory-data terms not separately located | Public text submissions with 3–4 trials per task | Not fully counted; checked submissions contain mixed units | Repair tau family after terms/version audit |

## MCPMark details

- 2.81 GB, 11,314 raw runs, 127 tasks over filesystem, GitHub, Notion, Playwright, and PostgreSQL.
- Drop byte-identical `k2`/`k2-0905` aliases and single-run model directories.
- After deduplication: 10,298 runs and 489 mixed units.
- Local metadata reproduction uses an explicit, reviewable filter (`api`, `error code`, `litellm`, `timed out`, `timeout`), drops 1,016 alias rows and 646 API/timeout rows, and leaves **474 mixed units** when the stable task directory is authoritative. Seventy-four metadata rows use hyphens where their task directories use underscores; the adapter retains both spellings and a mismatch flag.
- Outcome: `meta.json.execution_result.success`; model identity: `model_name` and `actual_model_name`.
- Trajectory: `messages.json` plus `execution.log`.
- Prefer Notion/PostgreSQL and then GitHub; measure GitHub/filesystem similarity to SWE before assigning the family.

## Omnilingual-GAIA2 details

- 0.29 GB, 147,840 rows: seven submissions × 640 scenarios × 11 languages × three runs.
- `events` contains app/function/arguments/result/write/turn/actor structure; also reasoning and final response.
- Six models have published traces. Kimi/opencode rows do not.
- English-only avoids treating translations of one scenario as independent and gives **1,296 mixed units**.
- Access was public during discovery although the card describes the dataset as private; pin immediately.
- Noncommercial license permits the research study but constrains redistribution and downstream commercial use.

## Terminal-Bench details

- 221 MB converted dataset, 52,104 rows, 89 tasks and 109 agent/model combinations.
- Deduplicate by agent, model, task, and trial name; trial IDs are often empty.
- After dedupe: 47,152 trials and 3,161 mixed units. Requiring at least one tool call leaves 29,103 trials and **1,968 mixed units**.
- Reward is binary. Missing reward files in the upstream source are infrastructure failures, not task failures.
- The simplified rows hold structural steps; upstream trajectories are ATIF v1.5.
- Treat as a terminal family only if task/repository overlap and feature similarity to SWE are acceptably low.

## Other candidates

- Toolathlon: likely hundreds of mixed units, but gated; counts remain estimated.
- WildClawBench: 148–218 mixed units depending threshold, but configurations drift and license is unclear.
- Gelato OSWorld: 150 mixed units over two agents and 361 tasks; 13.2 GB mostly screenshots, model identity needs confirmation.
- Terminal-Bench Science: 187 mixed units, but no declared license and shared lineage with Terminal-Bench.
- OSWorld reference runs, HAL, Exgentic, WebArena, EmbodiedBench, and several SkillsBench sources lack enough verified same-configuration repetitions or usable licenses.

## Revised family design

A viable five-family pool is now possible:

1. SWE from existing AgentPile sources;
2. injection from AgentDojo;
3. MCP from MCPMark;
4. general assistant from English Omnilingual-GAIA2;
5. tau from multi-trial public leaderboard submissions.

Terminal-Bench is a sixth sensitivity family if it is sufficiently distinct from SWE.

## Local metadata reproduction

Pinned subsets were acquired without bulk MCPMark trajectories:

- MCPMark: all 11,314 `meta.json` files plus README/license metadata. Subset tree SHA-256: `8b699cad12abce05d124457c798499ec9c4b647742352c2a2246a8a12ec4b999`.
- Omnilingual-GAIA2: seven English parquet files (13,440 rows; 11,513 valid published-trace outcomes). Subset tree SHA-256: `7d09731f12eb445888952ed37471d3472ce4f943709f5ba1f6cdbcb11bb4e37a`.

The executable audit (`scripts/audit_external_failure_data.py`) reproduces MCP=474 and general-assistant=1,296. Combined with existing SWE=2,349 and injection=104, the four-family metadata gate passes. Full MCPMark message logs are not downloaded yet; adapter and overlap checks come next.

## Hard ingestion gate

For every source before training:

1. verify exact revision and license/terms;
2. reproduce mixed-unit counts locally from outcome metadata;
3. exclude API, timeout, infrastructure, and missing-reward trials rather than calling them task failures;
4. verify same model, harness, benchmark version, user simulator, and task inside each repeated unit;
5. deduplicate aliases, reruns, regraded files, and overlap with AgentPile datasets;
6. preserve tool-call/result pairing provenance;
7. create an AgentPile loader or deterministic ATIF adapter with fixtures and count tests;
8. rerun the family gate and freeze the training preregistration only afterward.

Content from linked dataset cards and repositories was rephrased for compliance with licensing restrictions.
