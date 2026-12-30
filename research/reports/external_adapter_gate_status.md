# External Adapter Gate Status

**Date:** November 11, 2026  
**Gate:** B, provenance-preserving AgentPile/ATIF conversion.

## Omnilingual-GAIA2: full-corpus pass

- Rows seen: 13,440 English rows.
- Accepted and emitted: 11,513.
- Excluded: 1,926 without published traces; 1 null outcome.
- Outcomes: 5,672 success, 5,841 failure.
- Units: 3,840 total; 1,296 mixed.
- Duplicate run IDs: 0.
- Invalid AgentPile/ATIF records: 0.
- Source comparison mismatches: 0 across all 11,513 accepted runs.
- Truncated event lists: 313, accepted and explicitly flagged.

Each source event maps to one source-ordered ATIF step. Same-event arguments and return values form a call/result pair with a generated ID marked in provenance. Reasoning, final response, and judgments lack reliable event positions; they are not converted into steps, but hashes, lengths, presence, and lost-field declarations remain in the run record.

### Actor limitation and decision

The source's `is_agent` flag is never true for read-only operations. Of 313,164 converted operations, 224,238 reads are therefore unattributed. The adapter does not infer ownership.

This does not block Gate B. For Gate C, primary structural features are actor-agnostic harness-visible features. Actor-specific counts are excluded from the primary model and retained only for sensitivity analyses on sources that explicitly record attribution.

## MCPMark: full-corpus pass

- Accepted metadata rows and emitted runs: 9,652/9,652.
- Outcomes: 1,768 success, 7,884 failure.
- Units: 2,571 total; 474 mixed.
- Events: 73,990 messages, 159,942 calls, 159,843 results.
- Duplicate run IDs, adapter failures, invalid records, and source mismatches: 0.
- Unanswered source calls: 99, preserved without invented results.
- Reused call IDs: 351 occurrences in 22 runs receive occurrence-qualified ATIF IDs; original IDs and occurrence numbers remain in provenance. Every reuse is non-overlapping and pairs unambiguously.
- Missing function names: 72 calls in 13 runs receive an explicit stand-in; source null/absence remains marked.

Directory task names remain authoritative for repeated-unit identity. Seventy-four metadata rows use hyphens where directory names use underscores; both spellings and a mismatch flag remain in each record.

## Gate decision

Gate B **passed** for all three external adapters. Full results: `external_adapter_full_validation.json`.

## Terminal-Bench 2: full-corpus pass

- Rows seen: 52,104; emitted: 29,103.
- Strict agent-model-task units: 6,158; mixed: 1,968.
- Outcomes: 10,008 success, 19,095 failure.
- Duplicate copies dropped: 4,952; conflicting duplicate groups: 0.
- Null step blobs excluded: 17,642; no-tool trajectories excluded: 407.
- Invalid records, duplicate run IDs, and source mismatches: 0.
- Calls: 1,205,281; combined unpaired step observations: 723,664.

The source provides one combined observation for every step, not per call. Results remain unpaired even for single-call steps, so no dependency is invented. Pairing-dependent features stay outside the primary set. The adapter preserves lossy scrape markers but the content-free structure matches all duplicate copies.

The project proceeds to rerun Gate C using Terminal-Bench 2 instead of AgentDojo.
