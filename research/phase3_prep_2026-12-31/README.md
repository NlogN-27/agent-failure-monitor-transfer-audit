# Phase 3A–3E preparation package

**Date:** 2026-12-31  
**Status:** protocols locally frozen; S0 and Phase 3A--3E executed as recorded in `EXECUTION_ATTEMPTS.json`.

The original `no_signal` branch and stop-model-development decision remain unchanged. Every Phase 3 result is post-result exploratory and stored separately under `research/reports/phase3/`. Phase 3F (new datasets) is explicitly out of scope. The protocol JSON `status` values record their freeze-time state and are not rewritten after execution.

## Executed order

1. Built S0 label-free placeholder sequences and reproduced the frozen feature-table logical hash.
2. Verified and locally froze all five protocol JSON files.
3. Executed 3A, 3B, 3D, 3C, and 3E; defect reruns are logged before successful outputs.
4. Reported null and unfavorable outcomes without altering an executed protocol.

3B was frozen before 3A because 3A reveals outcome-by-length patterns. Protocols 3B, 3C and 3E refit models but cannot alter the original paper branch or result file.

## Files

- `COMMON.json`: shared inputs, hashes, uncertainty and stop rules.
- `PROTOCOL_3A.json`–`PROTOCOL_3E.json`: study-specific choices.
- `*.frozen`: local content-hash records; these establish identity, not independent timing.
- `S0_SEQUENCE_EXTRACTION.md`: label-free preparation required by 3B and 3E.
- `EXECUTION_ATTEMPTS.json`: append-only execution log, initially empty.

Run `python research/scripts/run_phase3_preflight.py` before implementation or execution.
