# Prefix-boundary verification

The frozen study uses a **call-fraction clock**, not an event-fraction clock. For `N` calls and progress `p`, it keeps `ceil(p*N/100)` calls and every event before the next call.

The preregistration and feature-table manifest both pin `structural_features.py` to `a03c442f3f42176bc9a5aa482262e6872d82bcc0170a0903d5469c9e269d5057`. The published feature table is `bf8338b614190a72fe312a0f1e12cba35280610d948b35628132954cbcd9d446` (logical hash `b68b87f30f2f31e32507328c5a0d1ff691d63b88e26976741471b9d946b9f113`).

## Distinguishing example through the frozen extractor

A 12-event stream has four calls at zero-based event positions 8, 9, 10, and 11.

| Boundary | Events retained | Calls retained | Extracted `call_count` |
|---|---:|---:|---:|
| Frozen 75% call fraction | 11 | 3 | 3.0 |
| Hypothetical 75% event fraction | 9 | 1 | 1.0 |

The boundaries differ. The frozen extractor returns three calls. Because the published table manifest pins this exact code hash, all published models and results use the call-fraction boundary. This verification changes no frozen artifact or result.
