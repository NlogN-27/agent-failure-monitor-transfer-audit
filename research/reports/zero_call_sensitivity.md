# Zero-call sensitivity (post-result, reviewer requested)

The frozen result is unchanged. This analysis removes complete 75%-progress runs with `call_count == 0` and reruns the unchanged nested within-family reference.

| Family | Zero-call runs | Failures | Failure rate | Mixed units touched | Baseline WU-AUROC | Without zero calls | Units retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| MCP | 203 | 203 | 100.0% | 16 | 0.602 | 0.594 | 459 |
| Computer use | 55 | 5 | 9.1% | 0 | 0.582 | 0.582 | 150 |

All 203 zero-call MCP runs are failures; 16 occur in 16 otherwise mixed units. Removing them lowers MCP WU-AUROC from 0.602 to 0.594 and retains 459 units. Computer use has 55 zero-call runs, 5 failures, and none in a mixed unit; removal therefore leaves its 0.582 WU-AUROC and all 150 mixed units unchanged.

