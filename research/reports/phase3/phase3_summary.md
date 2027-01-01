# Phase 3A–3E exploratory summary

All studies are post-result exploratory. The original `no_signal` branch, frozen results, primary features, and claims remain unchanged. Phase 3F is excluded.

| Study | Main result | Reading |
|---|---|---|
| 3A | Full-exposure share at 75% is 15.8% CU, 10.4% MCP, 4.0% GA, 0.1% SWE | Removing short runs lowers or leaves ranking unchanged; exposure does not hide signal |
| 3B | k=5 WU-AUROC is 0.497–0.501; zero alarms in all four families | Observable early-call monitoring is null under the frozen pipeline |
| 3C | GA lineage 0.471 vs matched mean 0.567; SWE 0.522 vs 0.525 | GA is unusually sensitive to source composition; no leakage claim |
| 3D | Stricter thresholds lower FPR and recall in every fold | Worst-source control does not make alarm transfer portable |
| 3E | Augmented-minus-frozen WU-AUROC is −0.007 to −0.027 | One fixed placeholder n-gram representation adds no transfer signal |

## Checkpoint k=5

| Family | WU-AUROC | 95% CI | Alerts |
|---|---:|---:|---:|
| SWE | 0.501 | [0.490, 0.512] | 0 |
| MCP | 0.497 | [0.472, 0.522] | 0 |
| Gen. assist. | 0.498 | [0.477, 0.517] | 0 |
| Comp. use | 0.500 | [0.429, 0.572] | 0 |

## N-gram augmentation

| Family | Frozen | Augmented | Difference |
|---|---:|---:|---:|
| SWE | 0.528 | 0.521 | -0.007 |
| MCP | 0.531 | 0.514 | -0.016 |
| Gen. assist. | 0.600 | 0.574 | -0.026 |
| Comp. use | 0.478 | 0.452 | -0.027 |

## Conclusion

- full-sequence exposure at 75% does not explain weak ranking
- observable fixed-call checkpoint ranking is at chance and usually produces no alarms
- general-assistance lineage exclusion is unusually low relative to matched removals; SWE is not
- worst-source thresholds reduce false alarms by sacrificing recall and do not yield portability
- one fixed placeholder n-gram representation does not improve transfer in any family
