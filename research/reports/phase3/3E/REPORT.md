# Phase 3E: placeholder bigram/trigram fractions

Status: post-result exploratory. This study cannot alter the original no_signal branch, primary feature set, thresholds, or claims. Results are post-result exploratory.

Runtime: 130 s with 8 workers (1 numerical thread each).

## Gates

- Preflight: pass; S0 byte and logical hashes: pass
- Vocabulary feasibility (>= 5 per fold): pass {'swe': 106, 'mcp': 99, 'general_assistant': 101, 'computer_use': 100}
- Frozen reproduction (rtol 1e-9, atol 1e-12): pass
- Identical complete-case rows and units: True
- Isolation stages checked in every transfer fit: True

## Primary: transfer WU-AUROC, augmented (13 + V) minus frozen (13)

| target | V | frozen | augmented | difference | 95% CI | Holm p (<=0) | Holm p (>=0) | label |
|---|---|---|---|---|---|---|---|---|
| swe | 106 | 0.5275 | 0.5207 | -0.0068 | [-0.0167, +0.0029] | 1.000 | 0.255 | null |
| mcp | 99 | 0.5305 | 0.5143 | -0.0163 | [-0.0536, +0.0217] | 1.000 | 0.402 | null |
| general_assistant | 101 | 0.6001 | 0.5736 | -0.0265 | [-0.0536, +0.0000] | 1.000 | 0.106 | null |
| computer_use | 100 | 0.4783 | 0.4517 | -0.0267 | [-0.0845, +0.0348] | 1.000 | 0.402 | null |

Study decision: **null**: extends the evidence to one additional anonymized sequence representation.

## Secondary

Within-family WU-AUROC (augmented minus frozen):

| family | frozen | augmented | difference | 95% CI |
|---|---|---|---|---|
| swe | 0.5498 | 0.5527 | +0.0030 | [-0.0066, +0.0134] |
| mcp | 0.6025 | 0.5607 | -0.0418 | [-0.0786, -0.0049] |
| general_assistant | 0.6304 | 0.6200 | -0.0105 | [-0.0298, +0.0084] |
| computer_use | 0.5817 | 0.6150 | +0.0333 | [-0.0374, +0.0981] |

N-gram-only transfer model:

| target | WU-AUROC | 95% CI | minus frozen | 95% CI |
|---|---|---|---|---|
| swe | 0.5009 | [0.4876, 0.5138] | -0.0267 | [-0.0412, -0.0128] |
| mcp | 0.5072 | [0.4726, 0.5440] | -0.0233 | [-0.0692, +0.0241] |
| general_assistant | 0.5548 | [0.5313, 0.5761] | -0.0453 | [-0.0759, -0.0154] |
| computer_use | 0.4667 | [0.4003, 0.5346] | -0.0117 | [-0.0850, +0.0676] |

Alarm policy at the source-calibrated threshold (all complete target runs):

| target | frozen FAR | augmented FAR | frozen detection | augmented detection | augmented FAR deviation <= 0.05 |
|---|---|---|---|---|---|
| swe | 0.9661 | 0.7373 | 0.8730 | 0.7043 | False |
| mcp | 0.0028 | 0.0894 | 0.0636 | 0.1035 | True |
| general_assistant | 0.0047 | 0.0222 | 0.0216 | 0.0469 | False |
| computer_use | 0.5315 | 0.5281 | 0.1858 | 0.2255 | False |

Bootstrap: 2000 task-cluster resamples within target family, seed 31415.

## Caveats

- Post-result exploratory: cannot alter the original no_signal branch, primary feature set, thresholds or claims.
- One fixed representation only (placeholder bigram/trigram fractions at the 75% call prefix, cap 4 plus tool_5+); no other n, cap, frequency threshold, model class or vocabulary was or may be tried after outcomes.
- Placeholders are first-occurrence indices within a run, so the same token in two runs need not be the same tool; the representation encodes order patterns, not identity.
- The within-family secondary uses the vocabulary of the transfer fold that holds out the family (implementation clarification 3).
- Holm covers the four primary family contrasts only; secondary analyses are unadjusted.
- The pairwise fit is deterministic (lbfgs), so seed spread is zero by construction; the task-cluster bootstrap reflects target-sample uncertainty only.
