# Data, licenses and redistribution

This file records what each source allows, which inputs carry restrictions, and the redistribution status of every packaged file. It is a record for the authors and reviewers, not legal advice. The authors have not yet decided on public redistribution; the open decisions are listed at the end.

## Source corpora

No source record (task text, messages, tool arguments or outputs, screenshots) is packaged. Revisions and acquisition patterns are in `REPRODUCTION.md`, step 2.

| Dataset | Role | Repository @ revision | License as recorded | Where the license was read | Use restriction |
|---|---|---|---|---|---|
| SWE-rebench OpenHands trajectories | primary (SWE) | `nebius/SWE-rebench-openhands-trajectories` @ `35455389…` | CC-BY-4.0 | AgentPile 0.3.1 corpus manifest (`license_on_card`) | Attribution |
| SWE-Gym OpenHands sampled trajectories | primary (SWE) | `SWE-Gym/OpenHands-Sampled-Trajectories` @ `baf3a4e4…` | **none declared** | AgentPile corpus manifest | **Unclear.** No license grants redistribution |
| SWE-smith trajectories | primary (SWE) | `SWE-bench/SWE-smith-trajectories` @ `08e109b4…` | MIT | AgentPile corpus manifest | Attribution, notice |
| MCPMark trajectory logs | primary (MCP) | `Jakumetsu/mcpmark-trajectory-log` @ `e50578f0…` | MIT on the dataset card | Card front matter in the acquired snapshot | Acquisition requested `LICENSE*`, but the snapshot contains no LICENSE file. The card is the only license statement |
| Omnilingual-GAIA2 results | primary (general assistance) | `facebook/omnilingual-gaia2-results` @ `a40f8b31…` | **CC-BY-NC-4.0** | Card front matter in the acquired snapshot | **Non-commercial only**, attribution. Derived artifacts inherit the restriction |
| Gelato OSWorld agent trajectories | primary (computer use) | `mlfoundations/gelato-osworld-agent-trajectories` @ `b9495a8e…` | MIT | Card front matter in the acquired snapshot | Attribution, notice |
| AgentDojo trajectories | sensitivity only | `sungjuncho/agentdojo-trajectories` @ `43df1b8d…` | **none declared** | AgentPile corpus manifest | **Unclear** |
| Terminal-Bench 2 trajectories | sensitivity only | `yoonholee/terminalbench-trajectories` @ `04e8940f…` | Apache-2.0 | Card front matter in the acquired snapshot | Attribution, notice |

Software used to read the sources is public: AgentPile at commit `c8095e2d…` (GitHub `yzhao062/agentpile`) and the PyPI packages pinned in `research/uv.lock`.

## Restricted inputs

No input requires an account approval or a data-use agreement, as far as the project records show. The restrictions are on use and redistribution:

1. **Omnilingual-GAIA2 (CC-BY-NC-4.0).** Reviewers may download and use it for non-commercial research. Any packaged file with general-assistance rows is derived from it and is marked `derived-source-terms`.
2. **SWE-Gym and AgentDojo (no license declared).** Reviewers can download them from Hugging Face, but the absence of a license means no redistribution right is granted. The packaged derived files contain SWE-Gym run identifiers, labels and features. AgentDojo appears only in aggregate counts and in the acquired-subset hash.
3. **MCPMark (license only on the card).** Treat it as MIT per the card, and note that no LICENSE file accompanies the data.

To reproduce the corpus-dependent steps, acquire each source yourself at the pinned revision. Then check the tree hashes with `verify_artifacts.py --hf-hub … --agentpile-cache …`.

## Redistribution status of packaged files

Every `MANIFEST.json` entry has one `redistribution` value:

| Value | Meaning | Examples |
|---|---|---|
| `original-review-only` | Written by the authors. It contains no source records, only aggregate statistics, hashes, revision IDs and study design. The project has no license file, so these files are provided for review and have no public license yet. | Code, tests, preregistration and frozen records, aggregate gate reports, results JSON, calibration audit, figures, this documentation |
| `derived-source-terms` | Derived from source corpora. It holds per-run identifiers (model names, public task or repository IDs), per-run outcome labels, outcome-free numeric features, or normalized-text hashes. The source licenses above may apply to these files, including the non-commercial restriction for general-assistance rows and the unclear status of SWE-Gym rows. | `failure_transfer_dataset_manifest.json`, `structural_feature_table.parquet`, `failure_transfer_primary_predictions.parquet`, `family_independence_audit.json`, `mcpmark_accepted_messages_plan.json` |

Derived files contain no task, message, tool-argument or tool-output text. The privacy statements recorded inside them are:

- dataset manifest `content_policy`: "metadata only: identifiers, booleans, partitions and declared flags; no task, message, tool, argument or output text"
- predictions manifest `content_policy`: "identifiers, labels, scores and declared flags only; no task, message, tool, argument or output text"
- independence audit `privacy`: "no raw source text; texts are NFKC/casefold/whitespace-normalized then SHA-256 hashed; identifiers, model, tool and repository names only"

## Wording to reconcile before release

The manuscript's ethics statement says the authors "release only code, hashes, identifiers, and outcome-free numeric features where licenses permit". The packaged dataset manifest and predictions file also contain **per-run outcome labels** (`success` and `label`). The corpus-free reproduction in `REPRODUCTION.md`, steps 4 and 5, depends on those labels. Before any release, pick one of these and make the manuscript match:

1. Reword the statement to include per-run outcome labels, and keep the corpus-free reproduction.
2. Withhold the label-bearing files. Reviewers would then rebuild them from the sources (step 7) before running steps 4 and 5.

## Open decisions for the authors

1. Choose a license for `original-review-only` files before any public release. No LICENSE file exists in the project.
2. Decide whether `derived-source-terms` files may be shared beyond confidential review, given the SWE-Gym (no license) and Omnilingual-GAIA2 (non-commercial) rows. A conservative public option is to drop SWE-Gym-derived rows from public copies or to ship only code and hashes for those rows. Either change would need new hashes and could not reproduce the frozen results byte for byte.
3. Add attribution for each CC-BY and MIT source in the public release notes.
4. Resolve the release wording above.
