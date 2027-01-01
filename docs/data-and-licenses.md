# Data, licenses and redistribution

This file records what each source allows, which inputs carry restrictions, and the redistribution status of every packaged file. It is a record for authors, reviewers, and public users, not legal advice. Author-written code and documentation in the public core use the MIT License; source-derived per-run files remain withheld pending source-license review.

## Source corpora

No source record (task text, messages, tool arguments or outputs, screenshots) is packaged. Pinned revisions are listed in the [dataset manifests](../research/manifests/).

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

To reproduce the corpus-dependent steps, acquire each source yourself at the pinned revision. Then run the adapter, manifest, and feature-table builders in `reproducing-results.md`; those builders compare the recorded subset hashes and counts.

## Redistribution status of packaged files

Every `MANIFEST.json` entry has one `redistribution` value:

| Value | Meaning | Examples |
|---|---|---|
| `original-review-only` | Legacy manifest field name for author-written files containing no source records. These files are eligible for the MIT-licensed public core unless separately excluded for local paths, third-party template status, or collaboration-only metadata. | Code, tests, preregistration and frozen records, aggregate gate reports, results JSON, calibration audit, figures, this documentation |
| `derived-source-terms` | Derived from source corpora. It holds per-run identifiers (model names, public task or repository IDs), per-run outcome labels, outcome-free numeric features, or normalized-text hashes. The source licenses above may apply to these files, including the non-commercial restriction for general-assistance rows and the unclear status of SWE-Gym rows. | `failure_transfer_dataset_manifest.json`, `structural_feature_table.parquet`, `failure_transfer_primary_predictions.parquet`, `family_independence_audit.json`, `mcpmark_accepted_messages_plan.json` |

Derived files contain no task, message, tool-argument or tool-output text. The privacy statements recorded inside them are:

- dataset manifest `content_policy`: "metadata only: identifiers, booleans, partitions and declared flags; no task, message, tool, argument or output text"
- predictions manifest `content_policy`: "identifiers, labels, scores and declared flags only; no task, message, tool, argument or output text"
- independence audit `privacy`: "no raw source text; texts are NFKC/casefold/whitespace-normalized then SHA-256 hashed; identifiers, model, tool and repository names only"

## Public-release policy

The confidential review artifact may include per-run source-derived labels, identifiers, scores, and content-free features where review terms permit. The public repository withholds every file marked `derived-source-terms`; users rebuild those files from source corpora. This keeps the public license boundary conservative without changing the frozen result.

## Remaining license decisions

1. Review whether any `derived-source-terms` file can later be added to a public release, given the SWE-Gym (no declared license) and Omnilingual-GAIA2 (non-commercial) rows.
2. Keep source-specific attribution and license notices alongside any future source-derived release.
3. Do not apply the repository's MIT License to third-party datasets or template files.
