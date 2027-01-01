"""Generate a deterministic cross-study summary of exploratory Phase 3A–3E."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

RESEARCH = Path(__file__).resolve().parents[1]
WORKSPACE = RESEARCH.parent
OUTPUT_JSON = RESEARCH / "reports" / "phase3" / "phase3_summary.json"
OUTPUT_MD = RESEARCH / "reports" / "phase3" / "phase3_summary.md"
OUTPUT_TEX = WORKSPACE / "agentslice_acl" / "generated" / "phase3_exploratory.tex"
FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")
DISPLAY = {"swe": "SWE", "mcp": "MCP", "general_assistant": "Gen. assist.", "computer_use": "Comp. use"}
INPUTS = {
    "3A": ("reports/phase3/3A/phase3a_exposure.json", "cd495217c4256cc88462fa3b4718d01e031f7a13f66ef46c2427a92f1daffc1f"),
    "3B": ("reports/phase3/3B/phase3b_checkpoint.json", "1c52b37bde565919650d4e775de24b8630535a18ac9f03e0dd4cd215e27d571d"),
    "3C": ("reports/phase3/3C/results.json", "13f556f3ec5ecdfb980af3fae3bac869f40922d20ef15132763ea5cc36a209d9"),
    "3D": ("reports/phase3/3D/phase3d_worst_source_threshold.json", "cad4ee8f91749fb670b706d7f3601783b6666a6b72e2eff2fab265a499dedf64"),
    "3E": ("reports/phase3/3E/results.json", "1339c2d2dc5e13cd7f5d3935602253904249fe0f59f76360ef0856e83d26808a"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs() -> tuple[dict[str, Any], dict[str, Any]]:
    documents, provenance = {}, {}
    for study, (relative, expected) in INPUTS.items():
        path = RESEARCH / relative
        got = digest(path)
        if got != expected:
            raise RuntimeError(f"{relative} sha256 {got} != {expected}")
        documents[study] = json.loads(path.read_text(encoding="utf-8"))
        provenance[study] = {"path": relative, "sha256": got}
    return documents, provenance


def build() -> dict[str, Any]:
    d, provenance = load_inputs()
    exposure = {
        family: {
            "share_1_to_3": d["3A"]["primary"][family]["share_1_to_3_complete_runs"]["point"],
            "drop_n_le_3_delta_wu_auroc": d["3A"]["sensitivities"]["drop_n_le_3"]["by_family"][family]["metrics"]["wu_auroc"]["delta"],
        }
        for family in FAMILIES
    }
    checkpoint = {}
    for family in FAMILIES:
        result = d["3B"]["results"]["checkpoints"]["5"][family]["result"]
        checkpoint[family] = {
            "wu_auroc": result["wu_auroc"],
            "ci95": result["wu_auroc_bootstrap"]["ci95"],
            "alerts": result["alarms"]["alert_volume"],
        }
    lineage = {
        family: {
            "observed": d["3C"]["analysis"]["by_target"][family]["wu_auroc"]["observed_lineage"],
            "matched_control_mean": d["3C"]["analysis"]["by_target"][family]["wu_auroc"]["control_b_mean"],
        }
        for family in ("general_assistant", "swe")
    }
    threshold = {
        family: {
            "target_fpr_unchanged": d["3D"]["summary"][family]["unchanged"]["target_fpr"],
            "target_fpr_worst_source": d["3D"]["summary"][family]["worst_source_primary"]["target_fpr"],
            "target_recall_unchanged": d["3D"]["summary"][family]["unchanged"]["target_recall"],
            "target_recall_worst_source": d["3D"]["summary"][family]["worst_source_primary"]["target_recall"],
        }
        for family in FAMILIES
    }
    ngrams = {
        family: {
            "frozen": d["3E"]["analysis"]["primary_transfer_augmented_minus_frozen"][family]["frozen_wu_auroc"],
            "augmented": d["3E"]["analysis"]["primary_transfer_augmented_minus_frozen"][family]["augmented_wu_auroc"],
            "difference": d["3E"]["analysis"]["primary_transfer_augmented_minus_frozen"][family]["difference"],
            "ci95": d["3E"]["analysis"]["primary_transfer_augmented_minus_frozen"][family]["ci95"],
        }
        for family in FAMILIES
    }
    return {
        "schema": "failure-transfer-phase3-summary/1.0",
        "status": "post-result exploratory; original no_signal branch unchanged",
        "inputs": provenance,
        "3A": exposure,
        "3B": checkpoint,
        "3C": lineage,
        "3D": threshold,
        "3E": ngrams,
        "conclusion": [
            "full-sequence exposure at 75% does not explain weak ranking",
            "observable fixed-call checkpoint ranking is at chance and usually produces no alarms",
            "general-assistance lineage exclusion is unusually low relative to matched removals; SWE is not",
            "worst-source thresholds reduce false alarms by sacrificing recall and do not yield portability",
            "one fixed placeholder n-gram representation does not improve transfer in any family",
        ],
        "original_result_changed": False,
        "phase3f_excluded": True,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase 3A–3E exploratory summary",
        "",
        "All studies are post-result exploratory. The original `no_signal` branch, frozen results, primary features, and claims remain unchanged. Phase 3F is excluded.",
        "",
        "| Study | Main result | Reading |",
        "|---|---|---|",
        "| 3A | Full-exposure share at 75% is 15.8% CU, 10.4% MCP, 4.0% GA, 0.1% SWE | Removing short runs lowers or leaves ranking unchanged; exposure does not hide signal |",
        "| 3B | k=5 WU-AUROC is 0.497–0.501; zero alarms in all four families | Observable early-call monitoring is null under the frozen pipeline |",
        "| 3C | GA lineage 0.471 vs matched mean 0.567; SWE 0.522 vs 0.525 | GA is unusually sensitive to source composition; no leakage claim |",
        "| 3D | Stricter thresholds lower FPR and recall in every fold | Worst-source control does not make alarm transfer portable |",
        "| 3E | Augmented-minus-frozen WU-AUROC is −0.007 to −0.027 | One fixed placeholder n-gram representation adds no transfer signal |",
        "",
        "## Checkpoint k=5",
        "",
        "| Family | WU-AUROC | 95% CI | Alerts |",
        "|---|---:|---:|---:|",
    ]
    for family in FAMILIES:
        row = report["3B"][family]
        lines.append(f"| {DISPLAY[family]} | {row['wu_auroc']:.3f} | [{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}] | {row['alerts']:,} |")
    lines += ["", "## N-gram augmentation", "", "| Family | Frozen | Augmented | Difference |", "|---|---:|---:|---:|"]
    for family in FAMILIES:
        row = report["3E"][family]
        lines.append(f"| {DISPLAY[family]} | {row['frozen']:.3f} | {row['augmented']:.3f} | {row['difference']:+.3f} |")
    lines += ["", "## Conclusion", ""] + [f"- {item}" for item in report["conclusion"]] + [""]
    return "\n".join(lines)


def render_tex(report: dict[str, Any]) -> str:
    b = report["3B"]
    e = report["3E"]
    return rf"""\begin{{table*}}[htbp]
\centering
\small
\begin{{tabular}}{{@{{}}llrrrr@{{}}}}
\toprule
Study & Quantity & SWE & MCP & Gen. assist. & Comp. use \\
\midrule
Exposure & Full exposure (1--3 calls, \%) & {100*report['3A']['swe']['share_1_to_3']:.1f} & {100*report['3A']['mcp']['share_1_to_3']:.1f} & {100*report['3A']['general_assistant']['share_1_to_3']:.1f} & {100*report['3A']['computer_use']['share_1_to_3']:.1f} \\
Checkpoint & k=5 WU-AUROC & {b['swe']['wu_auroc']:.3f} & {b['mcp']['wu_auroc']:.3f} & {b['general_assistant']['wu_auroc']:.3f} & {b['computer_use']['wu_auroc']:.3f} \\
Lineage & Lineage / matched mean & {report['3C']['swe']['observed']:.3f}/{report['3C']['swe']['matched_control_mean']:.3f} & -- & {report['3C']['general_assistant']['observed']:.3f}/{report['3C']['general_assistant']['matched_control_mean']:.3f} & -- \\
Threshold & Target FPR, strict threshold & {report['3D']['swe']['target_fpr_worst_source']:.3f} & {report['3D']['mcp']['target_fpr_worst_source']:.3f} & {report['3D']['general_assistant']['target_fpr_worst_source']:.3f} & {report['3D']['computer_use']['target_fpr_worst_source']:.3f} \\
N-grams & Augmented $-$ frozen WU-AUROC & {e['swe']['difference']:+.3f} & {e['mcp']['difference']:+.3f} & {e['general_assistant']['difference']:+.3f} & {e['computer_use']['difference']:+.3f} \\
\bottomrule
\end{{tabular}}
\caption{{Post-result exploratory summary. The rows report full sequence exposure, the fixed call-5 checkpoint, matched lineage controls, the worst-source threshold, and the fixed placeholder n-gram representation. No study changes the frozen primary branch.}}
\label{{tab:phase3-summary}}
\end{{table*}}
"""


def texts(report: dict[str, Any]) -> dict[Path, str]:
    return {
        OUTPUT_JSON: json.dumps(report, indent=2, sort_keys=True) + "\n",
        OUTPUT_MD: render_markdown(report),
        **({OUTPUT_TEX: render_tex(report)} if OUTPUT_TEX.parent.is_dir() else {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = texts(build())
    if args.check:
        failures = [str(path.relative_to(WORKSPACE)) for path, expected in output.items() if not path.is_file() or path.read_text(encoding="utf-8") != expected]
        if failures:
            raise SystemExit("output mismatch: " + ", ".join(failures))
        print(f"ok: checked {len(output)} Phase 3 summary outputs")
        return
    for path, content in output.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(WORKSPACE)}")


if __name__ == "__main__":
    main()
