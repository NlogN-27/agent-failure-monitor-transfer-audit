"""Reproduce external repeated-run counts from pinned metadata-only downloads."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

from trace_slicing.external_dataset_audit import audit_mcpmark, audit_omnilingual, tree_sha256

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "manifests/external_failure_datasets.json"
OUTPUT = ROOT / "reports/external_failure_data_audit.json"
CACHE = ROOT / ".cache/huggingface/hub"


def _source(spec: dict, source_id: str) -> dict:
    return next(row for row in spec["sources"] if row["id"] == source_id)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--download",
        action="store_true",
        help="download only MCPMark meta.json and English Omnilingual parquet files",
    )
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    plan = {
        "schema": "external-failure-data-audit-plan/0.1",
        "spec_sha256": hashlib.sha256(SPEC.read_bytes()).hexdigest(),
        "execute": args.execute,
        "download": args.download,
        "sources": ["mcpmark", "omnilingual_gaia2"],
    }
    (ROOT / "reports/external_failure_data_audit_plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(plan, sort_keys=True))
    if not args.execute:
        return

    mcp = _source(spec, "mcpmark")
    omni = _source(spec, "omnilingual_gaia2")
    common = {"repo_type": "dataset", "cache_dir": CACHE, "local_files_only": not args.download}
    mcp_root = Path(
        snapshot_download(
            mcp["repository"],
            revision=mcp["revision"],
            allow_patterns=["README.md", "LICENSE*", "**/meta.json"],
            **common,
        )
    )
    omni_root = Path(
        snapshot_download(
            omni["repository"],
            revision=omni["revision"],
            allow_patterns=["README.md", "data/*__eng_Latn.parquet"],
            **common,
        )
    )
    mcp_meta_paths = list((mcp_root / "mcpmark-v1-0905").glob("**/meta.json"))
    mcp_summary = audit_mcpmark(mcp_root / "mcpmark-v1-0905")
    omni_paths = sorted((omni_root / "data").glob("*__eng_Latn.parquet"))
    omni_summary = audit_omnilingual(omni_paths)
    acquired_hashes = {
        "mcpmark_meta_tree_sha256": tree_sha256(mcp_meta_paths, mcp_root),
        "omnilingual_english_parquet_tree_sha256": tree_sha256(omni_paths, omni_root),
    }
    output = {
        **plan,
        "source_snapshots": {
            "mcpmark": mcp_root.name,
            "omnilingual_gaia2": omni_root.name,
        },
        "acquired_subset_hashes": acquired_hashes,
        "summaries": [mcp_summary, omni_summary],
        "four_family_gate": {
            "passed": mcp_summary["mixed_model_task_units"] >= 50
            and omni_summary["mixed_model_task_units"] >= 50,
            "existing_families": {"swe": 2349, "injection": 104},
            "external_families": {
                "mcp": mcp_summary["mixed_model_task_units"],
                "general_assistant": omni_summary["mixed_model_task_units"],
            },
        },
        "note": "MCPMark task directories define unit identity; 74 metadata rows use hyphens where directory names use underscores, and both spellings are retained by the adapter.",
    }
    OUTPUT.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output["four_family_gate"], sort_keys=True))


if __name__ == "__main__":
    main()
