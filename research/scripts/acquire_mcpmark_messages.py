"""Acquire only MCPMark message files accepted by the metadata filter."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

from trace_slicing.mcpmark_adapter import REVISION, exclusion_reason, parse_run_path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "Jakumetsu/mcpmark-trajectory-log"
CACHE = ROOT / ".cache/huggingface/hub"
SNAPSHOT = (
    CACHE
    / "datasets--Jakumetsu--mcpmark-trajectory-log"
    / "snapshots"
    / REVISION
)
DATA_ROOT = SNAPSHOT / "mcpmark-v1-0905"
PLAN = ROOT / "reports/mcpmark_accepted_messages_plan.json"
RESULT = ROOT / "reports/mcpmark_accepted_messages_acquisition.json"


def accepted_paths() -> list[str]:
    paths = []
    for meta_path in sorted(DATA_ROOT.glob("*/*/*/meta.json")):
        run_dir = meta_path.parent
        meta = json.loads(meta_path.read_text())
        if exclusion_reason(parse_run_path(run_dir, DATA_ROOT), meta) is not None:
            continue
        paths.append((run_dir.relative_to(SNAPSHOT) / "messages.json").as_posix())
    return paths


def _path_list_sha256(paths: list[str]) -> str:
    return hashlib.sha256("\n".join(paths).encode()).hexdigest()


def _tree_sha256(paths: list[str]) -> tuple[str, int]:
    digest = hashlib.sha256()
    total = 0
    for relative in paths:
        path = SNAPSHOT / relative
        data = path.read_bytes()
        encoded = relative.encode()
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        total += len(data)
    return digest.hexdigest(), total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    paths = accepted_paths()
    plan = {
        "schema": "mcpmark-accepted-messages-plan/0.1",
        "repository": REPOSITORY,
        "revision": REVISION,
        "accepted_message_files": len(paths),
        "path_list_sha256": _path_list_sha256(paths),
        "paths": paths,
        "execute": args.execute,
    }
    PLAN.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in plan.items() if k != "paths"}, sort_keys=True))
    if not args.execute:
        return
    def acquire(relative: str) -> str:
        return hf_hub_download(
            REPOSITORY,
            relative,
            repo_type="dataset",
            revision=REVISION,
            cache_dir=CACHE,
        )

    missing_before = [relative for relative in paths if not (SNAPSHOT / relative).is_file()]
    print(json.dumps({"missing_before": len(missing_before), "workers": 8}), flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for position, _ in enumerate(pool.map(acquire, missing_before), 1):
            if position % 500 == 0 or position == len(missing_before):
                print(f"downloaded {position}/{len(missing_before)} missing files", flush=True)
    missing = [relative for relative in paths if not (SNAPSHOT / relative).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} accepted message files are missing; first: {missing[0]}")
    digest, total = _tree_sha256(paths)
    result = {
        "schema": "mcpmark-accepted-messages-acquisition/0.1",
        "repository": REPOSITORY,
        "revision": REVISION,
        "accepted_message_files": len(paths),
        "path_list_sha256": plan["path_list_sha256"],
        "messages_tree_sha256": digest,
        "bytes": total,
        "missing": 0,
    }
    RESULT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
