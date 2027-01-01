"""Verify Phase 3A–3E protocol freezes and pinned common inputs.

This command is a preparation gate only. It reads no outcome-bearing table,
fits no model, and has no execute mode.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

RESEARCH = Path(__file__).resolve().parents[1]
PACKAGE = RESEARCH / "phase3_prep_2026-12-31"
STUDIES = ("3A", "3B", "3C", "3D", "3E")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_protocol(study: str) -> dict[str, Any]:
    protocol_path = PACKAGE / f"PROTOCOL_{study}.json"
    frozen_path = PACKAGE / f"PROTOCOL_{study}.frozen"
    frozen = json.loads(frozen_path.read_text())
    got = sha256(protocol_path)
    if got != frozen["sha256"]:
        raise RuntimeError(f"{protocol_path.name} sha256 {got} != {frozen['sha256']}")
    protocol = json.loads(protocol_path.read_text())
    if protocol["status"] != "locally frozen exploratory protocol; not executed":
        raise RuntimeError(f"{protocol_path.name}: unexpected status")
    return {
        "study": study,
        "protocol_sha256": got,
        "model_refit": protocol["model_refit"],
        "status": protocol["status"],
    }


def main() -> None:
    common = json.loads((PACKAGE / "COMMON.json").read_text())
    if common["scope"] != list(STUDIES) or "3F" not in common["excluded_scope"]:
        raise RuntimeError("scope does not contain exactly 3A-3E with 3F excluded")
    checked_inputs = []
    for name, value in common["inputs"].items():
        path = RESEARCH / value["path"]
        got = sha256(path)
        if got != value["sha256"]:
            raise RuntimeError(f"{name}: {got} != {value['sha256']}")
        checked_inputs.append(name)
    protocols = [verify_protocol(study) for study in STUDIES]
    attempts = json.loads((PACKAGE / "EXECUTION_ATTEMPTS.json").read_text())
    completed = []
    failed = []
    for attempt in attempts["attempts"]:
        if attempt["status"] == "completed":
            completed.append(attempt["kind"])
            for relative, expected in attempt.get("outputs", {}).items():
                path = RESEARCH / relative
                if not path.is_file() or sha256(path) != expected:
                    raise RuntimeError(f"logged output mismatch: {relative}")
        elif attempt["status"] == "failed_before_results_write":
            failed.append(attempt["kind"])
            if attempt.get("outputs_written") is not False:
                raise RuntimeError("failed-before-write attempt must record outputs_written=false")
        else:
            raise RuntimeError(f"unknown attempt status: {attempt['status']}")
    result = {
        "status": "protocols_verified; execution history validated",
        "checked_inputs": checked_inputs,
        "protocols": protocols,
        "phase3f_excluded": True,
        "attempts": len(attempts["attempts"]),
        "completed": completed,
        "failed_before_results_write": failed,
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
