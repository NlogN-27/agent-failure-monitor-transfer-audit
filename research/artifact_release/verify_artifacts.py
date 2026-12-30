#!/usr/bin/env python3
"""Read-only SHA-256 verifier for the review artifact manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
MANIFEST = HERE / "MANIFEST.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify() -> dict:
    document = json.loads(MANIFEST.read_text())
    failures: list[dict[str, str]] = []
    checked = 0
    optional_missing = 0
    for entry in document["files"]:
        path = (WORKSPACE / entry["path"]).resolve()
        try:
            path.relative_to(WORKSPACE)
        except ValueError:
            failures.append({"path": entry["path"], "error": "path escapes workspace"})
            continue
        if not path.is_file():
            if entry["required"]:
                failures.append({"path": entry["path"], "error": "required file missing"})
            else:
                optional_missing += 1
            continue
        got = sha256_file(path)
        checked += 1
        if got != entry["sha256"]:
            failures.append(
                {"path": entry["path"], "error": f"sha256 {got} != {entry['sha256']}"}
            )
    return {
        "schema": "artifact-verification-result/1.0",
        "manifest": str(MANIFEST.relative_to(WORKSPACE)),
        "checked": checked,
        "optional_missing": optional_missing,
        "failures": failures,
        "status": "ok" if not failures else "failed",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="print machine-readable result")
    args = parser.parse_args()
    result = verify()
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"{result['status']}: checked {result['checked']} files; "
            f"{result['optional_missing']} optional missing; "
            f"{len(result['failures'])} failures"
        )
        for failure in result["failures"]:
            print(f"- {failure['path']}: {failure['error']}")
    raise SystemExit(0 if result["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
