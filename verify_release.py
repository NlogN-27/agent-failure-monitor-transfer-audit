#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "PUBLIC_MANIFEST.json"

def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()

def main():
    document = json.loads(MANIFEST.read_text(encoding="utf-8"))
    failures = []
    for row in document["files"]:
        path = ROOT / row["path"]
        if not path.is_file():
            failures.append(f"missing: {row['path']}")
        elif digest(path) != row["sha256"]:
            failures.append(f"hash mismatch: {row['path']}")
    if failures:
        print("failed")
        for failure in failures:
            print(f"- {failure}")
        raise SystemExit(1)
    print(f"ok: checked {len(document['files'])} files; 0 failures")

if __name__ == "__main__":
    main()
