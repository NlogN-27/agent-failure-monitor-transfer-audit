#!/usr/bin/env python3
"""Build a sanitized public-release folder from the verified artifact manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
SOURCE_MANIFEST = HERE / "MANIFEST.json"
DEFAULT_OUTPUT = WORKSPACE / "public_release"
UNSAFE_PATHS = {
    "research/reports/failure_transfer_method_details.md",
    "research/reports/failure_transfer_plan.json",
}
MANUAL_FILES = (
    "research/artifact_release/build_public_release.py",
)
LOCAL_PATH_MARKERS = (
    str(Path.home()),
    str(WORKSPACE),
)

MIT_LICENSE = """MIT License

Copyright (c) 2026 Bohao Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the \"Software\"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

README = """# Agent Failure-Monitor Transfer Audit

This release contains the code, frozen design records, aggregate results,
audits, and tests for **Weak Structural Ranking,
Unstable Alarm Transfer: A Four-Family Audit of Language-Model Agents**.

## Included

- adapters and content-free structural feature extraction;
- frozen analysis plan, source revisions, and hashes;
- model, calibration, and audit runners;
- aggregate results and post-result diagnostic reports;
- focused tests and locked Python environment;
- reproduction and data-license documentation.

## Data

Raw trajectories are not redistributed. Acquire each corpus from its original
host at the revision recorded in `research/manifests/`, then run the documented
adapter and feature-table builders. See
`research/artifact_release/DATA_AND_LICENSES.md` and `WITHHELD.md`.

Per-run derived tables and manifests whose source-license status is unclear are
also withheld from this public core. Their schemas, builders, aggregate results,
and expected hashes remain available.

## Verify

```bash
python3 verify_public_release.py
```

The verifier uses only the Python standard library and performs no network or
file writes.

## Reproduce

Start with `research/artifact_release/REPRODUCTION.md`. Commands that need the
withheld feature table first rebuild it from user-acquired source snapshots.

## License

Original code and documentation in this release use the MIT License. Dataset
licenses and restrictions remain separate and are not replaced by this license.
"""

CITATION = """cff-version: 1.2.0
message: "If you use this artifact, please cite the accompanying paper."
title: "Weak Structural Ranking, Unstable Alarm Transfer: A Four-Family Audit of Language-Model Agents"
type: software
authors:
  - family-names: Wu
    given-names: Bohao
version: 1.0.0
date-released: 2026-12-29
license: MIT
"""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_file(relative: str, output: Path) -> None:
    source = WORKSPACE / relative
    if not source.is_file():
        raise FileNotFoundError(relative)
    target = output / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def scan_local_paths(output: Path) -> None:
    failures = []
    for path in output.rglob("*"):
        if not path.is_file() or path.name == "PUBLIC_MANIFEST.json":
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for marker in LOCAL_PATH_MARKERS:
            if marker in text:
                failures.append(f"{path.relative_to(output)} contains {marker}")
    if failures:
        raise RuntimeError("local-path leak:\n" + "\n".join(failures))


def write_withheld(document: dict, output: Path) -> None:
    derived = [
        row["path"]
        for row in document["files"]
        if row.get("redistribution") == "derived-source-terms"
    ]
    lines = [
        "# Withheld from the Public Core",
        "",
        "The public core excludes raw trajectories, caches, screenshots, credentials,",
        "private links, and local-path-bearing records.",
        "",
        "## Source-Derived Files Pending License Review",
        "",
    ]
    lines.extend(f"- `{path}`" for path in sorted(derived))
    lines += [
        "",
        "These files can be rebuilt from user-acquired source corpora. Their builders,",
        "schemas, aggregate reports, and expected hashes remain in the release.",
        "",
        "## Local or Review-Only Files",
        "",
    ]
    lines.extend(f"- `{path}`" for path in sorted(UNSAFE_PATHS))
    lines += [
        "",
        "The unsanitized method audit is replaced by",
        "`research/artifact_release/METHOD_DETAILS.md`.",
        "",
        "Raw source records are never part of this package.",
        "",
    ]
    (output / "WITHHELD.md").write_text("\n".join(lines))


def write_verifier(output: Path) -> None:
    script = '''#!/usr/bin/env python3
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
    document = json.loads(MANIFEST.read_text())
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
'''
    (output / "verify_public_release.py").write_text(script)


def build(output: Path, force: bool) -> None:
    if output.exists():
        if not force:
            raise SystemExit(f"output exists: {output}; pass --force to rebuild")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    document = json.loads(SOURCE_MANIFEST.read_text())
    selected = []
    for row in document["files"]:
        relative = row["path"]
        if row.get("redistribution") != "original-review-only":
            continue
        if relative in UNSAFE_PATHS or relative.startswith("agentslice_acl/"):
            continue
        copy_file(relative, output)
        selected.append(relative)

    for relative in MANUAL_FILES:
        if relative not in selected:
            copy_file(relative, output)
            selected.append(relative)

    (output / "README.md").write_text(README)
    (output / "LICENSE").write_text(MIT_LICENSE)
    (output / "CITATION.cff").write_text(CITATION)
    write_withheld(document, output)
    write_verifier(output)

    extras = ("README.md", "LICENSE", "CITATION.cff", "WITHHELD.md", "verify_public_release.py")
    release_files = sorted(set(selected) | set(extras))
    scan_local_paths(output)
    manifest = {
        "schema": "agent-failure-transfer-public-release/1.0",
        "version": "1.0.0",
        "source_manifest_sha256": sha256_file(SOURCE_MANIFEST),
        "policy": "public core: original code/docs/aggregates only; source-derived tables withheld",
        "files": [
            {
                "path": relative,
                "bytes": (output / relative).stat().st_size,
                "sha256": sha256_file(output / relative),
            }
            for relative in release_files
        ],
    }
    (output / "PUBLIC_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(f"built {output}: {len(release_files)} files plus manifest")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(WORKSPACE)
    except ValueError as exc:
        raise SystemExit("output must stay inside the workspace") from exc
    build(output, args.force)


if __name__ == "__main__":
    main()
