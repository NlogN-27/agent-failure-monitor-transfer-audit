"""Verify that frozen 75% features use call-fraction, not event-fraction, prefixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from trace_slicing import structural_features as sf

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "reports/prefix_boundary_verification.json"
MD_PATH = ROOT / "reports/prefix_boundary_verification.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build() -> dict:
    prereg = json.loads((ROOT / "manifests/failure_transfer_preregistration.json").read_text())
    feature_manifest = json.loads((ROOT / "manifests/structural_feature_table_manifest.json").read_text())
    code_path = ROOT / "src/trace_slicing/structural_features.py"
    code_hash = sha256(code_path)
    expected = prereg["frozen_inputs"]["feature_code"]["sha256"]
    if code_hash != expected or feature_manifest["feature_code"]["sha256"] != expected:
        raise SystemExit("frozen structural-feature code hash mismatch")

    # Twelve ordered events with four calls clustered at positions 8–11.
    stream = [sf.OperationEvent("message") for _ in range(8)] + [
        sf.OperationEvent("call", f"tool_{i}", i) for i in range(1, 5)
    ]
    call_prefix = sf.prefix(stream, 75)
    event_keep = math.ceil(0.75 * len(stream))
    event_prefix = stream[:event_keep]
    call_features = sf.features_from_stream(call_prefix, 75).core
    event_features = sf.features_from_stream(event_prefix, 75).core
    if call_features["call_count"] != 3 or event_features["call_count"] != 1:
        raise SystemExit("prefix example did not distinguish call and event clocks")

    return {
        "schema": "prefix-boundary-verification/1.0",
        "status": "deterministic verification of frozen feature boundary; no result changed",
        "frozen_feature_code_sha256": code_hash,
        "preregistration_feature_code_match": True,
        "feature_table_manifest_code_match": True,
        "published_feature_table_sha256": feature_manifest["parquet"]["sha256"],
        "published_feature_table_logical_sha256": feature_manifest["logical_sha256"],
        "rule": "for N calls at progress p, keep ceil(p*N/100) calls and all events before the next call",
        "example": {
            "events": len(stream),
            "call_positions_zero_based": [8, 9, 10, 11],
            "progress": 75,
            "call_fraction_kept_events": len(call_prefix),
            "call_fraction_call_count": call_features["call_count"],
            "event_fraction_kept_events": event_keep,
            "event_fraction_call_count": event_features["call_count"],
        },
        "conclusion": "the published table and results use the call-fraction boundary because their manifest pins the verified structural_features.py hash",
    }


def markdown(report: dict) -> str:
    x = report["example"]
    return f"""# Prefix-boundary verification

The frozen study uses a **call-fraction clock**, not an event-fraction clock. For `N` calls and progress `p`, it keeps `ceil(p*N/100)` calls and every event before the next call.

The preregistration and feature-table manifest both pin `structural_features.py` to `{report['frozen_feature_code_sha256']}`. The published feature table is `{report['published_feature_table_sha256']}` (logical hash `{report['published_feature_table_logical_sha256']}`).

## Distinguishing example through the frozen extractor

A 12-event stream has four calls at zero-based event positions 8, 9, 10, and 11.

| Boundary | Events retained | Calls retained | Extracted `call_count` |
|---|---:|---:|---:|
| Frozen 75% call fraction | {x['call_fraction_kept_events']} | 3 | {x['call_fraction_call_count']} |
| Hypothetical 75% event fraction | {x['event_fraction_kept_events']} | 1 | {x['event_fraction_call_count']} |

The boundaries differ. The frozen extractor returns three calls. Because the published table manifest pins this exact code hash, all published models and results use the call-fraction boundary. This verification changes no frozen artifact or result.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = build()
    json_blob = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()
    md_blob = markdown(report).encode()
    if args.check:
        for path, blob in ((JSON_PATH, json_blob), (MD_PATH, md_blob)):
            if not path.exists() or path.read_bytes() != blob:
                raise SystemExit(f"report differs: {path}")
        print(json.dumps({"status": "ok", "checked": [str(JSON_PATH), str(MD_PATH)]}))
        return
    if JSON_PATH.exists() or MD_PATH.exists():
        raise SystemExit("refusing to overwrite existing prefix reports")
    JSON_PATH.write_bytes(json_blob)
    MD_PATH.write_bytes(md_blob)
    print(json.dumps({"status": "written", "json": str(JSON_PATH), "markdown": str(MD_PATH)}))


if __name__ == "__main__":
    main()
