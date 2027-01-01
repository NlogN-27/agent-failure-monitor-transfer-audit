from __future__ import annotations

import hashlib
import json
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[1]
PACKAGE = RESEARCH / "phase3_prep_2026-12-31"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_phase3_scope_excludes_3f_and_logs_attempts() -> None:
    common = json.loads((PACKAGE / "COMMON.json").read_text())
    assert common["scope"] == ["3A", "3B", "3C", "3D", "3E"]
    assert "3F" in common["excluded_scope"]
    attempts = json.loads((PACKAGE / "EXECUTION_ATTEMPTS.json").read_text())
    statuses = {(row["kind"], row["status"]) for row in attempts["attempts"]}
    assert ("S0", "completed") in statuses
    assert ("3A", "completed") in statuses
    assert ("3B", "completed") in statuses
    assert ("3C", "completed") in statuses
    assert ("3D", "completed") in statuses
    assert ("3D", "failed_before_results_write") in statuses
    assert ("3E", "completed") in statuses


def test_phase3_protocol_hashes_and_statuses() -> None:
    for study in ("3A", "3B", "3C", "3D", "3E"):
        protocol = PACKAGE / f"PROTOCOL_{study}.json"
        frozen = json.loads((PACKAGE / f"PROTOCOL_{study}.frozen").read_text())
        assert digest(protocol) == frozen["sha256"]
        document = json.loads(protocol.read_text())
        assert document["status"] == "locally frozen exploratory protocol; not executed"


def test_phase3_primary_choices_are_fixed() -> None:
    protocol_3b = json.loads((PACKAGE / "PROTOCOL_3B.json").read_text())
    assert protocol_3b["primary_checkpoint"] == 5
    assert protocol_3b["secondary_checkpoints"] == [3, 10, 20]
    protocol_3c = json.loads((PACKAGE / "PROTOCOL_3C.json").read_text())
    assert protocol_3c["control_b"]["draws"] == 200
    protocol_3d = json.loads((PACKAGE / "PROTOCOL_3D.json").read_text())
    assert protocol_3d["fpr_ceiling"] == 0.10
    protocol_3e = json.loads((PACKAGE / "PROTOCOL_3E.json").read_text())
    assert protocol_3e["representation"]["ngrams"] == [2, 3]
    assert protocol_3e["representation"]["placeholder_cap"] == 4
