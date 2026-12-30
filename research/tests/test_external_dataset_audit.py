from __future__ import annotations

import json
from pathlib import Path

from trace_slicing.external_dataset_audit import (
    audit_mcpmark,
    is_mcp_infrastructure_error,
    tree_sha256,
)


def _meta(root: Path, model: str, run: str, task: str, success: bool, error=None) -> None:
    path = root / f"{model}__notion" / run / task / "meta.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "task_name": task,
                "execution_result": {"success": success, "error_message": error},
            }
        )
    )


def test_infrastructure_filter_is_explicit() -> None:
    assert is_mcp_infrastructure_error("Execution timed out after 3600 seconds")
    assert is_mcp_infrastructure_error("litellm.BadRequestError: API failed")
    assert not is_mcp_infrastructure_error("Max turns (100) exceeded")
    assert not is_mcp_infrastructure_error(None)


def test_mcpmark_mixed_units_and_filters(tmp_path: Path) -> None:
    _meta(tmp_path, "model", "run-1", "task", True)
    _meta(tmp_path, "model", "run-2", "task", False)
    _meta(tmp_path, "model", "run-3", "task", False, "API timeout")
    _meta(tmp_path, "k2", "run-1", "task", True)
    summary = audit_mcpmark(tmp_path)
    assert summary["raw_meta_files"] == 4
    assert summary["dropped_alias_rows"] == 1
    assert summary["dropped_api_timeout_rows"] == 1
    assert summary["rows_used"] == 2
    assert summary["mixed_model_task_units"] == 1
    assert summary["task_identity"].startswith("directory name")


def test_tree_hash_includes_paths_and_contents(tmp_path: Path) -> None:
    first = tmp_path / "a.json"
    second = tmp_path / "nested" / "b.json"
    second.parent.mkdir()
    first.write_text("a")
    second.write_text("b")
    initial = tree_sha256([second, first], tmp_path)
    assert initial == tree_sha256([first, second], tmp_path)
    second.write_text("changed")
    assert tree_sha256([first, second], tmp_path) != initial
