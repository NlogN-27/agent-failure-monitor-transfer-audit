from __future__ import annotations

import hashlib
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import phase3_lineage_controls as plc

RESEARCH = Path(__file__).resolve().parents[1]
PACKAGE = RESEARCH / "phase3_prep_2026-12-31"


def _script():
    path = RESEARCH / "scripts/run_phase3c_lineage_controls.py"
    spec = importlib.util.spec_from_file_location("run_phase3c", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _data() -> ftm.Data:
    """Target T plus sources A (one shared lineage only), B (mixed) and C (no lineage)."""

    rows, table = [], []
    configs = [("A", "da", "claude-x"), ("B", "db", "gpt-y"), ("B", "db", "grok-z"),
               ("B", "db", "kimi-k2-0905"), ("B", "db", "kimi-k2-0905-preview"),
               ("C", "dc", "agent-q"), ("T", "dt", "gpt-t"), ("T", "dt", "claude-t")]
    rid = 0
    for fam, ds, model in configs:
        for task in range(3):
            # the kimi alias pair shares strict units, as in the manifest
            unit_model = "kimi-k2-0905" if model.startswith("kimi") else model
            unit = f"{ds}:{unit_model}|{task}"
            for k in range(2):
                run = f"r{rid}"
                rid += 1
                success = (k == 0) != (task == 2 and model.startswith("kimi"))
                # MANIFEST_COLUMNS order
                rows.append([run, ds, fam, unit, f"cl-{fam}-{task}", success, "fit", task,
                             model, {}])
                for p in ftm.PROGRESS_LEVELS:
                    table.append({"run_id": run, "progress": p, "f": float(rid)})
    return ftm.build_data(rows, table, ("f",))


def test_configurations_merge_alias_pair_and_roles() -> None:
    data = _data()
    names = set(plc.configuration_of(data))
    assert "B/db/kimi-k2-0905+kimi-k2-0905-preview" in names
    configs = plc.inventory(data, "T")
    assert sorted(configs) == ["A", "B", "C"]
    keep, shared = ftm.lineage_holdout_keep(data, "T")
    r = plc.roles(configs, shared)
    assert r.emptied == ("A",) and r.untouched == ("C",) and r.partly == ("B",)
    observed = plc.observed_kept(configs, r)
    assert np.array_equal(plc.keep_mask(data, "T", observed), keep)
    control_a = plc.control_a_kept(configs, r)
    assert not any(n.startswith("A/") for n in control_a)
    assert sum(n.startswith("B/") for n in control_a) == 3


def _cfg(name, runs, units, lineage=None):
    return plc.Configuration("F", "d", name, lineage, runs, units, runs)


def test_family_matches_equals_brute_force() -> None:
    cs = [_cfg(f"m{i}", r, u) for i, (r, u) in enumerate(
        [(100, 10), (90, 12), (110, 8), (95, 11), (40, 3), (60, 6)])]
    observed = frozenset({"F/d/m0", "F/d/m1"})
    sets, info = plc.family_matches(cs, observed, 0.15, 0.10)
    want = set()
    for k in range(len(cs) + 1):
        for combo in combinations(cs, k):
            runs, units = sum(c.fit_runs for c in combo), sum(c.fit_mixed_units for c in combo)
            if abs(runs - 190) <= 0.15 * 190 and abs(units - 22) <= 0.10 * 22 and units > 0:
                want.add(frozenset(c.name for c in combo))
    assert set(sets) == want and observed in want
    assert info["observed_kept_fit_runs"] == 190 and info["observed_kept_fit_mixed_units"] == 22


def test_control_b_excludes_observed_is_deterministic_and_caps_draws() -> None:
    fam_b = [_cfg(f"m{i}", 100, 10, "openai" if i < 3 else None) for i in range(8)]
    configs = {"F": fam_b, "U": [plc.Configuration("U", "u", "q", None, 50, 5, 50)]}
    r = plc.roles(configs, ["openai"])
    assert r.partly == ("F",) and r.untouched == ("U",)
    one = plc.control_b_sets(configs, r, "T", 10, 0.15, 0.10)
    two = plc.control_b_sets(configs, r, "T", 10, 0.15, 0.10)
    assert one["used"] == two["used"]
    observed = plc.observed_kept(configs, r)
    assert all(kept != observed for _, kept in one["used"])
    assert one["distinct_matching_sets"] == 56 - 1  # C(8,5) minus observed
    assert len(one["used"]) == 10 and not one["enumerated_all"]
    keys = [k for k, _ in one["used"]]
    assert keys == sorted(keys)
    assert all("U/u/q" in kept for _, kept in one["used"])
    small = plc.control_b_sets(configs, r, "T", 200, 0.15, 0.10)
    assert small["enumerated_all"] and len(small["used"]) == 55
    assert plc.draw_key("T", ["b", "a"]) == hashlib.sha256(
        f"{plc.KEY_SALT}|T|a;b".encode()).hexdigest()


def test_feasibility_and_rank() -> None:
    assert plc.feasibility(0, 20)["status"] == "unavailable"
    assert plc.feasibility(5, 20)["status"] == "below_minimum"
    assert plc.feasibility(20, 20)["status"] == "feasible"
    rank = plc.empirical_rank(0.5, [0.4, 0.5, 0.6, 0.7])
    assert (rank["below"], rank["equal"], rank["above"]) == (1, 1, 2)
    assert rank["mid_rank_fraction"] == pytest.approx(1.5 / 4)
    assert rank["p_low_one_sided"] == pytest.approx(3 / 5)
    assert rank["p_high_one_sided"] == pytest.approx(4 / 5)


def test_mean_credits_and_paired_contrast() -> None:
    a = {"u1": (1.0, 1), "u2": (0.0, 1)}
    b = {"u1": (0.5, 1), "u2": (0.5, 1)}
    c = {"u1": (0.0, 1), "u2": (1.0, 1)}
    m = plc.mean_credits([b, c])
    assert m == {"u1": (0.25, 1), "u2": (0.75, 1)}
    res = plc.paired_contrast(a, m, {"u1": "c1", "u2": "c2"}, 200, 31415)
    assert res["difference"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        plc.mean_credits([a, {"u1": (1.0, 1)}])


def test_close_is_recursive() -> None:
    assert plc.close({"a": [1.0, "x"], "b": None}, {"a": [1.0 + 1e-13, "x"], "b": None},
                     1e-9, 1e-12)
    assert not plc.close({"a": 1.0}, {"a": 1.1}, 1e-9, 1e-12)
    assert not plc.close({"a": 1.0}, {"b": 1.0}, 1e-9, 1e-12)


def test_protocol_hash_and_constants_pinned() -> None:
    script = _script()
    protocol, common = script.load_protocol()
    assert protocol["control_b"]["draws"] == 200
    assert protocol["control_b"]["match_runs_relative_tolerance"] == 0.15
    assert protocol["control_b"]["match_fit_mixed_units_relative_tolerance"] == 0.10
    assert protocol["reproduction_targets"]["general_assistant_fit_runs"] == 3415
    assert protocol["reproduction_targets"]["swe_fit_runs"] == 6695
    assert common["reproduction_gate"] == {"atol": 1e-12, "rtol": 1e-09,
                                           "require_frozen_fold_reproduction_before_refit": True}
    assert script.MAX_WORKERS == 8
    frozen = json.loads((PACKAGE / "PROTOCOL_3C.frozen").read_text())
    assert frozen["sha256"] == script.PROTOCOL_SHA256


def test_refuses_overwrite(tmp_path: Path) -> None:
    script = _script()
    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(SystemExit):
        script.ensure_new(tmp_path, script.GUARDED)
    script.ensure_new(tmp_path, ("plan.json",))
