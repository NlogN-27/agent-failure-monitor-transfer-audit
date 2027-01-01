from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from trace_slicing import failure_transfer_model as ftm
from trace_slicing import phase3_ngrams as png

RESEARCH = Path(__file__).resolve().parents[1]
PACKAGE = RESEARCH / "phase3_prep_2026-12-31"


def _script():
    path = RESEARCH / "scripts/run_phase3e_ngrams.py"
    spec = importlib.util.spec_from_file_location("run_phase3e", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(seq, truncated=False, rid="d:r"):
    return {"run_id": rid, "placeholder_sequence": seq, "final_call_count": len(seq),
            "truncated": truncated}


def test_candidates_are_all_150_bigrams_and_trigrams_over_five_tokens() -> None:
    assert len(png.CANDIDATES) == 150 == png.MAX_CANDIDATES
    assert sum(len(g) == 2 for g in png.CANDIDATES) == 25
    assert set(t for g in png.CANDIDATES for t in g) == {1, 2, 3, 4, 5}
    assert png.feature_name((4, 5)) == "ngram:tool_4>tool_5+"


def test_overflow_and_prefix_clock() -> None:
    assert [png.token(k) for k in (1, 4, 5, 9)] == [1, 4, 5, 5]
    with pytest.raises(png.Phase3EError):
        png.token(0)
    # ceil(0.75 N), the frozen operation clock
    assert [png.prefix_length(n) for n in (0, 1, 2, 3, 4, 5, 8)] == [0, 1, 2, 3, 3, 4, 6]


def test_fractions_use_75_percent_prefix_and_window_denominators() -> None:
    # N = 8 -> prefix of 6 calls: 1 2 1 2 6 7 -> tokens 1 2 1 2 5 5
    f = png.fractions([1, 2, 1, 2, 6, 7, 3, 3])
    get = {g: f[i] for g, i in png.INDEX.items()}
    assert get[(1, 2)] == pytest.approx(2 / 5)
    assert get[(2, 1)] == pytest.approx(1 / 5)
    assert get[(5, 5)] == pytest.approx(1 / 5)
    assert get[(1, 2, 1)] == pytest.approx(1 / 4)
    assert get[(2, 5, 5)] == pytest.approx(1 / 4)
    assert get.get((3, 3), 0.0) == 0.0  # beyond the prefix
    bigram = sum(v for g, v in get.items() if len(g) == 2)
    trigram = sum(v for g, v in get.items() if len(g) == 3)
    assert bigram == pytest.approx(1.0) and trigram == pytest.approx(1.0)


def test_zero_windows_map_to_zero_and_unnamed_prefix_is_nan() -> None:
    assert not png.fractions([]).any()
    assert not png.fractions([1]).any()
    two = png.fractions([1, 2])  # prefix 2: one bigram, no trigram
    assert two[png.INDEX[(1, 2)]] == 1.0 and two.sum() == 1.0
    assert np.isnan(png.fractions([1, None, 2])).all()
    # unnamed call outside the 75% prefix does not matter
    assert not np.isnan(png.fractions([1, 2, 1, None])).any()


def test_feature_matrix_requires_manifest_runs_and_marks_truncated() -> None:
    rows = [_row([1, 2, 3], rid="d:a"), _row([1, 1], truncated=True, rid="d:b")]
    F = png.feature_matrix(rows, ["d:b", "d:a"])
    assert np.isnan(F[0]).all() and not np.isnan(F[1]).any()
    with pytest.raises(png.Phase3EError):
        png.feature_matrix(rows, ["d:a"])


def test_vocabulary_is_label_free_two_family_df_rule() -> None:
    n = 200
    families = np.array(["A"] * n + ["B"] * n + ["C"] * n + ["T"] * n, dtype=object)
    F = np.zeros((4 * n, 150))
    i12, i21, i13, i45 = (png.INDEX[g] for g in ((1, 2), (2, 1), (1, 3), (4, 5)))
    F[:, i12] = 0.5                        # everywhere
    F[:2, i21] = 0.1                       # 1% of A only -> one family
    F[n:n + 2, i21] = 0.1                  # 1% of B too -> two families
    F[:1, i13] = 0.1                       # 0.5% of A and of B -> below threshold
    F[n:n + 1, i13] = 0.1
    F[3 * n:, i45] = 1.0                   # only in target family
    fit = families != "T"
    v = png.build_vocabulary(F, families, fit)
    assert v["names"] == [png.feature_name((1, 2)), png.feature_name((2, 1))]
    assert v["source_families"] == ["A", "B", "C"]
    assert v["document_frequency"][png.feature_name((2, 1))] == {"A": 0.01, "B": 0.01,
                                                                  "C": 0.0}
    # the function has no outcome argument
    import inspect
    assert list(inspect.signature(png.build_vocabulary).parameters) == [
        "F", "families", "fit_rows"]


def _data():
    """Three source families and a target; each unit has one failure and one success."""

    rng = np.random.default_rng(0)
    rows, table, seqs = [], [], []
    rid = 0
    for fam in ("A", "B", "C", "T"):
        for task in range(10):
            unit = f"{fam}:{task}"
            for k in range(2):
                run = f"{fam}:r{rid}"
                rid += 1
                part = ("fit", "calibration", "source_eval")[task % 3] if task < 9 else "fit"
                rows.append([run, fam.lower(), fam, unit, f"cl-{fam}-{task}", k == 0, part,
                             task % 5, "m", {}])
                for p in ftm.PROGRESS_LEVELS:
                    table.append({"run_id": run, "progress": p, "f": float(rng.normal())})
                fail = k == 1
                seqs.append(_row([1, 2, 1, 2, 3] if fail else [1, 1, 2, 3, 4, 5, 6],
                                 rid=run))
    return ftm.build_data(rows, table, ("f",)), seqs


def test_augmented_data_keeps_frozen_columns_and_complete_cases() -> None:
    data, seqs = _data()
    F = png.feature_matrix(seqs, data.run_id.tolist())
    v = png.build_vocabulary(F, data.family, png.fold_fit_rows(data, "T"))
    aug = png.augmented_data(data, F, v)
    assert aug.features[:1] == ("f",) and aug.features[1:] == tuple(v["names"])
    np.testing.assert_array_equal(aug.X[75][:, 0], data.X[75][:, 0])
    assert png.same_complete_case(data, aug)
    data.X[75][0, 0] = np.nan
    assert png.same_complete_case(data, png.augmented_data(data, F, v))


def test_frozen_fold_runs_on_augmented_and_ngram_only_columns() -> None:
    data, seqs = _data()
    F = png.feature_matrix(seqs, data.run_id.tolist())
    v = png.build_vocabulary(F, data.family, png.fold_fit_rows(data, "T"))
    aug = png.augmented_data(data, F, v)
    spec = {"models": {"primary_pairwise_linear": {"C_grid": [0.1, 1.0], "max_iter": 2000}}}
    full = ftm.outer_fold(aug, 75, "T", spec)
    only = ftm.outer_fold(aug, 75, "T", spec, columns=v["names"])
    frozen = ftm.outer_fold(data, 75, "T", spec)
    assert set(full["_unit_credits"]) == set(only["_unit_credits"]) == set(
        frozen["_unit_credits"])
    # failures carry the 1>2>1 pattern in every unit, so the n-gram columns rank perfectly
    assert only["target_ranking"]["within_unit_auroc"] == 1.0
    assert full["features"] == ["f", *v["names"]]


def test_paired_contrast_requires_identical_units_and_is_antisymmetric() -> None:
    a = {"u1": (1.0, 1), "u2": (0.5, 1), "u3": (0.0, 1)}
    b = {"u1": (0.5, 1), "u2": (0.5, 1), "u3": (0.5, 1)}
    cl = {"u1": "c1", "u2": "c2", "u3": "c3"}
    c = png.paired_contrast(a, b, cl, 200, 31415)
    r = png.paired_contrast(b, a, cl, 200, 31415)
    assert c["difference"] == pytest.approx(-r["difference"])
    assert c["p_one_sided_difference_le_zero"] == r["p_one_sided_difference_ge_zero"]
    with pytest.raises(png.Phase3EError):
        png.paired_contrast(a, {"u1": (0.5, 1)}, cl, 200, 31415)


def test_decide_and_close() -> None:
    d = png.decide({"a": 0.01, "b": 0.2}, {"a": 0.03, "b": 0.1})
    assert d["by_family"] == {"a": "improvement", "b": "null"} and d["study"] == "improvement"
    assert png.decide({"a": 0.01}, {"a": -0.01})["study"] == "null"
    assert png.close({0: 1.0}, {"0": 1.0 + 1e-13}, 1e-9, 1e-12)
    assert not png.close({"x": 1.0}, {"x": 1.001}, 1e-9, 1e-12)


def test_runner_pins_frozen_protocol_common_and_s0() -> None:
    script = _script()
    protocol, common = script.load_protocol()
    assert protocol["study"] == "3E"
    for path, want in ((PACKAGE / "PROTOCOL_3E.json", script.PROTOCOL_SHA256),
                       (PACKAGE / "COMMON.json", script.COMMON_SHA256)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == want
    frozen = json.loads((PACKAGE / "PROTOCOL_3E.frozen").read_text())
    assert frozen["sha256"] == script.PROTOCOL_SHA256
    s0 = protocol["sequence_input"]
    assert hashlib.sha256((RESEARCH / s0["path"]).read_bytes()).hexdigest() == s0["sha256"]
    assert common["uncertainty"]["bootstrap_seed"] == 31415
    assert script.MAX_WORKERS == 8


def test_runner_refuses_overwrite(tmp_path) -> None:
    script = _script()
    (tmp_path / "results.json").write_text("{}")
    with pytest.raises(SystemExit):
        script.ensure_new(tmp_path, script.GUARDED)
    script.ensure_new(tmp_path, ("plan.json",))
