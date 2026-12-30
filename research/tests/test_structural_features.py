from __future__ import annotations

import json
import math

import pytest
from agentpile import ATIF_VERSION, EXT, Run

from trace_slicing import structural_features as sf
from trace_slicing.gelato_osworld_adapter import Location
from trace_slicing.gelato_osworld_adapter import convert_run as convert_gelato_run
from trace_slicing.mcpmark_adapter import RunPath, convert_items
from trace_slicing.omnilingual_gaia2_adapter import convert_row
from trace_slicing.terminalbench_adapter import convert_row as convert_terminal_row

TOOLS = ["search_secret_db", "search_secret_db", "write_file", "search_secret_db", "send_mail"]
VARIED = [[f"app_{tool}" for tool in seq] for seq in (
    "aaaaaaaa", "abcdefgh", "ababababccad", "aabbccabddda")]
PATH = RunPath("mcpmark-v1-0905", "model-x__notion", "model-x", "notion", "run-1", "cat__task")


def _mcp_run(tools=TOOLS, *, answer=True, name_missing_at=None):
    items = [{"role": "user", "content": "PRIVATE INSTRUCTION TEXT"}]
    for i, tool in enumerate(tools):
        call = {"type": "function_call", "call_id": f"c{i}", "name": tool,
                "arguments": json.dumps({"secret_arg": f"value{i}"})}
        if i == name_missing_at:
            del call["name"]
        items.append(call)
        if answer or i < len(tools) - 1:
            items.append({"type": "function_call_output", "call_id": f"c{i}",
                          "output": f"SECRET OUTPUT {i}"})
    meta = {"execution_result": {"success": True}, "model_name": "model-x", "task_name": "cat__task"}
    return convert_items(items, meta, PATH)


def _gaia_run(tools=TOOLS, **row_changes):
    events = [{"app": "AgentUserInterface", "fn": "send_message_to_agent",
               "args": {"content": "PRIVATE INSTRUCTION TEXT"}, "ret": None, "write": False,
               "turn": 0, "is_agent": False}]
    for i, tool in enumerate(tools):
        app, _, fn = tool.partition("_")
        events.append({"app": app.title(), "fn": fn, "args": {"secret_arg": f"value{i}"},
                       "ret": f"SECRET OUTPUT {i}", "write": i % 2 == 0, "turn": 0,
                       "is_agent": i % 2 == 0})
    row = {
        "submission": "acme__model-x__openclaw", "scenario_id": "s1", "capability": "exec",
        "lang": "eng_Latn", "run": 1, "success": True, "num_agent_events": len(events),
        "failure_reason": "", "trace_published": True, "harness": "openclaw",
        "judge_model": "judge", "judge_prompt_version": "v", "num_oracle_events": 1,
        "n_turns": 1, "n_events": len(events), "agent_response": "Done.", "model": "model-x",
        "started_at": None, "pass_at": "3", "judgments": "[]", "events": json.dumps(events),
        "reasoning": None,
    }
    row.update(row_changes)
    return convert_row(row, file="data/acme__model-x__openclaw__eng_Latn.parquet", row_index=0)


def _terminal_run(groups=tuple((t,) for t in TOOLS), *, blank_at=None):
    """Terminal-Bench 2 row; each group is one agent step with one combined observation."""

    steps = [{"src": "system", "msg": "PRIVATE SYSTEM", "tools": None, "obs": None},
             {"src": "user", "msg": "PRIVATE INSTRUCTION TEXT", "tools": None, "obs": None}]
    k = 0
    for group in groups:
        tools = []
        for tool in group:
            entry = {"fn": "" if k == blank_at else tool, "cmd": f"secret_cmd {k}"}
            tools.append(entry)
            k += 1
        steps.append({"src": "agent", "msg": "thinking", "tools": tools,
                      "obs": "SECRET COMBINED OUTPUT"})
    row = {"task_name": "fix-build", "agent": "terminus-2", "model": "model-x", "reward": 1,
           "duration_seconds": 1.0, "input_tokens": None, "output_tokens": None,
           "cache_tokens": None, "cost_cents": 1.0, "trial_name": "fix-build__a",
           "trial_id": "uuid-1", "started_at": None, "ended_at": None,
           "steps": json.dumps(steps)}
    return convert_terminal_row(row, file="data/train-00000-of-00002.parquet", row_index=0)


def _gelato_run(tools=TOOLS, *, status=("TERMINATE",), blank_at=None, error_at=None, steps=None):
    items = []
    for k, tool in enumerate(tools):
        step = k + 1 if steps is None else steps[k]
        output = f"SECRET OUTPUT. current step is {step} out of 50."
        if k == error_at:
            output = "Error: SECRET FAILURE"
        items.append({"call_id": f"call_{k}", "name": "" if k == blank_at else tool,
                      "arguments": {"secret_arg": k}, "reasoning": "PRIVATE REASONING",
                      "command": "import pyautogui; secret_cmd()", "tool_output": output})
    items.extend({"type": kind} for kind in status)
    loc = Location("gelato-30b", 1, "chrome", "0a0faba3-5580-44df-965d-f562a99b291c")
    return convert_gelato_run(loc, "1.0\n", json.dumps(items))


def _native_run(steps, labels=()):
    record = {
        "schema_version": ATIF_VERSION, "session_id": "r", "trajectory_id": "r",
        "agent": {"name": "a", "version": "1"}, "steps": steps,
        "extra": {EXT: {"version": "0", "labels": list(labels)}},
    }
    return Run(record)


def _agent_step(step_id, calls, results=(), errors=()):
    step = {"step_id": step_id, "source": "agent", "message": "thinking text",
            "tool_calls": [{"tool_call_id": cid, "function_name": name, "arguments": {}}
                           for cid, name in calls]}
    if results:
        step["observation"] = {"results": [{"source_call_id": cid, "content": "out"}
                                           for cid in results]}
        step["extra"] = {EXT: {"result_fields": [{"error": "boom"} if cid in errors else None
                                                 for cid in results]}}
    return step


def test_placeholders_follow_first_occurrence_and_hide_raw_names():
    stream = sf.operation_stream(_mcp_run())
    assert [e.tool for e in stream if e.kind == "call"] == [
        "tool_1", "tool_1", "tool_2", "tool_1", "tool_3"]
    dumped = json.dumps([row.to_dict() for row in sf.extract_features(_mcp_run())])
    for secret in ("search_secret_db", "write_file", "send_mail", "secret_arg", "SECRET",
                   "PRIVATE", "notion", "mcpmark", "model-x", "call_id", "same_source_event"):
        assert secret not in dumped
    assert "success" not in dumped and "outcome" not in dumped


def test_core_values_on_known_sequence():
    row = sf.extract_features(_mcp_run())[-1]
    core = row.core
    assert core["call_count"] == 5
    assert core["unique_tool_count"] == 3
    assert core["repeated_tool_fraction"] == pytest.approx(2 / 5)
    assert core["immediate_retry_rate"] == pytest.approx(1 / 4)
    assert core["longest_same_tool_run"] == 2
    assert core["longest_same_tool_run_fraction"] == pytest.approx(2 / 5)
    assert core["top_tool_share"] == pytest.approx(3 / 5)
    assert core["first_tool_share"] == pytest.approx(3 / 5)
    # symbols: N S N R N -> bigrams NS SN NR RN
    assert core["revisit_fraction"] == pytest.approx(1 / 5)
    assert core["last_new_tool_position"] == pytest.approx(5 / 5)
    assert core["mean_reuse_distance"] == pytest.approx((1 + 2) / 2)
    assert core["ngram_NS"] == core["ngram_SN"] == core["ngram_NR"] == core["ngram_RN"] == 0.25
    assert core["ngram_SS"] == 0
    assert core["symbol_bigram_entropy"] == pytest.approx(2.0)
    assert core["tool_entropy"] == pytest.approx(
        -(0.6 * math.log2(0.6) + 2 * 0.2 * math.log2(0.2)))
    assert core["tool_transition_entropy"] == pytest.approx(2.0)
    assert core["distinct_transition_ratio"] == 1.0
    assert set(core) == set(sf.CORE_FEATURES)
    assert not row.zero_denominator


def test_progress_prefixes_cut_on_operations():
    rows = sf.extract_features(_mcp_run())
    assert [row.progress for row in rows] == [25, 50, 75, 100]
    # ceil(5 * p / 100) calls: 2, 3, 4, 5
    assert [row.core["call_count"] for row in rows] == [2, 3, 4, 5]
    # the prefix keeps results that precede the next call
    assert rows[0].sensitivity["open_calls_at_cutoff"] == 0
    with pytest.raises(ValueError):
        sf.prefix([], 30)


def test_mcpmark_and_gaia2_with_same_operations_give_identical_core_features():
    mcp = sf.extract_features(_mcp_run())
    gaia = sf.extract_features(_gaia_run())
    assert [row.core for row in mcp] == [row.core for row in gaia]


def test_pairing_conventions_stay_out_of_core():
    unanswered = sf.extract_features(_mcp_run(answer=False))[-1]
    answered = sf.extract_features(_mcp_run())[-1]
    assert unanswered.core == answered.core
    assert unanswered.sensitivity["unresolved_call_fraction"] == pytest.approx(1 / 5)
    assert unanswered.sensitivity["open_calls_at_cutoff"] == 1
    gaia = sf.extract_features(_gaia_run())[-1]
    assert gaia.sensitivity["unresolved_call_fraction"] == 0
    assert gaia.sensitivity["alternation_violations"] == 0
    for name in ("message_count", "result_count", "unresolved_call_fraction",
                 "event_kind_transition_entropy", "explicit_error_result_fraction"):
        assert name not in answered.core and sf.FEATURES[name][0] == "sensitivity"


def test_missing_tool_name_makes_identity_features_unavailable():
    rows = sf.extract_features(_mcp_run(name_missing_at=3))
    assert rows[0].core["unique_tool_count"] is not None  # 25%: two named calls
    last = rows[-1]
    assert last.core["call_count"] == 5
    assert last.core["unique_tool_count"] is None
    assert last.unavailable["repeated_tool_fraction"] == "tool_name_missing"


def test_truncated_trace_is_unavailable_not_padded():
    run = _gaia_run(n_events=999)
    assert sf.is_truncated(run)
    for row in sf.extract_features(run):
        assert all(value is None for value in row.core.values())
        assert set(row.unavailable.values()) == {"trace_truncated"}


def test_zero_call_run_uses_uniform_zero_denominator_convention():
    run = _native_run([{"step_id": 1, "source": "user", "message": "hi"},
                       {"step_id": 2, "source": "agent", "message": "bye"}])
    rows = sf.extract_features(run)
    assert len(rows) == 4
    row = rows[-1]
    assert row.core["call_count"] == 0 and row.core["repeated_tool_fraction"] == 0
    assert "repeated_tool_fraction" in row.zero_denominator
    assert "unique_tool_count" not in row.zero_denominator
    assert row.sensitivity["message_count"] == 2


def test_explicit_errors_only_when_source_declares_them():
    run = _native_run([
        {"step_id": 1, "source": "user", "message": "go"},
        _agent_step(2, [("a", "x"), ("b", "y")], results=["a", "b"], errors=["b"]),
    ])
    declared = sf.extract_features(run, explicit_errors=True)[-1]
    assert declared.sensitivity["explicit_error_result_fraction"] == 0.5
    undeclared = sf.extract_features(run)[-1]
    assert undeclared.sensitivity["explicit_error_result_fraction"] is None
    assert undeclared.unavailable["explicit_error_result_fraction"] == (
        "source_records_no_error_flags")
    # batched calls register as an alternation violation (call -> call, result -> result)
    assert declared.sensitivity["alternation_violations"] == 2


def test_registry_separates_tiers():
    assert len(sf.CORE_FEATURES) >= sf.MINIMUM_CORE_FEATURES
    assert set(sf.CORE_FEATURES).isdisjoint(sf.SENSITIVITY_FEATURES)
    assert "dependency_graph_value_flow" in sf.UNAVAILABLE_FEATURES
    assert "actor_counts" in sf.UNAVAILABLE_FEATURES


def _family(runs, *, explicit=False):
    acc = sf.CoverageAccumulator()
    for run in runs:
        acc.add(sf.extract_features(run, explicit_errors=explicit))
    return acc


def test_coverage_gate_passes_with_equivalent_families():
    families = {
        "mcp": _family([_mcp_run(seq) for seq in VARIED]).summary(),
        "general_assistant": _family([_gaia_run(seq) for seq in VARIED]).summary(),
        "terminal": _family([_terminal_run([(t,) for t in seq]) for seq in VARIED]).summary(),
    }
    gate = sf.evaluate_coverage_gate(families)
    assert gate["passed"]
    assert gate["accepted_count_excluding_symbol_ngrams"] >= 12
    assert "call_count" in gate["accepted_core_features"]
    assert families["mcp"]["by_progress"]["100"]["call_count"]["coverage"] == 1.0


def test_coverage_gate_fails_when_a_family_lacks_tool_names():
    broken = _family([_mcp_run(name_missing_at=0), _mcp_run(name_missing_at=1)])
    gaia = _family([_gaia_run(), _gaia_run(TOOLS[:3])])
    gate = sf.evaluate_coverage_gate({"mcp": broken.summary(), "ga": gaia.summary()})
    assert not gate["passed"]
    assert gate["core_features_covered_by_family"]["mcp"] == 1  # only call_count
    stat = broken.summary()["by_progress"]["100"]["unique_tool_count"]
    assert stat["coverage"] == 0 and stat["unavailable_reasons"] == {"tool_name_missing": 2}


def test_constant_feature_within_family_is_rejected():
    same = _family([_mcp_run(), _mcp_run()])
    gate = sf.evaluate_coverage_gate({"mcp": same.summary()})
    failures = " ".join(gate["per_feature"]["call_count"]["failures"])
    assert "constant within family at 25,50,75,100%" in failures


def test_constant_at_some_progress_levels_is_rejected():
    # 4 and 3 calls: prefixes keep 1, 2, 3 calls in both; only 100% differs
    runs = [_mcp_run(["a", "b", "c", "d"]), _mcp_run(["a", "b", "c"])]
    gate = sf.evaluate_coverage_gate({"mcp": _family(runs).summary()})
    result = gate["per_feature"]["call_count"]
    assert not result["accepted"]
    assert "constant within family at 25,50,75%" in " ".join(result["failures"])


def test_terminal_core_matches_other_families_and_ignores_combined_observations():
    single = sf.extract_features(_terminal_run())
    assert [row.core for row in single] == [row.core for row in sf.extract_features(_mcp_run())]
    batched = sf.extract_features(_terminal_run([TOOLS[:2], TOOLS[2:]]))
    assert [row.core for row in batched] == [row.core for row in single]
    dumped = json.dumps([row.to_dict() for row in batched])
    for secret in ("secret_cmd", "SECRET", "PRIVATE", "terminus", "search_secret_db",
                   "unpaired_step_observation", "model-x"):
        assert secret not in dumped


def test_terminal_unpaired_observations_make_pairing_features_unavailable():
    last = sf.extract_features(_terminal_run([TOOLS[:2], TOOLS[2:]]))[-1]
    for name in sf.PAIRING_DEPENDENT:
        assert last.sensitivity[name] is None
        assert last.unavailable[name] == "unpaired_results_in_source"
        assert name not in last.zero_denominator
    assert last.sensitivity["unpaired_result_fraction"] == 1.0
    paired = sf.extract_features(_mcp_run())[-1]
    assert paired.sensitivity["call_result_ratio"] == 1.0


def test_terminal_blank_tool_name_is_missing_not_a_tool():
    rows = sf.extract_features(_terminal_run(blank_at=4))
    assert rows[2].core["unique_tool_count"] == 2  # 75%: four named calls
    assert rows[3].unavailable["unique_tool_count"] == "tool_name_missing"
    diag = sf.stream_diagnostics(sf.operation_stream(_terminal_run(blank_at=4)))
    assert diag["calls"] == 5 and diag["calls_missing_name"] == 1
    assert [diag["by_level"][lv]["missing_name"] for lv in sf.PROGRESS_LEVELS] == [
        False, False, False, True]


def test_conventions_quantify_missing_names_and_small_prefixes():
    acc = sf.CoverageAccumulator()
    for run in (_terminal_run(blank_at=4), _terminal_run([("x",)]), _terminal_run()):
        stream = sf.operation_stream(run)
        acc.add(sf.extract_features(run, stream=stream),
                diagnostics=sf.stream_diagnostics(stream))
    acc.add(sf.extract_features(_gaia_run(n_events=999)), truncated=True)
    conv = acc.summary()["conventions"]
    assert conv["truncated_runs"] == 1 and conv["runs_with_missing_name"] == 1
    assert conv["calls"] == 11 and conv["calls_missing_name"] == 1
    assert conv["by_progress"]["100"]["missing_name_run_fraction"] == 0.25
    assert conv["by_progress"]["25"]["one_call_run_fraction"] == 0.25
    assert conv["by_progress"]["25"]["zero_call_run_fraction"] == 0.0


def test_symbol_bigram_features_do_not_count_toward_the_gate():
    assert "symbol_bigram_entropy" in sf.SYMBOL_BIGRAM_FEATURES
    assert len(set(sf.CORE_FEATURES) - set(sf.SYMBOL_BIGRAM_FEATURES)) == 14


def test_accumulator_merge_matches_single_pass():
    a, b = _family([_mcp_run()]), _family([_gaia_run(TOOLS[:3])])
    a.merge(b)
    both = _family([_mcp_run(), _gaia_run(TOOLS[:3])])
    assert a.summary() == both.summary()


def test_gelato_status_items_create_no_call_and_core_matches_other_families():
    run = _gelato_run(status=("INFEASIBLE", "TERMINATE"))
    stream = sf.operation_stream(run)
    assert [e.kind for e in stream].count("call") == len(TOOLS)
    assert "message" not in [e.kind for e in stream]
    gelato = sf.extract_features(run)
    assert [row.core for row in gelato] == [row.core for row in sf.extract_features(_mcp_run())]
    assert [row.core for row in sf.extract_features(_gelato_run(status=()))] == [
        row.core for row in gelato]
    dumped = json.dumps([row.to_dict() for row in gelato])
    for secret in ("SECRET", "PRIVATE", "pyautogui", "secret_arg", "gelato", "chrome",
                   "TERMINATE", "INFEASIBLE", "same_source_item", "search_secret_db"):
        assert secret not in dumped


def test_gelato_error_prefix_and_pairing_stay_out_of_core():
    clean = sf.extract_features(_gelato_run())
    errored = sf.extract_features(_gelato_run(error_at=2))
    assert [row.core for row in errored] == [row.core for row in clean]
    last = errored[-1]
    assert last.sensitivity["explicit_error_result_fraction"] is None  # not a declared source
    assert last.sensitivity["call_result_ratio"] == 1.0  # same-item pairing: sensitivity only
    assert set(sf.PAIRING_DEPENDENT).isdisjoint(sf.CORE_FEATURES)


def test_gelato_blank_name_is_missing_and_status_only_run_has_zero_calls():
    rows = sf.extract_features(_gelato_run(blank_at=0))
    assert all(row.unavailable["unique_tool_count"] == "tool_name_missing" for row in rows)
    empty = sf.extract_features(_gelato_run(tools=[], status=("INFEASIBLE",)))[-1]
    assert empty.core["call_count"] == 0 and "top_tool_share" in empty.zero_denominator


def test_step_counter_gap_does_not_change_features():
    gap = _gelato_run(steps=[1, 2, 3, 5, 6])
    assert gap.dataset["step_counter"]["gaps"] == 1
    assert [row.core for row in sf.extract_features(gap)] == [
        row.core for row in sf.extract_features(_gelato_run())]


def test_intended_primary_set_excludes_bigrams_and_mean_reuse_distance():
    assert len(sf.INTENDED_PRIMARY_FEATURES) == 13
    assert "mean_reuse_distance" not in sf.INTENDED_PRIMARY_FEATURES
    assert set(sf.INTENDED_PRIMARY_FEATURES).isdisjoint(sf.SYMBOL_BIGRAM_FEATURES)
    families = {"mcp": _family([_mcp_run(seq) for seq in VARIED]).summary(),
                "computer_use": _family([_gelato_run(seq) for seq in VARIED]).summary()}
    gate = sf.evaluate_coverage_gate(families)
    assert set(gate["intended_primary_accepted"]) | set(gate["intended_primary_rejected"]) == set(
        sf.INTENDED_PRIMARY_FEATURES)
