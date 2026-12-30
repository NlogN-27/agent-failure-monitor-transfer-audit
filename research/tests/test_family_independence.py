from __future__ import annotations

import json
from types import SimpleNamespace

from trace_slicing.family_independence import (
    HARNESS_BUG_MARKER,
    FamilyIndependenceAudit,
    MinHasher,
    RunIdentity,
    abstract_events,
    collapse_calls,
    content_text,
    full_report,
    harness_lineage,
    jensen_shannon,
    model_lineage,
    near_duplicate_groups,
    normalize_model,
    normalize_task_id,
    normalize_text,
    repository_identity,
    text_hash,
    tool_tokens,
)

SECRET = "Fix the parser crash in module zeta when input is empty"


def _event(kind, role="agent", name=None, content=""):
    return SimpleNamespace(kind=kind, role=role, name=name, content=content)


def _run(run_id, task, success, *, text=SECRET, tools=("bash", "edit"), dataset=None,
         task_text=None):
    events = [_event("message", "user", content=text)]
    for tool in tools:
        events += [_event("call", name=tool, content={"x": 1}), _event("result", "tool", tool)]
    return SimpleNamespace(
        id=run_id, task={"id": task, "text": task_text}, outcome={"success": success},
        dataset=dataset or {}, events=lambda: iter(events))


def _identity(dataset, model="m", unit=None, config=None, service=None, task="t"):
    return RunIdentity(dataset, model, "h", unit or f"{model}|{task}", config, service)


def test_normalization_and_hash_ignore_case_space_and_part_lists() -> None:
    assert normalize_text("  A\tB\n c ") == "a b c"
    assert text_hash("A  b") == text_hash([{"type": "text", "text": "a b"}])
    assert text_hash("") is None
    assert content_text({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    assert normalize_task_id("Getmoto__Moto-5321") == "getmotomoto5321"


def test_model_normalization_and_lineage() -> None:
    assert normalize_model("anthropic/claude-3-5-sonnet-20241022") == "claude-3-5-sonnet"
    assert normalize_model("claude-4.7-opus") == "claude-4-7-opus"
    assert normalize_model("gpt-4o-2024-08-06") == "gpt-4o"
    assert model_lineage("Qwen3-Coder-480B-A35B-Instruct") == "qwen"
    assert model_lineage("gpt-oss-120b") == "gpt-oss"
    assert model_lineage("kimi-k2-0905") == "kimi"
    assert model_lineage("o4-mini") == "openai-o"
    assert normalize_model("claude-opus-4-1-20250805@anthropic") == "claude-opus-4-1"
    assert harness_lineage("mini-swe-agent") == harness_lineage("swe-agent")
    assert harness_lineage("terminus-3-3") == "terminus"


def test_tool_tokens_split_case_styles() -> None:
    assert tool_tokens("API-post-search") == {"api", "post", "search"}
    assert tool_tokens("RentAFlat__list_saved") == {"rent", "flat", "list", "saved"}


def test_repository_identity_by_source() -> None:
    assert repository_identity("swe_gym_openhands", "getmoto__moto-5321", {}) == (
        "moto", "getmotomoto5321")
    smith = "django-money__django-money.835c1ab8.func_pm"
    assert repository_identity("swe_smith", smith, {})[0] == "djangomoney"
    assert repository_identity("swe_rebench_openhands", "a__b-1", {"repo": "Org/Sdf-Xarray"})[
        0] == "sdfxarray"
    assert repository_identity("mcpmark", "claude-code__x", {}, "github") == ("claudecode", None)
    assert repository_identity("mcpmark", "chinook__x", {}, "postgres") is None


def test_abstract_events_are_actor_agnostic_placeholders() -> None:
    events = [_event("message", "user"), _event("call", name="b"), _event("result", "tool"),
              _event("call", name="a"), _event("call", name="b")]
    kinds, placeholders = abstract_events(events)
    assert kinds == ["M", "C", "R", "C", "C"]
    assert placeholders == ["M", "C1", "R", "C2", "C1"]


def test_jensen_shannon_bounds() -> None:
    assert jensen_shannon({"a": 2}, {"a": 5}) == 0
    assert jensen_shannon({"a": 1}, {"b": 1}) == 1
    assert jensen_shannon({}, {"a": 1}) is None


def test_minhash_groups_near_duplicates_only() -> None:
    hasher = MinHasher()
    base = " ".join(f"w{i}" for i in range(200))
    near = base.replace("w100", "x100")
    other = " ".join(f"v{i}" for i in range(200))
    groups = near_duplicate_groups({k: hasher.signature(v) for k, v in
                                    {"a": base, "b": near, "c": other}.items()})
    assert groups == [["a", "b"]]
    assert (hasher.signature(base) == MinHasher().signature(base)).all()
    # Regression: permutations must select different minimum shingles.
    assert len(set(hasher.signature(base).tolist())) > 32
    short = "which cab service did i spend the most on this month"
    assert (hasher.signature(short) == hasher.signature(other)).mean() < 0.2


def test_boilerplate_shingles_removed_before_near_duplicate_search() -> None:
    template = " ".join(f"t{i}" for i in range(300))
    texts = {f"k{n}": f"{template} " + " ".join(f"issue{n}x{i}" for i in range(40))
             for n in range(30)}
    audit = FamilyIndependenceAudit()
    for n, (key, text) in enumerate(sorted(texts.items())):
        audit.add(_run(key, f"o__r-{n}", True, text=text), _identity("swe_smith", task=key))
    near = audit.report()["clusters"]["near_duplicate"]
    assert near["boilerplate_shingles_by_dataset"]["swe_smith"] > 0
    assert near["groups"] == 0
    raw = MinHasher()
    sigs = {k: raw.signature(normalize_text(v)) for k, v in texts.items()}
    assert near_duplicate_groups(sigs)  # without removal the template dominates


def test_report_finds_cross_family_duplicates_without_raw_text() -> None:
    audit = FamilyIndependenceAudit()
    audit.add(_run("1", "repo__x-1", True), _identity("swe_gym_openhands", task="repo__x-1"))
    audit.add(_run("2", "repo__x-1", False), _identity("swe_gym_openhands", task="repo__x-1"))
    audit.add(_run("3", "suite/t", True, tools=("send",)), _identity("agentdojo", task="suite/t"))
    audit.add(_run("4", "s1", None), _identity("omnilingual_gaia2"))
    report = audit.report()
    assert SECRET.casefold() not in json.dumps(report).casefold()
    assert report["units"]["skipped"] == {"omnilingual_gaia2:outcome_null": 1}
    assert report["exact_text"]["initial_user_instruction"]["hashes_crossing_families"] == 1
    clusters = report["clusters"]["cross_family_clusters"]
    assert [c["members"] for c in clusters] == [["agentdojo:suite/t",
                                                 "swe_gym_openhands:repo__x-1"]]
    assert report["gate"]["criteria"]["no_exact_task_duplicate_crosses_families"] is False
    assert report["gate"]["criteria"]["near_duplicate_clusters_grouped"] is False
    assert report["units"]["groups"]["family:swe"]["mixed_model_task_units"] == 1
    pairs = report["vocabulary_and_alphabet"]["family_pairs"]
    assert pairs["family:swe|family:injection"]["shared_tool_name_count"] == 0


def test_trajectory_duplicates_classified_by_scope() -> None:
    audit = FamilyIndependenceAudit()
    audit.add(_run("1", "a", True), _identity("swe_smith", task="a"))
    audit.add(_run("2", "a", False), _identity("swe_smith", task="a"))
    audit.add(_run("3", "b", True), _identity("swe_smith", task="b"))
    full = audit.report()["trajectory_duplicates"]["full_trajectory"]
    assert full["duplicate_groups_by_kind"] == {"cross_task": 1}
    assert full["outcome_discordant_groups_by_dataset"] == {"swe_smith": 1}


def test_mcp_service_units_and_strict_configuration() -> None:
    audit = FamilyIndependenceAudit()
    for service, n in (("notion", 30), ("postgres", 20), ("github", 5)):
        for k in range(n):
            unit = f"m__{service}/task{k}"
            for success, config in ((True, "c1"), (False, "c1")):
                audit.add(_run(f"{unit}/{success}", f"{service}{k}", success, text=f"{unit} go"),
                          _identity("mcpmark", unit=unit, config=config, service=service))
    audit.add(_run("dojo/1", "d", True), _identity("agentdojo", unit="u", config="a", task="d"))
    audit.add(_run("dojo/2", "d", False), _identity("agentdojo", unit="u", config="b", task="d"))
    report = audit.report()
    assert report["units"]["mcp_primary_mixed_units"] == 50
    assert report["units"]["mcp_primary_retains_minimum"] is True
    assert report["units"]["groups"]["mcp_service:github"]["mixed_model_task_units"] == 5
    assert report["units"]["groups"]["dataset:agentdojo"]["mixed_model_task_units"] == 1
    assert report["units"]["groups"]["dataset:agentdojo"]["mixed_units_strict_configuration"] == 0
    assert report["unit_configuration"]["agentdojo"]["units_mixing_configurations"] == 1
    assert report["gate"]["criteria"][
        "every_family_retains_50_mixed_units_strict_configuration"] is False
    assert "notion" in report["vocabulary_and_alphabet"]["mcp_services_vs_swe"]


def test_collapse_calls_removes_batched_calls_only() -> None:
    assert collapse_calls(["M", "C", "C", "C", "R", "C", "R"]) == ["M", "C", "R", "C", "R"]


def _terminal_audit(*, swe_tools=("bash", "edit"), terminal_tools=("sh",), task="build-x",
                    swe_task="o__r-1", text_terminal="compile the thing"):
    audit = FamilyIndependenceAudit()
    for k, success in enumerate((True, False)):
        audit.add(_run(f"s{k}", swe_task, success, tools=swe_tools),
                  RunIdentity("swe_gym_openhands", "m", "openhands", f"m|{swe_task}"))
        audit.add(_run(f"g{k}", "o__q-2", success, tools=swe_tools, text="other swe text"),
                  _identity("swe_smith", task="o__q-2"))
        audit.add(_run(f"t{k}", task, success, tools=terminal_tools, text=text_terminal),
                  RunIdentity("terminalbench2", "m@p", "openhands", f"tb/openhands|m@p|{task}"))
    audit.add(_run("d1", "suite/t", True, tools=("send",)), _identity("agentdojo", task="x"))
    return audit


def test_primary_report_moves_agentdojo_and_terminal_to_sensitivity() -> None:
    report = full_report(_terminal_audit())
    assert report["primary_families"] == ["swe", "mcp", "general_assistant", "computer_use"]
    for group in ("family:injection", "dataset:agentdojo", "family:terminal"):
        assert group not in report["units"]["groups"]
    assert report["terminal_vs_swe"] is None
    sensitivity = report["sensitivity"]
    assert sensitivity["part_of_primary_gate"] is False
    assert sensitivity["families"] == ["injection", "terminal"]
    assert {"dataset:agentdojo", "dataset:terminalbench2"} <= set(sensitivity["units"])
    assert sensitivity["units"]["family:terminal"]["mixed_units_strict_configuration"] == 1
    assert sensitivity["terminal_vs_swe"]["shared_harness_lineages"] == ["openhands"]
    assert "terminal_independent_of_swe" not in report["gate"]["criteria"]


def test_terminal_flagged_when_it_shares_swe_task_text_or_repository() -> None:
    shared = full_report(_terminal_audit(text_terminal=SECRET))["sensitivity"]["terminal_vs_swe"]
    assert shared["criteria"]["no_shared_task_text_id_or_cluster"] is False
    named = full_report(_terminal_audit(task="r"))["sensitivity"]["terminal_vs_swe"]
    assert named["terminal_tasks_named_exactly_after_swe_repository"] == ["r"]
    assert named["independent"] is False


def test_terminal_identical_structure_is_not_independent() -> None:
    report = full_report(_terminal_audit(terminal_tools=("bash", "edit")))
    same = report["sensitivity"]["terminal_vs_swe"]
    assert same["terminal_to_swe"]["placeholder_bigram_jsd"] == 0
    assert same["criteria"]["farther_from_swe_than_swe_datasets_from_each_other"] is False


def _gelato_run(run_id, task, success, *, tools=("click", "type"), output="ok", domain="chrome",
                status_only=False, message=False):
    events = [_event("message", "user", content="t")] if message else []
    events += [] if status_only else [
        e for tool in tools
        for e in (_event("call", name=tool, content={"x": 1}), _event("result", "tool", None,
                                                                      output))]
    return SimpleNamespace(
        id=run_id, task={"id": task, "text": None}, outcome={"success": success},
        dataset={"domain": domain, "item_forms": {"status": 1} if status_only else
                 {"call": len(tools), "status": 1},
                 "statuses": ["TERMINATE"], "error_outputs": 0,
                 "step_counter": {"gaps": 1, "unrecorded_steps_at_least": 2}},
        events=lambda: iter(events))


def _gelato_audit(n_units=60, bug_units=0, agents=("gelato-30b", "gta1-32b"),
                  gelato_tools=("click", "type"), swe_task="o__r-1", message=False):
    audit = FamilyIndependenceAudit()
    for k, success in enumerate((True, False)):
        audit.add(_run(f"s{k}", swe_task, success, tools=("bash", "edit")),
                  RunIdentity("swe_gym_openhands", "m", "openhands", f"m|{swe_task}"))
        audit.add(_run(f"r{k}", "o__q-2", success, tools=("bash", "bash", "edit"),
                       text="other swe text"), _identity("swe_smith", task="o__q-2"))
    for u in range(n_units):
        agent = agents[u % len(agents)]
        unit = f"gelato_osworld/{agent}|chrome|uuid{u}"
        for r, success in enumerate((True, False)):
            output = HARNESS_BUG_MARKER if u < bug_units and not success else "ok"
            audit.add(_gelato_run(f"{unit}|run_{r}", f"uuid{u}", success, output=output,
                                  tools=gelato_tools, status_only=u == 0 and r == 0,
                                  message=message),
                      RunIdentity("gelato_osworld", agent, "osworld", unit))
    return audit


def test_computer_use_is_primary_and_independent_when_criteria_hold() -> None:
    report = full_report(_gelato_audit())
    cu = report["computer_use"]
    assert cu["strict_mixed_units"] == 60
    assert cu["agents_with_mixed_units"] == 2
    assert cu["agents"]["gelato-30b"]["mixed_units_strict_configuration"] == 30
    assert cu["structure"]["swe"]["comparison_defined"] is True
    assert cu["criteria"]["structurally_separated_where_defined"] is True
    assert cu["shared_identity"]["osworld_domains"] == ["chrome"]
    assert cu["diagnostics"]["all"]["runs_status_only"] == 1
    assert cu["diagnostics"]["all"]["runs_without_events"] == 1
    assert cu["diagnostics"]["all"]["runs_with_step_counter_gaps"] == 120
    assert report["gate"]["criteria"]["computer_use_independent"] is True


def test_computer_use_harness_bug_robustness() -> None:
    cu = full_report(_gelato_audit(n_units=60, bug_units=20))["computer_use"]
    assert cu["harness_bug_runs"] == 20
    assert cu["strict_mixed_units_without_harness_bug_runs"] == 40
    assert cu["criteria"]["not_solely_harness_bug_defined"] is False


def test_computer_use_fails_on_one_agent_or_shared_repository_or_structure() -> None:
    one = full_report(_gelato_audit(agents=("gelato-30b",)))["computer_use"]
    assert one["criteria"]["at_least_2_agents_with_mixed_units"] is False
    repo = full_report(_gelato_audit(swe_task="o__chrome-1"))["computer_use"]
    assert repo["shared_identity"]["repository_or_environment_names"] == {
        "computer_use|swe": ["chrome"]}
    assert repo["criteria"]["no_shared_task_trajectory_or_repository_identity"] is False
    same = full_report(_gelato_audit(gelato_tools=("bash", "edit"), message=True))
    assert same["computer_use"]["criteria"]["structurally_separated_where_defined"] is False
