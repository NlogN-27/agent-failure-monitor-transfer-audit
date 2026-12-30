"""Gate C family-independence and overlap diagnostics across benchmark families.

The audit consumes AgentPile/ATIF runs one at a time and keeps only hashes,
identifiers, counts and abstract symbols. No raw task, message, argument or
result text is retained or reported: every text is normalized
(:func:`normalize_text`) and SHA-256 hashed.

Diagnostics
    * exact normalized task-text and initial-user-instruction hashes;
    * MinHash/LSH near duplicates of the initial user instruction;
    * normalized task-ID collisions;
    * repository/issue identity (SWE instances, MCP GitHub/filesystem prefixes);
    * normalized model, model lineage and harness inventories;
    * raw tool-name and tool-name-token vocabulary overlap;
    * abstract, actor-agnostic event alphabets (``M``/``C``/``R`` and calls as
      within-run first-occurrence placeholders) compared by Jensen-Shannon
      divergence;
    * content hashes of trajectory prefixes and whole trajectories.

Task nodes ``(dataset, task_id)`` linked by an exact text hash, a near-duplicate
component, or a normalized task ID form suspected-duplicate clusters; each
cluster must later sit wholly inside one split.

Outcomes are used only to count mixed ``(model, task)`` units, never to choose
or weight a diagnostic.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np

SCHEMA = "family-independence-audit/0.3"
# Primary four-family gate. AgentDojo (injection) has no strict-configuration
# mixed units, and Terminal-Bench 2 failed the predeclared independence-from-SWE
# test; both are audited only as separate sensitivity families.
FAMILIES = ("swe", "mcp", "general_assistant", "computer_use")
SENSITIVITY_FAMILIES = ("injection", "terminal")
SENSITIVITY_REASONS = {
    "injection": "AgentDojo units mix one clean run with distinct attack configurations; "
    "0 mixed units under strict configuration",
    "terminal": "Terminal-Bench 2 failed the predeclared structural independence-from-SWE "
    "criterion (placeholder-bigram JSD to SWE below the within-SWE maximum)",
}
# Gelato OSWorld harness bug: an exception string in raw tool output. A family is
# not solely bug-defined if removing every run containing it keeps >=50 strict
# mixed units.
HARNESS_BUG_MARKER = "Error: local variable 'resp' referenced before assignment"
DATASET_FAMILY = {
    "gelato_osworld": "computer_use",
    "terminalbench2": "terminal",
    "swe_rebench_openhands": "swe",
    "swe_gym_openhands": "swe",
    "swe_smith": "swe",
    "agentdojo": "injection",
    "mcpmark": "mcp",
    "omnilingual_gaia2": "general_assistant",
}
# Harness declared by each source's documentation; Omnilingual-GAIA2 records it per row.
DECLARED_HARNESS = {
    "swe_rebench_openhands": "openhands",
    "swe_gym_openhands": "openhands",
    "swe_smith": "swe-agent",
    "agentdojo": "agentdojo-pipeline",
    "mcpmark": "mcpmark-agent",
    "gelato_osworld": "osworld-gelato-harness",
}
GROUP_FAMILY = {"mcp_service": "mcp", "terminal_harness": "terminal",
                "computer_use_agent": "computer_use"}
MCP_PRIMARY_SERVICES = ("notion", "postgres")
MCP_REPOSITORY_SERVICES = ("github", "filesystem")
MINIMUM_MIXED_UNITS = 50

PREFIX_EVENTS = 10
PLACEHOLDER_CAP = 8
SHINGLE_WORDS = 5
MAX_SHINGLE_WORDS = 4000
MINHASH_PERMUTATIONS = 64
LSH_BANDS = 16
NEAR_DUPLICATE_THRESHOLD = 0.8
# A shingle in more than 1% (at least 20) of a dataset's distinct instructions is
# prompt template, not task content, and is removed before MinHash.
BOILERPLATE_DF = 0.01
BOILERPLATE_MIN_TEXTS = 20

_SPACE = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^0-9a-z]+")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_DATE = re.compile(r"-(?:20\d{6}|20\d{2}-\d{2}-\d{2})$")
_LINEAGES = (
    ("claude", "claude"),
    ("gpt-oss", "gpt-oss"),
    ("gpt", "gpt"),
    ("o3", "openai-o"),
    ("o4", "openai-o"),
    ("gemini", "gemini"),
    ("gemma", "gemma"),
    ("qwen", "qwen"),
    ("deepseek", "deepseek"),
    ("kimi", "kimi"),
    ("k2", "kimi"),
    ("glm", "glm"),
    ("grok", "grok"),
    ("llama", "llama"),
    ("mistral", "mistral"),
)


# -- normalization -------------------------------------------------------------


def normalize_text(text: str) -> str:
    """NFKC, case-folded, whitespace-collapsed text."""

    return _SPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip().casefold()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_text(content: Any) -> str:
    """Plain text of an ATIF event payload (string, part list, or JSON value)."""

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) for p in content):
        texts = [p.get("text") for p in content]
        if all(isinstance(t, str) for t in texts):
            return "\n".join(texts)
    return json.dumps(content, sort_keys=True, ensure_ascii=False, default=str)


def text_hash(content: Any) -> str | None:
    """SHA-256 of normalized text, or ``None`` for empty text."""

    normalized = normalize_text(content_text(content))
    return sha256(normalized) if normalized else None


def normalize_task_id(task_id: Any) -> str:
    return _NON_ALNUM.sub("", str(task_id).casefold())


def normalize_model(name: Any) -> str:
    """Provider prefix, separators and date suffix removed: ``claude-3-5-sonnet``."""

    value = str(name or "unknown").casefold().split("@", 1)[0].rsplit("/", 1)[-1]
    value = re.sub(r"[\s._:]+", "-", value)
    value = _DATE.sub("", value)
    return re.sub(r"-+", "-", value).strip("-") or "unknown"


def model_lineage(name: Any) -> str:
    normalized = normalize_model(name)
    for marker, lineage in _LINEAGES:
        if normalized.startswith(marker) or f"-{marker}" in f"-{normalized}":
            return lineage
    return "other"


def harness_lineage(name: Any) -> str:
    """Harness family: ``mini-swe-agent`` and ``swe-agent`` share one lineage."""

    value = re.sub(r"[\s._]+", "-", str(name or "unknown").casefold())
    if "swe-agent" in value:
        return "swe-agent"
    if value.startswith("terminus"):
        return "terminus"
    return value


def tool_tokens(name: str) -> set[str]:
    """Lower-case word tokens of a tool name (snake, kebab, dotted and camel case)."""

    return {t for t in _NON_ALNUM.split(_CAMEL.sub(" ", name).casefold()) if len(t) > 1}


def repo_name(name: str) -> str:
    return _NON_ALNUM.sub("", name.casefold())


def repository_identity(
    dataset: str, task_id: str, fields: Mapping[str, Any], service: str | None = None
) -> tuple[str, str | None] | None:
    """``(normalized repository/environment name, issue key)`` from source identifiers."""

    if dataset == "swe_rebench_openhands" and fields.get("repo"):
        return repo_name(str(fields["repo"]).rsplit("/", 1)[-1]), normalize_task_id(task_id)
    if dataset in ("swe_rebench_openhands", "swe_gym_openhands", "swe_smith"):
        owner, sep, rest = str(fields.get("instance_id") or task_id).partition("__")
        if not sep:
            return None
        if dataset == "swe_smith":
            return repo_name(rest.split(".", 1)[0]), normalize_task_id(task_id)
        return repo_name(rest.rsplit("-", 1)[0]), normalize_task_id(task_id)
    if dataset == "gelato_osworld" and fields.get("domain"):
        return repo_name(str(fields["domain"])), None
    if dataset == "mcpmark" and service in MCP_REPOSITORY_SERVICES:
        prefix, sep, _ = task_id.partition("__")
        return (repo_name(prefix), None) if sep else None
    return None


# -- events --------------------------------------------------------------------


def abstract_events(events: Iterable[Any]) -> tuple[list[str], list[str]]:
    """Actor-agnostic kind symbols and the same with calls as first-occurrence placeholders."""

    kinds: list[str] = []
    placeholders: list[str] = []
    order: dict[str, int] = {}
    for event in events:
        symbol = {"message": "M", "call": "C", "result": "R"}.get(event.kind, "X")
        kinds.append(symbol)
        if symbol == "C":
            index = order.setdefault(str(event.name), len(order) + 1)
            symbol = f"C{index}" if index < PLACEHOLDER_CAP else f"C{PLACEHOLDER_CAP}+"
        placeholders.append(symbol)
    return kinds, placeholders


def collapse_calls(kinds: list[str]) -> list[str]:
    """Consecutive calls collapsed to one ``C`` (removes per-step multi-call batching)."""

    return [k for i, k in enumerate(kinds) if not (k == "C" and i and kinds[i - 1] == "C")]


def event_fingerprint(event: Any) -> str:
    payload = [event.kind, event.role, event.name, normalize_text(content_text(event.content))]
    return sha256(json.dumps(payload, ensure_ascii=False))


def ngrams(symbols: list[str], n: int) -> Counter[str]:
    padded = ["^"] + symbols + ["$"]
    return Counter(" ".join(padded[i : i + n]) for i in range(len(padded) - n + 1))


def jensen_shannon(a: Mapping[str, float], b: Mapping[str, float]) -> float | None:
    """Base-2 Jensen-Shannon divergence of two count distributions (0 = identical)."""

    total_a, total_b = sum(a.values()), sum(b.values())
    if not total_a or not total_b:
        return None
    value = 0.0
    for key in set(a) | set(b):
        p, q = a.get(key, 0) / total_a, b.get(key, 0) / total_b
        m = (p + q) / 2
        if p:
            value += 0.5 * p * math.log2(p / m)
        if q:
            value += 0.5 * q * math.log2(q / m)
    return round(max(value, 0.0), 6)


def jaccard(a: set[Any], b: set[Any]) -> float | None:
    union = a | b
    return round(len(a & b) / len(union), 6) if union else None


# -- MinHash -------------------------------------------------------------------


class MinHasher:
    """Deterministic MinHash over word shingles with LSH banding.

    Each shingle gets a 64-bit BLAKE2b hash; permutation ``i`` is the splitmix64
    finalizer of ``hash XOR seed_i`` (wrapping uint64 arithmetic), so different
    permutations select different minimum shingles.
    """

    def __init__(self, permutations: int = MINHASH_PERMUTATIONS, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.seeds = rng.integers(0, np.iinfo(np.uint64).max, size=permutations,
                                  dtype=np.uint64, endpoint=True)

    @staticmethod
    def shingles(normalized: str) -> np.ndarray:
        words = normalized.split(" ")[:MAX_SHINGLE_WORDS]
        if not words or words == [""]:
            return np.empty(0, dtype=np.uint64)
        width = min(SHINGLE_WORDS, len(words))
        unique = {" ".join(words[i : i + width]) for i in range(len(words) - width + 1)}
        return np.fromiter(
            (int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
             for s in sorted(unique)), dtype=np.uint64, count=len(unique))

    def signature_of(self, hashes: np.ndarray) -> np.ndarray | None:
        if not len(hashes):
            return None
        z = hashes[:, None] ^ self.seeds[None, :]
        with np.errstate(over="ignore"):
            z = z + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return z.min(axis=0)

    def signature(self, normalized: str) -> np.ndarray | None:
        return self.signature_of(self.shingles(normalized))


def boilerplate_shingles(
    shingles: Mapping[str, np.ndarray], dataset_of: Mapping[str, str]
) -> dict[str, np.ndarray]:
    """Per dataset, shingles found in more than ``BOILERPLATE_DF`` of its distinct texts."""

    by_dataset: dict[str, list[np.ndarray]] = defaultdict(list)
    for key, hashes in shingles.items():
        by_dataset[dataset_of[key]].append(hashes)
    out = {}
    for dataset, arrays in by_dataset.items():
        limit = max(BOILERPLATE_MIN_TEXTS, int(BOILERPLATE_DF * len(arrays)))
        values, counts = np.unique(np.concatenate(arrays), return_counts=True)
        out[dataset] = values[counts > limit]
    return out


def near_duplicate_groups(
    signatures: Mapping[str, np.ndarray],
    *,
    bands: int = LSH_BANDS,
    threshold: float = NEAR_DUPLICATE_THRESHOLD,
) -> list[list[str]]:
    """Groups of keys whose estimated Jaccard similarity reaches ``threshold``."""

    keys = sorted(signatures)
    if not keys:
        return []
    matrix = np.stack([signatures[k] for k in keys])
    rows = matrix.shape[1] // bands
    forest = UnionFind()
    for band in range(bands):
        buckets: dict[bytes, list[int]] = defaultdict(list)
        block = np.ascontiguousarray(matrix[:, band * rows : (band + 1) * rows])
        for index in range(len(keys)):
            buckets[block[index].tobytes()].append(index)
        for members in buckets.values():
            if len(members) < 2:
                continue
            sub = matrix[members]
            for offset, i in enumerate(members[:-1]):
                similar = (sub[offset + 1 :] == matrix[i]).mean(axis=1) >= threshold
                for j in np.nonzero(similar)[0]:
                    forest.union(keys[i], keys[members[offset + 1 + j]])
    return [sorted(group) for group in forest.groups() if len(group) > 1]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, key: str) -> str:
        self.parent.setdefault(key, key)
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != root:
            self.parent[key], key = root, self.parent[key]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for key in self.parent:
            out[self.find(key)].add(key)
        return list(out.values())


# -- audit ---------------------------------------------------------------------


@dataclass(frozen=True)
class RunIdentity:
    """Source identity of one accepted run, supplied by the family loader."""

    dataset: str
    model: str
    harness: str
    unit_id: str
    config: str | None = None
    service: str | None = None


@dataclass
class _Profile:
    runs: int = 0
    tools: set[str] = field(default_factory=set)
    tokens: set[str] = field(default_factory=set)
    kind_unigrams: Counter[str] = field(default_factory=Counter)
    kind_bigrams: Counter[str] = field(default_factory=Counter)
    placeholder_bigrams: Counter[str] = field(default_factory=Counter)
    placeholder_trigrams: Counter[str] = field(default_factory=Counter)
    collapsed_bigrams: Counter[str] = field(default_factory=Counter)


@dataclass
class _RunRow:
    dataset: str
    family: str
    service: str | None
    harness: str
    run_id: str
    task_key: str
    unit_id: str
    strict_unit_id: str
    model: str
    success: bool
    prefix: str
    full: str
    harness_bug: bool = False


class FamilyIndependenceAudit:
    """Streaming accumulator; :meth:`add` each accepted run, then :meth:`report`."""

    def __init__(self) -> None:
        self.minhash = MinHasher()
        self.rows: list[_RunRow] = []
        self.profiles: dict[str, _Profile] = defaultdict(_Profile)
        self.shingles: dict[str, np.ndarray] = {}  # instruction hash -> shingle hashes
        self.text_dataset: dict[str, str] = {}
        self.node_links: dict[str, set[str]] = defaultdict(set)  # node -> link keys
        self.text_nodes: dict[str, set[str]] = defaultdict(set)  # text hash -> nodes
        self.task_text_nodes: dict[str, set[str]] = defaultdict(set)
        self.repos: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.issues: dict[str, set[str]] = defaultdict(set)
        self.models: dict[str, Counter[str]] = defaultdict(Counter)
        self.harnesses: dict[str, Counter[str]] = defaultdict(Counter)
        self.skipped: Counter[str] = Counter()
        self.run_ids: Counter[str] = Counter()
        self.no_instruction: Counter[str] = Counter()
        self.terminal_task_names: set[str] = set()
        self.families: tuple[str, ...] = FAMILIES + SENSITIVITY_FAMILIES
        self.cu_diag: dict[str, Counter[str]] = defaultdict(Counter)

    def _computer_use_diagnostics(self, run: Any, identity: RunIdentity, events: list[Any],
                                  bug: bool) -> None:
        """Status-only, status-item and step-counter-gap counts per agent (no outcomes)."""

        fields = run.dataset
        forms = fields.get("item_forms") or {}
        counter = fields.get("step_counter") or {}
        for key in ("all", identity.model):
            diag = self.cu_diag[key]
            diag["runs"] += 1
            diag["runs_status_only"] += not forms.get("call")
            diag["runs_with_status_item"] += bool(forms.get("status"))
            diag["runs_without_events"] += not events
            diag["runs_with_step_counter_gaps"] += (counter.get("gaps") or 0) > 0
            diag["step_counter_gaps"] += counter.get("gaps") or 0
            diag["unrecorded_harness_steps_at_least"] += (
                counter.get("unrecorded_steps_at_least") or 0)
            diag["runs_with_harness_bug_marker"] += bug
            diag["runs_with_error_outputs"] += (fields.get("error_outputs") or 0) > 0
            for status in fields.get("statuses") or []:
                diag[f"status:{status}"] += 1

    def add(self, run: Any, identity: RunIdentity) -> None:
        success = run.outcome.get("success")
        task_id = run.task.get("id")
        if not isinstance(success, bool):
            self.skipped[f"{identity.dataset}:outcome_null"] += 1
            return
        if task_id is None:
            self.skipped[f"{identity.dataset}:task_missing"] += 1
            return
        dataset = identity.dataset
        family = DATASET_FAMILY[dataset]
        task_id = str(task_id)
        node = f"{dataset}:{task_id}"
        events = list(run.events())
        kinds, placeholders = abstract_events(events)
        fingerprints = [event_fingerprint(e) for e in events]
        prefix = sha256("|".join(fingerprints[:PREFIX_EVENTS]))
        full = sha256("|".join(fingerprints))
        strict = identity.unit_id if identity.config is None else (
            f"{identity.unit_id}|{identity.config}")
        bug = family == "computer_use" and any(
            e.kind == "result" and HARNESS_BUG_MARKER in content_text(e.content) for e in events)
        if family == "computer_use":
            self._computer_use_diagnostics(run, identity, events, bug)
        self.rows.append(_RunRow(dataset, family, identity.service, identity.harness,
                                 str(run.id), node,
                                 identity.unit_id, strict, identity.model, success, prefix, full,
                                 bug))
        self.run_ids[f"{dataset}:{run.id}"] += 1

        first_user = next((e for e in events if e.kind == "message" and e.role == "user"), None)
        instruction = normalize_text(content_text(first_user.content)) if first_user else ""
        if not instruction:
            self.no_instruction[dataset] += 1
        if instruction:
            digest = sha256(instruction)
            self.text_nodes[digest].add(node)
            self.node_links[node].add(f"text:{digest}")
            if digest not in self.shingles:
                self.shingles[digest] = self.minhash.shingles(instruction)
                self.text_dataset[digest] = dataset
        task_digest = text_hash(run.task.get("text"))
        if task_digest:
            self.task_text_nodes[task_digest].add(node)
            self.node_links[node].add(f"text:{task_digest}")
        self.node_links[node].add(f"tid:{normalize_task_id(task_id)}")

        repo = repository_identity(dataset, task_id, run.dataset, identity.service)
        if family == "terminal":
            self.terminal_task_names.add(task_id)
        if repo:
            self.repos[family][repo[0]].add(node)
            if repo[1]:
                self.issues[repo[1]].add(node)

        groups = [f"family:{family}", f"dataset:{dataset}"]
        if identity.service:
            groups.append(f"mcp_service:{identity.service}")
        if family == "terminal":
            groups.append(f"terminal_harness:{identity.harness}")
        if family == "computer_use":
            groups.append(f"computer_use_agent:{identity.model}")
        collapsed = ngrams(collapse_calls(kinds), 2)
        names = {str(e.name) for e in events if e.kind == "call" and e.name is not None}
        for group in groups:
            profile = self.profiles[group]
            profile.runs += 1
            profile.tools |= {n.casefold() for n in names}
            for name in names:
                profile.tokens |= tool_tokens(name)
            profile.kind_unigrams.update(kinds)
            profile.kind_bigrams.update(ngrams(kinds, 2))
            profile.placeholder_bigrams.update(ngrams(placeholders, 2))
            profile.placeholder_trigrams.update(ngrams(placeholders, 3))
            profile.collapsed_bigrams.update(collapsed)
        self.models[family][identity.model] += 1
        self.harnesses[family][identity.harness] += 1

    # -- report sections ---------------------------------------------------------

    def _mixed(self, key: str, rows: Iterable[_RunRow]) -> int:
        units: dict[str, set[bool]] = defaultdict(set)
        for row in rows:
            units[getattr(row, key)].add(row.success)
        return sum(len(v) == 2 for v in units.values())

    def unit_section(self) -> dict[str, Any]:
        by: dict[str, list[_RunRow]] = defaultdict(list)
        for row in self.rows:
            by[f"family:{row.family}"].append(row)
            by[f"dataset:{row.dataset}"].append(row)
            if row.service:
                by[f"mcp_service:{row.service}"].append(row)
            if row.family == "terminal":
                by[f"terminal_harness:{row.harness}"].append(row)
            if row.family == "computer_use":
                by[f"computer_use_agent:{row.model}"].append(row)
        section = {}
        for group, rows in sorted(by.items()):
            mixed_models: Counter[str] = Counter()
            units: dict[str, set[bool]] = defaultdict(set)
            model_of = {}
            for row in rows:
                units[row.unit_id].add(row.success)
                model_of[row.unit_id] = row.model
            for unit, values in units.items():
                if len(values) == 2:
                    mixed_models[model_of[unit]] += 1
            mixed = sum(mixed_models.values())
            section[group] = {
                "runs": len(rows),
                "tasks": len({r.task_key for r in rows}),
                "model_task_units": len(units),
                "mixed_model_task_units": mixed,
                "mixed_units_strict_configuration": self._mixed("strict_unit_id", rows),
                "harness_bug_runs": sum(r.harness_bug for r in rows),
                "mixed_units_strict_without_harness_bug_runs": self._mixed(
                    "strict_unit_id", [r for r in rows if not r.harness_bug]),
                "models": len({r.model for r in rows}),
                "models_with_mixed_units": len(mixed_models),
                "largest_model_share_of_mixed_units": round(
                    max(mixed_models.values()) / mixed, 6) if mixed else None,
            }
        primary = sum(section.get(f"mcp_service:{s}", {}).get("mixed_model_task_units", 0)
                      for s in MCP_PRIMARY_SERVICES)
        primary_strict = sum(
            section.get(f"mcp_service:{s}", {}).get("mixed_units_strict_configuration", 0)
            for s in MCP_PRIMARY_SERVICES)
        return {
            "groups": section,
            "mcp_primary_services": list(MCP_PRIMARY_SERVICES),
            "mcp_primary_mixed_units": primary,
            "mcp_primary_mixed_units_strict_configuration": primary_strict,
            "mcp_primary_retains_minimum": primary >= MINIMUM_MIXED_UNITS,
            "duplicate_run_ids": sum(c > 1 for c in self.run_ids.values()),
            "skipped": dict(self.skipped),
            "runs_without_initial_user_instruction": dict(sorted(self.no_instruction.items())),
        }

    def _family_of_node(self, node: str) -> str:
        return DATASET_FAMILY[node.split(":", 1)[0]]

    def exact_text_section(self) -> dict[str, Any]:
        def summarize(index: Mapping[str, set[str]]) -> dict[str, Any]:
            shared = {h: nodes for h, nodes in index.items() if len(nodes) > 1}
            datasets = {h: {n.split(":", 1)[0] for n in v} for h, v in shared.items()}
            families = {h: {self._family_of_node(n) for n in v} for h, v in shared.items()}
            return {
                "hashes": len(index),
                "hashes_shared_by_multiple_tasks": len(shared),
                "hashes_crossing_datasets": sum(len(d) > 1 for d in datasets.values()),
                "hashes_crossing_families": sum(len(f) > 1 for f in families.values()),
                "cross_family": [
                    {"sha256": h, "families": sorted(families[h]), "tasks": sorted(shared[h])}
                    for h in sorted(shared) if len(families[h]) > 1
                ],
                "within_dataset_multi_task_hashes": dict(sorted(Counter(
                    next(iter(datasets[h])) for h in shared if len(datasets[h]) == 1).items())),
            }

        return {"initial_user_instruction": summarize(self.text_nodes),
                "source_task_text": summarize(self.task_text_nodes)}

    def task_id_section(self) -> dict[str, Any]:
        index: dict[str, set[str]] = defaultdict(set)
        for node, links in self.node_links.items():
            for link in links:
                if link.startswith("tid:"):
                    index[link[4:]].add(node)
        collisions = {k: v for k, v in index.items() if len(v) > 1}
        cross = {k: v for k, v in collisions.items()
                 if len({self._family_of_node(n) for n in v}) > 1}
        cross_dataset = Counter(
            "+".join(sorted({n.split(":", 1)[0] for n in v})) for v in collisions.values())
        return {"normalized_ids": len(index), "collisions": len(collisions),
                "collisions_by_datasets": dict(sorted(cross_dataset.items())),
                "cross_family": [{"normalized_id": k, "tasks": sorted(v)}
                                 for k, v in sorted(cross.items())]}

    def repository_section(self) -> dict[str, Any]:
        names = {family: set(repos) for family, repos in self.repos.items()}
        cross = {}
        for a, b in combinations(sorted(names), 2):
            shared = sorted(names[a] & names[b])
            cross[f"{a}|{b}"] = {"shared": shared, "count": len(shared)}
        swe_datasets: dict[str, set[str]] = defaultdict(set)
        for repo, nodes in self.repos.get("swe", {}).items():
            for node in nodes:
                swe_datasets[node.split(":", 1)[0]].add(repo)
        within_swe = {f"{a}|{b}": len(swe_datasets[a] & swe_datasets[b])
                      for a, b in combinations(sorted(swe_datasets), 2)}
        issue_cross = Counter("+".join(sorted({n.split(":", 1)[0] for n in v}))
                              for v in self.issues.values() if len({
                                  n.split(":", 1)[0] for n in v}) > 1)
        return {
            "repositories_by_family": {f: len(v) for f, v in sorted(names.items())},
            "mcp_repository_prefixes": sorted(names.get("mcp", set())),
            "cross_family_shared_repositories": cross,
            "swe_repositories_by_dataset": {d: len(v) for d, v in sorted(swe_datasets.items())},
            "swe_shared_repositories_between_datasets": within_swe,
            "swe_issue_keys_shared_between_datasets": dict(sorted(issue_cross.items())),
        }

    def model_section(self) -> dict[str, Any]:
        normalized = {f: {normalize_model(m) for m in c} for f, c in self.models.items()}
        lineages = {f: {model_lineage(m) for m in c} for f, c in self.models.items()}
        harness = {f: set(c) for f, c in self.harnesses.items()}
        harness_lin = {f: {harness_lineage(h) for h in c} for f, c in self.harnesses.items()}
        pairs = {}
        for a, b in combinations(sorted(self.models), 2):
            pairs[f"{a}|{b}"] = {
                "shared_normalized_models": sorted(normalized[a] & normalized[b]),
                "shared_lineages": sorted(lineages[a] & lineages[b] - {"other"}),
                "shared_harnesses": sorted(harness[a] & harness[b]),
                "shared_harness_lineages": sorted(harness_lin[a] & harness_lin[b]),
            }
        lineage_families = Counter(lin for v in lineages.values() for lin in v - {"other"})
        return {
            "models_by_family": {f: dict(c.most_common()) for f, c in sorted(self.models.items())},
            "normalized_models_by_family": {f: sorted(v) for f, v in sorted(normalized.items())},
            "lineages_by_family": {f: sorted(v) for f, v in sorted(lineages.items())},
            "harnesses_by_family": {f: dict(c) for f, c in sorted(self.harnesses.items())},
            "pairs": pairs,
            "lineages_in_multiple_families": sorted(
                k for k, v in lineage_families.items() if v > 1),
        }

    def _profile_pairs(self, groups: list[str]) -> dict[str, Any]:
        out = {}
        for a, b in combinations(groups, 2):
            pa, pb = self.profiles[a], self.profiles[b]
            out[f"{a}|{b}"] = {
                "tool_name_jaccard": jaccard(pa.tools, pb.tools),
                "shared_tool_names": sorted(pa.tools & pb.tools)[:25],
                "shared_tool_name_count": len(pa.tools & pb.tools),
                "tool_token_jaccard": jaccard(pa.tokens, pb.tokens),
                "kind_unigram_jsd": jensen_shannon(pa.kind_unigrams, pb.kind_unigrams),
                "kind_bigram_jsd": jensen_shannon(pa.kind_bigrams, pb.kind_bigrams),
                "placeholder_bigram_jsd": jensen_shannon(
                    pa.placeholder_bigrams, pb.placeholder_bigrams),
                "placeholder_trigram_jsd": jensen_shannon(
                    pa.placeholder_trigrams, pb.placeholder_trigrams),
                "collapsed_kind_bigram_jsd": jensen_shannon(
                    pa.collapsed_bigrams, pb.collapsed_bigrams),
                "placeholder_bigram_alphabet_jaccard": jaccard(
                    set(pa.placeholder_bigrams), set(pb.placeholder_bigrams)),
            }
        return out

    def vocabulary_section(self) -> dict[str, Any]:
        families = [f"family:{f}" for f in self.families if f"family:{f}" in self.profiles]
        services = sorted(g for g in self.profiles if g.startswith("mcp_service:"))
        service_vs_swe = {}
        for service in services:
            others = [s for s in services if s != service]
            to_swe = jensen_shannon(self.profiles[service].placeholder_bigrams,
                                    self.profiles["family:swe"].placeholder_bigrams) \
                if "family:swe" in self.profiles else None
            to_mcp = [jensen_shannon(self.profiles[service].placeholder_bigrams,
                                     self.profiles[o].placeholder_bigrams) for o in others]
            to_mcp = [v for v in to_mcp if v is not None]
            service_vs_swe[service.split(":", 1)[1]] = {
                "placeholder_bigram_jsd_to_swe": to_swe,
                "mean_placeholder_bigram_jsd_to_other_mcp_services":
                    round(sum(to_mcp) / len(to_mcp), 6) if to_mcp else None,
                "closer_to_swe_than_to_other_mcp_services":
                    None if to_swe is None or not to_mcp else to_swe < sum(to_mcp) / len(to_mcp),
            }
        profiles = {
            group: {
                "runs": p.runs,
                "tool_names": len(p.tools),
                "tool_tokens": len(p.tokens),
                "kind_unigram_share": {k: round(v / sum(p.kind_unigrams.values()), 6)
                                       for k, v in sorted(p.kind_unigrams.items())},
                "placeholder_bigram_types": len(p.placeholder_bigrams),
            }
            for group, p in sorted(self.profiles.items())
        }
        return {"profiles": profiles, "family_pairs": self._profile_pairs(families),
                "mcp_service_pairs": self._profile_pairs(services + (
                    ["family:swe"] if "family:swe" in self.profiles else [])),
                "mcp_services_vs_swe": service_vs_swe}

    def prefix_section(self) -> dict[str, Any]:
        def summarize(attr: str) -> dict[str, Any]:
            groups: dict[str, list[_RunRow]] = defaultdict(list)
            for row in self.rows:
                groups[getattr(row, attr)].append(row)
            kinds: Counter[str] = Counter()
            runs: Counter[str] = Counter()
            discordant: Counter[str] = Counter()
            cross_family = []
            cross_by_family: Counter[str] = Counter()
            for digest, rows in groups.items():
                if len(rows) < 2:
                    continue
                if len({r.success for r in rows}) > 1:
                    discordant[rows[0].dataset] += 1
                if len({r.family for r in rows}) > 1:
                    kind = "cross_family"
                    cross_by_family.update({r.family for r in rows})
                    cross_family.append({"sha256": digest,
                                         "runs": sorted(f"{r.dataset}:{r.run_id}" for r in rows)})
                elif len({r.dataset for r in rows}) > 1:
                    kind = "cross_dataset"
                elif len({r.task_key for r in rows}) > 1:
                    kind = "cross_task"
                elif len({r.unit_id for r in rows}) > 1:
                    kind = "same_task_cross_unit"
                else:
                    kind = "same_unit"
                kinds[kind] += 1
                runs[kind] += len(rows)
            by_dataset = Counter(r.dataset for v in groups.values() if len(v) > 1 for r in v)
            return {"distinct_hashes": len(groups), "duplicate_groups_by_kind": dict(kinds),
                    "runs_in_duplicate_groups_by_kind": dict(runs),
                    "runs_in_duplicate_groups_by_dataset": dict(sorted(by_dataset.items())),
                    "outcome_discordant_groups_by_dataset": dict(sorted(discordant.items())),
                    "cross_family": cross_family[:50],
                    "cross_family_groups": len(cross_family),
                    "cross_family_groups_by_family": dict(sorted(cross_by_family.items()))}

        return {"prefix_events": PREFIX_EVENTS, "prefix": summarize("prefix"),
                "full_trajectory": summarize("full")}

    def _signatures(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        boilerplate = boilerplate_shingles(self.shingles, self.text_dataset)
        signatures = {}
        template_only: Counter[str] = Counter()
        for key, hashes in self.shingles.items():
            dataset = self.text_dataset[key]
            kept = hashes[~np.isin(hashes, boilerplate[dataset])]
            signature = self.minhash.signature_of(kept)
            if signature is None:
                template_only[dataset] += 1
            else:
                signatures[key] = signature
        return signatures, {
            "boilerplate_shingles_by_dataset": {d: int(len(v))
                                                for d, v in sorted(boilerplate.items())},
            "template_only_texts_by_dataset": dict(sorted(template_only.items())),
        }

    def cluster_section(self) -> tuple[dict[str, Any], list[set[str]]]:
        forest = UnionFind()
        signatures, filtering = self._signatures()
        near = near_duplicate_groups(signatures)
        near_of = {h: f"near:{group[0]}" for group in near for h in group}
        link_nodes: dict[str, set[str]] = defaultdict(set)
        for node, links in self.node_links.items():
            forest.find(node)
            for link in links:
                link_nodes[link].add(node)
                if link.startswith("text:") and link[5:] in near_of:
                    link_nodes[near_of[link[5:]]].add(node)
        reasons: dict[str, Counter[str]] = defaultdict(Counter)
        for link, nodes in link_nodes.items():
            if len(nodes) > 1:
                first = min(nodes)
                for node in nodes:
                    forest.union(first, node)
        for link, nodes in link_nodes.items():
            if len(nodes) > 1:
                reasons[forest.find(min(nodes))][link.split(":", 1)[0]] += 1
        clusters = sorted((g for g in forest.groups()), key=lambda g: min(g))
        multi = [c for c in clusters if len(c) > 1]
        rendered = []
        for cluster in multi:
            members = sorted(cluster)
            datasets = sorted({m.split(":", 1)[0] for m in members})
            families = sorted({self._family_of_node(m) for m in members})
            rendered.append({
                "id": "cl-" + sha256("\n".join(members))[:12],
                "size": len(members),
                "datasets": datasets,
                "families": families,
                "link_types": dict(reasons[forest.find(members[0])]),
                "members": members,
            })
        assignment = sorted(f"{m}\t{'cl-' + sha256(chr(10).join(sorted(c)))[:12]}"
                            for c in clusters for m in c)
        section = {
            "near_duplicate": {"permutations": MINHASH_PERMUTATIONS, "bands": LSH_BANDS,
                               "shingle_words": SHINGLE_WORDS, "threshold":
                               NEAR_DUPLICATE_THRESHOLD, "boilerplate_df": BOILERPLATE_DF,
                               "boilerplate_min_texts": BOILERPLATE_MIN_TEXTS,
                               "texts": len(self.shingles), "signed_texts": len(signatures),
                               "groups": len(near),
                               "largest_group": max((len(g) for g in near), default=0),
                               **filtering},
            "task_nodes": sum(len(c) for c in clusters),
            "clusters": len(clusters),
            "multi_task_clusters": len(multi),
            "multi_task_clusters_by_datasets": dict(sorted(Counter(
                "+".join(c["datasets"]) for c in rendered).items())),
            "cross_dataset_clusters": sum(len(c["datasets"]) > 1 for c in rendered),
            "cross_family_clusters": [c for c in rendered if len(c["families"]) > 1],
            "assignment_sha256": sha256("\n".join(assignment)),
            "multi_task_cluster_members": rendered,
        }
        return section, clusters

    def unit_configuration_section(self) -> dict[str, Any]:
        configs: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        for row in self.rows:
            configs[row.dataset][row.unit_id].add(row.strict_unit_id)
        return {dataset: {"units": len(units),
                          "units_mixing_configurations": sum(len(v) > 1 for v in units.values())}
                for dataset, units in sorted(configs.items())}

    def restricted(self, families: Iterable[str]) -> FamilyIndependenceAudit:
        """A view holding only runs, tasks and profiles of ``families``."""

        keep = set(families)
        datasets = {d for d, f in DATASET_FAMILY.items() if f in keep}

        def node_ok(node: str) -> bool:
            return node.split(":", 1)[0] in datasets

        def group_ok(group: str) -> bool:
            kind, _, name = group.partition(":")
            if kind == "family":
                return name in keep
            if kind == "dataset":
                return name in datasets
            return GROUP_FAMILY.get(kind) in keep

        view = FamilyIndependenceAudit.__new__(FamilyIndependenceAudit)
        view.minhash = self.minhash
        view.rows = [r for r in self.rows if r.family in keep]
        view.profiles = defaultdict(_Profile, {
            g: p for g, p in self.profiles.items() if group_ok(g)})
        view.shingles = {k: v for k, v in self.shingles.items()
                         if self.text_dataset[k] in datasets}
        view.text_dataset = {k: self.text_dataset[k] for k in view.shingles}
        view.node_links = defaultdict(set, {
            n: v for n, v in self.node_links.items() if node_ok(n)})

        def nodes(index: Mapping[str, set[str]]) -> dict[str, set[str]]:
            out: dict[str, set[str]] = defaultdict(set)
            for key, members in index.items():
                kept = {n for n in members if node_ok(n)}
                if kept:
                    out[key] = kept
            return out

        view.text_nodes = nodes(self.text_nodes)
        view.task_text_nodes = nodes(self.task_text_nodes)
        view.issues = nodes(self.issues)
        view.repos = defaultdict(lambda: defaultdict(set), {
            f: v for f, v in self.repos.items() if f in keep})
        view.models = defaultdict(Counter, {f: c for f, c in self.models.items() if f in keep})
        view.harnesses = defaultdict(Counter, {
            f: c for f, c in self.harnesses.items() if f in keep})

        def counts(counter: Counter[str], sep: str | None) -> Counter[str]:
            return Counter({k: v for k, v in counter.items()
                            if (k.split(sep, 1)[0] if sep else k) in datasets})

        view.skipped = counts(self.skipped, ":")
        view.run_ids = counts(self.run_ids, ":")
        view.no_instruction = counts(self.no_instruction, None)
        view.terminal_task_names = set(self.terminal_task_names) if "terminal" in keep else set()
        view.families = tuple(f for f in FAMILIES + SENSITIVITY_FAMILIES if f in keep)
        view.cu_diag = self.cu_diag if "computer_use" in keep else defaultdict(Counter)
        return view

    def terminal_vs_swe_section(self, clusters: Mapping[str, Any],
                                exact: Mapping[str, Any]) -> dict[str, Any] | None:
        """Terminal-Bench 2 similarity to SWE, judged by fixed criteria (no filtering).

        Terminal counts as independent of SWE only when (1) no task text, task ID or
        near-duplicate cluster is shared; (2) no Terminal task name equals an SWE
        repository name; (3) on both the placeholder bigram alphabet and the
        call-collapsed kind bigram alphabet, Terminal is farther from SWE than the
        most distant pair of SWE source datasets is from each other.
        """

        if "family:terminal" not in self.profiles or "family:swe" not in self.profiles:
            return None
        term, swe = self.profiles["family:terminal"], self.profiles["family:swe"]
        swe_sets = sorted(g for g in self.profiles
                          if g.startswith("dataset:") and DATASET_FAMILY[g[8:]] == "swe")
        within = {
            "placeholder_bigram_jsd": [jensen_shannon(self.profiles[a].placeholder_bigrams,
                                                      self.profiles[b].placeholder_bigrams)
                                       for a, b in combinations(swe_sets, 2)],
            "collapsed_kind_bigram_jsd": [jensen_shannon(self.profiles[a].collapsed_bigrams,
                                                         self.profiles[b].collapsed_bigrams)
                                          for a, b in combinations(swe_sets, 2)],
        }
        to_swe = {"placeholder_bigram_jsd": jensen_shannon(term.placeholder_bigrams,
                                                           swe.placeholder_bigrams),
                  "collapsed_kind_bigram_jsd": jensen_shannon(term.collapsed_bigrams,
                                                              swe.collapsed_bigrams)}
        to_family = {}
        for family in self.families:
            if family in ("terminal",) or f"family:{family}" not in self.profiles:
                continue
            other = self.profiles[f"family:{family}"]
            to_family[family] = {
                "placeholder_bigram_jsd": jensen_shannon(term.placeholder_bigrams,
                                                         other.placeholder_bigrams),
                "collapsed_kind_bigram_jsd": jensen_shannon(term.collapsed_bigrams,
                                                            other.collapsed_bigrams),
                "tool_name_jaccard": jaccard(term.tools, other.tools),
                "tool_token_jaccard": jaccard(term.tokens, other.tokens),
            }
        nearest = {metric: min(to_family, key=lambda f: to_family[f][metric])
                   for metric in ("placeholder_bigram_jsd", "collapsed_kind_bigram_jsd")}
        by_harness = {}
        for group in sorted(g for g in self.profiles if g.startswith("terminal_harness:")):
            p = self.profiles[group]
            rest = _Profile()
            for g2 in self.profiles:
                if g2.startswith("terminal_harness:") and g2 != group:
                    rest.placeholder_bigrams.update(self.profiles[g2].placeholder_bigrams)
            by_harness[group.split(":", 1)[1]] = {
                "runs": p.runs,
                "placeholder_bigram_jsd_to_swe": jensen_shannon(
                    p.placeholder_bigrams, swe.placeholder_bigrams),
                "placeholder_bigram_jsd_to_other_terminal_harnesses": jensen_shannon(
                    p.placeholder_bigrams, rest.placeholder_bigrams),
                "collapsed_kind_bigram_jsd_to_swe": jensen_shannon(
                    p.collapsed_bigrams, swe.collapsed_bigrams),
                "tool_name_jaccard_to_swe": jaccard(p.tools, swe.tools),
                "shared_tool_names_with_swe": sorted(p.tools & swe.tools)[:25],
            }
        swe_repos = set(self.repos.get("swe", {}))
        exact_repo = sorted(t for t in self.terminal_task_names if repo_name(t) in swe_repos)
        token_repo = sorted({f"{t}~{tok}" for t in self.terminal_task_names
                             for tok in re.split(r"[-_]", t.casefold())
                             if len(tok) >= 4 and tok in swe_repos})
        shared_clusters = [c for c in clusters["cross_family_clusters"]
                           if {"terminal", "swe"} <= set(c["families"])]
        shared_text = sum(
            {"terminal", "swe"} <= set(item["families"])
            for kind in ("initial_user_instruction", "source_task_text")
            for item in exact[kind]["cross_family"])
        models = {f: {normalize_model(m) for m in c} for f, c in self.models.items()}
        harness_lin = {f: {harness_lineage(h) for h in c} for f, c in self.harnesses.items()}
        shared_harness = sorted(harness_lin["terminal"] & harness_lin.get("swe", set()))
        harness_runs = sum(c for h, c in self.harnesses["terminal"].items()
                           if harness_lineage(h) in shared_harness)
        within_max = {k: max(v) for k, v in within.items() if v}
        structural = {k: to_swe[k] is not None and k in within_max
                      and to_swe[k] > within_max[k] for k in to_swe}
        criteria = {
            "no_shared_task_text_id_or_cluster": not shared_clusters and not shared_text,
            "no_terminal_task_named_after_swe_repository": not exact_repo,
            "farther_from_swe_than_swe_datasets_from_each_other": all(structural.values()),
        }
        return {
            "rule": "fixed before inspection of Terminal results; no runs filtered",
            "terminal_to_swe": to_swe,
            "within_swe_dataset_pairs": {k: {"values": v, "max": within_max.get(k)}
                                         for k, v in within.items()},
            "structural_distance_exceeds_within_swe": structural,
            "terminal_to_each_family": to_family,
            "nearest_family": nearest,
            "real_tool_names": {"terminal_tools": len(term.tools), "swe_tools": len(swe.tools),
                                "shared": sorted(term.tools & swe.tools)[:40],
                                "shared_count": len(term.tools & swe.tools),
                                "jaccard": jaccard(term.tools, swe.tools)},
            "by_terminal_harness": by_harness,
            "shared_harness_lineages": shared_harness,
            "terminal_runs_on_shared_harness_lineage": harness_runs,
            "terminal_runs": term.runs,
            "shared_normalized_models": sorted(models["terminal"] & models.get("swe", set())),
            "shared_task_text_hashes": shared_text,
            "shared_clusters": len(shared_clusters),
            "terminal_tasks_named_exactly_after_swe_repository": exact_repo,
            "terminal_task_name_tokens_matching_swe_repository": token_repo,
            "criteria": criteria,
            "independent": all(criteria.values()),
        }

    def _within_family_max(self, family: str, metric: str) -> float | None:
        datasets = sorted(g for g in self.profiles if g.startswith("dataset:")
                          and DATASET_FAMILY[g[8:]] == family)
        values = [jensen_shannon(getattr(self.profiles[a], metric),
                                 getattr(self.profiles[b], metric))
                  for a, b in combinations(datasets, 2)]
        values = [v for v in values if v is not None]
        return max(values) if values else None

    def computer_use_section(self, report: Mapping[str, Any]) -> dict[str, Any] | None:
        """Gelato OSWorld independence under criteria declared before interpretation.

        1. No shared identity: no cross-family exact text, normalized task ID,
           near-duplicate cluster, prefix or full-trajectory hash, or repository /
           environment name touches computer_use.
        2. At least 2 agents with strict mixed units.
        3. Structure: for every other primary family with >=2 source datasets,
           computer_use is farther from it than that family's most distant dataset
           pair, on both the placeholder-bigram and call-collapsed kind-bigram JSD.
           Families with one dataset have no defined within-family variation; their
           distances are reported, not judged. At least one comparison must be defined.
        4. Not solely harness-bug-defined: removing every run whose raw tool output
           contains ``HARNESS_BUG_MARKER`` leaves >=50 strict mixed units.
        """

        if "family:computer_use" not in self.profiles:
            return None
        cu = self.profiles["family:computer_use"]
        metrics = ("placeholder_bigrams", "collapsed_bigrams")
        label = {"placeholder_bigrams": "placeholder_bigram_jsd",
                 "collapsed_bigrams": "collapsed_kind_bigram_jsd"}
        structure = {}
        for family in FAMILIES:
            if family == "computer_use" or f"family:{family}" not in self.profiles:
                continue
            other = self.profiles[f"family:{family}"]
            row: dict[str, Any] = {
                "tool_name_jaccard": jaccard(cu.tools, other.tools),
                "shared_tool_names": sorted(cu.tools & other.tools),
                "tool_token_jaccard": jaccard(cu.tokens, other.tokens),
            }
            verdicts = []
            for metric in metrics:
                distance = jensen_shannon(getattr(cu, metric), getattr(other, metric))
                within = self._within_family_max(family, metric)
                row[label[metric]] = distance
                row[f"within_family_max_{label[metric]}"] = within
                if within is not None and distance is not None:
                    verdicts.append(distance > within)
            row["comparison_defined"] = bool(verdicts)
            row["separated"] = all(verdicts) if verdicts else None
            structure[family] = row
        defined = [r["separated"] for r in structure.values() if r["comparison_defined"]]

        def touches(families: Iterable[str]) -> bool:
            return "computer_use" in families

        exact = report["exact_text"]
        shared_text = sum(touches(i["families"]) for k in ("initial_user_instruction",
                                                             "source_task_text")
                          for i in exact[k]["cross_family"])
        shared_ids = sum(any(self._family_of_node(t) == "computer_use" for t in i["tasks"])
                         for i in report["task_ids"]["cross_family"])
        shared_clusters = sum(touches(c["families"])
                              for c in report["clusters"]["cross_family_clusters"])
        traj = report["trajectory_duplicates"]
        shared_traj = {k: traj[k]["cross_family_groups_by_family"].get("computer_use", 0)
                       for k in ("prefix", "full_trajectory")}
        repos = report["repositories"]["cross_family_shared_repositories"]
        shared_repos = {k: v["shared"] for k, v in repos.items()
                        if "computer_use" in k.split("|") and v["count"]}
        groups = report["units"]["groups"]
        family = groups["family:computer_use"]
        agents = {g.split(":", 1)[1]: {k: v[k] for k in (
            "runs", "tasks", "model_task_units", "mixed_model_task_units",
            "mixed_units_strict_configuration", "harness_bug_runs",
            "mixed_units_strict_without_harness_bug_runs")}
            for g, v in groups.items() if g.startswith("computer_use_agent:")}
        agents_with_mixed = sum(v["mixed_units_strict_configuration"] > 0
                                for v in agents.values())
        robust = family["mixed_units_strict_without_harness_bug_runs"]
        criteria = {
            "no_shared_task_trajectory_or_repository_identity": not (
                shared_text or shared_ids or shared_clusters or any(shared_traj.values())
                or shared_repos),
            "at_least_2_agents_with_mixed_units": agents_with_mixed >= 2,
            "structurally_separated_where_defined": bool(defined) and all(defined),
            "not_solely_harness_bug_defined": robust >= MINIMUM_MIXED_UNITS,
        }
        domains = sorted(self.repos.get("computer_use", {}))
        return {
            "rule": "declared before inspection; no runs filtered for the primary counts",
            "harness_bug_marker": HARNESS_BUG_MARKER,
            "shared_identity": {"exact_text_hashes": shared_text, "task_ids": shared_ids,
                                "clusters": shared_clusters, "trajectory_hashes": shared_traj,
                                "repository_or_environment_names": shared_repos,
                                "osworld_domains": domains},
            "structure": structure,
            "agents": agents,
            "agents_with_mixed_units": agents_with_mixed,
            "strict_mixed_units": family["mixed_units_strict_configuration"],
            "harness_bug_runs": family["harness_bug_runs"],
            "strict_mixed_units_without_harness_bug_runs": robust,
            "diagnostics": {k: dict(sorted(v.items())) for k, v in sorted(self.cu_diag.items())},
            "diagnostic_notes": [
                "status items (TERMINATE/INFEASIBLE) become ATIF steps with no message or "
                "call, so they emit no events; status-only runs have empty event streams",
                "Gelato has no user instruction or task text; task overlap is checked by "
                "normalized task UUID and domain only",
            ],
            "criteria": criteria,
            "independent": all(criteria.values()),
        }

    def report(self) -> dict[str, Any]:
        units = self.unit_section()
        exact = self.exact_text_section()
        task_ids = self.task_id_section()
        clusters, _ = self.cluster_section()
        report = {
            "schema": SCHEMA,
            "privacy": "no raw source text; texts are NFKC/casefold/whitespace-normalized "
            "then SHA-256 hashed; identifiers, model, tool and repository names only",
            "outcome_use": "outcomes only count mixed (model, task) units",
            "units": units,
            "unit_configuration": self.unit_configuration_section(),
            "exact_text": exact,
            "task_ids": task_ids,
            "repositories": self.repository_section(),
            "models_and_harnesses": self.model_section(),
            "vocabulary_and_alphabet": self.vocabulary_section(),
            "trajectory_duplicates": self.prefix_section(),
            "clusters": clusters,
            "terminal_vs_swe": self.terminal_vs_swe_section(clusters, exact),
        }
        report["computer_use"] = self.computer_use_section(report)
        report["gate"] = evaluate_gate(report)
        return report


def full_report(audit: FamilyIndependenceAudit) -> dict[str, Any]:
    """Primary four-family report plus a separate AgentDojo sensitivity section."""

    report = audit.restricted(FAMILIES).report()
    report["primary_families"] = list(FAMILIES)
    if any(r.family in SENSITIVITY_FAMILIES for r in audit.rows):
        wide = audit.restricted(FAMILIES + SENSITIVITY_FAMILIES).report()
        report["sensitivity"] = sensitivity_summary(wide, SENSITIVITY_FAMILIES)
        report["sensitivity"]["terminal_vs_swe"] = wide["terminal_vs_swe"]
        report["sensitivity"]["gate_if_included"] = {
            k: wide["gate"][k] for k in ("cross_family_exact_duplicates",
                                         "cross_family_suspected_duplicate_clusters")}
    return report


def sensitivity_summary(wide: Mapping[str, Any], families: Iterable[str]) -> dict[str, Any]:
    """Overlap of sensitivity families with the primary families; not part of the gate."""

    names = tuple(families)

    def touches(key: str) -> bool:
        return any(f in key for f in names)

    exact = wide["exact_text"]
    clusters = wide["clusters"]["cross_family_clusters"]
    return {
        "families": list(names),
        "part_of_primary_gate": False,
        "reasons": {f: SENSITIVITY_REASONS.get(f) for f in names},
        "units": {g: v for g, v in wide["units"]["groups"].items()
                  if (g.startswith("family:") and g[7:] in names)
                  or (g.startswith("dataset:") and DATASET_FAMILY[g[8:]] in names)},
        "unit_configuration": {k: v for k, v in wide["unit_configuration"].items()
                               if DATASET_FAMILY[k] in names},
        "cross_family_exact_text": {k: [i for i in exact[k]["cross_family"]
                                        if set(i["families"]) & set(names)]
                                    for k in ("initial_user_instruction", "source_task_text")},
        "cross_family_task_ids": [i for i in wide["task_ids"]["cross_family"]
                                  if any(DATASET_FAMILY[t.split(":", 1)[0]] in names
                                         for t in i["tasks"])],
        "cross_family_clusters": [c for c in clusters if set(c["families"]) & set(names)],
        "models_and_harnesses": {k: v for k, v in wide["models_and_harnesses"]["pairs"].items()
                                 if touches(k)},
        "vocabulary_family_pairs": {k: v for k, v in
                                    wide["vocabulary_and_alphabet"]["family_pairs"].items()
                                    if touches(k)},
        "trajectory_cross_family_groups": {
            k: wide["trajectory_duplicates"][k]["cross_family_groups"]
            for k in ("prefix", "full_trajectory")},
        "repositories_shared_with_sensitivity_families": {
            k: v for k, v in wide["repositories"]["cross_family_shared_repositories"].items()
            if set(k.split("|")) & set(names)},
    }


def evaluate_gate(report: Mapping[str, Any]) -> dict[str, Any]:
    """Section 3 independence criteria; unmeasurable criteria are reported as such."""

    exact = report["exact_text"]
    cross_exact = (exact["initial_user_instruction"]["hashes_crossing_families"]
                   + exact["source_task_text"]["hashes_crossing_families"]
                   + len(report["task_ids"]["cross_family"]))
    groups = report["units"]["groups"]
    family_models = {f: groups.get(f"family:{f}", {}).get("models_with_mixed_units", 0)
                     for f in FAMILIES}
    family_units = {f: groups.get(f"family:{f}", {}).get("mixed_model_task_units", 0)
                    for f in FAMILIES}
    strict_units = {f: groups.get(f"family:{f}", {}).get("mixed_units_strict_configuration", 0)
                    for f in FAMILIES}
    # Outer folds hold out whole families, so a cluster can sit in one split only
    # when it does not cross families.
    cross_clusters = len(report["clusters"]["cross_family_clusters"])
    criteria = {
        "no_exact_task_duplicate_crosses_families": cross_exact == 0,
        "near_duplicate_clusters_grouped": cross_clusters == 0,
        "mcp_notion_postgres_retain_50_mixed_units":
            report["units"]["mcp_primary_retains_minimum"],
        "no_family_defined_by_one_model": all(v >= 2 for v in family_models.values()),
        "every_family_retains_50_mixed_units":
            all(v >= MINIMUM_MIXED_UNITS for v in family_units.values()),
        # Protocol section 1.3: repeated runs must share the recorded configuration.
        "every_family_retains_50_mixed_units_strict_configuration":
            all(v >= MINIMUM_MIXED_UNITS for v in strict_units.values()),
    }
    if "computer_use" in FAMILIES:
        cu = report.get("computer_use") or {}
        for name, value in (cu.get("criteria") or {}).items():
            criteria[f"computer_use_{name}"] = value
        criteria["computer_use_independent"] = bool(cu.get("independent"))
    if "terminal" in FAMILIES:
        terminal = report.get("terminal_vs_swe")
        criteria["terminal_independent_of_swe"] = bool(terminal and terminal["independent"])
    return {
        "criteria": criteria,
        "cross_family_exact_duplicates": cross_exact,
        "cross_family_suspected_duplicate_clusters": cross_clusters,
        "models_with_mixed_units_by_family": family_models,
        "mixed_units_by_family": family_units,
        "mixed_units_strict_configuration_by_family": strict_units,
        "not_evaluated": {
            "no_family_defined_by_one_outcome_producing_bug":
                "requires outcome-mechanism review; proxy reported as "
                "trajectory_duplicates.full_trajectory.outcome_discordant_groups_by_dataset",
        },
        "families": list(FAMILIES),
        "passed": all(criteria.values()),
    }
