"""Self-check for the synthetic vault generator behind the vault retrieval eval (#334)."""
import re
from collections import deque
from pathlib import Path

import pytest

from alaya.vault import (
    WIKILINK_RE,
    iter_vault_md,
    parse_note,
    pick_wikilink_path,
    stem_groups,
    wikilink_stem,
)
from tests.eval.vault.generate import LINK_MODES, generate

N = 300


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _read(vault: Path) -> dict[str, str]:
    return {str(p.relative_to(vault)): p.read_text() for p in iter_vault_md(vault)}


def _link_graph(notes: dict[str, str], mode: str) -> dict[str, set[str]]:
    """Undirected resolved link graph; raises if any link fails to resolve."""
    if mode == "obsidian":
        candidates = stem_groups(notes)

        def resolve(target: str) -> str | None:
            return pick_wikilink_path(target, candidates(wikilink_stem(target)))
    else:
        by_title = {parse_note(text).title: rel for rel, text in notes.items()}
        resolve = by_title.get
    graph: dict[str, set[str]] = {rel: set() for rel in notes}
    for rel, text in notes.items():
        for m in WIKILINK_RE.finditer(text):
            dst = resolve(m.group(1))
            assert dst, f"{rel}: unresolved link {m.group(0)}"
            graph[rel].add(dst)
            graph[dst].add(rel)
    return graph


def _distance(graph: dict[str, set[str]], src: str, dst: str) -> int | None:
    seen, queue = {src: 0}, deque([src])
    while queue:
        cur = queue.popleft()
        if cur == dst:
            return seen[cur]
        for nxt in graph[cur]:
            if nxt not in seen:
                seen[nxt] = seen[cur] + 1
                queue.append(nxt)
    return None


@pytest.fixture(scope="module", params=LINK_MODES)
def generated(request, tmp_path_factory):
    vault = tmp_path_factory.mktemp(request.param)
    queries = generate(vault, N, seed=7, link_mode=request.param)
    return request.param, vault, queries, _read(vault)


def test_deterministic_for_seed(generated, tmp_path_factory) -> None:
    mode, _vault, queries, notes = generated
    again = tmp_path_factory.mktemp("again")
    assert generate(again, N, seed=7, link_mode=mode) == queries
    assert _read(again) == notes


def test_vault_markers_and_size(generated) -> None:
    mode, vault, _queries, notes = generated
    if mode == "obsidian":
        assert (vault / ".obsidian").is_dir()
        assert not (vault / ".zk").exists()
        assert any("tags:\n  - " in t for t in notes.values()) and any("tags: [" in t for t in notes.values())
        assert sum(rel.endswith("/Overview.md") for rel in notes) > 1  # stem collisions
    else:
        assert (vault / ".zk" / "config.toml").is_file()
    assert len(notes) == N


def test_gold_paths_exist_and_hop_types_present(generated) -> None:
    _mode, vault, queries, _notes = generated
    assert {q["hops"] for q in queries} == {0, 1, 2}
    assert len({q["id"] for q in queries}) == len(queries)
    for q in queries:
        for rel in [q["anchor"], *q["gold"]]:
            assert (vault / rel).is_file(), rel


def test_links_resolve_and_hop_labels_match_graph_distance(generated) -> None:
    mode, _vault, queries, notes = generated
    graph = _link_graph(notes, mode)
    for q in queries:
        assert _distance(graph, q["anchor"], q["gold"][0]) == q["hops"], q


def test_obsidian_links_use_collision_prone_spellings(generated) -> None:
    mode, _vault, _queries, notes = generated
    if mode != "obsidian":
        pytest.skip("Obsidian-only link forms")
    text = "\n".join(notes.values())
    assert re.search(r"\[\[[^\]|#]+#Ownership\|[^\]]+\]\]", text)  # [[X#H|alias]]
    assert re.search(r"\[\[projects/[^\]]+/Overview", text)  # folder-qualified collision
    assert re.search(r"\[\[[a-z][a-z ]+[a-z]\]\]", text)  # lowercase (case-insensitive) link
    # An archived note shares each such person's stem; bare links must pick the shorter live note.
    archived = [rel for rel in notes if rel.startswith("archive/people/")]
    assert archived
    stem = Path(archived[0]).stem
    assert pick_wikilink_path(stem, stem_groups(notes)(stem.lower())) == f"people/{stem}.md"


def test_hop_queries_share_no_distinctive_term_with_gold(generated) -> None:
    _mode, _vault, queries, notes = generated
    df: dict[str, int] = {}
    for text in notes.values():
        for t in _tokens(text):
            df[t] = df.get(t, 0) + 1
    common = 0.02 * len(notes)
    for q in queries:
        gold = notes[q["gold"][0]]
        title = _tokens(re.search(r"^# (.+)$", gold, re.MULTILINE).group(1))
        shared = _tokens(q["query"]) & _tokens(gold)
        if q["hops"]:
            assert not {t for t in shared if df[t] < common}, q  # no rare term in common
            assert not shared & title, q  # and the gold note's name is never in the query
        else:
            assert title - {"overview"} <= _tokens(q["query"]), q  # direct queries name their gold note


def test_harness_summary_and_parsers() -> None:
    from tests.eval.vault.run import _RECALL_HEAD_RE, _SEARCH_ROW_RE, markdown, summarize

    table = ("| Title | Path | Score | Snippet |\n|---|---|---|---|\n"
             "| [[A]] | `a/x.md` | 0.9 | s `b.md` |\n| [[B]] | `b.md` | 0.5 |  |")
    assert _SEARCH_ROW_RE.findall(table) == ["a/x.md", "b.md"]
    assert _RECALL_HEAD_RE.findall("### [[A]] — `a/x.md` (score 0.9)\n\nbody `c.md`") == ["a/x.md"]

    def row(hops, ranked, in_budget):
        return {"link_mode": "zk", "notes": 60, "variant": "recall", "id": "x", "hops": hops, "ranked": ranked,
                "gold": ["g.md"], "anchor": "a.md", "query_ms": 10.0,
                "in_budget": {"1000": in_budget}, "tokens": {"1000": 900}}

    summary = summarize([row(0, ["g.md"], True), row(2, ["a.md"] * 5 + ["g.md"], False)])
    by_hops = {r["hops"]: r for r in summary}
    assert by_hops["all"]["recall@5"] == 0.5 and by_hops["all"]["recall@10"] == 1.0
    assert by_hops["2"]["gold@1000"] == 0.0 and by_hops["2"]["anchor@10"] == 1.0
    meta = {"date": "d", "git_sha": "s", "seed": 0, "embedder": "e", "minutes": 0, "budgets": [1000]}
    assert "| zk | 60 | recall | all | 2 |" in markdown(summary, [], meta)
