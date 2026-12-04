"""Unit tests for the Markdown-native bi-temporal SQLite graph store and HippoRAG-2 PPR."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from alaya.index.graph_store import (
    SqliteGraphStore,
    extract_note_graph_data,
    get_graph_store,
    index_note_to_graph,
    reset_graph_store,
)
from alaya.index.protocols import GraphStore
from alaya.tools.graph import graph_add_relations, graph_query
from alaya.tools.memory import memory_recall


def _write(vault: Path, rel: str, content: str) -> Path:
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


class TestSqliteGraphStore:
    def teardown_method(self) -> None:
        reset_graph_store()

    def test_implements_graph_store_protocol(self, tmp_path: Path) -> None:
        store = SqliteGraphStore(tmp_path / "graph.db")
        assert isinstance(store, GraphStore)

    def test_multihop_ppr_connects_notes_via_shared_entity(self, tmp_path: Path) -> None:
        store = SqliteGraphStore(tmp_path / "graph.db")
        # Note A and Note C share no wikilinks directly, only entity "Project Helios" via Note B.
        index_note_to_graph(
            "notes/a.md",
            "---\ntitle: Kickoff\nrelations:\n  - src: Alice\n    relation: leads\n    dst: Project Helios\n---\nAlice kicked off work.\n",
            store,
        )
        index_note_to_graph(
            "notes/b.md",
            "---\ntitle: Budget\nrelations:\n  - src: Project Helios\n    relation: funded_by\n    dst: Q4 Reserve\n---\nBudget approved.\n",
            store,
        )
        index_note_to_graph(
            "notes/unrelated.md",
            "---\ntitle: Gardening\n---\nTomatoes need sunlight.\n",
            store,
        )

        hits = store.ppr_search(["notes/a.md"], seed_terms=["Alice", "Project Helios"], limit=5)
        paths = [h["path"] for h in hits]
        assert paths == ["notes/b.md"]
        assert "notes/unrelated.md" not in paths

    def test_bitemporal_as_of_and_invalidation(self, tmp_path: Path) -> None:
        store = SqliteGraphStore(tmp_path / "graph.db")
        store.add_relations("notes/move.md", [
            {
                "src": "Luke", "relation": "lives_in", "dst": "Seattle",
                "valid_from": "2020-01-01", "valid_to": "2024-06-01",
            },
            {
                "src": "Luke", "relation": "lives_in", "dst": "Austin",
                "valid_from": "2024-06-01",
            },
        ])

        past = store.neighbors("Luke", hops=1, as_of="2023-01-01")
        assert any(e["dst_label"] == "Seattle" for e in past)
        assert not any(e["dst_label"] == "Austin" for e in past)

        present = store.neighbors("Luke", hops=1, as_of="2025-01-01")
        assert any(e["dst_label"] == "Austin" for e in present)
        assert not any(e["dst_label"] == "Seattle" for e in present)

        # Invalidate Austin as of 2026-01-01
        updated = store.invalidate_edge("Luke", "lives_in", "Austin", valid_to="2026-01-01")
        assert updated == 1
        future = store.neighbors("Luke", hops=1, as_of="2026-06-01")
        assert not any(e["dst_label"] == "Austin" for e in future)

    def test_zero_spoiler_max_chapter_blocks_future_edges_in_ppr_and_recall(self, tmp_path: Path) -> None:
        _write(
            tmp_path,
            "lore/hero.md",
            "---\ntitle: Hero\nvalid_from_chapter: 1\nrevealed_at_chapter: 1\n---\n"
            "Hero wears an iron mask. See [[Mentor]].\n",
        )
        _write(
            tmp_path,
            "lore/mentor.md",
            "---\ntitle: Mentor\nvalid_from_chapter: 1\nrevealed_at_chapter: 1\n---\n"
            "Mentor trains the hero in swordplay.\n",
        )
        _write(
            tmp_path,
            "lore/twist.md",
            "---\ntitle: Future Twist\nvalid_from_chapter: 1\nsource_chapter: 105\nrevealed_at_chapter: 105\n---\n"
            "SPOILER_105: [[Mentor]] is secretly the villain.\n",
        )

        # Direct vector hit returns only hero.md; graph_expand must pull mentor.md at ch 80
        # and MUST NEVER leak twist.md until ch 105!
        fake_hits = [
            {"path": "lore/hero.md", "title": "Hero", "score": 0.9, "chunk_index": 0, "text": "Hero wears an iron mask."}
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake_hits):
            out80 = memory_recall("Hero", tmp_path, max_chapter=80, graph_expand=True)
            assert "lore/mentor.md" in out80
            assert "trains the hero in swordplay" in out80  # real body text loaded!
            assert "SPOILER_105" not in out80
            assert "lore/twist.md" not in out80

            out105 = memory_recall("Hero", tmp_path, max_chapter=105, graph_expand=True)
            assert "lore/twist.md" in out105
            assert "SPOILER_105" in out105

    def test_graph_add_relations_persists_frontmatter_and_graph_query_reads_it(self, tmp_path: Path) -> None:
        _write(tmp_path, "projects/alaya.md", "---\ntitle: Alaya\n---\nLocal memory server.\n")

        res = json.loads(graph_add_relations(
            "projects/alaya.md",
            [{"src": "Alaya", "relation": "uses", "dst": "LanceDB", "valid_from": "2025-01-01"}],
            tmp_path,
        ))
        assert res["added"] == 1
        assert "LanceDB" in (tmp_path / "projects/alaya.md").read_text()

        # Deduplicates repeated writes
        res2 = json.loads(graph_add_relations(
            "projects/alaya.md",
            [{"src": "Alaya", "relation": "uses", "dst": "LanceDB", "valid_from": "2025-01-01"}],
            tmp_path,
        ))
        assert res2["added"] == 0

        q = json.loads(graph_query("Alaya", tmp_path, hops=1))
        assert q["edge_count"] >= 1
        assert any(e["relation"] == "uses" and e["dst_label"] == "LanceDB" for e in q["edges"])

    def test_references_do_not_clobber_note_title_or_metadata(self, tmp_path: Path) -> None:
        # #279: c supersedes b, and an add_relations touch of b, must keep b's title and valid_to
        store = SqliteGraphStore(tmp_path / "graph.db")
        store.upsert_note_graph("b.md", title="Budget Plan", valid_to="2026-01-01")
        store.upsert_note_graph("a.md", title="A", links=["Budget Plan"])
        store.upsert_note_graph("c.md", title="C", supersedes=["b.md"])
        store.add_relations("b.md", [{"src": "b.md", "relation": "mentions", "dst": "Ledger"}])

        conn = store._connect()
        try:
            label, meta = conn.execute("SELECT label, metadata FROM nodes WHERE id = 'note:b.md'").fetchone()
        finally:
            conn.close()
        assert label == "Budget Plan"
        assert json.loads(meta)["valid_to"] == "2026-01-01"

        # the note's own re-index still updates its title
        store.upsert_note_graph("b.md", title="Budget Plan v2")
        conn = store._connect()
        try:
            assert conn.execute("SELECT label FROM nodes WHERE id = 'note:b.md'").fetchone()[0] == "Budget Plan v2"
        finally:
            conn.close()

    def test_checkpoint_supersede_links_note_to_note(self, tmp_path: Path) -> None:
        # #301: path-qualified [[agents/s1/checkpoint]] must resolve to the note node, not a link node
        from alaya.tools.memory import memory_checkpoint

        v = tmp_path / "v"
        v.mkdir()
        first = memory_checkpoint("s1", "claude", "first", v)
        memory_checkpoint("s2", "claude", "second", v, supersedes=[first])
        store = SqliteGraphStore(tmp_path / "graph.db")
        for p in v.rglob("*.md"):
            index_note_to_graph(str(p.relative_to(v)), p.read_text(), store)

        _, edges = store._load_resolved_graph()
        assert ("note:agents/s2/checkpoint.md", "supersedes", "note:agents/s1/checkpoint.md") in [
            e[:3] for e in edges
        ]

    def test_extract_note_graph_data_handles_inline_tags_and_tuple_relations(self) -> None:
        data = extract_note_graph_data(
            "ideas/x.md",
            "---\ntitle: X\ntags: [rag]\nrelations:\n  - [A, causes, B]\n---\nLink to [[Other|alias]] #graph\n",
        )
        assert data["links"] == ["Other"]
        assert set(data["tags"]) == {"rag", "graph"}
        assert data["relations"] == [{"src": "A", "relation": "causes", "dst": "B"}]

    def test_extract_note_graph_data_repairs_colon_title(self) -> None:
        data = extract_note_graph_data(
            "q3.md", "---\ntitle: Meeting: Q3 plan\ntags:\n  - work\n---\nBody\n"
        )
        assert data["title"] == "Meeting: Q3 plan"
        assert data["tags"] == ["work"]

    def test_extract_note_graph_data_midbody_rule_is_not_frontmatter(self) -> None:
        data = extract_note_graph_data("plain.md", "Intro\n\n---\n\ntitle: x\n---\n")
        assert data["title"] == "plain"

    def test_graph_query_rejects_invalid_hops(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="hops"):
            graph_query("anything", tmp_path, hops=0)

    def test_get_graph_store_singleton(self, tmp_path: Path) -> None:
        s1 = get_graph_store(tmp_path)
        s2 = get_graph_store(tmp_path)
        assert s1 is s2

    def test_ppr_boosts_two_hop_connected_note_over_unconnected_decoy(self, tmp_path: Path) -> None:
        from alaya.index.graph_rag import expand_with_bitemporal_graph

        vault = tmp_path / "ppr_boost_vault"
        (vault / "people").mkdir(parents=True)
        (vault / "projects").mkdir(parents=True)
        (vault / "decisions").mkdir(parents=True)
        (vault / "people/priya.md").write_text(
            "---\ntitle: Priya\nrelations:\n  - relation: leads\n    target: projects/horizon\n---\nLeads [[Horizon]].\n"
        )
        (vault / "projects/horizon.md").write_text(
            "---\ntitle: Horizon\nrelations:\n  - relation: uses\n    target: decisions/tikv\n---\nUses [[TiKV]].\n"
        )
        (vault / "decisions/tikv.md").write_text(
            "---\ntitle: TiKV\n---\nTiKV Raft cluster storage.\n"
        )
        (vault / "decisions/decoy.md").write_text(
            "---\ntitle: Decoy\n---\nUnconnected database note.\n"
        )

        # Initial results rank unconnected decoy (#2) ahead of the true 2-hop target (#3)
        initial = [
            {"path": "people/priya.md", "title": "Priya", "directory": "people", "score": 0.90, "text": "Priya"},
            {"path": "decisions/decoy.md", "title": "Decoy", "directory": "decisions", "score": 0.70, "text": "Decoy"},
            {"path": "decisions/tikv.md", "title": "TiKV", "directory": "decisions", "score": 0.55, "text": "TiKV"},
        ]
        expanded = expand_with_bitemporal_graph(initial, vault, query="Priya storage", graph_store=SqliteGraphStore(vault / "g.db"))
        paths = [r["path"] for r in expanded]
        assert paths.index("decisions/tikv.md") < paths.index("decisions/decoy.md")
        assert "projects/horizon.md" in paths

    def test_seed_weights_set_each_seeds_share_of_ppr_mass(self, tmp_path: Path) -> None:
        store = SqliteGraphStore(tmp_path / "g.db")
        index_note_to_graph("a.md", "---\ntitle: A\n---\n[[A1]]\n", store)
        index_note_to_graph("d.md", "---\ntitle: D\n---\n[[D1]]\n", store)
        index_note_to_graph("a1.md", "---\ntitle: A1\n---\nx\n", store)
        index_note_to_graph("d1.md", "---\ntitle: D1\n---\nx\n", store)

        def order(weights):
            return [h["path"] for h in store.ppr_search(["a.md", "d.md"], seed_weights=weights)]

        assert order([1.0, 0.2]) == ["a1.md", "d1.md"]
        assert order([0.2, 1.0]) == ["d1.md", "a1.md"]

    def test_ppr_reaches_two_hop_note_past_one_hop_fanout(self, tmp_path: Path) -> None:
        """#339: incident -> service -> owner must make the top 10 despite 1-hop neighbours,
        a lookalike second hit with its own neighbours, and weak direct hits."""
        from alaya.index.graph_rag import expand_with_bitemporal_graph

        vault = tmp_path / "v"
        _write(vault, "incidents/inc-1.md", "---\ntitle: INC-1\n---\nHit [[Svc]]. Responders: [[R1]], [[R2]].\n")
        _write(vault, "incidents/inc-2.md", "---\ntitle: INC-2\n---\nHit [[Svc2]]. Responders: [[R3]], [[R4]].\n")
        _write(vault, "services/svc.md", "---\ntitle: Svc\n---\nOwner: [[Owner]].\n")
        _write(vault, "services/svc2.md", "---\ntitle: Svc2\n---\nOwner: [[Owner2]].\n")
        for name in ("R1", "R2", "R3", "R4", "Owner", "Owner2"):
            _write(vault, f"people/{name.lower()}.md", f"---\ntitle: {name}\n---\n{name} badge.\n")
        initial = [
            {"path": "incidents/inc-1.md", "title": "INC-1", "score": 1.0, "text": "INC-1"},
            {"path": "incidents/inc-2.md", "title": "INC-2", "score": 0.55, "text": "INC-2"},
        ] + [
            {"path": f"misc/w{i}.md", "title": f"W{i}", "score": 0.3, "text": "weak"} for i in range(8)
        ]
        expanded = expand_with_bitemporal_graph(
            initial, vault, query="owner of the service INC-1 hit", graph_store=SqliteGraphStore(vault / "g.db"),
        )
        paths = [r["path"] for r in expanded]
        assert "people/owner.md" in paths[:10]
        assert paths[0] == "incidents/inc-1.md"


class TestSameStemLinkResolution:
    """#340: notes sharing a filename stem must stay distinct graph nodes."""

    @staticmethod
    def _targets(tmp_path: Path, body: str) -> set[str]:
        store = SqliteGraphStore(tmp_path / "graph.db")
        for rel in ("projects/Plan.md", "areas/deep/x/Plan.md"):  # deep indexed last
            index_note_to_graph(rel, "plain\n", store)
        index_note_to_graph("notes/src.md", body, store)
        _, edges = store._load_resolved_graph()
        return {dst for src, _, dst, _, _ in edges if src == "note:notes/src.md"}

    def test_folder_qualified_link_hits_only_the_deep_file(self, tmp_path: Path) -> None:
        assert self._targets(tmp_path, "[[areas/deep/x/Plan]]") == {"note:areas/deep/x/Plan.md"}

    def test_heading_and_alias_link_hits_only_the_deep_file(self, tmp_path: Path) -> None:
        got = self._targets(tmp_path, "[[areas/deep/x/Plan#Sec|alias]]")
        assert got == {"note:areas/deep/x/Plan.md"}

    def test_lowercase_bare_link_picks_shortest_path(self, tmp_path: Path) -> None:
        assert self._targets(tmp_path, "[[plan]]") == {"note:projects/Plan.md"}

    def test_neighbors_start_by_bare_stem_picks_shortest_path(self, tmp_path: Path) -> None:
        store = SqliteGraphStore(tmp_path / "graph.db")
        for rel in ("projects/Plan.md", "areas/deep/x/Plan.md"):
            index_note_to_graph(rel, "plain\n", store)
        index_note_to_graph("notes/a.md", "[[projects/Plan]]\n", store)
        index_note_to_graph("notes/b.md", "[[areas/deep/x/Plan]]\n", store)
        out = store.neighbors("plan")
        assert out and {e["src"] for e in out} == {"note:notes/a.md"}
