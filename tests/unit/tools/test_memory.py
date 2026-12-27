"""Unit tests for agent memory tools."""
from pathlib import Path
from unittest.mock import patch

import pytest
from fastmcp import FastMCP

from alaya import tokens
from alaya.backend.config import get_backend
from alaya.tools import memory
from alaya.tools.memory import (
    get_memory_context,
    memory_checkpoint,
    memory_recall,
    memory_resume,
    memory_stale,
    memory_supersede,
    _safe_session_id,
)


@pytest.fixture
def backend(vault: Path):
    return get_backend(vault)


class TestSessionIdValidation:
    @pytest.mark.parametrize("bad", ["", "  ", ".", "..", "a/b", "a\\b", ".hidden"])
    def test_rejects_traversal_and_empty(self, bad: str) -> None:
        with pytest.raises(ValueError):
            _safe_session_id(bad)

    def test_accepts_plain_id(self) -> None:
        assert _safe_session_id(" run-42 ") == "run-42"

    def test_checkpoint_rejects_escaping_session_id(self, vault: Path) -> None:
        with pytest.raises(ValueError):
            memory_checkpoint("../escape", "planner", "summary", vault)


class TestCheckpoint:
    def test_writes_to_agent_dir_with_agent_memory_type(self, vault: Path, backend) -> None:
        path = memory_checkpoint(
            "run-1", "planner", "Did the thing.", vault, backend=backend,
        )
        assert path == "agents/run-1/checkpoint.md"
        content = (vault / path).read_text()
        assert "type: agent-memory" in content
        assert "session: run-1" in content
        assert "Did the thing." in content

    def test_entities_become_wikilinks(self, vault: Path, backend) -> None:
        path = memory_checkpoint(
            "run-2", "planner", "s", vault,
            entities=["Alice", "Project Alaya"], backend=backend,
        )
        content = (vault / path).read_text()
        assert "[[Alice]]" in content
        assert "[[Project Alaya]]" in content

    def test_open_items_and_decisions_rendered(self, vault: Path, backend) -> None:
        path = memory_checkpoint(
            "run-3", "gen", "s", vault,
            open_items=["fix the gate"], decisions=["use RRF"], backend=backend,
        )
        content = (vault / path).read_text()
        assert "- [ ] fix the gate" in content
        assert "- use RRF" in content

    def test_overwrites_previous_checkpoint(self, vault: Path, backend) -> None:
        memory_checkpoint("run-4", "a", "first", vault, backend=backend)
        path = memory_checkpoint("run-4", "a", "second", vault, backend=backend)
        content = (vault / path).read_text()
        assert "second" in content
        assert "first" not in content

    def test_emits_note_event(self, vault: Path, backend) -> None:
        from alaya.events import NoteEvent, EventType, on_note_change, clear_listeners

        seen: list[NoteEvent] = []
        clear_listeners()
        on_note_change(seen.append)
        try:
            memory_checkpoint("run-5", "a", "s", vault, backend=backend)
        finally:
            clear_listeners()

        assert len(seen) == 1
        assert seen[0].event_type is EventType.CREATED
        assert seen[0].path == "agents/run-5/checkpoint.md"

    def test_rejects_out_of_range_confidence(self, vault: Path, backend) -> None:
        with pytest.raises(ValueError):
            memory_checkpoint("run-6", "a", "s", vault, confidence=1.5, backend=backend)

    def test_respects_configured_agent_dir(self, vault: Path, backend) -> None:
        backend.config.agent_dir = "runs"
        path = memory_checkpoint("run-7", "a", "s", vault, backend=backend)
        assert path == "runs/run-7/checkpoint.md"


class TestResume:
    def test_round_trip_returns_summary(self, vault: Path, backend) -> None:
        memory_checkpoint(
            "run-10", "planner", "The summary line.", vault,
            open_items=["next thing"], backend=backend,
        )
        out = memory_resume("run-10", vault, backend=backend)
        assert "The summary line." in out
        assert "next thing" in out
        assert "token_count:" in out

    def test_includes_one_hop_linked_notes(self, vault: Path, backend) -> None:
        target = vault / "ideas" / "linked-target.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("---\ntitle: Linked Target\n---\n\nBody of the linked note.\n")

        memory_checkpoint(
            "run-11", "planner", "s", vault,
            entities=["Linked Target"], backend=backend,
        )
        out = memory_resume("run-11", vault, budget_tokens=4000, backend=backend)
        assert "Linked context" in out
        assert "Body of the linked note." in out

    def test_missing_checkpoint_is_not_an_error(self, vault: Path, backend) -> None:
        out = memory_resume("nope", vault, backend=backend)
        assert "No checkpoint" in out
        assert "sources: 0" in out

    def test_respects_budget(self, vault: Path, backend) -> None:
        memory_checkpoint("run-12", "planner", "word " * 2000, vault, backend=backend)
        out = memory_resume("run-12", vault, budget_tokens=200, backend=backend)
        assert tokens.count_tokens(out) <= 200

    def test_rejects_non_positive_budget(self, vault: Path, backend) -> None:
        with pytest.raises(ValueError):
            memory_resume("run-13", vault, budget_tokens=0, backend=backend)


class TestRecall:
    def test_no_index_degrades_gracefully(self, vault: Path, backend) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=False):
            out = memory_recall("anything", vault, backend=backend)
        assert "No index available" in out
        assert "sources: 0" in out

    def test_returns_chunk_text_within_budget(self, vault: Path, backend) -> None:
        fake = [
            {"path": "ideas/a.md", "title": "A", "score": 0.9, "text": "word " * 400},
            {"path": "ideas/b.md", "title": "B", "score": 0.8, "text": "other " * 400},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake):
            out = memory_recall("q", vault, budget_tokens=300, backend=backend)

        assert tokens.count_tokens(out) <= 300
        assert "ideas/a.md" in out
        assert "truncated" in out

    def test_empty_results_message(self, vault: Path, backend) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=[]):
            out = memory_recall("q", vault, backend=backend)
        assert "No vault context found" in out

    def test_dedupes_repeated_paths(self, vault: Path, backend) -> None:
        fake = [
            {"path": "ideas/a.md", "title": "A", "score": 0.9, "text": "first chunk"},
            {"path": "ideas/a.md", "title": "A", "score": 0.5, "text": "second chunk"},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake):
            out = memory_recall("q", vault, budget_tokens=2000, backend=backend)
        assert out.count("ideas/a.md") == 1
        assert "sources: 1" in out

    def test_rejects_non_positive_budget(self, vault: Path, backend) -> None:
        with pytest.raises(ValueError):
            memory_recall("q", vault, budget_tokens=0, backend=backend)

    def test_includes_agent_memory_by_default(self, vault: Path, backend) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=[]) as mock:
            memory_recall("q", vault, backend=backend)
        assert mock.call_args.kwargs["exclude_types"] is None

    def test_groups_multi_chunks_in_document_order_without_duplicate_prefix(self, vault: Path, backend) -> None:
        fake = [
            {
                "path": "ideas/a.md", "title": "A", "score": 0.9, "chunk_index": 2,
                "text": "From note: A | Date: 2026-01-01\n\nLater section body.",
            },
            {
                "path": "ideas/b.md", "title": "B", "score": 0.8, "chunk_index": 0,
                "text": "Other note body.",
            },
            {
                "path": "ideas/a.md", "title": "A", "score": 0.7, "chunk_index": 0,
                "text": "From note: A | Date: 2026-01-01\n\nEarlier section body.",
            },
        ]
        out = _recall(vault, backend, fake)
        assert out.count("ideas/a.md") == 1
        assert out.count("From note: A | Date: 2026-01-01") == 1
        assert "sources: 2" in out
        # Both chunks are present under A's heading in chunk_index order (0 before 2),
        # and A's block still ranks ahead of B because A's best chunk scored 0.9 > 0.8.
        assert out.index("From note: A | Date: 2026-01-01") < out.index("Earlier section body.")
        assert out.index("Earlier section body.") < out.index("Later section body.")
        assert out.index("Later section body.") < out.index("Other note body.")

    def test_max_chunks_per_note_one_keeps_only_best_chunk(self, vault: Path, backend) -> None:
        fake = [
            {"path": "ideas/a.md", "title": "A", "score": 0.9, "chunk_index": 0, "text": "first chunk"},
            {"path": "ideas/a.md", "title": "A", "score": 0.5, "chunk_index": 1, "text": "second chunk"},
        ]
        out = _recall(vault, backend, fake, max_chunks_per_note=1)
        assert "first chunk" in out
        assert "second chunk" not in out

    def test_strong_sibling_chunk_beats_weak_distinct_note_in_budget(self, vault: Path, backend) -> None:
        """#365: a note's 2nd chunk scoring 0.85 is packed before a 0.2 stranger, within budget."""
        from alaya.index.store import _dedup_by_path

        def row(path, idx, score, word):
            return {"path": path, "title": path, "directory": "ideas", "chunk_index": idx,
                    "_relevance_score": score, "text": f"{word} " * 150}

        rows = [row("ideas/a.md", 0, 0.95, "alpha"), row("ideas/a.md", 1, 0.85, "evidence"),
                row("ideas/b.md", 0, 0.25, "beta"), row("ideas/c.md", 0, 0.20, "gamma")]
        hits = _dedup_by_path(rows, limit=60, max_chunks_per_note=3)
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=hits):
            out = memory_recall("q", vault, budget_tokens=400, backend=backend)
        assert tokens.count_tokens(out) <= 400
        assert "evidence" in out
        assert "gamma" not in out

    def test_rejects_non_positive_max_chunks_per_note(self, vault: Path, backend) -> None:
        with pytest.raises(ValueError):
            memory_recall("q", vault, max_chunks_per_note=0, backend=backend)

    def test_rerank_passed_to_search(self, vault: Path, backend) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=[]) as mock:
            memory_recall("q", vault, rerank=True, backend=backend)
        assert mock.call_args.kwargs["rerank"] is True


def _memory_note(vault: Path, rel: str, *, updated: str, ttl_days: int, confidence: float) -> None:
    path = vault / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ntype: agent-memory\nconfidence: {confidence}\nttl_days: {ttl_days}\n"
        f"updated: {updated}\n---\n\nbody\n"
    )


def _recall(vault: Path, backend, fake: list[dict], **kw) -> str:
    with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
         patch("alaya.tools.search._run_corrective_search", return_value=fake):
        return memory_recall("q", vault, budget_tokens=2000, backend=backend, **kw)


class TestGetMemoryContext:
    """#145: the structured helper behind memory_recall and the HTTP/Resource surface."""

    def test_top_k_one_chunk_per_note(self, vault: Path) -> None:
        fake = [
            {"path": "ideas/a.md", "title": "A", "score": 0.9, "text": "a1"},
            {"path": "ideas/a.md", "title": "A", "score": 0.8, "text": "a2"},
            {"path": "ideas/b.md", "title": "B", "score": 0.7, "text": "b"},
            {"path": "ideas/c.md", "title": "C", "score": 0.6, "text": "c"},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake):
            out = get_memory_context("q", vault, k=2)
        assert [(r["path"], r["text"]) for r in out] == [("ideas/a.md", "a1"), ("ideas/b.md", "b")]

    def test_no_index_returns_none(self, vault: Path) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=False):
            assert get_memory_context("q", vault) is None

    def test_k_must_be_positive(self, vault: Path) -> None:
        with pytest.raises(ValueError):
            get_memory_context("q", vault, k=0)


class TestMemoryRecallFreshness:
    """#169: recall honors ttl_days, confidence and since."""

    def test_expired_checkpoint_excluded_unless_asked(self, vault: Path, backend) -> None:
        _memory_note(vault, "agents/old/checkpoint.md",
                     updated="2025-01-01T00:00:00+00:00", ttl_days=30, confidence=0.9)
        fake = [{"path": "agents/old/checkpoint.md", "title": "Old", "score": 0.9, "text": "old"}]
        assert "agents/old/checkpoint.md" not in _recall(vault, backend, fake)
        assert "agents/old/checkpoint.md" in _recall(vault, backend, fake, include_expired=True)

    def test_expired_superseder_still_recalled(self, vault: Path, backend) -> None:
        """#344: an expired checkpoint that superseded a note must not hide the fact."""
        _note(vault, "facts/v1.md")
        path = memory_checkpoint("v2", "a", "moved to Oslo", vault, ttl_days=0,
                                 supersedes=["facts/v1.md"], backend=backend)
        fake = [
            {"path": "facts/v1.md", "title": "V1", "score": 0.9, "text": "lives in Bergen"},
            {"path": path, "title": "V2", "score": 0.8, "text": "moved to Oslo"},
        ]
        out = _recall(vault, backend, fake)
        assert path in out and "facts/v1.md" not in out

    def test_fresh_checkpoint_kept(self, vault: Path, backend) -> None:
        path = memory_checkpoint("s1", "a", "summary", vault, ttl_days=1, backend=backend)
        fake = [{"path": path, "title": "C", "score": 0.9, "text": "summary"}]
        assert path in _recall(vault, backend, fake)

    def test_higher_confidence_ranks_first(self, vault: Path, backend) -> None:
        now = "2099-01-01T00:00:00+00:00"
        _memory_note(vault, "agents/low/checkpoint.md", updated=now, ttl_days=30, confidence=0.2)
        _memory_note(vault, "agents/high/checkpoint.md", updated=now, ttl_days=30, confidence=0.95)
        fake = [
            {"path": "agents/low/checkpoint.md", "title": "Low", "score": 0.8, "text": "x"},
            {"path": "agents/high/checkpoint.md", "title": "High", "score": 0.8, "text": "y"},
        ]
        out = _recall(vault, backend, fake)
        assert out.index("agents/high/") < out.index("agents/low/")

    def test_since_passed_to_search(self, vault: Path, backend) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=[]) as mock:
            memory_recall("q", vault, since="2026-11-01", backend=backend)
        assert mock.call_args.kwargs["since"] == "2026-11-01"

    def test_ordinary_notes_rank_as_before(self, vault: Path, backend) -> None:
        fake = [
            {"path": "ideas/b.md", "title": "B", "score": 0.5, "text": "b"},
            {"path": "ideas/a.md", "title": "A", "score": 0.9, "text": "a"},
        ]
        out = _recall(vault, backend, fake)
        assert out.index("ideas/b.md") < out.index("ideas/a.md")
        assert "(score 0.500)" in out and "(score 0.900)" in out


def _note(vault: Path, rel: str, body: str = "body", fm: str | None = None) -> str:
    """A note titled as its file stem, so its link key is the same on zk and Obsidian."""
    path = vault / rel
    fm = fm if fm is not None else f"title: {path.stem}\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{fm}---\n\n{body}\n")
    return rel


class TestMemorySupersede:
    """#171: mark old memory replaced instead of overwriting it."""

    def test_recall_returns_new_not_old(self, vault: Path, backend) -> None:
        _note(vault, "decisions/db-old.md", "Use MySQL.")
        _note(vault, "decisions/db-new.md", "Use Postgres.")
        memory_supersede("decisions/db-old.md", "decisions/db-new.md", vault,
                         reason="MySQL lacks\nwhat we need", backend=backend)
        fake = [
            {"path": "decisions/db-old.md", "title": "Old", "score": 0.9, "text": "Use MySQL."},
            {"path": "decisions/db-new.md", "title": "New", "score": 0.8, "text": "Use Postgres."},
        ]
        out = _recall(vault, backend, fake)
        assert "db-new.md" in out and "db-old.md" not in out

        both = _recall(vault, backend, fake, include_superseded=True)
        assert "`decisions/db-old.md` (score 0.900) — superseded by [[db-new]]" in both
        assert "db-new.md" in both

    def test_writes_valid_frontmatter_both_ways(self, vault: Path, backend) -> None:
        import yaml

        _note(vault, "a.md", fm="title: a\ntags:\n  - x\n")
        _note(vault, "b.md", fm='title: b\nsupersedes: ["[[z]]"]\n')
        memory_supersede("a.md", "[[b]]", vault, reason="changed", backend=backend)
        memory_supersede("a.md", "b.md", vault, backend=backend)  # idempotent on the list

        a, b = (vault / "a.md").read_text(), (vault / "b.md").read_text()
        meta_a = yaml.safe_load(a.split("---")[1])
        meta_b = yaml.safe_load(b.split("---")[1])
        assert meta_a == {"title": "a", "tags": ["x"], "superseded_by": "[[b]]"}
        assert meta_b["supersedes"] == ["[[z]]", "[[a]]"]
        assert "> Superseded by [[b]] on " in a and ": changed" in a

    def test_keeps_supersedes_list_when_title_has_colon(self, vault: Path, backend) -> None:
        """#276: a malformed title must not drop existing block-list supersedes."""
        from alaya.vault import parse_frontmatter

        _note(vault, "a.md")
        _note(vault, "b.md", fm='title: Meeting: Q3 plan\nsupersedes:\n  - "[[x]]"\n')
        memory_supersede("a.md", "b.md", vault, backend=backend)
        b = (vault / "b.md").read_text()
        assert "title: Meeting: Q3 plan" in b
        assert parse_frontmatter(b)[0]["supersedes"] == ["[[x]]", "[[a]]"]

    def test_links_resolve_in_graph(self, vault: Path, backend) -> None:
        _note(vault, "a.md")
        _note(vault, "b.md")
        memory_supersede("a.md", "b.md", vault, backend=backend)
        assert backend.resolve_wikilink("b").resolve() == (vault / "b.md").resolve()
        assert backend.resolve_wikilink("a").resolve() == (vault / "a.md").resolve()
        from alaya.index.graph_rag import _WIKILINK_RE
        assert "b" in _WIKILINK_RE.findall((vault / "a.md").read_text())
        assert "a" in _WIKILINK_RE.findall((vault / "b.md").read_text())

    def test_note_without_frontmatter_gets_one(self, vault: Path, backend) -> None:
        (vault / "plain.md").write_text("# Plain\n\ntext\n")  # no frontmatter
        _note(vault, "b.md")
        memory_supersede("plain.md", "b.md", vault, backend=backend)
        assert (vault / "plain.md").read_text().startswith('---\nsuperseded_by: "[[b]]"\n---\n\n# Plain')

    def test_rejects_self_missing_and_escaping(self, vault: Path, backend) -> None:
        _note(vault, "a.md")
        with pytest.raises(ValueError):
            memory_supersede("a.md", "a.md", vault, backend=backend)
        with pytest.raises(FileNotFoundError):
            memory_supersede("a.md", "nope.md", vault, backend=backend)
        with pytest.raises(ValueError):
            memory_supersede("../outside.md", "a.md", vault, backend=backend)

    def test_emits_events_for_both(self, vault: Path, backend) -> None:
        from alaya.events import on_note_change, _listeners
        _note(vault, "a.md")
        _note(vault, "b.md")
        seen = []
        on_note_change(seen.append)
        try:
            memory_supersede("a.md", "b.md", vault, backend=backend)
        finally:
            _listeners.remove(seen.append)
        assert sorted(e.path for e in seen) == ["a.md", "b.md"]

    def test_checkpoint_supersedes(self, vault: Path, backend) -> None:
        _note(vault, "agents/old/checkpoint.md")
        path = memory_checkpoint("new", "a", "s", vault, supersedes=["agents/old/checkpoint.md"], backend=backend)
        assert 'superseded_by: "[[' in (vault / "agents/old/checkpoint.md").read_text()
        assert "supersedes:" in (vault / path).read_text()

    def test_checkpoint_with_missing_supersedes_writes_nothing(self, vault: Path, backend) -> None:
        with pytest.raises(FileNotFoundError):
            memory_checkpoint("new", "a", "s", vault, supersedes=["missing.md"], backend=backend)
        assert not (vault / "agents/new/checkpoint.md").exists()


def _memory(vault: Path, rel: str, *, updated="2099-01-01T00:00:00+00:00", ttl=30,
            confidence=0.9, body="body") -> str:
    fm = (f"title: {Path(rel).stem}\ntype: agent-memory\nconfidence: {confidence}\n"
          f"ttl_days: {ttl}\nupdated: {updated}\n")
    return _note(vault, rel, body, fm=fm)


class TestMemoryStale:
    """#172: find memory that needs upkeep."""

    def _section(self, out: str, name: str) -> str:
        return out.split(f"### {name}")[1].split("###")[0]

    def test_groups(self, vault: Path, backend) -> None:
        _memory(vault, "agents/old/checkpoint.md", updated="2025-01-01T00:00:00+00:00", body="[[hub]]")
        _memory(vault, "agents/unsure/checkpoint.md", confidence=0.2, body="[[hub]]")
        _memory(vault, "agents/alone/checkpoint.md")
        _memory(vault, "agents/linked/checkpoint.md")
        _note(vault, "hub.md", "see [[checkpoint-linked]]")
        # zk links by title, so give the linked checkpoint a title the hub links to
        p = vault / "agents/linked/checkpoint.md"
        p.write_text(p.read_text().replace("title: checkpoint", "title: checkpoint-linked"))
        with patch("alaya.tools.memory._near_duplicates",
                   return_value=[("agents/a.md", "agents/b.md", 0.97)]):
            out = memory_stale(vault, backend=backend)

        assert "agents/old/checkpoint.md" in self._section(out, "expired")
        assert "agents/unsure/checkpoint.md` — confidence 0.2" in self._section(out, "low_confidence")
        orphans = self._section(out, "orphans")
        assert "agents/alone/" in orphans
        assert "agents/linked/" not in orphans and "agents/old/" not in orphans
        assert "`agents/a.md` ≈ `agents/b.md` (0.97)" in self._section(out, "near_duplicates")
        assert "hub.md" not in out  # ordinary notes are never reported
        assert "<!-- token_count:" in out

    def test_scope_limit_and_budget(self, vault: Path, backend) -> None:
        for i in range(30):
            _memory(vault, f"agents/s{i:02}/checkpoint.md", confidence=0.1, body="x " * 50)
        _memory(vault, "elsewhere/m.md", confidence=0.1)
        with patch("alaya.tools.memory._near_duplicates", return_value=[]):
            out = memory_stale(vault, scope="agents", limit=5, backend=backend)
            small = memory_stale(vault, budget_tokens=120, backend=backend)
        assert "elsewhere/m.md" not in out
        assert "### low_confidence (30, first 5)" in out
        assert tokens.count_tokens(small) <= 120 and "truncated" in small
        with pytest.raises(ValueError):
            memory_stale(vault, scope="../out", backend=backend)

    def test_near_duplicates_from_vectors(self, vault: Path) -> None:
        from unittest.mock import MagicMock

        from alaya.tools.memory import _near_duplicates

        rows = [
            {"path": "a.md", "vector": [1.0, 0.0]}, {"path": "a.md", "vector": [1.0, 0.1]},
            {"path": "b.md", "vector": [1.0, 0.05]},
            {"path": "c.md", "vector": [0.0, 1.0]},
            {"path": "not-memory.md", "vector": [1.0, 0.05]},
        ]
        store = MagicMock()
        store._get_table.return_value.search.return_value.where.return_value \
            .select.return_value.limit.return_value.to_list.return_value = rows
        with patch("alaya.index.store.get_store", return_value=store):
            pairs = _near_duplicates(vault, {"a.md", "b.md", "c.md"}, 0.92)
        assert [(a, b) for a, b, _ in pairs] == [("a.md", "b.md")]


class TestRegistration:
    @pytest.mark.asyncio
    async def test_tools_registered(self, vault: Path, backend) -> None:
        test_mcp = FastMCP(name="alaya-test")
        memory._register(test_mcp, vault, backend=backend)
        names = {t.name for t in await test_mcp.list_tools()}
        assert names == {
            "memory_recall",
            "memory_checkpoint",
            "memory_resume",
            "memory_supersede",
            "memory_stale",
        }

    @pytest.mark.asyncio
    async def test_invalid_argument_returns_error_string(self, vault: Path, backend) -> None:
        test_mcp = FastMCP(name="alaya-test")
        memory._register(test_mcp, vault, backend=backend)
        tool = {t.name: t for t in await test_mcp.list_tools()}["memory_checkpoint"]
        out = tool.fn(session_id="../nope", agent="a", summary_md="s")
        assert out.startswith("ERROR [")


class TestRelevanceMargin:
    def test_logit_margin_keeps_hits_within_margin(self, vault: Path) -> None:
        hits = [
            {"path": "a.md", "title": "A", "score": 0.95, "_logit": 3.0, "text": "alpha"},
            {"path": "b.md", "title": "B", "score": 0.80, "_logit": 1.4, "text": "beta"},
            {"path": "c.md", "title": "C", "score": 0.20, "_logit": -1.4, "text": "gamma"},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=hits) as mock_search:
            out = memory.memory_recall("test", vault, rerank=True, relevance_margin=2.0)

        assert mock_search.call_args.kwargs["rerank"] is True
        assert "a.md" in out and "b.md" in out
        assert "c.md" not in out

    def test_fast_score_ratio_margin_trims_without_rerank(self, vault: Path) -> None:
        hits = [
            {"path": "a.md", "title": "A", "score": 0.80, "text": "alpha"},
            {"path": "b.md", "title": "B", "score": 0.70, "text": "beta"},
            {"path": "c.md", "title": "C", "score": 0.50, "text": "gamma"},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=hits) as mock_search:
            out = memory.memory_recall("test", vault, relevance_margin=0.20)

        # margin < 1.0 stays on fast zero-reranker path; floor = 0.80 * 0.80 = 0.64
        assert mock_search.call_args.kwargs["rerank"] is False
        assert "a.md" in out and "b.md" in out
        assert "c.md" not in out

    def test_margin_ge_one_auto_enables_rerank_when_available(self, vault: Path) -> None:
        hits = [
            {"path": "a.md", "title": "A", "score": 0.90, "_logit": 2.2, "text": "alpha"},
            {"path": "b.md", "title": "B", "score": 0.10, "_logit": -2.2, "text": "beta"},
        ]
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.index.reranker.can_rerank", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=hits) as mock_search:
            out = memory.memory_recall("test", vault, relevance_margin=2.0)

        assert mock_search.call_args.kwargs["rerank"] is True
        assert "a.md" in out and "b.md" not in out

    def test_non_positive_margin_raises(self, vault: Path) -> None:
        with pytest.raises(ValueError, match="relevance_margin"):
            memory.memory_recall("test", vault, relevance_margin=0.0)
        with pytest.raises(ValueError, match="relevance_margin"):
            memory.get_memory_context("test", vault, relevance_margin=-1.0)


class TestMinScore:
    # Logits 2.2 / -1.0 / -4.6 are probabilities ~0.90 / ~0.27 / ~0.01.
    HITS = [
        {"path": "a.md", "title": "A", "score": 0.90, "_logit": 2.2, "text": "alpha"},
        {"path": "b.md", "title": "B", "score": 0.27, "_logit": -1.0, "text": "beta"},
        {"path": "c.md", "title": "C", "score": 0.01, "_logit": -4.6, "text": "gamma"},
    ]

    def _recall(self, vault: Path, hits: list[dict], **kw) -> tuple[str, dict]:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.index.reranker.can_rerank", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=hits) as mock_search:
            out = memory.memory_recall("test", vault, **kw)
        return out, mock_search.call_args.kwargs

    def test_partial_keeps_hits_at_or_above_floor_and_forces_rerank(self, vault: Path) -> None:
        out, kw = self._recall(vault, self.HITS, min_score=0.2)
        assert kw["rerank"] is True
        assert "a.md" in out and "b.md" in out
        assert "c.md" not in out

    def test_all_filtered_returns_nothing(self, vault: Path) -> None:
        out, _ = self._recall(vault, self.HITS, min_score=0.95)
        assert "No vault context found" in out
        assert "sources: 0" in out
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.index.reranker.can_rerank", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=self.HITS):
            assert memory.get_memory_context("test", vault, k=None, min_score=0.95) == []

    def test_floor_uses_raw_logit_not_rounded_score(self, vault: Path) -> None:
        # Both round to score 0.001; only the logit tells them apart.
        hits = [
            {"path": "a.md", "title": "A", "score": 0.001, "_logit": -6.5, "text": "alpha"},
            {"path": "b.md", "title": "B", "score": 0.001, "_logit": -7.2, "text": "beta"},
        ]
        out, _ = self._recall(vault, hits, min_score=0.001)
        assert "a.md" in out and "b.md" not in out

    def test_hits_without_logit_are_kept(self, vault: Path) -> None:
        # The reranker's exception fallback returns un-reranked hits; don't drop them all.
        hits = [{"path": "a.md", "title": "A", "score": 0.016, "text": "alpha"}]
        out, _ = self._recall(vault, hits, min_score=0.5)
        assert "a.md" in out

    def test_default_is_off(self, vault: Path) -> None:
        out, kw = self._recall(vault, self.HITS)
        assert kw["rerank"] is False
        assert "c.md" in out

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 2.0, float("nan")])
    def test_out_of_range_raises(self, vault: Path, bad: float) -> None:
        with pytest.raises(ValueError, match="min_score"):
            memory.memory_recall("test", vault, min_score=bad)
        with pytest.raises(ValueError, match="min_score"):
            memory.get_memory_context("test", vault, min_score=bad)

    def test_without_reranker_raises(self, vault: Path) -> None:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.index.reranker.can_rerank", return_value=False), \
             pytest.raises(ValueError, match="reranker"):
            memory.memory_recall("test", vault, min_score=0.1)

    @pytest.mark.asyncio
    async def test_mcp_tool_returns_error_for_invalid_value(self, vault: Path, backend) -> None:
        test_mcp = FastMCP(name="alaya-test")
        memory._register(test_mcp, vault, backend=backend)
        tool = {t.name: t for t in await test_mcp.list_tools()}["memory_recall"]
        assert tool.fn(query="q", min_score=1.5).startswith("ERROR [")


class TestPreferNewer:
    """#346: between close hits about the same named entity, the newer note goes first."""

    QUERY = "What is Bastian Blackwood's current mailing address?"

    def _hits(self, vault: Path, *specs: tuple[str, str, str, float], filler: bool = True) -> list[dict]:
        hits = []
        for rel, front, body, score in specs:
            (vault / rel).parent.mkdir(parents=True, exist_ok=True)
            (vault / rel).write_text(f"---\n{front}\n---\n{body}\n" if front else f"{body}\n")
            hits.append({"path": rel, "title": rel, "score": score, "text": body})
        # the entity must be in at most half the hits
        return hits + [{"path": f"f{i}.md", "title": "F", "score": 0.1, "text": "unrelated"}
                       for i in range(len(hits) if filler else 0)]

    def _search(self, hits: list[dict]):
        return patch("alaya.tools.search._hybrid_search_available", return_value=True), \
            patch("alaya.tools.search._run_corrective_search", return_value=hits)

    def _order(self, vault: Path, hits: list[dict], query: str = QUERY) -> list[str]:
        available, search = self._search(hits)
        with available, search:
            return [r["path"] for r in get_memory_context(query, vault, k=None)]

    def test_newer_near_duplicate_goes_first(self, vault: Path) -> None:
        hits = self._hits(
            vault,
            ("log/old.md", "title: Meeting: Q3 plan\ndate: 2025-06-26", "Bastian Blackwood's address is 1 Copper Lane.", 1.0),
            ("log/new.md", "date: 2026-01-15", "Bastian Blackwood moved; post goes to 9 Linden Road.", 0.7),
        )
        assert self._order(vault, hits)[:2] == ["log/new.md", "log/old.md"]
        available, search = self._search(hits)
        with available, search:
            out = memory_recall(self.QUERY, vault, budget_tokens=2000)
        assert out.index("9 Linden Road") < out.index("1 Copper Lane")

    def test_dates_from_updated_and_daily_filename(self, vault: Path) -> None:
        hits = self._hits(
            vault,
            ("agents/s1/checkpoint.md", "updated: 2025-03-01T10:00:00+00:00", "Bastian Blackwood lives on Copper Lane.", 0.9),
            ("daily/2026-02-01.md", "", "Bastian Blackwood now lives on Linden Road.", 0.8),
        )
        assert self._order(vault, hits)[:2] == ["daily/2026-02-01.md", "agents/s1/checkpoint.md"]

    def test_fact_card_dated_by_valid_from_not_consolidation_time(self, vault: Path) -> None:
        # a dream card restating the old value is written today; its fact dates from valid_from
        hits = self._hits(
            vault,
            ("memory/facts/address.md", "memory_kind: fact\nvalid_from: 2025-06-26\nupdated: 2026-12-10T09:00:00+00:00",
             "Bastian Blackwood's address is 1 Copper Lane.", 1.0),
            ("log/new.md", "date: 2026-01-15", "Bastian Blackwood moved; post goes to 9 Linden Road.", 0.8),
        )
        assert self._order(vault, hits)[:2] == ["log/new.md", "memory/facts/address.md"]

    def test_other_hits_keep_their_slots(self, vault: Path) -> None:
        hits = self._hits(
            vault,
            ("log/old.md", "date: 2025-01-01", "Bastian Blackwood's address is 1 Copper Lane.", 1.0),
            ("log/other.md", "date: 2026-06-01", "Desmond Castellanos's address is 3 Harbor Street.", 0.9),
            ("log/new.md", "date: 2026-01-15", "Bastian Blackwood moved to 9 Linden Road.", 0.8),
            ("log/far.md", "date: 2026-12-01", "Bastian Blackwood was mentioned in passing.", 0.3),
        )
        assert self._order(vault, hits)[:4] == ["log/new.md", "log/other.md", "log/old.md", "log/far.md"]

    def test_notes_without_dates_keep_their_order(self, vault: Path) -> None:
        hits = self._hits(
            vault,
            ("ideas/one.md", "title: One", "Bastian Blackwood's address is 1 Copper Lane.", 1.0),
            ("ideas/two.md", "title: Two", "Bastian Blackwood moved to 9 Linden Road.", 0.9),
        )
        assert self._order(vault, hits)[:2] == ["ideas/one.md", "ideas/two.md"]

    def test_no_op_without_names_or_when_the_entity_is_everywhere(self, vault: Path) -> None:
        specs = [("log/old.md", "date: 2025-01-01", "Bastian Blackwood: hello", 1.0),
                 ("log/new.md", "date: 2026-01-01", "Bastian Blackwood: bye", 0.9)]
        # a chat's speaker is in every hit, so naming them says nothing about sameness
        assert self._order(vault, self._hits(vault, *specs, filler=False)) == ["log/old.md", "log/new.md"]
        assert self._order(vault, self._hits(vault, *specs), "where does he live now?")[:2] == ["log/old.md", "log/new.md"]
        # past-tense questions want the older note as often as the newer one
        past = "Where did Bastian Blackwood live before he moved?"
        assert self._order(vault, self._hits(vault, *specs), past)[:2] == ["log/old.md", "log/new.md"]


class TestMultiHopGate:
    """#364: graph_expand=None runs PPR expansion only for queries that reach the answer through a link."""

    HITS = [{"path": "people/priya.md", "title": "Priya", "score": 1.0, "text": "Priya directs [[Horizon]]."}]

    @pytest.mark.parametrize("query", [
        "What storage engine backs the system directed by Priya Nair?",
        "Which cluster runs the service that incident INC-1 hit?",
        "What is the badge number of the person who owns the service?",
        "What is the budget code of the project reviewed in meeting MTG-60001?",
    ])
    def test_multi_hop_queries_expand(self, vault: Path, query: str) -> None:
        assert self._expanded(vault, query, None)

    @pytest.mark.parametrize("query", [
        "Which cluster does checkout-api run on?",
        "What is the badge number of Priya Nair?",
        "Which database handles event aggregation for Kenji Sato's team?",
        "How many weddings did I attend this year?",
    ])
    def test_direct_queries_do_not(self, vault: Path, query: str) -> None:
        assert not self._expanded(vault, query, None)

    def test_explicit_flag_wins(self, vault: Path) -> None:
        assert self._expanded(vault, "Which cluster does checkout-api run on?", True)
        assert not self._expanded(vault, "Which cluster runs the service that incident INC-1 hit?", False)

    def _expanded(self, vault: Path, query: str, graph_expand: bool | None) -> bool:
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=list(self.HITS)), \
             patch("alaya.index.graph_rag.expand_with_bitemporal_graph", side_effect=lambda r, *a, **k: r) as ppr:
            memory_recall(query, vault, graph_expand=graph_expand)
        return ppr.called

    def test_get_memory_context_stays_graph_off(self, vault: Path) -> None:
        # dream candidates pass a note body as the query; prose must not switch the graph on
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=list(self.HITS)), \
             patch("alaya.index.graph_rag.expand_with_bitemporal_graph", side_effect=lambda r, *a, **k: r) as ppr:
            get_memory_context("Which cluster runs the service that incident INC-1 hit?", vault, k=None)
        assert not ppr.called


class TestRecallHeaderDate:
    """#366: each note's header carries its date when it has one."""

    @staticmethod
    def _out(vault: Path, backend, files: dict[str, str]) -> str:
        fake = []
        for i, (rel, content) in enumerate(files.items()):
            (vault / rel).parent.mkdir(parents=True, exist_ok=True)
            (vault / rel).write_text(content)
            fake.append({"path": rel, "title": Path(rel).stem, "score": 0.9 - i / 10, "text": "body"})
        return _recall(vault, backend, fake)

    def test_zk_date_field(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {"ideas/zk.md": "---\ntitle: zk\ndate: 2023-05-20\n---\n\nbody\n"})
        assert "### [[zk]] — 2023-05-20 — `ideas/zk.md` (score 0.900)" in out

    def test_obsidian_flow_tags_and_updated(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {
            "ideas/ob.md": "---\ntags: [a, b]\nupdated: 2024-01-02T10:00:00Z\n---\n\nSee [[T#H|x]]\n"})
        assert "### [[ob]] — 2024-01-02 — `ideas/ob.md`" in out

    def test_undated_note_has_plain_header(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {"ideas/plain.md": "---\ntitle: plain\n---\n\nbody\n"})
        assert "### [[plain]] — `ideas/plain.md` (score 0.900)" in out

    def test_malformed_frontmatter_still_dated(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {
            "ideas/m.md": "---\ntitle: Meeting: Q3 plan\ndate: 2022-03-04\n---\n\nbody\n"})
        assert "— 2022-03-04 — `ideas/m.md`" in out

    def test_no_frontmatter_midbody_rule(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {"ideas/hr.md": "intro\n\n---\n\ndate: 2020-01-01\n"})
        assert "### [[hr]] — `ideas/hr.md`" in out

    def test_valid_from_beats_updated(self, vault: Path, backend) -> None:
        out = self._out(vault, backend, {
            "ideas/fact.md": "---\nvalid_from: 2021-06-01\nupdated: 2026-01-01\n---\n\nbody\n"})
        assert "— 2021-06-01 — `ideas/fact.md`" in out and "2026-01-01" not in out

    def test_budget_not_exceeded_with_dates(self, vault: Path, backend) -> None:
        fake = []
        for i in range(8):
            rel = f"ideas/n{i}.md"
            (vault / rel).write_text(f"---\ndate: 2023-05-{i + 10}\n---\n\nbody\n")
            fake.append({"path": rel, "title": f"n{i}", "score": 0.9, "text": "word " * 200})
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake):
            out = memory_recall("q", vault, budget_tokens=400, backend=backend)
        assert tokens.count_tokens(out) <= 400


class TestRecallExcerpt:
    """#377: a returned note's share is filled with its query-matching turns from the whole note."""

    FILLER = "Filler turn about the weather and travel plans. "

    @classmethod
    def _chat(cls, n: int = 24, *, evidence_at: int = 1, speaker: str = "user", other: str = "assistant") -> str:
        turns = []
        for i in range(n):
            text = "I baked a sourdough loaf on Tuesday." if i == evidence_at else f"Turn {i}. " + cls.FILLER * 6
            turns.append(f"**{speaker if i % 2 else other}:** {text}")
        return "---\ntitle: Session s1\ndate: 2023-05-20\n---\n\n# Session s1\n\n" + "\n\n".join(turns) + "\n"

    @classmethod
    def _chunks(cls, speaker: str = "user", other: str = "assistant") -> list[str]:
        """Two retrieved chunks from the middle of ``_chat()``, best first."""
        return [f"**{other}:** Turn 10. " + cls.FILLER * 6, f"**{speaker}:** Turn 13. " + cls.FILLER * 6]

    @staticmethod
    def _recall(vault: Path, backend, files: dict[str, str], chunk: str | list[str], query: str,
                budget: int = 600) -> str:
        """Each note is retrieved as *chunk* (or several chunks, best first)."""
        fake = []
        for i, (rel, content) in enumerate(files.items()):
            if content:
                (vault / rel).parent.mkdir(parents=True, exist_ok=True)
                (vault / rel).write_text(content)
            for j, text in enumerate([chunk] if isinstance(chunk, str) else chunk):
                fake.append({"path": rel, "title": Path(rel).stem, "score": 0.9 - i / 100 - j / 1000,
                             "chunk_index": j + 1, "text": text})
        with patch("alaya.tools.search._hybrid_search_available", return_value=True), \
             patch("alaya.tools.search._run_corrective_search", return_value=fake):
            return memory_recall(query, vault, budget_tokens=budget, backend=backend)

    def test_pulls_evidence_from_unretrieved_part_of_note(self, vault: Path, backend) -> None:
        out = self._recall(vault, backend, {"sessions/s1.md": self._chat()}, self._chunks(),
                           "When did I bake sourdough?")
        assert "**user:** I baked a sourdough loaf on Tuesday." in out
        assert self._chunks()[0].strip() in out  # the best retrieved chunk stays
        assert 'get_note("sessions/s1.md")' in out
        assert "title: Session s1" not in out  # frontmatter never leaks into the excerpt
        assert tokens.count_tokens(out) <= 600

    def test_off_switch_keeps_chunks(self, vault: Path, backend) -> None:
        with patch.object(memory, "_EXCERPT_NOTES", False):
            out = self._recall(vault, backend, {"sessions/s1.md": self._chat()}, self._chunks(),
                               "When did I bake sourdough?")
        assert "sourdough loaf" not in out

    def test_locomo_speaker_names(self, vault: Path, backend) -> None:
        note = self._chat(speaker="Caroline", other="Melanie")
        out = self._recall(vault, backend, {"sessions/s2.md": note}, self._chunks("Caroline", "Melanie"),
                           "When did Caroline bake sourdough?")
        assert "**Caroline:** I baked a sourdough loaf on Tuesday." in out

    def test_malformed_frontmatter(self, vault: Path, backend) -> None:
        note = self._chat().replace("title: Session s1", "title: Meeting: Q3 plan")
        out = self._recall(vault, backend, {"ideas/m.md": note}, self._chunks(), "sourdough bake")
        assert "I baked a sourdough loaf on Tuesday." in out
        assert "title: Meeting" not in out

    def test_no_frontmatter_midbody_rule_paragraphs(self, vault: Path, backend) -> None:
        paras = [f"Paragraph {i} on gardening and compost and soil. " * 5 for i in range(12)]
        paras[10] = "The kiln firing schedule is every second Thursday."
        note = "\n\n".join(paras[:6]) + "\n\n---\n\n" + "\n\n".join(paras[6:]) + "\n"
        out = self._recall(vault, backend, {"ideas/hr.md": note}, [paras[2], paras[3]], "kiln firing schedule")
        assert paras[2].strip() in out  # the best retrieved chunk stays
        assert "The kiln firing schedule is every second Thursday." in out
        assert tokens.count_tokens(out) <= 600

    def test_obsidian_note(self, vault: Path, backend) -> None:
        paras = [f"See [[Target#Heading|alias {i}]] for budget and staffing notes. " * 5 for i in range(12)]
        paras[7] = "Decision: migrate [[folder/Target#Sec|the cluster]] to Postgres in March."
        note = "---\ntags: [infra, db]\n---\n\n" + "\n\n".join(paras) + "\n"
        out = self._recall(vault, backend, {"ideas/ob.md": note}, [paras[1], paras[2]],
                           "postgres migration decision")
        assert "Decision: migrate [[folder/Target#Sec|the cluster]] to Postgres in March." in out

    def test_short_note_keeps_chunk(self, vault: Path, backend) -> None:
        out = self._recall(vault, backend, {"ideas/s.md": "---\ntitle: s\n---\n\nA sourdough note.\n\nMore.\n"},
                           "A sourdough note.\n\nMore.", "sourdough")
        assert "A sourdough note." in out and "truncated" not in out

    def test_truncated_single_chunk_keeps_chunk(self, vault: Path, backend) -> None:
        """Graph-eval case: a note cut short by the budget keeps its chunk's opening, not just its heading."""
        body = "# ADR 403\n\nSelected NATS JetStream leaf nodes for messaging. " + self.FILLER * 40
        out = self._recall(vault, backend, {"decisions/adr-403.md": f"---\ntitle: ADR 403\n---\n\n{body}\n"},
                           body, "What messaging layer?", budget=120)
        assert "Selected NATS JetStream" in out
        assert tokens.count_tokens(out) <= 120

    @pytest.mark.parametrize("rel", ["../outside.md", ".git/config", "ideas/missing.md"])
    def test_unreadable_or_hostile_path_keeps_chunk(self, vault: Path, backend, rel: str) -> None:
        out = self._recall(vault, backend, {rel: ""}, "chunk about sourdough", "sourdough")
        assert "chunk about sourdough" in out

    def test_huge_single_line_note(self, vault: Path, backend) -> None:
        out = self._recall(vault, backend, {"ideas/huge.md": "sourdough " * 50_000}, "sourdough " * 400,
                           "sourdough", budget=300)
        assert "sourdough" in out
        assert tokens.count_tokens(out) <= 300

    @pytest.mark.parametrize("budget", [120, 300, 700, 1500, 4000])
    def test_budget_never_exceeded(self, vault: Path, backend, budget: int) -> None:
        query = "When did I bake sourdough on Tuesday, asked with a long padded question? " * 3
        files = {f"sessions/n{i}.md": self._chat(30, evidence_at=i + 1) for i in range(8)}
        out = self._recall(vault, backend, files, "**user:** " + self.FILLER * 80, query, budget=budget)
        assert tokens.count_tokens(out) <= budget
