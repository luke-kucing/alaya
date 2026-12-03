"""Unit tests for sleep-time consolidation / vault dreaming tools."""
import json
from pathlib import Path
from unittest.mock import MagicMock

from alaya.index.graph_store import get_graph_store, reset_graph_store
from alaya.tools.consolidate import (
    memory_commit_consolidation,
    memory_consolidation_queue,
    memory_dream,
)


def _write(vault: Path, rel: str, content: str) -> Path:
    p = vault / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


class TestConsolidationWorkflow:
    def teardown_method(self) -> None:
        reset_graph_store()

    def test_queue_and_commit_writes_facts_preferences_relations_and_stamps(self, tmp_path: Path) -> None:
        v = tmp_path / "clean_vault"
        v.mkdir()
        _write(v, "daily/2026-11-20.md", "---\ntitle: Nov 20\ndate: 2026-11-20\n---\nI prefer pour-over coffee and moved to Austin.\n")
        _write(v, "notes/old-city.md", "---\ntitle: Old City\n---\nI live in Seattle.\n")
        _write(v, "notes/new-city.md", "---\ntitle: New City\n---\nI moved to Austin in 2026.\n")

        queue = json.loads(memory_consolidation_queue(v, limit=10))
        assert queue["pending_count"] == 3
        assert any(n["path"] == "daily/2026-11-20.md" for n in queue["notes"])

        committed = json.loads(memory_commit_consolidation(
            v,
            source_paths=["daily/2026-11-20.md", "notes/old-city.md", "notes/new-city.md"],
            facts=[{
                "title": "Current Residence",
                "statement": "User moved to Austin in 2026.",
                "sources": ["daily/2026-11-20.md", "notes/new-city.md"],
                "valid_from": "2026-11-20",
            }],
            preferences=[{
                "title": "Coffee Preference",
                "statement": "User prefers pour-over coffee.",
                "sources": ["daily/2026-11-20.md"],
            }],
            relations=[{
                "src": "User", "relation": "lives_in", "dst": "Austin",
                "source_path": "daily/2026-11-20.md", "valid_from": "2026-11-20",
            }],
            supersessions=[{
                "old": "notes/old-city.md",
                "new": "notes/new-city.md",
                "reason": "Relocated to Austin",
            }],
        ))

        assert committed["facts_written"] == ["memory/facts/current-residence.md"]
        assert committed["preferences_written"] == ["memory/preferences/coffee-preference.md"]
        assert committed["relations_added"] == 1
        assert len(committed["supersessions_applied"]) == 1
        assert len(committed["sources_stamped"]) == 3

        # Provenance Markdown files exist and cite source notes
        fact_md = (v / "memory/facts/current-residence.md").read_text()
        assert "memory_kind: fact" in fact_md
        assert "[[2026-11-20]]" in fact_md

        pref_md = (v / "memory/preferences/coffee-preference.md").read_text()
        assert "memory_kind: preference" in pref_md
        assert "pour-over coffee" in pref_md

        # Graph store recorded the relation
        neighbors = get_graph_store(v).neighbors("User", hops=1)
        assert any(e["relation"] == "lives_in" and e["dst_label"] == "Austin" for e in neighbors)

        # Already-consolidated notes are no longer queued
        after = json.loads(memory_consolidation_queue(v, limit=10))
        assert after["pending_count"] == 0

    def test_memory_dream_unconfigured_explains_setup(self, tmp_path: Path, monkeypatch) -> None:
        v = tmp_path / "clean_vault"
        v.mkdir()
        monkeypatch.delenv("ALAYA_LLM_URL", raising=False)
        res = json.loads(memory_dream(v))
        assert res["status"] == "unconfigured"
        assert "ALAYA_LLM_URL" in res["message"]

    def test_memory_dream_with_local_llm_dry_run_and_commit(self, tmp_path: Path) -> None:
        v = tmp_path / "clean_vault"
        v.mkdir()
        _write(v, "daily/2026-11-28.md", "---\ntitle: Nov 28\n---\nAllergic to shellfish; loves ramen.\n")

        fake_llm = MagicMock()
        fake_llm.model = "inkling-2-mini"
        fake_llm.max_context_tokens = 500_000
        fake_llm.complete.return_value = """```json
        {
          "facts": [],
          "preferences": [
            {"title": "Food Allergies", "statement": "Allergic to shellfish; loves ramen.", "sources": ["daily/2026-11-28.md"]}
          ],
          "relations": [
            {"src": "User", "relation": "allergic_to", "dst": "Shellfish", "source_path": "daily/2026-11-28.md"}
          ],
          "supersessions": []
        }
        ```"""

        dry = json.loads(memory_dream(v, dry_run=True, llm=fake_llm))
        assert dry["status"] == "dry_run"
        assert dry["model"] == "inkling-2-mini"
        assert not (v / "memory/preferences/food-allergies.md").exists()

        real = json.loads(memory_dream(v, dry_run=False, llm=fake_llm))
        assert real["status"] == "completed"
        assert real["preferences_written"] == ["memory/preferences/food-allergies.md"]
        assert (v / "memory/preferences/food-allergies.md").exists()


    def test_memory_dream_cannot_supersede_notes_outside_its_batch(self, tmp_path: Path) -> None:
        # #270: an injected page must not make the dream step hide arbitrary notes from recall
        v = tmp_path / "v"
        v.mkdir()
        _write(v, "daily/2026-11-28.md", "---\ntitle: Nov 28\n---\nMoved to Austin.\n")
        _write(v, "projects/plan.md", "---\ntitle: Plan\nconsolidated_at: 2099-01-01T00:00:00+00:00\n---\nKeep me.\n")
        _write(v, "memory/facts/residence.md", "---\ntitle: Residence\n---\nLives in Seattle.\n")

        fake_llm = MagicMock()
        fake_llm.model = "m"
        fake_llm.max_context_tokens = 500_000
        fake_llm.complete.return_value = json.dumps({
            "facts": [], "preferences": [], "relations": [],
            "supersessions": [
                {"old": "projects/plan.md", "new": "daily/2026-11-28.md"},
                {"old": "memory/facts/residence.md", "new": "daily/2026-11-28.md"},
            ],
        })
        out = json.loads(memory_dream(v, dry_run=False, llm=fake_llm))

        assert "superseded_by" not in (v / "projects/plan.md").read_text()
        assert [s["old"] for s in out["supersessions_skipped"]] == ["projects/plan.md"]
        assert [s["old"] for s in out["supersessions_applied"]] == ["memory/facts/residence.md"]


class TestMemoryCardCollision:
    def teardown_method(self) -> None:
        reset_graph_store()

    def _commit(self, v: Path, statement: str) -> None:
        memory_commit_consolidation(
            v, facts=[{"title": "Residence", "statement": statement, "sources": ["notes/a.md"]}]
        )

    def test_same_title_different_statements_keep_both(self, tmp_path: Path) -> None:
        self._commit(tmp_path, "User lives in Seattle.")
        self._commit(tmp_path, "User lives in Austin.")
        cards = list((tmp_path / "memory/facts").glob("*.md"))
        assert len(cards) == 2
        texts = " ".join(c.read_text() for c in cards)
        assert "Seattle" in texts and "Austin" in texts

    def test_same_statement_twice_one_file(self, tmp_path: Path) -> None:
        self._commit(tmp_path, "User lives in Seattle.")
        self._commit(tmp_path, "User lives in Seattle.")
        assert len(list((tmp_path / "memory/facts").glob("*.md"))) == 1

    def test_recommit_of_second_statement_reuses_hashed_file(self, tmp_path: Path) -> None:
        self._commit(tmp_path, "User lives in Seattle.")
        self._commit(tmp_path, "User lives in Austin.")
        self._commit(tmp_path, "User lives in Austin.")
        assert len(list((tmp_path / "memory/facts").glob("*.md"))) == 2
