"""memory_recall options (#420), as properties: never exact ranks or scores. Each test writes notes
carrying a unique marker straight to the vault, waits for them to be indexed, then compares recall
with and without the option."""
import re

import pytest

from tests.conformance.conftest import eventually, is_error
from tests.conformance.test_search import indexed, paths  # noqa: F401  (indexed: module autouse fixture)

pytestmark = pytest.mark.parity


def note(srv, name: str, marker: str, front: str = "", body: str = "") -> str:
    """Write conf/recall/<name>-<kind>.md; the text is about `marker` only."""
    rel = f"conf/recall/{name}-{srv.kind}.md"
    f = srv.vault / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f"---\ntitle: {name} {srv.kind}\n{front}---\n{body or f'The {marker} token is discussed here.'}\n")
    return rel


def recall_out(srv, query: str, **kw) -> str:
    out = srv.call("memory_recall", query=query, **kw)
    assert not is_error(out), out
    return out


def recall(srv, query: str, **kw) -> list[str]:
    return paths(recall_out(srv, query, **kw))


def test_max_chapter_hides_later_chapters(srv):
    m = "zqchaptermarker"
    early = note(srv, "chap-early", m, "revealed_at_chapter: 2\n")
    late = note(srv, "chap-late", m, "revealed_at_chapter: 5\n")
    assert eventually(lambda: {early, late} <= set(recall(srv, m))), "notes never indexed"
    capped = recall(srv, m, max_chapter=3)
    assert early in capped and late not in capped, capped
    assert late in recall(srv, m, max_chapter=5)


def test_min_score_abstains_when_nothing_is_relevant(srv):
    rel = note(srv, "minscore", "zqminscoremarker")
    assert eventually(lambda: rel in recall(srv, "zqminscoremarker"))
    assert recall(srv, "qqq zzz nonexistent gibberish", min_score=0.99) == []
    assert is_error(srv.call("memory_recall", query="zqminscoremarker", min_score=1.5))


def test_relevance_margin_only_trims(srv):
    rel = note(srv, "margin", "zqmarginmarker")
    assert eventually(lambda: rel in recall(srv, "zqmarginmarker"))
    # Weakest honest property: trimming depends on scores, so only "accepted, and a subset".
    assert set(recall(srv, "zqmarginmarker", relevance_margin=0.2)) <= set(recall(srv, "zqmarginmarker"))
    assert is_error(srv.call("memory_recall", query="zqmarginmarker", relevance_margin=-1))


def test_include_superseded_newer_fact_wins(srv):
    m = "zqsupersedemarker"
    old = note(srv, "fact-old", m, body=f"The {m} answer is red.")
    new = note(srv, "fact-new", m, body=f"The {m} answer is blue.")
    assert eventually(lambda: {old, new} <= set(recall(srv, m)))
    assert not is_error(out := srv.call("memory_supersede", old=old, new=new, reason="conformance")), out
    assert eventually(lambda: old not in recall(srv, m)), "superseded note still returned by default"
    assert new in recall(srv, m)
    assert eventually(lambda: old in recall(srv, m, include_superseded=True))


def test_include_expired(srv):
    m = "zqexpiredmarker"
    rel = note(srv, "expired", m, "type: agent-memory\nupdated: 2020-01-01T00:00:00+00:00\nttl_days: 1\n")
    assert eventually(lambda: rel in recall(srv, m, include_expired=True)), "note never indexed"
    assert rel not in recall(srv, m)


def test_graph_expand_reaches_a_linked_note(srv):
    m = "zqgraphhubmarker"
    leaf = note(srv, "graph-leaf", "zqgraphleaf", body="Plain text with nothing in common with the hub.")
    hub = note(srv, "graph-hub", m, body=f"The {m} token. Related: [[graph-leaf-{srv.kind}]].")
    assert eventually(lambda: hub in recall(srv, m, graph_expand=False))
    assert leaf not in recall(srv, m, graph_expand=False)
    assert eventually(lambda: leaf in recall(srv, m, graph_expand=True)), "linked note never pulled in"


def test_scope_restricts_to_a_directory(srv):
    m = "zqscopemarker"
    inside = note(srv, "scope-in", m)
    outside = srv.vault / f"conf/recall-other/scope-out-{srv.kind}.md"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text(f"---\ntitle: scope out\n---\nThe {m} token is discussed here too.\n")
    out_rel = str(outside.relative_to(srv.vault))
    assert eventually(lambda: {inside, out_rel} <= set(recall(srv, m)))
    scoped = recall(srv, m, scope="conf/recall")
    assert inside in scoped and all(p.startswith("conf/recall/") for p in scoped), scoped


def test_include_types_filters_by_frontmatter_type(srv):
    m = "zqtypemarker"
    a = note(srv, "type-a", m, "type: zqtypea\n")
    b = note(srv, "type-b", m, "type: zqtypeb\n")
    assert eventually(lambda: {a, b} <= set(recall(srv, m)))
    got = recall(srv, m, include_types=["zqtypea"])
    assert a in got and b not in got, got


def test_since_drops_older_notes(srv):
    m = "zqsincemarker"
    old = note(srv, "since-old", m, "date: 2020-01-01\n")
    new = note(srv, "since-new", m, "date: 2030-01-01\n")
    assert eventually(lambda: {old, new} <= set(recall(srv, m)))
    got = recall(srv, m, since="2025-01-01")
    assert new in got and old not in got, got


def test_max_chunks_per_note_caps_text_per_note(srv):
    m = "zqchunkmarker"
    filler = " ".join(f"{m} filler words about the topic" for _ in range(40))
    body = "\n\n".join(f"## Part {i}\n\nzqpart{i} {filler}" for i in range(6))
    rel = note(srv, "chunks", m, body=body)
    assert eventually(lambda: rel in recall(srv, m))

    def parts(**kw):
        return set(re.findall(r"zqpart\d", recall_out(srv, m, budget_tokens=8000, **kw)))

    assert len(parts(max_chunks_per_note=1)) <= len(parts(max_chunks_per_note=6))
    assert len(parts(max_chunks_per_note=1)) < 6, "cap of one chunk still returned the whole note"
    assert is_error(srv.call("memory_recall", query=m, max_chunks_per_note=0))
