"""Search and recall properties. Never exact ranks or scores: the port changes the BM25 engine,
the embedder precision and the pipeline. Parity tests poll, because the Python server indexes
tool writes on a worker thread (read-your-writes is a port_only test)."""
import re

import pytest

from tests.conformance.conftest import confirmed, eventually, is_error

pytestmark = pytest.mark.parity

K = 5
# Per fixture: (query, note it should surface). Paraphrased, not copied, so dense retrieval counts.
RELEVANCE = {
    "obsidian": [
        ("Helm charts for Kubernetes deployments", "Projects/kubernetes-notes.md"),
        ("capturing thoughts by speaking", "Ideas/voice-capture.md"),
        ("person who works on machine learning pipelines", "People/alice-johnson.md"),
        ("personal knowledge vault built on FastMCP", "Projects/second-brain.md"),
    ],
    "zk": [
        ("never trust always verify networking", "resources/zero-trust-research.md"),
        ("passing the CKAD certification exam", "learning/ckad-study.md"),
        ("voice to inbox transcription idea", "ideas/voice-capture.md"),
        ("platform engineer one on ones", "people/alex.md"),
    ],
}


def paths(out: str) -> list[str]:
    """Note paths in a search or recall response, in order of appearance."""
    return list(dict.fromkeys(re.findall(r"`([^`\n]+\.md)`", out)))


def search(srv, query: str, **kw) -> list[str]:
    out = srv.call("search_notes", query=query, limit=K, **kw)
    assert not is_error(out), out
    return paths(out)[:K]


def recall(srv, query: str) -> list[str]:
    out = srv.call("memory_recall", query=query)
    assert not is_error(out), out
    return paths(out)


def create(srv, title: str, body: str) -> str:
    out = srv.call("create_note", title=title, directory="conf/search", tags=[], body=body)
    assert not is_error(out), out
    return re.search(r"conf/search/[\w.-]+\.md", out).group(0)


@pytest.fixture(scope="module", autouse=True)
def indexed(srv):
    """Index the vault first: without an index the Python server answers recall differently."""
    assert not is_error(out := confirmed(srv, "reindex_vault")), out
    return srv


def test_relevant_fixture_note_in_top_k(indexed):
    cases = RELEVANCE[indexed.kind]
    found = [rel for q, rel in cases if eventually(lambda q=q, rel=rel: rel in search(indexed, q), timeout=30)]
    # Tolerance: one miss allowed, so an engine change can move a borderline paraphrase.
    assert len(found) >= len(cases) - 1, f"found {found} of {[r for _, r in cases]}"


def test_unique_marker_is_found_by_search_and_recall(srv):
    rel = create(srv, f"marker note {srv.kind}", "The zqkeywordmarker token lives only in this note.")
    assert eventually(lambda: rel in search(srv, "zqkeywordmarker")), "new note never became searchable"
    assert eventually(lambda: rel in recall(srv, "zqkeywordmarker"))


def test_appended_marker_becomes_searchable(srv):
    rel = create(srv, f"append target {srv.kind}", "Original text only.")
    assert not is_error(srv.call("append_to_note", path=rel, text="Now it mentions zqappendmarker too."))
    assert eventually(lambda: rel in search(srv, "zqappendmarker"))


def test_no_hit_from_a_deleted_note(srv):
    rel = create(srv, f"doomed note {srv.kind}", "The zqdoomedmarker token lives only here.")
    assert eventually(lambda: rel in search(srv, "zqdoomedmarker"))
    assert not is_error(out := confirmed(srv, "delete_note", path=rel)), out
    assert eventually(lambda: rel not in search(srv, "zqdoomedmarker")), "deleted note still returned by search"
    assert eventually(lambda: rel not in recall(srv, "zqdoomedmarker")), "deleted note still returned by recall"


@pytest.mark.parametrize("directory", [
    "conf",
    "conf/search",
])
def test_directory_filter_scopes_results(srv, directory):
    rel = create(srv, f"scoped note {directory} {srv.kind}", "zqscopedmarker inside conf/search.")
    assert eventually(lambda: rel in search(srv, "zqscopedmarker"))
    hits = search(srv, "zqscopedmarker", directory=directory)
    assert rel in hits and all(h.startswith(directory + "/") for h in hits), hits


def test_unrelated_query_does_not_error(srv):
    assert isinstance(search(srv, "qqq zzz nonexistent gibberish"), list)
    assert isinstance(recall(srv, "qqq zzz nonexistent gibberish"), list)


def test_edits_made_outside_the_server_reach_the_index(srv):
    """A note created, changed and deleted by an editor (not a tool) is picked up by the server."""
    rel = f"conf/search/external-{srv.kind}.md"
    note = srv.vault / rel
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text("---\ntitle: External edit\n---\nWritten by hand with zqexternalone.\n")
    assert eventually(lambda: rel in search(srv, "zqexternalone")), "new file never indexed"
    note.write_text("---\ntitle: External edit\n---\nRewritten by hand with zqexternaltwo.\n")
    assert eventually(lambda: rel in search(srv, "zqexternaltwo")), "edit never indexed"
    note.unlink()
    assert eventually(lambda: rel not in search(srv, "zqexternaltwo")), "deleted file still returned by search"
