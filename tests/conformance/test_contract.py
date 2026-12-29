"""Tool surface and two-phase confirmation for every destructive tool."""
import pytest

from tests.conformance.conftest import confirm_token, confirmed, eventually, is_error

pytestmark = pytest.mark.parity

# tests/unit/test_server_registration.py EXPECTED plus vault_health, minus the tools of features
# the port drops (LLM-written chunk context). Kept literal: importing it would import alaya.
CORE_TOOLS = {
    "get_note", "list_notes", "get_backlinks", "get_links", "get_tags",
    "find_references", "vault_graph", "graph_query", "graph_add_relations", "vault_stats",
    "create_note", "append_to_note", "update_tags", "smart_capture",
    "capture_to_inbox", "get_inbox", "clear_inbox_item",
    "search_notes", "store_propositions", "store_summary",
    "memory_recall", "memory_checkpoint", "memory_resume", "memory_supersede", "memory_stale",
    "memory_consolidation_queue", "memory_commit_consolidation", "memory_dream",
    "get_todos", "append_todo", "complete_todo",
    "create_task", "ready_tasks", "claim_task", "renew_task", "release_task",
    "move_note", "rename_note", "delete_note", "replace_section", "extract_section",
    "ingest", "batch_ingest", "reindex_vault", "pull_external", "push_external",
    "vault_health",
}


def test_core_tools_registered(srv):
    missing = CORE_TOOLS - srv.tools()
    assert not missing, f"missing tools: {sorted(missing)}"


def _bytes(srv, rel):
    p = srv.vault / rel
    return p.read_bytes() if p.exists() else None


@pytest.mark.parametrize("tool,args,touched", [
    ("delete_note", {"path": "conf/delete-me.md"}, ["conf/delete-me.md"]),
    ("move_note", {"path": "conf/move-me.md", "destination": "conf/moved"}, ["conf/move-me.md"]),
    ("rename_note", {"path": "conf/rename-me.md", "new_title": "renamed note"}, ["conf/rename-me.md"]),
    ("replace_section", {"path": "conf/replace-me.md", "section": "Body", "new_content": "new text"},
     ["conf/replace-me.md"]),
])
def test_destructive_tool_is_two_phase(srv, tool, args, touched):
    before = {rel: _bytes(srv, rel) for rel in touched}
    proposal = srv.call(tool, **args)
    token = confirm_token(proposal)
    assert {rel: _bytes(srv, rel) for rel in touched} == before, "proposal changed the vault"

    # A token is bound to its arguments and works once.
    other = {**args, "path": "conf/target.md"}
    assert is_error(srv.call(tool, **other, confirm_token=token))
    assert is_error(srv.call(tool, **args, confirm_token="0.bogus"))
    assert {rel: _bytes(srv, rel) for rel in touched} == before

    assert not is_error(done := srv.call(tool, **args, confirm_token=token)), done
    assert {rel: _bytes(srv, rel) for rel in touched} != before, "confirmed call did not execute"
    assert is_error(srv.call(tool, **args, confirm_token=token)), "token was accepted twice"


def test_clear_inbox_item_is_two_phase(srv):
    item = f"conformance inbox item {srv.kind}"
    assert not is_error(srv.call("capture_to_inbox", text=item))
    assert item in srv.call("get_inbox")
    token = confirm_token(srv.call("clear_inbox_item", text=item))
    assert item in srv.call("get_inbox"), "proposal removed the item"
    assert not is_error(srv.call("clear_inbox_item", text=item, confirm_token=token))
    assert eventually(lambda: item not in srv.call("get_inbox"), timeout=10)


def test_reindex_vault_is_two_phase(srv):
    proposal = srv.call("reindex_vault")
    confirm_token(proposal)
    assert not is_error(confirmed(srv, "reindex_vault"))


def test_push_external_requires_confirmation_before_publishing(srv):
    # Only the proposal phase: executing would publish to a real provider.
    args = {"note_path": "conf/target.md", "target": "github", "title": "conformance"}
    confirm_token(srv.call("push_external", **args))
    assert is_error(srv.call("push_external", **args, confirm_token="0.bogus"))
