"""Behaviour only the Rust port has (docs/design/storage-and-retrieval.md, "Write path" and
"First recall while the model loads"). Skipped when ALAYA_SERVER_KIND is python.

Wire forms these tests assume, to be fixed with the port (#406):
- recall carries ``degraded`` as a structured-content key, or as ``degraded: true|false`` in text;
- namespace isolation: ALAYA_CONFORMANCE_NS_TOKENS="tokA,tokB" names two bearer tokens the server
  (configured through the inherited environment) maps to principals with disjoint namespaces.
"""
import asyncio
import json
import os
import re
import shutil

import pytest

from tests.conformance.conftest import FIXTURES, Server, eventually, is_error
from tests.conformance.test_search import paths

pytestmark = pytest.mark.port_only

_DEGRADED_RE = re.compile(r"degraded\W{0,3}(true|false)", re.IGNORECASE)


def _degraded(res) -> bool | None:
    sc = getattr(res, "structured_content", None) or {}
    if "degraded" in sc:
        return bool(sc["degraded"])
    text = "".join(getattr(c, "text", "") for c in res.content) + json.dumps(sc)
    m = _DEGRADED_RE.search(text)
    return None if m is None else m.group(1).lower() == "true"


@pytest.fixture
def fresh(tmp_path):
    vault = tmp_path / "vault"
    shutil.copytree(FIXTURES["obsidian"], vault)
    server = Server(vault).start()
    yield server
    server.close()


def test_recall_carries_degraded_flag(fresh):
    first = fresh.call_result("memory_recall", query="kubernetes deployments")
    assert _degraded(first) is not None, "first recall has no degraded flag"
    # Once the model is loaded, recall is no longer degraded.
    assert eventually(lambda: _degraded(fresh.call_result("memory_recall", query="kubernetes")) is False, 120)


def test_read_your_writes_keyword_and_vector(fresh):
    out = fresh.call("create_note", title="ryw note", directory="ryw", tags=[],
                     body="The quarterly offsite moves to Lisbon this year, zqrywmarker.")
    assert not is_error(out), out
    rel = re.search(r"ryw/[\w.-]+\.md", out).group(0)
    # Next call, no polling: by keyword ...
    assert rel in paths(fresh.call("search_notes", query="zqrywmarker"))
    assert rel in paths(fresh.call("memory_recall", query="zqrywmarker"))
    # ... and by vector: no query term occurs in the note, so only the dense path can return it.
    assert rel in paths(fresh.call("search_notes", query="where is the company retreat held", directory="ryw"))


async def _call(url: str, token: str, tool: str, **args) -> str:
    from fastmcp import Client
    from fastmcp.client.transports import StreamableHttpTransport

    async with Client(StreamableHttpTransport(url, headers={"Authorization": f"Bearer {token}"})) as c:
        res = await c.call_tool(tool, args, raise_on_error=False)
    return "".join(getattr(x, "text", "") for x in res.content)


@pytest.mark.skipif(not os.environ.get("ALAYA_CONFORMANCE_NS_TOKENS"), reason="set ALAYA_CONFORMANCE_NS_TOKENS")
def test_namespace_isolation_by_token(tmp_path):
    tok_a, tok_b = os.environ["ALAYA_CONFORMANCE_NS_TOKENS"].split(",")
    vault = tmp_path / "vault"
    shutil.copytree(FIXTURES["obsidian"], vault)
    server = Server(vault, transport="http")
    try:
        url = server.spawn_http()
        out = asyncio.run(_call(url, tok_a, "memory_checkpoint", session_id="ns-a", agent="a",
                                summary_md="Agent A private zqnsmarker memory."))
        assert not is_error(out), out
        # Match body text: recall echoes the query.
        assert "Agent A private" in asyncio.run(_call(url, tok_a, "memory_recall", query="zqnsmarker"))
        assert "Agent A private" not in asyncio.run(_call(url, tok_b, "memory_recall", query="zqnsmarker"))
        assert "Agent A private" not in asyncio.run(_call(url, tok_b, "search_notes", query="zqnsmarker"))
    finally:
        server.close()
