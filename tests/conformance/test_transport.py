"""Streamable HTTP transport: bearer auth and a write/read round trip. stdio is the default
transport of every other test (or set ALAYA_CONFORMANCE_TRANSPORT=http to run them all on HTTP)."""
import shutil

import httpx
import pytest

from tests.conformance.conftest import FIXTURES, TOKEN, Server, is_error

pytestmark = pytest.mark.parity

INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                   "clientInfo": {"name": "conformance", "version": "0"}}}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


@pytest.fixture(scope="module")
def http_srv(tmp_path_factory):
    vault = tmp_path_factory.mktemp("conf-http") / "vault"
    shutil.copytree(FIXTURES["obsidian"], vault)
    server = Server(vault, transport="http").start()
    yield server
    server.close()


@pytest.mark.parametrize("auth", [None, "Bearer wrong-token", f"Basic {TOKEN}"])
def test_requests_without_the_token_are_refused(http_srv, auth):
    headers = HEADERS | ({"Authorization": auth} if auth else {})
    r = httpx.post(http_srv.url, json=INIT, headers=headers, timeout=30)
    assert r.status_code == 401, r.status_code


def test_request_with_the_token_is_served(http_srv):
    r = httpx.post(http_srv.url, json=INIT, headers=HEADERS | {"Authorization": f"Bearer {TOKEN}"}, timeout=30)
    assert r.status_code == 200, r.status_code


def test_round_trip_over_http(http_srv):
    assert "get_note" in http_srv.tools()
    out = http_srv.call("create_note", title="http note", directory="conf", tags=[], body="zqhttpbody")
    assert not is_error(out), out
    rel = next(p for p in (http_srv.vault / "conf").glob("*.md"))
    assert "zqhttpbody" in http_srv.call("get_note", path=str(rel.relative_to(http_srv.vault)))
