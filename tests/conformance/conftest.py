"""Black-box MCP conformance suite (#405): drives any alaya server over MCP.

The server under test is a command line:

    ALAYA_SERVER_CMD   command that starts the server (default: this checkout's Python server).
                       Contract: reads ALAYA_VAULT_DIR, serves MCP on stdio, or streamable HTTP
                       at /mcp when given ``--http HOST:PORT``, and requires ALAYA_HTTP_TOKEN as a
                       bearer token when it is set.
    ALAYA_SERVER_KIND  ``python`` or ``port`` (default: ``python`` unless ALAYA_SERVER_CMD is set).
                       ``port_only`` tests are skipped on ``python``.
    ALAYA_CONFORMANCE_TRANSPORT  ``stdio`` (default) or ``http``: transport for the whole suite.
                       ``test_transport.py`` always covers HTTP.

Every test is marked ``parity`` (green on the Python server today) or ``port_only``. Conformance
tests are also marked ``integration``, so the default CI run (``-m "not integration"``) skips them.
"""
from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).parents[2]
FIXTURES = {"zk": REPO / "vault_fixture", "obsidian": REPO / "vault_fixture_obsidian"}
SERVER_CMD = shlex.split(os.environ.get("ALAYA_SERVER_CMD", "")) or [sys.executable, "-m", "alaya.server"]
SERVER_KIND = os.environ.get("ALAYA_SERVER_KIND") or ("port" if os.environ.get("ALAYA_SERVER_CMD") else "python")
TRANSPORT = os.environ.get("ALAYA_CONFORMANCE_TRANSPORT", "stdio")
TOKEN = "conformance-token"
START_TIMEOUT_S = 240  # cold start can include a model download
CALL_TIMEOUT_S = 600


@pytest.hookimpl(tryfirst=True)  # before -m deselection sees the integration marker
def pytest_collection_modifyitems(config, items):
    here = Path(__file__).parent
    for item in items:
        if here not in Path(item.fspath).parents:
            continue
        item.add_marker(pytest.mark.integration)
        kinds = {m.name for m in item.iter_markers()} & {"parity", "port_only"}
        if len(kinds) != 1:
            raise pytest.UsageError(f"{item.nodeid}: mark it exactly one of parity / port_only")
        if "port_only" in kinds and SERVER_KIND == "python":
            item.add_marker(pytest.mark.skip(reason="port_only: not implemented by the Python server"))


# --- server driver ---------------------------------------------------------------------------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def child_env(vault: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"ZK_NOTEBOOK_DIR", "ALAYA_HTTP_TOKEN"}}
    return env | {"ALAYA_VAULT_DIR": str(vault)} | extra


class Server:
    """One server process plus one MCP client session, driven synchronously from tests.

    The client lives in one task on a private event loop thread: anyio needs the session to be
    entered and exited by the same task, and this keeps pytest-asyncio loop scopes out of it.
    """

    def __init__(self, vault: Path, transport: str = TRANSPORT, token: str = TOKEN, env: dict | None = None):
        self.vault, self.transport, self.token = vault, transport, token
        self.env = child_env(vault, **(env or {}))
        self.proc: subprocess.Popen | None = None
        self.url = ""
        self._loop = asyncio.new_event_loop()
        self._client = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)

    def spawn_http(self, token: str | None = None) -> str:
        """Start the server with --http and wait for the port; returns the MCP URL."""
        port = free_port()
        env = self.env | ({"ALAYA_HTTP_TOKEN": token} if token else {})
        log = open(self.vault.parent / f"server-{port}.log", "w")
        self.proc = subprocess.Popen([*SERVER_CMD, "--http", f"127.0.0.1:{port}"], env=env,
                                     stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited during startup, see {log.name}")
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
                self.url = f"http://127.0.0.1:{port}/mcp"
                return self.url
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("server did not open its port")

    def start(self) -> Server:
        from fastmcp import Client
        from fastmcp.client.transports import StdioTransport, StreamableHttpTransport

        if self.transport == "http":
            self.spawn_http(self.token)
            transport = StreamableHttpTransport(self.url, headers={"Authorization": f"Bearer {self.token}"})
        else:
            log = self.vault.parent / "server-stdio.log"
            transport = StdioTransport(command=SERVER_CMD[0], args=SERVER_CMD[1:], env=self.env,
                                       keep_alive=False, log_file=log)
        self._client = Client(transport, timeout=CALL_TIMEOUT_S)
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._session(), self._loop)
        if not self._ready.wait(START_TIMEOUT_S) or self._error:
            self.close()
            raise RuntimeError(f"MCP session did not start: {self._error!r}")
        return self

    async def _session(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with self._client:
                self._ready.set()
                await self._stop.wait()
        except BaseException as e:  # surfaced by start()
            self._error = e
            self._ready.set()

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(CALL_TIMEOUT_S)

    def tools(self) -> set[str]:
        return {t.name for t in self._run(self._client.list_tools())}

    def call_result(self, tool: str, **args):
        return self._run(self._client.call_tool(tool, args, raise_on_error=False))

    def call(self, tool: str, **args) -> str:
        """Call a tool; returns its text. Protocol-level errors come back as 'ERROR [isError]: ...'."""
        res = self.call_result(tool, **args)
        text = "".join(getattr(c, "text", "") for c in res.content)
        return f"ERROR [isError]: {text}" if res.is_error and not text.startswith("ERROR") else text

    def close(self) -> None:
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            time.sleep(0.2)
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


# --- helpers used by the tests ---------------------------------------------------------------

def is_error(text: str) -> bool:
    return text.startswith("ERROR")


_TOKEN_RE = re.compile(r'confirm_token="([^"]+)"')


def confirm_token(proposal: str) -> str:
    m = _TOKEN_RE.search(proposal)
    assert m, f"expected a two-phase proposal with a confirm_token, got: {proposal[:300]}"
    return m.group(1)


def confirmed(server: Server, tool: str, **args) -> str:
    """Run a two-phase tool: propose, then execute with the returned token."""
    return server.call(tool, **args, confirm_token=confirm_token(server.call(tool, **args)))


def eventually(pred, timeout: float = 60.0, interval: float = 0.25):
    """Poll pred() until truthy or timeout; returns the last value. The Python server indexes
    tool writes on a worker thread, so parity search tests must not assume read-your-writes."""
    deadline = time.monotonic() + timeout
    while True:
        value = pred()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(interval)


# --- adversarial notes, seeded before the server starts ----------------------------------------

MALFORMED_FM = "---\ntitle: Meeting: Q3 plan\ndate: 2026-01-05\nstatus: draft: pending\n---\n"
MALFORMED = MALFORMED_FM + "\n## Agenda\nDiscuss the plan.\n\n## Notes\nNothing yet.\n"
NO_FM_RULE = ("# Rule note\n\nIntro paragraph before the rule.\n\n---\n\n"
              "After the rule zqrulemarker lives here.\n\n## Section\nSection body.\n")
CRLF = "---\r\ntitle: Crlf Note\r\n---\r\n\r\n## Log\r\nfirst line\r\n\r\n## Other\r\nkeep me\r\n"


def _note(title: str, body: str, tags: str = "") -> str:
    return f"---\ntitle: {title}\n{tags}---\n\n{body}\n"


SEED: dict[str, str] = {
    **{f"conf/malformed-{k}.md": MALFORMED for k in ("append", "tags", "replace", "read")},
    **{f"conf/rule-{k}.md": NO_FM_RULE for k in ("append", "tags", "read")},
    **{f"conf/crlf-{k}.md": CRLF for k in ("append", "replace")},
    "conf/tags-block.md": _note("tags-block", "Block style tags.", "tags:\n  - zqblock\n  - zqshared\n"),
    "conf/tags-flow.md": _note("tags-flow", "Flow style tags.", "tags: [zqflow, zqshared]\n"),
    "conf/target.md": _note("target", "## Heading\nTarget body.\n\n## Other\nMore."),
    "conf/sub/deep-target.md": _note("deep-target", "## Sec\nDeep body."),
    "conf/link-heading.md": _note("link-heading", "See [[target#Heading]] for details."),
    "conf/link-alias.md": _note("link-alias", "See [[target|the alias]] for details."),
    "conf/link-folder.md": _note("link-folder", "See [[conf/sub/deep-target#Sec|deep alias]]."),
    # Same stem twice: an explicit path link must pick the named one.
    "conf/coll/dup.md": _note("dup", "Shallow dup."),
    "conf/coll/deeper/dup.md": _note("dup", "Deep dup."),
    "conf/link-dup.md": _note("link-dup", "Points at [[conf/coll/deeper/dup]] only."),
    "conf/delete-me.md": _note("delete-me", "To be deleted."),
    "conf/move-me.md": _note("move-me", "To be moved."),
    "conf/rename-me.md": _note("rename-me", "To be renamed."),
    "conf/replace-me.md": _note("replace-me", "## Body\nold section text\n"),
    "conf/sub/dot-path.md": _note("dot-path", "Reached by a ./ spelling."),
    "conf/tag-hostile.md": _note("tag-hostile", "Hostile tag body."),
}


def seed(vault: Path) -> None:
    for rel, text in SEED.items():
        p = vault / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode())  # bytes: keep CRLF as written
    (vault / ".git").mkdir(exist_ok=True)
    (vault / ".git" / "config").write_text("[core]\n\tbare = false\n")
    (vault / "conf" / "plain.txt").write_text("not a note\n")


def needs_zk(kind: str) -> None:
    if kind == "zk" and SERVER_KIND == "python" and shutil.which("zk") is None:
        pytest.skip("zk fixture needs the zk binary for the Python server; zk is not installed")


@pytest.fixture(scope="session", params=["zk", "obsidian"])
def srv(request, tmp_path_factory):
    """A seeded copy of the zk or Obsidian fixture with a running server. Tests share it, so
    each test touches only its own seeded notes (or notes it creates with unique names)."""
    needs_zk(request.param)
    vault = tmp_path_factory.mktemp(f"conf-{request.param}") / "vault"
    shutil.copytree(FIXTURES[request.param], vault)
    seed(vault)
    server = Server(vault).start()
    server.kind = request.param
    yield server
    server.close()
