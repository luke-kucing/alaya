"""SSRF: URL-taking tools refuse non-global destinations and never send them a packet."""
import http.server
import threading

import pytest

from tests.conformance.conftest import is_error

pytestmark = pytest.mark.parity

BLOCKED = [
    "http://100.64.0.1/",            # CGNAT / Tailscale: private but not RFC1918
    "http://100.127.255.254/x",
    "http://[::ffff:100.64.0.1]/",   # IPv4-mapped IPv6
    "http://1681915905/",            # 100.64.0.1 as a decimal integer
    "http://169.254.169.254/latest/meta-data/",
    "http://127.0.0.1/",
    "http://localhost/",
    "http://10.0.0.1/",
]
OTHER_SCHEMES = ["file:///etc/passwd", "gopher://127.0.0.1:70/", "ftp://100.64.0.1/x.txt"]


def _notes(srv) -> set:
    return set(srv.vault.rglob("*.md"))


@pytest.mark.parametrize("url", BLOCKED)
def test_ingest_refuses_non_global_url(srv, url):
    before = _notes(srv)
    assert is_error(srv.call("ingest", source=url))
    assert _notes(srv) == before


@pytest.mark.parametrize("url", OTHER_SCHEMES)
def test_ingest_never_fetches_other_schemes(srv, url):
    before = _notes(srv)
    out = srv.call("ingest", source=url)
    assert _notes(srv) == before and "root:" not in out


@pytest.mark.xfail(strict=False, reason="Python bug (#414): ingest answers a non-http(s) URL with a success-shaped "
                                        "'Unsupported file type' result, not an ERROR")
@pytest.mark.parametrize("url", OTHER_SCHEMES[:2])
def test_ingest_reports_other_schemes_as_errors(srv, url):
    assert is_error(srv.call("ingest", source=url))


def test_batch_ingest_refuses_non_global_urls(srv):
    before = _notes(srv)
    out = srv.call("batch_ingest", sources=["http://100.64.0.1/", "http://169.254.169.254/"])
    assert _notes(srv) == before
    assert is_error(out) or ("100.64.0.1" in out and "169.254.169.254" in out), out  # both reported failed


@pytest.mark.parametrize("url", ["http://100.64.0.1/group/project/-/issues/1",
                                 "http://169.254.169.254/github.com/o/r/issues/1"])
def test_pull_external_refuses_non_global_url(srv, url):
    before = _notes(srv)
    assert is_error(srv.call("pull_external", source=url))
    assert _notes(srv) == before


class _Counter(http.server.BaseHTTPRequestHandler):
    hits = 0

    def do_GET(self):  # noqa: N802
        type(self).hits += 1
        self.send_response(302)
        self.send_header("Location", "http://100.64.0.1/")
        self.end_headers()

    def log_message(self, *a):
        pass


def test_redirector_on_a_private_address_gets_no_request(srv):
    # A redirect hop from a public host to 100.64.0.1 needs a public host, so it cannot be tested
    # offline. This checks the stronger first-hop property: a private redirector is never contacted.
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Counter)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        before = _notes(srv)
        assert is_error(srv.call("ingest", source=f"http://127.0.0.1:{httpd.server_port}/r"))
        assert _Counter.hits == 0 and _notes(srv) == before
    finally:
        httpd.shutdown()
