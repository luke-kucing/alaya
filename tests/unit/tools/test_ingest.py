"""Unit tests for the ingest tool — HTTP and file I/O are mocked."""
import socket
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from alaya.tools.ingest import (
    ingest, batch_ingest, IngestResult, _fetch_url, _validate_url, _persist_ingested_note,
)


SAMPLE_HTML = """
<html><body>
<h1>Understanding Kubernetes Operators</h1>
<p>Operators extend Kubernetes with custom controllers that manage complex stateful applications.</p>
<p>They encode operational knowledge into software — eliminating manual intervention.</p>
</body></html>
"""

SAMPLE_PDF_MD = """# Understanding Zero Trust

Zero trust networking assumes breach by default.
All requests are authenticated and authorized regardless of network location.
Every connection is treated as hostile until verified, eliminating implicit trust.

## Key Principles
- Verify explicitly
- Use least privilege access
- Assume breach at all times
"""


class TestIngestURL:
    def test_returns_ingest_result(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._fetch_url", return_value=("Understanding Kubernetes Operators", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="Operators extend Kubernetes with custom controllers."), \
             patch("alaya.tools.ingest._index_content", return_value=3):
            result = ingest("https://example.com/k8s-operators", vault=vault)
        assert isinstance(result, IngestResult)

    def test_raw_text_returned(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._fetch_url", return_value=("K8s Operators", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="Operators extend Kubernetes."), \
             patch("alaya.tools.ingest._index_content", return_value=2):
            result = ingest("https://example.com/k8s-operators", vault=vault)
        assert "Operators" in result.raw_text

    def test_chunks_indexed(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._fetch_url", return_value=("K8s Operators", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="Content here."), \
             patch("alaya.tools.ingest._index_content", return_value=4):
            result = ingest("https://example.com/k8s-operators", vault=vault)
        assert result.chunks_indexed == 4

    def test_suggested_links_returned(self, vault: Path) -> None:
        mock_search = [{"path": "resources/kubernetes-notes.md", "title": "kubernetes-notes", "score": 0.9}]
        with patch("alaya.tools.ingest._fetch_url", return_value=("K8s", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="kubernetes content"), \
             patch("alaya.tools.ingest._index_content", return_value=1), \
             patch("alaya.tools.ingest._find_suggested_links", return_value=mock_search):
            result = ingest("https://example.com/k8s", vault=vault)
        assert isinstance(result.suggested_links, list)

    def test_title_override(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._fetch_url", return_value=("Original Title", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="content"), \
             patch("alaya.tools.ingest._index_content", return_value=1):
            result = ingest("https://example.com/k8s", title="Custom Title", vault=vault)
        assert result.title == "Custom Title"

    def test_source_stored_in_result(self, vault: Path) -> None:
        url = "https://example.com/k8s-operators"
        with patch("alaya.tools.ingest._fetch_url", return_value=("K8s", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="content"), \
             patch("alaya.tools.ingest._index_content", return_value=1):
            result = ingest(url, vault=vault)
        assert result.source == url


class TestIngestPDF:
    def test_pdf_extracted_as_markdown(self, vault: Path) -> None:
        pdf_path = vault / "raw" / "zero-trust.pdf"
        pdf_path.parent.mkdir(exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.tools.ingest._extract_pdf", return_value=SAMPLE_PDF_MD), \
             patch("alaya.tools.ingest._index_content", return_value=3):
            result = ingest(str(pdf_path), vault=vault)
        assert "Zero Trust" in result.raw_text or "Zero trust" in result.raw_text

    def test_scanned_pdf_returns_error(self, vault: Path) -> None:
        pdf_path = vault / "raw" / "scanned.pdf"
        pdf_path.parent.mkdir(exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.tools.ingest._extract_pdf", return_value=""), pytest.raises(ValueError, match="scanned"):
            ingest(str(pdf_path), vault=vault)

    def test_scanned_pdf_message_includes_char_count(self, vault: Path) -> None:
        pdf_path = vault / "raw" / "sparse.pdf"
        pdf_path.parent.mkdir(exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4 fake")

        with patch("alaya.tools.ingest._extract_pdf", return_value="short"), \
             pytest.raises(ValueError, match="5 chars extracted"):
            ingest(str(pdf_path), vault=vault)

    def test_pdf_with_sufficient_text_is_not_flagged_as_scanned(self, vault: Path) -> None:
        pdf_path = vault / "raw" / "real.pdf"
        pdf_path.parent.mkdir(exist_ok=True)
        pdf_path.write_bytes(b"%PDF-1.4 fake")
        sufficient_text = "A" * 300

        with patch("alaya.tools.ingest._extract_pdf", return_value=sufficient_text), \
             patch("alaya.tools.ingest._index_content", return_value=3):
            result = ingest(str(pdf_path), vault=vault)
        assert result.chunks_indexed == 3
        assert "scanned" not in result.raw_text.lower()


class TestIngestMarkdown:
    def test_markdown_file_ingested_directly(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._index_content", return_value=5), \
             patch("alaya.tools.ingest._find_suggested_links", return_value=[]):
            result = ingest("projects/second-brain.md", vault=vault)
        assert "FastMCP" in result.raw_text
        assert result.chunks_indexed == 5

    def test_idempotent_on_same_source(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._index_content", return_value=5), \
             patch("alaya.tools.ingest._find_suggested_links", return_value=[]):
            result1 = ingest("projects/second-brain.md", vault=vault)
            result2 = ingest("projects/second-brain.md", vault=vault)
        assert result1.source == result2.source


class TestIngestTags:
    def test_tags_passed_to_index(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._fetch_url", return_value=("Article", SAMPLE_HTML)), \
             patch("alaya.tools.ingest._extract_text_from_html", return_value="content"), \
             patch("alaya.tools.ingest._index_content", return_value=1) as mock_index:
            ingest("https://example.com/art", tags=["reference", "k8s"], vault=vault)
        # tags should be passed along to indexing
        call_kwargs = mock_index.call_args
        assert call_kwargs is not None


PUBLIC_IP = "93.184.216.34"


@contextmanager
def _fake_net(handler, dns: dict | None = None):
    """Route httpx.Client through a MockTransport and fake DNS (no real network).

    ``dns`` maps hostname -> IP, a list of IPs returned in turn, or None for a
    lookup failure. Unlisted hostnames resolve to PUBLIC_IP.
    """
    dns = dns or {}
    real_client = httpx.Client

    def fake_getaddrinfo(host, *args, **kwargs):
        ip = dns.get(host, PUBLIC_IP)
        if isinstance(ip, list):
            ip = ip.pop(0)
        if ip is None:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    with patch("socket.getaddrinfo", side_effect=fake_getaddrinfo) as gai, \
         patch("httpx.Client", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw)):
        yield gai


class TestFetchUrlRetry:
    """Tests for retry logic in _fetch_url."""

    def test_success_on_first_attempt_returns_result(self) -> None:
        with _fake_net(lambda req: httpx.Response(200, text="<html>content</html>")):
            title, html = _fetch_url("https://example.com/page", _retries=3, _backoff=0)
        assert html == "<html>content</html>"

    def test_body_decoded_with_response_charset(self) -> None:
        def handler(req):
            return httpx.Response(
                200, content="café".encode("latin-1"),
                headers={"content-type": "text/html; charset=iso-8859-1"},
            )
        with _fake_net(handler):
            _, html = _fetch_url("https://example.com/page", _retries=1, _backoff=0)
        assert html == "café"

    def test_retries_on_transport_error_then_succeeds(self) -> None:
        results = [httpx.TransportError("connection reset"), httpx.Response(200, text="<html>content</html>")]

        def handler(req):
            r = results.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        with _fake_net(handler), patch("time.sleep"):
            title, html = _fetch_url("https://example.com/page", _retries=3, _backoff=0)
        assert html == "<html>content</html>"

    def test_raises_after_all_retries_exhausted(self) -> None:
        def handler(req):
            raise httpx.TransportError("timeout")
        with _fake_net(handler), patch("time.sleep"):
            with pytest.raises(httpx.TransportError):
                _fetch_url("https://example.com/page", _retries=3, _backoff=0)

    def test_retries_on_503(self) -> None:
        results = [httpx.Response(503), httpx.Response(200, text="content")]
        with _fake_net(lambda req: results.pop(0)), patch("time.sleep"):
            _, html = _fetch_url("https://example.com/page", _retries=3, _backoff=0)
        assert html == "content"

    def test_does_not_retry_on_404(self) -> None:
        calls = []

        def handler(req):
            calls.append(req)
            return httpx.Response(404)
        with _fake_net(handler):
            with pytest.raises(httpx.HTTPStatusError):
                _fetch_url("https://example.com/missing", _retries=3, _backoff=0)
        # only one request — no retry on 4xx
        assert len(calls) == 1


class TestFetchUrlSizeCap:
    def test_body_over_cap_raises(self) -> None:
        # Chunked body (no Content-Length) so the streaming byte counter is what trips
        def handler(req):
            return httpx.Response(200, content=iter([b"x" * 6, b"x" * 6]))
        with _fake_net(handler), patch("alaya.tools.ingest._MAX_FETCH_BYTES", 10):
            with pytest.raises(ValueError, match="exceeds the 10 byte limit"):
                _fetch_url("https://example.com/huge", _retries=1, _backoff=0)

    def test_content_length_over_cap_rejected_before_body_read(self) -> None:
        class UnreadableStream(httpx.SyncByteStream):
            def __iter__(self):
                raise AssertionError("body must not be read")

        def handler(req):
            return httpx.Response(200, headers={"content-length": "11"}, stream=UnreadableStream())
        with _fake_net(handler), patch("alaya.tools.ingest._MAX_FETCH_BYTES", 10):
            with pytest.raises(ValueError, match="over the 10 byte limit"):
                _fetch_url("https://example.com/huge", _retries=1, _backoff=0)


class TestValidateUrl:
    """Tests for SSRF protection in _validate_url."""

    def test_https_public_allowed(self) -> None:
        with _fake_net(lambda req: httpx.Response(200)):
            assert _validate_url("https://example.com/article") == PUBLIC_IP

    def test_http_public_allowed(self) -> None:
        with _fake_net(lambda req: httpx.Response(200)):
            assert _validate_url("http://example.com/article") == PUBLIC_IP

    def test_ip_literal_returned_as_is(self) -> None:
        assert _validate_url("http://[2606:4700:4700::1111]:8080/x") == "2606:4700:4700::1111"

    def test_dns_failure_raises(self) -> None:
        with _fake_net(lambda req: httpx.Response(200), dns={"nope.example": None}):
            with pytest.raises(ValueError, match="Could not resolve hostname nope.example"):
                _validate_url("https://nope.example/")

    def test_any_private_resolved_ip_blocks(self) -> None:
        def gai(host, *a, **k):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0)) for ip in (PUBLIC_IP, "10.0.0.5")]
        with patch("socket.getaddrinfo", side_effect=gai):
            with pytest.raises(ValueError, match="resolves to 10.0.0.5"):
                _validate_url("https://example.com/")

    def test_file_scheme_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked URL scheme"):
            _validate_url("file:///etc/passwd")

    def test_ftp_scheme_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked URL scheme"):
            _validate_url("ftp://example.com/file")

    def test_data_scheme_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked URL scheme"):
            _validate_url("data:text/plain,hello")

    def test_loopback_ipv4_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://127.0.0.1/admin")

    def test_aws_metadata_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://169.254.169.254/latest/meta-data/")

    def test_private_10_block_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://10.0.0.1/internal")

    def test_private_192_168_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://192.168.1.1/router")

    def test_private_172_16_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://172.16.0.1/service")

    def test_ipv6_loopback_blocked(self) -> None:
        with pytest.raises(ValueError, match="Blocked private/internal IP"):
            _validate_url("http://[::1]:8080/admin")

    def test_no_hostname_blocked(self) -> None:
        with pytest.raises(ValueError, match="No hostname"):
            _validate_url("http:///no-host")


class TestFetchUrlSsrf:
    """_fetch_url must reject SSRF attempts before the request and at every redirect hop."""

    def test_blocks_ssrf_url_before_request(self) -> None:
        with pytest.raises(ValueError, match="Blocked"):
            _fetch_url("http://169.254.169.254/latest/meta-data/")

    @pytest.mark.parametrize("location,dns", [
        ("http://169.254.169.254/latest/meta-data/", {}),
        ("http://rebind.example/admin", {"rebind.example": "127.0.0.1"}),
        ("http://tailnet.example/", {"tailnet.example": "100.64.0.1"}),
    ])
    def test_blocks_redirect_to_internal_target(self, location: str, dns: dict) -> None:
        calls = []

        def handler(req):
            calls.append(req)
            return httpx.Response(302, headers={"location": location})
        with _fake_net(handler, dns=dns):
            with pytest.raises(ValueError, match="Blocked private/internal IP"):
                _fetch_url("https://example.com/redirect-me", _retries=1, _backoff=0)
        # the first hop went out; the internal target was never requested
        assert len(calls) == 1

    def test_request_pinned_to_validated_ip(self) -> None:
        """A rebinding DNS answer after validation cannot change the connect target."""
        seen = []

        def handler(req):
            seen.append(req)
            if req.url.path == "/start":
                return httpx.Response(302, headers={"location": "/next"})
            return httpx.Response(200, text="ok")
        # Any lookup beyond one per hop would get loopback
        dns = {"example.com": [PUBLIC_IP, "1.1.1.1", "127.0.0.1", "127.0.0.1"]}
        with _fake_net(handler, dns=dns) as gai:
            _, body = _fetch_url("https://example.com:8443/start", _retries=1, _backoff=0)
        assert body == "ok"
        assert gai.call_count == 2
        assert [str(r.url) for r in seen] == [
            f"https://{PUBLIC_IP}:8443/start",
            "https://1.1.1.1:8443/next",  # Location resolved against the hostname URL
        ]
        for r in seen:
            assert r.headers["host"] == "example.com:8443"
            assert r.extensions["sni_hostname"] == "example.com"

    def test_ipv6_pinned_url_is_bracketed(self) -> None:
        seen = []

        def handler(req):
            seen.append(req)
            return httpx.Response(200, text="ok")

        def gai(host, *a, **k):
            return [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("2606:4700::6810:84e5", 0, 0, 0))]
        with _fake_net(handler), patch("socket.getaddrinfo", side_effect=gai):
            _fetch_url("http://example.com/a?b=1", _retries=1, _backoff=0)
            _fetch_url("http://[2606:4700:4700::1111]:8080/x", _retries=1, _backoff=0)
        assert str(seen[0].url) == "http://[2606:4700::6810:84e5]/a?b=1"
        assert seen[0].headers["host"] == "example.com"
        assert str(seen[1].url) == "http://[2606:4700:4700::1111]:8080/x"
        assert seen[1].headers["host"] == "[2606:4700:4700::1111]:8080"

    def test_dns_failure_raises(self) -> None:
        with _fake_net(lambda req: httpx.Response(200), dns={"nope.example": None}):
            with pytest.raises(ValueError, match="Could not resolve"):
                _fetch_url("https://nope.example/", _retries=1, _backoff=0)


class TestIngestPathTraversal:
    """ingest() must reject file paths that escape the vault root."""

    def test_absolute_path_outside_vault_blocked(self, vault: Path) -> None:
        with pytest.raises(ValueError, match="escapes vault root"):
            ingest("/etc/passwd", vault=vault)

    def test_relative_traversal_outside_vault_blocked(self, vault: Path) -> None:
        with pytest.raises(ValueError, match="escapes vault root"):
            ingest("../../etc/passwd", vault=vault)

    @pytest.mark.parametrize("source", ["file:///etc/passwd", "gopher://example.com/x", "notes.docx"])
    def test_unsupported_source_is_an_error(self, vault: Path, source: str) -> None:
        # a success-shaped result hides the failure from the caller (#414)
        with pytest.raises(ValueError, match="Unsupported"):
            ingest(source, vault=vault)

    def test_absolute_path_inside_vault_allowed(self, vault: Path) -> None:
        abs_path = str(vault / "projects/second-brain.md")
        with patch("alaya.tools.ingest._index_content", return_value=2), \
             patch("alaya.tools.ingest._find_suggested_links", return_value=[]):
            result = ingest(abs_path, vault=vault)
        assert result.chunks_indexed == 2

    def test_relative_path_inside_vault_allowed(self, vault: Path) -> None:
        with patch("alaya.tools.ingest._index_content", return_value=3), \
             patch("alaya.tools.ingest._find_suggested_links", return_value=[]):
            result = ingest("projects/second-brain.md", vault=vault)
        assert result.chunks_indexed == 3

    def test_ssh_key_path_blocked(self, vault: Path, tmp_path: Path) -> None:
        # simulate an absolute path clearly outside the vault
        outside = tmp_path / "id_rsa"
        outside.write_text("PRIVATE KEY DATA")
        with pytest.raises(ValueError, match="escapes vault root"):
            ingest(str(outside), vault=vault)


class TestIngestDate:
    def test_synthetic_frontmatter_uses_today_not_hardcoded_date(self, vault: Path) -> None:
        # _index_content builds synthetic frontmatter then calls chunk_note.
        # The date: field must use date.today(), not a hardcoded literal.
        from datetime import date
        from alaya.tools.ingest import _index_content

        today = date.today().isoformat()
        captured = {}

        def capture_chunk(path, content):
            captured["content"] = content
            return []

        # _index_content does a local import of chunk_note from alaya.index.embedder
        with patch("alaya.index.embedder.chunk_note", side_effect=capture_chunk):
            _index_content("test/path.md", "Test Title", [], "some text", vault)

        assert today in captured.get("content", ""), "Date must use today's date"
        assert "2026-01-01" not in captured.get("content", ""), "Date must not be hardcoded"


class TestBatchIngest:
    def _ok_result(self, source: str) -> IngestResult:
        return IngestResult(title=source, source=source, raw_text="text", chunks_indexed=2)

    def test_all_succeed(self, vault: Path) -> None:
        sources = ["https://a.com", "https://b.com"]
        with patch("alaya.tools.ingest.ingest", side_effect=[self._ok_result(s) for s in sources]):
            result = batch_ingest(sources, tags=[], vault=vault)
        assert "2 sources" in result
        assert "2 ok" in result
        assert "0 failed" in result

    def test_partial_failure_reported(self, vault: Path) -> None:
        sources = ["https://a.com", "https://bad.com"]
        with patch("alaya.tools.ingest.ingest", side_effect=[self._ok_result(sources[0]), RuntimeError("timeout")]):
            result = batch_ingest(sources, tags=[], vault=vault)
        assert "1 ok" in result
        assert "1 failed" in result
        assert "ERR" in result
        assert "timeout" in result

    def test_empty_batch(self, vault: Path) -> None:
        result = batch_ingest([], tags=[], vault=vault)
        assert "0 sources" in result

    def test_total_chunks_summed(self, vault: Path) -> None:
        sources = ["https://a.com", "https://b.com"]
        results = [IngestResult(title=s, source=s, raw_text="x", chunks_indexed=3) for s in sources]
        with patch("alaya.tools.ingest.ingest", side_effect=results):
            result = batch_ingest(sources, tags=[], vault=vault)
        assert "6 chunks" in result


class TestPersistIngestedNote:
    def test_reingest_keeps_user_edits(self, tmp_path):
        rel, _ = _persist_ingested_note("https://ex.com/a", "Article", [], "orig", tmp_path)
        note = tmp_path / rel
        note.write_text(note.read_text() + "\nMY NOTES\n")

        rel2, text2 = _persist_ingested_note("https://ex.com/a", "Article", [], "fresh", tmp_path)

        assert rel2 == rel
        assert "MY NOTES" in note.read_text()
        assert "MY NOTES" in text2

    def test_slug_collision_writes_hash_file_and_keeps_both(self, tmp_path):
        rel_a, _ = _persist_ingested_note("https://ex.com/a", "Article", [], "orig", tmp_path)
        note_a = tmp_path / rel_a
        before = note_a.read_text()

        rel_b, _ = _persist_ingested_note("https://ex.com/b", "Article", [], "other", tmp_path)
        assert rel_b != rel_a
        assert note_a.read_text() == before

        # Re-ingesting b keeps edits in the hash-suffixed file too.
        note_b = tmp_path / rel_b
        note_b.write_text(note_b.read_text() + "\nB EDIT\n")
        rel_b2, text_b2 = _persist_ingested_note("https://ex.com/b", "Article", [], "again", tmp_path)
        assert rel_b2 == rel_b
        assert "B EDIT" in note_b.read_text() and "B EDIT" in text_b2


def test_pdf_without_extra_explains_how_to_install(monkeypatch) -> None:
    # #265: pymupdf4llm (AGPL) is an optional extra now
    import builtins

    from alaya.tools.ingest import _extract_pdf

    real_import = builtins.__import__

    def no_pymupdf(name, *a, **kw):
        if name == "pymupdf4llm":
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_pymupdf)
    with pytest.raises(ValueError, match=r"alaya-mcp\[pdf\]"):
        _extract_pdf("x.pdf")
