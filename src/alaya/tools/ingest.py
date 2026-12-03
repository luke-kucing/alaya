"""Ingest tool: PDF, URL, and markdown file ingestion into LanceDB."""
from __future__ import annotations

import hashlib
import ipaddress
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from fastmcp import FastMCP
from alaya.backend.config import get_vault_root
from alaya.tools._locks import atomic_write, get_path_lock
from alaya.vault import _SKIP_DIRS, _yaml_quote, slugify

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_MAX_REDIRECTS = 5
_MAX_FETCH_BYTES = 20 * 1024 * 1024
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "metadata.google.internal",
    "metadata.internal",
    "instance-data",
})


def _validate_url(url: str) -> str:
    """Reject non-HTTP schemes and private/loopback/link-local IP destinations.

    Called before every request and redirect hop. Also blocks known internal
    hostnames (localhost, cloud metadata endpoints).

    Returns the checked IP address the request must be pinned to, so a second
    DNS lookup at connect time cannot rebind the hostname to an internal IP.
    Raises ValueError for any disallowed or unresolvable URL.
    """
    import socket

    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"Blocked URL scheme '{scheme}': only http/https are allowed")
    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"No hostname in URL: {url}")

    # Block known internal hostnames
    lower_host = hostname.lower()
    if lower_host in _BLOCKED_HOSTNAMES or lower_host.endswith(".internal"):
        raise ValueError(f"Blocked internal hostname: {hostname}")

    # Block non-global IP addresses (loopback, RFC1918, link-local, CGNAT/Tailscale 100.64.0.0/10, etc.)
    try:
        addrs = [ipaddress.ip_address(hostname)]
    except ValueError:
        # hostname is a DNS name — resolve it and check every returned IP
        try:
            resolved = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError(f"Could not resolve hostname {hostname}: {exc}") from exc
        addrs = [ipaddress.ip_address(sockaddr[0]) for _f, _t, _p, _c, sockaddr in resolved]
    for addr in addrs:
        if not addr.is_global:
            raise ValueError(f"Blocked private/internal IP address: {hostname} resolves to {addr}")
    return str(addrs[0])


# Minimum extracted characters before a PDF is considered scanned.
# 250 chars is conservative (~2 short sentences) and avoids false-positives
# on sparse-but-valid PDFs like slide decks or cover pages.
_SCANNED_PDF_MIN_CHARS = 250


@dataclass
class IngestResult:
    title: str
    source: str
    raw_text: str
    chunks_indexed: int
    suggested_links: list[dict] = field(default_factory=list)


def _fetch_url(url: str, _retries: int = 3, _backoff: float = 1.0) -> tuple[str, str]:
    """Fetch a URL and return (title, html_content).

    Validates the URL *before* every request and every redirect hop
    (``follow_redirects=False``, up to 5 hops) so open redirects to private or
    link-local addresses are blocked before any packet is sent. Each hop connects
    to the IP that validation approved (DNS-rebinding safe), and the body is
    streamed and capped at ``_MAX_FETCH_BYTES``.
    Retries up to _retries times with exponential backoff on transient errors
    (network failures and 5xx / 429 responses). 4xx client errors are not
    retried — they indicate a deterministic failure.
    """
    import time
    import httpx

    last_exc: Exception | None = None
    for attempt in range(_retries):
        try:
            current = httpx.URL(url)
            for hop in range(_MAX_REDIRECTS + 1):
                ip = _validate_url(str(current))
                # Connect to the IP just checked (Host header and TLS SNI keep the real name).
                # Fresh client per hop: the connection pool is keyed by IP and ignores SNI.
                with httpx.Client(timeout=30) as client, client.stream(
                    "GET",
                    current.copy_with(host=ip),
                    headers={"Host": current.netloc.decode("ascii")},
                    extensions={"sni_hostname": current.raw_host.decode("ascii")},
                    follow_redirects=False,
                ) as response:
                    location = response.headers.get("location")
                    if response.status_code in _REDIRECT_STATUSES and location:
                        if hop == _MAX_REDIRECTS:
                            raise ValueError(f"Too many redirects fetching {url}")
                        # Resolve against the hostname URL, not the pinned IP URL
                        current = current.join(location)
                        continue
                    # Defensive final URL check for mocked/custom transports
                    _validate_url(str(response.url))
                    if response.status_code in {429, 500, 502, 503, 504} and attempt < _retries - 1:
                        break
                    response.raise_for_status()
                    declared = response.headers.get("content-length", "")
                    if declared.isdigit() and int(declared) > _MAX_FETCH_BYTES:
                        raise ValueError(
                            f"Response from {url} is {declared} bytes, over the {_MAX_FETCH_BYTES} byte limit"
                        )
                    body = bytearray()
                    for chunk in response.iter_bytes():
                        body += chunk
                        if len(body) > _MAX_FETCH_BYTES:
                            raise ValueError(f"Response from {url} exceeds the {_MAX_FETCH_BYTES} byte limit")
                    # naive title extraction — trafilatura does the real work
                    title = url.split("/")[-1] or url
                    # Same decoding as response.text
                    return title, body.decode(response.encoding or "utf-8", errors="replace")
            time.sleep(_backoff * (2 ** attempt))  # retryable status (429/5xx)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt < _retries - 1:
                time.sleep(_backoff * (2 ** attempt))

    raise last_exc or httpx.HTTPError(f"Failed to fetch {url} after {_retries} attempts")


def _persist_ingested_note(
    source: str,
    title: str,
    tags: list[str],
    text: str,
    vault: Path,
) -> tuple[str, str]:
    """Ensure ingested content is backed by a real ``.md`` note on disk.

    Existing vault Markdown notes (outside ``raw/``) are indexed in-place.
    External URLs, PDFs, and ``.txt``/``raw/`` drops are persisted as Markdown
    notes in the configured external directory (default ``resources``) so
    ``reindex_all`` and model re-embeds never wipe ingested material.
    """
    vault_root = vault.resolve()
    if not (source.startswith("http://") or source.startswith("https://")):
        candidate = Path(source)
        if not candidate.is_absolute():
            candidate = vault_root / source
        resolved = candidate.resolve()
        if resolved.is_relative_to(vault_root) and resolved.exists():
            rel = resolved.relative_to(vault_root)
            if resolved.suffix.lower() == ".md" and "raw" not in rel.parts and not any(
                p in _SKIP_DIRS for p in rel.parts
            ):
                return str(rel), resolved.read_text()

    try:
        from alaya.backend.config import load_vault_config

        target_dir = load_vault_config(vault_root).default_external_dir or "resources"
    except Exception:
        target_dir = "resources"

    dest_dir = (vault_root / target_dir).resolve()
    if not dest_dir.is_relative_to(vault_root) or any(
        p in _SKIP_DIRS for p in dest_dir.relative_to(vault_root).parts
    ):
        dest_dir = vault_root / "resources"
    dest_dir.mkdir(parents=True, exist_ok=True)

    slug = slugify(title, default="ingested-note")
    base_dest = dest_dir / f"{slug}.md"

    tag_line = " ".join(f"#{t}" for t in tags) if tags else ""
    note_text = (
        f"---\n"
        f"title: {_yaml_quote(title)}\n"
        f"date: {date.today().isoformat()}\n"
        f"source: {_yaml_quote(source)}\n"
        f"---\n"
    )
    if tag_line:
        note_text += f"{tag_line}\n\n"
    note_text += text.rstrip() + "\n"

    def _has_source(existing: str) -> bool:
        return f"source: {_yaml_quote(source)}" in existing or f"source: {source}" in existing

    with get_path_lock(base_dest):
        dest = base_dest
        if base_dest.exists():
            existing = base_dest.read_text()
            if _has_source(existing):
                # Same source already ingested: keep the note (and any user edits).
                return str(base_dest.relative_to(vault_root)), existing
            # Avoid clobbering an unrelated note that happens to share the title slug.
            suffix = hashlib.sha256(source.encode("utf-8")).hexdigest()[:6]
            dest = dest_dir / f"{slug}-{suffix}.md"
        if dest == base_dest:
            atomic_write(dest, note_text)
        else:
            with get_path_lock(dest):
                if dest.exists() and _has_source(dest.read_text()):
                    return str(dest.relative_to(vault_root)), dest.read_text()
                atomic_write(dest, note_text)
    return str(dest.relative_to(vault_root)), note_text


def _extract_text_from_html(html: str, url: str = "") -> str:
    """Extract clean article text from HTML using trafilatura."""
    import trafilatura
    text = trafilatura.extract(html, url=url, include_links=False, include_images=False)
    return text or ""


def _extract_pdf(path: str) -> str:
    """Extract markdown from a PDF using pymupdf4llm (optional ``pdf`` extra)."""
    try:
        import pymupdf4llm
    except ImportError:
        raise ValueError(
            "PDF ingest needs the optional 'pdf' extra: install alaya-mcp[pdf] "
            "(e.g. `uv sync --extra pdf`). It pulls in PyMuPDF, which is AGPL-3.0 licensed."
        ) from None
    return pymupdf4llm.to_markdown(path)


def _index_content(
    path: str,
    title: str,
    tags: list[str],
    text: str,
    vault: Path,
) -> int:
    """Persist (if external) and index content into vector and graph stores."""
    from alaya.index.embedder import chunk_note, embed_chunks
    from alaya.index.graph_store import get_graph_store, index_note_to_graph
    from alaya.index.late_chunking import supports_late_chunking
    from alaya.index.store import get_store, upsert_note

    rel, note_text = _persist_ingested_note(path, title, tags, text, vault)
    chunks = chunk_note(rel, note_text)
    if not chunks:
        return 0

    embeddings = (
        embed_chunks(chunks, full_text=note_text)
        if supports_late_chunking()
        else embed_chunks(chunks)
    )
    store = get_store(vault)
    upsert_note(rel, chunks, embeddings, store)
    try:
        index_note_to_graph(rel, note_text, get_graph_store(vault))
    except Exception:
        pass
    return len(chunks)


def _find_suggested_links(text: str, vault: Path, limit: int = 5) -> list[dict]:
    """Find top semantically related existing notes for suggested wikilinks."""
    try:
        from alaya.index.embedder import embed_query
        from alaya.index.store import get_store, hybrid_search

        embedding = embed_query(text[:512])
        store = get_store(vault)
        return hybrid_search(text[:200], embedding, store, limit=limit)
    except Exception:
        return []


def ingest(
    source: str,
    title: str | None = None,
    tags: list[str] | None = None,
    vault: Path | None = None,
) -> IngestResult:
    """Ingest a URL, PDF, or markdown file into LanceDB.

    Returns IngestResult with raw_text, title, source, chunks_indexed,
    suggested_links. Summary generation is Claude's responsibility.
    """
    if vault is None:
        vault = get_vault_root()

    tags = tags or []
    raw_text = ""
    resolved_title = title or source.split("/")[-1]

    # --- URL ---
    if source.startswith("http://") or source.startswith("https://"):
        fetched_title, html = _fetch_url(source)
        resolved_title = title or fetched_title
        raw_text = _extract_text_from_html(html, url=source)

    # --- file path ---
    else:
        path = Path(source)
        if not path.is_absolute():
            # nosemgrep: semgrep.alaya-path-traversal — checked by the relative_to(vault) guard just below
            path = vault / source

        # Reject paths that escape the vault root (traversal or absolute paths
        # outside the vault such as /etc/passwd or ~/.ssh/id_rsa)
        try:
            path.resolve().relative_to(vault.resolve())
        except ValueError:
            return IngestResult(
                title=source.split("/")[-1],
                source=source,
                raw_text=f"Path escapes vault root: {source}",
                chunks_indexed=0,
            )

        suffix = path.suffix.lower()
        resolved_title = title or path.stem

        if suffix == ".pdf":
            raw_text = _extract_pdf(str(path))
            extracted_chars = len(raw_text.strip())
            if extracted_chars < _SCANNED_PDF_MIN_CHARS:
                return IngestResult(
                    title=resolved_title,
                    source=source,
                    raw_text=(
                        f"This PDF appears to be scanned ({extracted_chars} chars extracted). "
                        "OCR is not supported — consider copy-pasting the text manually."
                    ),
                    chunks_indexed=0,
                )
        elif suffix in {".md", ".txt"}:
            raw_text = path.read_text()
        else:
            return IngestResult(
                title=resolved_title,
                source=source,
                raw_text=f"Unsupported file type: {suffix}",
                chunks_indexed=0,
            )

    if not raw_text.strip():
        return IngestResult(
            title=resolved_title,
            source=source,
            raw_text="No content could be extracted from this source.",
            chunks_indexed=0,
        )

    chunks_indexed = _index_content(source, resolved_title, tags, raw_text, vault)
    suggested_links = _find_suggested_links(raw_text, vault)

    return IngestResult(
        title=resolved_title,
        source=source,
        raw_text=raw_text,
        chunks_indexed=chunks_indexed,
        suggested_links=suggested_links,
    )


def batch_ingest(
    sources: list[str],
    tags: list[str],
    vault: Path,
) -> str:
    """Ingest multiple sources in one call. Per-source errors are reported but do not abort the batch.

    Returns a summary string with per-source status and aggregate totals.
    """
    lines = []
    succeeded = 0
    failed = 0
    total_chunks = 0

    for source in sources:
        try:
            result = ingest(source, tags=tags, vault=vault)
            lines.append(f"OK  [{result.chunks_indexed} chunks] {result.title} ({source})")
            succeeded += 1
            total_chunks += result.chunks_indexed
        except Exception as e:
            lines.append(f"ERR {source}: {e}")
            failed += 1

    summary = f"{len(sources)} sources: {succeeded} ok, {failed} failed, {total_chunks} chunks indexed."
    return summary + "\n\n" + "\n".join(lines)


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path) -> None:
    @mcp.tool(name="ingest")
    def ingest_tool(
        source: str,
        title: str = "",
        tags: list[str] | None = None,
    ) -> str:
        """Ingest a URL, PDF, or markdown file. Returns raw_text, title, chunks indexed, and suggested wikilinks."""
        try:
            result = ingest(
                source,
                title=title or None,
                tags=tags or [],
                vault=vault,
            )
        except Exception as e:
            return f"ERROR [INGEST_FAILED]: {e}"
        links = "\n".join(f"- [[{r['title']}]]" for r in result.suggested_links[:5])
        links_section = f"\n\n**Suggested links:**\n{links}" if links else ""
        return (
            f"**Title:** {result.title}\n"
            f"**Source:** {result.source}\n"
            f"**Chunks indexed:** {result.chunks_indexed}\n\n"
            f"**Raw content:**\n{result.raw_text}"
            f"{links_section}"
        )

    @mcp.tool(name="batch_ingest")
    def batch_ingest_tool(sources: list[str], tags: list[str] | None = None) -> str:
        """Ingest multiple URLs, PDFs, or markdown files in one call. Per-source errors don't abort the batch."""
        return batch_ingest(sources, tags=tags or [], vault=vault)

