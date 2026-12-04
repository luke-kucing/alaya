"""Search tools: search_notes with adaptive query routing."""
import logging
from pathlib import Path

from fastmcp import FastMCP

logger = logging.getLogger(__name__)

# Agent scratch memory (checkpoints, lessons) is excluded from human-facing
# searches by default so it cannot crowd out curated notes.
AGENT_MEMORY_TYPE = "agent-memory"
DEFAULT_EXCLUDE_TYPES = [AGENT_MEMORY_TYPE]


_hybrid_available_vaults: set[Path] = set()


def _reset_hybrid_available_cache() -> None:
    """Clear cached vault index availability (called on store reset)."""
    _hybrid_available_vaults.clear()


def _hybrid_search_available(vault: Path) -> bool:
    """Return True if a LanceDB index exists and has rows for *vault*.

    Cached per resolved vault path after the first True to avoid repeated store lookups.
    """
    resolved = vault.resolve()
    if resolved in _hybrid_available_vaults:
        return True
    try:
        from alaya.index.store import get_store
        store = get_store(vault)
        result = store.count() > 0
        if result:
            _hybrid_available_vaults.add(resolved)
        return result
    except Exception:
        return False


def _run_routed_search(
    query: str,
    vault: Path,
    directory: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 20,
    rerank: bool = False,
    hyde: bool = False,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
    vector_weight: float | str | None = None,
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """Route the query to the best search strategy, then execute."""
    from alaya.index.embedder import embed_query
    from alaya.index.router import QueryStrategy, classify_query
    from alaya.index.store import get_store, hybrid_search, keyword_search

    routed = classify_query(query)
    logger.debug("Query routed: strategy=%s query=%r since=%s", routed.strategy.name, routed.query, routed.since)

    # Merge router-extracted date filter with explicit since parameter
    effective_since = since or routed.since
    store = get_store(vault)

    # keyword_search has no rerank step; with rerank=True, hybrid (which includes keyword hits) does (#285)
    if routed.strategy == QueryStrategy.KEYWORD and not rerank:
        results = keyword_search(
            routed.query, store,
            directory=directory, tags=tags, since=effective_since, limit=limit,
            include_types=include_types, exclude_types=exclude_types,
            max_chunks_per_note=max_chunks_per_note,
        )
        # Fall through to hybrid if keyword search returns nothing
        if results:
            return results

    # For SEMANTIC, HYBRID, TEMPORAL, or KEYWORD fallthrough: use hybrid search
    if hyde and routed.strategy == QueryStrategy.SEMANTIC:
        from alaya.index.hyde import embed_with_hyde
        query_embedding = embed_with_hyde(routed.query)
    else:
        query_embedding = embed_query(routed.query)

    def run(window: str | None) -> list[dict]:
        return hybrid_search(
            routed.query, query_embedding, store,
            directory=directory, tags=tags, since=window, limit=limit, rerank=rerank,
            include_types=include_types, exclude_types=exclude_types,
            vector_weight=vector_weight,
            max_chunks_per_note=max_chunks_per_note,
        )

    results = run(effective_since)
    inferred_temporal = bool(routed.since and not since and not routed.since_explicit)
    if inferred_temporal and len(results) < limit:
        # Inferred relative windows ("last week", "recently") are relative to today;
        # prioritize recent hits without hiding older notes when the window is sparse.
        seen_keys = {(r["path"], r.get("chunk_index", 0)) for r in results}
        for hit in run(None):
            key = (hit["path"], hit.get("chunk_index", 0))
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(hit)
                if len(results) >= limit:
                    break
    return results


def _run_corrective_search(
    query: str,
    vault: Path,
    directory: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 20,
    rerank: bool = False,
    hyde: bool = False,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
    vector_weight: float | str | None = None,
    max_chunks_per_note: int = 1,
) -> list[dict]:
    """Routed search, retried with reformulated queries only when it finds nothing.

    A reformulation never replaces non-empty results: scores from different queries
    aren't comparable, and the reformulations drop words ("March and April?").
    """
    from alaya.index.corrective import filter_relevant, reformulate_query

    results = filter_relevant(_run_routed_search(
        query, vault, directory=directory, tags=tags, since=since, limit=limit, rerank=rerank, hyde=hyde,
        include_types=include_types, exclude_types=exclude_types, vector_weight=vector_weight,
        max_chunks_per_note=max_chunks_per_note,
    ))
    if results:
        return results
    for alt_query in reformulate_query(query):
        logger.debug("Corrective RAG retry with: %r", alt_query)
        alt_results = filter_relevant(_run_routed_search(
            alt_query, vault, directory=directory, tags=tags, since=since, limit=limit, rerank=rerank, hyde=hyde,
            include_types=include_types, exclude_types=exclude_types, vector_weight=vector_weight,
            max_chunks_per_note=max_chunks_per_note,
        ))
        if alt_results:
            return alt_results
    return results


def _run_similarity_search(query: str, vault: Path, limit: int = 20) -> list[dict]:
    """Nearest notes by embedding, with similarity scores a caller can threshold
    (smart_capture's _find_matching_note). Hybrid scores are RRF ranks and can't be."""
    from alaya.index.embedder import embed_query
    from alaya.index.store import get_store, vector_search

    return vector_search(embed_query(query), get_store(vault), limit=limit)


SNIPPET_CHARS = 240


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """One-line, table-safe excerpt of a chunk so a hit can ground an answer without get_note."""
    from alaya.index.contextual import strip_context_prefix

    flat = " ".join(strip_context_prefix(text).split()).replace("|", "\\|")
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "…"


def search_notes(
    query: str,
    vault: Path,
    directory: str | None = None,
    tags: list[str] | None = None,
    since: str | None = None,
    limit: int = 20,
    rerank: bool = False,
    graph_expand: bool = False,
    hyde: bool = False,
    include_types: list[str] | None = None,
    exclude_types: list[str] | None = None,
    backend=None,
    cache=None,
) -> str:
    """Search notes by keyword or semantic query. Returns a Markdown table.

    Indexed results carry a snippet of the matching chunk; use memory_recall
    for full chunk text under a token budget.

    Uses adaptive query routing when an index is available; falls back to
    backend keyword search otherwise.
    """
    if exclude_types is None and not include_types:
        exclude_types = DEFAULT_EXCLUDE_TYPES

    if _hybrid_search_available(vault):
        results = _run_corrective_search(
            query, vault, directory=directory, tags=tags, since=since, limit=limit, rerank=rerank, hyde=hyde,
            include_types=include_types, exclude_types=exclude_types,
        )
        if graph_expand and results:
            from alaya.backend.protocol import LinkResolution
            from alaya.index.graph_rag import expand_with_graph
            link_res = backend.config.link_resolution if backend else LinkResolution.TITLE
            results = expand_with_graph(results, vault, link_resolution=link_res, cache=cache)[:limit]
        if not results:
            return "No notes matching that query."
        rows = [
            f"| [[{r['title']}]] | `{r['path']}` | {r['score']:.3f} | {_snippet(r.get('text', ''))} |"
            for r in results
        ]
        header = "| Title | Path | Score | Snippet |\n|---|---|---|---|"
        return header + "\n" + "\n".join(rows)

    # Fallback: backend keyword search or zk CLI
    if backend:
        entries = backend.keyword_search(query, directory=directory, tags=tags, since=since, limit=limit)
        if not entries:
            return "No notes matching that query."
        rows = [f"| [[{e.title}]] | `{e.path}` | {e.date} |" for e in entries]
        header = "| Title | Path | Date |\n|---|---|---|"
        return header + "\n" + "\n".join(rows)

    # Legacy zk CLI fallback
    from alaya.zk import ZKError, _reject_flag, run_zk
    args = [
        "list",
        "--match", query,
        "--format", "{{path}}\t{{title}}\t{{format-date created '%Y-%m-%d'}}",
        "--limit", str(limit),
    ]
    if directory:
        args += ["--", _reject_flag(directory, "directory")]
    if tags:
        for tag in tags:
            args += ["--tag", _reject_flag(tag, "tag")]
    if since:
        args += ["--modified-after", _reject_flag(since, "since")]

    try:
        raw = run_zk(args, vault)
    except ZKError:
        return "No results found."

    if not raw:
        return "No notes matching that query."

    rows = []
    for line in raw.splitlines():
        parts = line.split("\t")
        path = parts[0] if len(parts) > 0 else ""
        title = parts[1] if len(parts) > 1 else ""
        date = parts[2] if len(parts) > 2 else ""
        rows.append(f"| [[{title}]] | `{path}` | {date} |")

    header = "| Title | Path | Date |\n|---|---|---|"
    return header + "\n" + "\n".join(rows)


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path, backend=None, cache=None) -> None:
    @mcp.tool(name="search_notes")
    def search_notes_tool(
        query: str,
        directory: str = "",
        tags: list[str] | None = None,
        since: str = "",
        limit: int = 20,
        rerank: bool = False,
        graph_expand: bool = False,
        hyde: bool = False,
        include_types: list[str] | None = None,
        exclude_types: list[str] | None = None,
        unbounded: bool = False,
    ) -> str:
        """Search notes by keyword or semantic query. Filter by directory, tags, or since date.

        Automatically routes queries to the best strategy:
        - Short exact terms use keyword (BM25) search
        - Questions use semantic (vector) search
        - Time-referenced queries extract date filters automatically
        - Mixed queries use full hybrid (vector + BM25 + RRF)

        Set rerank=True for higher precision (uses cross-encoder, adds latency).
        Set graph_expand=True to include wikilink-connected notes in results.
        Set hyde=True for semantic queries to blend the query with an LLM-generated
        hypothetical note excerpt when ALAYA_LLM_URL is configured (safe no-op otherwise).

        Agent scratch memory (frontmatter `type: agent-memory`) is excluded by
        default. Pass include_types=["agent-memory"] to search it explicitly.
        """
        return search_notes(
            query,
            vault,
            directory=directory or None,
            tags=tags or None,
            since=since or None,
            limit=limit,
            rerank=rerank,
            graph_expand=graph_expand,
            hyde=hyde,
            include_types=include_types or None,
            exclude_types=exclude_types,
            backend=backend,
            cache=cache,
        )
