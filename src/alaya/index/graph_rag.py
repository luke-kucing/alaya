"""Graph RAG: augment vector search results with wikilink graph traversal.

Traverses 1-hop links (both outgoing and incoming) from initial search results
to find related notes that pure vector similarity might miss.
"""
from __future__ import annotations

import logging
from pathlib import Path

from alaya.vault import (
    WIKILINK_RE as _WIKILINK_RE,  # noqa: F401 -- re-exported for callers/tests
    extract_wikilinks,
    iter_vault_md,
    parse_note,
    resolve_filename_links,
    stem_groups,
)
from alaya.backend.protocol import LinkResolution

logger = logging.getLogger(__name__)


def _build_link_index(
    vault: Path,
    link_resolution: LinkResolution = LinkResolution.TITLE,
    cache=None,
) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Build outgoing links and key->path lookup for the vault.

    Returns (outlinks, key_to_path) where:
    - outlinks[path] = set of linked keys (titles or filename stems)
    - key_to_path[key] = path
    """
    filename = link_resolution == LinkResolution.FILENAME
    outlinks: dict[str, set[str]] = {}
    key_to_path: dict[str, str] = {}

    if cache:
        for n in cache.iter_notes():
            key_to_path[n.stem if filename else (n.title or n.stem)] = n.path
            outlinks[n.path] = set(n.links if filename else n.outlinks)
    else:
        for md_file in iter_vault_md(vault):
            rel = str(md_file.relative_to(vault))
            try:
                content = md_file.read_text()
            except OSError:
                continue
            key_to_path[md_file.stem if filename else (parse_note(content).title or md_file.stem)] = rel
            outlinks[rel] = set(extract_wikilinks(content))

    if filename:
        # Obsidian: folder-qualified, case-insensitive; keys become rel paths
        outlinks = resolve_filename_links(outlinks, cache.stem_candidates if cache else stem_groups(outlinks))
        key_to_path = {p: p for p in outlinks}
    return outlinks, key_to_path


def _invert_links(outlinks: dict[str, set[str]], key_to_path: dict[str, str]) -> dict[str, set[str]]:
    """Build inlinks: for each path, which paths link TO it."""
    inlinks: dict[str, set[str]] = {}
    for src_path, targets in outlinks.items():
        for target_key in targets:
            target_path = key_to_path.get(target_key)
            if target_path:
                inlinks.setdefault(target_path, set()).add(src_path)
    return inlinks


def expand_with_graph(
    results: list[dict],
    vault: Path,
    max_expansion: int = 5,
    link_resolution: LinkResolution = LinkResolution.TITLE,
    cache=None,
) -> list[dict]:
    """Augment search results by traversing 1-hop wikilinks.

    For each result, finds notes that link to it (backlinks) and notes it
    links to (outlinks). Adds unique linked notes to the results with a
    decayed score.

    Args:
        results: initial search results with {path, title, directory, score, text}
        vault: vault root path
        max_expansion: max number of graph-discovered notes to add
        link_resolution: how wikilinks map to note files

    Returns:
        Combined results (original + graph-expanded), sorted by score.
    """
    if not results:
        return results

    outlinks, key_to_path = _build_link_index(vault, link_resolution, cache=cache)
    inlinks = _invert_links(outlinks, key_to_path)

    result_paths = {r["path"] for r in results}
    candidates: dict[str, float] = {}  # path -> score

    # For each search result, find linked notes
    for r in results:
        path = r["path"]
        base_score = r.get("score", 0.0)
        # Decay factor: graph-discovered notes get a fraction of the parent's score
        graph_score = base_score * 0.5

        # Outgoing links from this note
        for target_key in outlinks.get(path, set()):
            target_path = key_to_path.get(target_key)
            if target_path and target_path not in result_paths:
                candidates[target_path] = max(candidates.get(target_path, 0), graph_score)

        # Incoming links to this note
        for src_path in inlinks.get(path, set()):
            if src_path not in result_paths:
                candidates[src_path] = max(candidates.get(src_path, 0), graph_score)

    if not candidates:
        return results

    # Sort candidates by score and take top N
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)[:max_expansion]

    # Build result entries for graph-discovered notes
    path_to_key = {v: k for k, v in key_to_path.items()}
    expanded = []
    for path, score in sorted_candidates:
        title = Path(path).stem if link_resolution == LinkResolution.FILENAME else path_to_key.get(path, Path(path).stem)
        directory = path.split("/")[0] if "/" in path else ""
        expanded.append({
            "path": path,
            "title": title,
            "directory": directory,
            "score": round(score, 3),
            "text": "",  # no chunk text for graph-expanded results
        })

    combined = results + expanded
    combined.sort(key=lambda r: r.get("score", 0), reverse=True)
    return combined


def _ensure_graph_populated(vault: Path, graph_store) -> None:
    """Populate the SQLite graph lazily from vault Markdown if empty."""
    from alaya.index.graph_store import index_note_to_graph

    if graph_store.stats().get("nodes", 0) > 0:
        return
    for md_file in iter_vault_md(vault):
        rel = str(md_file.relative_to(vault))
        try:
            index_note_to_graph(rel, md_file.read_text(), graph_store)
        except OSError:
            continue


def _load_note_excerpt(vault: Path, rel_path: str, max_chars: int = 1600) -> str:
    """Read lead body text for a graph-discovered note (strips YAML frontmatter)."""
    try:
        raw = (vault / rel_path).read_text()
    except OSError:
        return ""
    note = parse_note(raw)
    body = note.body.strip() if note.body else raw.strip()
    return body[:max_chars]


def expand_with_bitemporal_graph(
    results: list[dict],
    vault: Path,
    *,
    query: str = "",
    max_expansion: int = 10,
    max_chapter: int | None = None,
    as_of: str | None = None,
    graph_store=None,
) -> list[dict]:
    """HippoRAG-2 style multi-hop time-gated PPR expansion returning real note text.

    Runs Personalized PageRank over the vault's bi-temporal ``GraphStore`` seeded
    from the top two retrieved note paths (weighted by retrieval score) and query
    terms, filtering future/superseded edges *before* traversal. Appends up to
    *max_expansion* newly discovered notes with real body text, scored below the
    top hit by the fourth root of their relative PPR mass, so 1- and 2-hop notes
    can outrank weak direct hits but never the top one.
    """
    if not results:
        return results

    from alaya.index.graph_store import get_graph_store

    store = graph_store if graph_store is not None else get_graph_store(vault)
    _ensure_graph_populated(vault, store)

    best: dict[str, float] = {}
    for r in results:
        best[r["path"]] = max(best.get(r["path"], 0.0), float(r.get("score", 0.0)))
    seed_paths = list(best)[:2]
    raw_top = max(best.values())
    seed_terms = [query] + [w for w in query.split() if len(w) >= 4] if query else None
    ppr_hits = store.ppr_search(
        seed_paths,
        seed_terms=seed_terms,
        # Seed mass follows retrieval score (HippoRAG-2): a lookalike second hit
        # well below the first no longer floods PPR with its own neighbours (#339).
        seed_weights=[best[p] / raw_top for p in seed_paths] if raw_top > 0 else None,
        max_chapter=max_chapter,
        as_of=as_of,
        limit=max(max_expansion * 3, 15),
    )
    if not ppr_hits:
        return results

    ppr_by_path = {h["path"]: float(h["score"]) for h in ppr_hits}
    top_ppr = max(ppr_by_path.values()) or 1.0
    top_score = raw_top or 1.0

    # Re-rank existing candidates with HippoRAG-2 PPR boost so 1-2 hop graph
    # neighbors connected to the top seeds rise ahead of unconnected decoys.
    updated: list[dict] = []
    existing_paths: set[str] = set()
    for r in results:
        existing_paths.add(r["path"])
        item = dict(r)
        ppr_val = ppr_by_path.get(r["path"], 0.0)
        if ppr_val > 0.0:
            norm_ppr = ppr_val / top_ppr
            item["score"] = round(float(item.get("score", 0.0)) + top_score * 0.45 * norm_ppr, 4)
            item["via_graph"] = True
        updated.append(item)

    expanded: list[dict] = []
    for hit in ppr_hits:
        path = hit["path"]
        if path in existing_paths:
            continue
        if len(expanded) >= max_expansion:
            break
        text = _load_note_excerpt(vault, path)
        if not text:
            continue
        directory = path.split("/")[0] if "/" in path else ""
        # PPR mass falls ~3x per hop; the 4th root keeps a 2-hop note within reach
        # of the top 10 instead of below every direct hit (#339).
        scaled_score = round(top_score * 0.85 * (float(hit["score"]) / top_ppr) ** 0.25, 4)
        expanded.append({
            "path": path,
            "title": hit["title"],
            "directory": directory,
            "score": scaled_score,
            "chunk_index": 0,
            "text": text,
            "via_graph": True,
        })

    combined = updated + expanded
    combined.sort(key=lambda r: float(r.get("score", 0.0)), reverse=True)
    return combined
