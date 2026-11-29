"""Graph tool: vault_graph."""
import json
import re
from collections import Counter
from pathlib import Path

from fastmcp import FastMCP
from alaya.vault import parse_note
from alaya.vault import iter_vault_md as _iter_vault_md
from alaya.backend.protocol import LinkResolution

# Matches [[Title]] and [[Title|alias]]
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|[^\]]+)?\]\]")


def _build_key_to_path(
    nodes: dict[str, dict],
    link_resolution: LinkResolution,
) -> dict[str, str]:
    """Build a wikilink-key -> path lookup based on resolution strategy."""
    if link_resolution == LinkResolution.FILENAME:
        return {Path(path).stem: path for path, meta in nodes.items()}
    # Default: title-based (zk)
    return {meta["title"]: path for path, meta in nodes.items()}


def vault_graph(
    vault: Path,
    directory: str = "",
    max_nodes: int = 200,
    link_resolution: LinkResolution = LinkResolution.TITLE,
    cache=None,
) -> str:
    """Return the vault's wikilink graph as JSON.

    Includes node count, edge count, orphan notes (nothing links to them),
    and hub notes (most linked-to). Useful for understanding knowledge topology.
    """
    nodes: dict[str, dict] = {}  # rel_path -> metadata
    edges: list[tuple[str, str]] = []  # (source_path, target_key)

    if cache:
        for n in cache.iter_notes():
            if directory and not n.path.startswith(directory.rstrip("/") + "/"):
                continue
            if len(nodes) >= max_nodes:
                break
            top_dir = n.path.split("/")[0] if "/" in n.path else ""
            nodes[n.path] = {"title": n.title, "tags": n.tags, "directory": top_dir}
            for link in n.outlinks:
                edges.append((n.path, link))
    else:
        for md_file in _iter_vault_md(vault):
            rel = str(md_file.relative_to(vault))

            if directory and not rel.startswith(directory.rstrip("/") + "/"):
                continue
            if len(nodes) >= max_nodes:
                break

            try:
                content = md_file.read_text()
            except OSError:
                continue

            note = parse_note(content)
            top_dir = rel.split("/")[0] if "/" in rel else ""
            nodes[rel] = {
                "title": note.title or md_file.stem,
                "tags": note.tags,
                "directory": top_dir,
            }

            for match in _WIKILINK_RE.finditer(content):
                edges.append((rel, match.group(1).strip()))

    # Build key -> path lookup based on link resolution strategy
    key_to_path = _build_key_to_path(nodes, link_resolution)

    # Resolve edges to paths where possible; count in-links per node
    inlink_counts: Counter = Counter()
    resolved_edges = []
    for src, target_key in edges:
        target_path = key_to_path.get(target_key)
        resolved_edges.append({"source": src, "target": target_path or target_key})
        if target_path:
            inlink_counts[target_path] += 1

    # Orphans: notes with zero inlinks AND zero outlinks to known nodes
    outlink_to_known = {src for src, target_key in edges if key_to_path.get(target_key)}
    orphans = [
        path for path in nodes
        if inlink_counts[path] == 0 and path not in outlink_to_known
    ]

    # Hubs: top 10 most linked-to
    hubs = [
        {"path": path, "title": nodes[path]["title"], "inlinks": count}
        for path, count in inlink_counts.most_common(10)
        if path in nodes
    ]

    truncated = len(nodes) >= max_nodes

    return json.dumps({
        "node_count": len(nodes),
        "edge_count": len(resolved_edges),
        "orphan_count": len(orphans),
        "orphans": orphans[:20],
        "hubs": hubs,
        "truncated": truncated,
    }, indent=2)


def graph_query(
    target: str,
    vault: Path,
    *,
    hops: int = 2,
    max_chapter: int | None = None,
    as_of: str | None = None,
    limit: int = 50,
) -> str:
    """Query the bi-temporal knowledge graph neighborhood around a note path or entity."""
    from alaya.index.graph_rag import _ensure_graph_populated
    from alaya.index.graph_store import get_graph_store

    if hops <= 0 or hops > 4:
        raise ValueError("hops must be between 1 and 4")
    if max_chapter is not None and max_chapter < 0:
        raise ValueError("max_chapter must be non-negative")

    store = get_graph_store(vault)
    _ensure_graph_populated(vault, store)
    edges = store.neighbors(
        target, hops=hops, max_chapter=max_chapter, as_of=as_of or None, limit=limit,
    )
    return json.dumps({
        "target": target,
        "hops": hops,
        "max_chapter": max_chapter,
        "as_of": as_of or None,
        "edge_count": len(edges),
        "edges": edges,
        "graph_stats": store.stats(),
    }, indent=2)


def graph_add_relations(
    source_path: str,
    relations: list[dict],
    vault: Path,
) -> str:
    """Persist typed bi-temporal relations into a note's frontmatter and graph index.

    Each relation dict requires ``src``, ``relation``, and ``dst``, and may include
    ``valid_from``, ``valid_to``, ``valid_from_chapter``, ``valid_to_chapter``,
    ``revealed_at_chapter``, and ``confidence``.
    """
    import yaml

    from alaya.index.graph_store import _FM_RE, get_graph_store, index_note_to_graph
    from alaya.tools._locks import atomic_write
    from alaya.vault import resolve_note_path

    if not relations:
        raise ValueError("relations must be a non-empty list")
    cleaned: list[dict] = []
    for item in relations:
        if not isinstance(item, dict) or not (item.get("src") and item.get("relation") and item.get("dst")):
            raise ValueError("Each relation must be a dict with 'src', 'relation', and 'dst'")
        cleaned.append(dict(item))

    note_file = resolve_note_path(source_path, vault)
    if not note_file.exists():
        raise FileNotFoundError(f"Note not found: {source_path}")

    rel_path = str(note_file.relative_to(vault.resolve()))
    content = note_file.read_text()
    match = _FM_RE.match(content)
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
        body = content[match.end():]
    else:
        meta = {}
        body = content

    existing = meta.get("relations")
    if not isinstance(existing, list):
        existing = []
    # Deduplicate exact (src, relation, dst, valid_from, valid_to) entries
    seen = {
        (r.get("src"), r.get("relation"), r.get("dst"), r.get("valid_from"), r.get("valid_to"))
        for r in existing
        if isinstance(r, dict)
    }
    added = 0
    for item in cleaned:
        sig = (item.get("src"), item.get("relation"), item.get("dst"), item.get("valid_from"), item.get("valid_to"))
        if sig not in seen:
            existing.append(item)
            seen.add(sig)
            added += 1
    meta["relations"] = existing

    fm_text = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    updated = f"---\n{fm_text}\n---\n\n{body.lstrip()}"
    atomic_write(note_file, updated)

    graph_store = get_graph_store(vault)
    index_note_to_graph(rel_path, updated, graph_store)
    return json.dumps({
        "source_path": rel_path,
        "added": added,
        "total_relations": len(existing),
        "graph_stats": graph_store.stats(),
    }, indent=2)


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path, backend=None, cache=None) -> None:
    _link_res = backend.config.link_resolution if backend else LinkResolution.TITLE

    @mcp.tool(name="vault_graph")
    def vault_graph_tool(
        directory: str = "", max_nodes: int = 200, unbounded: bool = False
    ) -> str:
        """Return the vault's wikilink graph as JSON. Finds orphan notes and hub topics.

        directory: limit to notes under this directory (optional).
        unbounded: bypass the output cap (optional).
        max_nodes: cap on nodes scanned (default 200).
        """
        return vault_graph(vault, directory=directory, max_nodes=max_nodes, link_resolution=_link_res, cache=cache)

    @mcp.tool(name="graph_query")
    def graph_query_tool(
        target: str,
        hops: int = 2,
        max_chapter: int | None = None,
        as_of: str = "",
        limit: int = 50,
    ) -> str:
        """Query the bi-temporal knowledge graph around a note path or entity.

        Traverses wikilinks, tags, supersessions, and typed entity relations up to
        hops (1-4), enforcing max_chapter and as_of (YYYY-MM-DD) temporal gates.
        """
        from alaya.errors import INVALID_ARGUMENT, error

        try:
            return graph_query(
                target, vault, hops=hops, max_chapter=max_chapter,
                as_of=as_of or None, limit=limit,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="graph_add_relations")
    def graph_add_relations_tool(source_path: str, relations: list[dict]) -> str:
        """Persist typed bi-temporal relations into a note's frontmatter and graph index.

        Each relation dict needs src, relation, dst, and optional valid_from,
        valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter, confidence.
        """
        from alaya.errors import INVALID_ARGUMENT, NOT_FOUND, error

        try:
            return graph_add_relations(source_path, relations, vault)
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))
