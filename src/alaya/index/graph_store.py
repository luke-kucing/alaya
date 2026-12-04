"""Markdown-native bi-temporal knowledge graph store with HippoRAG-2 time-gated PPR.

Implements ``alaya.index.protocols.GraphStore`` backed by embedded SQLite
(``.zk/graph.db`` or ``.obsidian/graph.db`` — disposable and rebuildable from
vault Markdown files).

Every edge carries optional bi-temporal validity (``valid_from``, ``valid_to``
ISO dates) and chapter-reveal validity (``valid_from_chapter``,
``valid_to_chapter``, ``revealed_at_chapter``). Temporal and reveal gates are
applied *before* graph traversal so future/superseded facts never leak through
multi-hop Personalized PageRank.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from alaya.vault import (
    extract_wikilinks,
    parse_frontmatter,
    pick_wikilink_path,
    stem_groups,
    wikilink_stem,
)

logger = logging.getLogger(__name__)

_INLINE_TAG_RE = re.compile(r"(?<!\w)#([A-Za-z][A-Za-z0-9_/-]*)")


def _norm_key(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _parse_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    s = str(val).strip().lower()
    if not s or s in {"null", "none", "~"}:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _parse_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "~"}:
        return None
    return s


def extract_note_graph_data(rel_path: str, content: str) -> dict[str, Any]:
    """Extract wikilinks, tags, entities, relations, supersessions, and temporal bounds from Markdown."""
    meta, body = parse_frontmatter(content)
    title = _parse_str(meta.get("title")) or Path(rel_path).stem

    # Wikilinks across body
    links: list[str] = []
    seen_links: set[str] = set()
    for target in extract_wikilinks(body):
        if target not in seen_links:
            seen_links.add(target)
            links.append(target)

    # Tags from frontmatter + inline #tags
    tags: list[str] = []
    seen_tags: set[str] = set()
    raw_tags = meta.get("tags") or []
    if isinstance(raw_tags, str):
        raw_tags = [t.strip() for t in raw_tags.split(",")]
    for t in raw_tags:
        cleaned = str(t).strip().lstrip("#")
        if cleaned and cleaned not in seen_tags:
            seen_tags.add(cleaned)
            tags.append(cleaned)
    for m in _INLINE_TAG_RE.finditer(body):
        cleaned = m.group(1).strip()
        if cleaned and cleaned not in seen_tags:
            seen_tags.add(cleaned)
            tags.append(cleaned)

    # Supersedes list
    raw_sup = meta.get("supersedes") or []
    if isinstance(raw_sup, str):
        raw_sup = [raw_sup]
    supersedes = [
        str(s).strip().removeprefix("[[").removesuffix("]]").strip()
        for s in raw_sup
        if str(s).strip()
    ]

    # Temporal / chapter bounds
    valid_from = _parse_str(meta.get("valid_from")) or _parse_str(meta.get("date"))
    valid_to = _parse_str(meta.get("valid_to"))
    valid_from_chapter = _parse_int(meta.get("valid_from_chapter"))
    valid_to_chapter = _parse_int(meta.get("valid_to_chapter"))
    revealed_at_chapter = _parse_int(meta.get("revealed_at_chapter"))
    source_chapter = _parse_int(meta.get("source_chapter"))
    if source_chapter is not None:
        if revealed_at_chapter is None or source_chapter > revealed_at_chapter:
            revealed_at_chapter = source_chapter

    # Optional structured entities and relations in frontmatter
    relations: list[dict[str, Any]] = []
    raw_entities = meta.get("entities") or []
    if isinstance(raw_entities, str):
        raw_entities = [raw_entities]
    for ent in raw_entities:
        ent_name = str(ent).strip().removeprefix("[[").removesuffix("]]").strip()
        if ent_name:
            relations.append({
                "src": f"note:{rel_path}",
                "relation": "mentions",
                "dst": f"entity:{_norm_key(ent_name)}",
                "dst_label": ent_name,
            })

    raw_rels = meta.get("relations") or []
    if isinstance(raw_rels, list):
        for item in raw_rels:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                relations.append({
                    "src": str(item[0]).strip(),
                    "relation": str(item[1]).strip(),
                    "dst": str(item[2]).strip(),
                })
            elif isinstance(item, dict) and item.get("src") and item.get("relation") and item.get("dst"):
                relations.append(dict(item))

    return {
        "title": title,
        "links": links,
        "tags": tags,
        "supersedes": supersedes,
        "relations": relations,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "valid_from_chapter": valid_from_chapter,
        "valid_to_chapter": valid_to_chapter,
        "revealed_at_chapter": revealed_at_chapter,
    }


def _edge_visible(
    row: tuple[Any, ...],
    *,
    max_chapter: int | None = None,
    as_of: str | None = None,
) -> bool:
    """Return True if an edge tuple is visible under (max_chapter, as_of) bounds."""
    valid_from, valid_to, vf_ch, vt_ch, rev_ch = row
    if max_chapter is not None:
        if rev_ch is not None and rev_ch > max_chapter:
            return False
        if vf_ch is not None and vf_ch > max_chapter:
            return False
        if vt_ch is not None and vt_ch <= max_chapter:
            return False
    if as_of is not None:
        if valid_from and valid_from > as_of:
            return False
        if valid_to and valid_to <= as_of:
            return False
    return True


def _normalize_node_ref(ref: str, default_kind: str = "entity") -> tuple[str, str, str]:
    """Convert a raw node reference into ``(node_id, kind, label)``."""
    raw = ref.strip()
    if raw.startswith("note:"):
        path = raw[5:]
        return raw, "note", Path(path).stem
    if raw.startswith("entity:"):
        key = _norm_key(raw[7:])
        return f"entity:{key}", "entity", raw[7:].strip()
    if raw.startswith("tag:"):
        key = _norm_key(raw[4:])
        return f"tag:{key}", "tag", raw[4:].strip()
    if raw.startswith("link:"):
        key = _norm_key(raw[5:])
        return f"link:{key}", "link", raw[5:].strip()
    if raw.endswith(".md"):
        return f"note:{raw}", "note", Path(raw).stem
    key = _norm_key(raw)
    return f"{default_kind}:{key}", default_kind, raw


def _note_index(nodes: dict[str, dict[str, Any]]) -> tuple[dict[str, str], Any]:
    """Map normalized labels/stems/paths to note node ids, plus ``pick(target)``.

    ``pick`` resolves a wikilink target to a note id with Obsidian rules when several
    notes share its stem (folder-suffix match, else shortest path); None otherwise (#340).
    """
    label_to_note: dict[str, str] = {}
    paths: list[str] = []
    for nid, info in nodes.items():
        if info["kind"] == "note" and info["path"]:
            path = info["path"]
            paths.append(path)
            label_to_note[_norm_key(info["label"])] = nid
            label_to_note[_norm_key(Path(path).stem)] = nid
            label_to_note[_norm_key(path)] = nid
            label_to_note[_norm_key(str(Path(path).with_suffix("")))] = nid
    candidates_for = stem_groups([p for p in paths if p.endswith(".md")])

    def pick(target: str) -> str | None:
        cands = candidates_for(wikilink_stem(target))
        chosen = pick_wikilink_path(target, cands) if len(cands) > 1 else None
        return f"note:{chosen}" if chosen and f"note:{chosen}" in nodes else None

    return label_to_note, pick


class SqliteGraphStore:
    """Embedded SQLite bi-temporal knowledge graph with NumPy Personalized PageRank."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        if not self._initialized:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    path TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS edges (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    src TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    valid_from TEXT,
                    valid_to TEXT,
                    valid_from_chapter INTEGER,
                    valid_to_chapter INTEGER,
                    revealed_at_chapter INTEGER,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    weight REAL NOT NULL DEFAULT 1.0
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_path)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_nodes_kind ON nodes(kind)")
            conn.commit()
            self._initialized = True
        return conn

    def _upsert_node_locked(
        self,
        conn: sqlite3.Connection,
        node_id: str,
        kind: str,
        label: str,
        path: str | None = None,
        metadata: dict[str, Any] | None = None,
        own: bool = False,
    ) -> None:
        """Insert a node. Only a note's own upsert (own=True) may replace label/metadata;
        a reference (link, supersedes, relation) must not clobber the real title (#279)."""
        sql = (
            "INSERT INTO nodes (id, kind, label, path, metadata) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET label = excluded.label, "
            "path = COALESCE(excluded.path, nodes.path), metadata = excluded.metadata"
        ) if own else (
            "INSERT INTO nodes (id, kind, label, path, metadata) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET path = COALESCE(nodes.path, excluded.path)"
        )
        conn.execute(sql, (node_id, kind, label, path, json.dumps(metadata or {})))

    def upsert_note_graph(
        self,
        path: str,
        *,
        title: str,
        links: list[str] | None = None,
        tags: list[str] | None = None,
        supersedes: list[str] | None = None,
        relations: list[dict[str, Any]] | None = None,
        valid_from: str | None = None,
        valid_to: str | None = None,
        valid_from_chapter: int | None = None,
        valid_to_chapter: int | None = None,
        revealed_at_chapter: int | None = None,
    ) -> None:
        note_id = f"note:{path}"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM edges WHERE source_path = ?", (path,))
                self._upsert_node_locked(
                    conn,
                    note_id,
                    "note",
                    title or Path(path).stem,
                    path=path,
                    metadata={
                        "stem": Path(path).stem,
                        "valid_from": valid_from,
                        "valid_to": valid_to,
                        "valid_from_chapter": valid_from_chapter,
                        "valid_to_chapter": valid_to_chapter,
                        "revealed_at_chapter": revealed_at_chapter,
                    },
                    own=True,
                )

                edge_rows: list[tuple[Any, ...]] = []
                for target in links or []:
                    target_id = f"link:{_norm_key(target)}"
                    self._upsert_node_locked(conn, target_id, "link", target)
                    edge_rows.append((
                        note_id, "links_to", target_id, path,
                        valid_from, valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                        1.0, 1.0,
                    ))

                for tag in tags or []:
                    tag_id = f"tag:{_norm_key(tag)}"
                    self._upsert_node_locked(conn, tag_id, "tag", tag)
                    edge_rows.append((
                        note_id, "tagged", tag_id, path,
                        valid_from, valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                        1.0, 0.35,  # lower weight than direct wikilinks/entities to avoid tag hubs dominating
                    ))

                for old in supersedes or []:
                    old_id = f"note:{old}" if old.endswith(".md") else f"link:{_norm_key(old)}"
                    self._upsert_node_locked(conn, old_id, "note" if old.endswith(".md") else "link", old)
                    edge_rows.append((
                        note_id, "supersedes", old_id, path,
                        valid_from, valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                        1.0, 0.5,
                    ))

                for rel in relations or []:
                    src_id, src_kind, src_label = _normalize_node_ref(str(rel["src"]))
                    dst_id, dst_kind, dst_label = _normalize_node_ref(str(rel["dst"]))
                    src_label = str(rel.get("src_label") or src_label)
                    dst_label = str(rel.get("dst_label") or dst_label)
                    self._upsert_node_locked(
                        conn, src_id, src_kind, src_label,
                        path=src_id[5:] if src_kind == "note" else None,
                    )
                    self._upsert_node_locked(
                        conn, dst_id, dst_kind, dst_label,
                        path=dst_id[5:] if dst_kind == "note" else None,
                    )
                    edge_rows.append((
                        src_id,
                        str(rel["relation"]).strip(),
                        dst_id,
                        path,
                        _parse_str(rel.get("valid_from")) or valid_from,
                        _parse_str(rel.get("valid_to")) or valid_to,
                        _parse_int(rel.get("valid_from_chapter")) if "valid_from_chapter" in rel else valid_from_chapter,
                        _parse_int(rel.get("valid_to_chapter")) if "valid_to_chapter" in rel else valid_to_chapter,
                        _parse_int(rel.get("revealed_at_chapter")) if "revealed_at_chapter" in rel else revealed_at_chapter,
                        float(rel.get("confidence", 1.0)),
                        float(rel.get("weight", 1.0)),
                    ))
                    # Connect non-note entities back to the provenance note so HippoRAG-2 PPR
                    # flows between passages and entity nodes seamlessly.
                    if src_kind == "entity":
                        edge_rows.append((
                            note_id, "mentions", src_id, path,
                            valid_from, valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                            1.0, 0.9,
                        ))
                    if dst_kind == "entity" and src_id != note_id:
                        edge_rows.append((
                            note_id, "mentions", dst_id, path,
                            valid_from, valid_to, valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                            1.0, 0.9,
                        ))

                if edge_rows:
                    conn.executemany(
                        """
                        INSERT INTO edges (
                            src, relation, dst, source_path,
                            valid_from, valid_to,
                            valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                            confidence, weight
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        edge_rows,
                    )
                conn.commit()
            finally:
                conn.close()

    def delete_note(self, path: str) -> None:
        note_id = f"note:{path}"
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM edges WHERE source_path = ?", (path,))
                conn.execute("DELETE FROM nodes WHERE id = ?", (note_id,))
                conn.commit()
            finally:
                conn.close()

    def add_relations(self, source_path: str, relations: list[dict[str, Any]]) -> int:
        if not relations:
            return 0
        note_id = f"note:{source_path}"
        with self._lock:
            conn = self._connect()
            try:
                self._upsert_node_locked(conn, note_id, "note", Path(source_path).stem, path=source_path)
                rows: list[tuple[Any, ...]] = []
                for rel in relations:
                    src_id, src_kind, src_label = _normalize_node_ref(str(rel["src"]))
                    dst_id, dst_kind, dst_label = _normalize_node_ref(str(rel["dst"]))
                    self._upsert_node_locked(
                        conn, src_id, src_kind, str(rel.get("src_label") or src_label),
                        path=src_id[5:] if src_kind == "note" else None,
                    )
                    self._upsert_node_locked(
                        conn, dst_id, dst_kind, str(rel.get("dst_label") or dst_label),
                        path=dst_id[5:] if dst_kind == "note" else None,
                    )
                    vf = _parse_str(rel.get("valid_from"))
                    vt = _parse_str(rel.get("valid_to"))
                    vfc = _parse_int(rel.get("valid_from_chapter"))
                    vtc = _parse_int(rel.get("valid_to_chapter"))
                    rc = _parse_int(rel.get("revealed_at_chapter"))
                    conf = float(rel.get("confidence", 1.0))
                    wt = float(rel.get("weight", 1.0))
                    rows.append((src_id, str(rel["relation"]).strip(), dst_id, source_path, vf, vt, vfc, vtc, rc, conf, wt))
                    if src_kind == "entity":
                        rows.append((note_id, "mentions", src_id, source_path, vf, vt, vfc, vtc, rc, conf, 0.9))
                    if dst_kind == "entity" and src_id != note_id:
                        rows.append((note_id, "mentions", dst_id, source_path, vf, vt, vfc, vtc, rc, conf, 0.9))
                conn.executemany(
                    """
                    INSERT INTO edges (
                        src, relation, dst, source_path,
                        valid_from, valid_to,
                        valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                        confidence, weight
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
                conn.commit()
                return len(relations)
            finally:
                conn.close()

    def invalidate_edge(
        self,
        src: str,
        relation: str,
        dst: str,
        *,
        valid_to: str | None = None,
        valid_to_chapter: int | None = None,
    ) -> int:
        src_id, _, _ = _normalize_node_ref(src)
        dst_id, _, _ = _normalize_node_ref(dst)
        with self._lock:
            conn = self._connect()
            try:
                cur = conn.execute(
                    """
                    UPDATE edges
                    SET valid_to = COALESCE(?, valid_to),
                        valid_to_chapter = COALESCE(?, valid_to_chapter)
                    WHERE src = ? AND relation = ? AND dst = ?
                    """,
                    (valid_to, valid_to_chapter, src_id, relation.strip(), dst_id),
                )
                conn.commit()
                return int(cur.rowcount)
            finally:
                conn.close()

    def _load_resolved_graph(
        self,
        *,
        max_chapter: int | None = None,
        as_of: str | None = None,
    ) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str, str, str, float]]]:
        """Load nodes and time-gated edges with ``link:`` targets resolved to ``note:`` nodes."""
        with self._lock:
            conn = self._connect()
            try:
                node_rows = conn.execute("SELECT id, kind, label, path, metadata FROM nodes").fetchall()
                edge_rows = conn.execute(
                    """
                    SELECT src, relation, dst, source_path,
                           valid_from, valid_to,
                           valid_from_chapter, valid_to_chapter, revealed_at_chapter,
                           confidence, weight
                    FROM edges
                    """
                ).fetchall()
            finally:
                conn.close()

        nodes: dict[str, dict[str, Any]] = {}
        for nid, kind, label, path, raw_meta in node_rows:
            meta = json.loads(raw_meta) if raw_meta else {}
            nodes[nid] = {"id": nid, "kind": kind, "label": label, "path": path, "metadata": meta}
        label_to_note, pick = _note_index(nodes)

        def resolve(nid: str) -> str:
            if nid.startswith("link:"):
                label = nodes.get(nid, {}).get("label") or nid[5:]
                return pick(label) or label_to_note.get(nid[5:], nid)
            if nid.startswith("entity:"):
                return label_to_note.get(nid[7:], nid)
            return nid

        visible_edges: list[tuple[str, str, str, str, float]] = []
        for row in edge_rows:
            src, rel, dst, source_path, vf, vt, vfc, vtc, rc, conf, wt = row
            if not _edge_visible((vf, vt, vfc, vtc, rc), max_chapter=max_chapter, as_of=as_of):
                continue
            r_src = resolve(src)
            r_dst = resolve(dst)
            if r_src == r_dst:
                continue
            # Also honor note-level temporal metadata on target note nodes.
            dst_node = nodes.get(r_dst)
            if dst_node and dst_node["kind"] == "note":
                dm = dst_node["metadata"]
                if not _edge_visible(
                    (
                        dm.get("valid_from"),
                        dm.get("valid_to"),
                        dm.get("valid_from_chapter"),
                        dm.get("valid_to_chapter"),
                        dm.get("revealed_at_chapter"),
                    ),
                    max_chapter=max_chapter,
                    as_of=as_of,
                ):
                    continue
            visible_edges.append((r_src, rel, r_dst, source_path, max(0.01, float(conf) * float(wt))))

        return nodes, visible_edges

    def neighbors(
        self,
        node_id: str,
        *,
        hops: int = 1,
        max_chapter: int | None = None,
        as_of: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        nodes, edges = self._load_resolved_graph(max_chapter=max_chapter, as_of=as_of)
        # Resolve flexible target input: path, title, entity name, or canonical id.
        # Prefer the canonical note: node when an entity/link shares a note's label/stem,
        # matching _load_resolved_graph's edge canonicalization.
        label_to_note, pick = _note_index(nodes)

        start = node_id
        if start not in nodes:
            cand, _, _ = _normalize_node_ref(node_id)
            if cand in nodes:
                start = cand
            else:
                norm = _norm_key(node_id)
                if pick(node_id) or norm in label_to_note:
                    start = pick(node_id) or label_to_note[norm]
                else:
                    for nid, info in nodes.items():
                        if _norm_key(info["label"]) == norm or (info["path"] and _norm_key(info["path"]) == norm):
                            start = nid
                            break
        if start.startswith("entity:"):
            start = label_to_note.get(start[7:], start)
        elif start.startswith("link:"):
            label = nodes.get(start, {}).get("label") or start[5:]
            start = pick(label) or label_to_note.get(start[5:], start)
        if start not in nodes:
            return []

        adj: dict[str, list[tuple[str, str, str, str, float]]] = {}
        for e in edges:
            src, rel, dst, sp, wt = e
            adj.setdefault(src, []).append((src, rel, dst, sp, wt))
            adj.setdefault(dst, []).append((src, rel, dst, sp, wt))

        visited = {start}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        out: list[dict[str, Any]] = []
        seen_edges: set[tuple[str, str, str]] = set()

        while queue and len(out) < limit:
            curr, depth = queue.popleft()
            if depth >= max(1, hops):
                continue
            for src, rel, dst, sp, wt in adj.get(curr, []):
                ekey = (src, rel, dst)
                if ekey not in seen_edges:
                    seen_edges.add(ekey)
                    out.append({
                        "hop": depth + 1,
                        "src": src,
                        "src_label": nodes.get(src, {}).get("label", src),
                        "relation": rel,
                        "dst": dst,
                        "dst_label": nodes.get(dst, {}).get("label", dst),
                        "source_path": sp,
                        "weight": round(wt, 3),
                    })
                    if len(out) >= limit:
                        break
                nxt = dst if src == curr else src
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, depth + 1))
        return out

    def ppr_search(
        self,
        seed_paths: list[str],
        *,
        seed_terms: list[str] | None = None,
        seed_weights: list[float] | None = None,
        max_chapter: int | None = None,
        as_of: str | None = None,
        limit: int = 10,
        damping: float = 0.85,
        iterations: int = 20,
    ) -> list[dict[str, Any]]:
        """HippoRAG-2 style time-gated Personalized PageRank returning ranked note paths.

        *seed_weights* (one per seed path, e.g. retrieval scores) sets each seed's
        share of the restart mass; without it, mass decays gently with seed rank.
        """
        nodes, edges = self._load_resolved_graph(max_chapter=max_chapter, as_of=as_of)
        if not edges:
            return []

        active_ids = sorted({e[0] for e in edges} | {e[2] for e in edges})
        id_to_idx = {nid: i for i, nid in enumerate(active_ids)}
        n = len(active_ids)

        # Build seed personalization vector v
        v = np.zeros(n, dtype=np.float64)
        seed_note_ids = {f"note:{p}" for p in seed_paths}
        for rank, path in enumerate(seed_paths):
            nid = f"note:{path}"
            if nid in id_to_idx:
                # Top-ranked retrieval hits carry more seed mass
                v[id_to_idx[nid]] += seed_weights[rank] if seed_weights else 1.0 / (1.0 + 0.25 * rank)

        if seed_terms:
            norm_terms = [_norm_key(t) for t in seed_terms if len(t.strip()) >= 3]
            for nid in active_ids:
                info = nodes.get(nid)
                if not info or info["kind"] not in {"entity", "tag"}:
                    continue
                lbl = _norm_key(info["label"])
                if any(lbl == t or (len(lbl) >= 4 and lbl in t) for t in norm_terms):
                    v[id_to_idx[nid]] += 0.75

        total_seed = float(v.sum())
        if total_seed <= 0.0:
            return []
        v /= total_seed

        # Build column-stochastic transition list (sparse COO arrays in pure NumPy)
        src_idx = []
        dst_idx = []
        weights = []
        out_weight = np.zeros(n, dtype=np.float64)
        for src, _rel, dst, _sp, wt in edges:
            i, j = id_to_idx[src], id_to_idx[dst]
            # Bidirectional flow (HippoRAG-2 passage <-> entity <-> passage)
            src_idx.extend((i, j))
            dst_idx.extend((j, i))
            weights.extend((wt, wt))
            out_weight[i] += wt
            out_weight[j] += wt

        src_arr = np.asarray(src_idx, dtype=np.int64)
        dst_arr = np.asarray(dst_idx, dtype=np.int64)
        prob_arr = np.asarray(weights, dtype=np.float64) / out_weight[src_arr]

        p = v.copy()
        for _ in range(iterations):
            nxt = (1.0 - damping) * v
            np.add.at(nxt, dst_arr, damping * p[src_arr] * prob_arr)
            if float(np.abs(nxt - p).sum()) < 1e-6:
                p = nxt
                break
            p = nxt

        # Rank non-seed note nodes by stationary PPR mass
        scored_notes: list[dict[str, Any]] = []
        for i, nid in enumerate(active_ids):
            if nid in seed_note_ids:
                continue
            info = nodes.get(nid)
            if not info or info["kind"] != "note" or not info["path"]:
                continue
            score = float(p[i])
            if score <= 0.0:
                continue
            scored_notes.append({
                "path": info["path"],
                "title": info["label"],
                "score": score,
            })

        scored_notes.sort(key=lambda item: item["score"], reverse=True)
        return scored_notes[:limit]

    def stats(self) -> dict[str, int]:
        with self._lock:
            conn = self._connect()
            try:
                node_count = int(conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0])
                edge_count = int(conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
                entity_count = int(conn.execute("SELECT COUNT(*) FROM nodes WHERE kind = 'entity'").fetchone()[0])
                return {
                    "nodes": node_count,
                    "edges": edge_count,
                    "entities": entity_count,
                }
            finally:
                conn.close()

    def clear(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM edges")
                conn.execute("DELETE FROM nodes")
                conn.commit()
            finally:
                conn.close()


def index_note_to_graph(rel_path: str, content: str, graph_store: Any) -> None:
    """Parse *content* and upsert its wikilinks, tags, entities, and temporal edges into *graph_store*."""
    data = extract_note_graph_data(rel_path, content)
    graph_store.upsert_note_graph(rel_path, **data)


_graph_cache: dict[Path, Any] = {}
_graph_lock = threading.Lock()
_graph_backends: dict[str, Any] = {}


def register_graph_backend(name: str, factory: Any) -> None:
    """Register a custom ``GraphStore`` factory callable ``(db_path: Path) -> GraphStore``."""
    _graph_backends[name.strip().lower()] = factory


def get_graph_store(vault: Path, data_dir: Path | None = None) -> Any:
    """Return the vault's active ``GraphStore`` singleton (default: embedded SQLite)."""
    resolved = vault.resolve()
    if resolved in _graph_cache:
        return _graph_cache[resolved]
    with _graph_lock:
        if resolved not in _graph_cache:
            if data_dir is not None:
                base_dir = data_dir
            else:
                from alaya.backend.config import resolve_data_dir

                base_dir = resolve_data_dir(resolved)
            db_path = base_dir / "graph.db"
            backend = os.environ.get("ALAYA_GRAPH_BACKEND", "sqlite").strip().lower() or "sqlite"
            if backend in _graph_backends:
                _graph_cache[resolved] = _graph_backends[backend](db_path)
            elif backend == "sqlite":
                _graph_cache[resolved] = SqliteGraphStore(db_path=db_path)
            else:
                raise ValueError(f"Unknown ALAYA_GRAPH_BACKEND={backend!r}. Available: sqlite")
        return _graph_cache[resolved]


def reset_graph_store() -> None:
    """Clear the cached graph store singletons. Intended for tests."""
    with _graph_lock:
        _graph_cache.clear()
