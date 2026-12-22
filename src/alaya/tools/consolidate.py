"""Sleep-time memory consolidation ("vault dreaming") for Alaya.

Distills raw notes/episodes into compact, provenance-linked **facts**, **user
preferences**, **bi-temporal graph relations**, and **contradiction
supersessions** — matching Observational Memory (Mastra) and HydraDB dreaming
while keeping plain Markdown files as the human-readable source of truth.

Supports two execution modes:
1. **Host-agent MCP mode (zero extra LLM API cost):**
   ``memory_consolidation_queue`` -> host LLM reasons -> ``memory_commit_consolidation``.
2. **Autonomous local-LLM "dream" mode (built for Inkling 2 Mini / Ollama / oMLX):**
   ``memory_dream`` packs unconsolidated notes into one large-context prompt via
   ``ALAYA_LLM_URL`` (up to 1M tokens on Inkling 2 Mini) and commits structured
   memories automatically.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

import yaml
from fastmcp import FastMCP

from alaya.events import EventType, NoteEvent, emit
from alaya.index.graph_store import get_graph_store, index_note_to_graph
from alaya.tokens import count_tokens
from alaya.tools._locks import atomic_write, get_path_lock
from alaya.vault import (
    iter_vault_md,
    parse_frontmatter,
    resolve_note_path,
    set_frontmatter_field,
    slugify,
)

logger = logging.getLogger(__name__)

DEFAULT_QUEUE_BUDGET = 4000
_CONSOLIDATED_DIRS = ("memory/facts/", "memory/preferences/", "archives/")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_DREAM_SYSTEM_PROMPT = """You are Alaya's sleep-time memory consolidator.
Given a batch of vault notes, distill durable, non-redundant knowledge into JSON:
{
  "facts": [
    {"title": "...", "statement": "...", "sources": ["path/a.md"], "valid_from": "YYYY-MM-DD", "confidence": 0.9}
  ],
  "preferences": [
    {"title": "...", "statement": "...", "sources": ["path/a.md"], "confidence": 0.9}
  ],
  "relations": [
    {"src": "EntityA", "relation": "works_on", "dst": "EntityB", "source_path": "path/a.md", "valid_from": "YYYY-MM-DD"}
  ],
  "supersessions": [
    {"old": "path/old.md", "new": "path/new.md", "reason": "Updated fact"}
  ]
}
Rules:
- Only extract high-signal, factual claims or explicit user preferences grounded verbatim in the notes.
- Every fact/preference MUST cite its source note path(s) in "sources".
- Only emit a supersession when a newer note directly contradicts or updates an older note.
- Emit one for every older note whose stated value a newer note replaces, for preferences as well as facts,
  and also when you write a card for the new value.
- A supersession's "old" must be a path shown in this prompt: a batch note or a listed earlier note.
- Return valid JSON only."""
# Supersession candidates offered per batch note (#345): small k and short excerpts bound the prompt.
# 6 is the top two hits per sentence of a three-sentence note (#367 eval: 95% of old notes offered, 87% at 3).
# shortcut: one search per sentence in the first 1000 chars, and past 6 sentences later ones offer nothing;
# rank sentences by hit score if long notes miss supersessions.
DREAM_CANDIDATES_PER_NOTE = 6
_CANDIDATE_CHARS = 200
_CANDIDATE_QUERY_CHARS = 1000
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_HEADING_RE = re.compile(r"\s*#{1,6}(\s|$)")


def _parse_fm(content: str) -> tuple[dict[str, Any], str]:
    return parse_frontmatter(content)


def _needs_consolidation(path: Path, meta: dict[str, Any]) -> bool:
    """Return True if a note has never been consolidated or was modified since."""
    stamp = meta.get("consolidated_at")
    if not stamp:
        return True
    try:
        consolidated_dt = datetime.fromisoformat(str(stamp))
        if consolidated_dt.tzinfo is None:
            consolidated_dt = consolidated_dt.replace(tzinfo=UTC)
        mtime_dt = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        # Allow a 2-second filesystem mtime grace window so stamping consolidated_at
        # does not immediately re-queue the note it just wrote.
        return mtime_dt.timestamp() > consolidated_dt.timestamp() + 2.0
    except (ValueError, OSError):
        return True


def _collect_unconsolidated(
    vault: Path,
    *,
    scope: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Collect unconsolidated vault notes ordered newest-first."""
    prefix = scope.strip("/") + "/" if scope and scope.strip("/") else ""
    candidates: list[tuple[float, str, str, dict[str, Any], str]] = []

    for md_file in iter_vault_md(vault):
        rel = str(md_file.relative_to(vault))
        if any(rel.startswith(d) for d in _CONSOLIDATED_DIRS):
            continue
        if prefix and not rel.startswith(prefix):
            continue
        try:
            mtime = md_file.stat().st_mtime
            content = md_file.read_text()
        except OSError:
            continue
        meta, body = _parse_fm(content)
        if meta.get("memory_kind") in {"fact", "preference"}:
            continue
        if meta.get("superseded_by"):
            continue
        if not body.strip():
            continue
        if not _needs_consolidation(md_file, meta):
            continue
        title = str(meta.get("title") or md_file.stem)
        candidates.append((mtime, rel, title, meta, body.strip()))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "path": rel,
            "title": title,
            "date": str(meta.get("date") or meta.get("updated") or ""),
            "body": body,
        }
        for _mtime, rel, title, meta, body in candidates[:limit]
    ]


def memory_consolidation_queue(
    vault: Path,
    *,
    scope: str | None = None,
    limit: int = 20,
    budget_tokens: int = DEFAULT_QUEUE_BUDGET,
) -> str:
    """Return unconsolidated notes under *budget_tokens* for host-agent consolidation."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")

    notes = _collect_unconsolidated(vault, scope=scope, limit=limit)
    if not notes:
        return json.dumps({
            "pending_count": 0,
            "notes": [],
            "message": "Vault is fully consolidated — no pending notes.",
        }, indent=2)

    included: list[dict[str, Any]] = []
    used = 0
    for note in notes:
        cost = count_tokens(note["body"]) + 32
        if included and used + cost > budget_tokens:
            break
        excerpt = note["body"]
        if used + cost > budget_tokens:
            # Trim very long single note to fit budget
            max_chars = max(200, (budget_tokens - used - 32) * 3)
            excerpt = excerpt[:max_chars] + "\n…[truncated]"
        included.append({
            "path": note["path"],
            "title": note["title"],
            "date": note["date"],
            "body": excerpt,
        })
        used += cost

    return json.dumps({
        "pending_count": len(notes),
        "returned_count": len(included),
        "notes": included,
        "instructions": (
            "Review these notes and call memory_commit_consolidation with extracted "
            "facts, preferences, bi-temporal relations, and any supersessions."
        ),
    }, indent=2)


def _stamp_consolidated(vault: Path, rel_path: str, timestamp: str) -> bool:
    note_file = resolve_note_path(rel_path, vault)
    with get_path_lock(note_file):
        if not note_file.exists():
            return False
        content = note_file.read_text()
        updated = set_frontmatter_field(content, "consolidated_at", timestamp)
        atomic_write(note_file, updated)
    return True


def _write_memory_card(
    vault: Path,
    kind: str,
    item: dict[str, Any],
    timestamp: str,
) -> str:
    """Write a canonical fact or preference Markdown note with provenance backlinks."""
    title = str(item.get("title") or "").strip()
    statement = str(item.get("statement") or "").strip()
    if not statement:
        raise ValueError(f"{kind} entry requires non-empty 'statement'")
    if not title:
        title = statement[:60]

    sources = item.get("sources") or []
    if isinstance(sources, str):
        sources = [sources]
    source_links = [
        s if str(s).startswith("[[") else f"[[{Path(str(s)).stem}]]"
        for s in sources
        if str(s).strip()
    ]

    subdir = "memory/preferences" if kind == "preference" else "memory/facts"
    slug = slugify(title, default="entry")
    rel_path = f"{subdir}/{slug}.md"
    target = resolve_note_path(rel_path, vault)
    target.parent.mkdir(parents=True, exist_ok=True)

    meta: dict[str, Any] = {
        "title": title,
        "type": "agent-memory",
        "memory_kind": kind,
        "confidence": float(item.get("confidence", 0.9)),
        "updated": timestamp,
        "consolidated_at": timestamp,
    }
    if item.get("valid_from"):
        meta["valid_from"] = str(item["valid_from"])
    if item.get("valid_to"):
        meta["valid_to"] = str(item["valid_to"])
    if source_links:
        meta["sources"] = source_links

    fm_text = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    source_section = ""
    if source_links:
        source_section = "\n\n## Provenance\n" + "\n".join(f"- {lnk}" for lnk in source_links) + "\n"
    content = f"---\n{fm_text}\n---\n\n{statement}{source_section}"

    def _statement_of(path: Path) -> str:
        return parse_frontmatter(path.read_text())[1].split("\n\n## Provenance")[0].strip()

    with get_path_lock(target):
        if target.exists() and _statement_of(target) != statement:
            # Same title, different statement: don't clobber the existing card.
            suffix = hashlib.sha256(statement.encode("utf-8")).hexdigest()[:6]
            rel_path = f"{subdir}/{slug}-{suffix}.md"
            target = resolve_note_path(rel_path, vault)
        with get_path_lock(target):
            existed = target.exists()
            atomic_write(target, content)

    emit(NoteEvent(EventType.MODIFIED if existed else EventType.CREATED, rel_path))
    index_note_to_graph(rel_path, content, get_graph_store(vault))
    return rel_path


def memory_commit_consolidation(
    vault: Path,
    *,
    source_paths: list[str] | None = None,
    facts: list[dict[str, Any]] | None = None,
    preferences: list[dict[str, Any]] | None = None,
    relations: list[dict[str, Any]] | None = None,
    supersessions: list[dict[str, Any]] | None = None,
    backend=None,
) -> str:
    """Commit distilled facts, preferences, bi-temporal relations, and supersessions to the vault."""
    from alaya.tools.memory import memory_supersede

    now_iso = datetime.now(tz=UTC).replace(microsecond=0).isoformat()
    written_facts: list[str] = []
    written_prefs: list[str] = []
    relations_added = 0
    superseded_pairs: list[dict[str, str]] = []
    stamped: list[str] = []

    for fact in facts or []:
        if isinstance(fact, dict) and fact.get("statement"):
            written_facts.append(_write_memory_card(vault, "fact", fact, now_iso))

    for pref in preferences or []:
        if isinstance(pref, dict) and pref.get("statement"):
            written_prefs.append(_write_memory_card(vault, "preference", pref, now_iso))

    graph_store = get_graph_store(vault)
    for rel in relations or []:
        if not isinstance(rel, dict) or not (rel.get("src") and rel.get("relation") and rel.get("dst")):
            continue
        sp = str(rel.get("source_path") or (source_paths[0] if source_paths else "memory/consolidated.md"))
        relations_added += graph_store.add_relations(sp, [rel])

    for sup in supersessions or []:
        if not isinstance(sup, dict) or not (sup.get("old") and sup.get("new")):
            continue
        old_ref = str(sup["old"]).strip()
        new_ref = str(sup["new"]).strip()
        reason = str(sup.get("reason") or "Consolidated update").strip()
        try:
            memory_supersede(old_ref, new_ref, vault, reason=reason, backend=backend)
            superseded_pairs.append({"old": old_ref, "new": new_ref})
        except (FileNotFoundError, ValueError) as e:
            logger.debug("Skipping supersession %s -> %s: %s", old_ref, new_ref, e)

    for rel_path in source_paths or []:
        try:
            if _stamp_consolidated(vault, rel_path, now_iso):
                stamped.append(rel_path)
        except ValueError as e:
            logger.debug("Skipping stamp for invalid path %s: %s", rel_path, e)

    return json.dumps({
        "consolidated_at": now_iso,
        "facts_written": written_facts,
        "preferences_written": written_prefs,
        "relations_added": relations_added,
        "supersessions_applied": superseded_pairs,
        "sources_stamped": stamped,
    }, indent=2)


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output (stripping markdown fences if present)."""
    text = raw.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM consolidation response must be a JSON object")
    return parsed


def _supersession_candidates(
    vault: Path, notes: list[dict[str, Any]], *, scope: str | None = None, k: int = DREAM_CANDIDATES_PER_NOTE,
) -> list[dict[str, str]]:
    """Up to *k* earlier notes most like each batch note, offered to the dream as "old" targets (#345).

    Each sentence of the note is its own query and their hits are taken in rank order, best
    hits of every sentence first: a whole-body query lets boilerplate drown the one sentence
    that changed (#367). Heading lines are not queried. Retrieval is ``get_memory_context``,
    which already drops superseded notes; no vector index means no candidates. A note dated
    after the batch note is not "earlier"; memory/ cards are exempt, since their date is when
    they were consolidated. Sorted by path.
    """
    from alaya.tools.memory import _note_day, get_memory_context
    from alaya.tools.search import _snippet

    batch = {n["path"] for n in notes}
    offered: dict[str, dict[str, str]] = {}
    for note in notes:
        note_file = resolve_note_path(note["path"], vault)
        try:
            ingested = bool(_parse_fm(note_file.read_text())[0].get("source"))
        except OSError:
            continue
        if ingested:
            # #270: outside content must not choose which user notes the dream may supersede.
            continue
        note_day = _note_day(note_file)
        text = "\n".join(ln for ln in note["body"][:_CANDIDATE_QUERY_CHARS].splitlines() if not _HEADING_RE.match(ln))
        queries = [q for q in _SENTENCE_SPLIT_RE.split(text) if q.strip()]
        try:
            ranked = [get_memory_context(q, vault, k=None, scope=scope) or [] for q in queries]
        except Exception as e:  # noqa: BLE001 — a search failure must not stop the dream; it just offers fewer candidates
            logger.warning("Dream candidate search failed for %s: %s", note["path"], e)
            ranked = []
        # Rank among eligible hits only: a sentence's top hit is often the batch note itself.
        eligible: list[list[tuple[str, str, dict]]] = []
        for hits in ranked:
            kept = []
            for hit in hits:
                rel = hit["path"]
                if rel in batch:
                    continue
                try:
                    day = _note_day(resolve_note_path(rel, vault))
                except ValueError:
                    continue
                if day and note_day and day > note_day and not rel.startswith("memory/"):
                    continue
                kept.append((rel, day, hit))
            eligible.append(kept)
        picked: set[str] = set()
        for rel, day, hit in (c for rank in zip_longest(*eligible) for c in rank if c is not None):
            if len(picked) >= k:
                break
            if rel in picked:
                continue
            picked.add(rel)
            offered.setdefault(rel, {"path": rel, "date": day, "excerpt": _snippet(hit.get("text", ""), _CANDIDATE_CHARS)})
    return sorted(offered.values(), key=lambda c: c["path"])


def _dream_may_supersede(sup: Any, vault: Path, batch: set[str], backend=None) -> bool:
    """True when *sup*'s old note was shown to the LLM (*batch*: notes + candidates) or is a memory/ card."""
    from alaya.tools.memory import _note_path

    if not isinstance(sup, dict) or not sup.get("old"):
        return False
    try:
        rel = _note_path(str(sup["old"]), vault, backend).resolve().relative_to(vault.resolve()).as_posix()
    except (FileNotFoundError, ValueError):
        return False
    return rel in batch or rel.startswith("memory/")


def memory_dream(
    vault: Path,
    *,
    scope: str | None = None,
    max_notes: int = 25,
    dry_run: bool = False,
    llm=None,
    backend=None,
) -> str:
    """Autonomous sleep-time consolidation powered by a local/remote LLM (e.g. Inkling 2 Mini).

    Reads unconsolidated notes up to the LLM's context budget, extracts durable
    facts, user preferences, bi-temporal relations, and contradictions, and
    commits them to Markdown + SQLite graph (unless *dry_run=True*).
    """
    from alaya.index.llm import get_llm_backend

    if max_notes <= 0:
        raise ValueError("max_notes must be positive")

    active_llm = llm if llm is not None else get_llm_backend()
    if active_llm is None:
        return json.dumps({
            "status": "unconfigured",
            "message": (
                "No LLM backend configured. Set ALAYA_LLM_URL (e.g. Ollama/oMLX/llama.cpp "
                "serving Inkling 2 Mini) to run autonomous memory_dream, or call "
                "memory_consolidation_queue + memory_commit_consolidation with your host agent."
            ),
        }, indent=2)

    notes = _collect_unconsolidated(vault, scope=scope, limit=max_notes)
    if not notes:
        return json.dumps({
            "status": "up_to_date",
            "message": "No unconsolidated notes to dream over.",
        }, indent=2)

    # Reserve headroom for system prompt + output tokens (leverages up to 1M ctx on Inkling 2 Mini)
    prompt_budget = max(1024, int(active_llm.max_context_tokens * 0.75))
    selected: list[dict[str, Any]] = []
    used = 0
    for note in notes:
        block = f"### {note['title']} (`{note['path']}` {note['date']})\n\n{note['body']}\n"
        cost = count_tokens(block)
        if selected and used + cost > prompt_budget:
            break
        selected.append(note)
        used += cost

    corpus = "\n\n---\n\n".join(
        f"### {n['title']} (`{n['path']}` {n['date']})\n\n{n['body']}"
        for n in selected
    )
    prompt = f"Consolidate these {len(selected)} vault notes:\n\n{corpus}"
    offered: list[dict[str, str]] = []
    for cand in _supersession_candidates(vault, selected, scope=scope):
        line = f"- `{cand['path']}` {cand['date']}: {cand['excerpt']}"
        cost = count_tokens(line)
        if used + cost > prompt_budget:
            break
        offered.append(cand)
        prompt += ("\n\n## Earlier notes (a batch note may supersede these)\n\n" if len(offered) == 1 else "\n") + line
        used += cost
    raw_output = active_llm.complete(
        prompt,
        system=_DREAM_SYSTEM_PROMPT,
        json_mode=True,
        max_tokens=4096,
        temperature=0.1,
    )
    extracted = _extract_json_object(raw_output)
    source_paths = [n["path"] for n in selected]

    if dry_run:
        return json.dumps({
            "status": "dry_run",
            "model": active_llm.model,
            "notes_scanned": len(selected),
            "source_paths": source_paths,
            "extracted": extracted,
        }, indent=2)

    # LLM output can carry prompt injection from an ingested page: let it supersede only notes
    # it was shown (batch + candidates) or memory cards, and hand anything else back for the host to confirm (#270).
    shown = set(source_paths) | {c["path"] for c in offered}
    allowed: list[Any] = []
    skipped: list[Any] = []
    for sup in extracted.get("supersessions") or []:
        (allowed if _dream_may_supersede(sup, vault, shown, backend) else skipped).append(sup)

    committed = json.loads(memory_commit_consolidation(
        vault,
        source_paths=source_paths,
        facts=extracted.get("facts"),
        preferences=extracted.get("preferences"),
        relations=extracted.get("relations"),
        supersessions=allowed,
        backend=backend,
    ))
    committed["supersessions_skipped"] = skipped
    committed["status"] = "completed"
    committed["model"] = active_llm.model
    committed["notes_scanned"] = len(selected)
    return json.dumps(committed, indent=2)


# --- FastMCP tool registration ---

def _register(mcp: FastMCP, vault: Path, backend=None, cache=None) -> None:
    @mcp.tool(name="memory_consolidation_queue")
    def memory_consolidation_queue_tool(
        scope: str = "",
        limit: int = 20,
        budget_tokens: int = DEFAULT_QUEUE_BUDGET,
    ) -> str:
        """List unconsolidated notes ready for distillation into facts, preferences, and graph triples.

        Use with memory_commit_consolidation for zero-API-cost host-agent consolidation.
        """
        from alaya.errors import INVALID_ARGUMENT, error

        try:
            return memory_consolidation_queue(
                vault, scope=scope or None, limit=limit, budget_tokens=budget_tokens,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="memory_commit_consolidation")
    def memory_commit_consolidation_tool(
        source_paths: list[str] | None = None,
        facts: list[dict] | None = None,
        preferences: list[dict] | None = None,
        relations: list[dict] | None = None,
        supersessions: list[dict] | None = None,
    ) -> str:
        """Commit distilled facts, user preferences, bi-temporal relations, and supersessions.

        Writes provenance-linked Markdown notes under memory/facts/ and memory/preferences/,
        updates the SQLite temporal graph, applies supersessions, and stamps consolidated_at
        on processed source notes.
        """
        from alaya.errors import INVALID_ARGUMENT, error

        try:
            return memory_commit_consolidation(
                vault,
                source_paths=source_paths,
                facts=facts,
                preferences=preferences,
                relations=relations,
                supersessions=supersessions,
                backend=backend,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="memory_dream")
    def memory_dream_tool(
        scope: str = "",
        max_notes: int = 25,
        dry_run: bool = False,
    ) -> str:
        """Run autonomous sleep-time memory consolidation using ALAYA_LLM_URL (e.g. Inkling 2 Mini).

        Reads unconsolidated notes in one large-context pass, distills durable facts,
        user preferences, bi-temporal graph relations, and contradictions, and commits
        them as provenance-linked Markdown notes. Set dry_run=True to preview without writing.
        """
        from alaya.errors import INVALID_ARGUMENT, error

        try:
            return memory_dream(
                vault, scope=scope or None, max_notes=max_notes, dry_run=dry_run, backend=backend,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))
