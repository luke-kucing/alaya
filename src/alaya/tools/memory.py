"""Agent memory tools: memory_recall, memory_checkpoint, memory_resume,
memory_supersede, memory_stale.

These exist for agent harnesses rather than humans. A harness loop needs
budgeted retrieval in one call, a durable place to put a summary when its
context is compacted, and a single call that rebuilds working memory from the
vault at the start of a fresh-context iteration.

Notes written here carry frontmatter ``type: agent-memory`` so that
``search_notes`` excludes them from human-facing search by default.
"""
from __future__ import annotations

import hmac
import logging
import math
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastmcp import FastMCP

from alaya.errors import error, INVALID_ARGUMENT, NOT_FOUND
from alaya.events import emit, NoteEvent, EventType
from alaya.tokens import count_tokens, truncate_to_tokens
from alaya.tools._locks import get_path_lock, atomic_write
from alaya.tools.search import AGENT_MEMORY_TYPE
from alaya.vault import _yaml_quote, resolve_note_path, set_frontmatter_field as _set_frontmatter_field

logger = logging.getLogger(__name__)

DEFAULT_RECALL_BUDGET = 2000
DEFAULT_MAX_CHUNKS_PER_NOTE = 3
DEFAULT_RESUME_BUDGET = 4000
DEFAULT_STALE_BUDGET = 2000
LOW_CONFIDENCE = 0.5
DUPLICATE_SIMILARITY = 0.92

# Tokens reserved for the header/footer comment lines so the total response
# still fits the caller's budget.
_ENVELOPE_TOKENS = 40


def _agent_dir(vault: Path, backend=None) -> str:
    return getattr(getattr(backend, "config", None), "agent_dir", None) or "agents"


def _safe_session_id(session_id: str) -> str:
    """Reject session ids that would escape the agent directory."""
    sid = session_id.strip()
    if not sid or sid in (".", "..") or "/" in sid or "\\" in sid or sid.startswith("."):
        raise ValueError(
            f"Invalid session_id {session_id!r}: must be a single path segment "
            "with no separators and no leading dot"
        )
    return sid


def _checkpoint_path(vault: Path, session_id: str, backend=None) -> Path:
    sid = _safe_session_id(session_id)
    # nosemgrep: semgrep.alaya-path-traversal — sid validated by _safe_session_id()
    return vault / _agent_dir(vault, backend) / sid / "checkpoint.md"


def _envelope(body: str, sources: int | None = None) -> str:
    """Append the token_count comment agents use for budget accounting."""
    if sources is None:
        return f"{body}\n\n<!-- token_count: {count_tokens(body)} -->"
    return f"{body}\n\n<!-- token_count: {count_tokens(body)}; sources: {sources} -->"


# --- memory_recall ---------------------------------------------------------

def _apply_relevance_margin(results: list[dict], margin: float) -> list[dict]:
    """Trim low-relevance trailing hits relative to the top hit to save context tokens.

    - When raw reranker logits (``_logit``) are present, keeps hits within *margin*
      logits of the top hit (e.g. ``margin=2.0`` keeps ~40% fewer tokens while lifting
      ``evidence_hit`` on LongMemEval-S).
    - Otherwise (fast zero-reranker path), for ``0 < margin < 1`` keeps hits within a
      relative score drop ``score >= top_score * (1 - margin)``; for ``margin >= 1``
      uses ``score >= top_score / (1 + margin)``.
    """
    if not results:
        return results
    if "_logit" in results[0]:
        top_logit = float(results[0]["_logit"])
        return [
            r for r in results
            if "_logit" not in r or (top_logit - float(r["_logit"])) <= margin
        ]
    top_score = float(results[0].get("score", 0.0))
    if top_score <= 0.0:
        return results
    floor = top_score * (1.0 - margin) if margin < 1.0 else top_score / (1.0 + margin)
    return [r for r in results if float(r.get("score", 0.0)) >= floor]


def _apply_min_score(results: list[dict], min_score: float) -> list[dict]:
    """Drop hits whose cross-encoder relevance probability is below *min_score*.

    Compares raw logits (``_logit``), not the rounded ``score``: a reranker's
    probability is an absolute scale for that model, unlike fused hybrid scores,
    which are min-max normalised (or RRF ranks) per query. Hits without a
    ``_logit`` (reranker failed and logged a warning) are kept.
    """
    floor = math.log(min_score / (1.0 - min_score))
    return [r for r in results if "_logit" not in r or float(r["_logit"]) >= floor]


_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
# Recency only wins when the question asks for the present state; "when did…" or "previous…" must not.
_ASKS_CURRENT = re.compile(r"\b(now|current|currently|these days|nowadays|at the moment|latest|anymore|still)\b",
                           re.IGNORECASE)
# A same-entity hit below this fraction of the entity's top score is not a tie and keeps its place.
RECENCY_SCORE_RATIO = 0.6
# A query that reaches its answer through an unnamed thing ("the service that incident X hit",
# "the system directed by Priya") is multi-hop: graph_expand=None turns PPR expansion on for it (#364).
_ASKS_VIA = re.compile(r"\bthe (?:\w+ ){0,2}?\w+ (?:that|which|who|whose|where)\b"
                       r"|\bthe (?:\w+ ){0,2}?\w+(?:ed|en|un) (?:by|in|at|for|on|to)\b", re.IGNORECASE)


def _note_day(path: Path) -> str:
    """``YYYY-MM-DD`` from frontmatter ``valid_from``, ``date`` or ``updated``, else the filename; "" if none.

    ``valid_from`` comes first: a dream fact card's ``updated`` is when it was consolidated, not when
    the fact became true, so a card restating an old value would otherwise look newest.
    """
    from alaya.cache import _parse_frontmatter

    try:
        meta = _parse_frontmatter(path.read_text())
    except OSError:
        meta = {}
    for raw in (meta.get("valid_from"), meta.get("date"), meta.get("updated"), path.stem):
        if m := _ISO_DAY.search(str(raw or "")):
            return m.group()
    return ""


def _query_names(query: str) -> list[str]:
    """Capitalised words after the first one (names, products), without a possessive ``'s``."""
    words = (w.strip(".,;:!?\"'()[]") for w in query.split()[1:])
    return [re.sub(r"['’]s$", "", w) for w in words if len(w) > 1 and w[0].isupper()]


def _prefer_newer(results: list[dict], query: str, vault: Path) -> list[dict]:
    """Put the newest first among close-scoring dated hits about the query's named entity (#346).

    Only for queries asking for the present state ("now", "current", "these days"...). Hits
    naming every capitalised query word are about the same entity; those within
    ``RECENCY_SCORE_RATIO`` of the best of them swap places newest-first, so a changed fact
    leads with its current version. Every other hit keeps its slot. Off when the entity is in
    more than half the hits (a chat's speakers, a vault's own project): that says nothing.
    """
    names = _query_names(query) if _ASKS_CURRENT.search(query) else []
    if not names:
        return results
    pats = [re.compile(rf"\b{re.escape(n)}\b", re.IGNORECASE) for n in names]
    about = [i for i, r in enumerate(results) if all(p.search(r.get("text", "")) for p in pats)]
    if len(about) < 2 or 2 * len(about) > len(results):
        return results
    top = float(results[about[0]]["score"])
    # nosemgrep: semgrep.alaya-path-traversal -- r["path"] comes from the vault index, not the caller
    days = {results[i]["path"]: _note_day(vault / results[i]["path"]) for i in about}
    tied = [i for i in about if days[results[i]["path"]] and float(results[i]["score"]) >= top * RECENCY_SCORE_RATIO]
    out = list(results)
    for slot, i in zip(tied, sorted(tied, key=lambda i: days[results[i]["path"]], reverse=True)):
        out[slot] = results[i]
    return out


def _check_min_score(min_score: float | None) -> None:
    if min_score is not None and not 0.0 < min_score < 1.0:
        raise ValueError("min_score must be between 0 and 1 (exclusive)")


def get_memory_context(
    query: str,
    vault: Path,
    k: int | None = 3,
    scope: str | None = None,
    include_types: list[str] | None = None,
    since: str | None = None,
    include_expired: bool = False,
    include_superseded: bool = False,
    max_chapter: int | None = None,
    max_chunks_per_note: int = 1,
    rerank: bool = False,
    graph_expand: bool = False,
    relevance_margin: float | None = None,
    min_score: float | None = None,
) -> list[dict] | None:
    """Top-*k* chunks for *query* as dicts (path, title, score, text, superseded_by?).

    The one retrieval path behind ``memory_recall`` and any non-tool surface (#146):
    routed + corrective search, optional bi-temporal PPR graph expansion, memory
    weighting, optional absolute *min_score* floor (reranks; returns ``[]`` when
    nothing passes), optional adaptive *relevance_margin* trimming, a newest-first
    tiebreak for "current" questions between close hits about the query's named entity
    (``_prefer_newer``), and up to
    *max_chunks_per_note* chunks per note. ``k=None`` returns every hit.
    Returns None when there is no vector index.

    When *max_chapter* is set, enforces reveal-safe temporal gating: notes whose
    ``revealed_at_chapter``, ``source_chapter``, or ``valid_from_chapter`` exceed
    *max_chapter*, or whose ``valid_to_chapter <= max_chapter``, are excluded.
    """
    from alaya.tools.search import _hybrid_search_available, _run_corrective_search

    if k is not None and k <= 0:
        raise ValueError("k must be positive")
    if max_chapter is not None and max_chapter < 0:
        raise ValueError("max_chapter must be non-negative")
    if max_chunks_per_note <= 0:
        raise ValueError("max_chunks_per_note must be positive")
    if relevance_margin is not None and relevance_margin <= 0:
        raise ValueError("relevance_margin must be positive")
    _check_min_score(min_score)
    if not _hybrid_search_available(vault):
        return None
    use_rerank = rerank
    if min_score is not None and not use_rerank:
        from alaya.index.reranker import can_rerank

        if not can_rerank():
            raise ValueError("min_score needs a reranker: install the rerank extra")
        use_rerank = True
    if relevance_margin is not None and relevance_margin >= 1.0 and not use_rerank:
        from alaya.index.reranker import can_rerank

        if can_rerank():
            use_rerank = True
    # Recall is for agents, so agent memory is *included* unless narrowed.
    # Fetch a wider candidate pool when temporal gating is active so future notes
    # dropped by max_chapter do not crowd out valid past notes.
    pool = max(20 * max_chunks_per_note, k or 0)
    fetch_limit = max(60 * max_chunks_per_note, (k or 0) * 4) if max_chapter is not None else pool
    results = _run_corrective_search(
        query, vault, directory=scope or None, limit=fetch_limit, rerank=use_rerank,
        include_types=include_types or None, exclude_types=None, since=since or None,
        max_chunks_per_note=max_chunks_per_note,
    )
    results = _weigh_memory(
        results, vault, include_expired, include_superseded, max_chapter=max_chapter,
    )
    if min_score is not None:
        results = _apply_min_score(results, min_score)
    if relevance_margin is not None and results:
        results = _apply_relevance_margin(results, relevance_margin)
    if graph_expand and results:
        from alaya.index.graph_rag import expand_with_bitemporal_graph

        # Expand ONLY from already-gated hits and apply memory/temporal weighting
        # to newly added graph hits (without double-weighting existing hits), then
        # preserve PPR-boosted ordering so 2-hop answers fit inside budget_tokens.
        already_weighed = {r["path"] for r in results}
        expanded = expand_with_bitemporal_graph(
            results, vault, query=query, max_chapter=max_chapter,
        )
        kept_existing = [r for r in expanded if r["path"] in already_weighed]
        new_candidates = [r for r in expanded if r["path"] not in already_weighed]
        weighed_new = _weigh_memory(
            new_candidates, vault, include_expired, include_superseded, max_chapter=max_chapter,
        )
        results = sorted(
            kept_existing + weighed_new,
            key=lambda r: float(r.get("score", 0.0)),
            reverse=True,
        )
    results = _prefer_newer(results, query, vault)
    counts: dict[str, int] = {}
    selected: list[dict] = []
    for r in results:
        p = r["path"]
        if counts.get(p, 0) < max_chunks_per_note:
            counts[p] = counts.get(p, 0) + 1
            selected.append(r)
    return selected if k is None else selected[:k]


# --- per-note excerpts (#377) ------------------------------------------------
# A returned note's evidence often sits in a chunk that was not retrieved (a session's
# first turns), so memory_recall fills each note's chunk-sized share with its best chunk
# plus its query-matching turns from the whole note. The eval toggles this off for
# before/after rows.
_EXCERPT_NOTES = True
_TURN_RE = re.compile(r"^\*\*[^*\n]{1,60}:\*\*", re.MULTILINE)  # "**user:** …", "**Caroline:** …"
_TERM_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it "
    "its me my of on or our so than that the their them then there these they this to us was we were what "
    "when where which who whom why will with would you your about any all also just like many much".split()
)
# Turn ranking, tuned on a LongMemEval slice (10 per type, seed 7; it overlaps the reported seed-0 sample):
# a turn in a retrieved chunk gets this fraction of the note's best lexical score added;
_CHUNK_BONUS = 0.5
# a turn next to a matching one ranks at this fraction of its neighbour's score;
_NEIGHBOUR_WEIGHT = 0.5
# score / tokens**_DENSITY, so a short matching turn beats a long one that repeats the term;
_DENSITY = 0.5
# and no one turn takes more than this fraction of the share (it is cut to its opening).
_UNIT_SHARE = 0.5
_EXCERPT_GAP = "…"


def _terms(text: str) -> list[str]:
    # 5-character prefixes fold plurals and verb forms ("cleaning"/"cleaner" -> "clean") without a stemmer.
    return [w[:5] for w in _TERM_RE.findall(text.lower()) if len(w) > 1 and w not in _STOPWORDS]


def _note_units(body: str) -> list[str]:
    """A note's chat turns (``**speaker:** …`` up to the next turn) if it has them, else its paragraphs."""
    starts = [m.start() for m in _TURN_RE.finditer(body)]
    if starts:
        cuts = starts if starts[0] == 0 else [0, *starts]
        parts = [body[a:b] for a, b in zip(cuts, [*cuts[1:], len(body)])]
    else:
        parts = re.split(r"\n\s*\n", body)
    return [p.strip() for p in parts if p.strip()]


def _bm25(docs: list[list[str]], query: set[str]) -> list[float]:
    n = len(docs)
    avg = sum(map(len, docs)) / n or 1.0
    idf = {t: math.log(1 + (n - (c := sum(t in d for d in docs)) + 0.5) / (c + 0.5)) for t in query}
    out = []
    for d in docs:
        norm = 1.2 * (0.25 + 0.75 * len(d) / avg)
        out.append(sum(idf[t] * f * 2.2 / (f + norm) for t in query if (f := d.count(t))))
    return out


def _note_excerpt(vault: Path, rel: str, query: str, budget: int, retrieved: list[str]) -> str | None:
    """The note's best retrieved chunk plus its best other turns for *query*, in document order.

    *retrieved* is the note's chunk texts, best first; the result is at most *budget* tokens.
    None (keep the retrieved chunks) when the note can't be read, already fits, has one
    turn or paragraph, no turn shares a term with the query, or no turn from outside the
    best chunk fits.
    """
    from alaya.vault import parse_frontmatter

    try:
        body = parse_frontmatter(resolve_note_path(rel, vault).read_text())[1]
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    q = set(_terms(query))
    units = _note_units(body)
    if not q or len(units) < 2 or count_tokens(body) <= budget:
        return None
    scores = _bm25([_terms(u) for u in units], q)
    top = max(scores)
    if top <= 0:
        return None
    heads = [" ".join(u.split())[:80] for u in units]
    seen = " ".join(" ".join(retrieved).split())
    best = " ".join(retrieved[0].split())
    in_best = [h in best for h in heads]
    scores = [s + _CHUNK_BONUS * top * (h in seen) for s, h in zip(scores, heads)]
    pad = [0.0, *scores, 0.0]
    scores = [max(pad[i + 1], _NEIGHBOUR_WEIGHT * max(pad[i], pad[i + 2])) for i in range(len(scores))]
    hint = f"\n\n…[truncated; get_note(\"{rel}\") for the full note]"
    room = budget - count_tokens(hint)
    cap = max(int(room * _UNIT_SHARE), 60)
    costs = [count_tokens(u) for u in units]
    # The best chunk's turns go first, uncapped (the dense match is the surest evidence); then the rest.
    ranked = [i for i in range(len(units)) if in_best[i]] + sorted(
        (i for i, s in enumerate(scores) if s > 0 and not in_best[i]),
        key=lambda i: -scores[i] / costs[i] ** _DENSITY)
    chosen: dict[int, str] = {}
    used = 0
    for i in ranked:
        left = (room - used if in_best[i] else min(room - used, cap)) - 4  # "\n\n…\n\n" between gaps
        if left >= 20:
            chosen[i] = units[i] if costs[i] <= left else truncate_to_tokens(units[i], left)[0]
            used += count_tokens(chosen[i]) + 4

    def render(keep: dict[int, str]) -> str:
        parts: list[str] = []
        for i in sorted(keep):
            if parts and i - 1 not in keep:
                parts.append(_EXCERPT_GAP)
            parts.append(keep[i])
        return "\n\n".join(parts) + hint

    while chosen and count_tokens(render(chosen)) > budget:
        chosen.pop(min(chosen, key=lambda i: (in_best[i], scores[i])))
    # Nothing from outside the best chunk fits: the retrieved chunks say it better (no gaps or hint).
    return render(chosen) if any(not in_best[i] for i in chosen) else None


def memory_recall(
    query: str,
    vault: Path,
    budget_tokens: int = DEFAULT_RECALL_BUDGET,
    scope: str | None = None,
    include_types: list[str] | None = None,
    since: str | None = None,
    include_expired: bool = False,
    include_superseded: bool = False,
    max_chapter: int | None = None,
    max_chunks_per_note: int = DEFAULT_MAX_CHUNKS_PER_NOTE,
    rerank: bool = False,
    graph_expand: bool | None = None,
    relevance_margin: float | None = None,
    min_score: float | None = None,
    backend=None,
    cache=None,
) -> str:
    """Retrieve vault context for *query*, trimmed to *budget_tokens*.

    Runs the same routed + corrective search pipeline as ``search_notes`` and
    returns the matching chunk text, so the caller does not need a follow-up
    ``get_note`` per hit. Each note gets the tokens of up to *max_chunks_per_note*
    matching chunks, under a single heading: its best chunk, then its other
    query-matching turns or paragraphs from anywhere in the note, in document
    order with ``…`` between gaps. Set
    *rerank=True* for cross-encoder/late-interaction second-stage reranking,
    *relevance_margin* for adaptive token trimming (e.g. ``2.0`` for logit-margin
    cutoff with reranking, or ``0.15``–``0.25`` for fast score-ratio trimming),
    *min_score* to abstain (return nothing) when no hit's reranker relevance
    probability reaches it (off by default; see docs/benchmarks/longmemeval.md),
    or *graph_expand* for HippoRAG-2 style bi-temporal PPR graph expansion (the default,
    ``None``, runs it only when the query reaches its answer through an unnamed linked note,
    e.g. "the service that incident X hit"; ``True``/``False`` force it on or off).
    Agent memory past its ``ttl_days`` is dropped unless *include_expired*, and
    its score is weighted by its ``confidence``. Notes with ``superseded_by``
    set are dropped unless *include_superseded*. When *max_chapter* is provided,
    notes beyond that chapter window are excluded. When the query asks for the
    current state ("now", "current"...), the newest of close-scoring dated hits that
    all name the query's entity is listed first.
    """
    from alaya.index.contextual import strip_context_prefix

    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")
    if max_chunks_per_note <= 0:
        raise ValueError("max_chunks_per_note must be positive")
    if relevance_margin is not None and relevance_margin <= 0:
        raise ValueError("relevance_margin must be positive")
    _check_min_score(min_score)
    if graph_expand is None:
        graph_expand = bool(_ASKS_VIA.search(query))

    results = get_memory_context(
        query, vault, k=None, scope=scope, include_types=include_types, since=since,
        include_expired=include_expired, include_superseded=include_superseded,
        max_chapter=max_chapter, max_chunks_per_note=max_chunks_per_note,
        rerank=rerank, graph_expand=graph_expand, relevance_margin=relevance_margin,
        min_score=min_score,
    )
    if results is None:
        return _envelope(
            "No index available — memory_recall requires the vector index. "
            "Call vault_health to check index status.",
            sources=0,
        )
    if not results:
        return _envelope(f"No vault context found for: {query}", sources=0)

    # The reserve covers the "## Recall: <query>" heading and the token_count footer (~14 tokens);
    # a long question used to outgrow the fixed reserve and push the response past the budget.
    reserve = max(_ENVELOPE_TOKENS, count_tokens(f"## Recall: {query}\n\n") + 20)
    remaining = max(0, budget_tokens - reserve)
    note_order: list[str] = []
    note_headers: dict[str, str] = {}
    note_prefixes: dict[str, str] = {}
    note_chunks: dict[str, list[tuple[int, str, str]]] = {}
    used = 0
    sep_cost = 4  # "\n\n---\n\n" between chunks of the same note

    for seq, r in enumerate(results):
        path = r["path"]
        is_new_note = path not in note_headers
        stripped = strip_context_prefix(r["text"])
        prefix = r["text"][: len(r["text"]) - len(stripped)] if stripped else ""
        raw_text = stripped if stripped else r["text"]

        if is_new_note:
            # nosemgrep: semgrep.alaya-path-traversal -- path comes from the vault index, not the caller
            day = _note_day(vault / path)  # once per note: only new notes get a header
            header = f"### [[{r['title']}]] — {day} — `{path}`" if day else f"### [[{r['title']}]] — `{path}`"
            header += f" (score {r['score']:.3f})"
            if r.get("superseded_by"):
                header += f" — superseded by {r['superseded_by']}"
            overhead = count_tokens(header) + (count_tokens(prefix) if prefix else 0) + 2
        else:
            header = ""
            overhead = sep_cost

        if used + overhead >= remaining:
            break

        text, truncated = truncate_to_tokens(raw_text, remaining - used - overhead)
        if truncated:  # the get_note hint comes out of the same room, or it overruns the budget
            hint = f"\n\n…[truncated; get_note(\"{path}\") for the full note]"
            text = truncate_to_tokens(raw_text, remaining - used - overhead - count_tokens(hint))[0]
            text = text + hint if text else ""
        if not text:
            break

        if is_new_note:
            note_order.append(path)
            note_headers[path] = header
            note_prefixes[path] = prefix
            note_chunks[path] = []
            used += count_tokens(f"{header}\n\n{prefix}{text}") + 2
        else:
            used += count_tokens(text) + sep_cost

        chunk_pos = r.get("chunk_index", seq)
        note_chunks[path].append((chunk_pos, prefix, text))
        if used >= remaining:
            break

    if not note_order:
        return _envelope(
            f"Results found for {query!r} but budget_tokens={budget_tokens} is too small "
            "to return any of them.",
            sources=0,
        )

    def render(excerpt: bool) -> str:
        blocks = []
        for path in note_order:
            ordered = sorted(note_chunks[path], key=lambda item: item[0])
            budgeted_prefix = note_prefixes[path]
            first_prefix = ordered[0][1]
            lead_prefix = first_prefix if first_prefix and len(first_prefix) <= len(budgeted_prefix) else budgeted_prefix
            texts = [t for _, _, t in ordered]
            by_score = [t for _, _, t in note_chunks[path]]  # appended best-first
            chunks_text = "\n\n---\n\n".join(texts)
            if excerpt:
                # Same token share the note's chunks took, filled with its best turns from the whole note.
                chunks_text = _note_excerpt(vault, path, query, count_tokens(chunks_text), by_score) or chunks_text
            blocks.append(f"{note_headers[path]}\n\n{lead_prefix}{chunks_text}")
        return _envelope(f"## Recall: {query}\n\n" + "\n\n".join(blocks), sources=len(note_order))

    out = render(_EXCERPT_NOTES)
    if _EXCERPT_NOTES and count_tokens(out) > budget_tokens:
        out = render(False)  # never let excerpting push a response past the budget the chunks fit in
    return out


def _chapter_int(meta: dict, key: str) -> int | None:
    raw = meta.get(key)
    if raw is None or raw == "" or str(raw).strip().lower() == "null":
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _visible_at_chapter(meta: dict, max_chapter: int) -> bool:
    """True iff note's temporal frontmatter is visible at *max_chapter* (zero look-ahead)."""
    for gate_key in ("revealed_at_chapter", "source_chapter", "valid_from_chapter"):
        val = _chapter_int(meta, gate_key)
        if val is not None and val > max_chapter:
            return False
    valid_to = _chapter_int(meta, "valid_to_chapter")
    if valid_to is not None and valid_to <= max_chapter:
        return False
    return True


def _memory_weight(
    path: Path,
    now: datetime,
    include_expired: bool,
    include_superseded: bool = False,
    max_chapter: int | None = None,
) -> tuple[float | None, str]:
    """Score multiplier for a hit, and what superseded it ("" if nothing).

    The multiplier is its confidence if it is agent memory, else 1; None when
    it is agent memory past ``updated + ttl_days``, superseded and
    *include_superseded* is off, or outside the *max_chapter* visibility window.
    """
    from alaya.cache import _parse_frontmatter

    try:
        meta = _parse_frontmatter(path.read_text())
    except OSError:
        return 1.0, ""
    if max_chapter is not None and not _visible_at_chapter(meta, max_chapter):
        return None, ""
    superseded_by = meta.get("superseded_by", "")
    # When temporal gating is active and a note carries an explicit valid_to_chapter
    # window, that window governs whether supersession has happened yet at max_chapter.
    has_temporal_end = max_chapter is not None and _chapter_int(meta, "valid_to_chapter") is not None
    drop_superseded = bool(superseded_by) and not include_superseded and not has_temporal_end
    return _weight(meta, now, include_expired, drop_superseded), (
        "" if has_temporal_end else superseded_by
    )


def _weight(meta: dict, now: datetime, include_expired: bool, dropped: bool) -> float | None:
    if dropped:
        return None
    if meta.get("type") != AGENT_MEMORY_TYPE:
        return 1.0
    if not include_expired and _expired(meta, now):
        return None
    confidence = _confidence(meta)
    return 1.0 if confidence is None else confidence


def _expired(meta: dict, now: datetime) -> bool:
    """Past ``updated + ttl_days``; a note without a usable ttl never expires.

    Nor does a note that supersedes another: it holds the current version, and
    expiring it would hide the fact while the old version stays superseded (#344).
    """
    if meta.get("supersedes"):
        return False
    try:
        updated = datetime.fromisoformat(meta["updated"])
        if updated.tzinfo is None:
            updated = updated.replace(tzinfo=UTC)
        return updated + timedelta(days=float(meta["ttl_days"])) < now
    except (KeyError, ValueError):
        return False


def _confidence(meta: dict) -> float | None:
    try:
        return min(1.0, max(0.0, float(meta["confidence"])))
    except (KeyError, ValueError):
        return None


def _weigh_memory(
    results: list[dict],
    vault: Path,
    include_expired: bool,
    include_superseded: bool = False,
    max_chapter: int | None = None,
) -> list[dict]:
    """Drop expired, superseded, or future-chapter memory and weight by confidence."""
    now = datetime.now(UTC)
    seen: dict[str, tuple[float | None, str]] = {}
    out = []
    for r in results:
        if r["path"] not in seen:
            # nosemgrep: semgrep.alaya-path-traversal -- r["path"] comes from the vault index, not the caller
            seen[r["path"]] = _memory_weight(
                vault / r["path"],
                now,
                include_expired,
                include_superseded,
                max_chapter=max_chapter,
            )
        w, superseded_by = seen[r["path"]]
        if w is None:
            continue
        if w != 1.0:
            r = {**r, "score": r["score"] * w}
        out.append({**r, "superseded_by": superseded_by} if superseded_by else r)
    if any(w not in (None, 1.0) for w, _ in seen.values()):
        out.sort(key=lambda r: r["score"], reverse=True)
    return out


# --- memory_checkpoint -----------------------------------------------------

def _render_checkpoint(
    session_id: str,
    agent: str,
    summary_md: str,
    open_items: list[str],
    decisions: list[str],
    entities: list[str],
    confidence: float,
    ttl_days: int,
) -> str:
    now = datetime.now(UTC).replace(microsecond=0).isoformat()
    lines = [
        "---",
        f"title: {_yaml_quote(f'Checkpoint {session_id}')}",
        f"type: {AGENT_MEMORY_TYPE}",
        "kind: checkpoint",
        f"session: {session_id}",
        f"agent: {agent}",
        f"confidence: {confidence}",
        f"ttl_days: {ttl_days}",
        f"updated: {now}",
        "---",
        "",
        f"# Checkpoint — {session_id}",
        "",
        "## Summary",
        "",
        summary_md.strip() or "_(none)_",
        "",
        "## Decisions",
        "",
    ]
    lines += [f"- {d}" for d in decisions] or ["_(none)_"]
    lines += ["", "## Open items", ""]
    lines += [f"- [ ] {o}" for o in open_items] or ["_(none)_"]
    lines += ["", "## Entities", ""]
    # Wikilinks so graph_rag connects this session to people/project notes.
    lines += [" ".join(f"[[{e}]]" for e in entities)] if entities else ["_(none)_"]
    lines += [""]
    return "\n".join(lines)


def memory_checkpoint(
    session_id: str,
    agent: str,
    summary_md: str,
    vault: Path,
    open_items: list[str] | None = None,
    decisions: list[str] | None = None,
    entities: list[str] | None = None,
    confidence: float = 0.7,
    ttl_days: int = 30,
    supersedes: list[str] | None = None,
    backend=None,
) -> str:
    """Write (or overwrite) the checkpoint for *session_id*. Returns its path.

    Each note in *supersedes* is marked replaced by this checkpoint.
    """
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be between 0.0 and 1.0, got {confidence}")

    path = _checkpoint_path(vault, session_id, backend)
    for old in supersedes or []:
        _note_path(old, vault, backend)  # fail before writing anything
    content = _render_checkpoint(
        _safe_session_id(session_id), agent, summary_md,
        open_items or [], decisions or [], entities or [], confidence, ttl_days,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with get_path_lock(path):
        existed = path.exists()
        atomic_write(path, content)

    relative = str(path.relative_to(vault))
    emit(NoteEvent(EventType.MODIFIED if existed else EventType.CREATED, relative))
    for old in supersedes or []:
        memory_supersede(old, relative, vault, backend=backend)
    return relative


# --- memory_supersede ------------------------------------------------------

def _note_path(ref: str, vault: Path, backend=None) -> Path:
    """A vault-relative path, or a [[wikilink]] the backend resolves."""
    ref = ref.strip()
    if ref.startswith("[[") and ref.endswith("]]"):
        target = backend.resolve_wikilink(ref[2:-2].split("|")[0].strip()) if backend else None
        if target is None:
            raise FileNotFoundError(f"No note for {ref}")
        path = resolve_note_path(str(target.resolve().relative_to(vault.resolve())), vault)
    else:
        path = resolve_note_path(ref, vault)
    if not path.is_file():
        raise FileNotFoundError(f"No note at {ref}")
    return path


def _link_key(path: Path, vault: Path, backend=None, content: str | None = None) -> str:
    """Wikilink key for *path*. Stem-based keys under the agent dir are vault-relative
    (``agents/s1/checkpoint``): every checkpoint shares the stem ``checkpoint``."""
    content = path.read_text() if content is None else content
    key = backend.note_link_key(path, content) if backend else path.stem
    root = vault.resolve()
    if key == path.stem and path.resolve().is_relative_to(root / _agent_dir(vault, backend)):
        return str(path.resolve().relative_to(root).with_suffix(""))
    return key


def _link(path: Path, vault: Path, backend=None) -> str:
    return f"[[{_link_key(path, vault, backend)}]]"


def memory_supersede(old: str, new: str, vault: Path, reason: str = "", backend=None) -> str:
    """Mark note *old* replaced by note *new*, keeping both.

    *old* gets ``superseded_by`` and a dated line with *reason*; *new* gets
    *old* added to ``supersedes``. Each takes a path or a [[wikilink]].
    """
    from alaya.cache import _parse_frontmatter

    old_path, new_path = _note_path(old, vault, backend), _note_path(new, vault, backend)
    if old_path == new_path:
        raise ValueError("A note cannot supersede itself")
    first, second = sorted((old_path, new_path))  # one lock order, no deadlock
    with get_path_lock(first), get_path_lock(second):
        old_link, new_link = _link(old_path, vault, backend), _link(new_path, vault, backend)
        old_text = _set_frontmatter_field(old_path.read_text(), "superseded_by", new_link)
        note = f"Superseded by {new_link} on {datetime.now(UTC).date().isoformat()}"
        if reason.strip():
            note += f": {' '.join(reason.split())}"
        old_text = old_text.rstrip("\n") + f"\n\n> {note}\n"

        new_text = new_path.read_text()
        listed = _parse_frontmatter(new_text).get("supersedes") or []
        listed = [listed] if isinstance(listed, str) else [str(x) for x in listed]
        if old_link not in listed:
            new_text = _set_frontmatter_field(new_text, "supersedes", listed + [old_link])

        atomic_write(old_path, old_text)
        atomic_write(new_path, new_text)

    old_rel, new_rel = str(old_path.relative_to(vault.resolve())), str(new_path.relative_to(vault.resolve()))
    emit(NoteEvent(EventType.MODIFIED, old_rel))
    emit(NoteEvent(EventType.MODIFIED, new_rel))
    return f"{old_rel} superseded by {new_rel}"


# --- memory_stale ----------------------------------------------------------

def _near_duplicates(vault: Path, paths: set[str], threshold: float) -> list[tuple[str, str, float]]:
    """Pairs of agent-memory notes whose mean chunk vectors are at least *threshold* alike.

    shortcut: all-pairs cosine over every memory note, fine to a few thousand
    notes; move to the store's ANN search if agent memory grows past that.
    """
    import numpy as np

    from alaya.index.store import get_store

    try:
        rows = (
            get_store(vault)._get_table().search()
            .where(f"note_type = '{AGENT_MEMORY_TYPE}'")
            .select(["path", "vector"]).limit(100_000).to_list()
        )
    except Exception as e:  # noqa: BLE001 — no index yet: report the other groups
        logger.debug("near-duplicate scan skipped: %s", e)
        return []
    by_path: dict[str, list] = {}
    for r in rows:
        if r["path"] in paths:
            by_path.setdefault(r["path"], []).append(r["vector"])
    names = sorted(by_path)
    if len(names) < 2:
        return []
    vectors = np.array([np.mean(by_path[n], axis=0) for n in names])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12
    sims = vectors @ vectors.T
    pairs = [
        (names[i], names[j], float(sims[i, j]))
        for i in range(len(names)) for j in range(i + 1, len(names))
        if sims[i, j] >= threshold
    ]
    return sorted(pairs, key=lambda p: -p[2])


def memory_stale(
    vault: Path,
    scope: str | None = None,
    limit: int = 50,
    budget_tokens: int = DEFAULT_STALE_BUDGET,
    low_confidence: float = LOW_CONFIDENCE,
    similarity: float = DUPLICATE_SIMILARITY,
    backend=None,
) -> str:
    """Agent memory that needs upkeep, grouped: expired, low_confidence,
    near_duplicates and orphans (no links in or out). At most *limit* items
    per group, trimmed to *budget_tokens*.

    alaya only finds these; the calling model decides what to merge,
    supersede or delete.
    """
    from alaya.cache import _parse_frontmatter
    from alaya.vault import iter_vault_md

    if budget_tokens <= 0 or limit <= 0:
        raise ValueError("budget_tokens and limit must be positive")
    root = resolve_note_path(scope, vault, allow_dir=True) if scope else vault.resolve()
    link_re = re.compile(r"\[\[([^\]|#]+)")

    now = datetime.now(UTC)
    memory: dict[str, tuple[dict, str, set[str]]] = {}  # path -> meta, link key, outlinks
    inlinks: dict[str, set[str]] = {}  # link key -> paths linking to it
    for md in iter_vault_md(vault):
        try:
            content = md.read_text()
        except OSError:
            continue
        rel = str(md.relative_to(vault))
        outlinks = {m.strip() for m in link_re.findall(content)}
        for target in outlinks:
            inlinks.setdefault(target, set()).add(rel)
        meta = _parse_frontmatter(content)
        if meta.get("type") == AGENT_MEMORY_TYPE and md.resolve().is_relative_to(root):
            key = _link_key(md, vault, backend, content)
            memory[rel] = (meta, key, outlinks)

    groups: dict[str, list[str]] = {"expired": [], "low_confidence": [], "near_duplicates": [], "orphans": []}
    for rel in sorted(memory):
        meta, key, outlinks = memory[rel]
        if _expired(meta, now):
            groups["expired"].append(f"`{rel}` — updated {meta['updated']}, ttl {meta['ttl_days']} days")
        confidence = _confidence(meta)
        if confidence is not None and confidence < low_confidence:
            groups["low_confidence"].append(f"`{rel}` — confidence {confidence}")
        if not outlinks and not (inlinks.get(key, set()) - {rel}):
            groups["orphans"].append(f"`{rel}`")
    groups["near_duplicates"] = [
        f"`{a}` ≈ `{b}` ({sim:.2f})" for a, b, sim in _near_duplicates(vault, set(memory), similarity)
    ]

    lines = [f"## Stale memory: {len(memory)} agent-memory notes scanned", ""]
    for name, items in groups.items():
        more = f", first {limit}" if len(items) > limit else ""
        lines += [f"### {name} ({len(items)}{more})", ""]
        lines += [f"- {i}" for i in items[:limit]] or ["_(none)_"]
        lines.append("")
    body, truncated = truncate_to_tokens("\n".join(lines).rstrip(), max(1, budget_tokens - _ENVELOPE_TOKENS))
    if truncated:
        body += "\n\n…[truncated; lower limit or narrow scope]"
    return _envelope(body)


# --- memory_resume ---------------------------------------------------------

def memory_resume(
    session_id: str,
    vault: Path,
    budget_tokens: int = DEFAULT_RESUME_BUDGET,
    backend=None,
    cache=None,
) -> str:
    """Return the checkpoint for *session_id* plus its 1-hop linked notes.

    This is the handoff document a fresh-context loop iteration starts from.
    """
    if budget_tokens <= 0:
        raise ValueError("budget_tokens must be positive")

    path = _checkpoint_path(vault, session_id, backend)
    if not path.exists():
        return _envelope(
            f"No checkpoint for session {session_id!r}. "
            "Call memory_checkpoint first, or start from the task brief.",
            sources=0,
        )

    checkpoint = path.read_text()
    remaining = max(0, budget_tokens - _ENVELOPE_TOKENS)
    body, truncated = truncate_to_tokens(checkpoint, remaining)
    used = count_tokens(body)
    sources = 1

    if truncated:
        return _envelope(body + "\n\n…[checkpoint truncated to budget]", sources=sources)

    # 1-hop expansion: pull the notes the checkpoint links to, budget permitting.
    linked = _linked_notes(checkpoint, vault, backend)
    if linked:
        parts = [body, "\n---\n\n## Linked context\n"]
        used += 10
        for rel_path, text in linked:
            header = f"### `{rel_path}`\n"
            cost = count_tokens(header) + 2
            if used + cost >= remaining:
                break
            snippet, was_cut = truncate_to_tokens(text, remaining - used - cost)
            if not snippet:
                break
            if was_cut:
                snippet += f"\n\n…[truncated; get_note(\"{rel_path}\")]"
            parts.append(f"{header}\n{snippet}\n")
            used += count_tokens(snippet) + cost
            sources += 1
        body = "\n".join(parts)

    return _envelope(body, sources=sources)


def _linked_notes(content: str, vault: Path, backend=None) -> list[tuple[str, str]]:
    """Resolve wikilinks in *content* to (relative_path, text) pairs."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for link in re.findall(r"\[\[([^\]|#]+)", content):
        name = link.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        if backend:
            target = backend.resolve_wikilink(name)
        else:
            try:  # link text comes from note content: keep it inside the vault
                target = resolve_note_path(f"{name}.md", vault)
            except ValueError:
                continue
        if target is None or not target.exists():
            continue
        try:
            out.append((str(target.relative_to(vault)), target.read_text()))
        except (OSError, ValueError) as e:
            logger.debug("Skipping linked note %s: %s", name, e)
    return out


# --- GET /memory/context (HTTP mode) ----------------------------------------

_MAX_CONTEXT_K = 20


async def _memory_context_http(request, vault: Path):
    """``GET /memory/context?q=...&k=3``: top-k chunks as JSON for pre-flight middleware (#146).

    fastmcp's ``mcp.auth`` does not cover custom routes, so ALAYA_HTTP_TOKEN is checked here.
    """
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse

    token = os.environ.get("ALAYA_HTTP_TOKEN", "").strip()
    if token:
        given = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(given, f"Bearer {token}".encode()):
            return JSONResponse(
                {"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
    query = request.query_params.get("q", "").strip()
    try:
        k = int(request.query_params.get("k", "3"))
    except ValueError:
        k = 0
    if not query or not 1 <= k <= _MAX_CONTEXT_K:
        return JSONResponse({"error": f"need q and an integer k in 1..{_MAX_CONTEXT_K}"}, status_code=400)
    raw_mc = request.query_params.get("max_chapter")
    max_chapter: int | None = None
    if raw_mc is not None and raw_mc != "":
        try:
            max_chapter = int(raw_mc)
        except ValueError:
            return JSONResponse({"error": "max_chapter must be a non-negative integer"}, status_code=400)
        if max_chapter < 0:
            return JSONResponse({"error": "max_chapter must be a non-negative integer"}, status_code=400)

    if max_chapter is not None:
        results = await run_in_threadpool(get_memory_context, query, vault, k, max_chapter=max_chapter)
    else:
        results = await run_in_threadpool(get_memory_context, query, vault, k)
    if results is None:
        return JSONResponse({"error": "no vector index; call vault_health"}, status_code=503)
    rows = []
    for r in results:
        row = {"path": r["path"], "title": r["title"], "score": float(r["score"]), "text": r.get("text", "")}
        if r.get("superseded_by"):
            row["superseded_by"] = r["superseded_by"]
        rows.append(row)
    return JSONResponse({"query": query, "results": rows})


# --- FastMCP tool registration ---------------------------------------------

def _register(mcp: FastMCP, vault: Path, backend=None, cache=None) -> None:
    @mcp.custom_route("/memory/context", methods=["GET"])
    async def memory_context_route(request):
        return await _memory_context_http(request, vault)

    @mcp.tool(name="memory_recall")
    def memory_recall_tool(
        query: str,
        budget_tokens: int = DEFAULT_RECALL_BUDGET,
        scope: str = "",
        include_types: list[str] | None = None,
        since: str = "",
        include_expired: bool = False,
        include_superseded: bool = False,
        max_chapter: int | None = None,
        max_chunks_per_note: int = DEFAULT_MAX_CHUNKS_PER_NOTE,
        rerank: bool = False,
        graph_expand: bool | None = None,
        relevance_margin: float | None = None,
        min_score: float | None = None,
    ) -> str:
        """Retrieve vault context for a query, trimmed to a token budget.

        One call instead of search-then-read-each-hit: returns the matching
        text directly, never exceeding budget_tokens. Each note gets the tokens
        of up to max_chunks_per_note chunks under one heading: its best chunk
        plus its other query-matching turns, in document order. Set rerank=True for second-stage
        reranking, relevance_margin for adaptive token trimming (e.g. 2.0 for
        reranker logit-margin cutoff that saves ~40% tokens, or 0.15-0.25 for
        fast zero-reranker score trimming), min_score (0-1, reranks) to return
        nothing when no hit's reranker relevance probability reaches it, or
        graph_expand=True/False to force bi-temporal PPR graph expansion on or off
        (left unset, it runs only for multi-hop questions such as "the project
        reviewed in meeting X"). Restrict to a directory with scope, to
        specific frontmatter types with include_types, or to notes modified on
        or after since (YYYY-MM-DD). Agent memory past its ttl_days is left out
        unless include_expired; low-confidence memory ranks lower. Notes
        replaced via memory_supersede are left out unless include_superseded.
        Notes with a frontmatter date show it; for "now"/"current" questions, of
        close hits about the same named entity, the newest comes first. Pass max_chapter to enforce reveal-safe temporal gating (drops notes
        beyond that chapter). The response ends with a token_count comment.
        """
        try:
            return memory_recall(
                query, vault, budget_tokens=budget_tokens, scope=scope or None,
                include_types=include_types or None, since=since or None,
                include_expired=include_expired, include_superseded=include_superseded,
                max_chapter=max_chapter, max_chunks_per_note=max_chunks_per_note,
                rerank=rerank, graph_expand=graph_expand,
                relevance_margin=relevance_margin, min_score=min_score,
                backend=backend, cache=cache,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="memory_checkpoint")
    def memory_checkpoint_tool(
        session_id: str,
        agent: str,
        summary_md: str,
        open_items: list[str] | None = None,
        decisions: list[str] | None = None,
        entities: list[str] | None = None,
        confidence: float = 0.7,
        ttl_days: int = 30,
        supersedes: list[str] | None = None,
    ) -> str:
        """Persist an agent session summary to the vault as a durable checkpoint.

        Call this when compacting context or finishing a loop iteration.
        Entities are written as wikilinks so the checkpoint joins the note
        graph. Overwrites any previous checkpoint for the same session_id.
        supersedes lists notes (paths or [[links]]) this checkpoint replaces.
        """
        try:
            path = memory_checkpoint(
                session_id, agent, summary_md, vault,
                open_items=open_items, decisions=decisions, entities=entities,
                confidence=confidence, ttl_days=ttl_days, supersedes=supersedes,
                backend=backend,
            )
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))
        return f"Checkpoint saved: {path}"

    @mcp.tool(name="memory_stale")
    def memory_stale_tool(scope: str = "", limit: int = 50, budget_tokens: int = DEFAULT_STALE_BUDGET) -> str:
        """Find agent memory that needs upkeep: expired (past ttl_days),
        low_confidence, near_duplicates (similar embeddings) and orphans (no
        links in or out). Returns paths only; read them with get_note, then
        merge with memory_supersede or remove with delete_note.
        """
        try:
            return memory_stale(vault, scope=scope or None, limit=limit,
                                budget_tokens=budget_tokens, backend=backend)
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="memory_supersede")
    def memory_supersede_tool(old: str, new: str, reason: str = "") -> str:
        """Mark note old as replaced by note new, keeping both for history.

        Use when a decision or fact changes: memory_recall then returns new
        and leaves old out. Takes vault paths or [[wikilinks]]; the reason is
        appended to old.
        """
        try:
            return memory_supersede(old, new, vault, reason=reason, backend=backend)
        except FileNotFoundError as e:
            return error(NOT_FOUND, str(e))
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))

    @mcp.tool(name="memory_resume")
    def memory_resume_tool(
        session_id: str,
        budget_tokens: int = DEFAULT_RESUME_BUDGET,
    ) -> str:
        """Rebuild working memory for a session from its checkpoint.

        Returns the latest checkpoint plus the notes it links to, trimmed to
        budget_tokens. Start a fresh-context iteration from this instead of
        replaying conversation history.
        """
        try:
            return memory_resume(
                session_id, vault, budget_tokens=budget_tokens,
                backend=backend, cache=cache,
            )
        except ValueError as e:
            return error(INVALID_ARGUMENT, str(e))
