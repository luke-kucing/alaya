"""LoCoMo retrieval & token-efficiency benchmark for memory_recall.

Evaluates ``alaya`` on Snap Research's LoCoMo dataset (``locomo10.json``:
10 multi-session conversations, ~1,986 QA pairs across single-hop, multi-hop,
temporal, open-domain, and adversarial categories).

For each conversation, its sessions are indexed once into a fresh vault and
every QA question is evaluated with ``memory_recall(question, budget_tokens=N)``:

- ``session_recall_all``: every gold session referenced by ``evidence`` was returned
- ``evidence_hit_any``: at least one gold ``dia_id`` turn appears in recalled chunks
- ``evidence_hit_all``: every gold ``dia_id`` turn appears in recalled chunks
- ``avg_context_tokens`` & compression ratio vs full conversation history
- ``median_query_ms`` (local ONNX, $0 per query, zero LLM calls)
- ``abstain_rate`` on adversarial (category 5) questions, whose premise is false,
  next to ``false_abstain_rate`` on categories 1-4 (share returning nothing).
  Pass ``--no-include-adversarial`` to skip category 5.
- ``--answer`` (needs ``OPENAI_API_KEY``): end-to-end J-score. A reader LLM answers from the
  recalled context and a judge grades it with Mem0's LoCoMo prompts (``tests/eval/answer.py``,
  docs/benchmarks/accuracy.md), plus ``oracle`` (gold sessions) and ``full-context`` rows.
  Category 5 is never answered, as in Mem0's protocol.

    make eval-locomo
    uv run python -m tests.eval.locomo.run --budgets 500,1000,2000,4000
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import date, datetime
from functools import lru_cache, partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tests.eval.answer import (
    CONTEXT_WINDOW,
    DEFAULT_MODEL,
    MEM0_READER_MAX_TOKENS,
    Answerer,
    accuracy_markdown,
    accuracy_summary,
    answer_all,
    make_answerer,
)
from tests.eval.longmemeval.run import FLOORS, abstention_markdown, abstention_summary

HERE = Path(__file__).parent
DATA = HERE / "data" / "locomo10.json"
RESULTS = HERE.parent / "results"
logger = logging.getLogger("locomo")

CATEGORY_NAMES: dict[int, str] = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}

VARIANTS: dict[str, dict[str, Any]] = {
    "base": {},
    # memory_recall before #364: PPR graph expansion never runs unless asked for.
    "graph-off": {"graph_expand": False},
    "c1": {"max_chunks_per_note": 1},
    # memory_recall before #377: each note shows its retrieved chunks, not its query-matching turns.
    "chunks": {"excerpt": False},
    "trim-0.15": {"relevance_margin": 0.15},
    "trim-0.25": {"relevance_margin": 0.25},
    "rerank": {"rerank": True},
    "decide-rel-2": {"relevance_margin": 2.0, "rerank": True},
    "bm25": {"baseline": "bm25"},
    "dense": {"baseline": "dense"},
    # Floors come from LongMemEval calibration; LoCoMo is the holdout, never tune them here.
    **{f"floor-{p}": {"min_score": p, "rerank": True} for p in FLOORS},
}
_BASELINE_NOTES = 20
ADVERSARIAL = 5  # no gold answer; Mem0's J-score skips it
# Full-context row only when the whole conversation, the prompt and the answer fit the window.
_FULL_CONTEXT_MAX = CONTEXT_WINDOW - MEM0_READER_MAX_TOKENS - 1_000

_RECALLED_RE = re.compile(r"^### .*?`sessions/([^`]+)\.md`", re.MULTILINE)
_DIA_ID_RE = re.compile(r"[A-Za-z]+\d+:\d+")
_SESSION_KEY_RE = re.compile(r"^session_(\d+)$")


def parse_evidence_ids(raw_evidence: list[str] | str | None) -> list[str]:
    """Extract normalized ``dia_id`` tokens from LoCoMo's ``evidence`` field.

    Handles both ``["D1:3", "D2:5"]`` and semicolon-joined entries like ``["D1:3; D2:5"]``.
    """
    if not raw_evidence:
        return []
    items = [raw_evidence] if isinstance(raw_evidence, str) else list(raw_evidence)
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        for match in _DIA_ID_RE.findall(str(item)):
            tok = match.upper()
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def parse_locomo_date(raw: str | None) -> str:
    """Best-effort parse of LoCoMo session timestamps into YYYY-MM-DD."""
    if not raw:
        return ""
    cleaned = raw.strip()
    # Common format: "1:56 pm on 8 May, 2023" or "7 May 2023, 10:00"
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", cleaned)
    if m:
        day, month, year = m.group(1), m.group(2), m.group(3)
        for fmt in ("%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(f"{day} {month} {year}", fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
    m_iso = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", cleaned)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    return ""


def extract_sessions(conversation: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    """Return sorted list of ``(session_num, date_time_str, turns)`` from a LoCoMo conversation."""
    sessions: list[tuple[int, str, list[dict[str, Any]]]] = []
    for key, val in conversation.items():
        m = _SESSION_KEY_RE.match(key)
        if m and isinstance(val, list):
            num = int(m.group(1))
            when = str(conversation.get(f"session_{num}_date_time") or "")
            sessions.append((num, when, val))
    sessions.sort(key=lambda item: item[0])
    return sessions


def session_stem(session_num: int) -> str:
    return f"session_{session_num:02d}"


def format_session_note(
    session_num: int,
    when: str,
    turns: list[dict[str, Any]],
    speaker_a: str = "",
    speaker_b: str = "",
) -> str:
    iso = parse_locomo_date(when)
    speakers = f" ({speaker_a} & {speaker_b})" if speaker_a and speaker_b else ""
    lines = [
        "---",
        f"title: Session {session_num}{speakers}",
        f"date: {iso}" if iso else "date: ''",
        "---",
        "",
        f"# Session {session_num} ({when or 'undated'})",
        "",
    ]
    for turn in turns:
        speaker = turn.get("speaker") or "Speaker"
        text = (turn.get("text") or "").strip()
        caption = (turn.get("blip_caption") or "").strip()
        if caption:
            text = f"{text} [Image: {caption}]" if text else f"[Image: {caption}]"
        if text:
            lines += [f"**{speaker}:** {text}", ""]
    return "\n".join(lines)


def recalled_sessions(output: str) -> list[str]:
    return _RECALLED_RE.findall(output)


def _norm_ws(text: str) -> str:
    return " ".join(text.split()).lower()


def score_qa(
    output: str,
    gold_sessions: list[str],
    gold_turn_texts: list[str],
) -> dict[str, Any]:
    recalled = recalled_sessions(output)
    recalled_set = set(recalled)
    gold_set = set(gold_sessions)
    sess_any = bool(recalled_set & gold_set) if gold_set else False
    sess_all = (gold_set <= recalled_set) if gold_set else False

    norm_out = _norm_ws(output)
    hits = 0
    for turn_text in gold_turn_texts:
        needle = _norm_ws(turn_text)[:80]
        if needle and needle in norm_out:
            hits += 1
    ev_any = hits > 0 if gold_turn_texts else False
    ev_all = (hits == len(gold_turn_texts)) if gold_turn_texts else False
    return {
        "session_recall_any": sess_any,
        "session_recall_all": sess_all,
        "evidence_hit_any": ev_any,
        "evidence_hit_all": ev_all,
        "returned": len(recalled_set),
    }


def _baseline_context(kind: str, query: str, vault: Path, **_ignored) -> list[dict]:
    from alaya.index.embedder import embed_query
    from alaya.index.store import _vector_search, get_store, keyword_search

    store = get_store(vault)
    if kind == "bm25":
        return keyword_search(query, store, limit=_BASELINE_NOTES)
    return _vector_search(embed_query(query), store, None, _BASELINE_NOTES * 4, _BASELINE_NOTES)


def run_sample(
    sample: dict[str, Any],
    sample_idx: int,
    budgets: list[int],
    variants: dict[str, dict[str, Any]],
    *,
    include_adversarial: bool = True,
    max_qa_per_conv: int | None = None,
    answerer: Answerer | None = None,
    answers: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Index one LoCoMo conversation and evaluate all its QA pairs across variants & budgets.

    With *answerer*, graded answers for categories 1-4 go to *answers*: per (variant, budget),
    plus ``oracle`` (gold sessions) and ``full-context`` (whole conversation) rows."""
    from alaya.index.embedder import clear_query_cache
    from alaya.index.reindex import reindex_all
    from alaya.index.store import get_store, reset_store
    from alaya.tokens import count_tokens
    from alaya.tools import memory, search
    from alaya.tools.memory import memory_recall

    sample_id = str(sample.get("sample_id") or f"conv-{sample_idx}")
    conv = sample.get("conversation") or {}
    speaker_a = str(conv.get("speaker_a") or "")
    speaker_b = str(conv.get("speaker_b") or "")
    sessions = extract_sessions(conv)

    dia_to_session: dict[str, str] = {}
    dia_to_text: dict[str, str] = {}

    rows: list[dict[str, Any]] = []
    latencies: list[dict[str, Any]] = []
    notes: dict[str, str] = {}
    jobs: list = []

    with tempfile.TemporaryDirectory(prefix="alaya-locomo-") as tmp:
        vault = Path(tmp)
        (vault / "sessions").mkdir()
        conv_tokens = 0
        for num, when, turns in sessions:
            stem = session_stem(num)
            note_text = format_session_note(num, when, turns, speaker_a, speaker_b)
            conv_tokens += count_tokens(note_text)
            notes[stem] = note_text
            (vault / "sessions" / f"{stem}.md").write_text(note_text)
            for turn in turns:
                did = str(turn.get("dia_id") or "").strip().upper()
                txt = (turn.get("text") or "").strip()
                if did:
                    dia_to_session[did] = stem
                    if txt:
                        dia_to_text[did] = txt

        t0 = time.monotonic()
        store = get_store(vault)
        indexed = reindex_all(vault, store)
        store.ensure_fts_index()
        conv_cost = {
            "sample_id": sample_id,
            "sessions": len(sessions),
            "conv_tokens": conv_tokens,
            "chunks": indexed.chunks_created,
            "index_seconds": round(time.monotonic() - t0, 2),
        }

        qa_items = list(sample.get("qa") or [])
        if not include_adversarial:
            qa_items = [q for q in qa_items if int(q.get("category", 0)) != 5]
        if max_qa_per_conv is not None:
            qa_items = qa_items[:max_qa_per_conv]

        corrective = search._run_corrective_search
        ranked: dict[str, tuple[Any, float]] = {}  # reranked candidates, shared by every variant

        for variant, raw_opts in variants.items():
            opts = dict(raw_opts)
            baseline = opts.pop("baseline", None)
            max_chunks_per_note = opts.pop("max_chunks_per_note", None)
            rerank = opts.pop("rerank", None)
            relevance_margin = opts.pop("relevance_margin", None)
            min_score = opts.pop("min_score", None)
            graph_expand = opts.pop("graph_expand", None)
            excerpt = opts.pop("excerpt", True)

            fetch = memory.get_memory_context if baseline is None else partial(_baseline_context, baseline)

            for qa_idx, qa in enumerate(qa_items):
                cat_num = int(qa.get("category", 0))
                category = CATEGORY_NAMES.get(cat_num, f"cat-{cat_num}")
                question = str(qa.get("question") or "").strip()
                if not question:
                    continue

                ev_ids = parse_evidence_ids(qa.get("evidence"))
                gold_sessions = list(dict.fromkeys(
                    dia_to_session[d] for d in ev_ids if d in dia_to_session
                ))
                gold_texts = [dia_to_text[d] for d in ev_ids if d in dia_to_text]

                clear_query_cache()
                cached_fetch = lru_cache(maxsize=None)(fetch)
                seen: dict[str, Any] = {}

                def fetch_once(*a, _cached=cached_fetch, _seen=seen, **kw):
                    t = time.perf_counter()
                    res = _cached(*a, **kw)
                    _seen.setdefault("ms", (time.perf_counter() - t) * 1000 + _seen.get("rerank_ms", 0.0))
                    return res

                def search_once(*a, _seen=seen, _opts=opts, **kw):
                    # min_score is applied after search, so floor-* variants reuse one reranked list.
                    if not kw.get("rerank"):
                        return corrective(*a, **_opts, **kw)
                    key = repr((a, sorted({**_opts, **kw}.items())))  # variant opts too, or two rerank variants could share a list
                    if key not in ranked:
                        t = time.perf_counter()
                        ranked[key] = (corrective(*a, **_opts, **kw), (time.perf_counter() - t) * 1000)
                    res, ms = ranked[key]
                    _seen["rerank_ms"] = ms  # a cache hit still reports the rerank cost it saved
                    return copy.deepcopy(res)

                recall_kw: dict[str, Any] = {}
                if max_chunks_per_note is not None:
                    recall_kw["max_chunks_per_note"] = max_chunks_per_note
                if rerank is not None:
                    recall_kw["rerank"] = rerank
                if relevance_margin is not None:
                    recall_kw["relevance_margin"] = relevance_margin
                if min_score is not None:
                    recall_kw["min_score"] = min_score
                if graph_expand is not None:
                    recall_kw["graph_expand"] = graph_expand

                with patch.object(search, "_run_corrective_search", search_once), \
                     patch.object(memory, "get_memory_context", fetch_once), \
                     patch.object(memory, "_EXCERPT_NOTES", excerpt):
                    for budget in budgets:
                        out = memory_recall(question, vault, budget_tokens=budget, **recall_kw)
                        metrics = score_qa(out, gold_sessions, gold_texts)
                        rows.append({
                            "sample_id": sample_id,
                            "qa_idx": qa_idx,
                            "category": category,
                            "variant": variant,
                            "budget": budget,
                            "conv_tokens": conv_tokens,
                            "context_tokens": count_tokens(out),
                            **metrics,
                            **({"is_abstention": True} if cat_num == ADVERSARIAL else {}),
                        })
                        if answerer and cat_num != ADVERSARIAL:
                            jobs.append(({"sample_id": sample_id, "qa_idx": qa_idx, "category": category,
                                          "variant": variant, "budget": budget,
                                          "context_tokens": rows[-1]["context_tokens"]},
                                         partial(answerer.locomo, qa, out)))
                latencies.append({
                    "sample_id": sample_id,
                    "qa_idx": qa_idx,
                    "category": category,
                    "variant": variant,
                    "query_ms": round(seen.get("ms", 0.0), 1),
                })
        reset_store()
    if answerer:
        jobs += context_jobs(sample_id, qa_items, notes, dia_to_session, conv_tokens, answerer)
        answers += answer_all(jobs)
    return rows, latencies, conv_cost


def context_jobs(sample_id: str, qa_items: list[dict[str, Any]], notes: dict[str, str],
                 dia_to_session: dict[str, str], conv_tokens: int, answerer: Answerer) -> list:
    """``oracle`` (gold evidence sessions, the ceiling) and ``full-context`` (every session) jobs, categories 1-4."""
    from alaya.tokens import count_tokens

    full = "\n\n".join(notes.values()) if conv_tokens <= _FULL_CONTEXT_MAX else ""
    jobs = []
    for qa_idx, qa in enumerate(qa_items):
        cat_num = int(qa.get("category", 0))
        if cat_num == ADVERSARIAL or not str(qa.get("question") or "").strip():
            continue
        gold = dict.fromkeys(dia_to_session[d] for d in parse_evidence_ids(qa.get("evidence")) if d in dia_to_session)
        base = {"sample_id": sample_id, "qa_idx": qa_idx, "category": CATEGORY_NAMES.get(cat_num, f"cat-{cat_num}"),
                "budget": 0}
        for variant, context in (("oracle", "\n\n".join(notes[s] for s in sorted(gold))), ("full-context", full)):
            if context:
                jobs.append(({**base, "variant": variant, "context_tokens": count_tokens(context)},
                             partial(answerer.locomo, qa, context)))
    return jobs


def summarize(
    rows: list[dict[str, Any]],
    latencies: list[dict[str, Any]],
    conv_costs: list[dict[str, Any]],
    answers: list[dict[str, Any]] | None = None,
    answer_model: str = "",
) -> dict[str, Any]:
    groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["category"] != "adversarial":
            groups[(r["variant"], r["budget"], "all")].append(r)
        groups[(r["variant"], r["budget"], r["category"])].append(r)

    summary_rows: list[dict[str, Any]] = []
    for (variant, budget, cat), rs in sorted(
        groups.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "all", kv[0][2]),
    ):
        n = len(rs)
        avg_ctx = round(sum(r["context_tokens"] for r in rs) / n)
        avg_conv = round(sum(r["conv_tokens"] for r in rs) / n)
        summary_rows.append({
            "variant": variant,
            "budget": budget,
            "category": cat,
            "n": n,
            "session_recall_all": round(sum(r["session_recall_all"] for r in rs) / n, 3),
            "evidence_hit_any": round(sum(r["evidence_hit_any"] for r in rs) / n, 3),
            "evidence_hit_all": round(sum(r["evidence_hit_all"] for r in rs) / n, 3),
            "avg_context_tokens": avg_ctx,
            "compression_x": round(avg_conv / max(avg_ctx, 1), 1),
        })

    by_variant: dict[str, list[float]] = defaultdict(list)
    for item in latencies:
        by_variant[item["variant"]].append(item["query_ms"])
    timing_rows = []
    for variant, vals in sorted(by_variant.items()):
        vals_sorted = sorted(vals)
        n = len(vals_sorted)
        timing_rows.append({
            "variant": variant,
            "n": n,
            "median_query_ms": round(statistics.median(vals_sorted), 1),
            "p95_query_ms": round(vals_sorted[int(0.95 * (n - 1))], 1),
        })

    cost = {}
    if conv_costs:
        nc = len(conv_costs)
        cost = {
            "conversations": nc,
            "mean_conv_tokens": round(sum(c["conv_tokens"] for c in conv_costs) / nc),
            "mean_sessions": round(sum(c["sessions"] for c in conv_costs) / nc, 1),
            "mean_chunks": round(sum(c["chunks"] for c in conv_costs) / nc),
            "total_index_seconds": round(sum(c["index_seconds"] for c in conv_costs), 2),
        }
    out = {"rows": summary_rows, "timing": timing_rows, "cost": cost, "abstention": abstention_summary(rows)}
    if answers:
        out["accuracy"] = accuracy_summary(answers, answer_groups, answer_model)
    return out


def answer_groups(a: dict[str, Any]) -> list[str]:
    """J-score groups; adversarial (category 5) is out of accuracy, as in Mem0's protocol."""
    return [] if a["category"] == CATEGORY_NAMES[ADVERSARIAL] else ["all", a["category"]]


def markdown(summary: dict[str, Any], meta: dict[str, Any]) -> str:
    reranker_note = f", reranker `{meta['reranker']}`" if meta.get("reranker") else ""
    lines = [
        f"# LoCoMo Retrieval & Token-Efficiency — {meta['date']} @ {meta['git_sha']}",
        "",
        f"Embedder `{meta['embedder']}`{reranker_note}, {meta['minutes']} min.",
        "",
    ]
    cost = summary.get("cost") or {}
    if cost:
        lines += [
            f"{cost['conversations']} conversations (avg {cost['mean_sessions']} sessions, "
            f"{cost['mean_conv_tokens']} tokens, {cost['mean_chunks']} chunks; "
            f"all indexed in {cost['total_index_seconds']} s total).",
            "",
        ]
    if summary.get("timing"):
        lines += [
            "| variant | queries | median query ms | p95 query ms |",
            "|---|---|---|---|",
        ]
        for t in summary["timing"]:
            lines.append(f"| `{t['variant']}` | {t['n']} | {t['median_query_ms']} | {t['p95_query_ms']} |")
        lines.append("")

    if summary.get("accuracy"):
        lines += accuracy_markdown(summary["accuracy"], meta.get("answer_model", ""))
    if summary.get("abstention"):
        lines += abstention_markdown(summary["abstention"])

    lines += [
        "| variant | budget | category | n | session_recall_all | evidence_hit_any | evidence_hit_all | avg tokens | compression |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary["rows"]:
        lines.append(
            f"| `{r['variant']}` | {r['budget']} | {r['category']} | {r['n']} | "
            f"{r['session_recall_all']:.3f} | {r['evidence_hit_any']:.3f} | "
            f"{r['evidence_hit_all']:.3f} | {r['avg_context_tokens']} | {r['compression_x']}× |"
        )
    return "\n".join(lines) + "\n"


def _write_results(stem_name: str, summary: dict[str, Any], meta: dict[str, Any], **raw: Any) -> None:
    md = markdown(summary, meta)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_md = RESULTS / f"{stem_name}.md"
    out_md.write_text(md)
    out_md.with_suffix(".json").write_text(json.dumps({"meta": meta, "summary": summary, **raw}, indent=1))
    print(md)


def merge(paths: list[Path]) -> int:
    """Combine shard outputs into one summary, weighted by question count like a single run."""
    parts = [json.loads(p.read_text()) for p in paths]
    rows, lats, costs, answers = ([x for d in parts for x in d.get(k, [])]
                                  for k in ("rows", "latencies", "conversations", "answers"))
    meta = {**parts[0]["meta"], "shards": len(parts), "minutes": max(d["meta"]["minutes"] for d in parts)}
    summary = summarize(rows, lats, costs, answers, meta.get("answer_model", ""))
    stem = f"{meta['date']}-{meta['git_sha']}-locomo-{meta['embedder']}"
    _write_results(stem, summary, meta, rows=rows, latencies=lats, conversations=costs, answers=answers)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoCoMo retrieval & token-efficiency benchmark.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--budgets", default="500,1000,2000,4000")
    parser.add_argument("--variants", default="base,c1,trim-0.15,trim-0.25,bm25,dense")
    parser.add_argument("--max-convs", type=int, default=None)
    parser.add_argument("--max-qa-per-conv", type=int, default=None)
    parser.add_argument("--include-adversarial", action=argparse.BooleanOptionalAction, default=True,
                        help="evaluate category 5 (adversarial, unanswerable) questions (default: on)")
    parser.add_argument("--out-stem", type=str, default=None)
    parser.add_argument("--answer", action="store_true",
                        help="also answer and grade categories 1-4 with an LLM reader + judge (needs OPENAI_API_KEY)")
    parser.add_argument("--answer-model", default=DEFAULT_MODEL, help="reader and judge model for --answer")
    parser.add_argument("--shard", default=None, help="run only shard I of N, as I/N (0-based), by conversation")
    parser.add_argument("--merge", nargs="+", type=Path, default=None, help="merge shard JSON files and summarize")
    args = parser.parse_args(argv)
    if args.merge:
        return merge(args.merge)
    answerer = make_answerer(args.answer_model) if args.answer else None
    if args.answer and answerer is None:
        print("--answer needs OPENAI_API_KEY.", file=sys.stderr)
        return 2

    if not args.data.exists():
        print(f"No data at {args.data}. Run `make eval-locomo-data` first.", file=sys.stderr)
        return 2

    budgets = [int(b) for b in args.budgets.split(",")]
    variants = {v: VARIANTS[v] for v in args.variants.split(",")}

    samples = json.loads(args.data.read_text())
    if args.max_convs is not None:
        samples = samples[: args.max_convs]
    indexed = list(enumerate(samples))
    shard_suffix = ""
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            print(f"Bad --shard {args.shard}: need 0 <= I < N", file=sys.stderr)
            return 2
        indexed = indexed[i::n]
        shard_suffix = f"-shard{i}of{n}"

    from alaya.index.embedder import clear_query_cache, embed_query
    from alaya.index.models import get_active_model

    embed_query("warmup")
    clear_query_cache()

    t0 = time.monotonic()
    all_rows: list[dict[str, Any]] = []
    all_latencies: list[dict[str, Any]] = []
    conv_costs: list[dict[str, Any]] = []
    answers: list[dict[str, Any]] = []

    for idx, sample in indexed:
        rows, lats, cost = run_sample(
            sample,
            idx,
            budgets,
            variants,
            include_adversarial=args.include_adversarial,
            max_qa_per_conv=args.max_qa_per_conv,
            answerer=answerer,
            answers=answers,
        )
        all_rows.extend(rows)
        all_latencies.extend(lats)
        conv_costs.append(cost)

    summary = summarize(all_rows, all_latencies, conv_costs, answers, args.answer_model)
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False,
    ).stdout.strip() or "nogit"
    meta = {
        "date": date.today().isoformat(),
        "git_sha": sha,
        "embedder": get_active_model().key,
        "reranker": os.environ.get("ALAYA_RERANKER_MODEL", "") if any(
            o.get("rerank") for o in variants.values()
        ) else "",
        "include_adversarial": args.include_adversarial,
        "minutes": round((time.monotonic() - t0) / 60, 2),
        **({"answer_model": args.answer_model} if args.answer else {}),
    }

    stem_name = (args.out_stem or f"{meta['date']}-{sha}-locomo-{meta['embedder']}") + shard_suffix
    _write_results(stem_name, summary, meta, rows=all_rows, latencies=all_latencies,
                   conversations=conv_costs, answers=answers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
