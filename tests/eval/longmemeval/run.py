"""LongMemEval retrieval eval for memory_recall (#173). Opt-in: ``make eval``.

For each question, its haystack sessions become notes in a fresh vault, the
vault is indexed, and ``memory_recall(question, budget_tokens=N)`` is scored
on whether the gold evidence sessions are among the notes it returned:

- recall_any: at least one evidence session returned
- recall_all: every evidence session returned
- evidence_hit: at least one gold ``has_answer`` turn appears in the recalled chunks
- evidence_hit_all: every gold ``has_answer`` turn appears (count/list questions need them all, #376)

No LLM or API key is needed. With ``--answer`` (needs ``OPENAI_API_KEY``), a reader LLM also
answers each question from the recalled context and a judge grades it, using LongMemEval's
official prompts (``tests/eval/answer.py``, docs/benchmarks/accuracy.md); an ``oracle`` row
answers from the gold sessions only. Abstention questions (``*_abs``) have no evidence
sessions; they are scored on ``abstain_rate`` (share returning nothing), next to
``false_abstain_rate`` on answerable questions. Pass ``--no-include-abstention``
to skip them. Full output goes to a log file; only the summary is printed.

    uv run python -m tests.eval.longmemeval.run --per-type 5 --budgets 1000,2000,4000
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from datetime import date
from functools import lru_cache, partial
from pathlib import Path
from unittest.mock import patch

from tests.eval.answer import DEFAULT_MODEL, Answerer, accuracy_markdown, accuracy_summary, answer_all, make_answerer

HERE = Path(__file__).parent
DATA = HERE / "data" / "longmemeval_s_cleaned.json"
RESULTS = HERE.parent / "results"
logger = logging.getLogger("longmemeval")

# Pipeline stages memory_recall can toggle; each is keyless (local ONNX / cross-encoder).
# "baseline" swaps alaya's pipeline for a standard retriever over the same index, same
# candidate count (20 notes) and same budget packing: plain BM25, or plain cosine on the
# same embedder. They are the "standard RAG" reference points.
# "lcr-<w>" uses LanceDB's LinearCombinationReranker with vector weight <w> instead of 50/50 RRF.
# "decide-<t>" keeps base's hits whose cross-encoder sigmoid probability >= <t>.
# "decide-rel-<m>" keeps base's hits whose raw cross-encoder logit is within <m> of the top hit.
# "floor-<p>" is memory_recall(min_score=<p>): an absolute reranker-probability floor that can abstain.
# FLOORS were calibrated on a LongMemEval slice only; LoCoMo reuses them as its holdout. Never tune on LoCoMo.
FLOORS = (0.1, 0.2, 0.4)
VARIANTS: dict[str, dict] = {
    "base": {},
    # memory_recall before #364: PPR graph expansion never runs unless asked for.
    "graph-off": {"graph_expand": False},
    "c1": {"max_chunks_per_note": 1},
    "c2": {"max_chunks_per_note": 2},
    # memory_recall before #377: each note shows its retrieved chunks, not its query-matching turns.
    "chunks": {"excerpt": False},
    "rrf": {"vector_weight": "rrf"},
    "hyde": {"hyde": True},
    "rerank": {"rerank": True},
    "bm25": {"baseline": "bm25"},
    "dense": {"baseline": "dense"},
    "lcr-0.7": {"vector_weight": 0.7},
    "lcr-0.8": {"vector_weight": 0.8},
    "lcr-0.9": {"vector_weight": 0.9},
    "decide-0.5": {"decide": 0.5},
    "decide-0.1": {"decide": 0.1},
    "decide-0.02": {"decide": 0.02},
    "decide-rel-2": {"decide_rel": 2.0},
    "decide-rel-4": {"decide_rel": 4.0},
    "trim-0.15": {"relevance_margin": 0.15},
    "trim-0.25": {"relevance_margin": 0.25},
    **{f"floor-{p}": {"min_score": p, "rerank": True} for p in FLOORS},
}
_BASELINE_NOTES = 20  # get_memory_context's candidate limit (max(20, k))

# Anchor to recall headings so body text mentioning a path can't count as a recalled session.
_RECALLED_RE = re.compile(r"^### .*?`sessions/([^`]+)\.md`", re.MULTILINE)
_LME_DATE_RE = re.compile(r"(\d{4})[/-](\d{2})[/-](\d{2})")


def note_name(session_id: str) -> str:
    return re.sub(r"[^\w-]", "_", session_id)


def _iso_date(when: str) -> str:
    """Extract YYYY-MM-DD from LongMemEval dates like '2023/05/20 (Sat) 02:21'."""
    m = _LME_DATE_RE.search(when or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else when


def session_note(session_id: str, when: str, turns: list[dict]) -> str:
    iso = _iso_date(when)
    lines = ["---", f"title: Session {session_id}", f"date: {iso}", "---", "",
             f"# Session {session_id} ({when})", ""]
    for t in turns:
        lines += [f"**{t['role']}:** {t['content']}", ""]
    return "\n".join(lines)


def recalled_sessions(output: str) -> list[str]:
    """Note names memory_recall returned, in order."""
    return _RECALLED_RE.findall(output)


def score(recalled: list[str], gold: list[str]) -> dict:
    got = set(recalled) & set(gold)
    return {"recall_any": bool(got), "recall_all": got == set(gold), "returned": len(set(recalled))}


def _turns_found(output: str, answer_turns: list[str]) -> list[bool]:
    """Per gold has_answer turn: does its first 80 characters appear in the recalled chunk text?"""
    norm_out = " ".join(output.split())
    return [bool(needle) and needle in norm_out for needle in (" ".join(t.split())[:80] for t in answer_turns)]


def evidence_hit(output: str, answer_turns: list[str]) -> bool:
    """True if at least one gold has_answer turn appears in the recalled chunk text."""
    return bool(answer_turns and output) and any(_turns_found(output, answer_turns))


def evidence_hit_all(output: str, answer_turns: list[str]) -> bool:
    """True if every gold has_answer turn appears in the recalled chunk text."""
    return bool(answer_turns and output) and all(_turns_found(output, answer_turns))


def _answer_turns(entry: dict) -> list[str]:
    """Text of turns marked has_answer=True in gold sessions."""
    gold_ids = set(entry.get("answer_session_ids") or [])
    turns: list[str] = []
    for sid, session in zip(entry.get("haystack_session_ids") or [], entry.get("haystack_sessions") or []):
        if sid in gold_ids:
            for t in session:
                if t.get("has_answer") and t.get("content"):
                    turns.append(t["content"])
    return turns


def sample(entries: list[dict], per_type: int | None, seed: int, include_abstention: bool = False) -> list[dict]:
    """Up to *per_type* questions of each type (all when None), abstention excluded unless opted in."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    abstentions: list[dict] = []
    for e in entries:
        if e["question_id"].endswith("_abs") or not e["answer_session_ids"]:
            if include_abstention:
                abstentions.append(e)
        else:
            by_type[e["question_type"]].append(e)
    rng = random.Random(seed)
    out = []
    for qtype in sorted(by_type):
        group = by_type[qtype]
        out += group if per_type is None or per_type >= len(group) else rng.sample(group, per_type)
    if include_abstention and abstentions:
        out += abstentions if per_type is None or per_type >= len(abstentions) else rng.sample(abstentions, per_type)
    return out


def ranked_recall(ranked: list[str], gold: list[str], k: int) -> dict:
    """Session-level recall of the top-k ranked sessions, budget-independent."""
    return score(ranked[:k], gold)


def _empty_rate(rs: list[dict]) -> float | None:
    return round(sum(r["returned"] == 0 for r in rs) / len(rs), 3) if rs else None


def abstention_summary(rows: list[dict]) -> list[dict]:
    """Per (variant, budget): ``abstain_rate`` on unanswerable rows (``is_abstention``)
    and ``false_abstain_rate`` on answerable ones; both are the share returning nothing."""
    groups: dict[tuple, tuple[list, list]] = defaultdict(lambda: ([], []))
    for r in rows:
        groups[(r["variant"], r["budget"])][0 if r.get("is_abstention") else 1].append(r)
    out = []
    for (variant, budget), (un, an) in sorted(groups.items()):
        out.append({
            "variant": variant, "budget": budget, "n": len(un), "abstain_rate": _empty_rate(un),
            "answerable_n": len(an), "false_abstain_rate": _empty_rate(an),
            "avg_returned": round(sum(r["returned"] for r in un) / len(un), 1) if un else None,
            "avg_context_tokens": round(sum(r.get("context_tokens", 0) for r in un) / len(un)) if un else None,
        })
    return out


def abstention_markdown(summary: list[dict]) -> list[str]:
    def fmt(v):
        return "—" if v is None else f"{v:.3f}"

    lines = ["| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | "
             "avg returned (unanswerable) | context tokens (unanswerable) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        lines.append(f"| {r['variant']} | {r['budget']} | {r['n']} | {fmt(r['abstain_rate'])} | "
                     f"{r['answerable_n']} | {fmt(r['false_abstain_rate'])} | "
                     f"{'—' if r['avg_returned'] is None else r['avg_returned']} | "
                     f"{'—' if r['avg_context_tokens'] is None else r['avg_context_tokens']} |")
    return lines + [""]


def answer_groups(a: dict) -> list[str]:
    """Upstream scores abstention questions in overall and in their type; they also get their own row."""
    return ["all", a["question_type"]] + (["abstention"] if a.get("is_abstention") else [])


def summarize(rows: list[dict], retrieval: list[dict] | None = None, questions: list[dict] | None = None,
              answers: list[dict] | None = None, answer_model: str = "") -> dict:
    """Mean recall per (variant, budget), overall and per question type, plus cost, ranked recall, and abstention.

    With *answers* (``--answer``), adds end-to-end QA accuracy per (variant, budget, type)."""
    answerable = [r for r in rows if not r.get("is_abstention")]

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in answerable:
        groups[(r["variant"], r["budget"], "all")].append(r)
        groups[(r["variant"], r["budget"], r["question_type"])].append(r)
    out = []
    for (variant, budget, qtype), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "all", kv[0][2])):
        n = len(rs)
        row = {
            "variant": variant, "budget": budget, "question_type": qtype, "n": n,
            "recall_any": round(sum(r["recall_any"] for r in rs) / n, 3),
            "recall_all": round(sum(r["recall_all"] for r in rs) / n, 3),
            "avg_returned": round(sum(r["returned"] for r in rs) / n, 1),
            "avg_context_tokens": round(sum(r.get("context_tokens", 0) for r in rs) / n),
        }
        if any("evidence_hit" in r for r in rs):
            row["evidence_hit"] = round(sum(bool(r.get("evidence_hit")) for r in rs) / n, 3)
            row["evidence_hit_all"] = round(sum(bool(r.get("evidence_hit_all")) for r in rs) / n, 3)
        out.append(row)

    ranked_rows = []
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in retrieval or []:
        if not r.get("is_abstention"):
            by_variant[r["variant"]].append(r)
    for variant, rs in sorted(by_variant.items()):
        n = len(rs)
        row = {"variant": variant, "n": n,
               "median_query_ms": round(statistics.median(r["query_ms"] for r in rs), 1),
               "p95_query_ms": round(sorted(r["query_ms"] for r in rs)[int(0.95 * (n - 1))], 1)}
        for k in (5, 10):
            for key in ("recall_any", "recall_all"):
                row[f"{key}@{k}"] = round(sum(ranked_recall(r["ranked"], r["gold"], k)[key] for r in rs) / n, 3)
        ranked_rows.append(row)

    cost = {}
    if questions:
        nq = len(questions)
        cost = {"mean_haystack_tokens": round(sum(q["haystack_tokens"] for q in questions) / nq),
                "mean_index_seconds": round(sum(q["index_seconds"] for q in questions) / nq, 1),
                "mean_chunks": round(sum(q["chunks"] for q in questions) / nq)}
    result = {"rows": out, "ranked": ranked_rows, "cost": cost}
    if rows:
        result["abstention"] = abstention_summary(rows)
    if answers:
        result["accuracy"] = accuracy_summary(answers, answer_groups, answer_model)
    return result


def markdown(summary: dict, meta: dict) -> str:
    reranker = meta.get("reranker")
    reranker_note = f", reranker `{reranker}`" if reranker else ""
    lines = [
        f"# LongMemEval-S retrieval — {meta['date']} @ {meta['git_sha']}",
        "",
        (f"{meta['questions']} questions ({meta['per_type'] or 'all'} per type, seed {meta['seed']}), "
         f"embedder `{meta['embedder']}`{reranker_note}, {meta['minutes']} min."),
        "",
    ]
    cost = summary.get("cost") or {}
    if cost:
        lines += [(f"Per question: {cost['mean_haystack_tokens']} haystack tokens, {cost['mean_chunks']} chunks, "
                   f"indexed in {cost['mean_index_seconds']} s."), ""]
    if summary.get("ranked"):
        lines += ["| variant | recall_any@5 | recall_all@5 | recall_any@10 | recall_all@10 | median query ms | p95 query ms |",
                  "|---|---|---|---|---|---|---|"]
        for r in summary["ranked"]:
            lines.append(f"| {r['variant']} | {r['recall_any@5']:.3f} | {r['recall_all@5']:.3f} | "
                         f"{r['recall_any@10']:.3f} | {r['recall_all@10']:.3f} | {r['median_query_ms']} | {r['p95_query_ms']} |")
        lines.append("")
    if summary.get("accuracy"):
        lines += accuracy_markdown(summary["accuracy"], meta.get("answer_model", ""))
    if summary.get("abstention"):
        lines += abstention_markdown(summary["abstention"])
    has_evidence = any("evidence_hit" in r for r in summary["rows"])
    if has_evidence:
        lines += [
            "| variant | budget | question type | n | recall_any | recall_all | evidence_hit | evidence_hit_all "
            "| sessions returned | context tokens |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
    else:
        lines += [
            "| variant | budget | question type | n | recall_any | recall_all | sessions returned | context tokens |",
            "|---|---|---|---|---|---|---|---|",
        ]
    for r in summary["rows"]:
        ev = f" {r['evidence_hit']:.3f} | {r.get('evidence_hit_all', 0):.3f} |" if has_evidence else ""
        lines.append(
            f"| {r['variant']} | {r['budget']} | {r['question_type']} | {r['n']} | "
            f"{r['recall_any']:.3f} | {r['recall_all']:.3f} |{ev} {r['avg_returned']} | {r.get('avg_context_tokens', '')} |"
        )
    return "\n".join(lines) + "\n"


def baseline_context(kind: str, query: str, vault: Path, **_ignored) -> list[dict]:
    """Ranked hits from a standard retriever, one chunk per note, in get_memory_context's shape."""
    from alaya.index.embedder import embed_query
    from alaya.index.store import _vector_search, get_store, keyword_search

    store = get_store(vault)
    if kind == "bm25":
        return keyword_search(query, store, limit=_BASELINE_NOTES)
    return _vector_search(embed_query(query), store, None, _BASELINE_NOTES * 4, _BASELINE_NOTES)


def decided_context(
    threshold: float,
    fetch,
    query: str,
    vault: Path,
    *,
    relative_margin: float | None = None,
    **kw,
) -> list[dict] | None:
    """*fetch*'s hits, kept only where the cross-encoder accepts them.

    With *relative_margin* set, keeps hits whose raw logit is within *relative_margin*
    of the top hit's logit (scale-invariant relative cutoff). Otherwise keeps hits
    whose sigmoid probability >= *threshold*.
    """
    from alaya.index.store import _cross_encoder_rerank

    hits = fetch(query, vault, **kw)
    if not hits:
        return hits
    mc = kw.get("max_chunks_per_note", 1)
    rerank_kw = {"max_chunks_per_note": mc} if mc > 1 else {}
    scored = _cross_encoder_rerank(query, [dict(h) for h in hits], len(hits), **rerank_kw)
    if not scored:
        return []
    if relative_margin is not None:
        top_logit = scored[0].get("_logit")
        if top_logit is None:
            # Fallback if a mock/custom reranker did not attach raw logits
            top_score = scored[0]["score"]
            return [h for h in scored if top_score - h["score"] <= relative_margin]
        return [h for h in scored if top_logit - h.get("_logit", top_logit) <= relative_margin]
    return [h for h in scored if h["score"] >= threshold]


def _can_rerank() -> bool:
    """Return True if the configured reranker can be loaded (ONNX cross-encoder, late interaction, remote, or ST)."""
    from alaya.index.reranker import can_rerank

    return can_rerank()


def _warmup_models(variants: dict[str, dict]) -> None:
    """Load embedder (and cross-encoder if used) once before timing any queries."""
    from alaya.index.embedder import clear_query_cache, embed_query

    embed_query("warmup")
    clear_query_cache()
    needs_ce = any(o.get("rerank") or "decide" in o or "decide_rel" in o for o in variants.values())
    if needs_ce:
        from alaya.index.store import _get_cross_encoder

        _get_cross_encoder()


def run_question(entry: dict, budgets: list[int], variants: dict[str, dict], answerer: Answerer | None = None,
                 answers: list[dict] | None = None) -> tuple[list[dict], list[dict], dict]:
    """Rows per (variant, budget), ranked retrieval per variant, and per-question cost.

    With *answerer*, graded answers per (variant, budget), plus an ``oracle`` row, go to *answers*."""
    from alaya.index import corrective as corrective_mod
    from alaya.index.embedder import clear_query_cache
    from alaya.index.reindex import reindex_all
    from alaya.index.store import get_store, reset_store
    from alaya.tokens import count_tokens
    from alaya.tools import memory, search
    from alaya.tools.memory import memory_recall

    is_abs = entry["question_id"].endswith("_abs") or not entry.get("answer_session_ids")
    gold = [note_name(s) for s in entry.get("answer_session_ids") or []]
    ans_turns = _answer_turns(entry)
    rows, retrieval = [], []
    jobs: list = []
    base = {"question_id": entry["question_id"], "question_type": entry["question_type"],
            **({"is_abstention": True} if is_abs else {})}
    with tempfile.TemporaryDirectory(prefix="alaya-lme-") as tmp:
        vault = Path(tmp)
        (vault / "sessions").mkdir()
        haystack_tokens = 0
        for sid, when, turns in zip(entry["haystack_session_ids"], entry["haystack_dates"],
                                    entry["haystack_sessions"]):
            text = session_note(sid, when, turns)
            haystack_tokens += count_tokens(text)
            (vault / "sessions" / f"{note_name(sid)}.md").write_text(text)
        t0 = time.monotonic()
        store = get_store(vault)
        indexed = reindex_all(vault, store)
        # Ensure FTS index is built during indexing so variant 1 doesn't pay index-build time in query_ms.
        store.ensure_fts_index()
        cost = {"question_id": entry["question_id"], "haystack_tokens": haystack_tokens,
                "index_seconds": round(time.monotonic() - t0, 2), "chunks": indexed.chunks_created}
        corrective = search._run_corrective_search
        relevant = corrective_mod.filter_relevant

        # Share one cross-encoder scoring pass across decide-* variants on the same question
        # while still recording the true single-pass search+rerank latency.
        decide_cache: dict = {}

        for variant, opts in variants.items():
            # Clear query embedding LRU cache so every variant pays its real query embedding cost.
            clear_query_cache()
            opts = dict(opts)
            threshold = opts.pop("threshold", None)
            baseline = opts.pop("baseline", None)
            decide = opts.pop("decide", None)
            decide_rel = opts.pop("decide_rel", None)
            max_chunks_per_note = opts.pop("max_chunks_per_note", None)
            rerank = opts.pop("rerank", None)
            relevance_margin = opts.pop("relevance_margin", None)
            min_score = opts.pop("min_score", None)
            graph_expand = opts.pop("graph_expand", None)
            excerpt = opts.pop("excerpt", True)
            filt = relevant if threshold is None else partial(relevant, threshold=threshold)
            fetch = memory.get_memory_context if baseline is None else partial(baseline_context, baseline)

            if decide is not None or decide_rel is not None:
                def _decide_fetch(q, v, *, _decide=decide, _decide_rel=decide_rel, _fetch=fetch, _store=store, **kw):
                    if "scored" not in decide_cache:
                        from alaya.index.store import _cross_encoder_rerank

                        t_ce = time.perf_counter()
                        hits = _fetch(q, v, **kw)
                        mc = kw.get("max_chunks_per_note", 1)
                        rerank_kw = {"max_chunks_per_note": mc} if mc > 1 else {}
                        scored = (
                            _cross_encoder_rerank(
                                q, [dict(h) for h in hits], len(hits), store=_store, **rerank_kw,
                            )
                            if hits else hits
                        )
                        decide_cache["ms"] = (time.perf_counter() - t_ce) * 1000
                        decide_cache["scored"] = scored
                    scored = decide_cache["scored"]
                    if not scored:
                        return scored
                    if _decide_rel is not None:
                        top_logit = scored[0].get("_logit")
                        if top_logit is None:
                            top_score = scored[0]["score"]
                            return [h for h in scored if top_score - h["score"] <= _decide_rel]
                        return [h for h in scored if top_logit - h.get("_logit", top_logit) <= _decide_rel]
                    return [h for h in scored if h["score"] >= _decide]

                fetch = _decide_fetch

            # Budgets only change how the same hits are trimmed: search once per variant.
            cached = lru_cache(maxsize=None)(fetch)
            seen: dict = {}

            def fetch_once(*a, cached=cached, seen=seen, is_decide=(decide is not None or decide_rel is not None), **kw):
                t = time.perf_counter()
                hits = cached(*a, **kw)
                elapsed = decide_cache["ms"] if is_decide and "ms" in decide_cache else (time.perf_counter() - t) * 1000
                seen.setdefault("ms", elapsed)  # first call is the real search
                seen["hits"] = hits
                return hits

            recall_kw: dict = {}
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
            with patch.object(search, "_run_corrective_search", partial(corrective, **opts)), \
                 patch.object(corrective_mod, "filter_relevant", filt), \
                 patch.object(memory, "get_memory_context", fetch_once), \
                 patch.object(memory, "_EXCERPT_NOTES", excerpt):
                for budget in budgets:
                    out = memory_recall(entry["question"], vault, budget_tokens=budget, **recall_kw)
                    row = {
                        "question_id": entry["question_id"],
                        "question_type": entry["question_type"],
                        "variant": variant, "budget": budget,
                        **score(recalled_sessions(out), gold),
                        "context_tokens": count_tokens(out),
                    }
                    if is_abs:
                        row["is_abstention"] = True
                    else:
                        row["evidence_hit"] = evidence_hit(out, ans_turns)
                        row["evidence_hit_all"] = evidence_hit_all(out, ans_turns)
                    rows.append(row)
                    if answerer:
                        jobs.append(({**base, "variant": variant, "budget": budget,
                                      "context_tokens": row["context_tokens"]},
                                     partial(answerer.longmemeval, entry, out)))
            ranked = list(dict.fromkeys(Path(h["path"]).stem for h in seen.get("hits") or []))[:20]
            ret_entry = {"question_id": entry["question_id"], "question_type": entry["question_type"],
                         "variant": variant, "gold": gold, "ranked": ranked,
                         "query_ms": round(seen.get("ms", 0.0), 1)}
            if is_abs:
                ret_entry["is_abstention"] = True
            retrieval.append(ret_entry)
        reset_store()  # drop this vault's LanceDB handle before the next
    if answerer:
        answers += answer_all(jobs + oracle_job(entry, base, answerer))
    return rows, retrieval, cost


def oracle_job(entry: dict, base: dict, answerer: Answerer) -> list[tuple[dict, partial]]:
    """The ceiling: gold sessions only, in haystack order, as the notes alaya indexed them.

    There is no full-context row: a LongMemEval-S haystack (~115k tokens) plus prompt and answer
    does not reliably fit gpt-4o-mini's 128k window, and upstream truncates it, a different test.
    """
    from alaya.tokens import count_tokens

    gold = set(entry.get("answer_session_ids") or [])
    oracle = "\n\n".join(session_note(sid, when, turns) for sid, when, turns in zip(
        entry["haystack_session_ids"], entry["haystack_dates"], entry["haystack_sessions"]) if sid in gold)
    if not oracle:  # no gold sessions: upstream's oracle has nothing to show either
        return []
    return [({**base, "variant": "oracle", "budget": 0, "context_tokens": count_tokens(oracle)},
             partial(answerer.longmemeval, entry, oracle))]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--per-type", type=int, default=None, help="questions per type (default: all)")
    p.add_argument("--budgets", default="1000,2000,4000")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--include-abstention", action=argparse.BooleanOptionalAction, default=True,
                   help="evaluate the *_abs abstention questions (default: on)")
    p.add_argument("--shard", default=None, help="run only shard I of N, as I/N (0-based), for CI fan-out")
    p.add_argument("--merge", nargs="+", type=Path, default=None, help="merge shard JSON files and summarize")
    p.add_argument("--answer", action="store_true",
                   help="also answer and grade each question with an LLM reader + judge (needs OPENAI_API_KEY)")
    p.add_argument("--answer-model", default=DEFAULT_MODEL, help="reader and judge model for --answer")
    args = p.parse_args(argv)
    if args.merge:
        return merge(args.merge)
    answerer = make_answerer(args.answer_model) if args.answer else None
    if args.answer and answerer is None:
        print("--answer needs OPENAI_API_KEY.", file=sys.stderr)
        return 2

    if not args.data.exists():
        print(f"No data at {args.data}. Run `make eval-data` first.", file=sys.stderr)
        return 2
    budgets = [int(b) for b in args.budgets.split(",")]
    variants = {v: VARIANTS[v] for v in args.variants.split(",")}
    needs_ce = [v for v, o in variants.items() if o.get("rerank") or "decide" in o or "decide_rel" in o]
    if needs_ce and not _can_rerank():
        print(f"Skipping {','.join(needs_ce)}: install the `rerank` extra (uv sync --extra rerank).", file=sys.stderr)
        for v in needs_ce:
            del variants[v]

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip() or "nogit"
    stem = RESULTS / f"{date.today().isoformat()}-{sha}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=f"{stem}.log", level=logging.INFO, force=True,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    questions = sample(json.loads(args.data.read_text()), args.per_type, args.seed,
                       include_abstention=args.include_abstention)
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            print(f"Bad --shard {args.shard}: need 0 <= I < N", file=sys.stderr)
            return 2
        questions = questions[i::n]
        stem = stem.with_name(f"{stem.name}-shard{i}of{n}")

    _warmup_models(variants)
    start = time.monotonic()
    rows, retrieval, costs, answers = [], [], [], []
    for i, entry in enumerate(questions, 1):
        logger.info("question %d/%d %s", i, len(questions), entry["question_id"])
        r, ret, cost = run_question(entry, budgets, variants, answerer, answers)
        rows += r
        retrieval += ret
        costs.append(cost)

    from alaya.index.models import get_active_model
    from alaya.index.store import DEFAULT_RERANKER_MODEL

    meta = {
        "date": date.today().isoformat(), "git_sha": sha, "questions": len(questions),
        "per_type": args.per_type, "seed": args.seed, "budgets": budgets,
        "variants": list(variants), "embedder": get_active_model().key,
        "reranker": os.environ.get("ALAYA_RERANKER_MODEL", DEFAULT_RERANKER_MODEL) if needs_ce else None,
        "include_abstention": args.include_abstention,
        "minutes": round((time.monotonic() - start) / 60, 1),
        **({"answer_model": args.answer_model} if args.answer else {}),
    }
    summary = summarize(rows, retrieval, costs, answers, args.answer_model)
    Path(f"{stem}.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "rows": rows, "retrieval": retrieval, "questions": costs,
         "answers": answers}, indent=1))
    text = markdown(summary, meta)
    Path(f"{stem}.md").write_text(text)
    print(text)
    print(f"Results: {stem}.json, log: {stem}.log")
    return 0


def merge(paths: list[Path]) -> int:
    """Combine shard outputs into one summary (same files as a single run, minus the log)."""
    parts = [json.loads(p.read_text()) for p in paths]
    rows = [r for d in parts for r in d["rows"]]
    retrieval = [r for d in parts for r in d.get("retrieval", [])]
    costs = [q for d in parts for q in d.get("questions", [])]
    answers = [a for d in parts for a in d.get("answers", [])]
    first = parts[0]["meta"]
    meta = {**first, "questions": len(costs) or sum(d["meta"]["questions"] for d in parts),
            "shards": len(parts), "minutes": max(d["meta"]["minutes"] for d in parts)}
    summary = summarize(rows, retrieval, costs, answers, meta.get("answer_model", ""))
    stem = RESULTS / f"{meta['date']}-{meta['git_sha']}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    Path(f"{stem}.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "rows": rows, "retrieval": retrieval, "questions": costs,
         "answers": answers}, indent=1))
    text = markdown(summary, meta)
    Path(f"{stem}.md").write_text(text)
    print(text)
    print(f"Results: {stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
