"""Does graph expansion over human-style links help retrieval? (#389; retrieval only, no LLM, not a CI eval).

Benchmarks: the HippoRAG 2 release (``osunlp/HippoRAG_2`` on Hugging Face, revision 5ec05b38): HotpotQA,
2WikiMultiHopQA and MuSiQue (1,000 questions each, one pooled passage corpus per dataset), plus PopQA and NQ
(``nq_rear``) as single-hop controls. One passage = one note = one chunk, text ``"{title}\\n{text}"`` for BM25,
dense and tokens, embedded like ``embed_corpus.py`` (``embed_chunks`` with ``title=""``, ``embed_query``).

Edges between passages, no LLM:

- ``hyperlink``: real Wikipedia links. HotpotQA: ``text_with_links`` from its 2017-10-01 abstracts dump (a
  Hugging Face mirror; the official host refused connections). 2Wiki: its ``para_with_hyperlink.jsonl``
  (resolved by article id, then title). MuSiQue, PopQA and NQ ship none.
- ``mention``: A links to B when A's text (not its title) contains B's exact title, case-sensitive, on word
  boundaries. A title shared by several passages links to all of them; passages sharing a title never link to
  each other (they are one article).
- ``mention-one`` (only where titles repeat): the same, but to one passage per title, the last one, which is the
  one production's title index (``_note_index``, ``_build_link_index``) keeps. A wikilink names one note.

Arms: BM25, dense, min-max hybrid (w=0.7, ``audit_fusion.lin_top`` at production's depth 80), and per edge variant: production's
``expand_with_bitemporal_graph`` (PPR, the ``memory_recall`` path) always on, the same gated by production's
``_ASKS_VIA`` (the regex that turns it on when ``graph_expand`` is None), and production's 1-hop
``expand_with_graph`` (the ``vault_search`` path) always on. Both expansion functions run verbatim; the PPR
``graph_store`` is a resident CSR (``bench_graph.Csr``) with ``ppr_search``'s semantics, checked against the
real ``SqliteGraphStore`` with ``--check``.

Phases (``$ALAYA_DESIGN_WORK/graph-benefit``; downloads in ``<dataset>/``, everything derived in ``derived/``):

    links-hotpot < dump.jsonl | links-2wiki --zip para_with_hyperlink.zip | prep | embed | score [--check]

    ALAYA_DESIGN_WORK=~/.local/share/alaya-design uv run --no-sync --with bm25s --with PyStemmer --with tiktoken \
      --with scipy python -I tests/eval/design/graph_benefit.py score --check
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]  # python -I: repo root and this checkout's src first

import numpy as np  # noqa: E402

from tests.eval.design.common import WORK, percentile, table  # noqa: E402

OUT = WORK / "graph-benefit"
DER = OUT / "derived"
DATASETS = ("hotpotqa", "2wikimultihopqa", "musique", "popqa", "nq_rear")
HAS_LINKS = ("hotpotqa", "2wikimultihopqa")
SLAB = 2048
POOL = 20  # get_memory_context's candidate pool (20 * max_chunks_per_note)
SEARCH_LIMIT = 10  # vault_search's results, expanded then cut back to the limit
W = 0.7
DEPTH = 80  # hybrid_search's candidate_limit for limit <= 20: each list min-max normalised over its top 80
VAULT = Path("/nonexistent-vault")  # never read: the store reports nodes and the excerpt loader is patched
_HREF = re.compile(r'<a href="([^"]+)">')
_TITLE = re.compile(r'"title": ("(?:[^"\\]|\\.)*")')
_WORD = re.compile(r"\w+")


def wiki_key(t: str) -> str:
    """Wikipedia title identity: underscores are spaces, the first letter is case-insensitive."""
    t = t.replace("_", " ").strip()
    return t[:1].upper() + t[1:]


def links_hotpot(args) -> int:
    """Stream HotpotQA's 2017 abstracts dump (JSON lines) on stdin; keep the hyperlinks of corpus passages."""
    want = {wiki_key(p["title"]) for p in json.loads((OUT / "hotpotqa" / "hotpotqa_corpus.json").read_text())}
    links: dict[str, list[str]] = {}
    t0, n = time.perf_counter(), 0
    for line in sys.stdin.buffer:
        n += 1
        m = _TITLE.search(line[:4096].decode("utf-8", "replace"))
        if not m or wiki_key(json.loads(m.group(1))) not in want:
            continue
        row = json.loads(line)
        hrefs = _HREF.findall("".join(row.get("text_with_links") or []))
        links[wiki_key(row["title"])] = sorted({wiki_key(unquote(h)) for h in hrefs})
    (OUT / "hotpotqa_links.json").write_text(json.dumps(links))
    print(f"scanned {n:,} articles in {time.perf_counter() - t0:.0f} s; {len(links):,}/{len(want):,} corpus titles found")
    return 0


def links_2wiki(args) -> int:
    """Read 2Wiki's ``para_with_hyperlink.jsonl`` inside its zip (not extracted); keep corpus passages' links.

    A link resolves by Wikipedia article id first (``ref_ids``, so redirects resolve), then by title.
    """
    import zipfile

    want = {wiki_key(p["title"]) for p in json.loads((OUT / "2wikimultihopqa" / "2wikimultihopqa_corpus.json").read_text())}
    rows: dict[str, dict] = {}
    t0, n = time.perf_counter(), 0
    with zipfile.ZipFile(args.zip) as z, z.open("para_with_hyperlink.jsonl") as fh:
        for line in fh:
            n += 1
            m = _TITLE.search(line[:4096].decode("utf-8", "replace"))
            if not m or wiki_key(json.loads(m.group(1))) not in want:
                continue
            row = json.loads(line)
            r = rows.setdefault(wiki_key(row["title"]), {"ids": set(), "mentions": []})
            r["ids"].add(str(row["id"]))
            r["mentions"] += [(m.get("ref_ids") or [], m.get("ref_url") or "") for m in row.get("mentions") or []]
    by_id = {i: t for t, r in rows.items() for i in r["ids"]}
    links = {t: sorted({next((by_id[i] for i in ids if i in by_id), wiki_key(unquote(url))) for ids, url in r["mentions"]})
             for t, r in rows.items()}
    (OUT / "2wikimultihopqa_links.json").write_text(json.dumps(links))
    print(f"scanned {n:,} paragraphs in {time.perf_counter() - t0:.0f} s; {len(links):,}/{len(want):,} corpus titles found")
    return 0


# --- prep: passages, gold, edges ------------------------------------------------------------------------------

def gold_ids(ds: str, q: dict, by_title: dict[str, list[int]], by_pair: dict[tuple, int]) -> list[int]:
    if ds in HAS_LINKS:
        sf = q["supporting_facts"]
        sf = ast.literal_eval(sf) if isinstance(sf, str) else sf
        return sorted({by_title[t][0] for t, _ in sf})
    return sorted({by_pair[(p["title"], p.get("paragraph_text", p.get("text")))]
                   for p in q.get("paragraphs") or q["contexts"] if p.get("is_supporting") is True})


def _isw(c: str) -> bool:
    return c.isalnum() or c == "_"


def mention_edges(titles: list[str], bodies: list[str]) -> tuple[list[tuple[int, int]], dict]:
    by_title: dict[str, list[int]] = {}
    for i, t in enumerate(titles):
        by_title.setdefault(t, []).append(i)
    first: dict[str, list[str]] = {}
    for t in by_title:
        if m := _WORD.match(t):
            first.setdefault(m.group(), []).append(t)
    edges = set()
    for a, text in enumerate(bodies):
        for m in _WORD.finditer(text):
            for t in first.get(m.group(), ()):
                end = m.start() + len(t)
                if text.startswith(t, m.start()) and (not _isw(t[-1]) or end == len(text) or not _isw(text[end])):
                    edges.update((a, b) for b in by_title[t] if titles[b] != titles[a])
    facts = {"titles starting with a non-word char (never matched)": sum(not _WORD.match(t) for t in by_title),
             "titles with a parenthetical (rarely matched)": sum("(" in t for t in by_title)}
    return sorted(edges), facts


def hyperlink_edges(ds: str, titles: list[str]) -> tuple[list[tuple[int, int]], dict]:
    links = json.loads((OUT / f"{ds}_links.json").read_text())
    by_key: dict[str, list[int]] = {}
    for i, t in enumerate(titles):
        by_key.setdefault(wiki_key(t), []).append(i)
    edges, total, hit = set(), 0, 0
    for a, t in enumerate(titles):
        targets = {wiki_key(x.split("#")[0]) for x in links.get(wiki_key(t), []) if x.split("#")[0]}
        for tgt in targets - {wiki_key(t)}:
            total += 1
            hit += tgt in by_key
            edges.update((a, b) for b in by_key.get(tgt, ()))
    return sorted(edges), {"hyperlinks out of corpus passages": total, "of which land in the corpus": hit}


def degree_row(n: int, edges: list[tuple[int, int]]) -> dict:
    nbr: list[set[int]] = [set() for _ in range(n)]
    for a, b in edges:
        nbr[a].add(b)
        nbr[b].add(a)
    deg = [len(s) for s in nbr]
    return {"directed edges": len(edges), "isolated %": 100 * deg.count(0) / n, "mean deg": float(np.mean(deg)),
            "p50": percentile(deg, 50), "p90": percentile(deg, 90), "p99": percentile(deg, 99), "max": max(deg)}


def _check_mentions() -> None:
    e, _ = mention_edges(["Apollo 8", "Apollo", "St. Louis", "X (actor)", "Apo", "Apollo"],
                         ["Apollo 8 flew past St. Louis.", "Apollo 8x and Apollo,", "none", "X (actor) is here",
                          "Apollo", "Apollo 8"])
    assert {(0, 1), (0, 2), (0, 5), (4, 1), (4, 5), (5, 0)} <= set(e), e  # word boundaries, duplicate titles
    assert not {(1, 0), (1, 5), (5, 1), (3, 3), (0, 4)} & set(e), e  # "8x", same title, self, "Apo" in "Apollo"


def prep(args) -> int:
    _check_mentions()
    rows, facts = [], []
    for ds in args.datasets:
        qs = json.loads((OUT / ds / f"{ds}.json").read_text())
        corpus = json.loads((OUT / ds / f"{ds}_corpus.json").read_text())
        titles, bodies = [p["title"] for p in corpus], [p["text"] for p in corpus]
        by_title: dict[str, list[int]] = {}
        for i, t in enumerate(titles):
            by_title.setdefault(t, []).append(i)
        by_pair = {(t, b): i for i, (t, b) in enumerate(zip(titles, bodies))}
        if ds in HAS_LINKS:
            assert all(len(v) == 1 for v in by_title.values()), f"{ds}: titles are not unique"
        questions = [{"q": q["question"], "gold": gold_ids(ds, q, by_title, by_pair)} for q in qs]
        if ds == "popqa":  # gold is the subject's page plus the answer's page; the subject page alone answers it
            for q, row in zip(qs, questions):
                (row["subject"],) = [i for i in row["gold"] if titles[i] == q["s_wiki_title"]]
        assert all(len(q["gold"]) >= 1 for q in questions)
        edges = {"mention": mention_edges(titles, bodies)}
        if ds in HAS_LINKS:
            edges["hyperlink"] = hyperlink_edges(ds, titles)
        fan = sum(len(by_title[titles[b]]) > 1 for _, b in edges["mention"][0])
        if fan:  # a wikilink names one note: keep the passage a title index keeps (the last one, as production)
            edges["mention-one"] = (sorted({(a, by_title[titles[b]][-1]) for a, b in edges["mention"][0]}), {})
        facts.append({"dataset": ds, "edges": "mention", "fact": "unique titles / passages; edges to a repeated title",
                      "value": f"{len(by_title):,} / {len(titles):,}; {fan:,} of {len(edges['mention'][0]):,}"})
        (DER / ds).mkdir(parents=True, exist_ok=True)
        (DER / ds / "prep.json").write_text(json.dumps({
            "titles": titles, "texts": [f"{t}\n{b}" for t, b in zip(titles, bodies)], "questions": questions,
            "edges": {e: v[0] for e, v in edges.items()}}))
        golds = [q["gold"] for q in questions]
        for e, (lst, f) in edges.items():
            und = {(min(a, b), max(a, b)) for a, b in lst}
            linked = sum(any((min(x, y), max(x, y)) in und for x in g for y in g if x < y) for g in golds)
            rows.append({"dataset": ds, "edges": e, "passages": len(titles), **degree_row(len(titles), lst),
                         "questions with a gold pair linked": linked})
            facts += [{"dataset": ds, "edges": e, "fact": k, "value": v} for k, v in f.items()]
        facts.append({"dataset": ds, "edges": "", "fact": "gold passages per question (min/median/max)",
                      "value": f"{min(map(len, golds))}/{int(np.median([len(g) for g in golds]))}/{max(map(len, golds))}"})
    out = f"### Graphs\n\n{table(rows)}\n\n### Edge facts\n\n{table(facts)}\n"
    (DER / "prep.md").write_text(out)
    print(out)
    return 0


# --- embed ------------------------------------------------------------------------------------------------------

def embed(args) -> int:
    from alaya.index.embedder import Chunk, embed_chunks, embed_query

    for ds in args.datasets:
        data = json.loads((DER / ds / "prep.json").read_text())
        vd = DER / ds / "vecs"
        vd.mkdir(exist_ok=True)
        if not (vd / "q.npy").exists():
            np.save(vd / "q.npy", np.stack([embed_query(q["q"]) for q in data["questions"]]))
        t0, done, texts = time.perf_counter(), 0, data["texts"]
        for s, lo in enumerate(range(0, len(texts), SLAB)):
            path = vd / f"doc_{s:04d}.npy"
            if path.exists():
                continue
            part = texts[lo: lo + SLAB]
            np.save(path.with_suffix(".tmp.npy"), np.stack(embed_chunks(
                [Chunk(path=f"p/{lo + k}.md", title="", tags=[], directory="", modified_date="", chunk_index=0, text=t)
                 for k, t in enumerate(part)])))
            path.with_suffix(".tmp.npy").rename(path)
            done += len(part)
            print(f"{ds} {lo + len(part)}/{len(texts)} {done / (time.perf_counter() - t0):.1f}/s", flush=True)
    return 0


# --- score ------------------------------------------------------------------------------------------------------

class ResidentGraph:
    """The ``graph_store`` handed to ``expand_with_bitemporal_graph``: ``ppr_search`` on a resident CSR.

    Same semantics as ``SqliteGraphStore.ppr_search``: restart mass from seed weights, bidirectional edges,
    damping 0.85, 20 iterations (tol 1e-6), seeds excluded, note nodes only. ``seed_terms`` seed entity and tag
    nodes, which a passage graph has none of, so they are ignored. The graph is not reloaded per query.
    """

    def __init__(self, titles: list[str], edges: list[list[int]]):
        from tests.eval.design.bench_graph import Csr

        nodes = {f"note:p/{i}.md": {"kind": "note", "path": f"p/{i}.md"} for i in range(len(titles))}
        self.g = Csr(nodes, [(f"note:p/{a}.md", "links_to", f"note:p/{b}.md", "", 1.0) for a, b in edges])
        self.titles = titles

    def stats(self) -> dict:
        return {"nodes": len(self.g.ids)}

    def ppr_search(self, seed_paths, *, seed_terms=None, seed_weights=None, max_chapter=None, as_of=None,
                   limit=10, damping=0.85, iterations=20) -> list[dict]:
        g = self.g
        v = np.zeros(len(g.ids))
        for r, p in enumerate(seed_paths):
            if (i := g.idx.get(f"note:{p}")) is not None:
                v[i] += seed_weights[r] if seed_weights else 1.0 / (1.0 + 0.25 * r)
        if v.sum() <= 0:
            return []
        p = g.power(v / v.sum(), iters=iterations)
        seeds = {g.idx[f"note:{s}"] for s in seed_paths if f"note:{s}" in g.idx}
        order = [int(i) for i in np.argsort(-p, kind="stable")[: limit + len(seeds)] if p[i] > 0 and i not in seeds]
        return [{"path": g.path[i], "title": self.titles[int(g.path[i][2:-3])], "score": float(p[i])}
                for i in order[:limit]]


def link_cache(n: int, edges: list[list[int]]) -> SimpleNamespace:
    """The ``cache`` handed to ``expand_with_graph``: notes with their out-links.

    Keyed by passage id, not title: a title-keyed index keeps one passage per repeated title, which would give the
    1-hop arm a different graph from the PPR arms.
    """
    outl: dict[int, set[str]] = {}
    for a, b in edges:
        outl.setdefault(a, set()).add(str(b))
    notes = [SimpleNamespace(path=f"p/{i}.md", title=str(i), stem=str(i), outlinks=sorted(outl.get(i, ())), links=[])
             for i in range(n)]
    return SimpleNamespace(iter_notes=lambda: notes)


def hybrid(d: np.ndarray, b: np.ndarray, depth: int = DEPTH) -> tuple[list[int], dict[int, float]]:
    """``audit_fusion.lin_top`` (w=0.7) with its fused scores kept: expansion needs them.

    LanceDB's ``LinearCombinationReranker`` under ``hybrid_search`` does the same: min-max of each list over the
    fetched candidates, a missing score counts 0, so scores share production's [0, 1] scale.
    """
    from tests.eval.design.stack.audit_fusion import top
    from tests.eval.design.stack.score import mm

    s: dict[int, float] = {}
    for j, v in zip(top(d, depth), mm(d[top(d, depth)])):
        s[int(j)] = W * float(v)
    for j, v in zip(top(b, depth), mm(b[top(b, depth)])):
        s[int(j)] = s.get(int(j), 0.0) + (1 - W) * float(v)
    return sorted(s, key=s.get, reverse=True), s


def ci(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    return f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}" if len(d) > 1 else f"{d.mean():+.3f}"


def check_against_sqlite(titles, edges, pools, n=100) -> dict:
    """Ranked paths from ``ResidentGraph`` vs the real ``SqliteGraphStore.ppr_search`` on the same seeds."""
    import tempfile

    from alaya.index.graph_store import SqliteGraphStore

    out: dict[int, list[int]] = {}
    for a, b in edges:
        out.setdefault(a, []).append(b)
    with tempfile.TemporaryDirectory() as tmp:
        store = SqliteGraphStore(Path(tmp) / "g.db")
        for i, t in enumerate(titles):
            store.upsert_note_graph(f"p/{i}.md", title=t, links=sorted({titles[b] for b in out.get(i, [])}))
        mine = ResidentGraph(titles, edges)
        ov, lat, misses = [], [], []
        for seeds, w in pools[:n]:
            t0 = time.perf_counter()
            real = [h["path"] for h in store.ppr_search(seeds, seed_weights=w, limit=30)]
            lat.append((time.perf_counter() - t0) * 1e3)
            got = [h["path"] for h in mine.ppr_search(seeds, seed_weights=w, limit=30)]
            ov.append(1.0 if not real and not got else len(set(real[:10]) & set(got[:10])) / max(1, min(10, len(real))))
            if ov[-1] < 1:
                misses.append((seeds, real[:10], got[:10]))
    for m in misses[:3]:
        print("check mismatch:", m, flush=True)
    return {"queries": len(ov), "top-10 overlap with SqliteGraphStore": float(np.mean(ov)),
            "min overlap": float(np.min(ov)), "SqliteGraphStore.ppr_search p50 ms (reloads graph)": percentile(lat, 50)}


def score_one(ds: str, args, enc, show, summary: list, checks: list) -> None:
    from alaya.index import graph_rag
    from alaya.index.router import classify_query
    from alaya.tools.memory import _ASKS_VIA
    from tests.eval.design.stack.audit_fusion import bm25_matrix, lin_top, top

    assert Path(graph_rag.__file__).resolve().is_relative_to(ROOT), graph_rag.__file__
    data = json.loads((DER / ds / "prep.json").read_text())
    titles, texts, qrows = data["titles"], data["texts"], data["questions"]
    vd = DER / ds / "vecs"
    cv = np.concatenate([np.load(p) for p in sorted(vd.glob("doc_*.npy")) if ".tmp" not in p.name])
    assert len(cv) == len(texts), f"{ds}: embed phase is not finished"
    qv = np.load(vd / "q.npy")
    qs = [q["q"] for q in qrows]
    dense_all = (qv @ cv.T).astype(np.float32)
    bm_all = bm25_matrix(texts, qs)
    ntok = [len(enc.encode(t)) for t in texts]
    memo: dict[str, int] = {}

    def toks(t: str) -> int:
        if t not in memo:
            memo[t] = len(enc.encode(t))
        return memo[t]

    # production's excerpt loader reads the note file; the passage is the note body
    graph_rag._load_note_excerpt = lambda vault, rel, max_chars=1600: texts[int(rel[2:-3])][:max_chars]
    graphs = {e: ResidentGraph(titles, lst) for e, lst in data["edges"].items()}
    caches = {e: link_cache(len(titles), lst) for e, lst in data["edges"].items()}

    arms: dict[str, dict[str, list]] = {}
    ms: dict[str, list[float]] = {}

    cur: dict = {}

    def record(arm: str, ids: list[int], tokens: int, gold: set[int]) -> None:
        r = arms.setdefault(arm, {"r@5": [], "r@10": [], "all@10": [], "tokens": []})
        if (sj := cur.get("subject")) is not None:
            for k in (5, 10):
                r.setdefault(f"subject@{k}", []).append(float(sj in ids[:k]))
        if ds == "nq_rear":  # every gold passage holds the answer: one is enough
            for k in (5, 10):
                r.setdefault(f"any@{k}", []).append(float(bool(gold & set(ids[:k]))))
        r["r@5"].append(len(gold & set(ids[:5])) / len(gold))
        r["r@10"].append(len(gold & set(ids[:10])) / len(gold))
        r["all@10"].append(float(gold <= set(ids[:10])))
        r["tokens"].append(tokens)

    fired, strategies, pools = [], {}, []
    t0 = time.perf_counter()
    for i, qr in enumerate(qrows):
        q, gold = qr["q"], set(qr["gold"])
        cur["subject"] = qr.get("subject")
        d, b = dense_all[i], bm_all[i]
        ids, s = hybrid(d, b)
        if i < 50:
            assert ids[:50] == lin_top(d, b, W, depth=DEPTH).tolist()
        fire = bool(_ASKS_VIA.search(q))
        fired.append(fire)
        st = classify_query(q).strategy.name
        strategies[st] = strategies.get(st, 0) + 1
        for arm, lst in (("BM25", top(b, 10).tolist()), ("dense", top(d, 10).tolist()), ("hybrid", ids[:10])):
            record(arm, lst, sum(ntok[j] for j in lst[:10]), gold)
        pool = [{"path": f"p/{j}.md", "title": titles[j], "directory": "p", "score": s[j], "text": texts[j]}
                for j in ids[:POOL]]
        pools.append(([r["path"] for r in pool[:2]], [pool[0]["score"] and r["score"] / pool[0]["score"]
                                                      for r in pool[:2]]))
        for e, g in graphs.items():
            t = time.perf_counter()
            res = graph_rag.expand_with_bitemporal_graph(pool, VAULT, query=q, graph_store=g)
            ms.setdefault(f"PPR always ({e})", []).append((time.perf_counter() - t) * 1e3)
            seen, top10 = set(), []
            for r in res:  # max_chunks_per_note=1: one row per note, already the case here
                if r["path"] not in seen:
                    seen.add(r["path"])
                    top10.append(r)
            top10 = top10[:10]
            lst = [int(r["path"][2:-3]) for r in top10]
            tk = sum(toks(r["text"]) for r in top10)
            record(f"hybrid + PPR always ({e})", lst, tk, gold)
            if fire:
                record(f"hybrid + PPR gated ({e})", lst, tk, gold)
            else:
                record(f"hybrid + PPR gated ({e})", ids[:10], sum(ntok[j] for j in ids[:10]), gold)
            t = time.perf_counter()
            res1 = graph_rag.expand_with_graph(pool[:SEARCH_LIMIT], VAULT, cache=caches[e])[:SEARCH_LIMIT]
            ms.setdefault(f"1-hop always ({e})", []).append((time.perf_counter() - t) * 1e3)
            lst = [int(r["path"][2:-3]) for r in res1]
            # production returns text "" for added notes; count the passage text an agent would still have to read
            record(f"hybrid + 1-hop always ({e})", lst, sum(ntok[j] for j in lst), gold)
    secs = time.perf_counter() - t0
    res = {a: {m: np.array(v, dtype=float) for m, v in r.items()} for a, r in arms.items()}
    fired = np.array(fired)
    hy = res["hybrid"]
    for e in graphs:  # the gate arm is the always arm where it fires and hybrid elsewhere
        for m in ("r@10", "all@10"):
            g, a = res[f"hybrid + PPR gated ({e})"][m], res[f"hybrid + PPR always ({e})"][m]
            assert (g[fired] == a[fired]).all() and (g[~fired] == hy[m][~fired]).all()
    n = len(qrows)
    show(f"{ds}: {n} questions, {len(texts):,} passages (scored in {secs:.0f} s)",
         [{"arm": a, "R@5": float(r["r@5"].mean()), "R@5 vs hybrid": ci(r["r@5"], hy["r@5"]),
           "R@10": float(r["r@10"].mean()), "R@10 vs hybrid": ci(r["r@10"], hy["r@10"]),
           "all@10": float(r["all@10"].mean()), "all@10 vs hybrid": ci(r["all@10"], hy["all@10"]),
           **{f"{m}{x}": v for m in ("subject@5", "subject@10", "any@5", "any@10") if m in r
              for x, v in (("", float(r[m].mean())), (" vs hybrid", ci(r[m], hy[m])))},
           "tokens top-10": float(r["tokens"].mean()),
           "expansion ms p50 / p95 (Python)": (lambda x: f"{percentile(x, 50):.2f} / {percentile(x, 95):.2f}")(
               ms[k]) if (k := a.replace("hybrid + ", "").replace("gated", "always")) in ms else ""}
          for a, r in res.items()])
    rows = []
    for e in graphs:
        a = res[f"hybrid + PPR always ({e})"]["all@10"]
        for name, sel in (("gate fired", fired), ("gate not fired", ~fired)):
            rows.append({"edges": e, "subset": f"{name}: PPR always - hybrid, all@10", "n": int(sel.sum()),
                         "hybrid all@10": float(hy["all@10"][sel].mean()) if sel.any() else "",
                         "paired delta": ci(a[sel], hy["all@10"][sel]) if sel.sum() > 1 else ""})
    if len(graphs) == 2:
        e2, e1 = graphs
        for m in ("all@10", "r@10", *(("any@10",) if "any@10" in hy else ())):
            rows.append({"edges": f"{e1} - {e2}", "subset": f"all questions, PPR always, {m}", "n": n,
                         "paired delta": ci(res[f"hybrid + PPR always ({e1})"][m], res[f"hybrid + PPR always ({e2})"][m])})
    show(f"{ds}: gate split (``_ASKS_VIA`` fires on {fired.mean():.1%}; classify_query: "
         + ", ".join(f"{k} {v}" for k, v in sorted(strategies.items())) + ") and edge variants", rows)
    summary.append({"dataset": ds, "gate fires": f"{fired.mean():.1%}",
                    **{a: f"{r['all@10'].mean():.3f}" + ("" if a == "hybrid" else f" ({ci(r['all@10'], hy['all@10'])})")
                       for a, r in res.items()}})
    if args.check and ds in HAS_LINKS:
        checks.append({"dataset": ds, "edges": "hyperlink",
                       **check_against_sqlite(titles, data["edges"]["hyperlink"], pools)})


def score(args) -> int:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    out, summary, checks = [], [], []

    def show(title: str, rows: list[dict]) -> None:
        out.append(f"\n### {title}\n\n{table(rows)}")
        print(out[-1], flush=True)

    for ds in args.datasets:
        score_one(ds, args, enc, show, summary, checks)
    if checks:
        show("Check: resident CSR PPR vs production SqliteGraphStore.ppr_search (same seeds and weights)", checks)
    show("Summary: all-supporting-passages-in-top-10 (paired 95% interval vs hybrid)", summary)
    (DER / "score.md").write_text("\n".join(out) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("links-hotpot", "links-2wiki", "prep", "embed", "score"))
    ap.add_argument("--zip", type=Path)
    ap.add_argument("--datasets", type=lambda s: s.split(","), default=list(DATASETS))
    ap.add_argument("--check", action="store_true", help="compare the resident PPR with SqliteGraphStore")
    args = ap.parse_args(argv)
    return {"links-hotpot": links_hotpot, "links-2wiki": links_2wiki, "prep": prep, "embed": embed,
            "score": score}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
