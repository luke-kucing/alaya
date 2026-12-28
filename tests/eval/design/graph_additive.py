"""Additive graph expansion: graph hits may only take hybrid's last slots (#389 follow-up; retrieval only, no LLM).

Reuses ``graph_benefit.py``'s cached passages, vectors and edges. Per question, hybrid (min-max, w=0.7, depth 80)
gives the top 20 with scores; production's ``expand_with_bitemporal_graph`` (PPR) and ``expand_with_graph``
(1-hop) run verbatim on it, exactly as in ``graph_benefit.py``, and their graph-found passages become candidates:

- PPR: every row the expansion marks ``via_graph`` (new notes and PPR-boosted pool hits), by merged score;
- 1-hop: the notes ``expand_with_graph`` adds (at most 5, at 0.5 x the parent's score).

Candidates already in hybrid's top 10 are skipped. ``fill``: hybrid's top 10 - r stay; from the bottom up, the
k-th candidate replaces hybrid's (10 - k)-th result if its score >= t x that result's score, else filling stops.
t = 0 is "reserve r slots", t = inf is hybrid. t is picked per (edges, method, r) on one half of every dataset's
questions (interleaved) and scored on the other half, both ways, maximising the mean over the five datasets of
each one's own metric: all@10 for multi-hop, any@10 for NQ (any answer-bearing passage), subject@10 for PopQA.

Edges: ``mention`` everywhere, and ``best`` = hyperlinks on HotpotQA and 2Wiki, ``mention-one`` on MuSiQue and NQ,
``mention`` on PopQA. ``dilute`` pools all five corpora (45,895 passages, cached vectors), rebuilds the edges over
the pool, counts exact-text duplicates of a gold passage as gold, and reruns the same arms with ``best`` edges and
the t picked undiluted.

    ALAYA_DESIGN_WORK=~/.local/share/alaya-design uv run --no-sync --with bm25s --with PyStemmer --with tiktoken \\
      --with scipy python -I tests/eval/design/graph_additive.py score   # then: dilute
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]  # python -I: repo root and this checkout's src first

import numpy as np  # noqa: E402

from tests.eval.design.common import percentile, table  # noqa: E402
from tests.eval.design.graph_benefit import (  # noqa: E402
    DATASETS, DER, OUT, POOL, SEARCH_LIMIT, VAULT, ResidentGraph, ci, hybrid, link_cache, mention_edges, wiki_key)

RS = (2, 3, 5)
TS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, math.inf)
KEY = {"hotpotqa": "all@10", "2wikimultihopqa": "all@10", "musique": "all@10", "popqa": "subject@10",
       "nq_rear": "any@10"}
BEST = {"hotpotqa": "hyperlink", "2wikimultihopqa": "hyperlink", "musique": "mention-one", "nq_rear": "mention-one",
        "popqa": "mention"}
METRICS = ("all@10", "any@10", "r@5", "subject@10", "tokens")


def fill(hyb: list[int], s: dict[int, float], cands: list[tuple[int, float]], r: int, t: float) -> list[int]:
    top = set(hyb[:10])
    acc: list[int] = []
    for c, sc in cands:
        if c in top or c in acc:
            continue
        if len(acc) == r or not sc >= t * s[hyb[9 - len(acc)]]:
            break
        acc.append(c)
    return hyb[: 10 - len(acc)] + acc


def _check_fill() -> None:
    hyb, s = list(range(10)), {i: 1.0 - i / 10 for i in range(10)}
    assert fill(hyb, s, [(20, 0.0), (21, 0.0)], 2, 0.0) == [*range(8), 20, 21]
    assert fill(hyb, s, [(3, 9.0), (20, 0.15), (21, 0.15)], 2, 1.0) == [*range(9), 20]  # 0.15 >= 0.1, not >= 0.2
    assert fill(hyb, s, [(20, 5.0)], 3, math.inf) == hyb


def evaluate(ds, titles, texts, cv, qv, qrows, edges: dict[str, list], enc) -> tuple[dict, dict]:
    """Per-question metric arrays for every arm, and expansion ms per (edges, method)."""
    from alaya.index import graph_rag
    from tests.eval.design.stack.audit_fusion import bm25_matrix

    assert Path(graph_rag.__file__).resolve().is_relative_to(ROOT), graph_rag.__file__
    dense_all = (qv @ cv.T).astype(np.float32)
    bm_all = bm25_matrix(texts, [q["q"] for q in qrows])
    ntok = [len(enc.encode(t)) for t in texts]
    graph_rag._load_note_excerpt = lambda vault, rel, max_chars=1600: texts[int(rel[2:-3])][:max_chars]
    graphs = {e: ResidentGraph(titles, lst) for e, lst in edges.items()}
    caches = {e: link_cache(len(titles), lst) for e, lst in edges.items()}
    res: dict[str, dict[str, list]] = {}
    ms: dict[str, list[float]] = {}

    def record(arm: str, ids: list[int], gold: list[set[int]], subj: set[int]) -> None:
        """``gold``: one set per gold passage, holding its exact copies (any copy counts)."""
        r = res.setdefault(arm, {m: [] for m in METRICS})
        top, top5 = set(ids[:10]), set(ids[:5])
        r["all@10"].append(float(all(g & top for g in gold)))
        r["any@10"].append(float(any(g & top for g in gold)))
        r["r@5"].append(sum(bool(g & top5) for g in gold) / len(gold))
        r["subject@10"].append(float(bool(subj & top)))
        r["tokens"].append(sum(ntok[j] for j in ids[:10]))

    for i, qr in enumerate(qrows):
        gold = [set(g) for g in qr["groups"]] if "groups" in qr else [{g} for g in qr["gold"]]
        subj = set(qr.get("subject") or ())
        ids, s = hybrid(dense_all[i], bm_all[i])
        record("hybrid", ids, gold, subj)
        pool = [{"path": f"p/{j}.md", "title": titles[j], "directory": "p", "score": s[j], "text": texts[j]}
                for j in ids[:POOL]]
        for e, g in graphs.items():
            t0 = time.perf_counter()
            out = graph_rag.expand_with_bitemporal_graph(pool, VAULT, query=qr["q"], graph_store=g)
            ms.setdefault(f"PPR ({e})", []).append((time.perf_counter() - t0) * 1e3)
            record(f"PPR always ({e})", [int(r["path"][2:-3]) for r in out][:10], gold, subj)
            ppr = [(int(r["path"][2:-3]), float(r["score"])) for r in out if r.get("via_graph")]
            t0 = time.perf_counter()
            out1 = graph_rag.expand_with_graph(pool[:SEARCH_LIMIT], VAULT, cache=caches[e])
            ms.setdefault(f"1-hop ({e})", []).append((time.perf_counter() - t0) * 1e3)
            record(f"1-hop always ({e})", [int(r["path"][2:-3]) for r in out1][:SEARCH_LIMIT], gold, subj)
            top10 = set(ids[:10])
            hop = [(j, float(r["score"])) for r in out1 if (j := int(r["path"][2:-3])) not in top10]
            for method, cands in (("PPR", ppr), ("1-hop", hop)):
                for r in RS:
                    for t in TS:
                        record(f"{method} r={r} t={t} ({e})", fill(ids, s, cands, r, t), gold, subj)
    return {a: {m: np.array(v, dtype=float) for m, v in r.items()} for a, r in res.items()}, ms


def load(ds: str) -> tuple[dict, np.ndarray, np.ndarray]:
    data = json.loads((DER / ds / "prep.json").read_text())
    vd = DER / ds / "vecs"
    cv = np.concatenate([np.load(p) for p in sorted(vd.glob("doc_*.npy")) if ".tmp" not in p.name])
    assert len(cv) == len(data["texts"]), ds
    for q in data["questions"]:
        if "subject" in q:
            q["subject"] = [q["subject"]]
    return data, cv, np.load(vd / "q.npy")


def crossfit(allres: dict[str, dict], cfg: str, method: str, r: int) -> tuple[dict[str, dict], list[float]]:
    """t picked on one half of every dataset's questions, scored on the other half; returns held-out arrays."""
    held = {ds: {m: np.empty_like(v) for m, v in res["hybrid"].items()} for ds, res in allres.items()}
    picks = []
    for fold in (0, 1):
        t = max(TS, key=lambda t, fold=fold: np.mean([
            res[f"{method} r={r} t={t} ({cfg})"][KEY[ds]][np.arange(len(res["hybrid"]["all@10"])) % 2 != fold].mean()
            for ds, res in allres.items()]))
        picks.append(t)
        for ds, res in allres.items():
            te = np.arange(len(res["hybrid"]["all@10"])) % 2 == fold
            for m in held[ds]:
                held[ds][m][te] = res[f"{method} r={r} t={t} ({cfg})"][m][te]
    return held, picks


def edge_name(ds: str, cfg: str, avail) -> str:
    return cfg if cfg == "mention" else BEST[ds] if BEST[ds] in avail else "mention"


def rows_for(ds: str, arms: dict[str, dict], hy: dict, ms: dict[str, str]) -> list[dict]:
    out = []
    for a, r in arms.items():
        row = {"arm": a}
        for m in ("all@10", "any@10", "r@5") + (("subject@10",) if ds == "popqa" else ()):
            row[m] = float(r[m].mean())
            row[f"{m} vs hybrid"] = ci(r[m], hy[m])
        row["tokens top-10"] = float(r["tokens"].mean())
        row["added ms p50 (Python)"] = ms.get(a, "")
        out.append(row)
    return out


def score(args) -> int:
    import tiktoken

    _check_fill()
    enc = tiktoken.get_encoding("o200k_base")
    allres, allms, avail = {}, {}, {}
    for ds in DATASETS:
        data, cv, qv = load(ds)
        avail[ds] = set(data["edges"])
        edges = {cfg: data["edges"][edge_name(ds, cfg, avail[ds])] for cfg in ("mention", "best")}
        t0 = time.perf_counter()
        allres[ds], allms[ds] = evaluate(ds, data["titles"], data["texts"], cv, qv, data["questions"], edges, enc)
        print(f"{ds}: evaluated in {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    out, picks, summary = [], {}, []
    held = {}
    for cfg in ("mention", "best"):
        for method in ("PPR", "1-hop"):
            for r in RS:
                held[(cfg, method, r)], picks[f"{method} r={r} ({cfg})"] = crossfit(allres, cfg, method, r)
    for ds in DATASETS:
        res, hy = allres[ds], allres[ds]["hybrid"]
        arms, msd = {"hybrid": hy}, {}
        for cfg in ("mention", "best"):
            for method in ("PPR", "1-hop"):
                p50 = f"{percentile(allms[ds][f'{method} ({cfg})'], 50):.2f}"
                arms[a := f"{method} always [{cfg}]"] = res[f"{method} always ({cfg})"]
                msd[a] = p50
                for r in RS:
                    arms[a := f"{method} reserve r={r} [{cfg}]"] = res[f"{method} r={r} t=0.0 ({cfg})"]
                    msd[a] = p50
                    pk = picks[f"{method} r={r} ({cfg})"]
                    arms[a := f"{method} r={r} t picked {pk[0]:g}/{pk[1]:g} [{cfg}]"] = held[(cfg, method, r)][ds]
                    msd[a] = p50
        out.append(f"\n### {ds}: additive arms (paired 95% vs hybrid; t picked on the other half; "
                   f"[best] = {edge_name(ds, 'best', avail[ds])} edges)\n\n"
                   f"{table(rows_for(ds, arms, hy, msd))}")
        print(out[-1], flush=True)
        summary.append({"dataset": ds, "metric": KEY[ds], "hybrid": float(hy[KEY[ds]].mean()),
                        **{a: ci(v[KEY[ds]], hy[KEY[ds]]) for a, v in arms.items()
                           if a != "hybrid" and ("reserve" in a or "always" in a or "picked" in a)}})
    out.append(f"\n### Summary: each dataset's own metric, paired delta vs hybrid\n\n{table(summary)}")
    print(out[-1], flush=True)
    (DER / "additive.md").write_text("\n".join(out) + "\n")
    (DER / "additive_picks.json").write_text(json.dumps(picks))
    return 0


def pooled() -> tuple[dict, np.ndarray, dict[str, np.ndarray], dict[str, list]]:
    """All five corpora as one: passages, vectors, per-dataset questions (gold remapped), ``best`` edges."""
    titles, texts, src, vecs, qsets, qvs = [], [], [], [], {}, {}
    for ds in DATASETS:
        data, cv, qv = load(ds)
        off = len(titles)
        titles += data["titles"]
        texts += data["texts"]
        src += [ds] * len(data["titles"])
        vecs.append(cv)
        qsets[ds] = [{**q, "gold": [g + off for g in q["gold"]], "subject": [g + off for g in q.get("subject") or ()]}
                     for q in data["questions"]]
        qvs[ds] = qv
    same: dict[str, list[int]] = {}
    for i, t in enumerate(texts):
        same.setdefault(t, []).append(i)
    for qs in qsets.values():  # an exact copy of a gold passage from another corpus is as good as the gold one
        for q in qs:
            q["groups"] = [same[texts[g]] for g in q["gold"]]
            q["subject"] = sorted({j for g in q["subject"] for j in same[texts[g]]})
    bodies = [t.split("\n", 1)[1] if "\n" in t else "" for t in texts]
    mention, _ = mention_edges(titles, bodies)
    # a title resolves to the source's own corpus first (as it did undiluted), else to the last passage in the pool
    last: dict = {}
    for i, t in enumerate(titles):
        last[t] = last[(src[i], t)] = i
    one = sorted({(a, last.get((src[a], titles[b]), last[titles[b]])) for a, b in mention})
    by_key: dict = {}
    for i, t in enumerate(titles):
        by_key[wiki_key(t)] = by_key[(src[i], wiki_key(t))] = i
    hyper = set()
    for ds in ("hotpotqa", "2wikimultihopqa"):
        links = json.loads((OUT / f"{ds}_links.json").read_text())
        for a in (i for i, s in enumerate(src) if s == ds):
            for x in links.get(wiki_key(titles[a]), []):
                key = wiki_key(x.split("#")[0])
                if (b := by_key.get((ds, key), by_key.get(key))) is not None and wiki_key(titles[b]) != wiki_key(titles[a]):
                    hyper.add((a, b))
    edges = {"hyperlink": sorted(hyper), "mention-one": one}
    return {"titles": titles, "texts": texts, "questions": qsets}, np.concatenate(vecs), qvs, edges


def _linked(golds: list[list[int]], edges: set) -> int:
    und = {(min(a, b), max(a, b)) for a, b in edges}
    return sum(any((min(x, y), max(x, y)) in und for x in g for y in g if x < y) for g in golds)


def dilute(args) -> int:
    import tiktoken

    from tests.eval.design.graph_benefit import degree_row

    enc = tiktoken.get_encoding("o200k_base")
    picks = json.loads((DER / "additive_picks.json").read_text())
    data, cv, qvs, edges = pooled()
    n = len(data["titles"])
    out = [f"\n### Dilution: the five corpora pooled ({n:,} passages), edges rebuilt over the pool\n\n"
           + table([{"edges": e, **degree_row(n, lst)} for e, lst in edges.items()])]
    print(out[-1], flush=True)
    summary, kept, shrink = [], [], []
    off = 0
    for ds in DATASETS:
        e = BEST[ds] if BEST[ds] in edges else "mention-one"
        base, bcv, bqv = load(ds)
        ue = edge_name(ds, "best", set(base["edges"]))
        und = {(a + off, b + off) for a, b in base["edges"][ue]}
        pe = set(map(tuple, edges[e]))
        golds = [[g + off for g in q["gold"]] for q in base["questions"]]
        kept.append({"dataset": ds, "undiluted [best] edges": f"{ue} {len(und):,}", "surviving in the pool": len(und & pe),
                     "gold pair linked, undiluted": _linked(golds, und), "gold pair linked, pooled": _linked(golds, pe)})
        off += len(base["titles"])
        ures, _ = evaluate(ds, base["titles"], base["texts"], bcv, bqv, base["questions"], {"best": base["edges"][ue]}, enc)
        res, ms = evaluate(ds, data["titles"], data["texts"], cv, qvs[ds], data["questions"][ds], {"best": edges[e]}, enc)
        hy, k = res["hybrid"], KEY[ds]
        t3 = picks["PPR r=3 (best)"][0]
        srow = {"dataset": ds, "metric": k, "hybrid undiluted": float(ures["hybrid"][k].mean()),
                "hybrid pooled": float(hy[k].mean())}
        for a in ("PPR always (best)", f"PPR r=3 t={t3} (best)", "1-hop always (best)"):
            ug, dg = ures[a][k] - ures["hybrid"][k], res[a][k] - hy[k]
            srow[f"{a}: gain undiluted"] = f"{ug.mean():+.3f}"
            srow[f"{a}: gain pooled"] = f"{dg.mean():+.3f}"
            srow[f"{a}: pooled - undiluted"] = ci(dg, ug)
        shrink.append(srow)
        row = {"dataset": ds, "metric": k, "edges": e, "hybrid": float(hy[k].mean())}
        for method in ("PPR", "1-hop"):
            row[f"{method} always"] = ci(res[f"{method} always (best)"][k], hy[k])
            for r in RS:
                row[f"{method} reserve r={r}"] = ci(res[f"{method} r={r} t=0.0 (best)"][k], hy[k])
                t = picks[f"{method} r={r} (best)"][0]
                row[f"{method} r={r} t={t:g}"] = ci(res[f"{method} r={r} t={t} (best)"][k], hy[k])
            row[f"{method} ms p50"] = f"{percentile(ms[f'{method} (best)'], 50):.1f}"
        summary.append(row)
    out.append(f"\n### Dilution: each dataset's own metric, paired delta vs pooled hybrid ([best] edges, t from the "
               f"undiluted fold-A pick)\n\n{table(summary)}")
    out.append(f"\n### Dilution: undiluted links kept in the pool (titles resolve to their own corpus first)\n\n"
               f"{table(kept)}")
    out.append(f"\n### Dilution: gain shrink, paired per question (pooled gain - undiluted gain)\n\n{table(shrink)}")
    print("\n".join(out[-3:]), flush=True)
    (DER / "dilute.md").write_text("\n".join(out) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("score", "dilute"))
    args = ap.parse_args(argv)
    return {"score": score, "dilute": dilute}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
