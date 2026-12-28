"""Score embedder variants on the #399 labelled corpus: retrieval only, no LLM (not a CI eval).

For each ``$WORK/stack/vecs/<variant>.npy`` that covers the whole corpus:
- gold metrics over the 470 answerable LongMemEval-S questions, dense-only and hybrid:
  ``recall_any@10`` (a gold session among the top-10 chunks), ``evidence_hit@10`` (a gold ``has_answer`` round in the
  top 10), ``evidence_hit_all@10`` / ``@50`` (every gold round in the top 10 / 50);
  hybrid = BM25 top-50 (bm25s) + dense top-50, min-max normalised, vector weight 0.7 (a proxy for today's fusion);
  ``d_ev_hit`` is the paired difference against ``base`` with its 95% interval (1.96 standard errors);
- for variants of today's model (embeddinggemma-300m), drift against ``base`` (fastembed fp32):
  mean cosine of the same chunk, ``ov10`` = top-10 overlap with the variant on both sides, and ``ov10_qonly`` =
  variant queries against the fp32 corpus (a query-side-only switch, no re-embed);
- ``bin3_rec10``: the #389 three-stage scan (sign bits top-1000 → int8 top-50 → f32) against the variant's own exact
  top-10, i.e. how well the model survives binary codes.

The pooled 52k corpus is harder than one question's own haystack, so these numbers are relative only; they are
not comparable to the per-question ``evidence_hit`` in ``models.py``.

    python -m tests.eval.design.stack.score
"""
from __future__ import annotations

import json
import sys

import numpy as np

from tests.eval.design.common import WORK, table

OUT = WORK / "stack"
SAME_SPACE = ("base", "ort-", "gguf-")


def topk(q: np.ndarray, c: np.ndarray, k: int) -> np.ndarray:
    s = q @ c.T
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(s, idx, 1), 1), 1)


def bm25_top(texts: list[str], qs: list[str], k: int = 50) -> tuple[np.ndarray, np.ndarray]:
    cache = OUT / "bm25_top50.npz"
    if cache.exists():
        z = np.load(cache)
        return z["ids"], z["scores"]
    import bm25s
    r = bm25s.BM25()
    r.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)
    ids, scores = r.retrieve(bm25s.tokenize(qs, stopwords="en", show_progress=False), k=k, show_progress=False)
    np.savez(cache, ids=ids, scores=scores)
    return ids, scores


def mm(x: np.ndarray) -> np.ndarray:
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.ones_like(x)


def hybrid(qv, cv, bm_ids, bm_sc, w=0.7, k=50) -> np.ndarray:
    dense = topk(qv, cv, k)
    out = np.empty((len(qv), k), dtype=np.int64)
    for i in range(len(qv)):
        ds = mm(cv[dense[i]] @ qv[i])
        score: dict[int, float] = {}
        for j, s in zip(dense[i], ds):
            score[int(j)] = w * s
        for j, s in zip(bm_ids[i], mm(bm_sc[i])):
            score[int(j)] = score.get(int(j), 0.0) + (1 - w) * s
        out[i] = sorted(score, key=score.get, reverse=True)[:k]
    return out


def gold(top: np.ndarray, labels: list[dict], sids: list[str]) -> dict[str, np.ndarray]:
    r_any, ev, ev_all10, ev_all50 = [], [], [], []
    for t, lab in zip(top, labels):
        t10, e = set(t[:10].tolist()), set(lab["evidence"])
        r_any.append(bool({sids[j] for j in t10} & set(lab["gold"])))
        ev.append(bool(t10 & e))
        ev_all10.append(e <= t10)
        ev_all50.append(e <= set(t[:50].tolist()))
    return {k: np.array(v, dtype=float) for k, v in
            (("recall_any@10", r_any), ("ev_hit@10", ev), ("ev_all@10", ev_all10), ("ev_all@50", ev_all50))}


def three_stage(qv, cv, k=10) -> np.ndarray:
    bits = np.packbits(cv > 0, axis=1)
    qbits = np.packbits(qv > 0, axis=1)
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.uint16)
    scale = np.abs(cv).max()
    c8 = np.clip(np.round(cv / scale * 127), -127, 127).astype(np.int8)
    out = np.empty((len(qv), k), dtype=np.int64)
    for i in range(len(qv)):
        ham = pop[np.bitwise_xor(bits, qbits[i])].sum(1)
        cand = np.argpartition(ham, 1000)[:1000]
        q8 = np.clip(np.round(qv[i] / scale * 127), -127, 127).astype(np.int32)
        c50 = cand[np.argsort(-(c8[cand].astype(np.int32) @ q8))[:50]]
        out[i] = c50[np.argsort(-(cv[c50] @ qv[i]))[:k]]
    return out


def main() -> int:
    corpus = [json.loads(line) for line in (OUT / "corpus.jsonl").read_text().splitlines()]
    labels = [json.loads(line) for line in (OUT / "labels.jsonl").read_text().splitlines()]
    sids = [c["sid"] for c in corpus]
    bm_ids, bm_sc = bm25_top([c["text"] for c in corpus], [lab["q"] for lab in labels])
    base_c, base_q = np.load(OUT / "vecs" / "base.npy"), np.load(OUT / "vecs" / "base.q.npy")
    base_top = topk(base_q, base_c, 50)
    base_g = gold(base_top, labels, sids)
    base_h = gold(hybrid(base_q, base_c, bm_ids, bm_sc), labels, sids)
    rows = [{"variant": "BM25 only (bm25s)", **{k: v.mean() for k, v in gold(bm_ids, labels, sids).items()}}]
    names = sorted(p.name[:-4] for p in (OUT / "vecs").glob("*.npy") if not p.name.endswith(".q.npy"))
    for name in names:
        cv = np.load(OUT / "vecs" / f"{name}.npy")
        qv = np.load(OUT / "vecs" / f"{name}.q.npy")
        if len(cv) != len(corpus):
            # a sampled run still has all 470 queries: score a query-side-only switch against the fp32 corpus
            if name.startswith(SAME_SPACE) and name.endswith("-s64") and qv.shape[1] == base_c.shape[1]:
                g = gold(topk(qv, base_c, 50), labels, sids)
                d = g["ev_hit@10"] - base_g["ev_hit@10"]
                qo = topk(qv, base_c, 10)
                row = {"variant": f"{name[:-4]} queries x fp32 corpus (dense)", **{k: v.mean() for k, v in g.items()},
                       "d_ev_hit": f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}",
                       "ov10_qonly": float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(qo, base_top[:, :10])]))}
                rows.append(row)
                print(table([row]).splitlines()[-1], flush=True)
            continue
        top = topk(qv, cv, 50)
        for mode, g, ref in (("dense", gold(top, labels, sids), base_g),
                             ("hybrid", gold(hybrid(qv, cv, bm_ids, bm_sc), labels, sids), base_h)):
            d = g["ev_hit@10"] - ref["ev_hit@10"]
            row = {"variant": f"{name} ({mode})", **{k: v.mean() for k, v in g.items()},
                   "d_ev_hit": f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}" if name != "base" else ""}
            if mode == "dense":
                row["bin3_rec10"] = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(three_stage(qv, cv), top[:, :10])]))
                if name.startswith(SAME_SPACE) and cv.shape[1] == base_c.shape[1]:
                    row["cos_doc"] = float((cv * base_c).sum(1).mean())
                    row["ov10"] = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top[:, :10], base_top[:, :10])]))
                    qo = topk(qv, base_c, 10)
                    row["ov10_qonly"] = float(np.mean([len(set(a) & set(b)) / 10 for a, b in zip(qo, base_top[:, :10])]))
            rows.append(row)
            print(table([row]).splitlines()[-1], flush=True)
    md = table(rows)
    (OUT / "score.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
