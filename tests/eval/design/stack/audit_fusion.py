"""Audit of the #399 retrieval result "hybrid = BM25 = 0.570 ev_hit@10" (retrieval only, no LLM, not a CI eval).

Reuses ``score.py``'s data (``$WORK/stack/corpus.jsonl``, ``labels.jsonl``, ``vecs/base*.npy``) and metrics
(``gold``). Dense and BM25 scores are computed for every (question, chunk) pair once, so every fusion variant is
array work. Reports, as markdown tables (also written to ``$WORK/stack/audit_fusion.md``):

0. gates: the doc's BM25 / dense / hybrid numbers reproduce; the BM25 matrix matches ``bm25s.retrieve``;
1. truncation: share of evidence chunks whose ``has_answer`` turn is cut by the 1,000-char limit, hit rates by
   class, and BM25 re-run on the untruncated round text (no embedding needed);
2. fusion: score.py's min-max-over-top-50 (== LanceDB ``LinearCombinationReranker``) at w = 0..1, RRF k=60,
   and fusion over full score vectors (pool 200 + 200) with min-max and z-score; 2-fold CV for the chosen weight;
3. pooling: each question against its own haystack's chunks, BM25 re-indexed per question (its own IDF);
4. per question type.

    ALAYA_DESIGN_WORK=/tmp/alaya-design ALAYA_LME_DATA=tests/eval/longmemeval/data/longmemeval_s_cleaned.json \
      uv run --no-sync --with bm25s --with PyStemmer python -m tests.eval.design.stack.audit_fusion
"""
from __future__ import annotations

import json
import sys
from functools import partial

import bm25s
import numpy as np

from tests.eval.design.common import LME, table
from tests.eval.design.stack.score import OUT, bm25_top, gold, hybrid, mm

CUT, K, POOL = 1000, 50, 200
METRICS = ("ev_hit@10", "ev_all@10", "ev_all@50", "recall_any@10")


def bm25_matrix(texts: list[str], qs: list[str], stemmer=None) -> np.ndarray:
    """Full BM25 score of every chunk for every query: score.py's bm25s setup (en stopwords, no stemmer)."""
    r = bm25s.BM25()
    r.index(bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False), show_progress=False)
    qt = bm25s.tokenize(qs, stopwords="en", stemmer=stemmer, return_ids=False, show_progress=False)
    return np.stack([r.get_scores(q) if q else np.zeros(len(texts)) for q in qt]).astype(np.float32)


def top(x: np.ndarray, k: int = K) -> np.ndarray:
    if len(x) <= k:
        return np.argsort(-x, kind="stable")
    idx = np.argpartition(-x, k)[:k]
    return idx[np.argsort(-x[idx], kind="stable")]


def lin_top(d, b, w, depth=K):
    """score.py's ``hybrid``: min-max within each list's own top-``depth``, a doc missing from one list scores 0."""
    s: dict[int, float] = {}
    for j, v in zip(top(d, depth), mm(d[top(d, depth)])):
        s[int(j)] = w * v
    for j, v in zip(top(b, depth), mm(b[top(b, depth)])):
        s[int(j)] = s.get(int(j), 0.0) + (1 - w) * v
    return np.array(sorted(s, key=s.get, reverse=True)[:K])


def rrf(d, b, k=60):
    s: dict[int, float] = {}
    for lst in (top(d), top(b)):
        for r, j in enumerate(lst):
            s[int(j)] = s.get(int(j), 0.0) + 1 / (k + r + 1)
    return np.array(sorted(s, key=s.get, reverse=True)[:K])


def z(x):
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def full(d, b, w, norm):
    """Both true scores for every candidate in dense top-200 + BM25 top-200, normalised over that pool."""
    c = np.unique(np.concatenate([top(d, POOL), top(b, POOL)]))
    s = w * norm(d[c]) + (1 - w) * norm(b[c])
    return c[np.argsort(-s, kind="stable")[:K]]


WS = [round(0.1 * i, 1) for i in range(11)]
VARIANTS = {"BM25 only": lambda d, b: top(b), "dense only": lambda d, b: top(d),
            **{f"minmax top-50 w={w}": partial(lin_top, w=w) for w in WS},
            **{f"minmax top-{n} w=0.7": partial(lin_top, w=0.7, depth=n) for n in (80, 120)},  # production depths
            "RRF k=60 (top-50 each)": rrf,
            **{f"full minmax w={w}": partial(full, w=w, norm=mm) for w in WS},
            **{f"full z-score w={w}": partial(full, w=w, norm=z) for w in WS}}


def ci(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    return f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}" if len(d) > 1 else f"{d.mean():+.3f}"


def main() -> int:
    corpus = [json.loads(line) for line in (OUT / "corpus.jsonl").read_text().splitlines()]
    labels = [json.loads(line) for line in (OUT / "labels.jsonl").read_text().splitlines()]
    sids, texts, qs = [c["sid"] for c in corpus], [c["text"] for c in corpus], [lab["q"] for lab in labels]
    cv, qv = np.load(OUT / "vecs" / "base.npy"), np.load(OUT / "vecs" / "base.q.npy")
    data = {q["question_id"]: q for q in json.loads(LME.read_text())}
    sess: dict[str, list] = {}
    for q in data.values():  # first occurrence wins, as in embed_corpus.rounds
        for sid, s in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            sess.setdefault(sid, s)
    index = {(c["sid"], c["round"]): i for i, c in enumerate(corpus)}
    n = len(labels)
    out: list[str] = []

    def show(title: str, rows: list[dict]) -> None:
        out.append(f"\n### {title}\n\n{table(rows)}")
        print(out[-1], flush=True)

    # 0. gates
    bm_ids, bm_sc = bm25_top(texts, qs)
    ref = {"BM25": gold(bm_ids, labels, sids), "dense": gold(np.argsort(-(qv @ cv.T), 1)[:, :K], labels, sids),
           "hybrid w=0.7": gold(hybrid(qv, cv, bm_ids, bm_sc), labels, sids)}
    for name, want in (("BM25", 0.570), ("dense", 0.496), ("hybrid w=0.7", 0.570)):
        assert abs(ref[name]["ev_hit@10"].mean() - want) < 0.0015, f"doc table does not reproduce: {name}"
    sd = (qv @ cv.T).astype(np.float32)
    sb = bm25_matrix(texts, qs)
    gap = max(float(np.abs(np.sort(sb[i])[::-1][:K] - bm_sc[i]).max()) for i in range(n))
    assert gap < 1e-3, f"BM25 matrix differs from bm25s.retrieve by {gap}"
    empty = sum(not lab["evidence"] for lab in labels)
    show("0. Gates", [{"check": "doc table reproduces (BM25 / dense / hybrid ev_hit@10)",
                       "value": " / ".join(f"{g['ev_hit@10'].mean():.3f}" for g in ref.values())},
                      {"check": "BM25 matrix vs bm25s.retrieve top-50, max score gap", "value": f"{gap:.2g}"},
                      {"check": "questions with empty evidence", "value": str(empty)}])

    def run(f, d=sd, b=sb, qidx=range(n)) -> dict[str, np.ndarray]:
        return gold(np.stack([np.pad(r := f(d[i], b[i]), (0, K - len(r)), constant_values=r[-1]) for i in qidx]),
                    [labels[i] for i in qidx], sids)

    # 1. truncation
    cls: list[dict[int, str]] = []  # per question: evidence chunk -> inside / partly / wholly
    for lab in labels:
        q, mine = data[lab["qid"]], {}
        for sid in set(lab["gold"]):
            turns = sess[sid]
            for i, t in enumerate(turns):
                if not t.get("has_answer") or (sid, i // 2) not in index:
                    continue
                pair = turns[i - i % 2: i - i % 2 + 2]
                start = 0 if i % 2 == 0 else len(f"{pair[0]['role']}: {pair[0]['content']}") + 1
                end = start + len(f"{t['role']}: {t['content']}")
                c = "inside" if end <= CUT else "wholly" if start + len(t["role"]) + 2 >= CUT else "partly"
                j = index[(sid, i // 2)]
                order = ("inside", "partly", "wholly")
                mine[j] = min(mine.get(j, "wholly"), c, key=order.index)  # a chunk is as visible as its best turn
        cls.append(mine)
    full_texts = []
    for c in corpus:
        turns = sess[c["sid"]][2 * c["round"]: 2 * c["round"] + 2]
        full_texts.append("\n".join(f"{t['role']}: {t['content']}" for t in turns))
    assert all(f[:CUT] == t for f, t in zip(full_texts, texts)), "untruncated text does not match the corpus"
    assert all(set(m) == set(lab["evidence"]) for m, lab in zip(cls, labels)), "classified chunks != evidence"
    sb_full = bm25_matrix(full_texts, qs)
    ranks = {"BM25": [top(sb[i], 10) for i in range(n)], "dense": [top(sd[i], 10) for i in range(n)],
             "hybrid w=0.7": [lin_top(sd[i], sb[i], 0.7)[:10] for i in range(n)],
             "BM25, untruncated text": [top(sb_full[i], 10) for i in range(n)]}
    rows = []
    for c in ("inside", "partly", "wholly"):
        pairs = [(i, j) for i in range(n) for j, k in cls[i].items() if k == c]
        rows.append({"evidence chunks": c, "n": len(pairs), "share": len(pairs) / sum(map(len, cls)),
                     **{f"{m} in top-10": float(np.mean([j in set(ranks[m][i].tolist()) for i, j in pairs]))
                        for m in ranks}})
    show("1a. Evidence chunks by where the has_answer turn falls against the 1,000-char cut", rows)
    group = ["none cut" if all(k == "inside" for k in m.values()) else
             "all cut" if all(k != "inside" for k in m.values()) else "some cut" for m in cls]
    hits = {m: np.array([bool(set(r.tolist()) & set(lab["evidence"])) for r, lab in zip(ranks[m], labels)], float)
            for m in ranks}
    rows = []
    for g in ("none cut", "some cut", "all cut", "all"):
        sel = np.array([g in ("all", x) for x in group])
        if not sel.any():
            continue
        rows.append({"questions": g, "n": int(sel.sum()), **{m: float(h[sel].mean()) for m, h in hits.items()},
                     "untruncated - BM25": ci(hits["BM25, untruncated text"][sel], hits["BM25"][sel])})
    show("1b. ev_hit@10 by question (cut = some evidence chunk's answer turn is not wholly inside the first "
         "1,000 chars)", rows)

    # 2. fusion
    res = {name: run(f) for name, f in VARIANTS.items()}
    best = max((k for k in res if k not in ("BM25 only", "dense only")), key=lambda k: res[k]["ev_hit@10"].mean())
    rows = [{"variant": k, **{m: float(g[m].mean()) for m in METRICS},
             "d_ev_hit vs BM25": ci(g["ev_hit@10"], res["BM25 only"]["ev_hit@10"]),
             "d_ev_hit vs best": ci(g["ev_hit@10"], res[best]["ev_hit@10"]),
             "d_ev_all@50 vs BM25": ci(g["ev_all@50"], res["BM25 only"]["ev_all@50"])} for k, g in res.items()]
    show(f"2a. Fusion on the pooled corpus (best by ev_hit@10, picked in-sample: {best})", rows)
    assert res["minmax top-50 w=0.0"]["ev_hit@10"].mean() == res["BM25 only"]["ev_hit@10"].mean()
    assert res["minmax top-50 w=1.0"]["ev_hit@10"].mean() == res["dense only"]["ev_hit@10"].mean()
    b, rows = res["BM25 only"]["ev_hit@10"], []
    for name, h in (("score.py hybrid() w=0.7 (the doc's 0.570)", ref["hybrid w=0.7"]["ev_hit@10"]),
                    ("minmax top-50 w=0.7 (this script)", res["minmax top-50 w=0.7"]["ev_hit@10"]),
                    (best, res[best]["ev_hit@10"])):
        rows.append({"variant vs BM25": name, "both hit": int((h * b).sum()), "variant only": int((h > b).sum()),
                     "BM25 only": int((b > h).sum()), "neither": int(((1 - h) * (1 - b)).sum())})
    show("2b. Discordant questions (ev_hit@10)", rows)
    # score.py's hybrid() takes BM25 ids from bm25s.retrieve, this script from get_scores: same scores, tie order may differ
    ours = [lin_top(sd[i], sb[i], 0.7)[:10] for i in range(n)]
    theirs = hybrid(qv, cv, bm_ids, bm_sc)[:, :10]
    diff = [i for i in range(n) if set(ours[i].tolist()) != set(theirs[i].tolist())]
    bm_ties = sum(len(np.unique(bm_sc[i])) < K for i in diff)
    h7 = res["minmax top-50 w=0.7"]["ev_hit@10"]
    show("2b'. score.py hybrid() vs this script's w=0.7, and depth / pooled-normalisation effects at w=0.7",
         [{"check": "questions whose top-10 set differs (of which with tied BM25 top-50 scores)",
           "value": f"{len(diff)} ({bm_ties})"},
          {"check": "ev_hit@10 differs on", "value": str(int((ref['hybrid w=0.7']['ev_hit@10'] != h7).sum()))},
          *({"check": f"{k} - minmax top-50 w=0.7", "value": ci(res[k]["ev_hit@10"], h7)}
            for k in ("minmax top-80 w=0.7", "minmax top-120 w=0.7", "full minmax w=0.7", "full z-score w=0.7"))])
    rows = []
    for fam in ("minmax top-50", "full minmax", "full z-score"):
        cv_hit = np.empty(n)
        for fold in (0, 1):
            tr, te = np.arange(n) % 2 != fold, np.arange(n) % 2 == fold
            w = max(WS, key=lambda w: res[f"{fam} w={w}"]["ev_hit@10"][tr].mean())
            cv_hit[te] = res[f"{fam} w={w}"]["ev_hit@10"][te]
        rows.append({"family": fam, "2-fold CV ev_hit@10": float(cv_hit.mean()), "vs BM25": ci(cv_hit, b)})
    show("2c. Weight chosen on half the questions, scored on the other half", rows)
    stem = __import__("Stemmer").Stemmer("english")
    sb_st = bm25_matrix(texts, qs, stem)
    rows = [{"variant": k, **{m: float(g[m].mean()) for m in METRICS}, "d_ev_hit vs BM25": ci(g["ev_hit@10"], b)}
            for k, g in (("BM25 stemmed", run(VARIANTS["BM25 only"], b=sb_st)),
                         ("minmax top-50 w=0.7, stemmed BM25", run(VARIANTS["minmax top-50 w=0.7"], b=sb_st)),
                         (f"{best}, stemmed BM25", run(VARIANTS[best], b=sb_st)),
                         ("BM25 untruncated", run(VARIANTS["BM25 only"], b=sb_full)),
                         (f"{best}, untruncated BM25", run(VARIANTS[best], b=sb_full)))]
    show("2d. Side checks: BM25 with a Snowball stemmer, and BM25 on untruncated text (dense stays truncated)", rows)

    # 3. pooling: each question against its own haystack's chunks
    per = {k: {m: [] for m in METRICS} for k in ("BM25 only", "dense only", "minmax top-50 w=0.7", best)}
    cover, sizes, full_hay_hit, sub_hay_hit = [], [], [], []
    for i, lab in enumerate(labels):
        q = data[lab["qid"]]
        hay = set(q["haystack_session_ids"])
        u = np.array([j for j, s in enumerate(sids) if s in hay])
        total = sum((len(sess[s]) + 1) // 2 for s in hay)
        cover.append(len(u) / total)
        sizes.append(len(u))
        bq = bm25_matrix([texts[j] for j in u], [lab["q"]])[0]
        for k in per:
            g = gold(u[VARIANTS[k](sd[i, u], bq)][None, :], [lab], sids)
            for m in METRICS:
                per[k][m].append(g[m][0])
        # anchor without vectors: BM25 over the complete haystack (every round, same 1,000-char text)
        keys = [(s, r) for s in q["haystack_session_ids"] for r in range((len(sess[s]) + 1) // 2)]
        ht = ["\n".join(f"{t['role']}: {t['content']}" for t in sess[s][2 * r: 2 * r + 2])[:CUT] for s, r in keys]
        ev = {(sids[j], corpus[j]["round"]) for j in lab["evidence"]}
        full_hay_hit.append(bool({keys[j] for j in top(bm25_matrix(ht, [lab["q"]])[0], 10)} & ev))
        sub_hay_hit.append(per["BM25 only"]["ev_hit@10"][-1])
    per = {k: {m: np.array(v) for m, v in g.items()} for k, g in per.items()}
    rows = [{"variant": k, **{m: float(g[m].mean()) for m in METRICS},
             "d_ev_hit vs BM25": ci(g["ev_hit@10"], per["BM25 only"]["ev_hit@10"])} for k, g in per.items()]
    show(f"3a. Per-question haystack (chunks in the corpus only: median {int(np.median(sizes))} per question, "
         f"{np.mean(cover):.0%} of each haystack's rounds on average; BM25 re-indexed per question)", rows)
    show("3b. How much easier the partial haystack is (BM25 only, no vectors needed)",
         [{"haystack": "partial (chunks with vectors)", "ev_hit@10": float(np.mean(sub_hay_hit))},
          {"haystack": "complete (every round)", "ev_hit@10": float(np.mean(full_hay_hit))}])
    # where pooled top-10s come from: the question's own haystack, or another question's (a different simulated user)
    rows = []
    for k in ("BM25 only", "dense only"):
        src = [("gold" if sids[j] in lab["gold"] else
                "own" if sids[j] in data[lab["qid"]]["haystack_session_ids"] else "other")
               for i, lab in enumerate(labels) for j in VARIANTS[k](sd[i], sb[i])[:10]]
        rows.append({"pooled top-10": k, "own gold sessions": src.count("gold") / len(src),
                     "own non-gold haystack sessions": src.count("own") / len(src),
                     "other questions' sessions": src.count("other") / len(src)})
    show("3c. Pooled top-10 by source", rows)
    # unlabelled positives: chunks in other sessions that duplicate a question's evidence (exact text or cosine >= 0.95)
    by_text: dict[str, list[int]] = {}
    for j, t in enumerate(texts):
        by_text.setdefault(t, []).append(j)
    alias = []
    for lab in labels:
        e = np.array(lab["evidence"])
        near = set(np.nonzero((cv @ cv[e].T).max(1) >= 0.95)[0].tolist()) | {j for x in e for j in by_text[texts[x]]}
        alias.append({j for j in near if sids[j] not in lab["gold"]})
    rows = []
    for k in ("BM25 only", "dense only", "minmax top-50 w=0.7", best):
        r10 = [set(VARIANTS[k](sd[i], sb[i])[:10].tolist()) for i in range(n)]
        hit = np.array([bool(r & set(lab["evidence"])) for r, lab in zip(r10, labels)], float)
        dup = np.array([bool(r & (set(lab["evidence"]) | a)) for r, lab, a in zip(r10, labels, alias)], float)
        rows.append({"variant": k, "ev_hit@10": float(hit.mean()), "counting duplicates as hits": float(dup.mean())})
    show(f"3d. Duplicated evidence in other sessions ({sum(map(bool, alias))} of {n} questions have any; "
         f"{sum(map(len, alias))} chunks)", rows)

    # 4. per question type
    rows = []
    types = np.array([lab["type"] for lab in labels])
    pick = {"BM25": res["BM25 only"], "dense": res["dense only"], "hybrid w=0.7": res["minmax top-50 w=0.7"],
            best: res[best]}
    for t in [*sorted(set(types)), "all"]:
        sel = np.ones(n, bool) if t == "all" else types == t
        bh, dh = pick["BM25"]["ev_hit@10"][sel], pick["dense"]["ev_hit@10"][sel]
        rows.append({"type": t, "n": int(sel.sum()), **{k: float(g["ev_hit@10"][sel].mean()) for k, g in pick.items()},
                     "dense - BM25": ci(dh, bh), "dense-only wins": int((dh > bh).sum()),
                     "BM25-only wins": int((bh > dh).sum()),
                     "best - BM25": ci(pick[best]["ev_hit@10"][sel], bh)})
    show("4. ev_hit@10 by question type (pooled corpus)", rows)

    (OUT / "audit_fusion.md").write_text("\n".join(out) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
