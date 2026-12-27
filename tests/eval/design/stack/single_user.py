"""Single-user retrieval ruler on LongMemEval-M (#399; retrieval only, no LLM, not a CI eval).

The pooled 52k S corpus mixes 470 users (BM25 wins as a pooling artefact) and one question's own S haystack sits at
the ceiling (dense ev_hit@10 0.987). Here each question searches only its own M haystack (~500 sessions), chunked
exactly as ``corpus.py`` (user + assistant round, first 1,000 chars; evidence = rounds holding a gold
``has_answer`` turn, by position). Vectors are today's model through ``embed_chunks`` / ``embed_query``; chunks
are deduped by text hash and any vector already in ``$WORK/stack/vecs/base.npy`` is reused.

Three phases, all under ``$WORK/single``:

- ``prep``: stratified sample (by ``question_type``, proportional, seed 0), cut to ``--max-new`` new chunks,
  print counts. No model.
- ``embed``: parity check against cached vectors, then the new chunks in slabs (resumable) and the queries.
- ``score``: per question, BM25 (bm25s, re-indexed on its own haystack), dense, min-max hybrid w=0..1, z-score
  hybrid w=0..1, RRF k=60; paired 95% intervals; weight picked on one half and scored on the other; per type.

    ALAYA_DESIGN_WORK=/tmp/alaya-design uv run --no-sync --with bm25s --with PyStemmer python -I \
      tests/eval/design/stack/single_user.py prep --data /tmp/alaya-design/lme-m/longmemeval_m_cleaned.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run with python -I: the repo root is not on sys.path

import numpy as np  # noqa: E402

from tests.eval.design.common import WORK, table  # noqa: E402

OUT = WORK / "single"
CACHE = WORK / "stack"
SLAB = 4096
METRICS = ("ev_hit@10", "ev_all@10", "ev_all@50", "recall_any@10")
WS = [round(0.1 * i, 1) for i in range(11)]


def sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()


def rounds(turns: list[dict]) -> list[str]:
    """``embed_corpus.rounds``'s chunk text for one session."""
    return ["\n".join(f"{t['role']}: {t['content']}" for t in turns[i: i + 2])[:1000] for i in range(0, len(turns), 2)]


def sample(data: list[dict], n: int, seed: int) -> list[dict]:
    """Proportional stratified sample, ordered so that any prefix stays close to proportional."""
    by: dict[str, list[dict]] = {}
    for q in data:
        if q.get("answer_session_ids") and not q["question_id"].endswith("_abs"):
            by.setdefault(q["question_type"], []).append(q)
    total = sum(map(len, by.values()))
    quota = {t: n * len(v) // total for t, v in by.items()}
    for t in sorted(by, key=lambda t: -(n * len(by[t]) / total - quota[t]))[: n - sum(quota.values())]:
        quota[t] += 1  # largest remainder
    rng = random.Random(seed)
    picked = []
    for t in sorted(by):
        for r, q in enumerate(rng.sample(sorted(by[t], key=lambda q: q["question_id"]), quota[t])):
            picked.append(((r + 0.5) / quota[t], t, q))
    return [q for _, _, q in sorted(picked, key=lambda x: (x[0], x[1]))]


def prep(args) -> int:
    t0 = time.perf_counter()
    data = json.loads(Path(args.data).read_text())
    answerable = sum(bool(q.get("answer_session_ids")) and not q["question_id"].endswith("_abs") for q in data)
    cached = {sha(json.loads(line)["text"]): i
              for i, line in enumerate((CACHE / "corpus.jsonl").read_text().splitlines())}
    texts: dict[str, str] = {}  # hash -> text, in order of first use
    qrows, new, cut = [], 0, None
    for q in sample(data, args.n, args.seed):
        gold = set(q["answer_session_ids"])
        assert gold <= set(q["haystack_session_ids"]), q["question_id"]
        sids, hashes, ev = [], [], []
        mine: dict[str, str] = {}
        for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            ans = {i // 2 for i, t in enumerate(sess) if t.get("has_answer")} if sid in gold else set()
            for r, text in enumerate(rounds(sess)):
                if r in ans:
                    ev.append(len(sids))
                h = sha(text)
                sids.append(sid)
                hashes.append(h)
                if h not in texts:
                    mine[h] = text
        assert ev, f"no evidence round: {q['question_id']}"
        add = sum(h not in cached for h in mine)
        if new + add > args.max_new:
            cut = len(qrows)
            break
        new += add
        texts.update(mine)
        qrows.append({"qid": q["question_id"], "type": q["question_type"], "q": q["question"], "gold": sorted(gold),
                      "sessions": len(q["haystack_session_ids"]), "sids": sids, "hashes": hashes, "evidence": ev})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "questions.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in qrows)
    with (OUT / "chunks.jsonl").open("w") as fh:
        fh.writelines(json.dumps({"h": h, "text": t, "cache": cached.get(h)}) + "\n" for h, t in texts.items())
    rows = sum(len(r["hashes"]) for r in qrows)
    types: dict[str, int] = {}
    for r in qrows:
        types[r["type"]] = types.get(r["type"], 0) + 1
    print(table([{"fact": k, "value": v} for k, v in (
        ("M questions / answerable", f"{len(data)} / {answerable}"),
        ("sampled questions (cut at)", f"{len(qrows)} ({'none' if cut is None else cut})"),
        ("per type", ", ".join(f"{t} {c}" for t, c in sorted(types.items()))),
        ("sessions per haystack (median, min-max)",
         f"{int(np.median([r['sessions'] for r in qrows]))}, "
         f"{min(r['sessions'] for r in qrows)}-{max(r['sessions'] for r in qrows)}"),
        ("chunks per haystack (median, min-max)",
         f"{int(np.median([len(r['hashes']) for r in qrows]))}, "
         f"{min(len(r['hashes']) for r in qrows)}-{max(len(r['hashes']) for r in qrows)}"),
        ("evidence chunks per question (median)", int(np.median([len(r["evidence"]) for r in qrows]))),
        ("haystack rows, all questions", f"{rows:,}"),
        ("unique chunk texts", f"{len(texts):,}"),
        ("reused from cache", f"{len(texts) - new:,}"),
        ("NEW to embed", f"{new:,}"),
        (f"ETA at {args.rate:g} chunks/s", f"{new / args.rate / 60:.0f} min"),
        ("prep time", f"{time.perf_counter() - t0:.0f} s"))]))
    return 0


def embed(args) -> int:
    from alaya.index.embedder import Chunk, embed_chunks, embed_query

    def vecs(texts: list[str]) -> np.ndarray:
        return np.stack(embed_chunks([Chunk(path="x.md", title="", tags=[], directory="", modified_date="",
                                            chunk_index=0, text=t) for t in texts]))

    chunks = [json.loads(line) for line in (OUT / "chunks.jsonl").read_text().splitlines()]
    base = np.load(CACHE / "vecs" / "base.npy", mmap_mode="r")
    old = [c for c in chunks if c["cache"] is not None][:: max(1, sum(c["cache"] is not None for c in chunks) // 64)][:64]
    cos = (vecs([c["text"] for c in old]) * base[[c["cache"] for c in old]]).sum(1)
    print(f"parity: {len(old)} cached chunks re-embedded, min cos {cos.min():.5f}", flush=True)
    assert cos.min() >= 0.999, "today's embedder differs from the cached vectors"
    todo = [c["text"] for c in chunks if c["cache"] is None]
    (OUT / "vecs").mkdir(exist_ok=True)
    qs = [json.loads(line)["q"] for line in (OUT / "questions.jsonl").read_text().splitlines()]
    np.save(OUT / "vecs" / "q.npy", np.stack([embed_query(q) for q in qs]))
    t0, done = time.perf_counter(), 0
    for s, lo in enumerate(range(0, len(todo), SLAB)):
        path = OUT / "vecs" / f"new_{s:04d}.npy"
        if path.exists():
            continue
        part = todo[lo: lo + SLAB]
        np.save(path.with_suffix(".tmp.npy"), vecs(part))
        path.with_suffix(".tmp.npy").rename(path)
        done += len(part)
        rate = done / (time.perf_counter() - t0)
        print(f"{lo + len(part)}/{len(todo)} {rate:.1f} chunks/s, ETA {(len(todo) - lo - len(part)) / rate / 60:.0f} min",
              flush=True)
    print(f"embedded {done} new chunks in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


def ci(a: np.ndarray, b: np.ndarray) -> str:
    d = a - b
    return f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}"


def score(args) -> int:
    from tests.eval.design.stack.audit_fusion import bm25_matrix, full, lin_top, rrf, top, z
    from tests.eval.design.stack.score import gold, mm

    qrows = [json.loads(line) for line in (OUT / "questions.jsonl").read_text().splitlines()]
    chunks = [json.loads(line) for line in (OUT / "chunks.jsonl").read_text().splitlines()]
    text = {c["h"]: c["text"] for c in chunks}
    base = np.load(CACHE / "vecs" / "base.npy", mmap_mode="r")
    new = np.concatenate([np.load(p) for p in sorted((OUT / "vecs").glob("new_*.npy")) if ".tmp" not in p.name])
    assert len(new) == sum(c["cache"] is None for c in chunks), "embed phase is not finished"
    row, k = {}, 0
    for c in chunks:
        row[c["h"]] = ("base", c["cache"]) if c["cache"] is not None else ("new", (k := k + 1) - 1)
    src = {"base": base, "new": new}
    qv = np.load(OUT / "vecs" / "q.npy")
    variants = {"BM25 (bm25s)": lambda d, b: top(b), "dense": lambda d, b: top(d),
                **{f"min-max w={w}": partial(lin_top, w=w) for w in WS},
                **{f"z-score w={w}": partial(full, w=w, norm=z) for w in WS},
                "RRF k=60": rrf}
    res = {v: {m: [] for m in METRICS} for v in variants}
    t0 = time.perf_counter()
    for i, r in enumerate(qrows):
        cv = np.stack([src[row[h][0]][row[h][1]] for h in r["hashes"]])
        d = (cv @ qv[i]).astype(np.float32)
        b = bm25_matrix([text[h] for h in r["hashes"]], [r["q"]])[0]
        lab = {"evidence": r["evidence"], "gold": r["gold"]}
        for v, f in variants.items():
            g = gold(f(d, b)[None, :50], [lab], r["sids"])
            for m in METRICS:
                res[v][m].append(g[m][0])
    res = {v: {m: np.array(x) for m, x in g.items()} for v, g in res.items()}
    n = len(qrows)
    assert all((res["min-max w=0.0"][m] == res["BM25 (bm25s)"][m]).all() for m in ("ev_hit@10", "recall_any@10"))
    assert all((res["min-max w=1.0"][m] == res["dense"][m]).all() for m in ("ev_hit@10", "recall_any@10"))
    assert mm(np.array([1.0, 3.0])).tolist() == [0.0, 1.0]
    out: list[str] = []

    def show(title: str, rows: list[dict]) -> None:
        out.append(f"\n### {title}\n\n{table(rows)}")
        print(out[-1], flush=True)

    dense, bm = res["dense"], res["BM25 (bm25s)"]
    show(f"1. Each question against its own M haystack ({n} questions, scored in {time.perf_counter() - t0:.0f} s)",
         [{"variant": v, **{m: float(g[m].mean()) for m in METRICS},
           "ev_hit@10 vs dense": ci(g["ev_hit@10"], dense["ev_hit@10"]),
           "ev_hit@10 vs BM25": ci(g["ev_hit@10"], bm["ev_hit@10"]),
           "ev_all@10 vs dense": ci(g["ev_all@10"], dense["ev_all@10"]),
           "ev_all@10 vs BM25": ci(g["ev_all@10"], bm["ev_all@10"])} for v, g in res.items()])

    # weight: pick on one half (interleaved over the stratified order), score on the other, both ways
    rows = []
    for fam in ("min-max", "z-score"):
        held, picks = {m: np.empty(n) for m in METRICS}, []
        for fold in (0, 1):
            tr, te = np.arange(n) % 2 != fold, np.arange(n) % 2 == fold
            w = max(WS, key=lambda w: res[f"{fam} w={w}"]["ev_hit@10"][tr].mean())
            picks.append(w)
            for m in METRICS:
                held[m][te] = res[f"{fam} w={w}"][m][te]
        rows.append({"family": fam, "w picked (half A, half B)": f"{picks[0]}, {picks[1]}",
                     **{f"held-out {m}": float(held[m].mean()) for m in METRICS},
                     "ev_hit@10 vs dense": ci(held["ev_hit@10"], dense["ev_hit@10"]),
                     "ev_hit@10 vs BM25": ci(held["ev_hit@10"], bm["ev_hit@10"]),
                     "ev_hit@10 vs min-max w=0.7": ci(held["ev_hit@10"], res["min-max w=0.7"]["ev_hit@10"])})
    show("2. Weight picked on one half, reported on the other (ev_hit@10 picks)", rows)

    rng = np.random.default_rng(0)
    rows = []
    for fam in ("min-max", "z-score"):
        for m in ("ev_hit@10", "ev_all@10"):
            mat = np.stack([res[f"{fam} w={w}"][m] for w in WS])  # weights x questions
            best = int(np.argmax(mat.mean(1)))
            boot = [WS[int(np.argmax(mat[:, s].mean(1)))] for s in rng.integers(0, n, (2000, n))]
            rows.append({"family": fam, "metric": m, "best w (in-sample)": WS[best], "score": float(mat[best].mean()),
                         "bootstrap 95% of best w": f"{np.percentile(boot, 2.5):.1f}-{np.percentile(boot, 97.5):.1f}",
                         "best - w=0.7": ci(mat[best], mat[WS.index(0.7)]),
                         "w within 1.96 SE of best": ", ".join(
                             str(WS[j]) for j in range(len(WS))
                             if (lambda d: d.mean() <= 1.96 * d.std(ddof=1) / np.sqrt(n))(mat[best] - mat[j]))})
    show("3. Best weight and its interval (2,000 question bootstraps, seed 0)", rows)

    types = np.array([r["type"] for r in qrows])
    rows = []
    for t in [*sorted(set(types)), "all"]:
        sel = np.ones(n, bool) if t == "all" else types == t
        rows.append({"type": t, "n": int(sel.sum()),
                     **{v: float(res[v]["ev_hit@10"][sel].mean())
                        for v in ("BM25 (bm25s)", "dense", "min-max w=0.5", "min-max w=0.7", "z-score w=0.5", "RRF k=60")},
                     "dense misses": int((1 - dense["ev_hit@10"][sel]).sum()),
                     "dense ev_all@10": float(dense["ev_all@10"][sel].mean()),
                     "dense - BM25": ci(dense["ev_hit@10"][sel], bm["ev_hit@10"][sel]) if sel.sum() > 1 else ""})
    show("4. ev_hit@10 by question type", rows)
    (OUT / "single_user.md").write_text("\n".join(out) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prep", "embed", "score"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=200_000)
    ap.add_argument("--rate", type=float, default=20.0, help="chunks/s, for the ETA only")
    args = ap.parse_args(argv)
    return {"prep": prep, "embed": embed, "score": score}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
