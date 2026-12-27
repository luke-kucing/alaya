"""Per-stage cost of the search pipeline on one machine, for the #389 per-query budget (not a CI eval).

Measures cost only (quality is #390 / #391): query embedding, learned-sparse query and document encoding and
postings search, BM25 (FTS5 and tantivy, from the stores ``bench_store.py ingest`` built), the int8 dense scan,
fusion, and cross-encoder / late-interaction rerank of the top-50. ONNX models run through fastembed with its
default thread settings (all cores), as the server would. Texts are LongMemEval-S rounds (<= 1,000 chars).

    python -m tests.eval.design.bench_pipeline --notes 50000
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from tests.eval.design.common import WORK, append_jsonl, lat_ms, table

SPARSE = ["Qdrant/bm25", "Qdrant/minicoil-v1", "Qdrant/bm42-all-minilm-l6-v2-attentions", "prithivida/Splade_PP_en_v1",
          "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte"]
CROSS = ["jinaai/jina-reranker-v1-tiny-en", "jinaai/jina-reranker-v1-turbo-en", "Xenova/ms-marco-MiniLM-L-6-v2",
         "BAAI/bge-reranker-v2-m3-int8"]
STOP = set("a an and are as at be but by can did do does for from had has have how i if in into is it its me my "
           "of on or our she so than that the their them then there they this to was we were what when where which "
           "who why will with would you your about after before".split())
LATE = ["mixedbread-ai/mxbai-edge-colbert-v0-17m", "answerdotai/answerai-colbert-small-v1", "lightonai/LateOn"]


def emit(rows: list[dict], stage: str, model: str, p50: float, p95: float, **kw) -> None:
    row = {"stage": stage, "model": model, "p50_ms": p50, "p95_ms": p95, **kw}
    rows.append(row)
    append_jsonl(WORK / "pipeline.jsonl", row)
    print(table([row]).splitlines()[-1], flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", type=int, default=50000, help="which bench_store stores to read BM25 from")
    ap.add_argument("--nq", type=int, default=30)
    ap.add_argument("--chunks", type=int, default=250_000, help="postings index size for sparse search")
    args = ap.parse_args(argv)
    texts = [json.loads(line)["text"] for line in (WORK / "corpus.jsonl").read_text().splitlines()]
    queries = [json.loads(line)["q"] for line in (WORK / "queries.jsonl").read_text().splitlines()][: args.nq]
    rng = random.Random(0)
    docs50 = [rng.sample(texts, 50) for _ in queries]
    rows: list[dict] = []

    from alaya.index import embedder
    embedder.embed_query("warm up")

    def embed(i):
        embedder.clear_query_cache()
        embedder.embed_query(queries[i % len(queries)])
    emit(rows, "dense query embedding", "embeddinggemma-300m (ONNX)", *lat_ms(embed, args.nq))
    model, cfg = embedder.get_model()
    batch = [f"title: none | text: {t}" for t in texts[:64]]
    t = time.perf_counter()
    list(model.embed(batch, batch_size=16))
    emit(rows, "dense document embedding (write path)", "embeddinggemma-300m", float("nan"), float("nan"),
         per_chunk_ms=(time.perf_counter() - t) / 64 * 1e3)

    # BM25 over the stores bench_store built
    from tests.eval.design.bench_store import CustomStore, SqliteStore, fts_query
    for name, cls in (("sqlite", SqliteStore), ("custom", CustomStore)):
        path = WORK / "stores" / f"{name}-{args.notes}"
        if not path.exists():
            continue
        st = cls(path)
        if name == "sqlite":
            c = st.conn()

            def bm(i, c=c):
                toks = fts_query(queries[i % len(queries)])
                c.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 50",
                          (" OR ".join(f'"{x}"' for x in toks),)).fetchall()
            emit(rows, f"BM25 top-50 ({args.notes} notes)", "SQLite FTS5", *lat_ms(bm, args.nq))

            def bm_stop(i, c=c):  # same, minus stopwords: FTS5 scores every row a term matches (no top-k pruning)
                toks = [x for x in fts_query(queries[i % len(queries)]) if x not in STOP]
                if toks:
                    c.execute("SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 50",
                              (" OR ".join(f'"{x}"' for x in toks),)).fetchall()
            emit(rows, f"BM25 top-50 ({args.notes} notes), stopwords removed", "SQLite FTS5", *lat_ms(bm_stop, args.nq))
        else:
            def bm(i, st=st):
                s = st.tindex.searcher()
                s.search(st.tindex.parse_query(" ".join(fts_query(queries[i % len(queries)])), ["text"]), 50)
            emit(rows, f"BM25 top-50 ({args.notes} notes)", "tantivy", *lat_ms(bm, args.nq))
            qv = np.load(WORK / "query_vecs.npy")
            from tests.eval.design.bench_store import to_i8
            emit(rows, f"dense int8 scan top-50 ({st.cache.n:,} chunks, 1 thread)", "simsimd",
                 *lat_ms(lambda i, st=st, qv=qv: st.cache.top(to_i8(qv[i]), 50), args.nq))
        st.close()

    # learned sparse
    from fastembed import SparseTextEmbedding
    for name in SPARSE:
        try:
            m = SparseTextEmbedding(name)
        except Exception as e:  # noqa: BLE001
            emit(rows, "sparse", name, float("nan"), float("nan"), note=f"unavailable: {e!r}"[:80])
            continue
        list(m.query_embed(["warm"]))
        p50, p95 = lat_ms(lambda i, m=m: list(m.query_embed([queries[i % len(queries)]])), args.nq)
        t = time.perf_counter()
        dv = list(m.embed(texts[:256], batch_size=16))
        doc_ms = (time.perf_counter() - t) / 256 * 1e3
        nnz = float(np.mean([len(d.indices) for d in dv]))
        qnnz = float(np.mean([len(next(iter(m.query_embed([q]))).indices) for q in queries]))
        emit(rows, "sparse query encode", name, p50, p95, doc_ms_per_chunk=doc_ms, doc_nnz=nnz, query_nnz=qnnz)
        # postings search: the 256 encoded docs replicated to --chunks rows (term statistics kept)
        reps = args.chunks // len(dv)
        post: dict[int, list] = {}
        for j, d in enumerate(dv):
            for t_, w in zip(d.indices.tolist(), d.values.tolist()):
                post.setdefault(t_, []).append((j, w))
        arr = {t_: (np.array([j for j, _ in v]), np.array([w for _, w in v], dtype=np.float32)) for t_, v in post.items()}
        qvs = [next(iter(m.query_embed([q]))) for q in queries]

        def search(i, arr=arr, qvs=qvs, reps=reps, dv=dv):
            n = len(dv)
            qd = qvs[i % len(qvs)]
            acc = np.zeros(n * reps, dtype=np.float32)
            for t_, w in zip(qd.indices.tolist(), qd.values.tolist()):
                if t_ in arr:
                    ids, ws = arr[t_]
                    full = (ids[None, :] + n * np.arange(reps)[:, None]).ravel()
                    acc[full] += w * np.tile(ws, reps)
            np.argpartition(-acc, 50)[:50]
        emit(rows, f"sparse postings search top-50 ({reps * len(dv):,} chunks, numpy)", name, *lat_ms(search, 10))

    # fusion
    a = [f"p{i}" for i in range(50)]
    b = [f"p{i}" for i in range(25, 75)]

    def fuse(_):
        s: dict[str, float] = {}
        for lst in (a, b):
            for r, p in enumerate(lst):
                s[p] = s.get(p, 0.0) + 1 / (61 + r)
        sorted(s, key=s.get, reverse=True)[:10]
    emit(rows, "fusion RRF (2 x 50)", "python", *lat_ms(fuse, 200))

    # rerank top-50
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    for name in CROSS:
        try:
            m = TextCrossEncoder(name)
        except Exception as e:  # noqa: BLE001
            emit(rows, "cross-encoder rerank top-50", name, float("nan"), float("nan"), note=f"unavailable: {e!r}"[:80])
            continue
        list(m.rerank("warm", docs50[0][:4]))
        emit(rows, "cross-encoder rerank top-50", name,
             *lat_ms(lambda i, m=m: list(m.rerank(queries[i % len(queries)], docs50[i % len(docs50)])), 10))

    from fastembed import LateInteractionTextEmbedding

    from alaya.index.reranker import maxsim_score
    for name in LATE:
        try:
            m = LateInteractionTextEmbedding(name)
        except Exception as e:  # noqa: BLE001
            emit(rows, "late-interaction rerank top-50", name, float("nan"), float("nan"), note=f"unavailable: {e!r}"[:80])
            continue
        list(m.query_embed(["warm"]))
        emit(rows, "late-interaction rerank top-50, docs encoded at query time", name,
             *lat_ms(lambda i, m=m: [next(iter(m.query_embed([queries[i % len(queries)]])))]
                     + list(m.embed(docs50[i % len(docs50)], batch_size=16)), 5))
        cached = [list(m.embed(d, batch_size=16)) for d in docs50[:5]]
        tok = float(np.mean([c.shape[0] for c in cached[0]]))

        def li(i, m=m, cached=cached):
            qe = next(iter(m.query_embed([queries[i % len(queries)]])))
            [maxsim_score(qe, d) for d in cached[i % len(cached)]]
        emit(rows, "late-interaction rerank top-50, doc vectors cached", name, *lat_ms(li, 20),
             doc_tokens=tok, cache_kb_per_chunk_f16=tok * cached[0][0].shape[1] * 2 / 1024)

    print(table(rows))
    Path(WORK / "pipeline.md").write_text(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
