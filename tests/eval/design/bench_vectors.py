"""Vector index comparison at one (N, dim) for the #389 design doc (not a CI eval).

Base vectors: the real LongMemEval-S chunk embeddings from ``embed_corpus.py`` (embeddinggemma-300m), grown to
N with ``common.synthetic`` when N exceeds the real corpus. 256-d is Matryoshka truncation of the same items.
Queries: real LongMemEval questions (``--nq``, default 200). Ground truth: exact f32 top-10 at this dim, plus
exact f32 top-10 at 768-d (``rec10_768``), so 256-d rows show what truncation itself costs.

Latency is one query at a time on ONE thread (VECLIB/OMP pinned) unless the method name says ``tN``.
Every library is native (Accelerate BLAS, simsimd NEON kernels, faiss, usearch, hnswlib, lance); Python adds
roughly 5-50 us per call. Rows go to ``$WORK/vectors.jsonl``; a markdown table is printed.

    python -m tests.eval.design.bench_vectors --n 500000 --dim 768 --methods flat,quant,usearch,faiss,lance
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gc
import shutil
import time

import numpy as np

from tests.eval.design.common import (
    WORK, append_jsonl, exact_topk, lat_ms, load_real, machine, normalize, recall_at, rss_mb, synthetic, table,
    truncate,
)

K = 10
NCPU = os.cpu_count() or 8


def topk(scores: np.ndarray, k: int) -> np.ndarray:
    if len(scores) <= k:
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k)[:k]
    return idx[np.argsort(-scores[idx])]


def quant_i8(x: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(x * scale), -127, 127).astype(np.int8)


class Run:
    def __init__(self, n: int, dim: int, nq: int, base: int = 0):
        real, qreal = load_real()
        real = real[:base] if base else real  # --base: grow from fewer real rows (calibrates the synthetic data)
        t = time.perf_counter()
        x768 = synthetic(real, n)
        self.gen_s = time.perf_counter() - t
        self.real_n = min(n, len(real))
        self.q768 = qreal[:nq]
        self.x = truncate(x768, dim) if dim < 768 else x768
        self.q = truncate(self.q768, dim)
        self.gt = exact_topk(self.x, self.q, K)
        self.gt768 = self.gt if dim == 768 else exact_topk(x768, self.q768, K)
        self.x768 = x768 if dim < 768 else None  # for 256-d candidates rescored at 768-d
        gc.collect()
        self.n, self.dim, self.nq = n, dim, nq
        self.rows: list[dict] = []

    def emit(self, method: str, found: np.ndarray, p50: float, p95: float, **kw) -> None:
        row = {"n": self.n, "dim": self.dim, "real": self.real_n, "method": method, "p50_ms": p50, "p95_ms": p95,
               "rec10": recall_at(found, self.gt), "rec10_768": recall_at(found, self.gt768), **kw}
        self.rows.append(row)
        append_jsonl(WORK / "vectors.jsonl", row)
        print(table([row]).splitlines()[-1], flush=True)

    def search_all(self, fn) -> tuple[np.ndarray, float, float]:
        found = np.zeros((self.nq, K), dtype=np.int64)

        def one(i):
            r = np.asarray(fn(self.q[i % self.nq], i % self.nq))[:K]
            found[i % self.nq, : len(r)] = r
        p50, p95 = lat_ms(one, self.nq)
        return found, p50, p95


def bench_flat(r: Run) -> None:
    x, mb = r.x, r.x.nbytes / 1e6
    found, p50, p95 = r.search_all(lambda q, i: topk(x @ q, K))
    r.emit("exact f32 (Accelerate sgemv)", found, p50, p95, ram_mb=mb, build_s=0.0, insert_us=0.1, delete_us=0.1)


def bench_quant(r: Run) -> None:
    import faiss
    import simsimd
    faiss.omp_set_num_threads(1)
    x = r.x
    scale = 127.0 / float(np.quantile(np.abs(x[: min(len(x), 100000)]), 0.9999))
    t = time.perf_counter()
    xi = quant_i8(x, scale)
    q_i8 = quant_i8(r.q, scale)
    xb = np.packbits(x > 0, axis=1)
    qb = np.packbits(r.q > 0, axis=1)
    quant_s = time.perf_counter() - t

    def i8_scores(qi):
        return np.asarray(simsimd.cdist(q_i8[qi : qi + 1], xi, metric="dot", threads=1))[0]

    found, p50, p95 = r.search_all(lambda q, i: topk(i8_scores(i), K))
    r.emit("exact int8 (simsimd NEON)", found, p50, p95, ram_mb=xi.nbytes / 1e6, build_s=quant_s)

    for cand in (50, 100):
        def i8_rescore(q, i, cand=cand):
            c = topk(i8_scores(i), cand)
            return c[topk(x[c] @ q, K)]
        found, p50, p95 = r.search_all(i8_rescore)
        r.emit(f"int8 scan -> f32 rescore top-{cand}", found, p50, p95, ram_mb=xi.nbytes / 1e6,
               note="f32 rows read from RAM or mmap")

    if r.x768 is not None:  # Matryoshka: 256-d int8 candidates, rescored with the full 768-d vectors
        for cand in (100, 200, 400):
            def m_rescore(q, i, cand=cand):
                c = topk(i8_scores(i), cand)
                return c[topk(r.x768[c] @ r.q768[i], K)]
            found, p50, p95 = r.search_all(m_rescore)
            r.emit(f"int8-256 scan -> f32-768 rescore top-{cand}", found, p50, p95, ram_mb=xi.nbytes / 1e6,
                   note="compare rec10_768")

    # sharded scan: 8 threads each scan 1/8 of the arena and keep a local top-10 (simsimd releases the GIL)
    from concurrent.futures import ThreadPoolExecutor
    t8 = min(8, NCPU)
    pool = ThreadPoolExecutor(t8)
    bounds = np.linspace(0, len(xi), t8 + 1).astype(int)

    def shard(args):
        qi, lo, hi = args
        s = np.asarray(simsimd.cdist(q_i8[qi : qi + 1], xi[lo:hi], metric="dot", threads=1))[0]
        idx = topk(s, K)
        return idx + lo, s[idx]

    def sharded(q, i):
        parts = list(pool.map(shard, [(i, bounds[j], bounds[j + 1]) for j in range(t8)]))
        ids = np.concatenate([p[0] for p in parts])
        return ids[topk(np.concatenate([p[1] for p in parts]), K)]
    found, p50, p95 = r.search_all(sharded)
    r.emit(f"exact int8, {t8} threads (sharded scan)", found, p50, p95, ram_mb=xi.nbytes / 1e6)
    pool.shutdown()

    bi = faiss.IndexBinaryFlat(x.shape[1])
    bi.add(xb)
    for cand, tier in ((200, "f32"), (200, "int8"), (400, "f32"), (1000, "f32")):
        def bin_rescore(q, i, cand=cand, tier=tier):
            _, c = bi.search(qb[i : i + 1], cand)
            c = c[0][c[0] >= 0]
            s = x[c] @ q if tier == "f32" else xi[c].astype(np.int32) @ q_i8[i].astype(np.int32)
            return c[topk(s, K)]
        found, p50, p95 = r.search_all(bin_rescore)
        r.emit(f"binary Hamming (faiss) -> {tier} rescore top-{cand}", found, p50, p95, ram_mb=xb.nbytes / 1e6)

    for cand in (1000, 2000):  # two-stage: int8 narrows the binary candidates, f32 reads only 50 rows
        def bin_i8_f32(q, i, cand=cand):
            _, c = bi.search(qb[i : i + 1], cand)
            c = c[0][c[0] >= 0]
            c = c[topk(xi[c].astype(np.int32) @ q_i8[i].astype(np.int32), 50)]
            return c[topk(x[c] @ q, K)]
        found, p50, p95 = r.search_all(bin_i8_f32)
        r.emit(f"binary top-{cand} -> int8 top-50 -> f32 top-10", found, p50, p95, ram_mb=xb.nbytes / 1e6,
               note="int8 and f32 rows read from warm tier")

    for cls in ("IndexRaBitQ", "IndexRaBitQFastScan"):  # 1-bit codes with an unbiased distance estimator
        base = getattr(faiss, cls)(x.shape[1], faiss.METRIC_INNER_PRODUCT)
        ref = faiss.IndexRefineFlat(base)
        t = time.perf_counter()
        ref.train(x[: min(len(x), 200_000)])
        ref.add(x)
        build = time.perf_counter() - t
        found, p50, p95 = r.search_all(lambda q, i, base=base: base.search(q[None], K)[1][0])
        r.emit(f"RaBitQ exhaustive (faiss {cls})", found, p50, p95, build_s=build,
               ram_mb=len(faiss.serialize_index(base)) / 1e6)
        ref.k_factor = 20
        found, p50, p95 = r.search_all(lambda q, i, ref=ref: ref.search(q[None], K)[1][0])
        r.emit(f"RaBitQ exhaustive (faiss {cls}) -> f32 refine top-200", found, p50, p95, build_s=build,
               ram_mb=len(faiss.serialize_index(base)) / 1e6)
    gc.collect()


def _churn_keys(n: int, frac: float = 0.1, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).choice(n, int(n * frac), replace=False)


def bench_usearch(r: Run) -> None:
    from usearch.index import Index
    for dtype in ("f32", "i8"):
        rss0 = rss_mb()
        idx = Index(ndim=r.dim, metric="ip", dtype=dtype, connectivity=16, expansion_add=128)
        t = time.perf_counter()
        idx.add(np.arange(r.n), r.x, threads=NCPU)
        build = time.perf_counter() - t
        mem = idx.memory_usage / 1e6
        for ef in (64, 128):
            idx.expansion_search = ef
            found, p50, p95 = r.search_all(lambda q, i, idx=idx: idx.search(q, K, threads=1).keys)
            r.emit(f"HNSW usearch {dtype} M=16 ef={ef}", found, p50, p95, ram_mb=mem, build_s=build,
                   rss_delta_mb=rss_mb() - rss0, **_ins_del_usearch(idx, r, ef == 128))
        if dtype == "i8":  # recall after 10% churn: remove, then re-add the same vectors under new keys
            keys = _churn_keys(r.n)
            t = time.perf_counter()
            idx.remove(keys)
            idx.add(keys + 10 * r.n, r.x[keys], threads=NCPU)
            churn = time.perf_counter() - t
            idx.expansion_search = 64
            found, p50, p95 = r.search_all(lambda q, i, idx=idx: idx.search(q, K, threads=1).keys % (10 * r.n))
            r.emit("HNSW usearch i8 ef=64, after 10% delete+reinsert", found, p50, p95, ram_mb=idx.memory_usage / 1e6,
                   build_s=churn, note="build_s = churn time")
        gc.collect()


def _ins_del_usearch(idx, r: Run, do: bool) -> dict:
    if not do:
        return {}
    rng = np.random.default_rng(5)
    new = normalize(r.x[rng.integers(0, r.n, 500)] + 0.01 * rng.standard_normal((500, r.dim)).astype(np.float32))
    t = time.perf_counter()
    for j, v in enumerate(new):
        idx.add(20 * r.n + j, v, threads=1)
    ins = (time.perf_counter() - t) / len(new) * 1e6
    t = time.perf_counter()
    for j in range(len(new)):
        idx.remove(20 * r.n + j)
    return {"insert_us": ins, "delete_us": (time.perf_counter() - t) / len(new) * 1e6}


def bench_hnswlib(r: Run) -> None:
    import hnswlib
    rss0 = rss_mb()
    idx = hnswlib.Index(space="ip", dim=r.dim)
    idx.init_index(max_elements=r.n + 1000, M=16, ef_construction=128)
    t = time.perf_counter()
    idx.add_items(r.x, np.arange(r.n), num_threads=NCPU)
    build = time.perf_counter() - t
    idx.set_num_threads(1)
    rss = rss_mb() - rss0
    for ef in (64, 128):
        idx.set_ef(ef)
        found, p50, p95 = r.search_all(lambda q, i: idx.knn_query(q, K)[0][0])
        extra = {}
        if ef == 128:
            new = r.x[:500]
            t = time.perf_counter()
            for j, v in enumerate(new):
                idx.add_items(v[None], [r.n + j])
            extra["insert_us"] = (time.perf_counter() - t) / 500 * 1e6
            t = time.perf_counter()
            for j in range(500):
                idx.mark_deleted(r.n + j)
            extra["delete_us"] = (time.perf_counter() - t) / 500 * 1e6
        r.emit(f"HNSW hnswlib f32 M=16 ef={ef}", found, p50, p95, ram_mb=rss, build_s=build, **extra)
    gc.collect()


def bench_faiss(r: Run) -> None:
    import faiss
    d = r.dim
    # HNSW
    faiss.omp_set_num_threads(NCPU)
    idx = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = 128
    t = time.perf_counter()
    idx.add(r.x)
    build = time.perf_counter() - t
    faiss.omp_set_num_threads(1)
    mem = len(faiss.serialize_index(idx)) / 1e6
    for ef in (64, 128):
        idx.hnsw.efSearch = ef
        found, p50, p95 = r.search_all(lambda q, i: idx.search(q[None], K)[1][0])
        extra = {}
        if ef == 128:
            t = time.perf_counter()
            for v in r.x[:200]:
                idx.add(v[None])
            extra = {"insert_us": (time.perf_counter() - t) / 200 * 1e6, "delete_us": "unsupported (rebuild)"}
        r.emit(f"HNSW faiss f32 M=32 ef={ef}", found, p50, p95, ram_mb=mem, build_s=build, **extra)
    if r.n >= 100_000:  # filtered search: one namespace holding 1% of the vectors
        _filtered(r, idx)
    gc.collect()
    # IVF-PQ (+ exact refine)
    nlist = int(4 * np.sqrt(r.n))
    m = d // 8
    faiss.omp_set_num_threads(NCPU)
    quant = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFPQ(quant, d, nlist, m, 8, faiss.METRIC_INNER_PRODUCT)
    t = time.perf_counter()
    ivf.train(r.x[np.random.default_rng(0).choice(r.n, min(r.n, max(40 * nlist, 100_000)), replace=False)])
    ivf.add(r.x)
    build = time.perf_counter() - t
    mem = len(faiss.serialize_index(ivf)) / 1e6
    faiss.omp_set_num_threads(1)
    for nprobe in (16, 64):
        ivf.nprobe = nprobe
        found, p50, p95 = r.search_all(lambda q, i: ivf.search(q[None], K)[1][0])
        r.emit(f"IVF-PQ faiss nlist={nlist} m={m} nprobe={nprobe}", found, p50, p95, ram_mb=mem, build_s=build)
    ref = faiss.IndexRefineFlat(ivf, faiss.swig_ptr(r.x))
    ref.k_factor = 10
    ivf.nprobe = 64
    found, p50, p95 = r.search_all(lambda q, i: ref.search(q[None], K)[1][0])
    t = time.perf_counter()
    for j in range(200):
        ivf.remove_ids(np.array([j], dtype=np.int64))
    dele = (time.perf_counter() - t) / 200 * 1e6
    t = time.perf_counter()
    ivf.add_with_ids(r.x[:200], np.arange(200)) if hasattr(ivf, "add_with_ids") else None
    ins = (time.perf_counter() - t) / 200 * 1e6
    r.emit("IVF-PQ faiss nprobe=64 + f32 refine x10", found, p50, p95, ram_mb=mem + r.x.nbytes / 1e6, build_s=build,
           insert_us=ins, delete_us=dele)
    gc.collect()


def _filtered(r: Run, hnsw) -> None:
    import faiss
    ns = np.sort(np.random.default_rng(11).choice(r.n, r.n // 100, replace=False))
    sub = r.x[ns]
    gt = np.stack([ns[topk(sub @ q, K)] for q in r.q])
    found, p50, p95 = r.search_all(lambda q, i: ns[topk(sub @ q, K)])
    row = {"n": r.n, "dim": r.dim, "p50_ms": p50, "p95_ms": p95, "rec10": recall_at(found, gt)}
    rows = [{**row, "method": "filtered 1%: exact f32 over the namespace's own arena"}]
    sel = faiss.IDSelectorBatch(ns.astype(np.int64))
    for ef in (128, 512):
        params = faiss.SearchParametersHNSW(sel=sel, efSearch=ef)
        found, p50, p95 = r.search_all(lambda q, i, params=params: hnsw.search(q[None], K, params=params)[1][0])
        rows.append({"n": r.n, "dim": r.dim, "method": f"filtered 1%: faiss HNSW + IDSelector ef={ef}",
                     "p50_ms": p50, "p95_ms": p95, "rec10": recall_at(found, gt)})
    for row in rows:
        r.rows.append(row)
        append_jsonl(WORK / "vectors.jsonl", row)
        print(table([row]).splitlines()[-1], flush=True)


def bench_lance(r: Run) -> None:
    import lancedb
    import pyarrow as pa
    path = WORK / f"lance-{r.n}-{r.dim}"
    shutil.rmtree(path, ignore_errors=True)
    db = lancedb.connect(path)
    t = time.perf_counter()
    batches = (pa.table({"id": np.arange(lo, min(r.n, lo + 200_000)),
                         "ns": np.where(np.arange(lo, min(r.n, lo + 200_000)) % 100 == 0, "a", "b"),
                         "vector": pa.FixedSizeListArray.from_arrays(r.x[lo:lo + 200_000].ravel(), r.dim)})
               for lo in range(0, r.n, 200_000))
    first = next(batches)
    tbl = db.create_table("v", first)
    for b in batches:
        tbl.add(b)
    load = time.perf_counter() - t

    def q(vec, **kw):
        s = tbl.search(vec).metric("dot").limit(K).select(["id"])
        if kw.get("nprobes"):
            s = s.nprobes(kw["nprobes"])
        if kw.get("refine"):
            s = s.refine_factor(kw["refine"])
        return s.to_arrow()["id"].to_numpy()

    if r.n <= 500_000:
        found, p50, p95 = r.search_all(lambda v, i: q(v))
        r.emit("LanceDB flat (no index, 1 fragment)", found, p50, p95, ram_mb=0.0, disk_mb=_mb(path), build_s=load)
    for kind, kw in (("IVF_PQ", {"num_sub_vectors": r.dim // 8}), ("IVF_HNSW_SQ", {})):
        t = time.perf_counter()
        tbl.create_index(metric="dot", vector_column_name="vector", index_type=kind,
                         num_partitions=int(np.sqrt(r.n)), replace=True, **kw)
        build = time.perf_counter() - t
        for probe, refine in ((20, None), (20, 10)):
            found, p50, p95 = r.search_all(lambda v, i, probe=probe, refine=refine: q(v, nprobes=probe, refine=refine))
            r.emit(f"LanceDB {kind} nprobes={probe}" + (f" refine={refine}" if refine else ""), found, p50, p95,
                   disk_mb=_mb(path), build_s=build)
    shutil.rmtree(path, ignore_errors=True)


def _mb(path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


METHODS = {"flat": bench_flat, "quant": bench_quant, "usearch": bench_usearch, "hnswlib": bench_hnswlib,
           "faiss": bench_faiss, "lance": bench_lance}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--dim", type=int, default=768, choices=[256, 768])
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--base", type=int, default=0, help="real rows to grow from (default: all)")
    ap.add_argument("--methods", default="flat,quant,usearch,hnswlib,faiss,lance")
    args = ap.parse_args(argv)
    t = time.perf_counter()
    r = Run(args.n, args.dim, args.nq, args.base)
    print(f"# n={args.n} dim={args.dim} real={r.real_n} gen+gt {time.perf_counter() - t:.0f}s ({machine()})",
          flush=True)
    for m in args.methods.split(","):
        METHODS[m](r)
        gc.collect()
    print(table(r.rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
