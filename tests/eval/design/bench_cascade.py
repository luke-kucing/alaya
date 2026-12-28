"""Cascade recall at the read path's real output size (#389 review, part 2).

#389 tuned the binary -> int8 -> f32 cascade for a top-10 output. The read path feeds the dense top-50 into
fusion, so this measures recall@10 and recall@50 for:
- symmetric binary (Hamming between sign codes) vs asymmetric binary (f32 query . sign(doc)) as stage 1;
- stage-1 pool P1 and int8 pool P2 sizes;
- faiss HNSW at k=50, swept over efSearch, for the ANN comparison;
- merging two namespaces by raw score vs RRF.

Recall only: latency is in #389's tables, and this run shares the CPU with other work.

    uv run --no-sync --with faiss-cpu python -m tests.eval.design.bench_cascade --n 50000 [--hnsw]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from tests.eval.design.common import WORK, append_jsonl, exact_topk, load_real, recall_at, synthetic, table

OUT = WORK / "cascade.jsonl"


def topk_rows(s: np.ndarray, k: int) -> np.ndarray:
    """Row-wise top-k column ids of a score matrix, best first."""
    idx = np.argpartition(-s, k, axis=1)[:, :k]
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(s, idx, 1), axis=1), 1)


def stage1(x_sign: np.ndarray, xb: np.ndarray, q: np.ndarray, p1: int, asym: bool) -> np.ndarray:
    """Stage-1 candidate ids (nq x p1). Symmetric: Hamming on packed sign codes. Asymmetric: q . sign(x)."""
    if not asym:
        import faiss
        index = faiss.IndexBinaryFlat(xb.shape[1] * 8)
        index.add(xb)
        return index.search(np.packbits(q > 0, axis=1), p1)[1]
    best_s = np.full((len(q), p1), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(q), p1), dtype=np.int64)
    for lo in range(0, len(x_sign), 250_000):
        s = q @ x_sign[lo : lo + 250_000].T.astype(np.float32)
        s = np.concatenate([best_s, s], 1)
        i = np.concatenate([best_i, np.arange(lo, lo + s.shape[1] - p1)[None].repeat(len(q), 0)], 1)
        keep = np.argpartition(-s, p1, axis=1)[:, :p1]
        best_s, best_i = np.take_along_axis(s, keep, 1), np.take_along_axis(i, keep, 1)
    return np.take_along_axis(best_i, np.argsort(-best_s, axis=1), 1)


def rescore(c1: np.ndarray, x: np.ndarray, xi: np.ndarray, q: np.ndarray, qi: np.ndarray, p2: int, k: int):
    """int8 keeps p2 of the stage-1 candidates, then f32 picks the top k."""
    out = np.zeros((len(q), k), dtype=np.int64)
    for j in range(len(q)):
        c = c1[j][c1[j] >= 0]
        c = c[np.argsort(-(xi[c].astype(np.int32) @ qi[j].astype(np.int32)), kind="stable")[:p2]]
        out[j] = c[np.argsort(-(x[c] @ q[j]))[:k]]
    return out


def emit(row: dict) -> None:
    append_jsonl(OUT, row)
    print(table([row]).splitlines()[-1], flush=True)


def run_cascade(n: int, x: np.ndarray, q: np.ndarray, gt: np.ndarray) -> None:
    scale = 127.0 / float(np.quantile(np.abs(x[:100_000]), 0.9999))
    xi = np.clip(np.rint(x * scale), -127, 127).astype(np.int8)
    qi = np.clip(np.rint(q * scale), -127, 127).astype(np.int8)
    x_sign = np.where(x > 0, 1, -1).astype(np.int8)
    xb = np.packbits(x > 0, axis=1)
    for asym in (False, True):
        for p1 in (500, 1000, 2000, 4000):
            c1 = stage1(x_sign, xb, q, p1, asym)
            # share of the true top-50 anywhere in the stage-1 pool (the ceiling for the final rec50)
            s1 = {"stage1_rec50": float(np.mean([len(set(g[:50]) & set(c)) / 50 for g, c in zip(gt, c1)]))}
            for p2 in (50, 100, 200, 400):
                if p2 >= p1:
                    continue
                found = rescore(c1, x, xi, q, qi, p2, 50)
                emit({"n": n, "method": f"{'asym' if asym else 'sym'} binary {p1} -> int8 {p2} -> f32",
                      "rec10": recall_at(found, gt, 10), "rec50": recall_at(found, gt, 50), **s1})


def run_hnsw(n: int, x: np.ndarray, q: np.ndarray, gt: np.ndarray) -> None:
    import faiss
    index = faiss.IndexHNSWFlat(x.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    t = time.perf_counter()
    index.add(x)
    build = time.perf_counter() - t
    for ef in (64, 128, 256, 512, 1024):
        index.hnsw.efSearch = ef
        found = index.search(q, 50)[1]
        emit({"n": n, "method": f"faiss HNSW M=32 ef={ef}", "rec10": recall_at(found, gt, 10),
              "rec50": recall_at(found, gt, 50), "build_s": build})


def run_merge(n: int, x: np.ndarray, q: np.ndarray, gt: np.ndarray, rrf_k: int = 60) -> None:
    """Two namespaces (80/20, random), each searched exactly; merge by raw score vs RRF against global top-50."""
    ns = np.random.default_rng(0).random(len(x)) < 0.2
    parts = [np.flatnonzero(~ns), np.flatnonzero(ns)]
    per = [(ids[topk_rows(q @ x[ids].T, 50)], np.sort(q @ x[ids].T, axis=1)[:, ::-1][:, :50]) for ids in parts]
    ids = np.concatenate([p[0] for p in per], 1)
    raw = np.take_along_axis(ids, topk_rows(np.concatenate([p[1] for p in per], 1), 50), 1)
    rrf_s = np.concatenate([1.0 / (rrf_k + 1 + np.arange(50))[None].repeat(len(q), 0)] * 2, 1)
    rrf = np.take_along_axis(ids, topk_rows(rrf_s + 1e-9 * np.concatenate([p[1] for p in per], 1), 50), 1)
    for name, found in (("merge by raw score", raw), ("merge by RRF", rrf)):
        emit({"n": n, "method": f"2 namespaces, {name}", "rec10": recall_at(found, gt, 10),
              "rec50": recall_at(found, gt, 50)})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--hnsw", action="store_true")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    real, q = load_real()
    x = synthetic(real, a.n)
    gt = exact_topk(x, q, 50)
    run_cascade(a.n, x, q, gt)
    if a.hnsw:
        run_hnsw(a.n, x, q, gt)
    if a.merge:
        run_merge(a.n, x, q, gt)


if __name__ == "__main__":
    main()
