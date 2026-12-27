"""Hot/cold vector tiering: RSS and latency of resident quantized vectors vs full precision on disk (#389).

N vectors (real LongMemEval embeddings grown with ``common.synthetic``), 768-d. The full-precision arena is
written with ``F_NOCACHE`` so it starts outside the page cache; "cold" rescoring reads rows with ``F_NOCACHE``
``pread`` (one at a time, queue depth 1), which on this Mac's SSD costs about 75-130 us per 3 KB row. "Warm"
rescoring reads the same arena through ``np.memmap`` after the rows are cached. Each configuration runs in a
fresh process so RSS is its own. Recall@10 is against exact f32 768-d.

    python -m tests.eval.design.bench_tiering --n 1000000
"""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from tests.eval.design.common import (
    WORK, append_jsonl, exact_topk, load_real, percentile, recall_at, rss_mb, synthetic, table, truncate,
)

F_NOCACHE = 48  # macOS fcntl
D = 768
CONFIGS = {
    "f32-768 resident, exact scan": "f32",
    "int8-768 resident -> f32 rescore top-50, warm page cache": "i8w",
    "int8-768 resident -> f32 rescore top-50, cold SSD reads": "i8c",
    "int8-256 resident (Matryoshka) -> f32-768 rescore top-100, warm": "m256w",
    "int8-256 resident (Matryoshka) -> f32-768 rescore top-100, cold": "m256c",
    "binary-768 resident -> int8 top-1000 (mmap, warm) -> f32 top-50, warm": "binw",
    "binary-768 resident -> int8 top-1000 (mmap, warm) -> f32 top-50, cold SSD reads": "binc",
    "f32-768 mmap'd, not preloaded, exact scan (first 5 queries)": "mmapscan",
}


def prepare(n: int) -> None:
    real, q = load_real()
    x = synthetic(real, n)
    scale = 127.0 / 0.25
    np.save(WORK / "tier_i8_768.npy", np.clip(np.rint(x * scale), -127, 127).astype(np.int8))
    x256 = truncate(x, 256)
    np.save(WORK / "tier_i8_256.npy", np.clip(np.rint(x256 * (127.0 / 0.4)), -127, 127).astype(np.int8))
    np.save(WORK / "tier_gt.npy", exact_topk(x, q[:200], 10))
    np.save(WORK / "tier_bin.npy", np.packbits(x > 0, axis=1))
    fd = os.open(WORK / "tier_f32.bin", os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    buf = x.tobytes()
    for i in range(0, len(buf), 1 << 26):
        os.write(fd, buf[i : i + (1 << 26)])
    os.fsync(fd)
    os.close(fd)


def child(kind: str, n: int) -> dict:
    import simsimd
    q = load_real()[1][:200]
    gt = np.load(WORK / "tier_gt.npy")
    rss0 = rss_mb()
    t = time.perf_counter()
    path = WORK / "tier_f32.bin"
    if kind == "f32":
        hot = np.fromfile(path, dtype=np.float32).reshape(n, D)
    elif kind == "mmapscan":
        hot = np.memmap(path, dtype=np.float32, mode="r", shape=(n, D))
    elif kind.startswith("m256"):
        hot = np.load(WORK / "tier_i8_256.npy")
    elif kind.startswith("bin"):
        import faiss
        faiss.omp_set_num_threads(1)
        hot = faiss.IndexBinaryFlat(D)
        hot.add(np.load(WORK / "tier_bin.npy"))
        warm8 = np.load(WORK / "tier_i8_768.npy", mmap_mode="r")
    else:
        hot = np.load(WORK / "tier_i8_768.npy")
    load_s = time.perf_counter() - t
    rss_load = rss_mb()
    cold = kind.endswith("c")
    arena = np.memmap(path, dtype=np.float32, mode="r", shape=(n, D))
    fd = os.open(path, os.O_RDONLY)
    if cold:
        fcntl.fcntl(fd, F_NOCACHE, 1)
    cand = 100 if kind.startswith("m256") else 50

    def search(i: int) -> np.ndarray:
        qv = q[i]
        if kind in ("f32", "mmapscan"):
            s = hot @ qv
            idx = np.argpartition(-s, 10)[:10]
            return idx[np.argsort(-s[idx])]
        if kind.startswith("bin"):
            _, c = hot.search(np.packbits(qv > 0)[None], 1000)
            c = c[0]
            q8 = np.clip(np.rint(qv * (127.0 / 0.25)), -127, 127).astype(np.int32)
            sc = warm8[c].astype(np.int32) @ q8
            c = c[np.argpartition(-sc, 50)[:50]]
            rows = (np.stack([np.frombuffer(os.pread(fd, 4 * D, int(r) * 4 * D), dtype=np.float32) for r in c])
                    if cold else arena[c])
            return c[np.argsort(-(rows @ qv))[:10]]
        qq = qv[:256] / np.linalg.norm(qv[:256]) if kind.startswith("m256") else qv
        q8 = np.clip(np.rint(qq * (127.0 / (0.4 if kind.startswith("m256") else 0.25))), -127, 127).astype(np.int8)
        s = np.asarray(simsimd.cdist(q8[None], hot, metric="dot", threads=1))[0]
        c = np.argpartition(-s, cand)[:cand]
        if cold:
            rows = np.stack([np.frombuffer(os.pread(fd, 4 * D, int(r) * 4 * D), dtype=np.float32) for r in c])
        else:
            rows = arena[c]
        return c[np.argsort(-(rows @ qv))[:10]]

    nq = 5 if kind == "mmapscan" else 200
    if kind.endswith("w"):
        for i in range(nq):  # warm the rows each query will rescore
            search(i)
    lat, found = [], np.zeros((nq, 10), dtype=np.int64)
    for i in range(nq):
        t = time.perf_counter()
        found[i] = search(i)
        lat.append((time.perf_counter() - t) * 1e3)
    return {"load_s": load_s, "rss_load_mb": rss_load - rss0, "rss_end_mb": rss_mb() - rss0,
            "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95), "rec10": recall_at(found, gt[:nq])}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1_000_000)
    ap.add_argument("--child", default="")
    ap.add_argument("--keep", action="store_true", help="keep the arena files for a rerun")
    args = ap.parse_args(argv)
    if args.child:
        print(json.dumps(child(args.child, args.n)))
        return 0
    if not (WORK / "tier_f32.bin").exists():
        prepare(args.n)
    rows = []
    for label, kind in CONFIGS.items():
        if kind == "mmapscan" or kind.endswith("c"):  # re-cool the arena: rewrite it uncached
            data = np.fromfile(WORK / "tier_f32.bin", dtype=np.uint8)
            fd = os.open(WORK / "tier_f32.bin", os.O_WRONLY)
            fcntl.fcntl(fd, F_NOCACHE, 1)
            for i in range(0, len(data), 1 << 26):
                os.write(fd, data[i : i + (1 << 26)].tobytes())
            os.fsync(fd)
            os.close(fd)
            del data
        out = subprocess.run([sys.executable, "-c", (
            "import sys; sys.path.insert(0, '.'); import tests.ev" "al.design.bench_tiering as b;"
            "sys.exit(b.main(sys.argv[1:]))"), "--n", str(args.n), "--child", kind],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parents[3])
        try:
            res = json.loads(out.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            print(out.stderr[-1500:], file=sys.stderr)
            continue
        rows.append({"n": args.n, "config": label, **res})
        append_jsonl(WORK / "tiering.jsonl", rows[-1])
        print(table([rows[-1]]).splitlines()[-1], flush=True)
    print(table(rows))
    if not args.keep:
        for f in ("tier_f32.bin", "tier_i8_768.npy", "tier_i8_256.npy", "tier_gt.npy", "tier_bin.npy"):
            (WORK / f).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
