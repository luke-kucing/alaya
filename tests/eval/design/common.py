"""Shared helpers for the #389 storage and retrieval design benchmarks (not a CI eval).

Data lives under ``$ALAYA_DESIGN_WORK`` (default ``/tmp/alaya-design``): the embedded LongMemEval corpus from
``embed_corpus.py`` and anything the benchmarks build. Nothing here touches ``src/`` state.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("ALAYA_DESIGN_WORK", "/tmp/alaya-design"))
LME = Path(os.environ.get("ALAYA_LME_DATA")
           or Path(__file__).resolve().parents[1] / "longmemeval" / "data" / "longmemeval_s_cleaned.json")


def percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p)) if values else float("nan")


def lat_ms(fn, reps: int) -> tuple[float, float]:
    """p50, p95 in ms of ``fn(i)`` over ``reps`` calls, after 3 discarded warm-ups."""
    for i in range(3):
        fn(i)
    out = []
    for i in range(reps):
        t = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t) * 1e3)
    return percentile(out, 50), percentile(out, 95)


def rss_mb(pid: int | None = None) -> float:
    """Current resident set size of ``pid`` (default: this process) in MB, from ``ps``."""
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid or os.getpid())], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) / 1024


def dir_mb(path: Path) -> float:
    if path.is_file():
        return path.stat().st_size / 1e6
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def machine() -> str:
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return f"{cpu}, {os.cpu_count()} cores, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def table(rows: list[dict], cols: list[str] | None = None) -> str:
    """Markdown table from a list of dicts (floats to 3 significant figures)."""
    if not rows:
        return "(no rows)"
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))

    def f(v):
        if isinstance(v, float):
            return "nan" if v != v else (f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}")
        return str(v)

    head = "| " + " | ".join(cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    return head + "\n".join("| " + " | ".join(f(r.get(c, "")) for c in cols) + " |" for r in rows)


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.where(n == 0, 1, n)).astype(np.float32)


def load_real() -> tuple[np.ndarray, np.ndarray]:
    """(base chunk vectors, query vectors), both 768-d unit f32, from ``embed_corpus.py``."""
    return np.load(WORK / "corpus_vecs.npy"), np.load(WORK / "query_vecs.npy")


def truncate(x: np.ndarray, dim: int) -> np.ndarray:
    """Matryoshka truncation: keep the first ``dim`` dims and renormalise."""
    return x if dim >= x.shape[1] else normalize(x[:, :dim])


def synthetic(base: np.ndarray, n: int, seed: int = 0, sigma: float | None = None) -> np.ndarray:
    """Grow a real corpus to ``n`` vectors: the real rows, then children of random real rows perturbed in the
    corpus's own PCA basis (so the anisotropy of real embeddings is kept), renormalised.

    ``sigma`` scales the noise; by default it is set so that cos(child, parent) matches the median real
    1-NN cosine, i.e. a child is about as close to its parent as real chunks are to their nearest neighbour.
    """
    if n <= len(base):
        return base[:n].copy()
    rng = np.random.default_rng(seed)
    sample = base[rng.choice(len(base), min(len(base), 20000), replace=False)]
    mu = sample.mean(0)
    _, s, vt = np.linalg.svd(sample - mu, full_matrices=False)
    scale = (s / np.sqrt(len(sample))).astype(np.float32)
    if sigma is None:
        sims = sample[:2000] @ base.T
        sims[sims > 0.99999] = -1  # drop self-matches
        target = float(np.median(sims.max(1)))
        sigma = _calibrate(sample[:500], vt, scale, target, rng)
    out = np.empty((n, base.shape[1]), dtype=np.float32)
    out[: len(base)] = base
    step = 200_000
    for lo in range(len(base), n, step):
        hi = min(n, lo + step)
        parents = base[rng.integers(0, len(base), hi - lo)]
        z = rng.standard_normal((hi - lo, len(scale)), dtype=np.float32) * scale
        out[lo:hi] = normalize(parents + sigma * (z @ vt))
    return out


def _calibrate(parents, vt, scale, target, rng) -> float:
    lo, hi = 0.01, 5.0
    z = rng.standard_normal((len(parents), len(scale)), dtype=np.float32) * scale @ vt
    for _ in range(30):
        mid = (lo + hi) / 2
        cos = float(np.mean(np.sum(normalize(parents + mid * z) * parents, 1)))
        lo, hi = (mid, hi) if cos > target else (lo, mid)
    return (lo + hi) / 2


def exact_topk(base: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Ground truth top-k ids by inner product (blocked numpy matmul, multi-threaded BLAS)."""
    out = np.empty((len(queries), k), dtype=np.int64)
    best_s = np.full((len(queries), k), -np.inf, dtype=np.float32)
    best_i = np.zeros((len(queries), k), dtype=np.int64)
    for lo in range(0, len(base), 500_000):
        s = queries @ base[lo : lo + 500_000].T
        idx = np.argpartition(-s, k, axis=1)[:, :k] if s.shape[1] > k else np.tile(np.arange(s.shape[1]), (len(queries), 1))
        cs = np.take_along_axis(s, idx, 1)
        allc = np.concatenate([best_s, cs], 1)
        alli = np.concatenate([best_i, idx + lo], 1)
        sel = np.argsort(-allc, 1)[:, :k]
        best_s, best_i = np.take_along_axis(allc, sel, 1), np.take_along_axis(alli, sel, 1)
    out[:] = best_i
    return out


def recall_at(found: np.ndarray, truth: np.ndarray, k: int = 10) -> float:
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth)]))


if __name__ == "__main__":  # self-check
    rng = np.random.default_rng(1)
    b = normalize(rng.standard_normal((3000, 32)).astype(np.float32))
    q = normalize(rng.standard_normal((5, 32)).astype(np.float32))
    t = exact_topk(b, q, 10)
    assert recall_at(np.argsort(-(q @ b.T), 1)[:, :10], t) == 1.0
    s = synthetic(b, 6000)
    assert s.shape == (6000, 32) and np.allclose(np.linalg.norm(s, axis=1), 1, atol=1e-4)
    print("common ok")
