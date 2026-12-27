"""Graph expansion designs at 1k / 10k / 100k notes for the #389 design doc (not a CI eval).

Builds a synthetic note graph through today's ``SqliteGraphStore.upsert_note_graph`` (each note links to 3-8
others with preferential attachment and carries 2 tags from a pool of n/50), then compares per query:

- today: ``ppr_search`` (reload the whole graph from SQLite, build COO arrays, 20 power iterations);
- in-memory CSR built once (scipy), same PPR (damping 0.85, 20 iterations, tol 1e-6);
- local push PPR (Andersen-Chung-Lang) on the same CSR, pure Python, at several epsilons;
- bounded 2-hop expansion with a recursive CTE over a materialised, resolved edge table.

All PPR variants share today's semantics: bidirectional edges, weight = confidence x weight, restart mass
from seed weights, seeds excluded, note nodes only. Overlap@10 is against PPR iterated to convergence.
Local push runs in pure Python; ``pushes`` and ``edge_visits`` let a native port be estimated.

    python -m tests.eval.design.bench_graph --sizes 1000,10000,100000
"""
from __future__ import annotations

import argparse
import random
import sqlite3
import time
from pathlib import Path

import numpy as np

from tests.eval.design.common import WORK, append_jsonl, percentile, table

DAMP = 0.85


def build_store(n: int, path: Path):
    from alaya.index.graph_store import SqliteGraphStore
    path.unlink(missing_ok=True)
    store = SqliteGraphStore(path)
    rng = random.Random(n)
    titles = [f"Note {i}" for i in range(n)]
    tags = [f"tag{j}" for j in range(max(5, n // 50))]
    targets: list[int] = [0]
    t = time.perf_counter()
    for i in range(n):
        k = rng.randint(3, 8)
        links = {titles[rng.choice(targets)] if rng.random() < 0.7 else titles[rng.randrange(max(1, i))]
                 for _ in range(k)} - {titles[i]}
        store.upsert_note_graph(f"notes/note-{i}.md", title=titles[i], links=sorted(links),
                                tags=rng.sample(tags, 2))
        targets += [i] * 2  # preferential attachment: every note gets two lottery tickets, plus one per link
        targets += [int(lk.split()[1]) for lk in links]
    return store, time.perf_counter() - t


class Csr:
    """Undirected weighted adjacency in CSR form, as the resident graph tier would hold it."""

    def __init__(self, nodes: dict, edges: list):
        import scipy.sparse as sp
        ids = sorted({e[0] for e in edges} | {e[2] for e in edges})
        self.ids = ids
        self.idx = {nid: i for i, nid in enumerate(ids)}
        n = len(ids)
        src = np.fromiter((self.idx[e[0]] for e in edges), dtype=np.int64, count=len(edges))
        dst = np.fromiter((self.idx[e[2]] for e in edges), dtype=np.int64, count=len(edges))
        w = np.fromiter((e[4] for e in edges), dtype=np.float64, count=len(edges))
        a = sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
                          shape=(n, n))
        self.deg = np.asarray(a.sum(1)).ravel()
        self.a = a
        self.pt = sp.csr_matrix(a.multiply(1.0 / np.where(self.deg > 0, self.deg, 1)[:, None]).T)  # column-stochastic
        self.is_note = np.array([nodes.get(nid, {}).get("kind") == "note" and bool(nodes.get(nid, {}).get("path"))
                                 for nid in ids])
        self.path = [nodes.get(nid, {}).get("path") for nid in ids]
        self.indptr, self.indices, self.data = a.indptr.tolist(), a.indices.tolist(), a.data.tolist()

    def nbytes(self) -> int:
        return self.a.indptr.nbytes + self.a.indices.astype(np.int32).nbytes + self.a.data.astype(np.float32).nbytes

    def seed_vec(self, seeds: list[str], weights: list[float]) -> np.ndarray:
        v = np.zeros(len(self.ids))
        for p, w in zip(seeds, weights):
            i = self.idx.get(f"note:{p}")
            if i is not None:
                v[i] += w
        return v / v.sum()

    def power(self, v: np.ndarray, iters: int = 20, tol: float = 1e-6) -> np.ndarray:
        p = v.copy()
        for _ in range(iters):
            nxt = (1 - DAMP) * v + DAMP * (self.pt @ p)
            if np.abs(nxt - p).sum() < tol:
                return nxt
            p = nxt
        return p

    def push(self, v: np.ndarray, eps: float) -> tuple[dict, int, int]:
        """Andersen-Chung-Lang local push: touches only nodes whose residual exceeds eps * degree."""
        alpha = 1 - DAMP
        p: dict[int, float] = {}
        r = {int(i): float(v[i]) for i in np.nonzero(v)[0]}
        queue = [u for u in r if r[u] > eps * self.deg[u]]
        pushes = visits = 0
        indptr, indices, data, deg = self.indptr, self.indices, self.data, self.deg
        while queue:
            u = queue.pop()
            ru = r.get(u, 0.0)
            du = deg[u]
            if ru <= eps * du:
                continue
            p[u] = p.get(u, 0.0) + alpha * ru
            r[u] = 0.0
            share = DAMP * ru / du
            pushes += 1
            for j in range(indptr[u], indptr[u + 1]):
                x = indices[j]
                old = r.get(x, 0.0)
                new = old + share * data[j]
                r[x] = new
                th = eps * deg[x]
                if new > th >= old:
                    queue.append(x)
            visits += indptr[u + 1] - indptr[u]
        return p, pushes, visits

    def top_notes(self, scores, seeds: set[str], k: int = 10) -> list[str]:
        if not isinstance(scores, dict):  # dense vector: vectorised pre-selection, then the same filter
            s = np.where(self.is_note & (scores > 0), scores, 0.0)
            cand = np.argpartition(-s, min(len(s) - 1, k + len(seeds)))[: k + len(seeds) + 1]
            scores = {int(i): float(s[i]) for i in cand}
        items = scores.items()
        ranked = sorted(((s, i) for i, s in items if s > 0 and self.is_note[i] and self.path[i] not in seeds),
                        reverse=True)
        return [self.path[i] for _, i in ranked[:k]]


def overlap(a: list[str], b: list[str]) -> float:
    return len(set(a) & set(b)) / max(1, min(len(b), 10))


def run_size(n: int, nq: int) -> list[dict]:
    import scipy.sparse  # noqa: F401  (import outside the timed setup)

    db = WORK / f"graph-{n}.db"
    store, build_s = build_store(n, db)
    rng = random.Random(7)
    queries = []
    for _ in range(nq):
        seeds = [f"notes/note-{rng.randrange(n)}.md" for _ in range(5)]
        queries.append((seeds, [1.0 / (1 + 0.25 * r) for r in range(5)]))

    rows = []
    t = time.perf_counter()
    nodes, edges = store._load_resolved_graph()
    load_s = time.perf_counter() - t
    t = time.perf_counter()
    g = Csr(nodes, edges)
    csr_s = time.perf_counter() - t
    base = {"notes": n, "nodes": len(g.ids), "edges": len(edges)}
    truth = [g.top_notes(g.power(g.seed_vec(s, w), iters=500, tol=1e-12), set(s)) for s, w in queries]

    # today's path, all of it, per query
    reps = nq if n <= 10_000 else min(nq, 10)
    lat, ov = [], []
    for qi in range(reps):
        s, w = queries[qi]
        t = time.perf_counter()
        res = [x["path"] for x in store.ppr_search(s, seed_weights=w, limit=10)]
        lat.append((time.perf_counter() - t) * 1e3)
        ov.append(overlap(res, truth[qi]))
    rows.append({**base, "method": "today: reload graph + COO PPR (20 it)", "p50_ms": percentile(lat, 50),
                 "p95_ms": percentile(lat, 95), "overlap10": float(np.mean(ov)), "setup_s": build_s})

    lat, ov = [], []
    for qi, (s, w) in enumerate(queries):
        t = time.perf_counter()
        res = g.top_notes(g.power(g.seed_vec(s, w)), set(s))
        lat.append((time.perf_counter() - t) * 1e3)
        ov.append(overlap(res, truth[qi]))
    rows.append({**base, "method": "resident CSR + power iteration (20 it)", "p50_ms": percentile(lat, 50),
                 "p95_ms": percentile(lat, 95), "overlap10": float(np.mean(ov)), "setup_s": load_s + csr_s,
                 "ram_mb": g.nbytes() / 1e6})

    for eps in (1e-4, 1e-5, 1e-6):
        lat, ov, pu, vi = [], [], [], []
        for qi, (s, w) in enumerate(queries):
            t = time.perf_counter()
            p, pushes, visits = g.push(g.seed_vec(s, w), eps)
            res = g.top_notes(p, set(s))
            lat.append((time.perf_counter() - t) * 1e3)
            ov.append(overlap(res, truth[qi]))
            pu.append(pushes)
            vi.append(visits)
        rows.append({**base, "method": f"resident CSR + local push eps={eps:g} (pure Python)",
                     "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95), "overlap10": float(np.mean(ov)),
                     "pushes_p50": percentile(pu, 50), "edge_visits_p50": percentile(vi, 50)})

    # recursive CTE, 2 hops, over a materialised resolved edge table
    mem = sqlite3.connect(":memory:")
    mem.execute("CREATE TABLE e(src INTEGER, dst INTEGER)")
    pairs = [(g.idx[a], g.idx[b]) for a, _, b, _, _ in edges]
    mem.executemany("INSERT INTO e VALUES(?, ?)", pairs + [(b, a) for a, b in pairs])
    mem.execute("CREATE INDEX e_src ON e(src)")
    lat, reach = [], []
    for s, _ in queries:
        ids = [g.idx[f"note:{p}"] for p in s if f"note:{p}" in g.idx]
        t = time.perf_counter()
        got = mem.execute(
            "WITH RECURSIVE r(n, d) AS (SELECT value, 0 FROM json_each(?) UNION "
            "SELECT e.dst, r.d + 1 FROM r JOIN e ON e.src = r.n WHERE r.d < 2) SELECT COUNT(DISTINCT n) FROM r",
            (str(ids),)).fetchone()[0]
        lat.append((time.perf_counter() - t) * 1e3)
        reach.append(got)
    rows.append({**base, "method": "recursive CTE 2-hop (reach count only, no ranking)", "p50_ms": percentile(lat, 50),
                 "p95_ms": percentile(lat, 95), "reach_p50": percentile(reach, 50)})

    # incremental update of the resident graph: replace one note's out-links (adjacency dicts) vs full rebuild
    adj: list[dict[int, float]] = [{} for _ in g.ids]
    for a, b in pairs:
        adj[a][b] = adj[a].get(b, 0) + 1.0
        adj[b][a] = adj[b].get(a, 0) + 1.0
    t = time.perf_counter()
    for _ in range(1000):
        u = rng.randrange(len(adj))
        old = list(adj[u])[:4]
        for x in old:
            adj[u].pop(x, None)
            adj[x].pop(u, None)
        for _ in range(4):
            x = rng.randrange(len(adj))
            adj[u][x] = 1.0
            adj[x][u] = 1.0
    upd_us = (time.perf_counter() - t) / 1000 * 1e6
    rows.append({**base, "method": "incremental note update (adjacency dicts, pure Python)", "p50_ms": upd_us / 1e3,
                 "setup_s": csr_s, "note": "setup_s = full CSR rebuild for comparison"})
    for r in rows:
        append_jsonl(WORK / "graph.jsonl", r)
    db.unlink(missing_ok=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="1000,10000,100000")
    ap.add_argument("--nq", type=int, default=50)
    args = ap.parse_args(argv)
    WORK.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in [int(x) for x in args.sizes.split(",")]:
        rows += run_size(n, args.nq)
        print(table(rows[-7:]), flush=True)
    print(table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
