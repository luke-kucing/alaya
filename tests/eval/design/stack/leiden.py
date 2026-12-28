"""Leiden community detection for #395 (#399): graspologic-native (Rust core) vs python-igraph (C core), on the
same preferential-attachment note graphs as ``rust/src/bin/graph.rs`` (3-8 links per note), one thread.

    uv run --no-project --with graspologic-native --with igraph python tests/eval/design/stack/leiden.py
"""
from __future__ import annotations

import json
import random
import time


def edges(n: int) -> list[tuple[int, int]]:
    rng = random.Random(7)
    e: list[tuple[int, int]] = []
    for v in range(1, n):
        for _ in range(3 + rng.randrange(6)):
            u = e[rng.randrange(len(e))][1] if e and rng.random() < 0.5 else rng.randrange(v)
            if u != v:
                e.append((v, u))
    return e


def main() -> int:
    import graspologic_native as gn
    import igraph as ig
    for n in (10_000, 100_000):
        e = edges(n)
        t = time.perf_counter()
        mod, _ = gn.leiden([(str(a), str(b), 1.0) for a, b in e], seed=1)
        gn_s = time.perf_counter() - t
        g = ig.Graph(n=n, edges=e)
        t = time.perf_counter()
        part = g.community_leiden(objective_function="modularity", n_iterations=2)
        ig_s = time.perf_counter() - t
        print(json.dumps({"notes": n, "edges": len(e), "graspologic_native_s": round(gn_s, 3),
                          "graspologic_modularity": round(mod, 3), "igraph_s": round(ig_s, 3),
                          "igraph_modularity": round(g.modularity(part.membership), 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
