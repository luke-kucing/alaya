"""Startup, recall latency and memory of the target server, over MCP (#405). Reporting only, no
thresholds. Opt-in, slow (indexes every vault size).

Per size: generate an Obsidian vault (``tests/eval/vault/generate.py``), index it through one
server, then spawn a fresh one over streamable HTTP on the indexed vault and measure:
spawn to first response (``tools/list``), first ``memory_recall`` (model load included),
recall p50/p95 over the generated queries, and the server's RSS after them.

    uv run python -m tests.conformance.probe --sizes 100,1000,5000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from tests.conformance.conftest import SERVER_CMD, Server, confirmed, is_error
from tests.eval.ops.run import N_QUERIES, percentile
from tests.eval.vault.generate import generate


def rss_mb(pid: int) -> float:
    return int(subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout) / 1024


def probe(n: int, seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="alaya-conf-probe-") as tmp:
        vault = Path(tmp) / "vault"
        queries = [q["query"] for q in generate(vault, n, seed, "obsidian")][:N_QUERIES]
        indexer = Server(vault).start()
        t = time.perf_counter()
        out = confirmed(indexer, "reindex_vault")
        index_s = time.perf_counter() - t
        indexer.close()
        if is_error(out) or "failed" in out.lower():
            raise RuntimeError(f"reindex failed: {out[:300]}")

        server = Server(vault, transport="http")
        t0 = time.perf_counter()
        server.start()
        server.tools()
        spawn_s = time.perf_counter() - t0
        try:
            t = time.perf_counter()
            server.call("memory_recall", query=queries[0])
            first = time.perf_counter() - t
            lat = []
            for q in queries:
                t = time.perf_counter()
                server.call("memory_recall", query=q)
                lat.append((time.perf_counter() - t) * 1000)
            return {"notes": n, "index_s": round(index_s, 2), "spawn_to_first_response_s": round(spawn_s, 3),
                    "first_recall_s": round(first, 3), "recall_p50_ms": round(percentile(lat, 50), 1),
                    "recall_p95_ms": round(percentile(lat, 95), 1), "rss_mb": round(rss_mb(server.proc.pid), 1)}
        finally:
            server.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", default="100,1000,5000")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    print(f"server: {' '.join(SERVER_CMD)}")
    for n in (int(s) for s in args.sizes.split(",")):
        print(json.dumps(probe(n, args.seed)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
