"""Print the #389 design-doc tables from the benchmark JSONL files under ``$WORK`` (latest row per key wins).

    python -m tests.eval.design.report [vectors|store|crash|concurrency|procs|batch|graph|tiering|pipeline]
"""
from __future__ import annotations

import sys

from tests.eval.design.common import WORK, read_jsonl, table

VIEWS = {
    "vectors": (("n", "dim", "real", "method"), ["n", "dim", "real", "method", "p50_ms", "p95_ms", "rec10", "rec10_768",
                                          "ram_mb", "build_s", "insert_us", "delete_us"]),
    "store": (("store", "notes"), ["store", "notes", "chunks", "notes_per_s", "reupsert_notes_per_s", "size_mb",
                                   "query_p50_ms", "query_p95_ms", "open_ms", "first_query_ms", "startup_rss_mb",
                                   "compaction_p50_s", "compaction_max_s"]),
    "crash": (("store", "trial"), ["store", "trial", "writes_before_kill", "opens", "reopen_ms", "lost_acked_writes",
                                   "notes", "partial", "drift", "integrity"]),
    "concurrency": (("store", "mode", "clients", "read_frac"), None),
    "procs": (("store", "reader_procs", "writer_proc"), None),
    "batch": (("store", "batch"), None),
    "graph": (("notes", "method"), None),
    "tiering": (("n", "config"), None),
    "pipeline": (("stage", "model"), None),
}


def view(name: str) -> str:
    key, cols = VIEWS[name]
    latest: dict[tuple, dict] = {}
    for row in read_jsonl(WORK / f"{name}.jsonl"):
        if name == "vectors":
            if "simsimd threads=" in row.get("method", ""):
                continue  # early rows: simsimd ignores threads= for a single query; superseded by the sharded scan
            row["real"] = row.get("real") or min(row["n"], 50000)  # rows from before the field existed
        latest[tuple(row.get(k) for k in key)] = row
    return table(list(latest.values()), cols)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(VIEWS):
        print(f"\n## {name}\n\n{view(name)}")
