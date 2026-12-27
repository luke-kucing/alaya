# Why `memory_recall` slows down as the vault grows (#387)

**alaya `main` (`230cab3`), 2026-12-26. Apple M5 Pro (18 cores, macOS), lancedb 0.42.1, embedder
`embeddinggemma-300m`, sparse off (the default). Synthetic Obsidian vaults from the ops harness, seed 0.**

`docs/benchmarks/ops.md` shows recall p50 rising from 106 ms at 100 notes to 525 ms at 5,000 on a 4-core CI
runner. This page breaks one recall into stages at 1k, 5k and 10k notes, and tests whether LanceDB
compaction fixes the growth. It is a diagnosis for the storage and retrieval design (#389) and the Rust port
(#388). It does not change any code in `src/`.

Reproduce with `uv run --no-sync python -m tests.eval.ops.profile_recall --sizes 1000,5000,10000 --work <dir>`
(`tests/eval/ops/profile_recall.py`). The script indexes each vault the normal way: `reindex_all`, which does
one delete plus one `table.add` per note, and then builds the FTS index. It then times every stage of an
in-process `memory_recall` through monkeypatched timers, runs `table.optimize()`, and times the stages again.
The query-embedding cache is cleared before every timed pass.

On the uncompacted vaults, the MCP-client p50 (from the harness's `measure_server`) was 67 ms at 1k notes and
188 ms at 5k. The in-process p50 was 67 ms and 187 ms. Transport adds about 1 ms, so the in-process stages
explain the whole number users see.

## Finding

1. **LanceDB fragments cause the growth, and `optimize()` removes it.** On this machine the curve has the
   same shape as ops.md's (67, 187 and 322 ms at 1k, 5k and 10k notes). The 4-core CI runner was not re-run.
   Every note write
   leaves one fragment and two versions: the delete commits a version even when it matched nothing. Nothing
   compacts them. Hybrid search pays per fragment, almost all of it on the vector side. FTS stays flat at
   about 3.5 ms. After compaction, the harness p50 is flat across vault sizes: 30, 34 and 35 ms.
2. **Graph expansion is a second cost that grows with the vault, and compaction does not touch it.**
   `ppr_search` reloads the whole SQLite graph (`_load_resolved_graph`, with a `json.loads` per node) and
   rebuilds the transition arrays in Python on every gated query. That costs 16, 91 and 221 ms at 1k, 5k and
   10k notes. ops.md never measured it: at 1k notes and above, the harness's 50 queries are all `hops=0`, and
   none of them passes the `_ASKS_VIA` gate. Multi-hop queries do pass it.
3. Everything else stays constant as the vault grows: about 20 ms in total for the query embedding, the
   per-hit note reads and rendering.

## Stage times, harness queries (ops.md's 50, `hops=0`)

Times are ms per recall, as the mean over 50 queries. "Before" is the vault as indexed. "After" is after
`table.optimize(cleanup_older_than=timedelta(0))`.

| stage | 1k before | 1k after | 5k before | 5k after | 10k before | 10k after |
|---|---:|---:|---:|---:|---:|---:|
| embed query (ONNX) | 6.8 | 6.6 | 6.9 | 6.9 | 6.6 | 6.4 |
| **LanceDB hybrid query (vector + FTS + RRF)** | **47.4** | 11.5 | **165.0** | 13.6 | **303.6** | 14.7 |
| `store.count()` + dedup + router + `filter_relevant` | 1.4 | 1.7 | 1.6 | 1.5 | 1.5 | 1.3 |
| corrective retries (calls beyond the first) | 0 | 0 | 0 | 0 | 0 | 0 |
| `_weigh_memory` (frontmatter read per hit note) | 5.1 | 3.6 | 7.3 | 3.7 | 3.9 | 3.8 |
| graph expansion | not run | not run | not run | not run | not run | not run |
| `_prefer_newer` | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| `_note_day` (about 23 notes per recall) | 1.3 | 1.3 | 1.4 | 1.4 | 1.5 | 1.5 |
| `_note_excerpt` (#377, whole-note read) | 3.8 | 3.8 | 4.3 | 4.4 | 4.8 | 4.6 |
| render, token counting, other | 1.6 | 1.5 | 1.5 | 1.5 | 1.4 | 1.6 |
| **memory_recall p50** | **66.7** | 29.7 | **186.8** | 33.6 | **322.3** | 34.7 |
| memory_recall p95 | 73.2 | 33.6 | 195.5 | 35.8 | 331.4 | 36.3 |

The same LanceDB table, queried directly (p50 ms, limit 80):

| probe | 1k before | 1k after | 5k before | 5k after | 10k before | 10k after |
|---|---:|---:|---:|---:|---:|---:|
| vector only, all columns | 31.3 | 1.6 | 143.6 | 3.2 | 284.1 | 4.2 |
| vector only, `path` + `chunk_index` | 30.5 | 0.7 | 142.4 | 2.0 | 283.2 | 3.2 |
| FTS only | 3.3 | 1.6 | 3.6 | 2.3 | 3.8 | 2.5 |

There is no vector index (only `text_idx`, FTS), so every vector query is a flat scan. Before compaction, the
scan costs about 30 µs per fragment, and projecting fewer columns makes no difference. After compaction, a
flat scan of 11.5k chunks takes 3-4 ms.

## Stage times, multi-hop queries (the next 50 queries that pass the `_ASKS_VIA` gate, all `hops=1`)

| stage | 1k before | 1k after | 5k before | 5k after | 10k before | 10k after |
|---|---:|---:|---:|---:|---:|---:|
| LanceDB hybrid query | 50.2 | 12.2 | 163.3 | 14.1 | 307.3 | 15.7 |
| **graph expansion (PPR)** | **16.3** | **16.4** | **91.0** | **90.6** | **220.9** | **219.8** |
| of which `_load_resolved_graph` (whole graph) | 12.5 | 12.8 | 76.8 | 76.6 | 190.0 | 190.0 |
| **memory_recall p50** | **82.7** | 45.1 | **265.7** | 116.1 | **549.4** | 246.9 |

## LanceDB layout after indexing, and after `optimize()`

| notes | rows (chunks) | fragments | versions | table on disk | index time | `optimize()` time | after: fragments / versions / disk |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1,000 | 1,150 | 1,000 | 2,002 | 101 MB | 41 s | 0.7 s | 1 / 1 / 4 MB |
| 5,000 | 5,750 | 5,000 | 10,002 | 2,373 MB | 366 s | 14-22 s | 1 / 1 / 20 MB |
| 10,000 | 11,500 | 10,000 | 20,002 | 9,419 MB | 1,434 s | 57-59 s | 1 / 1 / 40 MB |

- Disk use grows with the square of the note count. Each of the 2n commits writes a manifest that lists every
  fragment so far. At 10k notes, `_versions/` holds 9.2 GB and `data/` holds 84 MB. Index time grows faster
  than linearly: 8.9 times for 5 times the notes (1k to 5k), and 3.9 times for twice the notes (5k to 10k).
  This is a likely reason why ops.md's notes/s falls as the vault grows.
- These are fresh bulk indexes: 0 deleted rows and 0 deletion files. Re-upserting existing notes (watcher
  edits, a second reindex) would also add deletion files. That case was not measured.
- A bare `table.optimize()` (default 7-day retention) on the 5k copy gives the same latency cure: the vector
  query drops from 142 to 3.3 ms and the table ends with 1 fragment. It took 12.5 s, but it keeps all 10,004
  versions and 2.4 GB on disk.
- The `optimize()` time includes deleting every old version (`cleanup_older_than=timedelta(0)`). With the
  default 7-day retention, the old manifests stay on disk. Compaction and cleanup were not timed separately.
- **FTS index state:** right after `reindex_all`, all rows are indexed (`num_unindexed_rows = 0`), in one
  segment, and `optimize()` leaves it that way. Every new server process rebuilds the index from scratch on its
  first search (`ensure_fts_index` uses `replace=True`). That costs 0.04, 0.18 and 0.34 s at 1k, 5k and 10k
  notes, and only the first recall pays it. From the code (not measured here): rows that the watcher writes later
  are not in the index until the process restarts, so FTS scans them unindexed.

## Classification

| cost | grows with | class | what the port should do |
|---|---|---|---|
| A fragment and two versions per note write; vector scan pays per fragment | notes written (vault size plus edits) | **(a) storage** | Never leave one fragment per write. Either compact (after bulk index, every N writes or when idle, plus version cleanup) or use a store that updates in place (one SQLite file). |
| Manifest per commit: disk use O(n²), index time superlinear | notes written | **(a) storage** | Batch writes (one commit per batch, not two per note), or use a store without per-commit manifests. |
| FTS rebuilt at every process start (`_fts_ready` is per process, `replace=True`); watcher writes left unindexed | vault size | (b) algorithm | Build the FTS index once and update it incrementally. |
| Graph reloaded from SQLite, `json.loads` per node, COO arrays built in Python per gated query | graph size (vault) | **(b) algorithm** + (c) | Keep the adjacency in RAM (CSR, the hot tier in #389), update it per note, and run PPR over it. Do not copy the reload-per-query design. |
| `_weigh_memory`, `_note_day`, `_note_excerpt` read and parse each returned note's file: about 100 YAML parses per recall for about 23 notes | hits (constant in vault size) | **(b) algorithm** | Store `type`, `confidence`, `ttl_days`, `updated`, `superseded_by` and the note date as index metadata. Read a note's body once, only for the excerpt. About 10 ms today. |
| Query embedding | constant | model inference | About 7 ms of ONNX. It is not storage or Python, and the port keeps it. |
| Render, token counting, dedup, router, `count_rows` | constant | (c) Python | About 3 ms; the port removes most of it. |

Corrective retries never fired on these queries (one routed search per recall). `_prefer_newer` did not fire
either (no "current/now" queries). Sparse search is off by default and was not measured.

## Implications for #389 and #388

- **The store choice is about write layout, not query speed.** Compacted LanceDB answers a hybrid query in
  12-16 ms at every size tested, and its flat vector scan over 11.5k chunks takes 3-4 ms. The problem is that
  per-note upserts degrade it without bound. Whichever store #389 picks must keep latency flat under a stream
  of single-note writes, with no maintenance job, or it must make that job part of the design. The #389
  benchmark matrix should measure stores *after* a stream of per-note upserts, not only after a bulk load.
- **The graph needs a hot in-memory tier first.** After compaction, graph expansion is the largest stage that
  grows with the vault: 220 of 247 ms at 10k notes for multi-hop queries. An in-RAM adjacency list makes PPR a
  few ms.
- **Per-hit metadata belongs in the index.** It is constant in vault size, but it takes about 10 of the
  34 ms of a compacted recall.
- With those changes, the floor is about 7 ms for the embedding plus about 15 ms for search, plus rendering.
  This page does not answer the exact-scan versus HNSW question at about 1M vectors (#381 turn chunks); that
  stays with #389's matrix.

**No Python fix in this change.** Compaction cures the storage half, but a one-liner after `reindex_all` would
not cover `reindex_incremental` or the watcher's per-note upserts, which re-fragment the table. If the port
slips, the stopgap is `table.optimize()` after any reindex and every N upserts, under the existing upsert lock. Pass
`cleanup_older_than` as well, or the version manifests stay on disk.

Run-to-run noise: an earlier identical run gave 85, 252 and 323 ms (1k, 5k and 10k) before compaction and
34, 44 and 34 ms after. Same conclusions.
