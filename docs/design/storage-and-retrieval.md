# Storage and retrieval design (#389)

**This is the spec for the Rust port (#388).**

Measured on alaya `main` (`ed886d4`), 2026-12-26/27.
- Machine: Apple M5 Pro (18 cores, 64 GB), macOS 26.
- Software: Python 3.12, numpy 2.5 (Accelerate), faiss-cpu 1.16, usearch 2.26, simsimd 6.5, hnswlib 0.8, lancedb 0.42.1, tantivy-py 0.27, py-lmdb, SQLite 3.53.
- Embedder: `embeddinggemma-300m` (768-d).

The scripts are in `tests/eval/design/`; [Reproduce](#reproduce) has the commands. Nothing in `src/` changed. No LLM calls were made.

## The recommendation

The rule was "best", not "good enough". The requirements come from three use cases: one user, many concurrent agents, and users with agents in one server.

| component | recommended | the numbers that decide it |
|---|---|---|
| Source of truth | The vault, plus an append-only **signed event log** for memory writes. Every index is derived from those two. | The only costly derivation is embedding: 28 ms per chunk (`bench_pipeline`). A rebuild is safe, just slow. |
| Durable index store | **Hybrid.** One SQLite catalog (WAL, one transaction per write batch) holds sources, chunks, metadata, edges, the manifest, free slots and dirty marks. Vectors live in append-only arenas beside it. tantivy holds BM25. | **Writes:** 847 notes/s at 50k notes, against 2,303 for all-in-SQLite and 38 for LanceDB with compaction. Embedding caps real ingest at ~7 notes/s anyway. **Query:** 8.6 ms (Python driver), against 200 ms for all-in-SQLite (FTS5) and 46 ms for LanceDB. **Crashes:** 0 torn notes and 0 lost acknowledged writes in 10 kills. LanceDB plus its sidecar drifted after 1 of 20 kills. |
| Vector index | **Exact, no ANN index.** Per namespace: a 1-bit sign-code Hamming scan, then int8 rescoring of the top-1,000, then f32 rescoring of the top-50. | 768-d, one thread: **0.68 ms at 50k (real data, recall@10 0.999), 1.85 ms at 500k (0.998), 4.96 ms at 2M (0.992).** The best HNSW (faiss M=32) gets 0.32 ms at 2M with recall 0.967, but costs 6.7 GB, a 132 s build, 2.7 ms per insert and no delete. |
| Quantization and dims | Score at 768-d. Never truncate to 256-d for the final score. | 256-d Matryoshka keeps 0.68 / 0.60 / 0.50 of the 768-d top-10 at 50k / 500k / 2M. Binary 768-d codes (96 B) are smaller than int8 256-d (256 B) and far more faithful. |
| Tiering | **Hot** (resident): binary codes, slot table, graph CSR, tantivy dictionaries. **Warm** (mmap, OS-managed, evictable): int8 rows. **Cold** (mmap, read at most 50 per query): f32 rows. Chunk text stays in SQLite, or in the source. | 2M vectors: RSS floor 386 MB with binary hot, against 1.47 GB for int8 resident and 5.9 GB for f32 resident. Under steady random queries the warm int8 pages grow RSS to ~1.6-1.8 GB, but they are page cache and evictable. The cold f32 stage adds 3.4 ms with serial SSD reads (8.8 ms against 5.4 ms warm). |
| Graph | A resident CSR (out and in) plus per-node deltas, updated per write. **PPR by power iteration on the resident CSR** (identical results to today). Local push PPR only for team-size graphs. Immutable snapshots serve offline analytics (#395). | Per multi-hop query at 1k / 10k / 100k notes: today 20 / 208 / 2,705 ms; resident CSR plus power iteration **0.21 / 2.0 / 22 ms with overlap@10 = 1.0**. Local push needs eps ≤ 1e-6 to reach 0.96-0.99 overlap; that is 551k edge visits at 100k (pure Python 125 ms; native estimate ~2-5 ms). |
| Concurrency | **One server process per data directory.** One writer thread with group commit. Readers read snapshots without locks. Readers are capped below core count, so the writer is never starved. stdio clients attach to the server, never to the files. | Hybrid store with 1 / 8 / 32 reader processes plus 1 writer: 165 / 1,108 / 3,280 reads/s at p95 10 / 13 / 18 ms. But writer throughput falls from 337 to 47 writes/s at 32 readers on 18 cores. Group commit: SQLite 2,943 → 5,915 notes/s (batch 1 → 32), LanceDB 133 → 713. LanceDB reader processes crashed when the writer compacted. |
| Scoping | A namespace (u32) on every row, each with a replication policy (`private` / `shared` / `public`). Per-namespace arenas and BM25 indexes. Tokens map to principals; principals map to namespace grants. | One namespace holding 1% of 2M vectors: an exact scan of its own arena takes 0.53 ms with recall 1.0. A global HNSW with a filter takes 1.1 ms with recall 0.85. |
| Ids | Content-addressed (BLAKE3) chunk and blob ids. Arena slots are local and never leave the peer. | Needed for p2p (#397) and for dedup. It changes no measured cost. |
| Search pipeline | Default: dense + BM25 → RRF → top-50, then graph expansion when the query is gated. Late-interaction rerank runs only with cached document vectors. A cross-encoder runs only on request. | Embed 7.3 ms, BM25 3.2 ms, dense ~1-2 ms, RRF 4 µs, PPR 2-22 ms. Cross-encoder over the top-50: 213-308 ms. Late interaction with cached vectors: 1.8-8.6 ms. |

**Per-query budget at 50k notes (~260k chunks), native estimate:**
- query embedding 7.3 ms;
- tantivy BM25 3.2 ms;
- dense three-stage ~1 ms;
- fusion ~0;
- metadata for ~25 hits in one indexed SQLite query: < 1 ms (today ~10 ms of YAML parsing, #387).

That is **~12 ms**. Add 2 ms for gated graph expansion (10k-note graph) and ~4 ms for an optional cached late-interaction rerank. Today's compacted recall is 34 ms, and 187-322 ms uncompacted (#387). The embedding is the floor.

## What alaya must serve

- **One user:**
  - 1k-50k notes, up to ~1M vectors with turn chunks (#381);
  - millisecond startup (stdio MCP and the #386 prompt hook);
  - a small RSS.
- **Many agents:** concurrent recall plus checkpoint, capture and dream writes through one server. Agents write far more often than a person edits.
- **Users with agents (teams):**
  - 100k+ notes and several million vectors in one `--http` server;
  - a user can never read another user's memory.
- **Format-agnostic sources.** Markdown first; code, PDFs, chat logs and agent memory later. See "Sources are adapters".
- **Decentralized memory later (#397).** See "Constraints from p2p memory".

### What is not a note (needs real durability)

| state today | rebuildable from the vault? | in the port |
|---|---|---|
| LanceDB table, `sparse.db`, note edges in `graph.db`, `late_vectors.db`, `index_state.json`, the `index_format` and sparse-model markers | yes (derived or cache) | One derived store. Format and model markers live in its manifest and commit atomically with the data they describe. |
| **Dream/consolidate relations** (`consolidate.py` → `graph_store.add_relations`) | **no.** They exist only in `graph.db`. `graph_add_relations` also writes frontmatter, so its relations are safe. | They become **events** in the signed memory log (and frontmatter where a note exists). The graph is then fully derived. |
| `audit.jsonl` (two-phase confirm trail) | no | Kept as an append-only record with fsync per entry. It is not an index. It can become events too. |
| Confirm-token single-use set (`confirm._used`) | no, memory only | Today a token can be replayed after a restart, within its 60 s TTL. The catalog keeps used signatures until they expire. |
| Task ledger | yes: notes under `tasks/`, plus `.ledger.lock` | Unchanged. The writer thread replaces the lock file. |
| Embeddings | yes, but costly | They are the only expensive derived data, so the arenas must survive crashes. They do (see the crash table). |

## Methodology and caveats

- **Data.**
  - 50,000 real LongMemEval-S chunks (one conversation round each, ≤1,000 chars), embedded with alaya's own `embed_chunks` at 33 chunks/s (`embed_corpus.py`).
  - Queries: the 500 real questions, embedded with `embed_query`.
  - Above 50k, the corpus is grown from the real vectors: each child is a real vector perturbed in the corpus's PCA basis. The noise is calibrated so that a child sits as close to its parent as real chunks sit to their nearest neighbour (`common.synthetic`).
  - Calibration: a 50k corpus grown from only 12.5k real rows gives binary→f32@400 recall 0.997 and HNSW recall 0.990, against 0.998 and 0.993 on 50k real rows.
  - At 2M every real vector has ~40 near-duplicate children, which is harder for ANN and binary codes than real data probably is. **Treat 2M recall as pessimistic.**
- **Native code, Python driver.** Every scan, index and store is a native library: Accelerate BLAS, simsimd NEON, faiss, usearch, hnswlib, Lance, tantivy, SQLite, LMDB. Python adds ~5-50 µs per call. Two kinds of row are **Python-bound** and marked as such: the local-push loop, and in-process thread concurrency (GIL). For those the doc also gives operation counts or process-parallel runs. Store query times include ~2-5 ms of Python; for example, the int8 cache scan runs unsharded through Python.
- **Latency** is per query on one thread unless a row says otherwise. ANN builds use all 18 cores. Timing jobs ran one at a time. Two early runs overlapped another job and were rerun; the doc uses the clean reruns.
- **Recall@10** is against exact f32 at the same dimension. `rec10_768` is against exact f32 at 768-d.
- **Crashes** are `kill -9` mid-write: a process crash, not power loss. SQLite ran in WAL mode with `synchronous=NORMAL`, and LMDB with `sync=False`. Both survive a process crash but can lose the last commits on power loss. macOS `fsync` is not `F_FULLFSYNC`. For derived data that is acceptable; see the arena rule in the design.
- **Not run:**
  - ScaNN: no macOS wheel; it is Linux-only.
  - DiskANN: built for data larger than RAM, which alaya does not have.
  - Kuzu, Redis, Dragonfly: see "Rejected".
  - Answer accuracy (`evidence_hit_all`): see "Open questions".

## 1. Vector search

### 768-d (production)

One thread; p50 ms. 50k is real data; 500k and 2M are grown from it. RAM is the index's own footprint. Insert and delete are per single vector on a built index.

| method | 50k p50 | rec | 500k p50 | rec | 2M p50 | rec | RAM @2M | build @2M | insert | delete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact f32 (Accelerate) | 1.42 | 0.999 | 14.8 | 1.000 | 57.8 | 1.000 | 6.1 GB | 0 | O(1) | O(1) |
| exact int8 (simsimd) | 1.05 | 0.993 | 10.6 | 0.990 | 42.4 | 0.987 | 1.5 GB | 2.6 s | O(1) | O(1) |
| exact int8, 8 threads (sharded) | 0.38 | 0.992 | 2.38 | 0.990 | 9.1 | 0.987 | 1.5 GB | – | O(1) | O(1) |
| int8 → f32 rescore top-50 | 1.08 | 0.998 | 10.7 | 1.000 | 42.4 | 1.000 | 1.5 GB + f32 | – | O(1) | O(1) |
| binary → f32 rescore top-400 | 0.29 | 0.998 | 1.42 | 0.993 | 4.50 | 0.973 | 192 MB + f32 | – | O(1) | O(1) |
| binary → f32 rescore top-1000 | 0.53 | 0.999 | 1.75 | 0.998 | 4.92 | 0.993 | 192 MB + f32 | – | O(1) | O(1) |
| **binary top-1000 → int8 top-50 → f32 top-10** | **0.68** | **0.999** | **1.85** | **0.998** | **4.96** | **0.992** | 192 MB + int8 + f32 | – | O(1) | O(1) |
| binary top-2000 → int8 top-50 → f32 top-10 | 1.23 | 0.998 | 2.50 | 1.000 | 5.72 | 0.998 | same | – | O(1) | O(1) |
| RaBitQ FastScan (faiss) → f32 refine top-200 | 0.27 | 0.998 | 1.97 | 0.998 | 7.53 | 0.996 | 208 MB + f32 | 6.2 s | – | – |
| RaBitQ FastScan, no refine | 0.20 | 0.745 | 1.85 | 0.682 | 7.40 | 0.568 | 208 MB | 6.2 s | – | – |
| HNSW faiss f32 M=32 ef=128 | 0.25 | 0.997 | 0.34 | 0.991 | 0.32 | 0.967 | 6.7 GB | 132 s | 2.7 ms | none (rebuild) |
| HNSW usearch f32 M=16 ef=128 | 0.46 | 0.993 | 0.66 | 0.987 | 0.59 | 0.819 | 9.1 GB | 154 s | 0.8 ms | 0.6 µs |
| HNSW usearch i8 M=16 ef=128 | 0.16 | 0.930 | 0.30 | 0.912 | 0.26 | 0.791 | 2.7 GB | 55 s | 0.34 ms | 0.5 µs |
| … same, ef=64, after 10% delete + reinsert | 0.09 | 0.924 | 0.17 | 0.885 | 0.16 | 0.657 | 2.7 GB | – | – | – |
| HNSW hnswlib f32 M=16 ef=128 | 0.58 | 0.988 | 0.68 | 0.968 | not run | | | 40 s @500k | 1.4 ms | mark only |
| IVF-PQ faiss m=96 nprobe=64 | 0.19 | 0.718 | 0.43 | 0.672 | 0.79 | 0.608 | 226 MB | 40 s | – | – |
| IVF-PQ faiss nprobe=64 + f32 refine ×10 | 0.21 | 0.963 | 0.47 | 0.952 | 0.84 | 0.948 | 6.4 GB | 40 s | 92 µs | 2.7 ms |
| LanceDB flat (1 fragment, compacted) | 10.8 | 0.998 | 120 | 1.000 | not run | | disk | – | – | – |
| LanceDB IVF_PQ nprobes=20 refine=10 | 2.31 | 0.943 | 2.34 | 0.892 | 3.39 | 0.868 | disk | 16 s | – | – |
| LanceDB IVF_HNSW_SQ nprobes=20 | 1.26 | 0.936 | 1.87 | 0.898 | 2.66 | 0.880 | disk | 48 s | – | – |

HNSW ef was not swept to matched recall. Even so, the best HNSW row at 2M (faiss, 0.967) still trails the exact three-stage path (0.992), and it costs 35× the resident memory.

### 256-d (Matryoshka truncation of the same vectors)

| method | 50k p50 | rec10_768 | 500k p50 | rec10_768 | 2M p50 | rec10_768 |
|---|---:|---:|---:|---:|---:|---:|
| exact f32 at 256-d (own rec10 = 1.0) | 0.66 | 0.676 | 6.98 | 0.600 | 27.3 | 0.500 |
| int8-256 → f32-768 rescore top-200 | 0.65 | 0.999 | 6.2 | 0.992 | 24.2 | 0.978 |
| int8-256 → f32-768 rescore top-400 | 0.70 | 0.999 | 6.2 | 0.998 | 24.1 | 0.992 |
| binary-256 → f32-256 rescore top-1000 (own rec10) | 0.35 | 0.983 | 0.76 | 0.928 | 1.82 | 0.868 |

Truncating to 256-d changes a third to a half of the top-10. Whether that costs answer accuracy is a quality question (see "Open questions"). What decides it here is that 768-d binary codes are smaller than 256-d int8 and keep the ranking. Truncation buys nothing.

### Namespace-scoped search (users and agents)

One namespace holds 1% of the vectors, spread randomly through the index.

| method | 500k p50 | rec10 | 2M p50 | rec10 |
|---|---:|---:|---:|---:|
| exact f32 over the namespace's own arena | 0.09 | 1.000 | 0.53 | 1.000 |
| faiss HNSW + IDSelector, ef=128 | 0.32 | 0.542 | 0.41 | 0.576 |
| faiss HNSW + IDSelector, ef=512 | 1.07 | 0.827 | 1.10 | 0.851 |

### Decision

**Use an exact three-stage scan per namespace: binary Hamming, then int8, then f32.**
- It is sub-millisecond to 2 ms on one core up to 500k vectors, with recall ≥ 0.998.
- It needs no build, gives O(1) insert and delete (append a code, set a tombstone), and has no recall decay under churn.
- Scoping is exact.
- Above ~500k vectors in one namespace, shard the Hamming scan across cores. The sharded int8 row scales 4.6× on 8 threads, which puts a 2M binary scan at ~1 ms; that figure is an estimate, not measured for binary.

HNSW is the only family that is faster at 2M, and it pays for that with:
- 2.7-9 GB of RAM and a 1-2.5 minute build;
- 0.3-2.7 ms per insert;
- no delete in faiss;
- recall that sags at 2M and after churn;
- no exact scoping.

IVF-PQ needs a full-vector refine pass to reach 0.95, and that brings back the f32 RAM. RaBitQ matches binary codes once refined, but runs 1.5× slower at 2M and is a faiss-only codec. Plain sign bits plus `popcount` is ~20 lines of Rust.

**Revisit ANN only if one namespace passes ~10M vectors.** By extrapolation, a 10M binary scan is ~22 ms on one core and ~3-5 ms sharded. The candidate then is usearch i8, mmap'd, per namespace.

## 2. Durable store under per-note writes

Every candidate holds the same data: chunks, vectors, BM25, edges and per-note metadata.
- **Workload:** LongMemEval sessions as notes (5.2 chunks each on average), written one note per call. After the stream, 10% of the notes are re-upserted as edits.
- **Query:** BM25 top-50 plus dense top-50 → RRF → top-10 notes.

- **(a) LanceDB + compaction:**
  - an atomic `merge_insert` per note, with native FTS;
  - `optimize(cleanup_older_than=0)` every 100 writes;
  - a sidecar SQLite for edges and metadata, since LanceDB has no relational side.
- **(b) One SQLite file:**
  - WAL with `synchronous=NORMAL`, and one transaction per note;
  - FTS5 with external content;
  - int8 and f32 vector BLOBs, int8 cached in RAM, f32 fetched by rowid;
  - edges and metadata tables.
- **(c) Custom:**
  - append-only `vec.i8` / `vec.f32` arenas, mmap'd;
  - an LMDB manifest (committed arena length, note → slots, edges, chunk text, dirty marks);
  - tantivy BM25, committed every 64 notes or 1 s.

  Write order: append to the arena, then one LMDB transaction (the commit point), then feed tantivy. Recovery truncates each arena to the manifest's length and re-feeds tantivy every note marked dirty. No hand-rolled WAL.
- **(c′) Hybrid:** (c) with SQLite in place of LMDB. Freed slots and dirty marks are rows, and a recovery check flags an arena that is shorter than its manifest. This is the recommendation.

| store | notes | notes/s | re-upsert/s | disk MB | query p50 / p95 ms | open + first query ms | startup RSS MB | compaction stall |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| (a) LanceDB | 5k | 73 | 67 | 106 | 7.4 / 8.2 | 3 + 19 | 390 | 0.31 s p50 / 0.43 s max every 100 writes |
| (b) SQLite | 5k | 2,633 | 1,895 | 151 | 18.4 / 29.2 | 46 + 8 | 252 | none |
| (c) custom (LMDB) | 5k | 952 | 806 | 165 | 1.3 / 4.9 | 39 + 6 | 216 | none |
| **(c′) hybrid** | 5k | 856 | 723 | 160 | **1.2 / 5.0** | 15 + 6 | 176 | none |
| (a) LanceDB | 50k | **38** | 25 | 1,015 | 45.8 / 46.7 | 2 + 71 | 993 (5 GB while ingesting) | **1.2 s p50 / 2.7 s max** |
| (b) SQLite | 50k | 2,303 | 1,687 | 1,450 | **200 / 304** | 449 + 84 | 703 | none |
| (c) custom (LMDB) | 50k | 915 | 513 | 1,706 | 10.8 / 13.6 | 438 + 14 | 1,074 | none |
| **(c′) hybrid** | 50k | 847 | 690 | 1,562 | **8.6 / 10.2** | **131 + 13** | **587** | none |

Crash consistency: `kill -9` at a random point mid-write, then reopen, recover and check, 10 times per store. A note counts as *partial* if its chunks, vectors, BM25 docs and edges disagree. *Lost* means an acknowledged write whose version (a sequence number in the note's metadata) is missing after recovery.

| store | kills | reopen ms | partial notes | lost acked writes (seq-checked run, 10 kills) | cross-store drift | integrity check |
|---|---:|---:|---:|---:|---:|---|
| (a) LanceDB + sidecar | 20 (two runs) | 2-6 | 0 | 0 | **1 orphan note** (Lance committed, sidecar did not), never repaired | fails while the orphan exists |
| (b) SQLite | 10 | 32-37 | 0 | 0 | n/a (one file) | `integrity_check` + FTS5 `integrity-check` pass |
| (c) custom (LMDB) | 10 | 99-124 | 0 | 0 | 0 (tantivy re-fed from dirty marks) | pass |
| (c′) hybrid | 10 | 101-128 | 0 | 0 | 0 | pass |

What the numbers say:

- **Store write speed is not the bottleneck; embedding is.** One note costs ~150 ms of embedding (5.2 chunks × 28 ms). Every store except LanceDB writes 100× faster than that. LanceDB at 50k is 38 notes/s with 1-3 s compaction stalls every 100 writes, and its ingest RSS reached 5 GB.
- **FTS5 is the weak part of (b).** BM25 top-50 alone at 50k notes takes **84 ms in FTS5 against 3.2 ms in tantivy** (9.8 ms in FTS5 once stopwords are removed; `bench_pipeline`). FTS5 scores every row a query term matches and has no top-k pruning; tantivy uses block-max WAND. Moving the top-50 into a subquery before the joins did not change (b)'s numbers. The ranking itself is the cost.
- **Vectors in BLOBs make startup O(n).** (b) has to read every int8 BLOB to rebuild its scan cache: 449 ms at 262k chunks. Arenas are mmap'd, so their open cost is the slot table only. The hybrid's 131 ms is mostly the Python `np.fromfile` copy and the slot-table query; a native mmap removes the copy.
- **Cross-store atomicity matters.** LanceDB cannot hold the graph and metadata, so it needs a second store, and one kill in 20 left the two disagreeing with nothing to reconcile them. In the hybrid, the SQLite transaction is the only commit point. Arenas and tantivy are either truncated to match it or re-fed from it.
- **(c) and (c′) are equivalent on speed and crash safety.** SQLite wins on everything else: it is already a dependency, it has SQL for migrations and admin, it has multi-process readers, and FTS5 stays available as a fallback. Turning freed slots into rows (instead of re-serialising a list) lifted re-upserts from 513 to 690/s.

**Arena durability rule.** An arena write must be durable before the catalog commit that references it: `fdatasync` the arena, on macOS `F_FULLFSYNC`, then commit. Otherwise, at open, a catalog that references rows beyond the arena's length marks the namespace for rebuild. The prototype implements the check (`needs_rebuild`), not the fsync, because indexes are derived. The port should fsync arenas once per group commit. That is one fsync per batch, not per note.

**Code size and maintenance (estimates):**
- Python prototypes: (a) 71 lines, (b) 119, (c) 151, (c′) ~150, plus a 36-line vector cache.
- Rust port:
  - (b) ~1.5-2k lines, and it still needs its own vector scan;
  - (c′) ~2.5-3k lines: catalog and migrations ~600, arenas with scan, recovery and compaction ~700, tantivy integration ~300, graph ~600, writer and snapshots ~400;
  - (a) ~1k lines, plus a compaction scheduler and sidecar reconciliation.
- (c′) has three moving parts (SQLite, tantivy, arena files). Two are mature libraries; the arena is append, truncate and compact logic, guarded by the crash test above, which belongs in the conformance suite.

## 3. Concurrency: 1 / 8 / 32 clients

Two models.
- **Threads in one process,** as an `--http` server would run. Every client mixes 90/10 or 50/50 recall and writes, against the 5k-note stores. **These rows are GIL-bound**, so read them as relative, not absolute.
- **Separate processes:** N reader processes plus 1 writer process on one store. This is real parallelism, the way native threads would behave.

Reader processes, with one writer process writing continuously:

| store | reader procs | reads/s | read p50 / p95 ms | writer notes/s | write p95 ms |
|---|---:|---:|---:|---:|---:|
| (b) SQLite | 1 | 26 | 36 / 83 | 1,744 | 1.1 |
| (b) SQLite | 8 | 183 | 40 / 90 | 1,949 | 1.2 |
| (b) SQLite | 32 | 425 | 71 / 157 | 946 | 1.7 |
| (c) custom | 1 / 8 / 32 | 174 / 1,092 / 3,260 | 5.1 / 7.0 / 9.3 (p50) | 313 / 160 / 72 | 6 / 9 / 15 |
| **(c′) hybrid** | 1 / 8 / 32 | **165 / 1,108 / 3,280** | p95 10 / 13 / 18 | 337 / 160 / **47** | 6 / 10 / 97 |
| (a) LanceDB | 1 | **failed** | reader processes died with `Not found: …/data/….lance` once the writer's `optimize(cleanup_older_than=0)` deleted files that a reader's version still referenced | | |

Threads in one process. Group commit = one writer thread draining up to 32 queued writes per transaction, last write per path wins.

| store | mode | 1 client reads/s · writes/s | 8 clients | 32 clients | write p95 at 32 |
|---|---|---|---|---|---|
| (b) SQLite, 90/10 | direct / group | 45 · 5 / 45 · 5 | 25 · 3 / 25 · 3 | 34 · 5 / 33 · 5 | 45 / 35 ms |
| (c′) hybrid, 90/10 | direct / group | 525 · 61 / 547 · 64 | 712 · 81 / 681 · 78 | 656 · 72 / **1,045 · 117** | 517 / 276 ms |
| (c′) hybrid, 50/50 | direct / group | 203 · 205 / 195 · 198 | 221 · 223 / 242 · 242 | 232 · 220 / **336 · 325** | 233 / 157 ms |
| (a) LanceDB, 50/50 | direct / group | 48 · 47 / 47 · 47 | 59 · 60 / 106 · 108 | 63 · 59 / 135 · 128 | 864 / 487 ms |

Single-writer batching, measured directly (`batch`, notes/s by notes per transaction, 1 / 8 / 32):
- SQLite: 2,943 / 4,692 / 5,915;
- LanceDB: 133 / 540 / 713;
- custom and hybrid: flat at ~860-870.

Hybrid and custom do not fsync per commit, and their per-chunk work (tantivy documents, the vector copy) dominates, so batching has nothing to amortize.

What the numbers say:

- **Readers scale with processes for the hybrid**, from 165 to 3,280 reads/s at p95 18 ms. That is tantivy searchers plus a read-only scan, with no shared lock. SQLite readers scale too (26 → 425/s), but each one pays for FTS5.
- **Readers can starve the writer.** At 32 reader processes on 18 cores, the hybrid's writer fell from 337 to 47 notes/s. The writer competes for CPU (tantivy indexing, the arena copy), not for a lock: SQLite's writer, whose readers mostly wait on FTS5 I/O, kept ~950/s. The design therefore runs **one writer thread at elevated priority, and a bounded reader pool of at most cores − 2**, not one OS process per client.
- **Group commit helps where commits cost something.** It gave 2× for SQLite and 5× for LanceDB in single-writer batching, and +60% for the hybrid at 32 threads (GIL-bound). It also keeps agents' writes from contending: one queue and one writer, so no `SQLITE_BUSY` retries. With durable arenas (one fsync per batch, per the arena rule), batching starts to pay for the hybrid too.
- **stdio clients:** today every stdio client is its own process opening the same files. With in-memory resident tiers (binary codes, graph CSR, tantivy readers), that would duplicate RAM per client and need cross-process cache invalidation. Instead, a stdio launch connects to the running server for that data directory, or starts it (a lock file names the owner). The server owns all writes.

## 4. Graph

Synthetic note graphs were built through today's `SqliteGraphStore.upsert_note_graph`: 3-8 links per note with preferential attachment, and 2 tags per note from a pool of n/50. There were 50 queries, each seeded with 5 notes weighted like retrieval hits. Every PPR variant uses today's semantics: bidirectional edges, weight = confidence × weight, damping 0.85, seeds excluded, note nodes only. Overlap@10 is against PPR iterated to convergence.

| method | 1k notes p50 ms | overlap | 10k p50 | overlap | 100k p50 | overlap | notes |
|---|---:|---:|---:|---:|---:|---:|---|
| today: reload graph + COO PPR, 20 iterations | 19.9 | 1.00 | 208 | 1.00 | 2,705 | 1.00 | the 100k store took 154 s to build through per-note upserts |
| **resident CSR + power iteration, 20 iterations** | **0.21** | **1.00** | **2.0** | **1.00** | **22.3** | **1.00** | CSR built once: 0.02 / 0.18 / 2.3 s (Python); 0.1 / 1.2 / 12 MB |
| resident CSR + local push, eps 1e-4 (pure Python) | 1.5 | 0.60 | 0.74 | 0.80 | 0.90 | 0.80 | 9.1k / 4.1k / 3.9k edge visits |
| resident CSR + local push, eps 1e-5 (pure Python) | 71 | 0.96 | 11.5 | 0.91 | 7.5 | 0.90 | 410k / 67k / 37k edge visits |
| resident CSR + local push, eps 1e-6 (pure Python) | 606 | 1.00 | 592 | 0.99 | 125 | 0.96 | 3.8M / 3.7M / 551k edge visits |
| recursive CTE, 2-hop reach (no ranking) | 0.65 | – | 1.4 | – | 2.2 | – | reaches 900 / 2,200 / 3,000 nodes |
| incremental note update (adjacency dicts) | 1.3 µs | | 1.6 µs | | 2.6 µs | | full CSR rebuild: 2 / 21 / 272 ms |

**Decision:** keep the graph resident and update it per write. **Use power iteration on the resident CSR as the default.** It returns exactly today's ranking (overlap 1.0), so #388's metric parity holds, and it costs 0.2 / 2 / 22 ms at 1k / 10k / 100k notes in scipy, which is already native. That is 95-120× faster than today, and it removes the reload that grew with the vault (#387).

Local push only pays at team scale, and only at small eps. At eps 1e-6 it touches 551k edges at 100k notes (an estimated 2-5 ms native, against 22 ms for power iteration) with overlap 0.96. At the eps where it is cheapest, overlap is 0.8-0.9, so it changes results.

Recursive CTEs give reach, not ranking. They are useful for `graph_query`'s bounded k-hop, not for PPR.

### Graph structure for more than PPR (#395)

- **Nodes:** dense `u32` ids, a kind byte (source, chunk, entity, tag), the namespace, and the content id of the source.
- **Edges:** two CSRs, out and in. Each entry holds `(dst u32, rel u16, weight f32, valid_from, valid_to)`, with the dates as u32 day numbers, about 16 B per directed edge. At 100k notes and 750k edges that is ~24 MB.
- **Writes:** each write lands in a per-node delta, a small vector of added edges plus a tombstone bitset. A source write touches its own out-delta and its targets' in-deltas, which is O(degree): 1-3 µs in Python.
- **Merges:** a background merge folds the deltas into new CSR arrays once they exceed ~5% of edges, then swaps them in with an atomic pointer (RCU). Readers never take a lock. A full rebuild takes 272 ms at 100k in Python.
- **PPR** (power iteration, or push) reads the CSR plus the deltas. Bitemporal gates (`as_of`, `max_chapter`) are edge filters inside the loop, so a time-travel query never reloads the graph.
- **Offline analytics** run on the immutable snapshot taken at the last merge:
  - community detection (Leiden or Louvain);
  - PageRank and approximate betweenness;
  - bidirectional BFS and Dijkstra paths;
  - link prediction (common neighbours, Adamic-Adar, PPR).

  Incremental refresh:
  - recompute only the communities whose members changed;
  - warm-start PageRank from the last vector;
  - invalidate the cached link scores of touched nodes.

  The results are stored as derived node and edge attributes in the catalog, tagged with their snapshot generation.
- Edges arrive from adapters as refs (`source:<id>`, `entity:<label>`, `tag:<label>`), so code import and call edges and chat reply-to edges fit without a schema change.

## 5. Hot/cold tiering (2M vectors, 768-d)

Each configuration runs in a fresh process. The f32 arena is written with `F_NOCACHE`, so it starts outside the page cache. "Cold" reads go through `F_NOCACHE` `pread`, one at a time: 75-130 µs per 3 KB row on this SSD. RSS is measured above the process baseline, so the binary rows include faiss's own footprint.

| configuration | RSS after load | RSS after 200 queries | p50 ms | p95 ms | rec10 vs f32-768 |
|---|---:|---:|---:|---:|---:|
| f32 resident, exact scan | 5,859 MB | 5,890 MB | 56.1 | 59.7 | 1.000 |
| int8 resident → f32 top-50, warm | 1,465 MB | 1,663 MB | 42.1 | 46.5 | 0.999 |
| int8 resident → f32 top-50, cold | 1,465 MB | 1,511 MB | 47.6 | 51.9 | 0.999 |
| int8-256 resident → f32-768 top-100, warm | 488 MB | 828 MB | 23.3 | 27.3 | 0.940 |
| int8-256 resident → f32-768 top-100, cold | 488 MB | 535 MB | 31.1 | 34.9 | 0.940 |
| **binary resident → int8 top-1000 (mmap) → f32 top-50, warm** | **386 MB** | 1,774 MB | **5.4** | 5.8 | **0.992** |
| **binary resident → int8 top-1000 (mmap) → f32 top-50, cold f32** | **386 MB** | 1,622 MB | 8.8 | 9.7 | 0.992 |
| f32 mmap'd, not preloaded, scanned (first 5 queries) | 0 | 5,890 MB | 58.6 | **4,114** | 1.000 |

What the numbers say:

- **The scan tier must be resident.** Scanning an mmap'd f32 arena costs 4.1 s on first touch, and the whole file is paged in anyway.
- **Binary hot is the smallest floor and the fastest.** Under steady random queries, the warm int8 rows it touches page in, so RSS climbs to ~1.6-1.8 GB at 2M. That is the same order as int8-resident, but the pages are page cache, evictable under memory pressure. Binary buys latency and graceful degradation; 192 MB of codes is the floor, not the steady state.
- **Cold f32 rescoring costs 3.4 ms for 50 serial reads.** Issue the 50 reads in parallel (a small I/O pool, or `F_RDADVISE` / `madvise(WILLNEED)` on the candidate rows) to bring it close to warm.
- At personal scale (≤ 500k vectors) all of this fits in < 500 MB, so tiering only matters for teams.
- Recency and memory-type priority (#389 §2) fall out of the OS page cache: recently queried rows stay warm. If needed, `mlock` the binary codes and the slot table, and `madvise` hot namespaces.

## 6. Search pipeline: cost per stage

ONNX models ran through fastembed with default threads (all cores). Sparse postings search is numpy over 250k chunks, built from 256 encoded chunks replicated, so term statistics are kept.

| stage | model / engine | p50 ms | note |
|---|---|---:|---|
| query embedding | embeddinggemma-300m | 7.3 | the floor of every recall |
| document embedding (write path) | embeddinggemma-300m | 28.2 per chunk | why ingest is ~7 notes/s |
| BM25 top-50, 50k notes (262k chunks) | **tantivy** | **3.2** | p95 5.6 |
| BM25 top-50, 50k notes | SQLite FTS5 | 84 | 9.8 with stopwords removed |
| dense int8 scan top-50, 288k slots | simsimd, 1 thread, via Python | 6.1 | the three-stage binary path is ~1 ms at this size (vector table) |
| sparse query encode | bm25 / bm42 / opensearch-v3 (doc-only) | 0.005 / 0.016 / 0.016 | tokenizer-side query |
| sparse query encode | miniCOIL / SPLADE++ | 1.7 / 5.2 | |
| sparse document encode (write path) | bm42 / miniCOIL / SPLADE++ / opensearch-v3 | 4.2 / 7.9 / 28.9 / 34.9 per chunk | SPLADE and opensearch double the write cost (165-207 terms per chunk) |
| sparse postings search, 250k chunks | numpy accumulate | 0.6-2.2 | SPLADE is the slowest (31 query terms) |
| fusion (RRF, 2 × 50) | – | 0.004 | |
| graph PPR (resident CSR, power iteration) | scipy | 0.2 / 2.0 / 22 | 1k / 10k / 100k notes |
| cross-encoder rerank top-50 | jina-v1-tiny / MiniLM-L6 / jina-v1-turbo (default) / bge-v2-m3-int8 | 213 / 254 / 308 / 3,276 | |
| late interaction top-50, docs encoded at query time | mxbai-edge-17m / colbert-small / LateOn | 144 / 478 / 1,768 | |
| late interaction top-50, doc vectors cached | mxbai-edge-17m / colbert-small / LateOn | **1.8 / 3.6 / 8.6** | cache: 17 / 31 / 46 KB per chunk (f16), i.e. 4.5-12 GB at 262k chunks |

**Default pipeline per query shape.** Router and SPLADE quality are #390 and #391; costs are from this table.
- **Default recall:** embed + BM25 + three-stage dense → RRF → metadata. ~12 ms.
- **Multi-hop / "via" queries:** + PPR on the resident graph. +2 ms at 10k notes.
- **Precision mode (opt-in):** + cached late-interaction rerank of the top-50. +2-9 ms, and the cache is a storage cost, see "Open questions".
- **Vocabulary mismatch (opt-in, #391):** + learned-sparse postings. +2-7 ms per query, but +8-35 ms per chunk at write time.
- **Cross-encoder:** an explicit tool option only. 213-308 ms is 20× the whole default pipeline.

## The recommended design in detail

**Layout (per data directory, one server owns it):**

```
catalog.db                SQLite, WAL. namespaces, grants, sources, chunks (content id, span, text, meta),
                          edges, events (signed memory log), manifest (arena lengths and generations,
                          model ids, format version), free slots, dirty marks, used confirm tokens
ns/<id>/vec.b1            binary codes (hot, resident; mlock optional)
ns/<id>/vec.i8            int8 rows (warm, mmap)
ns/<id>/vec.f32           f32 rows (cold, mmap)
ns/<id>/bm25/             tantivy index
ns/<id>/sparse.post       learned-sparse postings, when enabled
ns/<id>/graph.csr         persisted CSR snapshot (optional; rebuildable from edges)
audit.jsonl               append-only, fsync per entry (or audit events in the log)
```

**Write path (one writer thread; group commit of ≤ 32 writes or ≤ 2 ms):**
1. The adapter turns a source or memory event into chunks, edges, meta and a source date. Embedding happens here, off the writer, because it is the costly part.
2. The writer drains the queue and appends rows to the arenas. Slots are local, `arena_len + i`. Then it calls `fdatasync` on the arenas, once per batch.
3. One catalog transaction:
   - replace chunks, edges and meta for each source;
   - free the old slots;
   - set the dirty marks;
   - append the event rows;
   - set each namespace's `arena_len`.

   **The commit is the commit point.**
4. Publish:
   - update the resident binary codes, the slot table and the graph deltas (RCU swap);
   - add tantivy documents;
   - commit tantivy every 64 writes or 1 s, then clear the dirty marks.

**Recovery at open:**
- truncate each arena to its manifest length;
- if an arena is shorter than its manifest, rebuild that namespace (re-embed only the sources whose slots are missing);
- re-feed tantivy every dirty source from the catalog's chunk text.

The vault is not re-read on recovery.

**Read path:**
1. Resolve the principal to its readable namespaces.
2. Per namespace, run binary Hamming (sharded above ~500k vectors) → int8 top-1,000 → f32 top-50, and tantivy BM25 top-50, in parallel.
3. RRF across all candidates, then PPR when the query is gated.
4. Fetch hit metadata with one indexed catalog query.

**Maintenance:**
- Compact a namespace's arenas when dead slots pass 25%: write new arena files, then switch the manifest generation in one transaction.
- tantivy merges its segments itself.
- Nothing runs on a timer that a query has to wait for; the compaction stalls measured on LanceDB do not exist in this design.

**Startup:**
- open the catalog;
- mmap the arenas;
- read the binary codes (192 MB at 2M, ~50 ms) and the slot table;
- open tantivy;
- load the CSR snapshot.

Native estimate: tens of ms at 50k notes, with no model load until the first query.

## Sources are adapters, not Markdown

Markdown is the first source. One adapter per source type turns an item into chunks, edges, metadata and a source date. The store never parses Markdown.

| field | meaning | Markdown | code (later) | chat log (later) |
|---|---|---|---|---|
| `source_id` | stable id, unique per namespace | vault-relative path | repo path | session id |
| `source_kind` | adapter name | `md` | `code` | `chat` |
| `source_date` | when the content happened | frontmatter date, else mtime | commit date | session date |
| `version` | change detector | content hash | blob sha | last turn id |
| `chunks[]` | text, span, `chunk_kind`, content id (BLAKE3) | sections / turn chunks | tree-sitter function or class | one per round |
| `edges[]` | `(dst_ref, rel, weight, valid_from, valid_to)` | wikilinks, tags, relations, supersedes | imports, calls | reply-to, mentions |
| `meta{}` | typed fields for ranking and filters | type, confidence, ttl, superseded_by | language, symbol | speaker, agent |

The Markdown adapter owns wikilink resolution, including today's zk title links against Obsidian filename links. The graph only sees resolved refs. The per-hit metadata that today costs ~10 ms of YAML parsing per recall (#387) becomes `meta{}` columns, read with the hit.

## Namespaces, scoping and auth

- Every row and arena belongs to a `namespace` (u32): a user's vault, a team vault, or an agent's scratch space. Each namespace carries a replication policy: `private`, `shared:<team>` or `public`.
- A client token maps to a principal, and a principal to `(namespace, read|write)` grants, resolved once per request. A query names its namespaces, and the server rejects any it may not read. There is no "all".
- **Isolation is physical.** Each namespace has its own vector arena, its own tantivy index and its own graph partition, so a query only touches arenas it may read. A forgotten filter cannot leak rows, and scoped search is exact and faster.
- Cross-namespace recall (a user plus their team) scans each granted namespace and fuses the results with RRF.
- Writes to a shared namespace go through the single writer with group commit. The writing agent and session are recorded in `meta{}` and in the event's author key.

## Constraints from p2p memory (#397)

Decentralized memory is not built here, but the design must not block it. These are constraints on the port:

1. **Memory writes are an append-only signed event log.** Each event (capture, checkpoint, supersede, dream card, relation) carries the author key, namespace, hybrid logical clock and content hash, plus a signature. Notes and every index materialize from the vault plus the log, so dream relations stop being state that only lives in `graph.db`. The `events` table sits in the catalog and commits in the same transaction as the rows it produces.
2. **Content-addressed ids (BLAKE3)** for chunks and blobs. Arena slots are a local physical address, mapped from the content id in the catalog. Slots never leave the peer.
3. **A namespace on every row, with a replication policy.** `private` never leaves the device or agent; `shared:<team>` replicates to its members; `public` is a read-only feed. Per-namespace arenas and indexes make selective subscription a matter of files, not filters.
4. **Indexes are per-peer, derived, and never synced.** What replicates is sources and events. Each peer builds its own arenas, tantivy, sparse postings and graph. Embeddings may be shared only between identical model ids, keyed by `(content id, model id)`, with spot-check recompute on receipt. Otherwise the peer re-embeds locally.

None of these changes a measured cost. Hashing a chunk with BLAKE3 is negligible next to its 28 ms embedding, and an event row is one more insert in the same transaction.

## Rejected options

| option | why not | numbers |
|---|---|---|
| (a) LanceDB as the store, even with compaction | Write throughput and stalls; RSS; needs a sidecar, with drift; cross-process readers broke after cleanup; its FTS and vector scan are slower than tantivy plus an exact binary scan | 38 notes/s at 50k; 1.2 s p50 / 2.7 s max compaction every 100 writes; 5 GB ingest RSS; query 46 ms; 1 drift in 20 kills; reader processes died with `Not found` data files |
| (b) everything in one SQLite file | FTS5 has no top-k pruning; vector BLOBs make startup O(n) | BM25 84 ms (9.8 without stopwords) against tantivy's 3.2 at 50k notes; store query 200 ms; open 449 ms at 262k chunks. Its catalog-and-transaction model is kept. |
| (c) custom with LMDB as the manifest | Works, but adds a dependency where SQLite already exists, with no SQL for migrations or admin. redb and fjall have no Python bindings, so they were not measured; same argument. | Same speed and crash safety as (c′): 915 vs 847 notes/s, 0 partial in 10 kills each |
| HNSW (usearch, hnswlib, faiss) | RAM, build time, insert cost, no or weak delete, recall sags at 2M and after churn, no exact scoping | 2.7-9.1 GB and 55-154 s at 2M; 0.3-2.7 ms per insert; recall 0.79-0.97 at 2M; filtered recall 0.58-0.85 |
| IVF-PQ (faiss, LanceDB) | Recall without refine is too low; refine brings back the f32 RAM | 0.61-0.72 recall without refine; 0.95 with refine at 6.4 GB |
| RaBitQ | Equal recall to binary codes once refined, but slower and faiss-only | 7.5 ms vs 5.0 ms at 2M |
| 256-d Matryoshka for scoring | Changes the ranking; no memory win over binary codes | rec10_768 0.68 / 0.60 / 0.50 |
| mmap'd f32 as the scan tier | First-touch cost | 4.1 s first query at 2M |
| Local push PPR as the default | Changes results at the eps where it is cheap | overlap 0.80-0.90 at eps 1e-4/1e-5 |
| Recursive CTE expansion | Reach, not ranking | 2.2 ms at 100k for unranked 2-hop reach |
| Kuzu or another embedded graph DB (not measured) | A second engine and query language for a graph that fits in ~24 MB at 100k notes; PPR and analytics run on a CSR snapshot either way | – |
| Redis / Dragonfly (not measured) | A daemon and a network hop for data that is microseconds away in-process; RAM-only with snapshot persistence; built for multi-tenant QPS, which one server process does not need | The whole default query, minus the embedding, is ~5 ms in-process |
| ScaNN, DiskANN (not run) | ScaNN: Linux-only wheels, TF-centric. DiskANN: built for data larger than RAM; alaya's hot tier is 192 MB at 2M | – |
| Cross-encoder rerank by default | CPU cost | 213-308 ms per query for the top-50 |
| Learned sparse by default | Write-time cost; quality is #391 | SPLADE / opensearch: 29-35 ms per chunk, as much as the dense embedding |
| One process per stdio client on shared files | Duplicate resident tiers and cache invalidation; readers starve the writer | 32 reader procs cut the hybrid writer from 337 to 47 notes/s |

## Open questions

1. **Answer-accuracy parity, not run.** #389 asks for LongMemEval `evidence_hit_all` and a LoCoMo holdout check. The three-stage scan has recall@10 0.998-0.999 against exact f32 at alaya's scale, and resident PPR matches today's ranking exactly, so parity is expected. It still has to be shown in #388's conformance run, together with the 256-d question if anyone wants truncation.
2. **2M recall on real data.** Synthetic children are pessimistic for binary codes and HNSW. Re-measure on a real multi-million-chunk corpus once #381 turn chunks exist.
3. **Cold-tier I/O.** 50 serial `pread`s add 3.4 ms. Measure parallel reads and `F_RDADVISE` in Rust.
4. **Late-interaction cache size.** 17-46 KB per chunk in f16 means 4.5-12 GB at 262k chunks. Options: token pooling, int8 or binary residuals, or caching only a hot subset.
5. **Learned-sparse postings.** tantivy with custom term weights, or a small postings arena of our own. #391 decides whether it ships at all.
6. **PPR at team scale.** Power iteration at 100k notes is 22 ms. Is local push at eps 1e-6 (overlap 0.96) acceptable there, or should power iteration be restricted to the seeds' k-hop subgraph?
7. **Group-commit window.** 2 ms or 32 writes is a guess. Tune it once arenas fsync per batch.
8. **Arena fsync cost on macOS** (`F_FULLFSYNC`) once per batch, against detect-and-rebuild only.
9. **Event-log compaction and tombstones** for p2p deletion (#397): what "forget" means for events already replicated.
10. Windows: mmap and fsync semantics were not tested.

## Reproduce

```bash
export ALAYA_DESIGN_WORK=/tmp/alaya-design      # data, stores, results (several GB at 2M; delete afterwards)
DEPS="--with usearch --with faiss-cpu --with hnswlib --with tantivy --with scipy --with lmdb --with simsimd"
R="uv run --no-sync $DEPS python -m tests.eval.design"
$R.embed_corpus --n 50000                        # ~25 min; needs tests/eval/longmemeval/data/ (or ALAYA_LME_DATA)
$R.bench_vectors --n 50000 --dim 768             # also --n 500000 / 2000000, --dim 256, --base 12500 (calibration)
$R.bench_store ingest --store hybrid --notes 50000   # stores: sqlite, custom, hybrid, lance; also --notes 5000
$R.bench_store crash --store hybrid --trials 10
$R.bench_store batch --store sqlite
$R.bench_store concurrency --store hybrid        # threads in one process (GIL-bound)
$R.bench_store procs --store hybrid              # reader processes + 1 writer
$R.bench_graph --sizes 1000,10000,100000
$R.bench_tiering --n 2000000
$R.bench_pipeline --notes 50000                  # downloads the sparse, rerank and late-interaction models
$R.report                                        # every table, from the JSONL results
```

Benchmark-only dependencies come in through `uv run --with`. Runtime dependencies are unchanged.
