# Storage and retrieval design (#389)

**This is the spec for the Rust port (#388).** Measured on alaya `main` (`ed886d4`), 2026-12-26: Apple M5 Pro (18 cores, 64 GB, macOS 26), Python 3.12, numpy 2.5 (Accelerate), faiss-cpu 1.16, usearch 2.26, simsimd 6.5, hnswlib 0.8, lancedb 0.42.1, tantivy-py 0.27, py-lmdb, SQLite 3.53. Embedder: `embeddinggemma-300m` (768-d). The scripts are in `tests/eval/design/`, and every table can be reproduced (see the end). Nothing in `src/` changed.

## The recommendation

The decision rule was "best", not "good enough". Three use cases set the requirements: one user, many concurrent agents, and users with agents in one server.

| component | recommended | the number that decides it |
|---|---|---|
| Source of truth | The vault, plus a small set of non-note records that must be made durable (see "What is not a note") | Every index is derived. The worst case is a rebuild, and the only expensive part of a rebuild is re-embedding (30 ms per chunk). |
| Durable index store | **Hybrid (c) + (b).** One SQLite file (WAL, one transaction per source write) holds metadata, the manifest, edges and chunk text. Vectors live in mmap'd arenas next to it. BM25 and sparse postings live in tantivy. | Writes: 2,100 notes/s for (b), 915/s for (c), 38/s for LanceDB at 50k notes. BM25 top-50 at 50k notes: tantivy {{TANTIVY50}} ms, FTS5 {{FTS50}} ms. Crash: 0 torn notes for (b) and (c) in {{CRASHN}} kills; LanceDB plus its sidecar drifted in {{LANCEDRIFT}}. |
| Vector index | **Exact, no ANN.** A 1-bit sign-code Hamming scan over the namespace, then the top-1,000 rescored with f32 (int8 for budget mode). Sharded across cores above ~500k vectors. | 768-d: 0.30 ms at 50k (real data, recall@10 0.998), 1.7 ms at 500k (0.998), 4.9 ms at 2M (0.993), single thread. HNSW: 9 GB and 154 s to build at 2M, and recall falls to 0.82 (usearch). |
| Quantization and dims | Keep 768-d for scoring. Hot tier: binary codes, 96 B/vector. Do not truncate to 256-d for final scores. | 256-d Matryoshka keeps only 0.68 / 0.60 / 0.50 of the 768-d top-10 at 50k / 500k / 2M. 256-d candidates rescored at 768-d recover 0.999 / 0.992 / 0.978. |
| Tiering | Hot (resident): binary codes, the graph CSR, tantivy's term dictionaries. Warm (mmap, OS-managed): f32 rows for rescoring. Cold: chunk text in SQLite, or the source itself. | 2M vectors: {{TIERRSS}} |
| Graph | A resident CSR plus per-node deltas, updated per write. Local push PPR at query time; snapshots for offline analytics (#395). | 100k notes: today 7.2 s per multi-hop query, resident CSR plus power iteration {{CSR100K}} ms, local push (eps 1e-5) 20 ms in pure Python, with {{PUSHVISITS}} edge visits (well under 1 ms native). |
| Concurrency | One server process per data directory. One writer thread with group commit. Lock-free readers on snapshots. stdio clients attach to the server, not to the files. | Group commit: {{BATCHGAIN}}. Reader processes scale {{PROCSCALE}}. |
| Scoping | A namespace (u32) on every row. Per-namespace vector arenas and BM25 indexes. Tokens map to principals, and principals map to namespaces with read or write rights. | A namespace holding 1% of 2M vectors: exact scan of its own arena 0.53 ms with recall 1.0; a global HNSW with a filter, 1.1 ms with recall 0.85. |
| Search pipeline | Default: dense + BM25 → RRF → top-50, then graph expansion when gated. A cross-encoder runs only on demand. Late interaction runs with cached document vectors. | Per query: embed 7-13 ms; BM25 plus dense under 3 ms at 50k notes. A cross-encoder over the top-50 costs 335-790 ms on CPU, so it cannot be a default. |

{{BUDGET}}

## What alaya must serve

- **One user:** 1k-50k notes, up to ~1M vectors with turn chunks (#381). Startup in milliseconds (stdio MCP, the #386 prompt hook). Small RSS.
- **Many agents:** concurrent recall plus checkpoint/capture/dream writes through one server process. Agents write far more often than a person edits.
- **Users with agents (teams):** 100k+ notes and several million vectors in one server. A user must never read another user's memory. One process with `--http` serves everyone.
- **Format-agnostic sources.** Markdown is the first source, not the only one: code, PDFs and docs, chat logs and agent memory follow. Nothing below assumes Markdown (see "Sources are adapters").

### What is not a note (needs real durability)

The vault is the source of truth, so the indexes may be rebuilt at any time. I checked what alaya writes outside notes today:

| file / state | rebuildable from the vault? | what the port does |
|---|---|---|
| LanceDB table, `sparse.db`, `graph.db` note edges, `late_vectors.db`, `index_state.json`, `index_format` and sparse markers | yes (derived or cache) | Everything goes in the one derived store. The format/model markers live in its manifest, so they commit atomically with the data they describe. |
| **Relations written by dream/consolidate** (`consolidate.py` → `graph_store.add_relations`) | **no.** They exist only in `graph.db`. (`graph_add_relations` writes frontmatter too, so its relations are safe.) | Write them into the source note's frontmatter (`relations:`), as `graph_add_relations` does. Then the graph is fully derived. |
| `audit.jsonl` (two-phase confirm audit trail) | no | Keep it outside the derived store, as an append-only log with fsync per entry. It is a record, not an index. |
| Confirm-token single-use set (`confirm._used`) | in memory only | A token can be replayed after a restart within its 60 s TTL. Persist used signatures in the store with their expiry (tiny), or accept and document the gap. |
| Task ledger | yes: notes under `tasks/`, plus `.ledger.lock` | Unchanged. In the port the ledger lock becomes the writer thread. |
| Embeddings | yes, but costly (30 ms/chunk, `embed_corpus.py`) | They are the only expensive derived data, so the vector arena must survive crashes. It does, in (b) and (c) (see crash results). |

## Methodology and caveats

- **Data.** 50,000 real LongMemEval-S chunks (one conversation round each, ≤1,000 chars), embedded with alaya's own `embed_chunks` (`embed_corpus.py`, 33 chunks/s on this machine). Queries are the 500 real LongMemEval questions, embedded with `embed_query`. Corpora above 50k are grown from the real vectors: each synthetic vector is a real one perturbed in the corpus's own PCA basis, with the noise calibrated so that a child is as close to its parent as real chunks are to their nearest neighbour (`common.synthetic`). Calibration check: a 50k corpus grown from only 12.5k real rows gives binary→f32@400 recall 0.997 and HNSW recall 0.990, against 0.998 and 0.993 on 50k real rows. At 2M, though, every real vector has ~40 near-duplicate children, which is harder for ANN and binary codes than real data probably is. Treat the 2M recall figures as pessimistic.
- **Python drives native code.** Every scan, index and store is a native library (Accelerate BLAS, simsimd NEON kernels, faiss, usearch, hnswlib, Lance, tantivy, SQLite, LMDB). Python adds ~5-50 µs per call, which matters only for sub-millisecond rows. Two kinds of row are *Python-bound* and are marked: the local-push graph loop and the in-process thread concurrency runs (GIL). For those, the doc reports operation counts or process-parallel runs too.
- **Latency is one query on one thread** unless a row says otherwise. ANN builds use all 18 cores.
- **Recall@10** is against exact f32 at the same dimension. `rec10_768` is against exact f32 at 768-d.
- **Crash tests** use `kill -9` mid-write, which is a process crash, not power loss. SQLite ran with `synchronous=NORMAL` in WAL mode, which survives process crashes but can lose the last commits on power loss. LMDB ran with `sync=False`, which has the same property. macOS `fsync` is not `F_FULLFSYNC`. Power-loss durability for derived data is unnecessary, since rebuilding is always possible. The audit log is the exception.
- Not run: ScaNN (no macOS wheel; Linux only), DiskANN (no maintained macOS Python package, and it exists to serve data larger than RAM, which alaya does not have), Kuzu, Redis/Dragonfly (reasons under "Rejected").

## 1. Vector search

### 768-d (the production dimension)

p50 ms on one thread. Recall@10 against exact f32. RAM is the index's own footprint (codes, graph, or vectors). Insert/delete are per single vector on a built index. 50k is real data; 500k and 2M are grown from it.

| method | 50k p50 | 50k rec | 500k p50 | 500k rec | 2M p50 | 2M rec | RAM @2M | build @2M | insert | delete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact f32 (Accelerate) | 1.42 | 0.999 | 14.8 | 1.000 | 57.8 | 1.000 | 6.1 GB | 0 | O(1) | O(1) |
| exact int8 (simsimd) | 1.06 | 0.993 | 10.8 | 0.990 | 44.7 | 0.987 | 1.5 GB | 2.6 s quantize | O(1) | O(1) |
| int8 → f32 rescore top-50 | 1.07 | 0.998 | 10.9 | 1.000 | 44.8 | 1.000 | 1.5 GB + f32 warm | – | O(1) | O(1) |
| exact int8, 8 threads (sharded) | 0.39 | 0.992 | 2.33 | 0.990 | 9.32 | 0.987 | 1.5 GB | – | O(1) | O(1) |
| **binary Hamming → f32 rescore top-400** | **0.30** | **0.998** | **1.28** | **0.993** | **4.48** | 0.973 | **192 MB** + f32 warm | – | O(1) | O(1) |
| **binary Hamming → f32 rescore top-1000** | 0.55 | 0.999 | 1.68 | 0.998 | 4.90 | **0.993** | 192 MB + f32 warm | – | O(1) | O(1) |
| binary → int8 rescore top-200 | 0.23 | 0.988 | 1.19 | 0.975 | 4.38 | 0.928 | 192 MB + int8 | – | O(1) | O(1) |
| RaBitQ FastScan (faiss) → f32 refine 200 | 0.28 | 0.998 | 1.97 | 0.998 | 7.56 | 0.996 | 208 MB + f32 | 6.3 s | – | – |
| RaBitQ FastScan, no refine | 0.20 | 0.745 | 1.86 | 0.682 | 7.46 | 0.568 | 208 MB | 6.3 s | – | – |
| HNSW usearch f32 M=16 ef=128 | 0.46 | 0.993 | 0.66 | 0.987 | 0.59 | 0.819 | 9.1 GB | 154 s | 805 µs | 0.6 µs |
| HNSW usearch i8 M=16 ef=128 | 0.16 | 0.930 | 0.30 | 0.912 | 0.26 | 0.791 | 2.7 GB | 55 s | 342 µs | 0.5 µs |
| HNSW usearch i8 ef=64 after 10% delete+reinsert | 0.09 | 0.924 | 0.17 | 0.885 | 0.16 | 0.657 | 2.7 GB | – | – | – |
| HNSW faiss f32 M=32 ef=128 | 0.25 | 0.997 | 0.34 | 0.991 | 0.32 | 0.967 | 6.7 GB | 132 s | 2.7 ms | no (rebuild) |
| HNSW hnswlib f32 M=16 ef=128 | 0.58 | 0.988 | 0.68 | 0.968 | not run | | ≈ usearch f32 | 40 s @500k | 1.4 ms | mark only |
| IVF-PQ faiss (m=96) nprobe=64 | 0.19 | 0.718 | 0.43 | 0.672 | 0.79 | 0.608 | 226 MB | 40 s | – | – |
| IVF-PQ faiss nprobe=64 + f32 refine ×10 | 0.21 | 0.963 | 0.47 | 0.952 | 0.84 | 0.948 | 6.4 GB | 40 s | 92 µs | 2.7 ms |
| LanceDB flat (1 fragment) | 10.8 | 0.998 | 120 | 1.000 | not run | | disk | – | – | – |
| LanceDB IVF_PQ nprobes=20 refine=10 | 2.31 | 0.943 | 2.34 | 0.892 | 3.39 | 0.868 | disk | 16 s | – | – |
| LanceDB IVF_HNSW_SQ nprobes=20 | 1.26 | 0.936 | 1.87 | 0.898 | 2.66 | 0.880 | disk | 48 s | – | – |

### 256-d (Matryoshka truncation of the same vectors)

| method | 50k p50 | 50k rec10_768 | 500k p50 | 500k rec10_768 | 2M p50 | 2M rec10_768 |
|---|---:|---:|---:|---:|---:|---:|
| exact f32 at 256-d (its own rec10 = 1.0) | 0.66 | 0.676 | 6.98 | 0.600 | 27.3 | 0.500 |
| int8-256 scan → f32-768 rescore top-200 | 0.65 | 0.999 | 6.33 | 0.992 | 24.2 | 0.978 |
| int8-256 scan → f32-768 rescore top-400 | 0.70 | 0.999 | 6.51 | 0.998 | 24.1 | 0.992 |
| binary-256 → f32-256 rescore top-1000 (own rec10) | 0.35 | 0.983 | 0.77 | 0.928 | 1.82 | 0.868 |
| HNSW faiss f32-256 M=32 ef=128 (own rec10) | 0.14 | 0.993 | 0.21 | 0.989 | 0.27 | 0.966 |

256-d is not a free 3× saving. It changes a third to a half of the top-10 against 768-d. Whether that costs answer accuracy is a quality question for an `evidence_hit` run, not this ticket. Binary codes at 768-d are 96 B/vector, smaller than int8 at 256-d (256 B), and far more faithful. So truncation buys nothing that binary codes do not already give.

### Namespace-scoped search (users and agents)

One namespace holding 1% of the vectors, randomly spread through the index:

| method | 500k p50 | rec10 | 2M p50 | rec10 |
|---|---:|---:|---:|---:|
| exact f32 over the namespace's own arena | 0.09 | 1.000 | 0.53 | 1.000 |
| faiss HNSW + IDSelector, ef=128 | 0.32 | 0.542 | 0.41 | 0.576 |
| faiss HNSW + IDSelector, ef=512 | 1.07 | 0.827 | 1.10 | 0.851 |

A global ANN index with a filter is both slower and wrong for scoped search. Per-namespace arenas make scoping exact and cheap, and isolation becomes physical.

### Decision

**Exact binary scan with f32 rescoring, no ANN index.**
- It is the fastest exact-quality option up to 500k vectors: 0.3 ms at 50k and 1.3-1.7 ms at 500k on one core.
- It has no build step, O(1) insert and delete (append a code, set a tombstone), no recall decay under churn, and an 8× smaller resident set than int8 (192 MB at 2M).
- Sharding across 4-8 cores keeps 2M under ~2 ms. The sharded int8 row shows the scaling: 44.7 → 9.3 ms on 8 threads.
- Rescore depth is a knob: top-400 suffices to 500k, top-1000 at 2M.

HNSW is the only family that beats it on raw latency at 2M, and it pays for that with:
- 2.7-9 GB of RAM and a 1-2.5 minute build;
- 0.3-2.7 ms per insert;
- no real delete in faiss;
- recall that sags at 2M (0.79-0.97) and after churn (usearch i8: 0.92 → 0.89 at 500k);
- no exact namespace filtering.

IVF-PQ needs a refine pass over full vectors to reach 0.95, which brings back the f32 RAM it was meant to save. **Revisit ANN only if one namespace passes ~10M vectors**: a binary scan of 10M vectors is ~22 ms on one core, ~3-5 ms sharded. At that point usearch (i8, mmap'd) is the candidate, per namespace. RaBitQ is within 1.5× of binary codes with refinement, but it is a faiss-only codec. Plain sign bits plus popcount is ~20 lines of Rust.

## 2. Durable store under per-note writes

Three candidates hold the same data: chunks, vectors, BM25, edges and per-note metadata. Notes are LongMemEval sessions (5.2 chunks per note on average), written one note per call. After the stream, 10% of notes are re-upserted (edits). Query = BM25 top-50 + dense top-50 → RRF → top-10 notes.

- **(a) LanceDB + compaction:**
  - an atomic `merge_insert` per note;
  - native FTS;
  - `optimize(cleanup_older_than=0)` every 100 writes;
  - a sidecar SQLite for edges and metadata, since LanceDB has no relational side.
- **(b) One SQLite file:**
  - WAL, `synchronous=NORMAL`;
  - FTS5 with external content;
  - int8 and f32 vectors as BLOBs;
  - edges and metadata tables;
  - one transaction per note;
  - int8 vectors cached in RAM for the scan, with f32 fetched by rowid for rescoring.
- **(c) Custom:**
  - append-only `vec.i8` / `vec.f32` arenas (mmap'd);
  - LMDB holding the manifest (committed arena length, note → slots, edges, chunk text, dirty marks);
  - tantivy for BM25, committed every 64 notes or 1 s.

  The write order is: append to the arena, then one LMDB transaction (the commit point), then feed tantivy. Recovery truncates each arena to the manifest's length and re-feeds tantivy the notes marked dirty. No hand-rolled WAL.

{{STORE_TABLE}}

{{CRASH_TABLE}}

{{STORE_TEXT}}

## 3. Concurrency: 1 / 8 / 32 clients

{{CONC_TEXT}}

## 4. Graph

Synthetic note graphs built through today's `SqliteGraphStore.upsert_note_graph`: 3-8 links per note with preferential attachment, and 2 tags per note from a pool of n/50. Fifty queries, each seeded with 5 notes weighted like retrieval hits. Every PPR variant uses today's semantics: bidirectional edges, weight = confidence × weight, damping 0.85, seeds excluded, note nodes only. Overlap@10 is against PPR iterated to convergence.

{{GRAPH_TABLE}}

{{GRAPH_TEXT}}

### Graph structure for more than PPR (#395)

The resident graph has to serve query-time local push PPR and offline community detection, centrality, paths and link prediction, with cheap incremental refresh. The structure:

- **Nodes:**
  - dense `u32` ids;
  - a kind byte (source, chunk, entity, tag);
  - the namespace;
  - a source pointer.
- **Edges:** two CSR arrays, out and in, each entry holding `(dst u32, rel u16, weight f32, valid_from/valid_to as u32 day numbers)`. That is ~16 B per directed edge, so 100k notes × 7.5 edges × 2 directions take ~24 MB.
- **Writes:** each write goes into a per-node delta: a small vector of added edges plus a tombstone bitset. A source write touches its own out-delta and its targets' in-deltas, which is O(degree).
- **Merges:** a background merge folds the deltas into fresh CSR arrays once they pass ~5% of edges, then swaps them in with an atomic pointer (RCU). Readers never lock. A full rebuild at 100k notes is a few hundred ms in Python, tens of ms native.
- **Local push PPR** reads the out/in lists of the nodes it touches, plus their deltas. Bitemporal gates (`as_of`, `max_chapter`) are edge filters inside the push loop, so a time-travel query never reloads anything.
- **Offline analytics** run on an immutable snapshot taken at the last merge:
  - community detection (Leiden/Louvain);
  - PageRank and approximate betweenness;
  - bidirectional BFS and Dijkstra paths;
  - link prediction (common neighbours, Adamic-Adar, PPR).

  Incremental refresh:
  - recompute only the communities whose members changed;
  - warm-start PageRank from the last vector;
  - drop the cached link scores of touched nodes.

  Results are stored as derived node and edge attributes in the store, tagged with the snapshot generation they came from.
- Edges come from source adapters as refs (`source:<id>`, `entity:<label>`, `tag:<label>`), so code import and call edges and chat reply-to edges fit without schema change.

## 5. Hot/cold tiering

{{TIER_TABLE}}

{{TIER_TEXT}}

## 6. Search pipeline: cost per stage

{{PIPE_TABLE}}

{{PIPE_TEXT}}

## The recommended design in detail

{{DETAIL}}

## Sources are adapters, not Markdown

Markdown is the first source. One adapter per source type turns an item into chunks, edges, metadata and a source date. The store never parses Markdown.

| field | meaning | Markdown | code (later) | chat log (later) |
|---|---|---|---|---|
| `source_id` | stable id, unique per namespace | vault-relative path | repo path | session id |
| `source_kind` | adapter name | `md` | `code` | `chat` |
| `source_date` | when the content happened | frontmatter date, else mtime | commit date | session date |
| `version` | change detector | mtime + size + hash | blob sha | last turn id |
| `chunks[]` | text, span, `chunk_kind` | sections / turn chunks | tree-sitter function or class | one per round |
| `edges[]` | `(dst_ref, rel, weight, valid_from, valid_to)` | wikilinks, tags, relations, supersedes | imports, calls | reply-to, mentions |
| `meta{}` | typed fields for ranking and filters | type, confidence, ttl, superseded_by | language, symbol | speaker, agent |

Wikilink resolution, and today's zk/Obsidian title-vs-filename differences, belong to the Markdown adapter. The graph only sees resolved refs. Per-hit metadata that today costs ~10 ms of YAML parsing per recall (#387) becomes `meta{}` columns, read with the hit.

## Namespaces, scoping and auth

- Every row and arena belongs to a `namespace` (u32): a user's vault, a team vault, or an agent's scratch space.
- A client token maps to a principal. A principal maps to a set of `(namespace, read|write)` grants, resolved once per request. A query names its namespaces, and the server rejects any it may not read. There is no "all".
- **Physical isolation.** Each namespace has its own vector arena, its own tantivy index and its own graph partition, so a query only ever touches arenas it may read. A missing filter cannot leak rows. Scoped search is also exact and faster (see the namespace table).
- Cross-namespace recall (a user plus their team) scans each granted namespace and fuses the results with RRF.
- Writes to a shared namespace go through the single writer, with group commit. Agent attribution (`agent`, `session`) is `meta{}`.

## Rejected options

{{REJECTED}}

## Open questions

{{OPEN}}

## Reproduce

```bash
export ALAYA_DESIGN_WORK=/tmp/alaya-design                  # data and stores (several GB at 2M)
DEPS="--with usearch --with faiss-cpu --with hnswlib --with tantivy --with scipy --with lmdb --with simsimd"
uv run --no-sync $DEPS python -m tests.eval.design.embed_corpus --n 50000             # ~25 min
uv run --no-sync $DEPS python -m tests.eval.design.bench_vectors --n 500000 --dim 768 # also 50000, 2000000; --dim 256
uv run --no-sync $DEPS python -m tests.eval.design.bench_store ingest --store sqlite --notes 50000
uv run --no-sync $DEPS python -m tests.eval.design.bench_store crash --store custom --trials 10
uv run --no-sync $DEPS python -m tests.eval.design.bench_store batch --store sqlite
uv run --no-sync $DEPS python -m tests.eval.design.bench_store concurrency --store sqlite   # threads
uv run --no-sync $DEPS python -m tests.eval.design.bench_store procs --store sqlite         # processes
uv run --no-sync $DEPS python -m tests.eval.design.bench_graph --sizes 1000,10000,100000
uv run --no-sync $DEPS python -m tests.eval.design.bench_tiering --n 2000000
uv run --no-sync $DEPS python -m tests.eval.design.bench_pipeline --notes 50000
uv run --no-sync $DEPS python -m tests.eval.design.report             # every table, from the JSONL results
```

Benchmark-only dependencies come in through `uv run --with`. Runtime dependencies are unchanged. The LongMemEval data is expected at `tests/eval/longmemeval/data/` (or `ALAYA_LME_DATA`).
