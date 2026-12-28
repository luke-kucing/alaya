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
| Source of truth | The vault, plus an append-only **signed event log** for memory writes. The log is per-device segment files inside the vault (`.alaya/events/<device-id>/`); `private` namespaces keep theirs in the device data dir (review decision). Every index, the catalog included, is derived from those two. | The only costly derivation is embedding: 28 ms per chunk (`bench_pipeline`). A rebuild is safe, just slow. |
| Durable index store | **Hybrid.** One SQLite catalog (WAL, one transaction per write batch) holds sources, chunks, metadata, edges, the manifest, per-namespace dead-slot counts and dirty marks. It is derived and deletable (`synchronous=NORMAL`). Vectors live in append-only arenas beside it. tantivy holds BM25. | **Writes:** 847 notes/s at 50k notes, against 2,303 for all-in-SQLite and 33 for LanceDB with compaction. Embedding caps real ingest at ~7 notes/s anyway. **Query:** 8.6 ms (Python driver), against 200 ms for all-in-SQLite (FTS5) and 46 ms for LanceDB. **Crashes:** 0 torn notes and 0 lost acknowledged writes in 10 kills. LanceDB plus its sidecar drifted after 1 of 20 kills. |
| Vector index | **Exact, no ANN index.** Per namespace: a 1-bit sign-code scan keeps a pool of P1 (calibrated per model, 1,000-4,000), int8 keeps 100, f32 picks the dense top-50 for fusion. See "Top-50 output" in §1. | 768-d, one thread: **0.68 ms at 50k (real data, recall@10 0.999), 1.85 ms at 500k (0.998), 4.96 ms at 2M (0.992).** The best HNSW (faiss M=32) gets 0.51 ms at 2M with recall 0.967, but costs 6.7 GB, a 138 s build, 3.8 ms per insert and no delete. |
| Quantization and dims | Score at 768-d. Never truncate to 256-d for the final score. | 256-d Matryoshka keeps 0.68 / 0.60 / 0.50 of the 768-d top-10 at 50k / 500k / 2M. Binary 768-d codes (96 B) are smaller than int8 256-d (256 B) and far more faithful. |
| Tiering | **Resident:** binary codes plus the int8 arena (mmap'd and prefetched at open), the slot table, the edge blocks of the namespaces in use, tantivy dictionaries. **Cold** (mmap, at most 50 rows read per query): f32 rows. Chunk text stays in SQLite, or in the source. | 2M vectors: the working set is ~1.7 GB (binary + int8), against 5.9 GB for f32 resident, at 5.4 ms per query against 56 ms. A cold int8 tier would cost ~100 ms per query, so it is prefetched. The cold f32 stage adds 3.4 ms with serial SSD reads (8.8 ms against 5.4 ms warm). **Memory is budgeted per device, not per vault** (review decision; table in §5). The latencies predate the three-stage decision and are to be re-measured natively. |
| Graph | Two jobs (review decision). **Ranking:** a resident CSR (out and in) plus per-node deltas, updated per write; **PPR by power iteration** (identical results to today), run on **every query in additive form** (review decision): hybrid's top 7 stay, 3 slots are reserved for graph hits that score ≥ 1.5× the hit they replace. No query-type gate. Measured on HotpotQA, 2WikiMultiHopQA and MuSiQue (`tests/eval/results/2026-12-28-graph-benefit.md`): all-passages@10 +.088 / +.399 / +.054 against hybrid; single-hop controls flat (PopQA +.000, NQ any-gold@10 −.002). See §4 for caveats. **State:** `supersedes` and edge validity, applied to every query at output time. Each namespace owns its edge block; a traversal opens only the caller's readable blocks. Immutable snapshots serve offline analytics (#395). | Per query at 1k / 10k / 100k notes: today 20 / 208 / 2,705 ms; resident CSR plus power iteration **0.21 / 2.0 / 22 ms with overlap@10 = 1.0**. Local push needs eps ≤ 1e-6 to reach 0.96-0.99 overlap; that is 551k edge visits at 100k (pure Python 125 ms; native estimate ~2-5 ms). Power iteration is over the 15 ms budget at 100k (22 ms), so personal vaults (≤ 10k notes, 2 ms) are the target. **State, measured** (`tests/eval/results/2026-12-27-design-tests.md`, branch `eval/399-design-tests`): on 70 LongMemEval-M knowledge-update questions a stale fact outranks the current one in 56%. |
| Concurrency | **One server process per device data directory**, outside any vault, serving all vaults and agent namespaces with one model load. One writer thread with group commit. Reader threads read the writer's in-memory snapshot without locks (unmeasured; #388 gate in §3). stdio clients attach to the server, never to the files. | The reason for one server is duplicated resident tiers and cross-process invalidation. Supporting evidence only: with 1 / 8 / 32 reader processes plus 1 writer, the hybrid's writer falls from 512 writes/s alone to 337 / 160 / 47 (cause not isolated). The 165 / 1,108 / 3,280 reads/s used precomputed query vectors, so they are scan rates; real recall is bounded by the 7.3 ms query embed. Group commit: SQLite 2,943 → 5,915 notes/s (batch 1 → 32), LanceDB 133 → 713. LanceDB reader processes crashed after the writer's compaction with `cleanup_older_than=0`. |
| Scoping | A namespace (u32) on every row, each with a replication policy (`private` / `shared` / `public`). Per-namespace arenas and BM25 indexes. Tokens map to principals; principals map to namespace grants. | One namespace holding 1% of 2M vectors: an exact scan of its own arena takes 0.54 ms with recall 1.0. A global HNSW with a filter takes 1.35 ms with recall 0.85. |
| Ids | Content-addressed (BLAKE3) chunk and blob ids. Arena slots are local and never leave the peer. | Needed for p2p (#397) and for dedup. It changes no measured cost. |
| Search pipeline | Default: dense + BM25 → **today's per-model fusion** (linear, vector weight 0.7 for embeddinggemma, from `models.py`; RRF only where a model sets no weight) → top-50, then additive graph expansion on every query, then an **output stage** (review decision): superseded facts dropped or labelled, near-duplicate chunks removed, results packed into the reader's token budget (counted in the reader's tokenizer), the `degraded` flag carried. One optional rerank ("precision mode"). A cross-encoder runs only on request. No date index (review decision). Not in the first port: today's optional LLM features (hypothetical-document query expansion, LLM-written chunk context, LLM relevance filter); they may return as plugins if a test shows they earn it. | Embed 7.3 ms, BM25 3.2 ms, dense ~1-2 ms, RRF 4 µs, PPR 2-22 ms (~1 ms added by additive expansion, Python). Cross-encoder over the top-50: 213-308 ms. Late interaction with cached vectors: 1.8-8.6 ms. **Token-level rerank** (MaxSim on embeddinggemma's own token states, no second model), 268 questions: all-evidence-in-top-10 0.720 → 0.806 (+0.086 ±0.042) at 4-bit, +0.067 ±0.041 pooled to 20%, 575 ±209 fewer tokens to cover all evidence. At 4-bit on the full token states it costs 84.6 KB per chunk (~8.5 GB per 100k chunks). **Chosen variant (budget test, 2026-12-28):** token states projected to 256-d, 1-bit, pooled to 50%: about 3.5 KB per chunk (~350 MB per 100k chunks), read cold from disk, not held in RAM; all-evidence@10 +0.078 ±0.046 held-out (arm picked on one half of the questions, scored on the other); tokens to cover all evidence 1,553 → 1,022. The 7 KB variant (2-4-bit) gives +0.093 ±0.046; f32 768-d is 670 KB for +0.090 ±0.043; pooling to 10% or cutting to 64-d hurts. Still an optional per-namespace arena, off by default. **Time channel:** only 29 of 127 temporal questions parse by rules; the gain is within noise (+0.024 ±0.034). |

**Per-query budget at 50k notes (~260k chunks), native estimate:**
- query embedding 7.3 ms;
- tantivy BM25 3.2 ms;
- dense three-stage ~1 ms;
- fusion ~0;
- metadata for ~25 hits in one indexed SQLite query: < 1 ms (today ~10 ms of YAML parsing, #387).

That is **~12 ms**. Add ~2 ms for graph expansion (10k-note graph), which now runs on every query in additive form, and ~4 ms for the optional token rerank (estimate; MaxSim itself was 0.16 ms in numpy, native and disk reads unmeasured). Today's compacted recall is 34 ms, and 187-322 ms uncompacted (#387). The embedding is the floor.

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

**Targets for #388's decision gate** (50k notes, warm unless stated):
- recall p50 ≤ 15 ms;
- first recall after a cold start ≤ 1.5 s (review decision): the server waits up to ~1.5 s for the model; if it is not ready, the answer comes from BM25 alone and is marked `degraded` (today 2.8-3.8 s import plus 5.7 s model load);
- idle RSS with the embedder loaded ≤ 1 GB (review decision: the 1 GB build holds, Q4_K_M embedder, see §5; today 2.55 GB peak at 5k notes);
- time to scan 50k files for notes changed while the server was down: number to set in the port (review decision).

The embedder, not the store, sets most of these. The `embeddinggemma-300m` ONNX file is 1.24 GB in fp32, against 587 MB for the whole hybrid store at 50k notes. Its runtime and quantization are part of the stack decision.

### What is not a note (needs real durability)

| state today | rebuildable from the vault? | in the port |
|---|---|---|
| LanceDB table, `sparse.db`, note edges in `graph.db`, `late_vectors.db`, `index_state.json`, the `index_format` and sparse-model markers | yes (derived or cache) | One derived store. Format and model markers live in its manifest and commit atomically with the data they describe. |
| **Dream/consolidate relations** (`consolidate.py` → `graph_store.add_relations`) | **no.** They exist only in `graph.db`. `graph_add_relations` also writes frontmatter, so its relations are safe. | They become **events** in the signed memory log (and frontmatter where a note exists). The graph is then fully derived. |
| `audit.jsonl` (two-phase confirm trail) | no | Kept as an append-only record with fsync per entry. It is not an index. It can become events too. |
| Confirm-token single-use set (`confirm._used`) | no, memory only | Today a token can be replayed after a restart, within its 60 s TTL. The catalog keeps used signatures until they expire. |
| Task ledger | yes: notes under `tasks/`, plus `.ledger.lock` | Unchanged. The writer thread replaces the lock file. |
| Embeddings | yes, but costly: 28 ms per chunk, so ~2 h at 50k notes and ~16 h at 2M vectors | They are the only expensive derived data, so the arenas must survive crashes. They do (see the crash table). **Reuse rule:** a vector is keyed by `(content id, model id)`. A rebuild, a rename, or an edit re-embeds only chunks whose text changed; an edit keeps the slots of unchanged chunks instead of freeing them. |

### Which record wins

- **The note file wins for content.** Users own their Markdown, and zk and Obsidian must keep working, so a hand edit is never overwritten from the log.
- **The log wins only for state with no file home:** dream relations, supersessions on hand-written notes, audit entries, used confirm tokens. A memory write that creates or edits a note writes the file and an event; the file is what the index reads.
- Under p2p (#397) a hand edit is recorded as an "edit observed" event, so peers converge on the file's content.
- **Signing keys:** one key per device (or per server). Each event also records the principal and the agent that wrote it, so agents need no keys of their own. Rotation and revocation are decided in #397.

## Methodology and caveats

- **Data.**
  - 50,000 real LongMemEval-S chunks (one conversation round each, ≤1,000 chars), embedded with alaya's own `embed_chunks` at 33 chunks/s (`embed_corpus.py`).
  - Queries: the 500 real questions, embedded with `embed_query`.
  - Above 50k, the corpus is grown from the real vectors: each child is a real vector perturbed in the corpus's PCA basis. The noise is calibrated so that a child sits as close to its parent as real chunks sit to their nearest neighbour (`common.synthetic`).
  - Calibration: a 50k corpus grown from only 12.5k real rows gives binary→f32@400 recall 0.997 and HNSW recall 0.990, against 0.998 and 0.993 on 50k real rows.
  - At 2M every real vector has ~40 near-duplicate children, which is harder for ANN and binary codes than real data probably is. **Treat 2M recall as pessimistic.**
- **Native code, Python driver.** Every scan, index and store is a native library: Accelerate BLAS, simsimd NEON, faiss, usearch, hnswlib, Lance, tantivy, SQLite, LMDB. Python adds ~5-50 µs per call. Two kinds of row are **Python-bound** and marked as such: the local-push loop, and in-process thread concurrency (GIL). For those the doc also gives operation counts or process-parallel runs. Store query times include ~2-5 ms of Python; for example, the int8 cache scan runs unsharded through Python.
- **Latency** is per query on one thread unless a row says otherwise. ANN builds use all 18 cores. A sequencing bug in the run scripts let some timing jobs overlap: the first 2M vector runs, the first 500k × 256 run, and the first custom and LanceDB ingests. Every affected row was rerun on its own, and the doc uses only the clean reruns. Recall and crash results are unaffected by load.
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
| exact f32 (Accelerate) | 1.42 | 0.999 | 14.8 | 1.000 | 59.4 | 1.000 | 6.1 GB | 0 | O(1) | O(1) |
| exact int8 (simsimd) | 1.05 | 0.993 | 10.6 | 0.990 | 42.4 | 0.987 | 1.5 GB | 2.6 s | O(1) | O(1) |
| exact int8, 8 threads (sharded) | 0.38 | 0.992 | 2.38 | 0.990 | 9.1 | 0.987 | 1.5 GB | – | O(1) | O(1) |
| int8 → f32 rescore top-50 | 1.08 | 0.998 | 10.7 | 1.000 | 42.4 | 1.000 | 1.5 GB + f32 | – | O(1) | O(1) |
| binary → f32 rescore top-400 | 0.29 | 0.998 | 1.42 | 0.993 | 4.50 | 0.973 | 192 MB + f32 | – | O(1) | O(1) |
| binary → f32 rescore top-1000 | 0.53 | 0.999 | 1.75 | 0.998 | 4.92 | 0.993 | 192 MB + f32 | – | O(1) | O(1) |
| **binary top-1000 → int8 top-50 → f32 top-10** | **0.68** | **0.999** | **1.85** | **0.998** | **4.96** | **0.992** | 192 MB codes + 1.5 GB int8 (resident) + f32 cold | – | O(1) | O(1) |
| binary top-2000 → int8 top-50 → f32 top-10 | 1.23 | 0.998 | 2.50 | 1.000 | 5.72 | 0.998 | same | – | O(1) | O(1) |
| RaBitQ FastScan (faiss) → f32 refine top-200 | 0.27 | 0.998 | 1.97 | 0.998 | 7.53 | 0.996 | 208 MB + f32 | 6.2 s | – | – |
| RaBitQ FastScan, no refine | 0.20 | 0.745 | 1.85 | 0.682 | 7.40 | 0.568 | 208 MB | 6.2 s | – | – |
| HNSW faiss f32 M=32 ef=128 | 0.25 | 0.997 | 0.34 | 0.991 | 0.51 | 0.967 | 6.7 GB | 138 s | 3.8 ms | none (rebuild) |
| HNSW usearch f32 M=16 ef=128 | 0.46 | 0.993 | 0.66 | 0.987 | 0.62 | 0.851 | 9.1 GB | 166 s | 0.8 ms | 0.6 µs |
| HNSW usearch i8 M=16 ef=128 | 0.16 | 0.930 | 0.30 | 0.912 | 0.27 | 0.781 | 2.7 GB | 58 s | 0.36 ms | 0.5 µs |
| … same, ef=64, after 10% delete + reinsert | 0.09 | 0.924 | 0.17 | 0.885 | 0.17 | 0.620 | 2.7 GB | – | – | – |
| HNSW hnswlib f32 M=16 ef=128 | 0.58 | 0.988 | 0.68 | 0.968 | not run | | | 40 s @500k | 1.4 ms | mark only |
| IVF-PQ faiss m=96 nprobe=64 | 0.19 | 0.718 | 0.43 | 0.672 | 0.77 | 0.608 | 226 MB | 39 s | – | – |
| IVF-PQ faiss nprobe=64 + f32 refine ×10 | 0.21 | 0.963 | 0.47 | 0.952 | 0.82 | 0.948 | 6.4 GB | 39 s | 93 µs | 2.5 ms |
| LanceDB flat (1 fragment, compacted) | 10.8 | 0.998 | 120 | 1.000 | not run | | disk | – | – | – |
| LanceDB IVF_PQ nprobes=20 refine=10 | 2.31 | 0.943 | 2.34 | 0.892 | 2.32 | 0.861 | disk | 14 s | – | – |
| LanceDB IVF_HNSW_SQ nprobes=20 | 1.26 | 0.936 | 1.87 | 0.898 | 2.60 | 0.870 | disk | 40 s | – | – |

HNSW ef was not swept to matched recall. Even so, the best HNSW row at 2M (faiss, 0.967) still trails the exact three-stage path (0.992), and it needs ~4× the resident memory (6.7 GB against ~1.7 GB of binary plus int8).

### 256-d (Matryoshka truncation of the same vectors)

| method | 50k p50 | rec10_768 | 500k p50 | rec10_768 | 2M p50 | rec10_768 |
|---|---:|---:|---:|---:|---:|---:|
| exact f32 at 256-d (own rec10 = 1.0) | 0.66 | 0.676 | 6.98 | 0.600 | 26.2 | 0.500 |
| int8-256 → f32-768 rescore top-200 | 0.67 | 0.999 | 6.2 | 0.992 | 23.8 | 0.978 |
| int8-256 → f32-768 rescore top-400 | 0.72 | 0.999 | 6.2 | 0.998 | 23.6 | 0.992 |
| binary-256 → f32-256 rescore top-1000 (own rec10) | 0.37 | 0.983 | 0.76 | 0.928 | 1.82 | 0.868 |

Truncating to 256-d changes a third to a half of the top-10. Whether that costs answer accuracy is a quality question (see "Open questions"). What decides it here is that 768-d binary codes are smaller than 256-d int8 and keep the ranking. Truncation buys nothing.

### Namespace-scoped search (users and agents)

One namespace holds 1% of the vectors, spread randomly through the index.

| method | 500k p50 | rec10 | 2M p50 | rec10 |
|---|---:|---:|---:|---:|
| exact f32 over the namespace's own arena | 0.09 | 1.000 | 0.54 | 1.000 |
| faiss HNSW + IDSelector, ef=128 | 0.32 | 0.542 | 0.68 | 0.576 |
| faiss HNSW + IDSelector, ef=512 | 1.07 | 0.827 | 1.35 | 0.851 |

### Decision

**Use an exact three-stage scan per namespace: binary Hamming, then int8, then f32.**
- It is sub-millisecond to 2 ms on one core up to 500k vectors, with recall ≥ 0.998.
- It needs no build, gives O(1) insert and delete (append a code, set a tombstone), and has no recall decay under churn.
- Scoping is exact.
- Above ~500k vectors in one namespace, shard the Hamming scan across cores. The sharded int8 row scales 4.6× on 8 threads, which puts a 2M binary scan at ~1 ms; that figure is an estimate, not measured for binary.

HNSW is the only family that is faster at 2M, and it pays for that with:
- 2.7-9 GB of RAM and a 1-3 minute build;
- 0.4-3.8 ms per insert;
- no delete in faiss;
- recall that sags at 2M and after churn;
- no exact scoping.

IVF-PQ needs a full-vector refine pass to reach 0.95, and that brings back the f32 RAM. RaBitQ matches binary codes once refined, but runs 1.5× slower at 2M and is a faiss-only codec. Plain sign bits plus `popcount` is ~20 lines of Rust.

### Top-50 output (review, `bench_cascade`)

The tables above score a top-10 output. The read path feeds the **dense top-50** into fusion, so the cascade was re-measured at k=50 (`tests/eval/results/2026-12-27-c62475f-cascade-top50.md`; recall only, no timing).
- **Symmetric** means Hamming distance between sign codes, as above.
- **Asymmetric** scores the f32 query against the sign codes of the documents (`q · sign(x)`).

| stage 1 → int8 → f32 top-50 | 50k rec50 | 500k rec50 | 2M rec50 |
|---|---:|---:|---:|
| symmetric 1,000 → 50 (the top-10 settings) | 0.989 | 0.977 | 0.959 |
| symmetric 1,000 → 100 | 0.994 | 0.983 | 0.965 |
| symmetric 4,000 → 100 | 0.999 | 0.997 | 0.994 |
| **asymmetric 1,000 → 100** | **0.999** | **0.999** | **0.997** |
| asymmetric 2,000 → 100 | 0.999 | 1.000 | 0.999 |
| faiss HNSW M=32, ef=128 | 0.979 | 0.962 | not run |
| faiss HNSW M=32, ef=1024 | 0.998 | 0.996 | not run |

- **int8 must keep 2k, not 50.** Keeping 100 recovers everything the stage-1 pool holds; 200 and 400 add nothing.
- **Asymmetric stage 1 matches a pool 4× larger.** Asymmetric 1,000 ≥ symmetric 4,000 at every size. Its scan costs more per row: a 4-bit query costs about 4 popcounts per row, or the scan can use byte lookup tables. Symmetric pays instead in rescoring 4× more int8 rows (~3 MB of random reads at 4,000). Which is cheaper is a native timing question for the port. Both reach ≥ 0.994 at 2M.
- **Pool sizes are calibrated, not fixed.** When an index is built, measure stage-1 and int8 recall on a sample of real queries against exact f32, and size P1 for rec50 ≥ 0.995. A model change (#399) then cannot silently cost recall.
- **HNSW at k=50 needs ef ≈ 1,024 to match**, which erodes its speed advantage; ef=128 loses 2-4% of the top-50.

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
- **(c′) Hybrid:** (c) with SQLite in place of LMDB. Freed slots and dirty marks are rows (in the prototype; the design keeps only a dead-slot count, since slots are never reused), and a recovery check flags an arena that is shorter than its manifest. This is the recommendation.

| store | notes | notes/s | re-upsert/s | disk MB | query p50 / p95 ms | open + first query ms | startup RSS MB | compaction stall |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| (a) LanceDB | 5k | 82 | 58 | 107 | 10.8 / 13.8 | 12 + 21 | 388 | 0.22 s p50 / 0.58 s max every 100 writes |
| (b) SQLite | 5k | 2,633 | 1,895 | 151 | 18.4 / 29.2 | 46 + 8 | 252 | none |
| (c) custom (LMDB) | 5k | 899 | 777 | 165 | 1.2 / 4.1 | 38 + 6 | 216 | none |
| **(c′) hybrid** | 5k | 856 | 723 | 160 | **1.2 / 5.0** | 15 + 6 | 176 | none |
| (a) LanceDB | 50k | **33** | 24 | 1,015 | 46.3 / 47.4 | 2 + 74 | 1,241 (5 GB while ingesting) | **1.2 s p50 / 6.3 s max** |
| (b) SQLite | 50k | 2,303 | 1,687 | 1,450 | **200 / 304** | 449 + 84 | 703 | none |
| (c) custom (LMDB) | 50k | 838 | 433 | 1,706 | 13.8 / 16.1 | 362 + 17 | 1,072 | none |
| **(c′) hybrid** | 50k | 847 | 690 | 1,562 | **8.6 / 10.2** | **131 + 13** | **587** | none |

Crash consistency: `kill -9` at a random point mid-write, then reopen, recover and check, 10 times per store. A note counts as *partial* if its chunks, vectors, BM25 docs and edges disagree. *Lost* means an acknowledged write whose version (a sequence number in the note's metadata) is missing after recovery.

| store | kills | reopen ms | partial notes | lost acked writes (seq-checked run, 10 kills) | cross-store drift | integrity check |
|---|---:|---:|---:|---:|---:|---|
| (a) LanceDB + sidecar | 20 (two runs) | 2-6 | 0 | 0 | **1 orphan note** (Lance committed, sidecar did not), never repaired | fails while the orphan exists |
| (b) SQLite | 10 | 32-37 | 0 | 0 | n/a (one file) | `integrity_check` + FTS5 `integrity-check` pass |
| (c) custom (LMDB) | 10 | 99-124 | 0 | 0 | 0 (tantivy re-fed from dirty marks) | pass |
| (c′) hybrid | 10 | 101-128 | 0 | 0 | 0 | pass |

What the numbers say:

- **Store write speed is not the bottleneck; embedding is.** One note costs ~150 ms of embedding (5.2 chunks × 28 ms). Every store except LanceDB writes 100× faster than that. LanceDB at 50k is 33 notes/s with compaction stalls every 100 writes (1.2 s p50, 6.3 s max), and its ingest RSS reached 5 GB.
- **FTS5 is the weak part of (b).** BM25 top-50 alone at 50k notes takes **84 ms in FTS5 against 3.2 ms in tantivy** (9.8 ms in FTS5 once stopwords are removed; `bench_pipeline`). FTS5 scores every row a query term matches and has no top-k pruning; tantivy uses block-max WAND. FTS5 accounts for 84 of (b)'s 200 ms per query. The rest (the join to notes, fetching f32 BLOBs per candidate, Python) was not broken down. Moving the top-50 into a subquery before the joins did not change the total.
- **Vectors in BLOBs make startup O(n).** (b) has to read every int8 BLOB to rebuild its scan cache: 449 ms at 262k chunks. Arenas are mmap'd, so their open cost is the slot table only. The hybrid's 131 ms is mostly the Python `np.fromfile` copy and the slot-table query; a native mmap removes the copy.
- **Cross-store atomicity matters.** LanceDB cannot hold the graph and metadata, so it needs a second store, and one kill in 20 left the two disagreeing with nothing to reconcile them. In the hybrid, the SQLite transaction is the only commit point. Arenas and tantivy are either truncated to match it or re-fed from it. (That is the prototype as measured. In the reviewed design the commit point is the event-log fsync and the catalog is derived: see "Write path".)
- **(c) and (c′) are equivalent on speed and crash safety.** SQLite wins on everything else: it is already a dependency, it has SQL for migrations and admin, it has multi-process readers, and FTS5 stays available as a fallback. Turning freed slots into rows (instead of re-serialising a list) lifted re-upserts from 433 to 690/s at 50k notes.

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
| (b) SQLite | 0 (writer alone) | – | – | 1,505 | 1.4 |
| (c) custom | 1 / 8 / 32 | 174 / 1,092 / 3,260 | p50 5.1 / 7.0 / 9.3 | 313 / 160 / 72 | 6 / 9 / 15 |
| **(c′) hybrid** | 0 (writer alone) | – | – | 512 | 3.7 |
| **(c′) hybrid** | 1 / 8 / 32 | **165 / 1,108 / 3,280** | p95 10 / 13 / 18 | 337 / 160 / **47** | 6 / 10 / 97 |
| (a) LanceDB | 1 | **failed** | reader processes died with `Not found: …/data/….lance` once the writer's `optimize(cleanup_older_than=0)` deleted files that a reader's version still referenced | | |

The LanceDB failure comes from the benchmark's own choice, `cleanup_older_than=0`. That choice is what keeps the #387 manifest growth away; with a retention window, readers survive but old versions stay on disk. The rejection of LanceDB rests on throughput and compaction stalls, not on this.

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

- **Readers scale with processes for the hybrid**, from 165 to 3,280 reads/s at p95 18 ms. That is tantivy searchers plus a read-only scan, with no shared lock. These reads used precomputed query vectors (`bench_store.py`), so they are scan rates; real recall is bounded by the 7.3 ms query embed. SQLite readers scale too (26 → 425/s), but each one pays for FTS5.
- **Reader processes slow the hybrid's writer, cause unknown.** This is supporting evidence for one server, not the reason (the reason is duplicated resident tiers and cross-process invalidation, in the stdio bullet below). Writer alone: 512 writes/s (50% re-upserts). With 1 / 8 / 32 reader processes: 337 / 160 / 47. It drops a third with a single reader on 18 cores, so it is not simply CPU. Two candidates:
  - readers reloading tantivy every 0.5 s while the writer commits and merges segments;
  - readers re-mmapping the growing f32 arena on every query.

  SQLite's writer held up: 1,505 alone, 1,744-1,949 with 1-8 readers, 946 with 32.

  Reader processes in this benchmark also keep a dense snapshot from open; they never see later vectors. A real cross-process design would need refresh, which costs more. Both points are consistent with **one server process whose reader threads share the writer's in-memory snapshot** (no reload, no re-mmap), not one process per client. Giving the writer priority, and capping the reader pool at cores − 2, are guesses to verify in Rust.
- **"Reader threads do not slow the writer" is unmeasured** (review decision). The thread rows above were GIL-bound. **#388 gate:** native writer throughput with 8 and 32 reader threads must be ≥ 80% of the writer alone.
- **Group commit helps where commits cost something.** It gave 2× for SQLite and 5× for LanceDB in single-writer batching, and +60% for the hybrid at 32 threads (GIL-bound). It also keeps agents' writes from contending: one queue and one writer, so no `SQLITE_BUSY` retries. With durable arenas (one fsync per batch, per the arena rule), batching starts to pay for the hybrid too.
- **stdio clients:** today every stdio client is its own process opening the same files. With in-memory resident tiers (binary codes, graph CSR, tantivy readers), that would duplicate RAM per client and need cross-process cache invalidation. Instead, a stdio launch connects to the running server for that data directory, or starts it (a lock file names the owner). The server owns all writes. The rest of the process model is under "The recommended design in detail".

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

**The graph has two jobs (review decision).** They are judged separately.
1. **Ranking (review decision).** PPR expansion by power iteration on the resident CSR, run on **every query in additive form**, with no query-type gate. Measured (`tests/eval/results/2026-12-28-graph-benefit.md`, branch `eval/389-graph-benefit`) on HotpotQA, 2WikiMultiHopQA and MuSiQue (multi-hop), with NQ and PopQA as single-hop controls. Metric: all-supporting-passages@10 against hybrid, paired 95%.
   - **PPR always:** HotpotQA +.087 ±.020, 2Wiki +.428 ±.031, MuSiQue +.028 ±.026, NQ any-gold@10 −.007 ±.006.
   - **Additive** (keep hybrid's top 7; graph hits fill slots 8-10 only when their score is ≥ 1.5× the hit they replace): HotpotQA +.088 ±.019, 2Wiki +.399 ±.031, MuSiQue +.054 ±.021, PopQA +.000, NQ any-gold@10 −.002 ±.003. NQ all@10 still −.072 ±.018 (redundant answer passages pushed out). About 1 ms added (Python).
   - **Today's gate** (`_ASKS_VIA` in the Python code) fires on 0-19% of questions (56% on MuSiQue) and keeps only +.087 of 2Wiki's +.428.
   - **Decision:** additive on every query (top 7 fixed, 3 reserved slots, threshold 1.5×). PPR by power iteration stays; 1-hop expansion matched it on metrics and is kept as a simplification to revisit.
   - Real hyperlinks beat title-mention links by .029-.042.
   - **Caveats:** closed corpora inflate the gain; pooling all five corpora (4.7× the passages) shrank it by 13-20%; answer accuracy not measured; r and edge type were chosen on all questions, the threshold was cross-fitted. Re-check on a real vault's link structure (Open questions).
2. **State.** Which fact replaced which (`supersedes`) and edge validity. This is a cheap lookup applied to every query at output time: a superseded chunk is dropped or labelled before results are returned. **Measured** (`tests/eval/results/2026-12-27-design-tests.md`, branch `eval/399-design-tests`): on 70 LongMemEval-M knowledge-update questions a stale fact outranks the current one in 56%. A perfect supersession marker changes retrieval little (current@10 +0.042 ±0.046) and a recency boost does not help (+0.057 ±0.055), so the value is in what the reader is shown, not in ranking. The reader-side effect is not yet measured.

**Scale (review decision):** power iteration is 2 ms at 10k notes and 22 ms at 100k, over the 15 ms budget at 100k. Personal vaults (≤ 10k notes) are the target; team-scale graphs are out of scope for now, so local push is not part of the design.

### Graph structure for more than PPR (#395)

- **Nodes:** dense `u32` ids, device-global (not per namespace), a kind byte (source, chunk, entity, tag), the namespace, and the content id of the source.
- **Edges:** two CSRs, out and in. Each entry holds `(dst u32, rel u16, weight f32, valid_from, valid_to)`. **Validity is ordered by the event log's hybrid logical clock, not by day numbers** (review decision): an agent can replace a fact several times in an hour. The two validity fields are u64 event-clock values (`valid_to` = max when open), so an entry is 26 B, padded to 32 B. At 100k notes and 750k edges, in both CSRs, that is ~48 MB (an estimate, not measured; it was ~24 MB with u32 days).
- **Per-namespace edge blocks (review decision):** each namespace owns its own edge block (out and in CSR plus deltas) holding the edges whose source is in that namespace. A traversal takes the caller's readable namespace set as a **required argument**, opens only those blocks, and drops any edge whose destination namespace is not in the set. Edges may cross namespaces (an agent's memory linking to the user's note). Why: traversal cost and memory scale with what the caller can read, a namespace can be dropped or rebuilt alone, and an unreadable namespace's edges are never loaded into the traversal.
- **Edges from the writer (review decision):** for agent memory the write call takes optional relations (`supersedes`, `relates_to`, `about`), and the writing agent declares them. Alaya does no entity extraction and no LLM call at write time.
- **Writes:** each write lands in a per-node delta, a small vector of added edges plus a tombstone bitset. A source write touches its own out-delta and its targets' in-deltas, which is O(degree): 1-3 µs in Python.
- **Merges:** a background merge folds the deltas into new CSR arrays once they exceed ~5% of edges, then swaps them in with an atomic pointer (RCU). Readers never take a lock. A full rebuild takes 272 ms at 100k in Python.
- **PPR** (power iteration) reads the CSR plus the deltas. Bitemporal gates (`as_of`, `max_chapter`) are edge filters inside the loop, so a time-travel query never reloads the graph.
- **Offline analytics** run on the immutable snapshot taken at the last merge:
  - community detection (Leiden or Louvain);
  - PageRank and approximate betweenness;
  - bidirectional BFS and Dijkstra paths;
  - link prediction (common neighbours, Adamic-Adar, PPR).

  Each run is a full recompute on the snapshot. Leiden runs in-process through the MIT-licensed Rust core of graspologic-native (`network_partitions`); igraph is GPL and stays out. **Cut from the spec until #395 needs them (review decision):** incremental community refresh, warm-started PageRank, cached link-score invalidation, and any GNN sidecar.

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
- **Binary hot buys latency, not memory.** Under steady random queries, the int8 rows it rescores page in, so RSS climbs to ~1.6-1.8 GB at 2M: the same as int8-resident. **The real working set is binary codes plus the int8 arena**, about 864 B per vector (1.7 GB at 2M, 430 MB at 500k).
  - If the int8 pages are evicted, or cold after a start, 1,000 cold int8 reads at 75-130 µs each cost ~100 ms per query.
  - So the server **prefetches the int8 arena at open** (`madvise(WILLNEED)` or a sequential read: 1.5 GB at 2M) and treats it as resident.
  - Only the f32 tier is truly cold: 50 rows per query.
  - The 192 MB of codes is the floor, not the steady state.
- **Cold f32 rescoring costs 3.4 ms for 50 serial reads.** Issue the 50 reads in parallel (a small I/O pool, or `F_RDADVISE` / `madvise(WILLNEED)` on the candidate rows) to bring it close to warm.
- At personal scale (≤ 500k vectors) all of this fits in < 500 MB, so tiering only matters for teams.
- Recency and memory-type priority (#389 §2) fall out of the OS page cache: recently queried rows stay warm. **No `mlock` and no per-namespace `madvise` tuning** (review decision): at personal scale everything is loaded at open.
- **The latencies above predate the three-stage decision** (review decision). They rescored 1,000 rows at int8 and 50 at f32; the decision is an asymmetric stage 1, then int8 100, then f32 50. The memory numbers hold; re-measure the latencies natively.

**Memory budget (review decision).** Memory is budgeted per device, not per vault: one server holds the user's vault plus the agent namespaces. At 50k notes (~262k chunks):

| entry | size | status |
|---|---|---|
| embedder | 621 MB RSS (341 MB footprint) at Q4_K_M, the default; 802 MB (434 MB) at Q8_0 | budget test, CPU, machine under outside load; re-measure idle |
| embedding context, one per worker thread | unmeasured | unmeasured |
| binary + int8 vectors | 864 B per vector, ~225 MB | from the table above |
| tantivy readers | unmeasured | unmeasured |
| graph edge blocks | ~48 MB at 100k notes | estimate |

**The memory target is settled (review decision, budget test 2026-12-28).** The ~1 GB budget holds and the 1.5-2 GB build is not needed. The embedder default is **Q4_K_M**. Against fp32 in hybrid search on 268 questions and 233,271 chunks: ev_hit@10 +0.011 ±0.013, ev_all@10 -0.004 ±0.013, ev_all@50 -0.011 ±0.013; Q8_0 equals fp32. Dense-only Q4 is wider (ev_all@10 -0.015 ±0.021). RSS is 621 MB (Q4) against 802 MB (Q8), measured under outside load. **A Q4 index is not interchangeable with an fp32 or Q8 one** (document cosine 0.984), so changing precision means re-embedding; this is why the model id includes precision. Q8_0 is the option when an existing fp32 index must be served unchanged. The token rerank (above) costs disk, not RAM, so it does not enter the memory budget.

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
- **Default recall:** embed + BM25 + three-stage dense → today's per-model fusion → additive graph expansion → metadata → output stage. ~12 ms. The benchmarks fused with RRF only as a cost proxy; linear fusion costs the same. The ~12 ms mixes Python, numpy and native timings and is an estimate; this table does not prove it. **Gate:** median recall ≤ 15 ms at 50k notes.
- **Output stage (review decision):** after ranking, drop or label superseded facts, remove near-duplicate chunks, pack results into the reader's token budget (counted in the reader's tokenizer), and carry the `degraded` flag. The pipeline used to end at fusion plus metadata.
- **Graph expansion:** on every query, additive (top 7 fixed, 3 reserved slots, threshold 1.5×); +~1 ms at 10k notes (§4).
- **First recall while the model loads (review decision):** wait up to ~1.5 s; if the model is not ready, answer from BM25 alone and mark the response `degraded`. Always-BM25-first is **not** adopted: on the single-user ruler (`tests/eval/results/2026-12-27-single-user-lme-m.md`, branch `eval/399-single-user`) BM25 scores ev_hit@10 0.783 against hybrid 0.900. The "BM25 equals hybrid" figure in stack.md came from a pooled corpus that mixes 470 users and is an artefact.
- **Fusion weight (review decision):** vector weight 0.7 held on the single-user ruler (best held-out weight 0.5; best minus 0.7 = +0.008 ±0.028). On large mixed corpora the best weight fell to 0.4-0.5 (`tests/eval/results/2026-12-27-fusion-audit.md`); team-scale calibration is out of scope.
- **Precision mode (opt-in, review decision):** one optional rerank: MaxSim over embeddinggemma's own token states, in the 3.5 KB form above (256-d, 1-bit, pooled to 50%, +0.078 ±0.046 held-out). Separate late-interaction models (mxbai-edge-colbert 17m, answerai-small) lose per byte and collapse below 4-bit, so they are rejected. The cache is a storage cost, see "Open questions".
- **Vocabulary mismatch (opt-in, #391):** + learned-sparse postings. +2-7 ms per query, but +8-35 ms per chunk at write time.
- **Cross-encoder:** an explicit tool option only. 213-308 ms is 20× the whole default pipeline.

## The recommended design in detail

**Process model (review decision):**
- **One server per device data directory, outside any vault** (`~/Library/Application Support/alaya/`, the XDG data dir on Linux). A data dir inside a synced vault (iCloud, Dropbox) corrupts SQLite WAL, arenas and tantivy across machines. macOS Unix socket paths are capped at 104 bytes (measured: 103 binds, 104 fails). One server serves several vaults and agent namespaces with one model load.
- **Threads:** CPU-bound work (scan, tantivy, embedding) runs on a dedicated thread pool, never on the async (tokio) workers. The embedder loads one model once, with one context or session per thread (true for llama.cpp and for `ort`, whose `Session::run` takes `&mut self`). Query embeds go ahead of ingest embeds. Bulk ingest uses the GPU where present; on CPU-only hosts ingest threads are capped.
- **Owner lock:** `flock` on a lock file (the kernel releases it on death; same pattern as today's `try_lock_watcher`). Every process touching the data dir is the owner or a client (CLI, reindex, the prompt hook #386, backup). An offline tool takes the owner lock and fails if a server holds it.
- **Lifetime:** the first stdio launch spawns the server detached. It exits after 10 minutes with no connections and an empty queue (a catch-up vault scan runs at start: Part 6). A launchd or systemd service is optional. On a build-version mismatch the forwarder starts the new server once the old one exits; the old one stops accepting connections and exits when its last client leaves.
- **stdio attach:** the forwarder is a two-way byte copy over a Unix socket (named pipe on Windows). The server serves each connection with rmcp's `transport-async-rw`. Before the copy the forwarder sends one preamble line: build version, agent identity, session id, tool profile. Local identity is attribution, not isolation (all local processes share one Unix user); isolation exists only over HTTP with distinct tokens.
- **Known gap:** per-principal fairness (concurrency caps) is not built.

**Layout (per device data directory, one server owns it; the event log lives in the vault, see Write path):**

```
catalog.db                SQLite, WAL. namespaces, grants, sources, chunks (content id, span, text, meta),
                          edges, events (derived copy of the device log, plus the last applied event),
                          manifest (arena lengths and generations, model ids, format version),
                          dead-slot count per namespace, dirty marks, used confirm tokens
ns/<id>/vec.b1            binary codes (hot, resident)
ns/<id>/vec.i8            int8 rows (mmap, prefetched at open: part of the working set)
ns/<id>/vec.f32           f32 rows (cold, mmap)
ns/<id>/bm25/             tantivy index
ns/<id>/sparse.post       learned-sparse postings, when enabled
ns/<id>/graph.csr         persisted edge block of this namespace: out and in CSR, edges whose source is here
                          (optional; rebuildable from edges)
ns/<id>/tok.q4            optional token arena for MaxSim rerank (cold, off by default; not in the default design)
audit.jsonl               append-only, fsync per entry (or audit events in the log)
events/<ns>/...           event log of `private` namespaces (never in a vault)

<vault>/.alaya/events/<device-id>/<segment>.log
                          signed event log, source of truth (see Write path)
```

**Write path (one writer thread; group commit drains whatever queued during the previous flush, capped at 32; no timer):**
1. The adapter turns a source or memory event into chunks, edges, meta and a source date. Embedding happens here, off the writer, because it is the costly part. Each accepted write gets a **per-source sequence number before embedding** (review decision). The writer drops a write older than the committed sequence for that source: a slow embed of an older version must not land last, and this also absorbs watcher echoes of the server's own file writes. The queue is bounded; interactive writes go ahead of bulk reindex; a full queue blocks the caller with a timeout.
2. The writer drains the queue and appends rows to the arenas. Slots are local, `arena_len + i`, and are never reused before compaction. Then it calls `fdatasync` on the arenas, once per batch. Coalescing "last write per path" collapses derived rows only; it never drops event rows.
3. **Commit point (review decision, revises Parts 1 and 3):** append the batch to the device's event log and fsync (`F_FULLFSYNC` on macOS), once per batch. The log is per-device, append-only, segmented files in the vault the namespace belongs to: `.alaya/events/<device-id>/<segment>.log`. Only that device writes its files, so sync never conflicts, and the set of files is the grow-only set #397 needs. Segments rotate, because sync tools re-upload a whole file on append. Events of `private` namespaces (e.g. agent scratch) never go into a vault; their log lives in the device data dir. Then one catalog transaction applies the batch:
   - replace chunks, edges and meta for each source;
   - bump each old slot's namespace dead-slot count;
   - set the dirty marks;
   - append the derived event rows and the last applied event;
   - set each namespace's `arena_len`.

   The catalog and everything else in the data dir are derived and deletable, so it returns to `synchronous=NORMAL`. This replaces the earlier decision (catalog `synchronous=FULL` with the events table inside it). Group commit makes the log flush one per batch, not per note.
4. Publish:
   - update the resident binary codes, the slot table and the graph deltas (RCU swap);
   - add tantivy documents;
   - commit tantivy every 64 writes or 1 s, then clear the dirty marks;
   - until that commit, keep the new chunks in a small in-memory **recent buffer** that every BM25 query also scans (brute force over at most a few hundred chunks, µs). **Read-your-writes is a requirement:** an agent that writes a memory and recalls it in the next call must find it by keyword as well as by vector. BM25 hits are also checked against the catalog's current chunk ids, so text from an edited or deleted source that tantivy has not yet dropped is never returned.
5. **Ack after publish (step 4)** (review decision), so read-your-writes holds for dense as well as BM25.

**Read-modify-write tools** check that the file is unchanged since the read (content hash) before writing, because external editors do not honor locks.

**Recovery at open:**
- replay event-log entries past the catalog's last applied event (a deleted or missing catalog replays from the start; re-embed only what the arenas lack);
- truncate each arena to its manifest length;
- if an arena is shorter than its manifest, rebuild that namespace (re-embed only the sources whose slots are missing);
- re-feed tantivy every dirty source from the catalog's chunk text.

The vault is not re-read on recovery.

**Read path:**
1. Resolve the principal to its readable namespaces.
2. Per namespace, run the binary stage (pool P1, calibrated; sharded above ~500k vectors) → int8 top-100 → f32 top-50, and tantivy BM25 top-50, in parallel.
3. Merge dense hits across namespaces by raw score (same model, so scores compare), then fuse dense with BM25 by today's per-model fusion (linear 0.7 for embeddinggemma), then additive graph expansion on every query (top 7 fixed, 3 reserved slots, threshold 1.5×). The expansion gets the readable namespace set from step 1 and opens only those edge blocks (review decision).
4. Fetch hit metadata with one indexed catalog query.
5. **Output stage (review decision),** on every query, after ranking:
   - drop or label superseded chunks using the `supersedes` edges;
   - remove near-duplicate chunks;
   - pack results into the reader's token budget, counted in the reader's tokenizer;
   - carry the `degraded` flag.
6. **Optional rerank (review decision):** "precision mode": MaxSim over embeddinggemma's own token states (a namespace with a `tok.q4` arena; the chosen form is 3.5 KB per chunk, 256-d 1-bit pooled to 50%). Off by default; see §6 and the Search pipeline row for the numbers.
7. **First recall while the model loads:** wait up to ~1.5 s for the model; if it is not ready, run BM25 alone and mark the response `degraded`.

There is no date index (review decision): only 29 of 127 temporal questions parse by rules and the gain is within noise (+0.024 ±0.034). `source_date` stays a column.

**Maintenance:**
- Slots are never reused before compaction. A per-namespace dead-slot count (a catalog row) triggers compaction at 25%.
- Compact a namespace's arenas when dead slots pass 25%: write new arena files, then switch the manifest generation in one transaction. Each query holds a reference-counted snapshot of the generation it started on, and the old files are unmapped and unlinked when the last reference drops. One process owns the directory, so no cross-process epoch is needed. At open, delete arena files from generations the manifest no longer names (left by a crash mid-compaction).
- tantivy merges its segments itself.
- Nothing runs on a timer that a query has to wait for; the compaction stalls measured on LanceDB do not exist in this design.

**Startup:**
- open the catalog;
- mmap the arenas;
- read the binary codes (192 MB at 2M, ~50 ms) and the slot table, then prefetch the int8 arena in the background (queries can start meanwhile; they are slower until it is warm);
- open tantivy;
- load the edge blocks of the namespaces in use.

Native estimate: tens of ms at 50k notes, with no model load until the first query.

**Catch-up (review decision):** the server exits when idle, so at each start it serves queries from the existing index while a background scan finds notes changed while it was down. #388 gate: time to scan 50k files (number to set in the port).

## Sources are adapters, not Markdown

Markdown is the first source. Source order (review decision): Markdown vault → agent memory writes → agent session logs → code (later). One adapter per source type turns an item into chunks, edges, metadata and a source date. The store never parses Markdown.

| field | meaning | Markdown | code (later) | chat log (later) |
|---|---|---|---|---|
| `source_id` | stable id, unique per namespace | vault-relative path | repo path | session id |
| `source_kind` | adapter name | `md` | `code` | `chat` |
| `source_date` | when the content happened | frontmatter date, else mtime | commit date | session date |
| `version` | change detector | content hash | blob sha | last turn id |
| `chunks[]` | text, span, `chunk_kind`, content id (BLAKE3) | sections / turn chunks | tree-sitter function or class | one per round |
| `edges[]` | `(dst_ref, rel, weight, valid_from, valid_to)`; validity is event-clock (HLC) values. Agent memory: declared by the writing agent in the write call (`supersedes`, `relates_to`, `about`); no extraction, no LLM at write time (review decision) | wikilinks, tags, relations, supersedes | imports, calls | reply-to, mentions |
| `meta{}` | typed fields for ranking and filters | type, confidence, ttl, superseded_by | language, symbol | speaker, agent |

The Markdown adapter owns wikilink resolution, including today's zk title links against Obsidian filename links. **No dependency on the external `zk` binary (review decision):** alaya reads zk vault conventions (`.zk/config.toml`, title links) itself. **Nothing is written into `.obsidian/`.** The graph only sees resolved refs. The per-hit metadata that today costs ~10 ms of YAML parsing per recall (#387) becomes `meta{}` columns, read with the hit.

## Namespaces, scoping and auth

- Every row and arena belongs to a `namespace` (u32): a user's vault, a team vault, or an agent's scratch space. Each namespace carries a replication policy: `private`, `shared:<team>` or `public`.
- A client token maps to a principal, and a principal to `(namespace, read|write)` grants, resolved once per request. **v1 (review decision):** a tokens file maps token → principal + grants. No OAuth in v1. A query names its namespaces, and the server rejects any it may not read. There is no "all".
- **Isolation is physical** for vectors, BM25 and edge blocks. Each namespace has its own vector arena, its own tantivy index and its own edge block, so a query only touches what it may read. A forgotten filter cannot leak rows, and scoped search is exact and faster. **The one checked filter (review decision):** a graph traversal drops any edge whose destination namespace is not in the caller's readable set, because edges may cross namespaces. The set is a required argument of the traversal.
- Cross-namespace recall (a user plus their team) scans each granted namespace and **merges dense hits by raw score**: one model, so the scores compare, and the merge is exactly the global top-k. RRF across two namespaces (80/20 split, 50k) kept only 0.70 of the true top-50 (`bench_cascade --merge`). BM25 scores depend on each index's statistics, so BM25 merges by RRF or after normalisation.
- **Local identity is attribution, not isolation** (review decision): all local processes share one Unix user, so the preamble's agent identity labels rows but does not fence them. Isolation exists only over HTTP with distinct tokens. Per-principal fairness (concurrency caps) is a known gap, not built.
- Events of `private` namespaces, such as agent scratch, never go into a vault; their log lives in the device data dir. Events of vault namespaces go in that vault's `.alaya/events/<device-id>/`.
- Writes to a shared namespace go through the single writer with group commit. The writing agent and session are recorded in `meta{}` and in the event's author key.

### Agent memory (review decision)

- **One namespace per agent identity** (`coder`, `researcher`, ...), not per run. A run is a `session` id on its rows. Scratch rows decay by TTL inside the namespace, so nothing is torn down and the namespace count stays in the tens. A namespace per run would pay for an arena, a tantivy index and a graph partition every run, and buy nothing the session id doesn't.
- **Grants:** an agent reads its own namespace plus the user's (by grant) and writes only its own. The user reads agent namespaces when they choose.
- **Consolidation stays a queue (review decision).** Alaya runs no model itself: it queues what needs consolidating and an agent pulls from the queue.
- **Promotion splits by reversibility, with no confidence threshold.** Dream promotes additive insights and relations into the user's namespace automatically, as events with provenance (agent, session, source events). A supersession of a hand-written note is destructive, so it lands as a *pending* event and waits for the user's review, like `guard()`. Model-reported confidence is not used as a gate, because the model reports it itself and it defaults to 0.9.
- **Audit covers reads too.** Writes and promotions are already events. Each recall also appends a record (agent, session, query, hit ids) to the **local audit log**: it is not part of the signed, replicated memory log, so reads never become replicated writes. A user can then answer "what did this agent see, write and promote" for any session.

## Constraints from p2p memory (#397)

Decentralized memory is not built here, but the design must not block it. These are constraints on the port:

1. **Memory writes are an append-only signed event log.** Each event (capture, checkpoint, supersede, dream card, relation) carries the author key, namespace, hybrid logical clock and content hash, plus a signature. Notes and every index materialize from the vault plus the log, so dream relations stop being state that only lives in `graph.db`. The log's source of truth is per-device segment files in the vault (`.alaya/events/<device-id>/`, or the data dir for `private` namespaces), so the set of files is a grow-only set. **Sync transport (review decision):** the segments live in the vault, so whatever already syncs the vault files (Syncthing, iCloud, git) carries them. There is no p2p transport in v1; iroh is a later option. **Trust:** a list of trusted device public keys lives in the vault; a segment signed by an unknown key is held as pending review and not applied. **Forget:** a forget is a tombstone event; the device that owns the original segment then redacts the payload in its own segment. Other devices never rewrite a segment they don't own. The catalog's `events` table is a derived copy (review decision: this revises the earlier "events table in the catalog" decision).
2. **Content-addressed ids (BLAKE3)** for chunks and blobs. Arena slots are a local physical address, mapped from the content id in the catalog. Slots never leave the peer.
3. **A namespace on every row, with a replication policy.** `private` never leaves the device or agent; `shared:<team>` replicates to its members; `public` is a read-only feed. Per-namespace arenas and indexes make selective subscription a matter of files, not filters.
4. **Indexes are per-peer, derived, and never synced.** What replicates is sources and events. Each peer builds its own arenas, tantivy, sparse postings and graph. Embeddings may be shared only between identical model ids, keyed by `(content id, model id)`, with spot-check recompute on receipt. The model id includes precision and the model file hash (review decision): many public GGUFs of the same name lack the projection head and give unrelated vectors. Otherwise the peer re-embeds locally.

None of these changes a measured cost. Hashing a chunk with BLAKE3 is negligible next to its 28 ms embedding, and an event is one more append in the batch's log write.

## Rejected options

| option | why not | numbers |
|---|---|---|
| (a) LanceDB as the store, even with compaction | Write throughput and stalls; RSS; needs a sidecar, with drift; cross-process readers broke after cleanup; its FTS and vector scan are slower than tantivy plus an exact binary scan | 33 notes/s at 50k; 1.2 s p50 / 6.3 s max compaction every 100 writes; 5 GB ingest RSS; query 46 ms; 1 drift in 20 kills; reader processes died with `Not found` data files |
| (b) everything in one SQLite file | FTS5 has no top-k pruning; vector BLOBs make startup O(n) | BM25 84 ms (9.8 without stopwords) against tantivy's 3.2 at 50k notes; store query 200 ms; open 449 ms at 262k chunks. Its catalog-and-transaction model is kept. |
| (c) custom with LMDB as the manifest | Works, but adds a dependency where SQLite already exists, with no SQL for migrations or admin. redb and fjall have no Python bindings, so they were not measured; same argument. | Same speed and crash safety as (c′): 838 vs 847 notes/s at 50k, 0 partial in 10 kills each |
| HNSW (usearch, hnswlib, faiss) | RAM, build time, insert cost, no or weak delete, recall sags at 2M and after churn, no exact scoping | 2.7-9.1 GB and 58-166 s at 2M; 0.4-3.8 ms per insert; recall 0.78-0.97 at 2M; filtered recall 0.58-0.85 |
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
| One process per stdio client on shared files | Duplicate resident tiers and cross-process invalidation. The writer slowdown is supporting evidence only (cause not isolated). | Hybrid writer: 512 notes/s alone, 337 / 160 / 47 with 1 / 8 / 32 reader processes |

## Open questions

1. **Answer-accuracy parity, not run.** #389 asks for LongMemEval `evidence_hit_all` and a LoCoMo holdout check. The three-stage scan has recall@10 0.998-0.999 against exact f32 at alaya's scale, and resident PPR matches today's ranking exactly, so parity is expected. It still has to be shown in #388's conformance run, together with the 256-d question if anyone wants truncation.
2. **2M recall on real data.** Synthetic children are pessimistic for binary codes and HNSW. Re-measure on a real multi-million-chunk corpus once #381 turn chunks exist.
3. **Cold-tier I/O.** 50 serial `pread`s add 3.4 ms. Measure parallel reads and `F_RDADVISE` in Rust.
4. **Token rerank cache size (review decision).** Settled at about 3.5 KB per chunk (§6), about 350 MB per 100k chunks on disk. The 17-46 KB per chunk of separate late-interaction models is rejected.
5. **Learned-sparse postings.** tantivy with custom term weights, or a small postings arena of our own. #391 decides whether it ships at all.
6. **Graph scale (review decision).** Power iteration is 2 ms at 10k notes and 22 ms at 100k, over the 15 ms budget at 100k. Personal vaults (≤ 10k notes) are the target; team-scale graphs are out of scope for now. Revisit (local push at eps 1e-6 with overlap 0.96, or power iteration on the seeds' k-hop subgraph) only if team scale becomes a goal.
7. **Reader-process slowdown.** Isolate why reader processes slowed the hybrid writer (512 → 337 writes/s with one reader). The #388 gate in §3 (writer with 8 and 32 reader threads ≥ 80% of the writer alone) covers the in-process case.
8. **Event-log and arena fsync cost on macOS** (`F_FULLFSYNC` on the event-log append and the arenas) once per batch. The crash test used `kill -9`, which never exercises fsync, and the benchmarks ran the catalog at `synchronous=NORMAL` with no log fsync, so the write numbers above do not include it. Re-measure in the port, including segment rotation size.
9. **Event-log compaction** (#397). Forget is decided (tombstone event, then the owning device redacts its own segment, Part 8); compaction of old segments and the redaction mechanics are not.
10. **BM25 parity.** Today's BM25 is LanceDB's native FTS. The prototype's tantivy used the `en_stem` tokenizer. The port must pick a tokenizer and analyzer that reproduce today's BM25 ranking, or show in the conformance run that the change does not cost `evidence_hit_all`.
11. Windows: mmap and fsync semantics were not tested.
12. **Graph benefit on a real vault (review decision).** Measured on closed benchmark corpora (§4): additive expansion helps multi-hop and is flat on single-hop controls. Closed corpora inflate the gain, pooling shrank it by 13-20%, and answer accuracy is not measured. Re-check on a real vault's link structure.
13. **Reader-side effect of supersession (review decision).** Retrieval barely moves (current@10 +0.042 ±0.046); whether dropping or labelling the stale chunk raises answer accuracy is not measured.
14. **Token rerank speed (review decision).** The 3.5 KB form is chosen (§6). Not measured: native popcount MaxSim speed and real SSD read latency on 50 cold pages per query; the 15 ms median gate still has to be met in the Rust build.
15. **Memory target (review decision).** Settled at ~1 GB with Q4_K_M (§5). Still unmeasured: the per-thread embedding context and the tantivy readers. The 621 MB RSS was taken under outside load; re-measure idle.
16. **Native latencies after the three-stage decision (review decision).** The §5 latencies used 1,000 int8 and 50 f32 rescores; re-measure with int8 100 and f32 50. Also the ~12 ms budget, which mixes Python, numpy and native timings.
18. **Catch-up scan time** for 50k files at start (#388 gate; number to set in the port).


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
uv run --no-sync --with faiss-cpu python -m tests.eval.design.bench_cascade --n 50000 --hnsw --merge  # top-50 recall; also --n 500000 / 2000000
$R.bench_graph --sizes 1000,10000,100000
$R.bench_tiering --n 2000000
$R.bench_pipeline --notes 50000                  # downloads the sparse, rerank and late-interaction models
$R.report                                        # every table, from the JSONL results
```

Benchmark-only dependencies come in through `uv run --with`. Runtime dependencies are unchanged. Every raw table (all methods and parameters, including the rows this doc leaves out) is in `tests/eval/results/2026-12-27-ed886d4-design-389.md`.
