# Tech stack for the port (#399)

**Companion to [storage-and-retrieval.md](storage-and-retrieval.md) (#389), which measured the store, vector search, BM25 and the graph. This doc covers every other layer of the Rust port (#388).**

Measured on alaya `main` (`c62475f`), 2026-12-27.
- Machine: Apple M5 Pro (6 super + 12 performance cores, 64 GB), macOS 26. Rust 1.100, Python 3.12.
- Scripts are in `tests/eval/design/stack/` ([Reproduce](#reproduce)). Nothing in `src/` changed, and no LLM calls were made: every quality number is a retrieval metric.
- Every claim is either **measured** on this machine or marked **survey only** (with a source where one exists).

> **Read every latency, load, RSS and throughput number in this doc as a ratio within one run, not as an absolute.**
> The timing battery ran on 2026-12-27 while another project's jobs held this machine's GPU at 86-100% utilisation
> (an MLX benchmark of a 30B model, a COMET scoring job and a podman VM), which saturates Apple silicon's shared
> memory bus. The CPU showed ≥85% idle before every step (logged), but everything ran slower: fp32 embeddinggemma
> took 39 ms per query through fastembed, against **7.3 ms clean in #389**, and 331 ms per chunk against **28 ms**.
> One ONNX Runtime thread was just as slow (57 ms), so this is memory-bandwidth starvation, not thread contention.
> The clean anchors are #389's: **7.3 ms per query, 28 ms per chunk, 5.7 s model load (Python), 2.55 GB peak RSS.**
> **The runtime choice below is provisional until a clean rerun:** `ALAYA_DESIGN_WORK=… bash tests/eval/design/stack/timing.sh`
> on an idle machine (~45 min). Quality numbers (§1) do not depend on load and are final.

## The decisions

| layer | choice | runner-up | the numbers that decide it | risks |
|---|---|---|---|---|
| Embedder precision | **Q4_K_M by default; Q8_0 where an existing fp32 index must be reused without re-embedding** | fp32 | Single-user ruler, 268 questions (`2026-12-28-budget.md`): Q4_K_M hybrid `ev_all@10` -0.004 ±0.013 vs fp32; RSS 621 MB vs 802 MB at Q8_0. Q8_0: cosine 0.9998, top-10 overlap 0.98, **no re-embed of an fp32 index**. Pooled 52k corpus: Q4_K_M +0.002 ±0.015 hybrid, overlap 0.91 | Requantized from Q8_0 here; a direct fp32→Q4 conversion needs gated weights |
| Embedder precision | **8-bit (GGUF Q8_0); 4-bit (Q4_K_M) acceptable where RAM is tight** | fp32 | Q8_0: cosine 0.9998, top-10 overlap 0.98, `ev_hit@10` +0.002 ±0.007, **no re-embed of an fp32 index**. Q4_K_M: +0.002 ±0.015 hybrid, overlap 0.91 | Requantized from Q8_0 here; a direct fp32→Q4 conversion needs gated weights |
| Embedder runtime (**undecided**) | **llama.cpp in-process (`llama-cpp-2`) vs ONNX Runtime (`ort`, CPU EP pinned): undecided pending a clean timing rerun of `tests/eval/design/stack/timing.sh`.** Model stays embeddinggemma-300m; one model, one session/context per worker thread either way | the other of the two | The quality-per-byte edge for llama.cpp is not established: the intervals overlap (Q4_K_M +0.002 ±0.015 vs ORT q4 -0.013 ±0.017), and the timings were taken on a loaded machine. Metal ingest ~2× ORT CPU (19.7 vs 42-49 ms/chunk in the first run; 14.4 vs #389's clean 28); cold spawn-to-ready 0.93 s vs 1.6 s for a same-size `ort` q4 session. **Query speed flips between the two contaminated runs** (llama.cpp CPU Q8_0 11.5 vs ORT fp32 10.3 ms in one, 23 vs 39-49 in the other) | Rerun clean. llama.cpp CPU ingest is 1.7-6× slower than ORT; `llama-cpp-2` is a third-party 0.1.x binding; `ort` is rc. `ort` `Session::run` takes `&mut self` and `llama-cpp-2` contexts are per thread, so neither shares one session across threads |
| Language | **Rust** | Go | tantivy and iroh are Rust-only; ort/llama.cpp/SQLite bind over C ABI; rmcp spawn→initialize 9.5 ms | rmcp's 2026-07-28 support is beta |
| MCP | **rmcp 3.17, stateless streamable HTTP on one server; stdio forwarder over a Unix socket (rmcp `transport-async-rw`)** | rust-mcp-sdk 2.0 | rmcp 9.5 ms spawn→initialize, 0.07 ms per tool call (stdio); today's Python server 2.4-3.6 s spawn→initialize in the same run | Not Tier 1; its 2026-07-28 spec support is beta |
| YAML | **yaml-edit 0.3** (lossless, error-recovering), line splicer as fallback | saphyr + re-quote retry + splicer | The only crate that parses `title: Meeting: Q3 plan` (6 others error) and round-trips 17/17 blocks byte-for-byte; 15 µs per block (vs 5 µs saphyr) | 0.3.x, one maintainer; first-wins on duplicate keys |
| Markdown | **pulldown-cmark 0.13** | comrak | Native wikilinks incl. `#heading`/`|alias`, skips code and escapes (today's regex makes 3 false edges in the test note); 32 vs 68 µs per 2.8 KB note | – |
| Catalog store | **SQLite (rusqlite), unchanged** | libSQL | Same transaction on 10,016 notes: SQLite 3,312 notes/s (1 per txn), 6,572 (32 per txn); Turso 2,156 / 2,067; libSQL 1,951 / 4,202; DuckDB 74 / 107 | Turso's MVCC writes are experimental |
| BM25 / sparse / scan | **tantivy; Seismic only if #391 ships; plain Rust popcount** | FTS5; NumKong | Plain `count_ones` 1.33 ms vs NumKong 2.24 ms per 262k-code scan (one thread) | – |
| Graph | **Own CSR + power iteration; in-process Leiden via graspologic-native's core crate `network_partitions` (MIT)** | igraph (GPL); petgraph | petgraph `page_rank` is O(V²): 1,252 ms at 3k notes vs 0.86 ms CSR; Leiden at 100k: igraph 1.8 s (modularity 0.28) vs graspologic-native 3.7 s (0.26). Graph expansion is additive on every query (`2026-12-28-graph-benefit.md`) | igraph's C core is GPL-2.0-or-later, so it is out. `network_partitions` is not confirmed published on crates.io: vendoring or a git dependency may be needed |
| Token counting | **Reader's own tokenizer; o200k_base + per-model factor for Claude** | chars/4 | o200k 195 tokens/chunk, Gemma 206, chars/4 238 (+22%); o200k 57 µs/chunk | Re-fit per Claude model |
| p2p | **iroh 1.x + our event log as a G-Set; no CRDT by default** | libp2p; Loro | Spike: connect 4.3 ms, 0.22 ms event round trip on loopback; BLAKE3 2.3 µs/KB, ed25519 sign 19 µs / verify 45 µs | iroh-docs/blobs/gossip are 0.x |
| Distribution | **One static binary per OS; model downloaded on first use; links whichever embedder runtime wins (llama.cpp, or `ort` pinned to CPU EP)** | bundled model | 36 MB bench binary with ONNX Runtime static (llama.cpp binary size not measured); models 230-1,240 MB | `ort` is rc and its macOS default registers CoreML (NaN); `llama-cpp-2` is 0.1.x |

### What changes in the #389 design

- **Quantization is quality-neutral** down to Q4_K_M (§1), so the port can ship an 8-bit or 4-bit model (230-334 MB instead of 1.24 GB) without a quality argument. Whether it also lowers the 7.3 ms query floor in #389's budget is not settled: re-anchor it with the clean rerun of `timing.sh`.
- **Add a BM25-only phase to startup, as a degraded answer.** If the model has not loaded within ~1.5 s, the server answers the first recall from tantivy BM25 alone; this keeps "first recall ≤ 1.5 s, model load included" safe regardless of the runtime. It is not a quality argument: on the single-user ruler (120 questions, `2026-12-27-single-user-lme-m.md`) `ev_hit@10` is BM25 0.783, dense 0.875, hybrid 0.908 (w=0.5; 0.900 at w=0.7). The pooled-corpus result that BM25 ties hybrid (0.570) is an artefact: 86% of pooled top-10 came from other questions' sessions (`2026-12-27-fusion-audit.md`).
- **The manifest's model id must include the precision and the file hash**, not just `embeddinggemma-300m`: most public GGUFs of the same name lack the projection head and produce unrelated vectors (cosine ≈ 0). Vectors may only be shared between peers (#389 p2p constraint 4) on an exact `(model, precision, file hash)` match, though Q8_0 and fp32 are interchangeable for retrieval (overlap 0.98).
- **The stdio attach in #389 §3 becomes a stateless forwarder**: the 2026-07-28 MCP spec drops `initialize` and session ids, so the stdio process forwards JSON-RPC lines over a Unix socket.
- No change to the store, vector scan, tiering, graph or scoping decisions: SQLite stays the catalog (Turso, libSQL and DuckDB are all slower on the same transaction), and every model tested keeps its own top-10 through the binary three-stage scan (`bin3_rec10` 0.990-0.998).

### Stack list for #388 (replaces the one in the issue)

| layer | crate / tool |
|---|---|
| language | Rust (stable), one server process per data directory |
| embedder | embeddinggemma-300m, GGUF Q4_K_M default (Q8_0 for fp32-index reuse); runtime undecided: `llama-cpp-2` or `ort` 2.0 (CPU EP pinned), one session/context per worker thread, pending a clean `timing.sh` rerun |
| catalog | SQLite via `rusqlite` (WAL, one writer, group commit) |
| vectors | own append-only arenas + 1-bit / int8 / f32 three-stage scan (plain Rust) |
| BM25 | `tantivy` 0.27 |
| learned sparse (if #391) | `seismic` |
| graph | own CSR + power-iteration PPR; in-process Leiden via graspologic-native `network_partitions` (not confirmed on crates.io) |
| frontmatter | `yaml-edit` (+ line splicer fallback) |
| Markdown | `pulldown-cmark` |
| MCP | `rmcp` 3.x, stateless streamable HTTP + stdio forwarder (Unix socket, `transport-async-rw`; 2026-07-28 support beta) |
| tokens | reader tokenizer (`tokenizers` / `tiktoken-rs`), calibrated `o200k_base` for Claude |
| p2p (later) | `iroh` 1.x, `blake3`, `ed25519-dalek`, HLC |
| ~~plugins~~ | cut in the #389 review (WASM plugins) |

This supersedes the #388 list's LanceDB (rejected in #389) and one-process-per-stdio-client.

## 1. Embedder: runtime, quantization, model

### Method

- **Corpus:** the #389 corpus (the first 50,000 LongMemEval-S rounds, `embed_corpus.rounds`, seed 0) **plus the 2,662 rounds of every gold session it leaves out**: 52,662 chunks (`corpus.py`). The plain 50k covers all the gold evidence of only 156 of the 470 answerable questions; with the supplement all 470 are scored.
- **Evidence is labelled by position, not substring:** a round is evidence when it holds a gold `has_answer` turn (round = turn index // 2). Chunks are cut at 1,000 characters, so the 80-character substring match in `longmemeval/run.py` would miss assistant-side evidence.
- **Metrics** (`score.py`), over the 470 questions, dense-only and hybrid:
  - `recall_any@10`: a gold session among the top-10 chunks;
  - `ev_hit@10`: a gold evidence round in the top 10;
  - `ev_all@10` / `ev_all@50`: every gold evidence round in the top 10 / 50 (count and list questions need them all, #376);
  - hybrid: BM25 top-50 (`bm25s`) + dense top-50, min-max normalised, vector weight 0.7 (a proxy for today's per-model fusion);
  - `d_ev_hit`: paired difference against fp32 with a 95% interval (±1.96 standard errors).
  
  **These are relative numbers.** The pooled 52k corpus is far harder than one question's own ~50-session haystack, so they are not comparable to the per-question `evidence_hit` (0.700) in `models.py`.
- **Drift** (variants of today's model only): `cos_doc` = mean cosine of the same chunk against fp32; `ov10` = top-10 overlap with fp32 when the variant embeds both sides; `ov10_qonly` = the variant embeds only the queries, against the fp32 corpus (a switch with no re-embed).
- **`bin3_rec10`:** the #389 three-stage scan (sign bits top-1,000 → int8 top-50 → f32) against the model's own exact top-10, i.e. how well the model survives binary codes.
- **Parity gate before any quantization claim:** each runtime embedded 64 chunks and all 470 questions with production's prefixes (`title: none | text: `, `task: search result | query: `). Cosine against fastembed fp32 below ~0.99 means a pooling or projection mismatch, not drift.
- **Baseline fp32 vectors:** rows 0-49,999 are the coordinator's `embed_corpus --n 50000` run (alaya's own `embed_chunks`), checked against an independent embed of the first 64 rows (cosine 0.99999988); the supplement and the queries were embedded here with the same functions (`base_join.py`).

### Parity: which runtimes compute today's vectors

64 chunks and 470 questions per runtime, cosine against fastembed fp32 (production).

| runtime / file | doc cos min / mean | query cos min / mean | verdict |
|---|---:|---:|---|
| ONNX Runtime CPU, `model.onnx` fp32 (Python and Rust `ort`) | 1.0000 / 1.0000 | 1.0000 / 1.0000 | equivalent |
| ONNX Runtime CPU, `model_fp16.onnx` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | equivalent on CPU (ORT computes in fp32) |
| ONNX Runtime CPU, `model_quantized.onnx` (int8) | 0.9869 / 0.9897 | 0.9900 / 0.9947 | drift (int8) |
| ONNX Runtime CPU, `model_q4.onnx` | 0.9507 / 0.9613 | 0.9581 / 0.9737 | drift (q4) |
| ONNX Runtime **CoreML EP**, fp32, default options | **NaN** | **NaN** | broken: fp16 activations overflow (the model card says EmbeddingGemma does not support fp16 activations) |
| ONNX Runtime CoreML EP, q4 | -0.077 / -0.021 | 0.247 / 0.464 | broken |
| ONNX Runtime CoreML EP, MLProgram, CPUAndGPU, no low-precision accumulation | 1.0000 / 1.0000 | – | equivalent, but **1.7 s per query**: dynamic shapes recompile ("unbounded dimension is not supported") |
| llama.cpp, `ggml-org/embeddinggemma-300M-GGUF` Q8_0 (Metal and CPU) | 0.9995 / 0.9998 | 0.9984 / 0.9999 | equivalent |
| llama.cpp, Q8_0 requantized to Q6_K / Q5_K_M / Q4_K_M / Q4_0 | 0.998 / 0.994 / 0.979 / 0.953 (min) | 0.997 / 0.995 / 0.978 / 0.959 | drift |
| llama.cpp, `unsloth` F32 / Q4_0, `ggml-org` QAT Q4_0 / Q8_0 GGUFs | -0.08 / 0.003 | -0.09 / 0.00 | **not equivalent: these GGUFs lack the `dense_2` / `dense_3` projection tensors** (only the ggml-org Q8_0 file has them) |
| EmbeddingGemma 2: llama.cpp Q8_0 / BF16, ONNX fp32 / int8 / q4 vs sentence-transformers bf16 | 0.998 (Q8_0); ONNX int8 0.9999, q4 0.970 vs BF16 GGUF | 0.998 | equivalent (q4 drifts) |

The QAT checkpoints (`google/embeddinggemma-300m-qat-q4_0-unquantized`) are gated and not accessible to this account, and the public QAT GGUFs lack the projection, so **quantization-aware q4 was not measured**.

### Quality: drift and gold evidence (52,662 chunks, 470 questions)

Full corpus embedded by the variant (both sides), dense-only unless marked hybrid. `d_ev_hit` is against fp32 in the same mode.

| variant | recall_any@10 | ev_hit@10 | ev_all@10 | ev_all@50 | d_ev_hit | bin3_rec10 | cos_doc | ov10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 only (bm25s) | 0.645 | 0.570 | 0.336 | 0.526 | | | | |
| **fp32, fastembed (today)** | 0.613 | 0.496 | 0.281 | 0.511 | | 0.998 | 1 | 1 |
| fp32, hybrid | 0.662 | 0.570 | 0.317 | 0.570 | | | | |
| llama.cpp Q8_0 | 0.619 | 0.498 | 0.281 | 0.509 | +0.002 ±0.007 | 0.996 | 1.000 | 0.980 |
| llama.cpp Q8_0, hybrid | 0.664 | 0.574 | 0.319 | 0.566 | +0.004 ±0.010 | | | |
| llama.cpp Q6_K (requantized) | 0.617 | 0.494 | 0.281 | 0.506 | -0.002 ±0.009 | 0.997 | 0.998 | 0.964 |
| llama.cpp Q4_K_M (requantized) | 0.615 | 0.494 | 0.283 | 0.500 | -0.002 ±0.013 | 0.996 | 0.984 | 0.907 |
| llama.cpp Q4_K_M, hybrid | 0.666 | 0.572 | 0.317 | 0.564 | +0.002 ±0.015 | | | |
| llama.cpp Q4_0 (requantized) | 0.604 | 0.491 | 0.281 | 0.506 | -0.004 ±0.014 | 0.998 | 0.960 | 0.859 |
| llama.cpp Q4_0, hybrid | 0.653 | 0.568 | 0.319 | 0.568 | -0.002 ±0.014 | | | |
| EmbeddingGemma 2, Q8_0 | 0.581 | 0.474 | 0.262 | 0.464 | -0.021 ±0.034 | 0.995 | | |
| EmbeddingGemma 2, Q8_0, hybrid | 0.621 | 0.534 | 0.309 | 0.549 | -0.036 ±0.031 | | | |
| granite-embedding-small-english-r2 (47M, 384-d) | 0.543 | 0.430 | 0.213 | 0.351 | -0.066 ±0.038 | 0.990 | | |
| granite-small-r2, hybrid | 0.591 | 0.500 | 0.253 | 0.513 | -0.070 ±0.033 | | | |
| potion-retrieval-32M (static) | 0.460 | 0.362 | 0.174 | 0.334 | -0.134 ±0.044 | 0.994 | | |
| potion-retrieval-32M, hybrid | 0.555 | 0.470 | 0.228 | 0.485 | -0.100 ±0.040 | | | |
| snowflake-arctic-embed-m-v1.5 (110M, LEAF's teacher) | 0.553 | 0.402 | 0.213 | 0.345 | -0.094 ±0.040 | 0.994 | | |
| arctic-m-v1.5, hybrid | 0.606 | 0.481 | 0.268 | 0.506 | -0.089 ±0.034 | | | |
| LEAF `mdbr-leaf-ir` (23M), symmetric | 0.528 | 0.402 | 0.226 | 0.362 | -0.094 ±0.037 | 0.996 | | |
| LEAF asymmetric (LEAF queries × arctic documents) | 0.530 | 0.383 | 0.211 | 0.336 | -0.113 ±0.038 | 0.995 | | |
| LEAF asymmetric, hybrid | 0.579 | 0.449 | 0.249 | 0.504 | -0.121 ±0.037 | | | |

Query encoder only, against the fp32 corpus (no re-embed): every sampled variant's 470 queries.

| query encoder | recall_any@10 | ev_hit@10 | ev_all@10 | ev_all@50 | d_ev_hit | ov10_qonly |
|---|---:|---:|---:|---:|---:|---:|
| ONNX fp16 file (CPU) | 0.611 | 0.496 | 0.281 | 0.511 | +0.000 ±0.000 | 0.998 |
| llama.cpp Q8_0 (Metal / CPU) | 0.611 | 0.496 | 0.281 | 0.509 / 0.513 | +0.000 ±0.000 | 0.989 / 0.988 |
| llama.cpp Q6_K / Q5_K_M | 0.617 / 0.619 | 0.498 / 0.502 | 0.279 / 0.283 | 0.511 / 0.506 | +0.002 ±0.004 / +0.006 ±0.009 | 0.974 / 0.959 |
| ONNX int8 | 0.613 | 0.498 | 0.283 | 0.509 | +0.002 ±0.009 | 0.957 |
| llama.cpp Q4_K_M | 0.613 | 0.498 | 0.279 | 0.509 | +0.002 ±0.009 | 0.930 |
| llama.cpp Q4_0 | 0.617 | 0.500 | 0.281 | 0.506 | +0.004 ±0.014 | 0.902 |
| ONNX q4 | 0.606 | 0.483 | 0.268 | 0.506 | -0.013 ±0.017 | 0.901 |
| ONNX CoreML fp32 (default options) | 0 | 0 | 0 | 0 | -0.496 | 0.000 |

What the numbers say:

- **Quantization down to 4 bits costs no measurable gold evidence on this workload.** Every llama.cpp level from Q8_0 to Q4_0 stays within ±0.004 of fp32 on `ev_hit@10`, dense and hybrid, with 95% intervals of ±0.007-0.015. What quantization does change is *which* near-ties make the top 10: overlap with fp32 falls from 0.98 (Q8_0) to 0.86 (Q4_0). That is reordering among equally relevant chunks, not lost evidence.
- **Q8_0 is a drop-in for today's vectors** (cosine 0.9998, top-10 overlap 0.98 with both sides re-embedded, 0.99 query-only). An existing fp32 index needs no re-embed.
- **A query-only switch is safe** for every equivalent runtime down to Q4_0 (+0.004 ±0.014). ONNX's own q4 export is the one exception that leans negative (-0.013 ±0.017): it quantizes more of the graph than llama.cpp's Q4 types.
- **EmbeddingGemma 2 does not beat v1 here** (-0.021 dense, -0.036 hybrid; both intervals ±0.03, so "no better", not "proven worse"). Its gains are code (+9.9 MTEB code), multimodality and an 8K context; none of them is alaya's text-memory workload today.
- **Smaller and static models lose real evidence**: granite-small-r2 -0.07, potion -0.10 to -0.13. On the **pooled-corpus** only, BM25 alone ties fp32 hybrid on `ev_hit@10` (0.570) and beats dense-only (0.496); that is a pooling artefact (86% of pooled top-10 came from other questions' sessions, `2026-12-27-fusion-audit.md`): on the single-user ruler BM25 0.783, dense 0.875, hybrid 0.908. On the pooled corpus hybrid's edge is `recall_any` (0.662 vs 0.645) and `ev_all@50` (0.570 vs 0.526).
- **Every model survives binary codes** (`bin3_rec10` 0.990-0.998), so "trained for binary" buys nothing at this scale.
- ONNX int8 was not embedded on the full corpus: it ran at ~130 ms per chunk under load (ONNX Runtime's int8 path is slow on this ARM CPU: 5× fp32 per query in the timing run) and was stopped. Its document drift (cosine 0.990) sits between the measured Q6_K (0.998) and Q4_K_M (0.984), both of which are neutral.

### Cost: load, latency, RSS, ingest

Two contaminated runs exist: the **first run** (smoke, 64 chunks per variant, while another embedding job loaded the CPU) and the **timing run** below (500 chunks, GPU and memory bus saturated). Where they disagree on a direction, the doc says so. For absolute values, anchor on #389's clean fp32 (7.3 ms per query, 28 ms per chunk).

| first run (64 chunks) | query p50 ms | ingest ms/chunk |
|---|---:|---:|
| fastembed fp32 / ORT fp32 | 9.7 / 10.3 | 41.8 / 48.9 |
| ORT q4 / int8 / fp16 file | 9.4 / 42.0 / 15.5 | 47.3 / 45.7 / 91.1 |
| llama.cpp Q8_0 CPU | 11.5 | 268.6 |
| llama.cpp Q8_0 Metal | 15.7 | 19.7 |

Timing run:

Python harness (`embed.py`, 500-chunk sample, length-sorted batches of 16; llama.cpp rows go through `llama-server` over localhost HTTP, ~0.1-0.3 ms per call):

| runtime / model | load s | RSS after load MB | query p50 ms | ×fp32 | ingest ms/chunk | ×fp32 |
|---|---:|---:|---:|---:|---:|---:|
| fastembed fp32 (today) | 2.24 | 1,069 | 38.6 | 1.00 | 331 | 1.00 |
| ORT fp32 | 3.13 | 1,029 | 49.1 | 1.27 | 337 | 1.02 |
| ORT fp16 file | 2.39 | 846 | 140 | 3.6 | 662 | 2.0 |
| ORT int8 | 1.67 | **1,734** | **202** | 5.2 | 326 | 0.98 |
| ORT q4 | 1.91 | 711 | 38.8 | 1.00 | 258 | 0.78 |
| llama.cpp Q8_0, CPU | 1.35 | 777 | **23.3** | **0.60** | 565 | 1.7 |
| llama.cpp Q8_0, Metal (full 52k run, hours earlier, GPU shared with the other job) | 0.47 | 467 | 12.1 | n/a | 14.4 (batch 64) | n/a (different run) |
| llama.cpp Q4_K_M / Q6_K, Metal (full runs) | 0.38-0.47 | 402-420 | 12-13 | | 16-18 | |
| EmbeddingGemma 2, ORT fp32 / int8 / q4 | 1.74 / 0.71 / 0.70 | 1,095 / 789 / 705 | 45.3 / 49.5 / 16.6 | | 172 / 93 / 292 | 0.52 / 0.28 / 0.88 |
| EmbeddingGemma 2, llama.cpp Q8_0, Metal (full run) | – | 521 | 46.7 (cold run) | | 54 | |
| LEAF `mdbr-leaf-ir` (23M), ORT | 0.24 | 263 | 2.34 | 0.06 | 9.3 | 0.03 |
| granite-small-r2 (47M), fastembed | 0.57 | 376 | 7.37 | 0.19 | 56.6 | 0.17 |
| potion-retrieval-32M (static) | 0.63 | 516 | 0.006 | 0.0002 | 0.02 | – |
| ORT fp32 with 1 / 4 / 6 intra-op threads | | | 57.7 / 39.1 / 37.1 | | 358 / 279 / 273 (batch 8) | |

Native Rust (`rust/src/bin/embed.rs`: `ort` 2.0.0-rc.15 with the CPU EP pinned, `tokenizers`, `model2vec-rs`). "Cold" = model files copied with `F_NOCACHE` first, so the load reads the SSD; load includes the tokenizer.

| model / file | load ms warm / cold | first query ms (cold) | query p50 ms | RSS after load MB |
|---|---:|---:|---:|---:|
| embeddinggemma fp32 | 783-1,310 / 2,034 | 35 | 32.2 | 788 |
| embeddinggemma fp16 file | 1,536 / 1,837 | 55 | 71-75 | 587-619 |
| embeddinggemma int8 | 1,947 / 1,799 | 294 | 111-113 | 382 → **1,538 after queries** |
| embeddinggemma q4 | 1,868 / 1,588 | 23 | 30-40 | 457 |
| embeddinggemma fp32 / q4, optimized graph cached (`--save-opt`, then load with optimization off) | fp32 1,096 vs 1,309 default, 1,065 vs 1,080 in a second pass; q4 1,303 vs 1,244, 1,053 vs 1,032 | – | – | – |
| EmbeddingGemma 2 fp32 / int8 / q4 | 1,597 / 1,525 / 1,456 warm; 1,553 / 1,515 / 1,257 cold | 30 / 319 / 87 | 48-57 / 195-204 / 93-95 | 872 / 401-431 / 463-499 |
| LEAF (23M) | 181 / 175 | 26 | 20-22 | 81-85 |
| arctic-embed-m-v1.5 (110M) | 413 / 478 | 20 | 27-28 | 609 |
| potion-retrieval-32M (model2vec-rs) | 199 / 206 | 0.03 | 0.002-0.004 | 281 |
| llama.cpp `llama-server` Q8_0 cold (spawn → health, Metal / CPU) | 930 / 880 | – | 29 / 24 | 467 / 778 |
| EmbeddingGemma 2 Q8_0 cold (Metal) | 1,860 | – | 47 | 521 |

What the numbers say (as ratios; directions that held in both runs only):
- **ONNX Runtime's int8 is the worst option here**: 4-5× slower queries than fp32 in both runs, and an RSS that grows to 1.5-1.7 GB after the first queries. Its q4 file matches fp32 query speed at ~2/3 of the RSS, but drifts more than llama.cpp's Q4 types (§1).
- **llama.cpp vs ONNX Runtime on CPU queries is unresolved**: llama.cpp Q8_0 was 1.1× ORT fp32 in the first run and 0.5-0.6× in the timing run. Its CPU ingest is slower in both (1.7× and 6×). Its **Metal ingest is ~2× ORT CPU** (first run 19.7 vs 42-49 ms/chunk; 14.4 vs #389's clean 28). Its cold start (memory-mapped GGUF, 0.9 s spawn to ready, including a server process) beats a same-size `ort` q4 session (1.6 s).
- **Rust does not make the model faster**: native `ort` fp32 (32 ms) ≈ Python fastembed (39 ms) in the same run; the model is the cost. Rust's win is load: 0.8-2 s for a session against #389's 5.7 s Python load.
- **Caching ONNX Runtime's optimized graph had no measurable effect** on load (within the 0.8-1.3 s run-to-run spread).
- **The fp16 ONNX file is a trap on CPU**: equivalent vectors, but 1.6-3.6× slower for 20% less RSS (survey only for the cause; the model card says the activations do not support fp16).
- **CoreML/Neural Engine is not usable for this model**: NaN or garbage by default, and 1.7 s per query when forced to fp32 MLProgram (dynamic shapes recompile).
- EmbeddingGemma 2 ingests up to 3.6× faster than v1 at int8 on ORT (0.28× per chunk), which would matter for bulk ingest, but it is no better on gold evidence (§1).

### Decision

- **Model: keep embeddinggemma-300m.** Nothing tested beats it on gold evidence; smaller and static models lose 0.07-0.13 `ev_hit@10`, and EmbeddingGemma 2 is no better (-0.02 to -0.04, ±0.03).
- **Precision: Q4_K_M by default (hybrid `ev_all@10` -0.004 ±0.013 vs fp32; 621 MB RSS vs 802 MB at Q8_0, `2026-12-28-budget.md`); Q8_0 where an fp32 index must be reused.** On the pooled corpus quantization down to Q4_K_M changed gold evidence by ≤ 0.004 (±0.015). Q8_0 is a drop-in for existing fp32 vectors (cosine 0.9998), so the port can read today's index without re-embedding.
- **Runtime: undecided (llama.cpp via `llama-cpp-2` vs `ort`)**, pending a clean rerun of `tests/eval/design/stack/timing.sh`. The quality-per-byte argument for llama.cpp does not hold (the intervals overlap, and the timings were taken on a loaded machine). What the runs did show: llama.cpp Metal ingest is ~2× ORT CPU, its cold start is faster than a same-size `ort` session, and ORT is the faster CPU-only ingest path (1.7-6×); query speed flips between runs. Concurrency, either way: `ort` `Session::run` takes `&mut self` and `llama-cpp-2`'s `LlamaModel` is Send+Sync but contexts are per thread, so use one model and one session/context per worker thread. Token rerank reuses the embedder's own token states at 256-d, 1-bit, pooled 50% (~3.5 KB/chunk on cold disk, `ev_all@10` +0.078 ±0.046), not a separate late-interaction model.
- **Against the targets** (to confirm clean): first recall ≤ 1 s is met by the BM25 degraded answer if the model has not loaded within ~1.5 s (Novel ideas); idle RSS ≤ 1 GB is met by any 8-bit or 4-bit model (457-777 MB resident; fp32 ORT is borderline at 0.8-1.1 GB); recall p50 ≤ 15 ms needs the query embed under ~10 ms, which #389 measured at 7.3 ms for fp32 ORT.
- **Ingest throughput** (today ~7 notes/s): Metal batch-64 ingest is ~2× ORT CPU per chunk; on CPU-only hosts ORT is the faster ingest path.

## 2. Language

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Language | **Rust; native libraries in-process through FFI** (ONNX Runtime or llama.cpp, SQLite) | Go | tantivy (BM25, 3.2 ms at 50k notes in #389) and iroh (p2p) exist only in Rust; `ort`, `rusqlite` and `llama-cpp-2` bind C/C++ cleanly; rmcp serves MCP (§3). Go has the Tier 1 MCP SDK but no BM25 engine with block-max WAND and only a third-party iroh port. | rmcp is not a Tier 1 SDK; its 2026-07-28 support is beta. The protocol surface is small, so keep conformance tests in our own suite. |

- **Go:** the official SDK (v1.7) is Tier 1 and speaks 2026-07-28 ([go-sdk releases](https://github.com/modelcontextprotocol/go-sdk/releases), survey only). Everything else would be cgo: ONNX Runtime, SQLite and a BM25 engine. Rejected on the storage and p2p libraries.
- **Zig / C++:** no tantivy, no iroh, no maintained MCP SDK. Every layer becomes our code or C++ FFI. Rejected.
- **Rust with a native sidecar** (e.g. `llama-server` for the embedder): costs a process, a localhost hop per query and a second resident model, and buys isolation the C ABI already gives. Kept only as an option for GPU bulk ingest (§1), not for the query path.
- **Rattle** (Anthropic, released 2026-12-17): a research preview that is unmaintained, accepts no contributions, targets x86-64 Linux only and has no package registry ([coverage](https://pbxscience.com/anthropic-open-sources-rattle-a-rust-like-language-built-to-prove-code-correct/), survey only). Nothing changes the earlier ruling.

## 3. MCP framework

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Server SDK | **rmcp 3.17** (official Rust SDK) | `rust-mcp-sdk` 2.0 (third-party; implements 2026-07-28 fully; survey only) | Measured with a one-tool rmcp stdio server (`rust/src/bin/mcp.rs`, `mcp_client.py`): **spawn → `initialize` response 9.5 ms, `tools/call` round trip 0.07 ms** (p50, 200 calls, a 2 KB reply). Today's Python server, same harness: **2,380-3,650 ms** spawn → `initialize`. | Not a Tier 1 SDK; the [2026-07-28 spec post](https://blog.modelcontextprotocol.io/posts/2026-07-28/) says the Rust SDK supports it "in beta". |
| Transport | **Streamable HTTP, stateless (2026-07-28), on the one server per data dir; stdio as a thin forwarder** | one server process per stdio client | #389 chose one process per data directory. The 2026-07-28 spec retires `initialize` and `Mcp-Session-Id` (any request can reach any instance), so a stdio launcher can forward each JSON-RPC line unchanged. | Older clients still send `initialize`; rmcp serves both modes (legacy session mode). |
| Attach | stdio launch → connect to the data dir's server over a **Unix domain socket** (a named pipe on Windows); start it if absent (a lock file names the owner) | localhost TCP | No port allocation; file permissions are the auth for local clients. A forwarder costs one more ~ms-scale process spawn, measured above for a Rust binary. | Windows needs its own pipe path. |

The 2026-07-28 spec also deprecates the HTTP+SSE transport with a one-year off-ramp, and makes `Mcp-Method` / `Mcp-Name` headers mandatory on streamable HTTP (survey only).

## 4. Note parsing

### YAML frontmatter

Nineteen hand-written cases (`yaml_cases.py`): the AGENTS.md checklist (`title: Meeting: Q3 plan`, a value with `\n` that tries to inject a key, 300-char titles, no-frontmatter notes with a mid-body `---`), plus CRLF, comments, duplicate keys, a tab after the colon, block scalars, an indented stray key, an unclosed block and an empty block. The oracle is today's `parse_frontmatter` (what a reader recovers) and `set_frontmatter_field` (a one-field edit).

Does each crate parse the block, and does it recover today's `title`? (`rust/src/bin/yaml.rs`; 17 cases have a block.)

| case | saphyr 0.5 | yaml-rust2 0.13 | serde_yaml_ng 0.10 | serde_norway 0.9 | yaml_serde 0.10 | serde-saphyr 3.2 | yaml-edit 0.3 |
|---|---|---|---|---|---|---|---|
| `title: Meeting: Q3 plan` (+ other keys) | err | err | err | err | err | err | **ok, title recovered** |
| `title: Meeting: Q3 plan` (only key) | err | err | err | err | err | err | **ok** |
| duplicate `title:` keys | err | err | ok (last wins, like PyYAML) | ok | ok | err | ok (first wins) |
| tab after the colon | ok | err | ok | ok | ok | ok | ok |
| indented stray key | err | err | err | err | err | err | ok |
| the other 12 (CRLF, comments, block scalar, flow/block tags, nested relations, unicode, 300-char title, empty, …) | ok | ok | ok | ok | ok | ok | ok |
| **parsed / title matches the oracle** | 13 / 13 | 12 / 12 | 14 / 14 | 14 / 14 | 14 / 14 | 13 / 13 | **17 / 16** |
| parse µs per typical block | saphyr 4.9 · yaml-rust2 4.6 · serde_yaml_ng 6.0 · serde_norway 7.1 · yaml_serde 7.2 · serde-saphyr 12.1 · **yaml-edit 15.5-16.3** (under load) | | | | | | |

Every spec-conforming parser rejects `title: Meeting: Q3 plan` (a plain scalar may not contain `: `), so with any of them the port keeps today's three-step reader: strict parse, then re-quote bare values and retry, then a key/value fallback. `yaml-edit` is a lossless, error-recovering rowan syntax tree: it reads the malformed line as today's fallback does, in one step.

One-field edits (set `title`, add `status`), byte-for-byte:

| | result |
|---|---|
| Rust port of `set_frontmatter_field` (line splicer, value JSON-encoded) | **18 / 19 identical to the Python oracle**; the 19th is CRLF, where the oracle is wrong (below) and the port keeps `\r\n` |
| `yaml-edit` round trip (parse → print, no edit) | **17 / 17 byte-identical**, malformed cases included |
| `yaml-edit` `set("title", …)`: every byte outside the `title` line unchanged | 15 / 17: the block without a trailing newline gains one before the appended key (a correct edit), and the empty block yields no document, so nothing is edited (the splicer handles it) |
| `yaml-edit` `set("status", …)` (a new key) on every block: every original line survives byte-for-byte | **16 / 16** blocks that have a document, malformed ones included; the original block is a prefix of the output each time |
| `yaml-edit` setter with hostile values (`Meeting: Q3 plan`, `evil\ntags: [pwn]`, `# not a comment`, `[[Note#H\|alias]]`, `- dash`, `'quote`) | 6 / 6 read back as the same single string: it quotes or uses a block scalar as needed, so no key injection |
| edit cost | line splicer 0.8 µs per edit |

**Decision.** **`yaml-edit` for reads and surgical edits**, with the line splicer as the fallback when it reports errors on a key it must rewrite. It is the only candidate that reads `title: Meeting: Q3 plan` without a second pass and that edits a field while leaving every other byte (comments, quoting, malformed lines) intact. Runner-up: **saphyr** (spec-strict, maintained, fast) behind today's re-quote-and-retry reader, plus the line splicer for edits. Risks: `yaml-edit` is 0.3.x with one main maintainer (Apache-2.0, [jelmer/yaml-edit](https://github.com/jelmer/yaml-edit)); its lenient reading differs from PyYAML on duplicate keys (first wins, PyYAML last wins). Pin it, and make the 19 cases above part of the port's conformance suite. `serde_yaml` itself is archived; its forks (`serde_yaml_ng`, `serde_norway`, `yaml_serde`) all reject the malformed cases, so they buy nothing here.

**Two bugs in today's Python, found by the oracle run** (the port must not copy them):
- `set_frontmatter_field` on a CRLF note drops the opening fence's `\r` and, when it appends a key, glues it to the previous line's `\r`: `---\r\ntitle: T\r\ndate: 2026-01-01\r\n---` + add `status` gives `---\ntitle: T\r\ndate: 2026-01-01\rstatus: "done"\n\n---\r\n`, with a blank line inside the frontmatter. The Rust splicer keeps the note's line ending.
- Replacing `title` when the next line is indented (`title: T` / `  stray: indented`) deletes the indented line, because the splicer treats it as a continuation of the old value. In YAML that line is an error either way; today's reader recovers `stray` as a key, so the edit loses data the reader showed.

### Markdown: sections and wikilinks

One adversarial note (`rust/src/bin/md.rs`): `[[Note]]`, `[[Note#Heading]]`, `[[Note|alias]]`, `[[folder/Target#Sec|alias]]`, an embed `![[diagram.png]]`, an escaped `\[[not a link]]`, a link inside a fenced code block, one inside inline code, a `---` rule, a closed ATX heading (`### Third ###`) and a setext heading.

| parser | wikilinks extracted | headings |
|---|---|---|
| today: `alaya.vault.WIKILINK_RE` | Note ×3, folder/Target, diagram.png, **not a link, in code block, in inline code**, Final | (separate fence-aware line scanner) |
| pulldown-cmark 0.13 (`ENABLE_WIKILINKS`) | Note, Note#Heading, Note, folder/Target#Sec, !diagram.png (embed flagged), Final | Top, Section two, Third, Setext heading |
| comrak 1.4 (`wikilinks_title_after_pipe`) | Note, Note#Heading, Note, folder/Target#Sec, diagram.png, Final | same 4 |
| markdown-rs 1.0 | no wikilink construct | same 4 |
| µs per 2.8 KB note | regex 9.2 · pulldown-cmark 32.4 · comrak 67.8 · markdown-rs 709 | |

**Today's regex turns three non-links into graph edges**: the escaped link, the one in a code block and the one in inline code. Both CommonMark parsers skip them.

**Decision.** **pulldown-cmark** (MIT, the parser rustdoc and mdBook use): native wikilinks with the `#heading` and `|alias` kept in the destination for the adapter to split, embeds flagged as images, headings with byte offsets for sections, code-aware, and the fastest real parser here. The Markdown adapter strips `#…` and resolves zk title links or Obsidian filename links as today. Runner-up: comrak (a full AST, about 2× slower). Risk: none notable; the regex stays as the reference in the conformance suite, minus the three false edges.

## 5. Storage engines newer than #389 tested

Measured with the #389 hybrid's exact per-note catalog transaction (`catalog.py`; 10,016 LongMemEval sessions as notes, ~5 chunks each, through each engine's Python DB-API driver, WAL + `synchronous=NORMAL` where accepted, under load):

| engine | notes/s, 1 per txn | re-upsert/s | notes/s, 32 per txn | 25-note metadata fetch p50 ms | reopen ms | disk MB |
|---|---:|---:|---:|---:|---:|---:|
| **SQLite 3.53** (stdlib `sqlite3`) | **3,312** | **1,864** | **6,572** | **0.65** | 1.2 | 71 |
| Turso 0.8.4 (`pyturso`, the Rust SQLite rewrite) | 2,156 | 993 | 2,067 | 2.01 | 1.5 | 71 |
| libSQL 0.1.11 (`libsql`) | 1,951 | 1,198 | 4,202 | 0.83 | 1.6 | 71 |
| DuckDB 2.0.1 | 74 | 66 | 107 | 3.81 | 15.9 | 45 |

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Catalog | **SQLite via `rusqlite` 0.44, unchanged from #389** | libSQL | Fastest on every column above, mature, one file. Turso (MVCC `BEGIN CONCURRENT` is experimental per its README) is 1.5-3× slower on writes and 3× on reads; libSQL adds nothing alaya uses (replication is #397's job, via events); DuckDB is columnar OLAP and 45× slower on per-note transactions. | – |
| KV alternatives | not adopted | redb 5.0, fjall 3.1 | Survey only (no Python bindings, as in #389): they would replace SQL migrations and admin queries with hand-written key layouts for a catalog that is not the bottleneck (embedding is). | – |
| Re-running `bench_store` with a new engine | not done | – | The hybrid store's catalog transaction is what changes between engines; `catalog.py` isolates it. `bench_store`'s end-to-end numbers are dominated by tantivy and the arena copy (#389: flat ~860 notes/s regardless of batching). | – |

## 6. Search libraries and SIMD

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| BM25 | **tantivy 0.27** (unchanged from #389) | SQLite FTS5 | #389: 3.2 ms vs 84 ms top-50 at 50k notes (block-max WAND vs no top-k pruning). Newer Rust BM25 crates (`bm25x` 0.3, `anda_db_tfs` 0.5) are young single-purpose libraries without a segment/merge story (survey only). | BM25 parity with today's LanceDB FTS (#389 open question 10). |
| Learned sparse (#391, if it ships) | **Seismic** (`seismic` 0.2.1, Rust; ECIR 2026 work on forward-index compression) | a postings arena of our own, or tantivy with custom term weights | Built for SPLADE-style vectors with sub-ms single-thread queries on MS MARCO ([pyseismic-lsr](https://pypi.org/project/pyseismic-lsr/), survey only). #389 measured numpy postings at 0.6-2.2 ms over 250k chunks, so the query side is cheap either way; the cost is the 29-35 ms per chunk encoder. | 0.x crate; only needed if #391 ships. |
| Binary / int8 scan | **Plain Rust: `u64::count_ones` for Hamming, a plain loop for int8**, NumKong (ex-SimSIMD, `numkong` 7.8) only if a profile asks | NumKong | Measured, one thread, distances only: 262k codes (≈ 50k notes) **1.33 ms plain vs 2.24 ms NumKong**; 2M codes 11.1 vs 19.2 ms. int8 rescoring of 1,000 × 768: 28 µs plain vs 46 µs NumKong. Per-row FFI calls on 96-byte rows lose to an inlined loop; NumKong's batch (`Hammings`) API might do better but is not needed. (#389's faiss/simsimd numbers were through Python; these are native.) | NumKong is a C library behind FFI with a large kernel surface; the plain loops autovectorize. |

## 7. Graph

Measured (`graph.rs`, one thread, 20 iterations, preferential-attachment graphs, under load):

| notes | edges | own CSR PPR ms | petgraph `page_rank` ms |
|---:|---:|---:|---:|
| 1,000 | 5,490 | 0.26 | 127 |
| 3,000 | 16,442 | 0.86 | 1,252 |
| 10,000 | 54,756 | 3.9 | not run (O(V²) per iteration) |
| 100,000 | 549,178 | 53 | not run |

Leiden (`leiden.py`): 10k notes: igraph 0.14 s (modularity 0.283), graspologic-native 0.26 s (0.259); **100k notes: igraph 1.8 s (0.280), graspologic-native 3.7 s (0.260).**

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Online PPR | **Our own CSR + power iteration** (the #389 design; ~60 lines, `graph.rs`) | petgraph | petgraph 0.8's `page_rank` is O(V²·deg) per iteration: for every node it scans every node's out-edges looking for an edge to it (source, `algo/page_rank.rs`), and it has no personalized variant. Measured above. | – |
| Offline analytics (#395): Leiden | **In-process Leiden via graspologic-native's core crate `network_partitions` (MIT)** | igraph (C core, via sidecar) | igraph is 2× faster and finds higher-modularity partitions (0.28 vs 0.26) at 100k notes, but its C core is GPL-2.0-or-later, so it is out; #395 is offline, so graspologic's 3.7 s at 100k is acceptable. | `network_partitions` is not confirmed published on crates.io: vendoring or a git dependency may be needed. |
| PageRank, betweenness, paths, link prediction | **On our CSR snapshot**, hand-written (each is tens of lines on a CSR), petgraph only for BFS/Dijkstra conveniences | `graphrs`, `rustworkx-core` (survey only) | The CSR is already resident (#389); copying it into a petgraph `Graph` costs memory for algorithms we can write directly. | – |
| ~~GNN (link prediction, node embeddings)~~ | cut in the #389 review (was an optional PyG sidecar) | | | |

## 8. Token counting

2,000 corpus chunks (`micro.rs`):

| tokenizer | µs per chunk | tokens per chunk | load ms |
|---|---:|---:|---:|
| tiktoken-rs `o200k_base` | 57 | 195.3 | 136 |
| tiktoken-rs `cl100k_base` | 82 | 199.3 | 60 |
| HF `tokenizers`, Gemma (embedder's 262k vocab) | 414 | 205.7 | 1,268 |
| chars / 4 | ~0 | 238.2 | 0 |

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Token counting | **The reader model's own tokenizer when it is public** (HF `tokenizers` for open models, `tiktoken-rs` for OpenAI readers); **for Claude, a per-model calibration factor on `o200k_base`** fitted once against Anthropic's token-counting endpoint and stored in config | `chars / 4` | Budgets are the headline metric (token efficiency), so they must be counted in the reader's tokens. Claude has no public tokenizer; a calibrated local count keeps recall offline and fast. `chars/4` over-counts by 22% against o200k on this text, i.e. it wastes a fifth of every budget; o200k counts a chunk in 57 µs, so exact counting is affordable on every recall (25 hits ≈ 1.4 ms). | Calibration drifts when the reader model changes; re-fit per model id. |

## 9. p2p and sync (#397): a spike

A small spike (`rust-iroh/`), not a build: two iroh 1.7 endpoints in one process, relays disabled, dialing by public key plus direct address. Measured (under load): bind 8.3 ms per endpoint, connect (QUIC + TLS handshake) **4.3 ms**, a 200 B event round trip on a fresh bidirectional stream **0.22 ms** p50, and 17 MB/s for a 64 MB single-stream transfer over loopback (untuned flow-control defaults; not a bandwidth claim). Release binary 16 MB.

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Transport | **iroh 1.x** (QUIC, dial by public key, hole punching and relays) | libp2p | iroh core reached 1.0 in 2026 and is at 1.7.0; key-addressed endpoints match the author keys in the #389 event log. Spike numbers above. | The protocol crates are still 0.x: iroh-blobs 0.105, iroh-docs 0.101, iroh-gossip 0.103 (`cargo info`). Pin them. |
| Replicating memory | **Our signed event log as a grow-only set of content ids**, reconciled by range-based set reconciliation (the technique iroh-docs uses) | iroh-docs as the store | #389 already makes events append-only, content-addressed and signed, so a set union is the merge. iroh-docs would add a second store beside the catalog. | "Forget" semantics for replicated events (#389 open question 9). |
| Note text CRDT | **None by default.** Loro 1.21 only if two peers must co-edit one note | Automerge 0.13, Yrs 0.28 | Notes are files with one writer; events replicate, not text. Loro is MIT and Rust-native (its own benchmarks, [loro.dev](https://loro.dev/docs/performance/native), survey only). | A CRDT would store note text twice. |
| Clock | **Hybrid logical clock** per event: `uhlc` 0.9 (EPL-2.0 OR Apache-2.0) or ~50 lines of our own | – | Orders events across peers without trusting wall clocks. | – |
| Ids and signatures | **BLAKE3** content ids, **ed25519-dalek 3.0** signatures | – | Measured: BLAKE3 of a 1 KB chunk 2.3 µs, ed25519 sign of a 200 B event 19 µs, verify 45 µs (one thread, under load). Against a 28 ms chunk embedding, both are free. | – |

## 10. Distribution

| | choice | runner-up | what decides it | risks |
|---|---|---|---|---|
| Binary | **One Rust binary per target, with the winning embedder runtime linked statically** (`ort`'s prebuilt static libraries, or llama.cpp via `llama-cpp-2`; undecided, §1) | the runtime shipped as a dylib | Measured: the bench `embed` binary (`ort` + ONNX Runtime + `tokenizers` + `model2vec-rs`, release, unstripped) is **36 MB** and links only system libraries (`otool -L`: libc++, libSystem, Foundation, CoreML, libiconv). The iroh spike alone is 16 MB, the rmcp server 4.2 MB. | `ort` 2.0 is still a release candidate (rc.15). Prebuilt targets: macOS arm64/x64, Linux x64/arm64, Windows x64 ([ort docs](https://docs.rs/crate/ort/latest), survey only; not cross-compiled here). |
| Cross-compiling | `cargo build` on native CI runners per OS | `cargo-zigbuild` for Linux from macOS | ONNX Runtime (or llama.cpp) and SQLite are C/C++; native runners avoid C++ cross toolchains. | Windows mmap and fsync semantics are untested (#389 open question 11). |
| Model | **Downloaded on first use into the data dir, pinned by BLAKE3 hash, never bundled** | bundled in the binary | The model is 230-1,240 MB depending on precision (§1); bundling it multiplies every release by every target. BM25 can serve a degraded first recall while it downloads or loads (Novel ideas). | Offline installs need `--model-path`. |
| `ort` default on macOS | **Pin the CPU execution provider** | `ort`'s default device policy | **`ort` 2.0's default policy (`MaxEfficiency`) registers CoreML on macOS**, and CoreML gives NaN for embeddinggemma (§1). Our first Rust runs went through CoreML without asking: EmbeddingGemma 2 failed with a CoreML shape error and LEAF ran about 2× slower, until `with_auto_device(PreferCPU)`. | A silent quality failure if left at the default. |

## Novel ideas

| idea | measured? | verdict |
|---|---|---|
| **Static embedder** (model2vec `potion-retrieval-32M`): µs queries | yes | **Reject as the main embedder.** Queries cost 2-6 µs, but `ev_hit@10` drops 0.134 dense-only and 0.100 hybrid against fp32 (±0.04), and hybrid potion (0.470) is below BM25 alone (0.570, pooled-corpus figure). Where a model-free fallback is needed, BM25 is the better one. |
| **Quantize only the query encoder**, keep fp32 document vectors (no re-embed) | yes | **Adopt for the query side if its latency wins.** int8 / Q4_K_M / Q4_0 query encoders against the fp32 corpus: `ev_hit@10` +0.002 / +0.002 / +0.004 (±0.009-0.014), top-10 overlap 0.96 / 0.93 / 0.90. ORT q4 queries: -0.013 ±0.017. |
| **Asymmetric small query encoder** (MongoDB LEAF `mdbr-leaf-ir`, 23M, aligned to `snowflake-arctic-embed-m-v1.5`) | yes | **Reject these models; the technique is not needed.** LEAF asymmetric loses 0.113 (dense) and 0.121 (hybrid) against fp32 embeddinggemma, because its teacher (arctic-embed-m-v1.5) is itself 0.09 behind on this workload. A LEAF-style student distilled into *embeddinggemma's* space would be the version worth having, but today's query embedding already fits the 15 ms budget (§1), so training one buys little. |
| **BM25-first cold start**: serve recall from tantivy if the embedder has not loaded within ~1.5 s | partly | **Adopt as a degraded answer, not for quality.** On the single-user ruler BM25 is `ev_hit@10` 0.783 against dense 0.875 and hybrid 0.908 (`2026-12-27-single-user-lme-m.md`); the pooled-corpus tie (0.570 BM25 vs 0.570 hybrid) is an artefact of mixing 470 users (`2026-12-27-fusion-audit.md`). Opening tantivy (#389: tens of ms) and answering with BM25 keeps the first recall inside the target whatever the model load costs; dense joins when the model is ready. |
| **Binary-native embedders** (models trained for 1-bit codes) | yes, for the models in hand | **Not needed.** The three-stage scan keeps the model's own top-10 at `bin3_rec10` 0.990-0.998 for every model tested (fp32 gemma 0.998); a model trained for binary codes has at most 0.002 to gain at this scale. |
| **EmbeddingGemma 2** (2026-09, Apache 2.0, 8K context, MRL, multimodal) | yes | **Do not switch now.** -0.021 dense / -0.036 hybrid against v1 (±0.03), with no latency or memory win at the same precision (§1 cost table). Keep it as the candidate for code and image sources and for late chunking (8K context); re-test when those adapters land. |
| **Late chunking / contextual chunk embeddings** (#380) | no | **Revisit with #380 on a long-context model.** EmbeddingGemma 1 truncates at 2,048 tokens; EmbeddingGemma 2's 8K context makes late chunking of whole notes possible. alaya already has `late_chunking.py` for jina-v3. |
| **GPU / Neural Engine for ingest** | yes | **Adopt the GPU for bulk ingest if llama.cpp is the chosen runtime (Metal, and CUDA on Linux); reject CoreML/ANE.** llama.cpp Metal Q8_0 embedded at ~2× ORT CPU's rate: 19.7 vs 42-49 ms/chunk in the first run, and 14.4 ms/chunk (batch 64, full 52k corpus, GPU shared with another job) against #389's clean ORT 28 ms. ONNX Runtime's CoreML EP gives NaN (fp16 activations) or, forced to fp32 MLProgram, 1.7 s per query because dynamic shapes recompile. Queries stay on the CPU, where a single sequence has no GPU launch overhead. |
| **Speculative recall for the #386 prompt hook** | no (arithmetic) | **Not worth it.** The whole default recall is ~12-15 ms in-process (#389) and the hook's cost is spawning a client and connecting; a 6 ms native spawn plus an LRU query cache (already in `embedder.py`) cover it. Speculating on partial prompts spends embeddings on text that changes. |
| **WASM plugins for source adapters** | no | **Cut in the #389 review.** |
| **2026 agent-memory work** | no | HIPPOCAMPUS ([arXiv 2602.13594](https://www.arxiv.org/pdf/2602.13594)) replaces dense vectors with binary signatures over token streams: consistent with the binary-first scan, but its signatures are random-indexing, not neural. True Memory ([arXiv 2605.04897](https://arxiv.org/pdf/2605.04897)) runs agent memory as one SQLite file on edge devices: the same catalog-centred shape as #389. Neither changes the design. Survey only. |

## Not run, and caveats

- **Load:** every timing ran with the GPU and memory bus saturated by another project's jobs (see the top). Ratios within the run are the result; absolute values need the clean rerun.
- **Not run:** candle (no EmbeddingGemma model in candle; survey: fastembed-rs runs it through ONNX), MLX (Apple-only; `mlx-community` bf16/4-bit weights exist, survey only), CUDA (no NVIDIA GPU here), the gated QAT checkpoints, ONNX int8 on the full corpus (too slow, stopped), `llama-cpp-2` in-process (llama.cpp was driven through `llama-server`; in-process removes the ~0.1-0.3 ms HTTP hop), cross-compiling for Linux/Windows.
- **Gold metrics are retrieval-only** on a pooled corpus (relative, not comparable to `models.py`'s 0.700). Answer accuracy was not run, as instructed. The hybrid is a min-max linear proxy, not LanceDB's exact reranker.
- **Requantized GGUFs** (Q6_K, Q5_K_M, Q4_K_M, Q4_0) were made from Q8_0, so they carry Q8's error too; a conversion from fp32 would drift slightly less.
- **EmbeddingGemma 2 GGUF parity** was checked against sentence-transformers in bf16 (its native dtype), not fp32.
- `parity_st.py` and the CoreML runs downloaded the multimodal EmbeddingGemma 2 checkpoint; only its text tower was used.

## Reproduce

```bash
export ALAYA_DESIGN_WORK=/tmp/alaya-design      # scratch: vectors, models, stores (several GB; delete afterwards)
export ALAYA_LME_DATA=tests/eval/longmemeval/data/longmemeval_s_cleaned.json
P="uv run --no-sync python -m tests.eval.design"
$P.embed_corpus --n 50000                        # #389's 50k fp32 vectors (~25 min)
$P.stack.corpus                                  # 52,662-chunk labelled corpus (50k + gold supplement)
$P.stack.base_join --shared $ALAYA_DESIGN_WORK   # fp32 baseline for all 52,662 rows
$P.stack.embed --variant gguf-q8 --batch 64      # one fresh process per variant; see VARIANTS in embed.py
$P.stack.embed --variant ort-q4 --sample 2000    # sampled: timing + query-only drift
uv run --no-sync --with bm25s python -m tests.eval.design.stack.score
$P.stack.yaml_cases                              # oracle cases for the YAML bench
cd tests/eval/design/stack/rust && CARGO_TARGET_DIR=$ALAYA_DESIGN_WORK/target cargo build --release
#   bins: embed (ort / model2vec-rs cold+warm), yaml, md, micro (scan, tokens, crypto), graph, mcp
uv run --no-sync python tests/eval/design/stack/mcp_client.py -- $ALAYA_DESIGN_WORK/target/release/mcp
uv run --no-project --with pyturso --with libsql --with duckdb --with numpy python tests/eval/design/stack/catalog.py 20000
uv run --no-project --with graspologic-native --with igraph python tests/eval/design/stack/leiden.py
cd tests/eval/design/stack/rust-iroh && cargo run --release
bash tests/eval/design/stack/timing.sh           # the whole timing battery, sequential (~45 min, idle machine)
```

The requantized GGUFs come from `llama-quantize --allow-requantize embeddinggemma-300M-Q8_0.gguf eg300m-rq-<type>.gguf <type>` into `$ALAYA_DESIGN_WORK/models`. llama.cpp variants need `llama-server` on `PATH` (build 12774 here). Benchmark-only dependencies come in through `uv run --with` or the scratch Cargo crates; runtime dependencies are unchanged.
