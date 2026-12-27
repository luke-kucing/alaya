# Changelog

All notable changes to `alaya-mcp`. Versions follow [semantic versioning](https://semver.org/); while
the major version is 0, a minor bump may break compatibility.

## 0.8.0 — 2026-12-27

### Upgrade notes

- **Search stays fast as the vault grows** (`index/store.py`, `index/reindex.py`): the LanceDB index
  is now compacted after a full reindex and every 100 note writes. Before, every write left a fragment
  that each query scanned, so recall at 5,000 notes took 187 ms instead of 34 ms. Existing indexes are
  compacted on the next reindex or after 100 writes. Old versions are removed after LanceDB's default
  7-day retention, so disk use drops a week later. (#387)
- **`memory_recall` runs graph expansion for multi-hop questions by default**: `graph_expand` now
  defaults to unset. It turns on for questions that reach the answer through an unnamed linked note
  ("the service that incident X hit"); pass `true` or `false` to force it. (#364, #368)
- **`memory_recall` output changed**: each note's header shows its date when it has one (#370). A
  note's share of the budget now holds its best chunk plus the turns or paragraphs that match the
  query, in document order with `…` between gaps (#377, #393). The response never exceeds
  `budget_tokens` (two small overruns fixed).

### Added

- **`min_score` abstention** for `memory_recall`: return nothing when no hit's reranker relevance
  reaches it. Off by default; see docs/benchmarks/longmemeval.md for calibration. (#331, #336)

### Fixed

- **Recall quality**:
  - A note's 2nd and 3rd chunks rank by decayed score instead of a fixed penalty, so strong evidence
    fits the budget. LongMemEval evidence in a 2k context goes from 0.78 to 0.90. (#365, #369)
  - For "current" questions, the newer of two close notes about the same entity leads (#346, #351).
  - Dream fact cards are dated by `valid_from`, not consolidation time (#361).
- **Graph**:
  - PPR expansion reaches 2-hop notes (#339, #352).
  - Same-stem Obsidian links resolve (#340, #349).
  - `search_notes` graph expansion uses the backend's link resolution (#338, #341).
  - Folder-qualified, case-insensitive wikilinks resolve in `vault_graph` and graph RAG (#328, #330).
- **Memory**:
  - A note that supersedes another never expires (#344, #348).
  - `memory_dream` offers earlier notes as supersession candidates, searched per sentence (up to 6
    per note) and with a value-replacement rule. Dream recall goes from 0.52 to 0.86 with precision
    1.0 on the outdated-facts eval. (#345, #354, #367, #371)

### Benchmarks

- New evals: abstention (#331), running costs (#332), outdated facts (#333), a seeded note vault
  (#334), and end-to-end answer accuracy with a reader and a judge (#335). The reader and judge can
  run through local `claude` / `agy` CLI logins (#363).
- First full answer-accuracy runs (Claude Haiku reader, Gemini judge, 2k context): LongMemEval-S
  78.6%, LoCoMo 80.3%, which is 93% of the full-context score with about 9× fewer tokens. See
  docs/benchmarks/accuracy.md. (#375)
- Why recall slowed with vault size: docs/benchmarks/recall-scaling.md (#387).

## 0.7.0 — 2026-12-03

### Upgrade notes

- **PDF ingest is now an optional extra** (`pdf`): PyMuPDF is AGPL-3.0, so it is no longer installed
  by default. Install `alaya-mcp[pdf]` (`uv sync --extra pdf`) to keep ingesting PDFs; without it,
  `ingest` returns an error that says so. (#325)
- **One-time background reindex on first start** (LanceDB): the index format moves to 3 because
  late-chunked vectors were all the note mean. Search works meanwhile. Qdrant has no format marker,
  so Qdrant users should run `reindex_vault` once. (#312)
- **Qwen3 models no longer use late chunking by default**: their query pooling doesn't match it.
  `ALAYA_LATE_CHUNKING=1` still forces it on. (#312)
- **URL ingest behind `HTTPS_PROXY` fails closed**: the fetch now pins the SSRF-checked IP, and
  httpcore's proxy path doesn't carry the TLS server name. (#324)
- **Confirm tokens are single-use**: retrying an executed destructive call needs a fresh preview. (#318)

### Security

- **URL ingest pins the checked IP and caps the body** (`tools/ingest.py`): each hop connects to the
  address `_validate_url` approved (Host header and TLS SNI keep the real name), closing a DNS
  rebinding gap; DNS failures are errors; bodies over 20 MB are rejected. (#324)
- **Single-use confirm tokens** (`confirm.py`): a retried `push_external` or `clear_inbox_item` can no
  longer run twice; tokens carry a nonce. (#318)
- **`memory_dream` supersessions are scoped** (`tools/consolidate.py`): LLM output can only supersede
  notes in the current batch or `memory/` cards; the rest come back as `supersessions_skipped`. (#319)
- **`update_tags` validates tag names** (`tools/write.py`): a newline in a tag could inject body text. (#320)
- **Every MCP tool is classified** as confirm-guarded or safe by an invariant test; CI runs Python 3.14. (#326)

### Fixed

- **Several stdio clients on one vault** (`server.py`, `watcher.py`, `index/store.py`): one process
  holds the watcher lock and others take over within 30 s; upserts take a cross-process lock; indexing
  runs on a background worker instead of inside tool calls; a second process no longer crashes at
  startup. (#302, #303, #307, #308)
- **Search quality**: `## ` lines inside code fences aren't headings (chunker, section tools,
  `append_to_note`, tasks) (#311); the remote reranker keeps raw-logit order (#313); `rerank=True`
  applies to short queries (#314); the sparse index rebuilds when the sparse model changes (#317).
- **Qdrant backend**: date filters no longer crash, `vector_search` returns cosine scores, and a
  second process's lock failure shows in `vault_health`. (#315)
- **Graph**: links and relations no longer overwrite a note node's title and metadata. (#316)
- **Obsidian links**: folder-qualified and case-insensitive wikilinks resolve correctly in
  `resolve_wikilink`, backlinks, outlinks, and rename; rename keeps the title as the filename. (#295, #298, #327)
- **Frontmatter**: one parser everywhere; malformed lines keep list values and drop keyless lines. (#289, #297)
- **Reindex**: an unreadable note is skipped (and reported) instead of aborting the rebuild; archived
  notes are never indexed. (#290, #305)
- **Watcher**: one debounce thread; `raw/` files are debounced and files moved into `raw/` are ingested. (#303, #304)
- **Enrich**: summaries are stored as notes; proposition paths are validated. (#306)
- **Memory**: checkpoint wikilinks are path-qualified; consolidation doesn't overwrite a card that
  shares a title. (#294, #300)
- **Ingest / external**: re-ingesting a source keeps the existing note; exact URL dedupe and safe
  labels; GitLab subgroup URLs parse; provider errors use structured `ERROR [EXTERNAL]` codes. (#291, #292, #321, #322)
- **Smaller fixes**: `rename_note` only edits the frontmatter title; capitalised person mentions match;
  token truncation keeps newlines; `clear_inbox_item` can't remove the `# Inbox` header; `get_todos`
  doesn't double-count overlapping directories; `audit.jsonl` rolls over at 10 MB. (#288, #293, #299, #322)

## 0.6.4 — 2026-11-30

### Security

- **Host/Origin validation in HTTP mode** (`server.py`): `--http` now turns on FastMCP's host/origin
  guard, so requests with a foreign `Host` get 421 and foreign browser `Origin`s get 403. Without
  `ALAYA_HTTP_TOKEN`, a web page could previously reach a loopback server through DNS rebinding.
  Extra hostnames go in `FASTMCP_HTTP_ALLOWED_HOSTS`.

## 0.6.3 — 2026-11-30

### Security

- **Two-phase confirmation on `push_external`** (`tools/external.py`): wrapped `push_external` in
  `guard()` with a preview of the note title, labels, target provider, and body snippet so
  irreversible external publishing requires an explicit `confirm_token` just like `move_note`,
  `rename_note`, and `delete_note`. (#250)
- **Blocked Tailscale / CGNAT SSRF range (`100.64.0.0/10`)** (`tools/ingest.py`): switched
  `_validate_url` IP filtering from `is_private`/`is_loopback`/`is_link_local`/`is_reserved` to
  `not addr.is_global`, closing Tailscale and IPv4-mapped IPv6 bypasses. (#250)

### Fixed

- **Preserved hand-written frontmatter on single-field edits** (`vault.py`, `tools/consolidate.py`,
  `tools/structure.py`, `tools/graph.py`, `tools/memory.py`): moved `set_frontmatter_field()` into
  `vault.py` and used it across consolidation stamping, `delete_note(reason=...)`,
  `graph_add_relations`, and `memory_supersede` so malformed YAML (e.g. `title: Meeting: Q3 plan`)
  is never wiped or crashed and values containing `:` or newlines stay valid YAML. (#250)
- **Fixed aliased, heading, and folder wikilinks across rename and Obsidian backlinks** (`vault.py`,
  `tools/structure.py`, `cache.py`, `backend/obsidian.py`, `tools/graph.py`, `index/graph_rag.py`,
  `index/graph_store.py`): centralized `WIKILINK_RE` / `extract_wikilinks` / `wikilink_prefix_pattern`
  in `vault.py` so `rename_note` and previews update `[[Old|alias]]` and `[[Old#Heading]]`, Obsidian
  backlinks resolve `#Heading` and `folder/` links, `cache.warm()` picks the shortest path on stem
  collisions (matching Obsidian), and `preview_delete` passes `backend` to link-key resolution. (#250)
- **Fixed `update_tags` on Obsidian YAML-tag notes and mid-body horizontal rules** (`tools/write.py`):
  edits the YAML `tags` list in-place when present in frontmatter and only treats `---` on line 0
  as frontmatter. (#250)
- **Rejected punctuation-only rename titles & capped slugs at 80 chars** (`vault.py`,
  `tools/structure.py`, `tools/write.py`, `tools/ingest.py`, `tools/consolidate.py`,
  `tools/enrich.py`): consolidated `slugify()` into `vault.py` with an 80-character cap and rejected
  titles like `"???"` in `rename_note` / `preview_rename` before creating hidden `.md` files. (#250)
- **Upgraded per-path locking to cross-process POSIX `fcntl.flock` and locked all write paths**
  (`tools/_locks.py`, `tools/consolidate.py`, `tools/graph.py`, `tools/ingest.py`): combined
  thread-reentrant `RLock` with per-path temp lockfiles so multiple stdio server processes sharing a
  vault cannot lose concurrent writes, and wrapped the 4 previously unlocked write paths. (#250)
- **Eliminated `raw/*.md` double-indexing** (`watcher.py`, `index/reindex.py`): skipped `raw/`
  drop-in staging files in `_debounced_upsert` and all `reindex.py` scans. (#250)
- **Python 3.14 startup compatibility & cleanup** (`server.py`, `audit.py`): replaced
  `asyncio.get_event_loop().run_until_complete(...)` with `asyncio.run(...)`, removed hardcoded
  `.zk` fallback in `audit.py`, and deleted the unused `src/alaya/config.py` shim. (#250)

### Engineering Guardrails

- Added mechanical CI Semgrep rules (`.semgrep/rules.yml`), AST/registration architectural invariant
  tests (`tests/unit/test_invariants.py`), and `AGENTS.md` / `CLAUDE.md` checklists preventing
  duplicate vault helpers, unlocked tool writes, missing confirmation tokens, `get_event_loop()`,
  and `is_private` SSRF checks from regressing.

## 0.6.2 — 2026-11-30

### Security

- **Hardened `resolve_note_path`** (`vault.py`, `write.py`, `memory.py`) to reject paths traversing
  protected vault directories (`.git`, `.zk`, `.obsidian`, `.venv`, `__pycache__`, `.trash`) and
  require a `.md` extension unless `allow_dir=True`, preventing note tools from writing `.git/config`
  or non-Markdown files. (#248)
- **Fixed SSRF redirect bypass** in `ingest._fetch_url`: switched to `follow_redirects=False` and
  manually validates every `Location` hop (up to 5 hops) with `_validate_url()` *before* sending
  each request. (#248)

### Fixed

- **Fixed Obsidian vaults flipping to `zk` on second launch**: initialized vector & graph stores with
  `backend.config.vectors_dir` / `backend.config.data_dir` before `_register_health_tool`, added
  `resolve_data_dir()` fallback, and updated `detect_vault_type()` to check `.zk/config.toml` before
  `.obsidian/` (rescuing any Obsidian vault with a stray `.zk/vectors/`). (#248)
- **Fixed Obsidian YAML tags not being indexed**: unified `parse_note()` on `yaml.safe_load` via
  shared `parse_frontmatter()` so YAML block lists (`tags:\n  - k8s`) and flow lists
  (`tags: [k8s, infra]`) are properly indexed for `search_notes(tags=[...])`. (#248)
- **Normalized emitted `NoteEvent` paths** across `write.py` and `structure.py` so caller paths like
  `./ideas/x.md` no longer leave ghost or duplicate index rows. (#248)
- **Unified file watcher through `NoteEvent` + added `on_moved` + mtime deduplication**: deleted
  duplicate watcher indexing code (so external edits now update the graph store and honor late
  chunking), added rename & atomic-save handling via `on_moved`, and replaced the 30-second skip
  window with `mtime_ns` comparison so human edits right after tool writes are never dropped. (#248)
- **Made `ingest` durable across reindexes**: URLs, PDFs, and `.txt`/`raw/` drops now persist as
  Markdown notes in `default_external_dir` with `source:` frontmatter and index into both vector
  and graph stores so `reindex_all` and model re-embeds never wipe them. (#248)
- **Fixed concurrent `upsert_note` chunk duplication** with a per-`(store, path)` lock, updated
  `EventType.MOVED` to sync both vector/sparse and SQLite graph stores, deduplicated `_SKIP_DIRS`
  into `vault.py`, and replaced `reindex_all`'s 100k cleanup cap with `store.get_indexed_paths()`. (#248)

### Docs

- Tightened benchmark reporting across `README.md`, `docs/benchmarks/longmemeval.md`, and
  `docs/benchmarks/locomo.md`: disclosed LongMemEval tuning vs LoCoMo holdout, separated 470q
  uncached vs 60q cached `LateOn` & `minicoil` slice tables, documented `trim-0.25`'s multi-hop
  tradeoff, added the 2k `recall_all` sign test, and labeled `make eval-graph-dream` accurately as
  a 6-question-per-suite smoke/regression eval. (#248)

## 0.6.1 — 2026-11-29

### Added

- **Adaptive token trimming (`relevance_margin`)** on `memory_recall` and `get_memory_context`:
  - `relevance_margin=0.15`–`0.25` (fast zero-reranker path): trims trailing chunks below
    `top_score * (1 - margin)` at zero extra latency — beating 1k/2k `base` on LongMemEval-S
    (**+7.6 pp / +4.4 pp `evidence_hit`** in **14% / 40% fewer tokens**, `p ≤ 5.5e-3`, 99.8 ms)
    and reaching **91.2% `evidence_hit_any` in 1,341 tokens (16.6× compression, 66% fewer tokens)**
    on LoCoMo. (#244, #245, #246)
  - `relevance_margin >= 1.0` (e.g. `2.0`, auto-enables reranking when available): keeps chunks
    within `margin` raw logits of the top hit (**91.7% `evidence_hit` in 2,406 tokens** on
    LongMemEval-S). (#244)
- **LoCoMo retrieval & token-efficiency benchmark** (`tests/eval/locomo/run.py`, `make eval-locomo`,
  `.github/workflows/locomo.yml`, `docs/benchmarks/locomo.md`) and **Phase 3 Graph PPR / Phase 4
  Dreaming eval suite** (`tests/eval/graph_and_dream/run.py`, `make eval-graph-dream`). (#244, #245)
- **Benchmarks updated** with verified **323× faster cached `LateOn`** latency (**25,600 ms → 79.3 ms**
  on 2-vCPU CI runners via `LateVectorCache`), full 500-question `trim-0.25`, and tri-modal
  `minicoil` results. (#246)

### Changed

- **Upgraded HyDE (`hyde.py`) to real LLM-backed query-document blending** using `ALAYA_LLM_URL`
  (`get_llm_backend()`) and retired the static boilerplate template fallback (returns raw query
  embedding unchanged when no LLM is configured). (#244)

### Fixed

- Fixed `expand_with_bitemporal_graph` seeding PPR from all 20 diluted candidates and appending
  graph hops after slot #20 outside `budget_tokens`; PPR now seeds from top anchors and boosts
  2-hop connected notes ahead of unconnected decoys without double-weighting memory confidence
  (`+33.3 pp` multi-hop lift on `make eval-graph-dream`, `0%` spoiler leaks). (#244)
- Fixed `SqliteGraphStore` edge and neighbor canonicalization so extensionless `relations:` targets
  resolve directly to `note:` nodes for both PPR and `graph_query`. (#244)

## 0.6.0 — 2026-11-29

### Added

- **Multi-chunk `memory_recall` & per-embedder hybrid defaults**: `memory_recall` now retrieves up
  to 3 chunks per note with scale-invariant rank diversity (`rank_penalty=3`), grouped document-order
  rendering, and exposed `rerank: bool = False` on `memory_recall` and `get_memory_context`. On the
  full 500-question LongMemEval-S benchmark, 4k-token chunk-level `evidence_hit` jumps **+20.4 pp**
  to **90.4%** (**97.9%** session `recall_all`, **91.7%** `evidence_hit` in 2,406 tokens with
  `decide-rel-2`). (#235, #236, #241)
- **Reveal-safe `max_chapter` temporal gating** on `memory_recall` and `/memory/context` so
  story-world / chronological vaults never leak facts introduced after a specified chapter. (#234)
- **Modern models & swappable `Reranker` protocol**: registered `qwen3-0.6b`, `qwen3-0.6b-q`, and
  `arctic-m-long`; unified second-stage reranking behind a `Reranker` protocol supporting ONNX
  cross-encoders (`jina-v1-turbo`, `jina-v2`, `bge-v2-m3-int8`), ONNX late-interaction MaxSim
  (`lateon`, `mlateon`, `colbert-small`, `jina-colbert-v2`), remote HTTP `/rerank` endpoints
  (`ALAYA_RERANKER_URL`), and `sentence-transformers` fallback. (#237)
- **Pre-computed `float16` token-matrix cache (`LateVectorCache`)** for `LateOn` / ColBERT MaxSim
  rerankers: passage token matrices are pre-computed during indexing (`upsert_note`) and cached in
  embedded SQLite (`late_vectors.db`) + an in-memory LRU, eliminating per-query passage re-encoding.
  (#242)
- **Modular storage, learned-sparse, and LLM protocols**: added `VectorStore`, `GraphStore`,
  `SparseEncoder`, and `LLMBackend` protocols; swappable `ALAYA_INDEX_BACKEND` (`lancedb` default,
  optional embedded `qdrant` local mode); optional tri-modal learned-sparse SQLite inverted index
  (`ALAYA_SPARSE_MODEL=minicoil/splade/opensearch-v3/bm42`); and `OpenAICompatibleLLM`
  (`ALAYA_LLM_URL`, defaulting to `inkling-2-mini`). (#238)
- **Markdown-native bi-temporal knowledge graph & HippoRAG-2 PPR**: added `SqliteGraphStore`
  (`ALAYA_GRAPH_BACKEND=sqlite`) synced from `relations:` frontmatter + wikilinks, time-gated NumPy
  Personalized PageRank, `memory_recall(graph_expand=True)` with real note body text, and MCP tools
  `graph_query` and `graph_add_relations`. (#239)
- **Pure-ONNX Late Chunking & sleep-time vault consolidation ("dreaming")**: added zero-PyTorch
  ONNX token-level late chunking (`ALAYA_LATE_CHUNKING`) plus `memory_consolidation_queue`,
  `memory_commit_consolidation`, and `memory_dream` for both host-agent and local-LLM
  (Inkling 2 Mini) vault maintenance. (#240)

### Changed

- **Default embedding model promoted to `embeddinggemma-300m`** (with `default_hybrid_weight=0.7`,
  replacing `nomic-v1.5` as `DEFAULT_MODEL_KEY`). Existing vaults detect the model change and
  re-embed automatically in the background on next startup; set `ALAYA_EMBEDDING_MODEL=nomic-v1.5`
  to stay on Nomic. (#242)

### Fixed

- Bounded the multi-chunk cross-encoder rerank pool to ≤60 chunks and added unfiltered backfill when
  inferred relative temporal queries return too few results. (#236)
- Fixed a LanceDB `LinearCombinationReranker` edge case where a single (or tied) BM25 keyword hit
  had its min-max normalized `_score` collapsed to `0.0`, erasing the keyword boost against
  non-matching chunks. (#242)

## 0.5.0 — 2026-11-28

### Added

- Registered `embeddinggemma-300m`, `granite-small-r2`, and `potion-retrieval-32m` in
  `ALAYA_EMBEDDING_MODEL`. (#226)
- Cross-encoder reranking (`rerank=True`) now defaults to `fastembed`'s 8K ONNX model
  (`jinaai/jina-reranker-v1-turbo-en`, no PyTorch required), configurable via
  `ALAYA_RERANKER_MODEL` with automatic fallback to `sentence-transformers`. (#231)
- Optional weighted hybrid fusion via `ALAYA_HYBRID_WEIGHT` (0..1) using LanceDB's
  `LinearCombinationReranker` alongside the default RRF. With `embeddinggemma-300m` and
  `ALAYA_HYBRID_WEIGHT=0.7`, LongMemEval-S reaches 0.987 session `recall_all` at 4k tokens while
  lifting chunk-level `evidence_hit` +10.2 points over dense-only. (#231, #232)
- Sharded LongMemEval-S benchmark workflow (`longmemeval.yml`) with BM25/dense baselines,
  chunk-level `evidence_hit`, abstention evaluation, and full results write-up in
  `docs/benchmarks/longmemeval.md`. (#222, #223, #227, #228, #230, #231, #232)

### Fixed

- Native LanceDB hybrid search actually runs instead of silently throwing and falling back to
  vector-only; corrective RAG now retries only when the original query returns nothing; inferred
  temporal windows fall back to unfiltered search when empty. (#224)
- Embedding batches are bounded by `batch × longest²` so a single long chunk can no longer OOM
  indexing. (#225)
- Preserved full floating-point precision when deduplicating and sorting RRF/vector results
  (previously 3-decimal rounding before comparison let worse chunks overwrite rank-1 chunks and
  collapsed top RRF ranks into ties), and displayed hybrid scores to 3 decimals. (#229, #231)
- `keyword_search` reads LanceDB's `_score` column (returning positive BM25 scores instead of
  `0.000`), and `_vector_search` explicitly uses `.metric("cosine")` instead of LanceDB's default
  squared L2. (#231)
- `nomic-v1.5-q4` now loads fastembed's quantized `nomic-ai/nomic-embed-text-v1.5-Q` instead of
  silently running fp32; `embeddinggemma-300m` formats each note's `title:` per its model card.
  (#231)
- Tightened default chunk size to 384 estimated tokens (splitting oversized prose paragraphs and
  sub-chunking long daily entries), added `Date:` and working `Section:` metadata prefixes, and
  unquoted YAML frontmatter dates in `parse_note`. (#231)
- `store_propositions` and `store_summary` now set `note_type: ""` so default `search_notes`
  includes them, and `reindex_all` preserves `_summaries/*` and builds the FTS index up front
  using LanceDB's non-deprecated `FTS()` API. (#231)

## 0.4.0 — 2026-11-26

### Added

- `append_todo(path, task, section="Tasks")` adds a `- [ ]` task to the end of a note's section list,
  creating the section if missing and stripping accidental checkbox prefixes. (#148)
- `vault_health` reports index lag (notes edited since the last index write, and how long ago),
  whether a background reindex or re-embed is running (with progress), the active embedder (model and
  dims, flagged when the index was built with a different one) and the store. (#162)
- `ALAYA_EMBEDDING_URL` embeds through an OpenAI-compatible endpoint (oMLX, vLLM, Ollama, OpenAI)
  instead of local ONNX. It falls back to ONNX with a warning if the endpoint is down at startup, and
  switching to or from it triggers the background re-embed. (#159)

## 0.3.1 — 2026-11-26

### Fixed

- Chunking splits any paragraph over 2048 tokens (by line, then by width), so one huge paragraph
  no longer becomes a single chunk that takes 17 GB+ to embed. (#211)
- Search no longer drops results scoring under 0.2. Hybrid scores run low, so gold hits were cut
  before the limit or token budget applied. LongMemEval recall_all at 4000 tokens: 0.681 → 0.874. (#190)
- `rerank=True` maps cross-encoder logits to 0..1. Raw, mostly negative logits were being filtered
  out, which left about 45% of queries with no results. (#190)
- Indexing embeds 16 chunks per batch instead of fastembed's default 256. A note with ~200
  chunks (a large ingested document) peaked at 36 GB; it now peaks at about 4 GB. (#212)

## 0.3.0 — 2026-11-25

### Added

- `GET /memory/context?q=...&k=3` in `--http` mode returns the top-k vault chunks as JSON for
  pre-flight middleware. It requires `ALAYA_HTTP_TOKEN` when that is set. (#146)
- `get_memory_context(query, vault, k=3)` in `alaya.tools.memory` returns the top-k chunks as
  dicts (path, title, score, text). It is the single retrieval path behind `memory_recall`, for
  non-tool surfaces such as #146. (#145)
- Templates can use `{title_yaml}`, a YAML-quoted title, for frontmatter values such as
  `title: {title_yaml}`. `{title}` stays raw for headings and body text. (#192)

### Changed

- Requires `fastmcp>=4,<5` (was `<4`). No changes to alaya's tools or behaviour. (#186)

## 0.2.1 — 2026-11-25

### Fixed

- Indexes built before 0.2.0 are reindexed once, automatically, on first start, so `note_type`
  filtering works without a manual `reindex_vault`. (#189)
- `rename_note` re-indexes the renamed note, so search shows its new title. (#188)
- The one-time reindex marker is written only after the reindex finishes, so a server stopped
  mid-reindex resumes it on the next start. (#202)

## 0.2.0 — 2026-11-25

### Breaking

- **Tools are registered under bare names**: `search_notes`, `get_note`, ... instead of
  `search_notes_tool`, `get_note_tool`. Update any client allowlist or permission rule that
  names tools (for example `mcp__alaya__search_notes_tool` → `mcp__alaya__search_notes`).
  Profiles accept either spelling. (#150)
- **Destructive tools are two-phase server-side**: the first call to `delete_note`, `move_note`,
  `rename_note`, `replace_section`, `clear_inbox_item` or `reindex_vault` returns a preview and a
  token; repeat the call with `confirm_token` to execute. `ALAYA_CONFIRM_MODE=off` restores the
  old behaviour. (#166)

### Added

- **Agent memory**: `memory_recall` (budgeted retrieval that returns chunk text), `memory_checkpoint`,
  `memory_resume` (#164). Recall honours `ttl_days`, `confidence` and `since` (#169).
  `memory_supersede` marks old memory as replaced instead of overwriting it (#171).
  `memory_stale` plus a `gardener` profile for scheduled upkeep (#172).
- **Task ledger**: `create_task`, `ready_tasks`, `claim_task`, `renew_task`, `release_task`.
  Claims are leases with exactly one winner across processes. (#170)
- **Streamable HTTP transport**: `alaya --http HOST:PORT`, with optional bearer auth via
  `ALAYA_HTTP_TOKEN`, so one server can serve many clients. (#157)
- **Tool profiles**: `--profile` / `ALAYA_TOOL_PROFILE` registers only the tools a role needs.
  Built-ins include `readonly`, `orchestrator` and `gardener`, and custom profiles can be defined
  in `alaya.toml`. (#165)
- **Output budgets**: every response carries a `token_count` and is capped at
  `ALAYA_MAX_TOOL_OUTPUT_TOKENS` (default 4000); `get_note` pages long notes. (#167)
- `search_notes` results include a one-line snippet of the matching chunk. (#145)
- `alaya-mcp` console script, so `uvx alaya-mcp` (the README quickstart) works. `alaya` still works.
- LongMemEval retrieval eval harness: `make eval`. (#173)

### Fixed

- Edits, todo completion, inbox capture and wikilink rewrites update the search index immediately
  instead of waiting for the file watcher. (#149)
- Titles containing `:`, `#` or quotes are YAML-quoted in frontmatter and read back correctly. (#151)
- `append_to_note(section_header=...)` matches headers case-insensitively. (#152)
- Failed tool calls, including argument-validation errors, are written to the audit log. (#153)
- Indexing kept `note_type`, so agent memory is excluded from search as intended (#178).
  **Reindex existing vaults** (`reindex_vault` with `force=True`) to apply this to notes indexed
  before the fix (#189).
- `fastmcp` is capped below 4. An unbounded pin let fresh installs pull fastmcp 4. (#194)

### Security

- Locked dependencies upgraded: the lock carried 201 known vulnerabilities in 22 packages because
  the CI audit was scanning the wrong environment. (#194)
- GitHub Actions hardened: actions pinned to SHAs, least-privilege permissions, and publishing only
  from version tags through a reviewer-gated environment. CI audits the real lock and smoke-tests
  the built wheel. (#144)

## 0.1.0

First release on PyPI.
