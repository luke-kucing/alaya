# Running costs of the MCP server

**alaya `main` (`0b7dba6`), 2026-12-04. Synthetic Obsidian-mode vaults, seed 0, embedder `embeddinggemma-300m`.
Machine: Apple M5 Pro, 18 cores, 64 GB RAM, macOS (Darwin 25.6.0). Median of 3 runs.**

Nothing else measures what it costs to run alaya as an MCP server. This eval (`tests/eval/ops/run.py`,
`make eval-ops`) spawns the real server (`alaya.server:main`, stdio) through the `fastmcp` client over a
generated vault (`tests/eval/vault/generate.py`) and measures what users feel on every session.
No LLM or API key is needed. Run the numbers with `make eval-ops EVAL_ARGS="--sizes 100,1000,5000"`.

| notes | index s | notes/s | index peak RSS MB | start warm s | first recall warm s | recall p50 ms | recall p95 ms | edit to searchable s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4.5 | 22.2 | 1017 | 0.58 | 0.76 | 25 | 27 | 2.13 |
| 1000 | 41.3 | 24.2 | 1496 | 0.62 | 0.86 | 55 | 60 | 2.21 |

Cold model cache (100 notes): connect 0.59 s, first recall 21.3 s, which includes downloading the model.
The 5,000-note size runs in CI (`ops-eval.yml`, manual trigger); its numbers are in that run's artifact.

## What each column means

- **index s, notes/s, index peak RSS:** `reindex_all` plus the FTS index, in a child process with models
  already cached. Peak RSS is that child's own `ru_maxrss` (via `os.wait4`; macOS reports bytes, Linux
  kilobytes, and the runner converts both to MB).
- **start warm s:** time from spawning the server until the MCP handshake completes. The embedding
  model loads lazily, so this does not include it.
- **first recall warm s:** time of the first `memory_recall` after that handshake, with the model files
  cached on disk: this is the model load plus one query.
- **cold:** the same with an empty `FASTEMBED_CACHE_PATH`, so the first recall downloads the model.
  It does not depend on vault size, so it is measured at the smallest size only.
- **recall p50/p95:** 50 distinct `memory_recall` queries as the MCP client sees them (includes MCP
  transport overhead, excludes the first call).
- **edit to searchable:** with the server's watcher running, one note gets a unique token appended and
  `memory_recall` is polled every 100 ms until the new text is returned (timeout 60 s, reported as `n/a`
  if it never shows up).

## Reading the numbers

- The edit-to-searchable time is the watcher's 2 s debounce (`_DEBOUNCE_SECONDS`) plus about 0.1-0.2 s
  to re-embed and index one note; it barely changes with vault size.
- Indexing is embedding-bound at 22-24 notes/s on this machine. Peak RSS is 1-1.5 GB and grows with vault size
  (about 1 GB at 100 notes, so most of it is not vault-dependent).
- Recall latency grows with vault size (25 ms at 100 notes, 55 ms at 1,000).
- CI runners are noisy and differ from this laptop: compare only numbers from the same run.
