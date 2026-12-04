# Running costs of the MCP server

**alaya `main` (`0b7dba6`), 2026-12-04. Synthetic Obsidian-mode vaults, seed 0, embedder `embeddinggemma-300m`.
Two machines, median of 3 runs each: Apple M5 Pro (local, `0b7dba6`) and a CI runner (`c337af7`).**

Nothing else measures what it costs to run alaya as an MCP server. This eval (`tests/eval/ops/run.py`,
`make eval-ops`) spawns the real server (`alaya.server:main`, stdio) through the `fastmcp` client over a
generated vault (`tests/eval/vault/generate.py`) and measures what users feel on every session.
No LLM or API key is needed. Run the numbers with `make eval-ops EVAL_ARGS="--sizes 100,1000,5000"`.

### Apple M5 Pro (18 cores, 64 GB RAM, macOS, Darwin 25.6.0)

| notes | index s | notes/s | index peak RSS MB | start warm s | first recall warm s | recall p50 ms | recall p95 ms | edit to searchable s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 4.5 | 22.2 | 1017 | 0.58 | 0.76 | 25 | 27 | 2.13 |
| 1000 | 41.3 | 24.2 | 1496 | 0.62 | 0.86 | 55 | 60 | 2.21 |

Cold model cache (100 notes): connect 0.59 s, first recall 21.3 s, which includes downloading the model.
### CI runner (AMD EPYC 9V74, 4 cores, 16 GB RAM, Linux 7.0.0-1020-azure)

Run from `ops-eval.yml` at `c337af7` (summary: `tests/eval/results/ops-2026-12-04-c337af7-100_1000_5000.md`).

| notes | index s | notes/s | index peak RSS MB | start warm s | first recall warm s | recall p50 ms | recall p95 ms | edit to searchable s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 22.2 | 4.5 | 1323 | 1.33 | 2.03 | 106 | 117 | 2.41 |
| 1000 | 236.7 | 4.2 | 1944 | 1.43 | 2.21 | 213 | 234 | 2.64 |
| 5000 | 1597.6 | 3.1 | 2551 | 1.46 | 2.87 | 525 | 559 | 3.24 |

Cold model cache (100 notes): connect 1.38 s, first recall 8.0 s, which includes the model download.

**5,000 notes takes about 27 minutes to index (1,598 s) on the 4-core runner, and recall p50 is 525 ms.** Indexing slows from 4.5 to 3.1 notes/s as the vault grows, and recall p50 grows from 106 ms at 100 notes to 525 ms at 5,000. Peak RSS at 5,000 notes is 2.55 GB. Start and edit-to-searchable times barely move with vault size. The two machines differ in CPU, core count and OS, so the gap between them is not a regression.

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
- CI runners are noisy and differ from this laptop: compare only numbers from the same machine and run. On the 4-core runner, indexing is 3.1-4.5 notes/s and recall p50 is 106-525 ms.
