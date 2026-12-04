# alaya

> **ālaya** (ālayavijñāna) — storehouse consciousness. The layer of mind that holds all impressions, memories, and seeds of knowledge.

A FastMCP server that makes Claude Code the primary interface for a personal knowledge vault (zk or Obsidian). Full read/write/search/synthesis access — the AI is the interface, the vault is the source of truth.

## Quickstart

```bash
# 1. Register with Claude Code (one command, no clone needed)
claude mcp add alaya -e ALAYA_VAULT_DIR=$HOME/notes -- uvx alaya-mcp

# 2. Start Claude Code — alaya connects automatically
claude
```

That's it. Ask Claude to "search my notes for X" or "create a note about Y" and it works.

### Vault setup

**zk vault** (requires [zk](https://github.com/zk-org/zk) CLI):

```bash
brew install zk
mkdir -p ~/notes && cd ~/notes && zk init
```

**Obsidian vault** — just point `ALAYA_VAULT_DIR` at any directory with a `.obsidian/` folder. No extra tools needed.

### Running from source

```bash
git clone git@github.com:luke-kucing/alaya.git
cd alaya && uv sync

# Register with Claude Code from source
claude mcp add alaya \
  -e ALAYA_VAULT_DIR=$HOME/notes \
  -- uv run --directory $(pwd) alaya
```

### Running the server standalone

```bash
# Via make
make serve

# Or directly with env var
ALAYA_VAULT_DIR=~/notes uv run alaya
```

By default the server communicates over stdio (MCP protocol): each client launches its own server process.

### One server, many clients (Streamable HTTP)

```bash
ALAYA_VAULT_DIR=~/notes ALAYA_HTTP_TOKEN=$(openssl rand -hex 32) uv run alaya --http 127.0.0.1:7400
```

Clients connect to `http://127.0.0.1:7400/mcp` with `Authorization: Bearer <token>`. Every client shares one process, so there is one file watcher, one index and one cache however many agents connect. `--profile` applies to all of them.

To reach the vault from another machine on your LAN, bind to that interface (`--http 192.168.1.20:7400`) and **always set `ALAYA_HTTP_TOKEN`**. alaya logs a warning if it binds beyond loopback without one.

The server only accepts requests whose `Host` is localhost or the bound address, and rejects browser `Origin`s that don't match, so a web page cannot reach it through DNS rebinding. If clients reach it under another name (a reverse proxy, or a `0.0.0.0` bind reached by IP), list those hosts in `FASTMCP_HTTP_ALLOWED_HOSTS` (for example `FASTMCP_HTTP_ALLOWED_HOSTS='["notes.lan"]'`).

> **Never expose this port to the public internet.** Any client with the token can read, rewrite and delete every note. Traffic is plain HTTP: the token and your notes cross the network unencrypted, so keep it to a trusted LAN or put it behind a VPN (WireGuard, Tailscale) or a TLS-terminating reverse proxy.

#### Pre-flight memory context: `GET /memory/context`

In HTTP mode, middleware can fetch vault context before the model's turn without a tool call:

```bash
curl -H "Authorization: Bearer $ALAYA_HTTP_TOKEN" "http://127.0.0.1:7400/memory/context?q=release+checklist&k=3"
# {"query": "release checklist", "results": [{"path": "...", "title": "...", "score": 0.83, "text": "..."}]}
```

It runs the same search pipeline as `memory_recall`, returning one chunk per note. `k` must be between 1 and 20 and defaults to 3. It returns 503 when there is no vector index, and 401 without the token whenever `ALAYA_HTTP_TOKEN` is set. Prepend the `text` fields to the system prompt from your agent framework's before-model hook (for example a Google ADK `before_model_callback`).

To give a Google ADK agent the vault's tools over HTTP, point `McpToolset` at the server and pass the token as a header (tested with google-adk 2.15.1; see `tests/integration/test_adk_http.py`):

```python
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset, StreamableHTTPConnectionParams

agent = LlmAgent(
    name="notes_agent",
    model="gemini-2.5-flash",
    tools=[McpToolset(connection_params=StreamableHTTPConnectionParams(
        url="http://127.0.0.1:7400/mcp",
        headers={"Authorization": f"Bearer {ALAYA_HTTP_TOKEN}"},
    ))],
)
```

### Running tests

```bash
make test                # unit tests (607+ tests, no external deps)
make test-integration    # integration tests (requires zk binary)
make lint                # ruff check
```

### Recall eval (LongMemEval)

An opt-in retrieval benchmark for `memory_recall` on
[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval). It never runs in
`make test` and needs no API key. For each question, its ~50 haystack sessions
become notes in a fresh vault, which is indexed; `memory_recall(question,
budget_tokens=N)` is then scored on whether it returned the gold evidence
sessions (`recall_any`: at least one, `recall_all`: every one). Abstention
questions are skipped.

```bash
make eval-data                              # ~280 MB download, not committed
make eval EVAL_ARGS="--per-type 10"         # ~30 min on a laptop CPU
make eval                                   # all 470 questions, ~3 h
```

It sweeps `budget_tokens` (1000/2000/4000) and pipeline variants (`base`, `lcr-0.7/0.8/0.9`,
`rerank`, `decide-rel-2/4`, `hyde`) plus `bm25` / `dense` baselines (`rerank` uses
`fastembed`'s 8K ONNX cross-encoder by default, no PyTorch needed). Pass
`--include-abstention` to also score the 30 `*_abs` abstention questions.
Results go to `tests/eval/results/<date>-<sha>.{json,md}`, with the full log
beside them; only the summary is printed.

**Results** (all 470 answerable + 30 abstention questions; full write-up and caveats in
[docs/benchmarks/longmemeval.md](docs/benchmarks/longmemeval.md)):
with multi-chunk `memory_recall` (3 chunks/note, `rank_penalty=3`)
and the default `embeddinggemma-300m` model (weighted hybrid fusion `0.7`),
a 4,000-token recall returns every gold session for **97.9%** of
questions (`recall_all`) and puts the exact gold answer turn into context for
**90.4%** of questions (`evidence_hit`, **+20.4 pp** over single-chunk recall
and **+30.6 pp** over dense-only) at 1/27 of the 107k-token haystack, in 105 ms
with zero LLM calls (**91.7%** `evidence_hit` in 2,406 tokens with `relevance_margin=2.0`,
or **83.8%** `evidence_hit` in **1,190 tokens / 90× compression** at **99.8 ms**
with zero-reranker `relevance_margin=0.25`, trading multi-session `recall_all` for tight-budget density).
`nomic-v1.5` reaches **86.4%** `evidence_hit` (**90.9%** with ONNX `jina-v1-turbo`
reranking), and `potion-retrieval-32m` hits **88.1%** `evidence_hit` while
indexing 130× faster (1.4 s per haystack, 37 ms query; uncached `LateOn` reaches **97.4%**
`recall_all` / **88.5%** `evidence_hit` at 25.6 s, while `LateVectorCache` drops `LateOn` query
latency to **79.3 ms** on a 60-question slice).

**LoCoMo untouched holdout (10 conversations, 1,540 QA pairs; full write-up in [docs/benchmarks/locomo.md](docs/benchmarks/locomo.md)):**
defaults above were tuned on LongMemEval; on LoCoMo as an untouched holdout, 4,000-token
`embeddinggemma-300m` reaches **95.6%** `evidence_hit_any` / **86.4%** `evidence_hit_all` /
**91.3%** `session_recall_all` (**17.9 ms** median, $0 LLM cost) — beating 4k dense-only
(+7.5 / +10.6 pp) and 4k BM25 (+7.9 / +11.3 pp). With zero-reranker `relevance_margin=0.25`,
`memory_recall` keeps **91.2%** `evidence_hit_any` in **1,341 tokens (16.6× compression, 66% fewer tokens)**
at **17.8 ms**, trading multi-hop `evidence_hit_all` (`0.543 → 0.259`) and session recall (`0.913 → 0.808`).

**Graph PPR & Dreaming smoke/regression eval (`make eval-graph-dream`):**
a controlled 6-question-per-suite regression check confirming `graph_expand=True` resolves
2-hop links (`4/6 → 6/6`, 0% future-chapter leaks) and `memory_commit_consolidation` +
`relevance_margin=0.25` filters superseded decisions and trims recalled cards (`1,000 → 86 tokens`).
The same target runs a generated outdated-facts suite. With `memory_checkpoint(supersedes=...)`, none of
the 200 changed facts recalls the stale value. Without supersession, both versions come back, and which
one ranks first depends on wording. A superseding checkpoint that has expired hides the fact entirely.
See [docs/benchmarks/memory.md](docs/benchmarks/memory.md).

## Philosophy

- **The AI is the interface.** Stay in one place — a Claude Code session — and converse. Claude reads, writes, searches, and reasons across the vault.
- **Frictionless capture, deliberate structure.** Inbox capture is a single sentence. Processing, linking, and filing are separate structured acts.
- **Propose, then act.** Destructive or structural changes follow a confirmation flow. Appends and captures are always safe.
- **Pluggable vault backend.** `ZkBackend` delegates to the `zk` CLI; `ObsidianBackend` is pure Python. The vault stays portable either way.
- **Semantic retrieval over keyword search.** LanceDB hybrid search finds notes by meaning, not just exact words.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                   Claude Code                        │
│              (MCP client / AI layer)                 │
│     Synthesis, weekly review, gap analysis,          │
│     confirmation flow — all Claude's responsibility  │
└───────────────────────┬──────────────────────────────┘
                        │ MCP protocol (stdio)
┌───────────────────────▼──────────────────────────────┐
│                  alaya (FastMCP server)               │
│                                                       │
│  ┌─────────────┐ ┌─────────────┐ ┌────────────────┐  │
│  │ tools/      │ │ tools/      │ │ tools/         │  │
│  │  read.py    │ │  write.py   │ │  search.py     │  │
│  │  inbox.py   │ │  edit.py    │ │  structure.py  │  │
│  │  tasks.py   │ │  ingest.py  │ │  external.py   │  │
│  │  capture.py │ │  stats.py   │ │  graph.py      │  │
│  └──────┬──────┘ └──────┬──────┘ └───────┬────────┘  │
│         │               │                │            │
│  ┌──────▼───────────────▼────────────────▼─────────┐  │
│  │              backend/ (VaultBackend protocol)    │  │
│  │  ┌──────────────────┐  ┌──────────────────────┐  │  │
│  │  │ ZkBackend        │  │ ObsidianBackend      │  │  │
│  │  │ (delegates to zk │  │ (pure Python,        │  │  │
│  │  │  CLI subprocess) │  │  no external deps)   │  │  │
│  │  └──────────────────┘  └──────────────────────┘  │  │
│  └──────────────────┬──────────────────────────────┘  │
│                     │                                  │
│  ┌──────────────────▼──────────────────────────────┐  │
│  │  Shared layer                                    │  │
│  │  vault.py (path safety)    zk.py (CLI wrapper)  │  │
│  │  config.py (env vars)      watcher.py (watchdog)│  │
│  │  events.py (pub/sub)       audit.py (JSONL log) │  │
│  │  cache.py  (metadata cache, O(1) lookups)       │  │
│  └──────────────────┬──────────────────────────────┘  │
│                     │                                  │
│  ┌──────────────────▼──────────────────────────────┐  │
│  │              index/          providers/          │  │
│  │  embedder.py (Gemma ONNX+LRU)gitlab.py (glab)   │  │
│  │  store.py    (LanceDB)       github.py (gh)     │  │
│  │  router.py   (query class.)                     │  │
│  │  corrective.py (retry RAG)                      │  │
│  │  graph_rag.py  (link expand)                    │  │
│  │  hyde.py     (HyDE embed)                       │  │
│  │  contextual.py (chunk ctx)                      │  │
│  │  reindex.py  (rebuild)                          │  │
│  └──────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────┘
         │                              │
    ┌────▼─────┐    ┌──────────────────▼──────────────┐
    │  zk CLI  │    │  External providers              │
    │ (notes,  │    │  glab CLI · gh CLI · Outline API │
    │  links,  │    │  (pull issues in, push ideas out)│
    │  tags)   │    └──────────────────────────────────┘
    └────┬─────┘
         │
    ┌────▼──────────────────────────────┐
    │  ~/notes (vault)                  │
    │  ├── daily/                       │
    │  ├── inbox.md                     │
    │  ├── projects/                    │
    │  ├── areas/                       │
    │  ├── people/                      │
    │  ├── ideas/                       │
    │  ├── learning/                    │
    │  ├── resources/                   │
    │  ├── raw/                         │
    │  ├── archives/                    │
    │  └── .zk/ or .obsidian/           │
    │      ├── vectors/ (lance)         │
    │      └── audit.jsonl              │
    └───────────────────────────────────┘
```

## Search Pipeline

Alaya's search is a multi-stage RAG pipeline, not a simple keyword lookup:

```
Query ──▶ Router ──▶ Retrieval ──▶ Correction ──▶ Expansion ──▶ Results
          │          │              │               │
          │          │              │               └─ Graph RAG (opt-in)
          │          │              │                  wikilink traversal
          │          │              │
          │          │              └─ Corrective RAG
          │          │                 score check → reformulate → retry
          │          │
          │          └─ Hybrid Search (vector + BM25 + RRF)
          │             or Keyword-only / Semantic-only
          │
          └─ Adaptive Router
             KEYWORD | SEMANTIC | TEMPORAL | HYBRID
```

### Search features

| Feature | Description | Flag |
|---------|-------------|------|
| **Adaptive routing** | Classifies queries — short terms use BM25, questions use vectors, time refs auto-extract dates | Always on |
| **Hybrid search** | LanceDB native vector + FTS with Reciprocal Rank Fusion | Default |
| **Corrective RAG** | Retries with reformulated queries when results score below threshold | Always on |
| **Cross-encoder reranking** | Second-stage reranking with `jinaai/jina-reranker-v1-turbo-en` (ONNX, 8K context; configurable via `ALAYA_RERANKER_MODEL`) | `rerank=True` |
| **Graph RAG** | Expands results via 1-hop wikilink traversal (outlinks + backlinks) | `graph_expand=True` |
| **HyDE** | Embeds a hypothetical answer document instead of the raw query | `hyde=True` |
| **Contextual retrieval** | Prepends metadata context (title, directory, tags, section) to chunks at index time | Always on |

### Design decisions

**Plain functions, not classes.** Tools are `async def get_note(path, vault) -> str` — no inheritance, no base classes. State is passed explicitly. A `Chunk` dataclass is the only data container.

**VaultBackend as the seam.** Tools call `backend.list_notes()`, `backend.search()`, etc. `ZkBackend` delegates to the `zk` CLI via `run_zk()`; `ObsidianBackend` is pure Python. Unit tests mock `alaya.zk.run_zk` for zk paths, or use real filesystem fixtures for Obsidian paths. Wiring tests prove each tool dispatches through the backend.

**LanceDB is additive.** Core tools work without any index. Search falls back to backend keyword search. The vector index is an optimization layer, not a requirement.

**Tools return Markdown strings.** Claude reads Markdown; it doesn't parse JSON. Tables, bullet lists, and metadata headers are formatted for Claude consumption.

**Confirmation lives in the server, with Claude on top.** Claude Code prompts before a destructive tool call, but an arbitrary MCP client — an agent loop, a custom harness — will not. Destructive tools are therefore two-phase server-side: the first call returns a preview and a token, the second executes. See [Destructive operations](#destructive-operations). Set `ALAYA_CONFIRM_MODE=off` to restore the older client-side-only contract.

**External systems are bridges, not mirrors.** The vault doesn't replicate GitLab/GitHub/Outline — it pulls context in and pushes ideas out.

## Tools

Tool names are registered exactly as listed below. Before #150 they carried a
`_tool` suffix (`search_notes_tool`); clients that allowlist tools by name need
updating. Profiles accept either spelling.

### Read & navigate

| Tool | Purpose |
|---|---|
| `get_note` | Read a note by path |
| `list_notes` | List notes filtered by directory, tag |
| `get_backlinks` | Notes that link to a given note |
| `get_links` | Outgoing links from a note |
| `get_tags` | All tags with counts |
| `vault_stats` | Vault overview: note counts, directories, top tags |
| `vault_graph` | Wikilink graph: orphans, hubs, topology |
| `graph_query` | Query the bi-temporal knowledge graph neighborhood around a note or entity (with `max_chapter`/`as_of` gating) |
| `graph_add_relations` | Persist typed bi-temporal entity relations into note frontmatter and the SQLite graph index |
| `vault_health` | Index lag behind vault edits, reindex in progress, re-embed progress, embedder and store, failed paths |

### Write & capture

| Tool | Purpose |
|---|---|
| `create_note` | Create a new note with frontmatter and tags |
| `append_to_note` | Append text to an existing note (with optional section targeting) |
| `update_tags` | Add or remove inline #tags |
| `smart_capture` | Auto-route thoughts to the right note (person/daily/topic/inbox) |
| `capture_to_inbox` | Timestamped quick capture to inbox.md |
| `get_inbox` | Read inbox contents |
| `clear_inbox_item` | Remove a processed inbox item |

### Search

| Tool | Purpose |
|---|---|
| `search_notes` | Hybrid semantic + keyword search with adaptive routing, corrective RAG, and optional reranking/graph expansion/HyDE |
| `enrich_chunk_context` | Store LLM-written context for one chunk to sharpen its retrieval |
| `store_propositions` | Store atomic factual statements extracted from a note as extra searchable chunks |
| `store_summary` | Store a summary spanning several related notes as a searchable entry (RAPTOR-style) |

Indexed results include a one-line snippet (about 240 characters) of the
matching chunk, so a hit can ground an answer without a follow-up `get_note`.
For full chunk text under a token budget, use `memory_recall`.

Notes carrying frontmatter `type: agent-memory` are excluded from `search_notes`
by default so agent scratch memory cannot crowd out curated notes. Pass
`include_types=["agent-memory"]` to search them explicitly.

### Agent memory

For agent harnesses rather than humans. A loop iteration needs budgeted
retrieval in one call, somewhere durable to put a summary when its context is
compacted, and a way to rebuild working memory from a fresh context.

| Tool | Purpose |
|---|---|
| `memory_recall` | Retrieve vault context for a query, trimmed to a token budget. Returns chunk text directly — no follow-up `get_note` per hit |
| `memory_checkpoint` | Persist a session summary, decisions, open items, and entities to `agents/<session>/checkpoint.md` as `type: agent-memory` |
| `memory_resume` | Return the latest checkpoint plus its 1-hop linked notes, budgeted — the handoff document a fresh iteration starts from |
| `memory_stale` | List agent memory needing upkeep, grouped: expired (past `ttl_days`), low confidence, near-duplicates (by embedding), orphans (no links in or out). Paths only, token-capped |
| `memory_supersede` | Mark an old note replaced by a new one (`superseded_by` / `supersedes` wikilinks in frontmatter) instead of overwriting it; recall then skips the old note unless `include_superseded=True` |
| `memory_consolidation_queue` | List unconsolidated notes under a token budget for host-agent distillation into facts, preferences, and graph relations |
| `memory_commit_consolidation` | Write provenance-linked fact/preference cards under `memory/`, persist bi-temporal graph relations, apply supersessions, and stamp `consolidated_at` |
| `memory_dream` | Run autonomous sleep-time vault consolidation via `ALAYA_LLM_URL` (e.g. local Inkling 2 Mini / Ollama / oMLX / vLLM) |

Every response ends with a `<!-- token_count: N -->` comment so a caller can do
its own budget accounting. Entities passed to `memory_checkpoint` are written as
wikilinks, so checkpoints join the note graph and graph RAG can reach them.

Token counting uses tiktoken's `cl100k` encoding when the `tokenizer` extra is
installed, and a word-based approximation otherwise.

### Tool profiles

alaya registers ~35 tools. For smaller local models the JSON schemas are a real
fraction of the context window, and the size of the decision surface hurts
tool-call accuracy. A profile trims the exposed set at startup, so every client
benefits rather than each having to filter for itself.

| Profile | Tools |
|---|---|
| `librarian` | Everything. The default — existing clients see no change |
| `orchestrator` | Memory, search, capture and the task ledger: `memory_recall`, `memory_checkpoint`, `memory_resume`, `search_notes`, `get_note`, `smart_capture`, `append_to_note`, `get_todos`, `create_task`, `ready_tasks`, `claim_task`, `renew_task`, `release_task` |
| `gardener` | Scheduled memory upkeep: `memory_stale`, `get_note`, `memory_supersede`, `memory_checkpoint`, `store_summary`, `append_to_note`, `delete_note` (see [Memory gardening](#memory-gardening)) |
| `readonly` | Read the vault, never change it: search, navigation, stats, health, `memory_recall` |

```bash
alaya --profile orchestrator
# or
ALAYA_TOOL_PROFILE=readonly alaya
```

Define your own under `[profiles]` in `alaya.toml`; a profile of the same name
overrides a built-in. A profile naming a tool that does not exist is a startup
error rather than a silently smaller tool list.

### Memory gardening

Agent memory decays without upkeep: duplicate checkpoints, expired items,
contradictions. alaya finds them (`memory_stale`) and stores the fixes
(`memory_supersede`, `store_summary`, `delete_note`); the client model does the
reasoning, so alaya itself stays model-free. Run it nightly with the `gardener`
profile.

`~/.config/alaya/gardener.md`:

```markdown
You maintain the agent memory in this vault. Work only through the alaya tools.

1. Call memory_stale.
2. near_duplicates: get_note both. If one says everything the other does, memory_supersede(old, new,
   reason). If each adds something, store_summary a merged version on the newer one, then supersede the older.
3. expired: get_note each. If it still holds, leave it (its owner will re-checkpoint). If it is
   obsolete, delete_note it (call twice: the first call returns a confirm token).
4. low_confidence: if a newer note confirms or contradicts it, memory_supersede it with that note.
   Otherwise leave it.
5. orphans: if it names a person or project with a note, append_to_note a [[link]] to it. Otherwise leave it.
6. Never change a note you have not read with get_note. When unsure, leave it.
7. Finish with memory_checkpoint(session_id="gardener", agent="gardener", summary_md=<what you changed and why,
   one line per note>), which writes agents/gardener/checkpoint.md.
```

`~/.config/alaya/gardener.mcp.json`:

```json
{"mcpServers": {"alaya": {"command": "uvx", "args": ["--from", "alaya-mcp", "alaya", "--profile", "gardener"],
                          "env": {"ALAYA_VAULT_DIR": "/Users/me/notes"}}}}
```

Cron, 03:00 every night, with [`claude -p`](https://docs.claude.com/en/docs/claude-code/cli-reference) (or the same prompt as a Claude Code scheduled routine):

```cron
0 3 * * * cd ~/notes && claude -p "$(cat ~/.config/alaya/gardener.md)" --mcp-config ~/.config/alaya/gardener.mcp.json --allowedTools "mcp__alaya__*" >> ~/.local/state/alaya-gardener.log 2>&1
```

The report lands in `agents/gardener/checkpoint.md`, overwritten each run;
deletions go to the archive, not away.

### Output budget

Every tool response ends with a `<!-- token_count: N -->` comment, so an agent
can account for what a call cost without guessing.

No response exceeds `ALAYA_MAX_TOOL_OUTPUT_TOKENS` (default 4000). A truncated
response says how much was dropped and how to get it:

```
…[+2140 tokens truncated; narrow the query, lower limit, or pass unbounded=True]
```

`get_note` pages instead of just truncating. `offset` is a 0-based body line and
`limit` is lines per page; the footer names the line to resume from, so
successive calls reconstruct the whole note:

```
get_note(path="projects/big.md")
  -> **Lines:** 0-84 of 300
     …
     …[+216 line(s) truncated; get_note(path="projects/big.md", offset=84)]
```

`get_note`, `list_notes`, `search_notes`, `get_tags`, `get_inbox`, `get_todos`,
`find_references`, and `vault_graph` accept `unbounded=True` to bypass the cap.

### Destructive operations

`delete_note`, `rename_note`, `move_note`, `replace_section`, `reindex_vault`,
and `clear_inbox_item` are two-phase. The first call returns a preview of what
would change plus a `confirm_token`; the second call, with that token, executes.

```
delete_note(path="projects/old.md")
  -> CONFIRM REQUIRED — delete_note
     Archive `projects/old.md` -> `archives/old.md` (soft delete, the file is moved not erased)
     2 note(s) link to this one and will be left with broken links: …
     confirm_token="1757193042.a1b2…"

delete_note(path="projects/old.md", confirm_token="1757193042.a1b2…")
  -> archives/old.md
```

The token is an HMAC over the tool name, the arguments, and an expiry, keyed by a
secret generated per process. It cannot be replayed against different arguments,
expires after `ALAYA_CONFIRM_TTL` seconds, and does not survive a restart. The
propose and execute entries share a `confirm_id` in the audit log.

`rename_note`'s preview lists every note whose wikilinks would be rewritten.

| Mode | Behaviour |
|---|---|
| `required` (default) | Preview first, token required to execute |
| `optional` | Executes directly, but a supplied token is still validated |
| `off` | Previous behaviour — confirmation is the client's job |

### Edit & structure

| Tool | Purpose |
|---|---|
| `replace_section` | Replace content of a named `##` section |
| `extract_section` | Extract a section into a new note, leave wikilink |
| `move_note` | Move note to a different directory |
| `rename_note` | Rename note, update all wikilinks vault-wide |
| `delete_note` | Soft-delete to archives/ |
| `find_references` | Find wikilinks and text mentions of a title |
| `get_todos` | Find all `- [ ]` tasks across the vault |
| `append_todo` | Add a `- [ ]` task under a note's `## Tasks` (or named) section, creating it if missing |
| `complete_todo` | Mark a task complete (fuzzy line fallback) |
| `create_task` | Add a task note to the ledger (`tasks/`), optionally blocked by other tasks |
| `ready_tasks` | List open, unclaimed (or lease-expired) tasks whose blockers are done |
| `claim_task` | Claim a task with a lease; exactly one concurrent claimer wins |
| `renew_task` | Extend the lease on a task you hold |
| `release_task` | Release a held task as done, open or blocked |

### Ingest & external

| Tool | Purpose |
|---|---|
| `ingest` | Ingest a URL, PDF, or markdown file into the vault + index |
| `batch_ingest` | Batch ingest multiple URLs/files |
| `reindex_vault` | Full LanceDB rebuild (requires confirm) |
| `pull_external` | Pull issues/docs from GitLab, GitHub, or Outline |
| `push_external` | Push a vault note to an external provider |

External issue CRUD (list, close, update) is handled by Claude Code natively via `glab`/`gh` CLI — the MCP server only bridges the vault to external systems.

## Index Pipeline

### Chunking strategies

| Strategy | Trigger | How it works |
|----------|---------|-------------|
| `DailyNoteChunker` | Notes in `daily/` | Splits on `###` sub-headers |
| `SectionChunker` | Notes with `##` headers | Splits on `##`, sub-splits long sections on paragraphs |
| `SemanticChunker` | Default for flat notes | Paragraph-aware splitting with code block preservation |
| `SlidingWindowChunker` | Legacy fallback | Fixed token window with overlap |

### Embedding

- **Default model:** `google/embeddinggemma-300m` via fastembed (ONNX, no PyTorch required) with `default_hybrid_weight=0.7`
- **Dimensions:** 768
- **Prefixes:** `task: search result | query: ` for queries, `title: {title} | text: ` for chunks
- **Swappable models:** `nomic-v1.5`, `nomic-v1.5-q4`, `potion-retrieval-32m` (130× faster static model), `qwen3-0.6b`, `qwen3-0.6b-q`, `arctic-m-long`, `granite-small-r2`, `jina-v3` via `ALAYA_EMBEDDING_MODEL`
- **Hot-swap:** Changing the model triggers automatic background re-embedding
- **Remote endpoint:** set `ALAYA_EMBEDDING_URL` to an OpenAI-compatible base URL (oMLX, vLLM, Ollama,
  OpenAI) to embed there instead of on local CPU. `ALAYA_EMBEDDING_MODEL` still picks the registry
  entry for prefixes and dims, and `ALAYA_EMBEDDING_REMOTE_MODEL` names the served model (default: the
  entry's HuggingFace name). The endpoint is probed once at startup. If it's unreachable or returns the
  wrong dims, alaya logs a warning and stays on local ONNX. Switching to or from the endpoint re-embeds
  in the background. Requests retry with backoff on network errors, 429 and 5xx.

### Write-through indexing

All write operations (create, append, edit, move, rename, delete) emit events that trigger immediate index updates. The file watcher catches external edits with 2-second debounce. Double-indexing is prevented via coordination between the event system and watcher. A `VaultMetadataCache` keeps frontmatter, tags, and wikilinks in memory for O(1) lookups — automatically invalidated by both the event system and file watcher.

### Audit logging

Every tool call is logged to `audit.jsonl` in the vault data directory (`.zk/` or `.obsidian/`) with timestamp, tool name, arguments, status, duration, and result summary. The TUI dashboard tails this file for real-time activity monitoring.

## Vault structure

```
~/notes/
├── daily/       # daily notes — connective tissue
├── inbox.md     # frictionless capture, process weekly
├── projects/    # active work with a finish line
├── areas/       # ongoing responsibilities
├── people/      # 1:1s, context, relationships
├── ideas/       # not ready to be a project yet
├── learning/    # active study
├── resources/   # settled reference, distilled knowledge
├── raw/         # drop zone for PDFs and URLs (auto-ingested)
└── archives/    # completed or dead things (soft-delete target)
```

Directory names are configurable via `alaya.toml` (see Configuration below). Notes use minimal YAML frontmatter (`title` + `date`) and inline `#tags`. Links are wikilinks (`[[title]]`).

## Stack

| Component | Choice |
|---|---|
| Language | Python 3.12+ |
| Package manager | uv |
| MCP framework | FastMCP |
| Vault backend | zk CLI or Obsidian (pure Python) |
| Vector store | LanceDB (local, Apache Arrow) or optional embedded Qdrant |
| Embeddings | google/embeddinggemma-300m (ONNX, no PyTorch; swappable) |
| Search | Hybrid vector + BM25 (weighted `0.7` / RRF) + optional learned-sparse & graph PPR |
| Reranking | jina-reranker-v1-turbo-en, LateOn/ColBERT (cached float16 MaxSim), or HTTP `/rerank` |
| PDF extraction | pymupdf4llm (optional `pdf` extra, AGPL-3.0) |
| Web extraction | trafilatura |
| File watching | watchdog |
| HTTP client | httpx |
| External bridge | glab CLI (GitLab) / gh CLI (GitHub) / Outline API |

## Configuration

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) — `brew install uv`
- [zk](https://github.com/zk-org/zk) — `brew install zk` (optional, only needed for zk vaults)
- [glab](https://gitlab.com/gitlab-org/cli) — `brew install glab` (optional, for GitLab bridge)
- [gh](https://cli.github.com/) — `brew install gh` (optional, for GitHub bridge)

### Environment variables

| Variable | Required | Description |
|---|---|---|
| `ALAYA_VAULT_DIR` | Yes | Path to your vault (e.g. `~/notes`) |
| `ZK_NOTEBOOK_DIR` | Compat | Backward-compatible alias for `ALAYA_VAULT_DIR` |
| `ALAYA_EMBEDDING_MODEL` | No | Embedding model key (`embeddinggemma-300m`, `nomic-v1.5`, `nomic-v1.5-q4`, `qwen3-0.6b`, `qwen3-0.6b-q`, `arctic-m-long`, `granite-small-r2`, `potion-retrieval-32m`, `jina-v3`; default: `embeddinggemma-300m`) |
| `ALAYA_INDEX_BACKEND` | No | Vector store backend (`lancedb` default, or optional embedded `qdrant` local mode; embedded Qdrant takes an exclusive lock, so only one process per vault can use it. A second process falls back to keyword search and `vault_health` says so. Qdrant server mode is not supported yet; use `lancedb` for more than one client) |
| `ALAYA_GRAPH_BACKEND` | No | Bi-temporal knowledge graph backend (`sqlite` default) |
| `ALAYA_SPARSE_MODEL` | No | Optional ONNX learned-sparse encoder for tri-modal retrieval (`minicoil`, `splade`, `opensearch-v3`, `bm42`) |
| `ALAYA_HYBRID_WEIGHT` | No | Vector weight in `(0, 1)` for linear-combination hybrid fusion, or `rrf` to force Reciprocal Rank Fusion (default: model-specific — `0.7` for `embeddinggemma-300m`, RRF otherwise) |
| `ALAYA_RERANKER_MODEL` | No | Reranker model or alias for `rerank=True` (`jina-v1-turbo`, `jina-v2`, `bge-v2-m3-int8`, `lateon`, `colbert-small`, `jina-colbert-v2`; default: `jinaai/jina-reranker-v1-turbo-en`) |
| `ALAYA_RERANKER_URL` | No | Optional HTTP `/rerank` endpoint (Jina Reranker v3.5, vLLM, oMLX, Cohere, TEI) |
| `ALAYA_RERANKER_API_KEY` | No | Bearer token for `ALAYA_RERANKER_URL`, if required |
| `ALAYA_LATE_CHUNKING` | No | Override token-level late chunking (`1`/`true` to force ONNX late chunking, `0`/`false` to disable) |
| `ALAYA_LLM_URL` | No | Optional OpenAI-compatible chat completions base URL for autonomous `memory_dream` (e.g. local Inkling 2 Mini via Ollama/oMLX/llama.cpp) |
| `ALAYA_LLM_MODEL` | No | Model id for `ALAYA_LLM_URL` (default: `inkling-2-mini`) |
| `ALAYA_LLM_API_KEY` | No | Bearer token for `ALAYA_LLM_URL`, if required |
| `ALAYA_LLM_MAX_CONTEXT_TOKENS` | No | Prompt context budget per `memory_dream` batch (default: `64000`; raise up to `500000+` for 1M-context models like Inkling 2 Mini) |
| `ALAYA_EMBEDDING_URL` | No | OpenAI-compatible embeddings base URL, e.g. `http://mac.local:8000/v1` |
| `ALAYA_EMBEDDING_REMOTE_MODEL` | No | Model id served at `ALAYA_EMBEDDING_URL` (default: the registry entry's HuggingFace name) |
| `ALAYA_EMBEDDING_API_KEY` | No | Bearer token for `ALAYA_EMBEDDING_URL`, if it needs one |
| `ALAYA_HTTP_TOKEN` | No | Bearer token required by `--http` clients. Set it whenever the server binds beyond loopback |
| `ALAYA_TOOL_PROFILE` | No | Limit which tools are exposed (`librarian`, `orchestrator`, `readonly`, or a profile from `alaya.toml`; default: `librarian`) |
| `ALAYA_CONFIRM_MODE` | No | Server-side confirmation for destructive tools: `required` (default), `optional`, `off` |
| `ALAYA_CONFIRM_TTL` | No | Seconds a confirm token stays valid (default: `60`) |
| `ALAYA_MAX_TOOL_OUTPUT_TOKENS` | No | Cap on tool output in tokens; `0` disables capping (default: `4000`) |
| `ALAYA_TOKENIZER` | No | tiktoken encoding used for token counts (default: `cl100k_base`) |
| `GITLAB_PROJECT` | No | GitLab project path — enables GitLab provider |
| `GITLAB_DEFAULT_LABELS` | No | Comma-separated default labels for new issues |
| `GITHUB_REPO` | No | GitHub repo (e.g. `owner/repo`) — enables GitHub provider |
| `GITHUB_DEFAULT_LABELS` | No | Comma-separated default labels for new issues |
| `OUTLINE_URL` | No | Outline instance URL — enables Outline provider |
| `OUTLINE_API_KEY` | No | Outline API key |

### `alaya.toml` (optional)

Place an `alaya.toml` in your vault root to override defaults:

```toml
[vault]
type = "obsidian"  # or "zk" — overrides auto-detection

[directories]
person = "people"
idea = "ideas"
project = "projects"
learning = "learning"
resource = "resources"
daily = "daily"
agent = "agents"      # where memory_checkpoint writes

[settings]
archives_dir = "archives"
default_capture_dir = "inbox"
default_external_dir = "external"

[profiles]
# Custom tool profiles. "*" means every tool. Names may be written with or
# with or without the legacy `_tool` suffix. A profile of the same name overrides a built-in.
planner = ["memory_recall", "memory_resume", "search_notes", "get_note"]
```

All fields are optional. Without this file, alaya auto-detects the backend from `.zk/` or `.obsidian/` and uses sensible defaults.

### Optional dependencies

```bash
# Install PDF ingest (PyMuPDF; AGPL-3.0, so it is not installed by default)
uv sync --extra pdf

# Install cross-encoder reranking support
uv sync --extra rerank

# Install tiktoken for exact token counting in the agent memory tools
uv sync --extra tokenizer
```

Pass additional env vars when registering with Claude Code using `-e`:

```bash
claude mcp add alaya \
  -e ALAYA_VAULT_DIR=$HOME/notes \
  -e GITHUB_REPO=owner/repo \
  -- uvx alaya-mcp
```

Configure any combination of providers. `pull_external` and `push_external` auto-detect the provider from URLs or use the configured defaults.

## Development

```bash
make install          # install dependencies
make test             # run unit tests (607+ tests)
make test-unit        # run unit tests verbose
make test-integration # run integration tests (requires zk binary)
make lint             # ruff check
make serve            # start the server
```

### Project structure

```
src/alaya/
├── server.py           # FastMCP server, tool registration, audit wrapping
├── config.py           # env var loading, vault validation
├── vault.py            # path safety, frontmatter parsing
├── cache.py            # VaultMetadataCache: in-memory metadata index, O(1) lookups
├── zk.py               # zk CLI subprocess wrapper
├── events.py           # pub/sub event bus for write-through indexing
├── watcher.py          # watchdog file system monitor + cache invalidation
├── errors.py           # structured error codes
├── audit.py            # JSONL tool call logging
├── backend/
│   ├── protocol.py     # VaultBackend protocol + VaultConfig
│   ├── config.py       # vault type detection, alaya.toml loading
│   ├── zk.py           # ZkBackend (delegates to zk CLI)
│   └── obsidian.py     # ObsidianBackend (pure Python)
├── tools/
│   ├── read.py         # get_note, list_notes, backlinks, links, tags, reindex
│   ├── write.py        # create_note, append_to_note, update_tags
│   ├── inbox.py        # capture, get_inbox, clear_inbox_item
│   ├── capture.py      # smart_capture (auto-routing)
│   ├── search.py       # adaptive search with corrective RAG pipeline
│   ├── structure.py    # move, rename, delete, find_references
│   ├── edit.py         # replace_section, extract_section
│   ├── tasks.py        # get_todos, append_todo, complete_todo
│   ├── external.py     # pull_external, push_external
│   ├── ingest.py       # URL/PDF/markdown ingestion
│   ├── stats.py        # vault_stats
│   ├── graph.py        # vault_graph (wikilink topology)
│   └── enrich.py       # LLM-powered enrichment (person cache, suggestions)
├── providers/
│   ├── gitlab.py       # glab CLI wrapper
│   └── github.py       # gh CLI wrapper
└── index/
    ├── embedder.py     # chunk notes, embed via ONNX (embeddinggemma-300m default, LRU-cached queries)
    ├── store.py        # LanceDB: upsert, delete, hybrid/keyword/vector search
    ├── router.py       # adaptive query classification
    ├── corrective.py   # retrieval quality check + query reformulation
    ├── graph_rag.py    # wikilink-based search expansion (cache-aware)
    ├── hyde.py         # hypothetical document embeddings
    ├── contextual.py   # chunk context prepending
    ├── late_chunking.py # full-doc embedding with per-chunk pooling
    ├── chunking.py     # pluggable chunking strategies
    ├── models.py       # embedding model registry
    ├── reindex.py      # full/incremental rebuild
    └── health.py       # index health tracking
```

### Testing approach

- **Unit tests** mock `alaya.zk.run_zk` (the subprocess boundary) and the embedding model. No subprocess calls, no model loading. Obsidian tests use real filesystem fixtures.
- **Wiring tests** prove each tool dispatches through the backend by patching `run_zk` with `AssertionError` side effects.
- **Integration tests** use the real `zk` binary and LanceDB against `vault_fixture/`.
- Tests use a copy of `vault_fixture/` in a temp directory — vault is never modified in place.
- TDD: failing tests written before implementation for every tool.

## Companion: alaya-tui

[alaya-tui](https://github.com/luke-kucing/alaya-tui) is a Go + Bubble Tea terminal dashboard for vault observability and agent-agnostic chat. It shows vault health, tails the audit log, browses notes, and spawns any configured LLM agent as a subprocess.

## Status

All 5 milestones implemented plus advanced RAG pipeline, pluggable vault backend (zk + Obsidian), and in-memory metadata cache. 607+ unit tests passing. See [open issues](https://github.com/luke-kucing/alaya/issues) for planned improvements.
