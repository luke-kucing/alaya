# Note-vault retrieval with graph expansion

**alaya `main` (`0716f87`) + #339, 2026-12-04. Synthetic 1,000-note vaults, seed 0, embedder `embeddinggemma-300m`, local CPU run.**

LongMemEval and LoCoMo are chat logs with no `[[wikilinks]]`, so they never exercise graph
expansion. This eval generates a vault that does (`tests/eval/vault/generate.py`) and scores
retrieval against gold notes taken from the generator's own facts. No queries are handwritten or
LLM-written, and no LLM or API key is needed.

## The vault

`generate(dest, n_notes, seed, link_mode)` writes people, services, projects, decisions,
incidents, meetings and daily notes that link to each other, and returns the queries.
The same arguments always produce the same files and the same queries.

- **zk:** `.zk/config.toml`, slug filenames, `title:` frontmatter, title links.
- **Obsidian:** `.obsidian/`, title-as-filename and no `title:`, filename links in mixed
  spellings (`[[Plover Relay]]`, `[[plover relay]]`, `[[services/Plover Relay]]`,
  `[[Plover Relay#Ownership|the impacted service]]`), and YAML block and flow `tags:`.
  It also has stem collisions: every project overview is `projects/<Name>/Overview.md`,
  linked folder-qualified, and archived people share a stem with the live person note,
  so bare links resolve to the shorter path.

Queries come in three hop types, 50 of each:

| hops | example | gold note |
|---|---|---|
| 0 | "Which cluster does Plover Relay run on?" | the service note (named in the query) |
| 1 | "Which cluster runs the service that incident INC-10031 hit?" | incident → **service** |
| 1 | "What is the budget code of the project reviewed in meeting MTG-60012?" | meeting → **project** |
| 2 | "What is the badge number of the person who owns the service that incident INC-10031 hit?" | incident → service → **owner** |
| 2 | "What is the badge number of the lead of the project that decision DEC-20012 applies to?" | decision → project → **lead** |

For 1-hop and 2-hop queries, the gold note shares no distinctive term with the query, and its
graph distance from the anchor note is exactly the hop count. Unit tests check both
(`tests/unit/test_vault_eval_generator.py`, with Obsidian links resolved by `pick_wikilink_path`).

## Variants and metrics

The two graph features sit on different tools, so each is compared with its own no-graph baseline:

- `search` / `search+graph`: `search_notes(limit=20)` without and with `graph_expand`. This is
  the 1-hop `expand_with_graph`, called exactly as the MCP tool calls it, with a warm `VaultMetadataCache`.
- `recall` / `recall+ppr`: `memory_recall` without and with `graph_expand`. This is the
  bi-temporal Personalized PageRank in `graph_store`.
- `recall+auto`: `memory_recall` with `graph_expand` unset, so PPR runs only for queries that reach
  the answer through an unnamed note ("the service that incident X hit"). This is the default (#364).

Metrics:

- `recall@k`: the gold note is in the top *k* ranked notes.
- `anchor@10`: the note the query names was retrieved in the top 10.
- `gold@B`: the gold note is visible within a budget of *B* tokens. For `memory_recall`, that
  is its output at `budget_tokens=B`. For `search_notes`, it is the first *B* tokens of the
  result table.
- `tokens@4000`: output tokens.
- `median ms`: median query latency.

## Results (1,000 notes, 150 queries per link mode)

Both vaults have 1,150 chunks and index in about 40 s.

| link mode | variant | hops | recall@5 | recall@10 | gold@1k | gold@2k | gold@4k | tokens@4k | median ms |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| zk | search | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1231 | 45.2 |
| zk | search | 1 | 0.000 | 0.000 | 0.000 | 0.020 | 0.020 | 1839 | 46.4 |
| zk | search | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1787 | 46.9 |
| zk | **search+graph** | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1072 | 45.8 |
| zk | **search+graph** | 1 | 0.340 | **0.740** | 0.760 | 0.860 | 0.860 | 1563 | 46.8 |
| zk | **search+graph** | 2 | 0.000 | **0.000** | 0.000 | 0.000 | 0.000 | 1524 | 47.3 |
| zk | recall | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3895 | 57.3 |
| zk | recall | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3938 | 58.3 |
| zk | recall | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3966 | 59.2 |
| zk | **recall+ppr** | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3919 | 72.8 |
| zk | **recall+ppr** | 1 | 0.740 | **0.900** | 0.820 | 0.920 | 1.000 | 3955 | 74.7 |
| zk | **recall+ppr** | 2 | 0.020 | **0.260** | 0.040 | 0.680 | 0.840 | 3951 | 75.3 |
| obsidian | search | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1209 | 45.8 |
| obsidian | search | 1 | 0.000 | 0.000 | 0.000 | 0.020 | 0.020 | 1853 | 46.4 |
| obsidian | search | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1793 | 46.7 |
| obsidian | **search+graph** | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1068 | 45.9 |
| obsidian | **search+graph** | 1 | 0.120 | **0.180** | 0.220 | 0.240 | 0.240 | 1614 | 46.8 |
| obsidian | **search+graph** | 2 | 0.000 | **0.000** | 0.000 | 0.020 | 0.020 | 1561 | 47.0 |
| obsidian | recall | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3903 | 56.8 |
| obsidian | recall | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3967 | 57.7 |
| obsidian | recall | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 3955 | 58.4 |
| obsidian | **recall+ppr** | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3917 | 73.8 |
| obsidian | **recall+ppr** | 1 | 0.720 | **0.960** | 0.800 | 0.980 | 1.000 | 3952 | 75.0 |
| obsidian | **recall+ppr** | 2 | 0.020 | **0.140** | 0.020 | 0.500 | 0.720 | 3956 | 75.6 |

`anchor@10` is 1.000 in every row: retrieval always finds the note the query names. Every miss
below is a graph miss, not a retrieval miss.

## What this shows

1. **Without the graph, link-only answers are unreachable.** Both baselines score 0 on 1-hop and
   2-hop queries, and the generator guarantees there is nothing lexical to find.
2. **Both graph features recover 1-hop answers in zk.** recall@10 on 1-hop queries is 0.74 with
   `expand_with_graph` and 0.90 with PPR, and PPR puts the gold note in a 2k budget 92% of the time.
   Neither hurts direct queries. The cost is roughly 0 ms for `expand_with_graph` and about 16 ms for PPR.
3. **`search_notes(graph_expand=True)` is mostly broken on Obsidian vaults.** 1-hop recall@10 is
   0.18 on Obsidian against 0.74 on zk. The cause is that `search_notes` calls
   `expand_with_graph(results, vault, cache=cache)` without `link_resolution`, so it runs in TITLE
   mode on every vault. There, links are keyed by the case-sensitive cache title, which is the stem.
   This has two effects:
   - The `Overview.md` stem collisions all map to one project, so project hits are 0 of 30.
   - Lowercase `[[plover relay]]` links miss, so service hits are 9 of 20.

   The function itself handles Obsidian correctly when given `LinkResolution.FILENAME` (#328/#330),
   so the fix belongs at the `search_notes` call site, like `vault_graph` in `tools/graph.py`.
   It is not fixed in this PR.
4. **PPR reaches 2 hops only some of the time** (recall@10 0.26 zk, 0.14 Obsidian; 0.34 and 0.24
   on seed 1). The gold note *is* in the gold@2k/4k budget 50-84% of the time. Traced in #339:
   - On zk, the 2-hop gold was always in PPR's top 15 but never in its top 5, so
     `max_expansion=5` cut it on every query. It is now 10.
   - PPR mass falls about 3x per hop, so every 1-hop neighbour of a seed outranks a 2-hop note. An
     incident links its service *and* its responders, so the owner is about the 4th graph note
     from the anchor alone. This is inherent to PPR: it has no idea which relation the query
     follows, so nothing structural lifts the owner above a responder.
   - The second seed is a lookalike decoy (another incident) that used to get a fixed 0.8 of the
     anchor's seed mass, adding its own 1-hop neighbours ahead of the gold. Seeds are now weighted by
     retrieval score, as in HippoRAG 2.
   - New graph notes were scored at `0.85 * top * ppr/top_ppr`, which put a 2-hop note (~0.35 of the
     top PPR) below most direct hits. They now use the fourth root of that ratio, so 1- and 2-hop
     notes can outrank weak direct hits but never the top hit. **The cost is displacement:** on
     0-hop queries, 3.8 of the 10 direct (`recall`) top-10 notes stay in the `recall+ppr` top 10,
     against 6.4 before. This eval has no query whose gold is a direct hit at rank 2-10, so it cannot
     say whether that loses answers; real vaults with several relevant direct hits may.

   The rest of the 2-hop gap is the 1-hop fan-out above; closing it needs a query-aware signal
   (relation types or a reranker over graph notes), not PPR tuning.
5. **Obsidian 1-hop now matches zk** (0.96 vs 0.90; it was 0.76 vs 0.86 before this fix). The gap
   was not link resolution (#340 fixed that). In all 12 Obsidian misses before the fix the anchor
   was the top hit; 9 golds were expanded but scored below the 10th note, and 3 were not in the top 20
   at all. The fourth-root score and the wider cut recover them. The PPR overhead over `recall`
   went from 15-16 ms to 16-17 ms (five more excerpt reads).

## Reproduce

```bash
make eval-vault                                  # 1,000 notes, zk and Obsidian
make eval-vault EVAL_ARGS="--sizes 1000,5000 --per-hop 20"
uv run python -m tests.eval.vault.run --merge tests/eval/results/vault-*.json
```

The manual workflow **Vault eval** (`.github/workflows/vault-eval.yml`) runs one job per
(link mode, size), with sizes 1000 and 5000 by default, and merges them into a step summary.
Generated vaults go to a temp dir and are never committed.
