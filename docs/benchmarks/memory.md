# Outdated facts: does supersession keep stale facts out of recall?

**Branch `feat/333-outdated-facts-eval` (`3fe5bc0`), 2026-12-04. 200 changing + 50 constant entities,
550 notes, seed 0, embedder `embeddinggemma-300m`, local CPU run. The `dream` mode was not run (no API key).**

Raw results: `tests/eval/results/facts-2026-12-04-3fe5bc0-200.{json,md}`.

## What it measures

`tests/eval/graph_and_dream/facts.py` generates a seeded vault. Every *changing* entity has a v1 fact in
an earlier dated note and a v2 fact in a later one. There are five kinds, 40 entities each: a lunch-spot
preference, a hosting-vendor decision, a mailing address, a dependency version and a service owner.
*Constant* entities state one value that never changes. *Distractor* notes mention a changing entity
without stating any value. Every value is a distinct string and never a substring of another, and the v2
note never names the old value, so string matching in the recall output is unambiguous.

Gold (which note replaces which) is kept only in the generator's return value. Note paths are
`notes/<date>-<n>.md` with a shuffled counter, titles are `Log <date> <n>`, and a note's mtime is its date.

One query per entity asks for the current value ("What is <person>'s current mailing address?").
It runs through `memory_recall` at budgets of 500, 1000 and 2000 tokens. Queries avoid words such as
"today" and "recently", because the query router turns those into a date filter.

| Metric | Meaning |
|---|---|
| `current_hit` | the v2 value is in the recall output |
| `stale_rate` | the v1 value is in the output and v2 is absent or printed after it (ranked below) |
| `both_rate` | both values are in the output |
| `constant_hit` | constant entities: the value is in the output (supersession must not hide them) |

Stale and both rates count changing entities only.

### Ingest modes

- **`explicit`**: raw notes without the v2 notes. Each v2 is then written with
  `memory_checkpoint(..., supersedes=[v1 note])`. This is the real flow when an agent knows it is
  updating a fact, so it names the target from generator knowledge.
- **`dream`**: all raw notes, then `memory_dream` is called until its queue is empty. The default model
  is `gpt-4o-mini` at `https://api.openai.com/v1`, using `OPENAI_API_KEY`. The dream sees raw notes
  only. Its applied supersessions are scored for precision and recall by their `old` note against the
  gold v1 notes, and the run reports LLM calls and tokens. Tokens are counted with alaya's tokenizer,
  because `complete()` drops the API's usage field.
- **`raw`**: all raw notes and no supersession. This is the baseline.

## Results

| Mode | Budget | n | `current_hit` | `stale_rate` | `both_rate` | `constant_hit` | Avg tokens |
|---|---|---|---|---|---|---|---|
| `explicit` | 500 | 200 | **1.000** | **0.000** | 0.000 | 1.000 | 456 |
| `explicit` | 1000 | 200 | **1.000** | **0.000** | 0.000 | 1.000 | 929 |
| `explicit` | 2000 | 200 | **1.000** | **0.000** | 0.000 | 1.000 | 1792 |
| `raw` | 500 | 200 | **1.000** | 0.595 | 1.000 | 1.000 | 472 |
| `raw` | 1000 | 200 | **1.000** | 0.595 | 1.000 | 1.000 | 947 |
| `raw` | 2000 | 200 | **1.000** | 0.595 | 1.000 | 1.000 | 1918 |
| `dream` | — | — | see [Real-LLM dream run](#real-llm-dream-run) | — | — | — | — |

Ingest plus indexing took 22.3 s for `explicit` and 17.4 s for `raw`.

### Real-LLM dream run

**After #367 (`2e368d2`), 2026-12-22. 100 changing + 25 constant entities, seed 0, local run. The dream
used Claude Haiku 5.5 through `claude -p` (`EVAL_DREAM_LLM`), not gpt-4o-mini.** Raw results:
`tests/eval/results/facts-2026-12-22-2e368d2-100.md`.

| Mode | Budget | n | `current_hit` | `stale_rate` | `both_rate` | `constant_hit` | Avg tokens |
|---|---|---|---|---|---|---|---|
| `dream` | 500 | 100 | 0.970 | 0.010 | 0.180 | 0.960 | 460 |
| `dream` | 1000 | 100 | **1.000** | 0.010 | 0.210 | 1.000 | 947 |
| `dream` | 2000 | 100 | **1.000** | 0.010 | 0.210 | 1.000 | 1923 |
| `raw` | 500 | 100 | 0.970 | 0.030 | 0.900 | 1.000 | 428 |
| `raw` | 1000 | 100 | **1.000** | 0.030 | 0.990 | 1.000 | 946 |
| `raw` | 2000 | 100 | **1.000** | 0.030 | 1.000 | 1.000 | 1965 |

The dream took 8 LLM calls (54k prompt + 27k output tokens) and wrote 190 cards. It applied 86
supersessions, all correct: **precision 1.000, recall 0.860**. Nothing was skipped as never offered.

| Run (one each, Haiku 5.5) | Applied (correct) | Precision | Recall | `both_rate` @2000 | `stale_rate` |
|---|---|---|---|---|---|
| before: `4bb4289`, 2026-12-10 (before #361) | 52 (52) | 1.000 | 0.520 | 0.480 | 0.080 |
| per-sentence candidates: `78f7060` | 69 (69) | 1.000 | 0.690 | 0.310 | 0.040 |
| plus a prompt rule that listed the eval's five value kinds: `cb2e6bb` (not kept) | 95 (95) | 1.000 | 0.950 | 0.050 | 0.000 |
| plus the same rule without the list: `2e368d2` (merged) | 86 (86) | 1.000 | 0.860 | 0.210 | 0.010 |

- **Half the misses were never offered.** One candidate query per batch note used the whole body, and the
  two boilerplate sentences each note shares with ~45 others outranked the older note behind the one
  sentence that changed. In an offline run (no LLM, so no cards), the older note was offered for 62 of 100
  pairs, and 36 of the 48 misses in the before run were among the 38 not offered. Candidates now come
  from one query per sentence (headings skipped), best hit of each sentence first, 6 per note: 95 of 100
  offered offline, at about 70-80 candidate lines per call instead of about 60.
- **The rest were offered but not linked**, mostly preference and address changes. The prompt now asks
  for a supersession whenever a newer note replaces a stated value, for preferences as well as facts,
  even when a card is written for the new value. Naming the kinds (address, favourite, owner, vendor,
  version) reached 0.95, but those are the eval's own kinds, so the general rule is what ships.
- **In the final run**, per the raw LLM outputs: 76 old notes were offered in the call that consolidated
  their new note, and 66 of those were linked there. Another 20 were linked in a later call, where the old
  note was offered as a candidate for a different batch note. 10 offered pairs were not linked, 7 of them
  preferences. Offering is lower
  than offline (76, not 95) because real cards are exempt from the date filter and take candidate slots.
- The before run predates #361 (cards dated by `valid_from`), so part of the `stale_rate` drop is #361.
  The last three runs share a base, main after #370.
- Raw `stale_rate` is 0.03 here against 0.595 in the 200-entity table above. That table predates #346.

### What the numbers say

- **Explicit supersession works.** No stale value reaches the context, and every v2 is found at
  every budget, even though checkpoints are weighted by their default `confidence` of 0.7.
- **Without supersession, both versions always come back, and the stale one is printed first in 59.5%
  of cases.** That figure comes from five sentence templates, so it is not a general property of recall.
  The rate tracks how close each template's wording is to its query. At budget 500:

  | Kind | Stale | Why |
  |---|---|---|
  | address | 40/40 | v1 and the query both say "mailing address"; v2 says "post … should now go to" |
  | vendor | 37/40 | |
  | version | 17/40 | |
  | owner | 14/40 | |
  | preference | 11/40 | |

  The ranking path (`router.py`, `memory.py`) only reads dates when a query carries a temporal phrase.
  Nothing in it preferred the newer of two conflicting notes, so the baseline was decided by wording.
  #346 adds a recency tiebreak; see below.
- **`current_hit` saturates, and the budget axis carries no information here.** Every query names its
  entity, and entity names are unique, so retrieval is easy at 500 tokens. Notes are about 70 tokens,
  so both versions already fit at 500. This suite measures which version wins, not whether the entity
  is found at all.

## Fixed: the newer of two conflicting notes leads for "current" questions (#346)

Dates were already shown. With the default contextual chunk prefix, each recalled note prints
`Date: <frontmatter date>`, so the reader could tell the versions apart, but the older one often came first.

`get_memory_context` now runs `_prefer_newer` after weighting, trimming and graph expansion. It does nothing
unless all of these hold:

- **The query asks for the present state.** It contains *now*, *current(ly)*, *these days*, *nowadays*,
  *at the moment*, *latest*, *anymore* or *still*.
- **It names an entity.** The entity is the capitalised words after the first.
- **The entity is specific.** At most half the hits name it. A chat's speakers are in every hit, so they
  say nothing about which hits are about the same thing.

Hits that name the whole entity, have a date and score at least 60% of the best of them swap slots newest
first. The date comes from frontmatter `date`, then `updated`, then a `YYYY-MM-DD` in the filename. Every
other hit keeps its slot and no score changes.

`raw` mode, 200 changing entities, seed 0, same machine and embedder as above:

| Budget | `stale_rate` before → after | `current_hit` | `both_rate` |
|---|---|---|---|
| 500 | 0.595 → **0.020** | 1.000 → 1.000 | 1.000 → 0.985 |
| 1000 | 0.595 → **0.020** | 1.000 → 1.000 | 1.000 → 1.000 |
| 2000 | 0.595 → **0.020** | 1.000 → 1.000 | 1.000 → 1.000 |

All five query templates contain a present-state word, so this suite does not measure the gate's
coverage. A query like "What is X's mailing address?", or an entity written in lower case, gets no
tiebreak and keeps the old wording-driven order.

Regression checks, `base` variant, before → after:

- **LongMemEval-S** (`--per-type 10`, 60 questions):
  - Unchanged at every budget, except one knowledge-update question at budget 1000 ("What company is
    Rachel … currently working at?").
  - On that question the newer session now leads. It pushes the older evidence session out of the
    budget, so knowledge-update `recall_all` goes 1.000 → 0.900 while `evidence_hit` goes 0.900 → 1.000.
  - Temporal-reasoning is unchanged.
- **LoCoMo** (1,540 questions): every row is identical or better. Single-hop `session_recall_all` gains
  0.001 at budgets 500 and 1000.

The query-intent gate is what makes this neutral. Without it, the same tiebreak also fired on
past-tense questions ("When did Caroline go to …", "What was my previous goal …"):

- **LoCoMo:** `session_recall_all` fell 0.726 → 0.701 at budget 500, with temporal 0.804 → 0.754.
- **LongMemEval:** knowledge-update `recall_all` fell 1.000 → 0.700 at budget 1000.

## Fixed: an expired superseding checkpoint used to hide the fact (#344)

`memory_checkpoint` writes agent memory with `ttl_days=30` by default, and recall drops expired agent
memory. The v1 note stays superseded, so 30 days after an agent recorded an update the explicit way,
neither value was recalled. A scratch run with `ttl_days=0` gave `current_hit` 0.000.

Since #344, a note that supersedes another never expires: it holds the current version of the fact.

## Fixed: `memory_dream` now offers earlier notes as supersession candidates (#345)

`memory_dream` reads the 25 newest unconsolidated notes by file mtime per LLM call. Before #345,
`_dream_may_supersede` let it supersede only a note in the same batch or a `memory/` card, and the prompt
never showed earlier notes or cards. When v1 and v2 were written weeks or months apart, they almost never
shared a batch, so the dream could not link them.

Since #345, for each batch note the dream retrieves its 3 most similar earlier notes through
`get_memory_context`. That path already drops superseded notes. It also skips notes dated after the batch
note, except `memory/` cards. The dream lists these candidates under the batch with their path, date and
a 200-character excerpt, sorted by path, and adds them to the allow-list. A supersession may still name
only a note the LLM was shown (batch or candidate) or a `memory/` card; any other path is skipped and
returned in `supersessions_skipped`.

- **Needs the vector index:** with no index there are no candidates, and the dream behaves as before.
  The eval now indexes the vault before dream mode, and again after it.
- **Prompt cost:** the candidate lines count against the same prompt budget as the notes. With the stub
  run below, the prompt grows by about 2,000 tokens per call at 25 notes per call. The worst case is
  25 × 3 lines of about 70 tokens each, or roughly 5,000 tokens.
- **A v1 superseded as a candidate leaves the queue.** It never gets its own fact card.

Stub-LLM measurement: the stub supersedes every v1/v2 pair whose paths both appear in the prompt,
plus one wrong pick per call. The 100-entity vault uses seed 0 and 25 notes per call.

| Retrieval | Correct supersessions | Precision | LLM calls | Prompt tokens per call |
|---|---|---|---|---|
| before #345 (batch only) | 3 / 100 | 0.214 | 11 | 1,743 |
| after, real index (fastembed + LanceDB) | 71 / 100 | 0.887 | 9 | 3,765 |

In the after row, most misses come from the query rather than k. The query is the whole batch note, and
the note's unrelated sentences dilute it. A check run before the dream, querying each v2 note's body,
found that v1 is missing from the 20-hit pool for 28 of 100 entities. For another 37, v1 ranks 4th to
20th. #367 replaced it with one query per sentence; see [Real-LLM dream run](#real-llm-dream-run).

`tests/unit/test_facts_eval.py::test_dream_wiring_with_stub_llm` runs a 20-entity version with a lexical
stand-in for the index. It gets recall 1.0 and asserts at least 0.8; main gets 0.1. For real-LLM numbers,
see [Real-LLM dream run](#real-llm-dream-run).

## Running it

```bash
make eval-graph-dream                                   # 100 entities (CI size); dream runs if a key is set
make eval-graph-dream EVAL_ARGS="--facts 200 --fact-modes explicit,raw"
OPENAI_API_KEY=... make eval-graph-dream EVAL_ARGS="--fact-modes dream --dream-batch 25"
EVAL_DREAM_LLM=claude:claude-haiku-5-5 make eval-graph-dream EVAL_ARGS="--fact-modes dream,raw"  # local CLI login
```

`ALAYA_LLM_URL`, `ALAYA_LLM_MODEL` and `ALAYA_LLM_API_KEY` point the dream mode at any OpenAI-compatible
server. The `Outdated facts eval` workflow (`.github/workflows/facts-eval.yml`) runs it manually and
passes the `OPENAI_API_KEY` secret when it is set. Without the secret, the dream mode is skipped with a
message.

The older Phase 4 table in the same run hand-feeds gold supersessions to
`memory_commit_consolidation`. It is a smoke test of the commit mechanics, not a metric.
