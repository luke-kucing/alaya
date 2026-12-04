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
| `dream` | — | — | not run | — | — | — | — |

Ingest plus indexing took 22.3 s for `explicit` and 17.4 s for `raw`.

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
  Nothing in it prefers the newer of two conflicting notes, so the baseline is decided by wording.
- **`current_hit` saturates, and the budget axis carries no information here.** Every query names its
  entity, and entity names are unique, so retrieval is easy at 500 tokens. Notes are about 70 tokens,
  so both versions already fit at 500. This suite measures which version wins, not whether the entity
  is found at all.

## Known issue: an expired superseding checkpoint hides the fact entirely (not fixed here)

`memory_checkpoint` writes agent memory with `ttl_days=30` by default, and recall drops expired agent
memory. The v1 note stays superseded. So 30 days after an agent records an update the explicit way,
neither the old value nor the new one is recalled.

A scratch run of the `explicit` mode with `ttl_days=0` (10 entities, budget 2000) confirmed it:
`current_hit` 0.000 and `stale_rate` 0.000, while `constant_hit` stayed at 1.000. The results above
use fresh checkpoints, so they do not show it. Possible fixes are not expiring a checkpoint that
supersedes something, or clearing `superseded_by` when the replacement expires. That decision belongs
in a separate issue.

## Known limitation in `memory_dream` (not fixed here)

`memory_dream` reads the 25 newest unconsolidated notes by file mtime per LLM call. `_dream_may_supersede`
lets it supersede only a note in the same batch or a `memory/` card, and the prompt never shows earlier
cards. When v1 and v2 are written weeks or months apart, they almost never share a batch, so the dream
cannot link them. When it later reads v1, it may write v1 into a fresh fact card, which nothing
supersedes. This vault spaces v1 and v2 14–240 days apart, so dream recall is expected to be low here.

`tests/unit/test_facts_eval.py::test_dream_wiring_with_stub_llm` shows this with a stub LLM that
supersedes every v1/v2 pair it sees: some gold pairs are never applied. The real-LLM numbers are pending
a run with a key (see below).

## Running it

```bash
make eval-graph-dream                                   # 100 entities (CI size); dream runs if a key is set
make eval-graph-dream EVAL_ARGS="--facts 200 --fact-modes explicit,raw"
OPENAI_API_KEY=... make eval-graph-dream EVAL_ARGS="--fact-modes dream --dream-batch 25"
```

`ALAYA_LLM_URL`, `ALAYA_LLM_MODEL` and `ALAYA_LLM_API_KEY` point the dream mode at any OpenAI-compatible
server. The `Outdated facts eval` workflow (`.github/workflows/facts-eval.yml`) runs it manually and
passes the `OPENAI_API_KEY` secret when it is set. Without the secret, the dream mode is skipped with a
message.

The older Phase 4 table in the same run hand-feeds gold supersessions to
`memory_commit_consolidation`. It is a smoke test of the commit mechanics, not a metric.
