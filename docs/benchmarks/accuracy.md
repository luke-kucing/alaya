# End-to-end QA accuracy (LongMemEval, LoCoMo)

alaya's other benchmarks measure retrieval: did `memory_recall` return the evidence? Mem0, Zep and the
LongMemEval and LoCoMo papers report something else: a reader LLM answers from the retrieved context, and an
LLM judge grades the answer. This page covers that metric (#335). High recall alone does not show the answer
is right.

**Full runs with Claude Haiku as reader and Gemini as judge** (see [below](#full-run-claude-haiku-reader-gemini-judge)):
LongMemEval-S **0.786** at a 2k budget (oracle 0.962), LoCoMo **0.803** (full-context 0.860). They are not
comparable with the published gpt-4o-mini rows. The GPT-4o-mini rows are still pending: no `OPENAI_API_KEY`
is available.

## Full run: Claude Haiku reader, Gemini judge

Run locally on 2026-12-23 at `8fc3071`, through the `claude` and `agy` CLI logins, variant `base` at a
2,000-token budget, temperature 0. Reader `claude-haiku-5-5`, judge `gemini-4-neon-low`: a different
family, so the judge does not grade its own answers. 0 unscored questions in either run.

**Not comparable with the published tables below**: the reader and the judge differ from every published
row. Compare alaya with its own `oracle` and `full-context` ceilings, which use the same reader and judge.

LongMemEval-S, all 500 questions (226 minutes). [Raw results](../../tests/eval/results/2026-12-23-8fc3071.md).

| Type | n | alaya `base` 2k | `oracle` (gold sessions) |
|---|---|---|---|
| single-session-user | 70 | 0.957 | 0.986 |
| single-session-assistant | 56 | 0.964 | 1.000 |
| single-session-preference | 30 | 0.833 | 1.000 |
| multi-session | 133 | 0.609 | 0.910 |
| knowledge-update | 78 | 0.897 | 0.974 |
| temporal-reasoning | 133 | 0.722 | 0.970 |
| abstention (`*_abs`) | 30 | 0.933 | 0.967 |
| **all** | 500 | **0.786** | **0.962** |

The type rows include that type's abstention questions; the abstention row counts them again. Most of the gap
to the oracle is in multi-session and temporal-reasoning. Retrieval reaches the evidence: a gold session is in
the 2k context for 99.6% of answerable questions. But all gold sessions are there for only 90.1% of
multi-session and 85.0% of temporal-reasoning questions, and those questions need every session.

LoCoMo, all 10 conversations, 1,540 questions in categories 1-4 (91 minutes).
[Raw results](../../tests/eval/results/2026-12-23-8fc3071-locomo-embeddinggemma-300m.md).

| Category | n | alaya `base` 2k | `full-context` (~21k) | `oracle` (gold sessions) |
|---|---|---|---|---|
| single-hop (4) | 841 | 0.893 | 0.916 | 0.938 |
| multi-hop (1) | 282 | 0.603 | 0.762 | 0.805 |
| open-domain (3) | 96 | 0.552 | 0.656 | 0.663 (n=92) |
| temporal (2) | 321 | 0.816 | 0.863 | 0.903 (n=320) |
| **all** | 1,540 | **0.803** | **0.860** | **0.890** (n=1,535) |

With about a tenth of the conversation (1,964 tokens on average, 10.9× compression) alaya scores 93% of
full-context. Multi-hop is the weak spot: the evidence for every hop is in the context for only 36% of those
questions, against 94% for single-hop.

As a rough reference only: in the Mem0 paper (gpt-4o-mini reader and judge), Mem0 reaches 92% of that paper's
full-context score, Mem0 with graph 94% and Zep 91%. The readers, judges and prompts differ, so this ratio is
the closest comparison available, not a ranking.

## Sample runs: before and after #368-#371

The two samples below were used to measure the feature work before the full run.


Run locally through the `claude` and `agy` CLI logins (no API key), variant `base` at a 2,000-token
budget, temperature 0. Reader `claude-haiku-5-5` (`claude -p`), judge `gemini-4-neon-low` (`agy`). A
different family judges, so the judge does not grade its own answers. Two runs on the same questions:
`4906fe6` (2026-12-22) and `ad0f2f3` (2026-12-23), after #368 (multi-hop graph gate), #369 (sibling chunk
decay), #370 (note date in the recall header) and #371 (dream candidates). The oracle and full-context rows
do not depend on alaya's retrieval, so they are the same in both runs.

**Not comparable with the published tables below.** The reader and the judge differ from every published
row, and these are samples, not the full sets. Use them to compare alaya with its own `oracle` and
`full-context` ceilings under the same reader and judge. With n = 20 to 30 per type, a change of one
question moves a type's score by 0.03 to 0.05.

LongMemEval-S, 140 questions (20 per type, seed 0; the overall row weights types equally, unlike the full
500-question set). 0 unscored. Raw results: [before](../../tests/eval/results/2026-12-22-4906fe6.md),
[after](../../tests/eval/results/2026-12-23-ad0f2f3.md).

| Type | n | `base` 2k, `4906fe6` | `base` 2k, `ad0f2f3` | `oracle` (gold sessions) |
|---|---|---|---|---|
| single-session-user | 21 | 0.857 | 1.000 | 1.000 |
| single-session-assistant | 20 | 0.900 | 0.950 | 1.000 |
| single-session-preference | 20 | 0.900 | 0.900 | 1.000 |
| multi-session | 30 | 0.700 | 0.700 | 0.867 |
| knowledge-update | 24 | 0.792 | 0.875 | 1.000 |
| temporal-reasoning | 25 | 0.720 | 0.800 | 1.000 |
| abstention (`*_abs`) | 20 | 0.950 | 0.900 | 0.950 |
| **all** | 140 | **0.800** | **0.857** | **0.971** |

The type rows include that type's abstention questions; the abstention row counts them again across types.
Retrieval on the same sample: recall_all@10 is 1.000 in both runs. At the 2k budget the evidence chunk was in
the context for 82.5% of answerable questions before and 89.2% after (#369). Multi-session is unchanged: the
all its gold sessions are in the 2k context for only 80% of those questions.

LoCoMo, conversations 0, 4 and 8 (`--shard 0/4`), 486 questions in categories 1-4. 0 unscored. Raw
results: [before](../../tests/eval/results/2026-12-22-4906fe6-locomo-embeddinggemma-300m-shard0of4.md),
[after](../../tests/eval/results/2026-12-23-ad0f2f3-locomo-embeddinggemma-300m-shard0of4.md).

| Category | n | `base` 2k, `4906fe6` | `base` 2k, `ad0f2f3` | `full-context` (~20k) | `oracle` (gold sessions) |
|---|---|---|---|---|---|
| single-hop (4) | 250 | 0.868 | 0.880 | 0.896 | 0.932 |
| multi-hop (1) | 100 | 0.590 | 0.630 | 0.800 | 0.770 |
| open-domain (3) | 40 | 0.625 | 0.575 | 0.700 | 0.632 (n=38) |
| temporal (2) | 96 | 0.750 | 0.771 | 0.823 | 0.885 |
| **all** | 486 | **0.767** | **0.782** | **0.846** | **0.866** (n=484) |

alaya's 2k context is about a tenth of the full conversation and scores 0.782 against 0.846. LoCoMo is the
untuned holdout: none of the four changes was tuned on it. Multi-hop is still the weak spot: the evidence for
all hops was in the context for only 45% of those questions (44% before).

Cost: the LongMemEval sample took 72 to 74 minutes and the LoCoMo shard 13 to 45 minutes on a laptop (the
second run reused cached ceiling answers), with 4 parallel CLI calls. Both ran on subscription logins, so there is no dollar figure.

To reproduce:

```bash
M=claude:claude-haiku-5-5,agy:gemini-4-neon-low
uv run python -m tests.eval.longmemeval.run --per-type 20 --variants base --budgets 2000 --answer --answer-model $M
uv run python -m tests.eval.locomo.run --shard 0/4 --variants base --budgets 2000 --answer --answer-model $M
```

`--answer-model` takes `claude:<model>` or `agy:<model>` for a CLI login, and `reader,judge` to split the
roles. `EVAL_CLI_WORKERS` sets the number of parallel CLI calls (default 4). A failed CLI call raises, so it
is reported as unscored and never cached.

## Method

Both harnesses take `--answer` (and `--answer-model`, default `gpt-4o-mini-2024-07-18`):

```bash
OPENAI_API_KEY=... uv run python -m tests.eval.longmemeval.run --answer --variants base --per-type 5
OPENAI_API_KEY=... uv run python -m tests.eval.locomo.run --answer --variants base --max-convs 1
```

In CI, set the `answer` input on the **LongMemEval** or **LoCoMo** workflow. The key comes from the
`OPENAI_API_KEY` repo secret and is given only to the step that runs the harness.

For each (question, variant, budget), the context `memory_recall` returned goes to the reader. The reader's
answer then goes to the judge. GPT-4o-mini plays both roles, pinned to the dated snapshot
`gpt-4o-mini-2024-07-18`, at temperature 0. The published Mem0 and Zep numbers below used gpt-4o-mini as the
reader, but neither paper states the snapshot. LongMemEval's own scripts map `gpt-4o-mini` to this snapshot.

Two context rows with no budget sit next to alaya's rows:

- **`oracle`**: the gold evidence sessions only, formatted as the notes alaya indexes. This is the ceiling for a
  perfect retriever with this reader. It skips questions that have no gold sessions, such as LongMemEval's
  `*_abs` abstention questions. Its "all" row can therefore cover fewer questions than alaya's rows, so compare
  the ceiling per type.
- **`full-context`** (LoCoMo only): the whole conversation, if it fits the 128k window with room for the prompt
  and the answer. LoCoMo conversations average about 22k tokens, so they all fit. LongMemEval-S has no
  full-context row: its haystacks average about 107k tokens of notes (Zep reports 115k). Together with the
  prompt and the answer that does not reliably fit a 128k window, and LongMemEval's own script truncates the
  history to fit, which would be a different test.

Prompts are copied verbatim from the sources below. `tests/eval/answer.py` holds them, and they must not be
edited.

| Benchmark | Reader | Judge | Scoring |
|---|---|---|---|
| LongMemEval-S | `run_generation.py` retrieval template with CoT, which is the default `con` reading method. Gets the question date; `max_tokens` 800 | `evaluate_qa.py` `get_anscheck_prompt`: one prompt per type (temporal-reasoning, knowledge-update, single-session-preference; the default for the rest) and the abstention prompt for `*_abs` questions; `max_tokens` 10 | correct if `'yes' in response.lower()`; overall accuracy includes abstention questions, as upstream counts them |
| LoCoMo (J) | Mem0's `ANSWER_PROMPT_ZEP`, their reader for a memory system with one context block, used for every row | Mem0's `ACCURACY_PROMPT`, JSON mode | correct if `label == "CORRECT"`; **category 5 (adversarial) is skipped** and never sent to the API |

Sources:

- LongMemEval: [`xiaowu0162/LongMemEval@9e0b455`](https://github.com/xiaowu0162/LongMemEval/tree/9e0b455f4ef0e2ab8f2e582289761153549043fc),
  [`src/generation/run_generation.py`](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/generation/run_generation.py)
  and [`src/evaluation/evaluate_qa.py`](https://github.com/xiaowu0162/LongMemEval/blob/9e0b455f4ef0e2ab8f2e582289761153549043fc/src/evaluation/evaluate_qa.py).
- LoCoMo J-score: [`mem0ai/mem0@aae5989`](https://github.com/mem0ai/mem0/tree/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation),
  [`evaluation/prompts.py`](https://github.com/mem0ai/mem0/blob/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation/prompts.py)
  and [`evaluation/metrics/llm_judge.py`](https://github.com/mem0ai/mem0/blob/aae5989e78a6188b3b047c104d960c9ad0927e75/evaluation/metrics/llm_judge.py).
  This is the last commit of the in-repo `evaluation/` directory. Mem0 retired it in `9315e30` in favour of
  `mem0ai/memory-benchmarks`.

Where this harness differs from upstream:

- The OpenAI client is alaya's own `OpenAICompatibleLLM`. Upstream uses the `openai` SDK.
- Mem0 sends the reader prompt as a system message. Here it goes as a user message.
- Mem0's judge crashes on output that is not JSON. Here that output counts as correct only if it contains
  `CORRECT` and not `WRONG`.
- When a call still fails after retries, the question is reported as **unscored** and the run carries on.
  Unscored questions are left out of `n` and accuracy, and the table shows how many there were.
- Token counts come from alaya's tokenizer (tiktoken, when installed) on the prompt and the response, not from
  the API's usage field.

### Cache, shards, cost

Every reader and judge call is cached in `tests/eval/results/cache/` (gitignored), keyed by the sha256 of
(model, rendered prompt, `max_tokens`, JSON mode). The rendered prompt contains the template, the context and
the question, so a change to any of them, or to the model, is a cache miss. A rerun on the same machine makes
no API calls.

Each answer, verdict and token count is also written to the result JSON (`answers`). LongMemEval's `--merge`
and the summary work from that JSON, so the merge job needs neither the cache nor the key.

The CI runners' cache does not outlive the job, so a CI rerun pays again.

The report gives accuracy overall and per question type or category, for each (variant, budget). It also gives
reader and judge token counts, and an estimated cost based on `PRICES` in `tests/eval/answer.py`: $0.15 per
million input tokens and $0.60 per million output tokens, the gpt-4o-mini list price. **Check current pricing.**

Estimated cost at the workflow defaults. These estimates come from measured context sizes (about 1k, 2k and
4k tokens per budget, about 4k-token LongMemEval oracles, about 22k-token LoCoMo conversations), assuming about
250 reader output tokens with CoT on LongMemEval and about 120 on LoCoMo:

| Run | Calls (reader + judge) | Est. cost |
|---|---|---|
| LongMemEval-S, 500 questions, 1 variant × 3 budgets | 3,000 | ≈ $0.90 |
| LongMemEval-S `oracle` row | 1,000 | ≈ $0.40 |
| LongMemEval-S, 12 default variants + oracle | ≈ 37,000 | ≈ $11 |
| LoCoMo, 1,540 questions (cat. 1-4), 1 variant × 4 budgets | 12,320 | ≈ $3.20 |
| LoCoMo `oracle` + `full-context` rows | 6,160 | ≈ $6 (full-context ≈ $5.40) |
| LoCoMo, 6 default variants + both context rows | ≈ 80,000 | ≈ $25 |

## Results next to published numbers

Every published number below is quoted from the cited paper. The setups differ (see [Caveats](#caveats)), so
treat them as reference points, not as a leaderboard.

### LoCoMo, LLM-as-a-judge (J), categories 1-4

| System | Reader / judge | Single-hop | Multi-hop | Open-domain | Temporal | Overall J | Source |
|---|---|---|---|---|---|---|---|
| **alaya `base`, 4k budget** | gpt-4o-mini-2024-07-18 / same | pending | pending | pending | pending | pending first CI run | this repo |
| **alaya `oracle`** (gold sessions) | gpt-4o-mini-2024-07-18 / same | pending | pending | pending | pending | pending first CI run | this repo |
| **alaya `full-context`** | gpt-4o-mini-2024-07-18 / same | pending | pending | pending | pending | pending first CI run | this repo |
| Mem0 | gpt-4o-mini / see caveats | 67.13 | 51.15 | 72.93 | 55.51 | 66.88 | [Mem0 paper][mem0], Tables 1 and 2 |
| Mem0 with graph (Mem0^g) | gpt-4o-mini / see caveats | 65.71 | 47.19 | 75.71 | 58.13 | 68.44 | [Mem0 paper][mem0], Tables 1 and 2 |
| Zep (as run by Mem0) | gpt-4o-mini / see caveats | 61.70 | 41.35 | 76.60 | 49.31 | 65.99 | [Mem0 paper][mem0], Tables 1 and 2 |
| LangMem | gpt-4o-mini / see caveats | 62.23 | 47.92 | 71.12 | 23.43 | 58.10 | [Mem0 paper][mem0], Tables 1 and 2 |
| OpenAI memory | gpt-4o-mini / see caveats | 63.79 | 42.92 | 62.29 | 21.71 | 52.90 | [Mem0 paper][mem0], Tables 1 and 2 |
| Full context | gpt-4o-mini / see caveats | — | — | — | — | 72.90 | [Mem0 paper][mem0], Table 2 |
| Best RAG (k=2, 256-token chunks) | gpt-4o-mini / see caveats | — | — | — | — | 60.97 | [Mem0 paper][mem0], Table 2 |

The per-category columns use Mem0's labels as printed. alaya labels categories by the LoCoMo dataset ids
(1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop). Overall J is the like-for-like number.

### LongMemEval-S accuracy

| System | Reader / judge | Context tokens | Overall | Source |
|---|---|---|---|---|
| **alaya `base`, 1k / 2k / 4k budget** | gpt-4o-mini-2024-07-18 / same | ≈ 1k / 2k / 4k | pending first CI run | this repo |
| **alaya `oracle`** (gold sessions) | gpt-4o-mini-2024-07-18 / same | ≈ 4k | pending first CI run | this repo |
| Zep | gpt-4o-mini / gpt-4o | 1.6k | 63.8% | [Zep paper][zep], Table 2 |
| Full context | gpt-4o-mini / gpt-4o | 115k | 55.4% | [Zep paper][zep], Table 2 |
| Zep | gpt-4o / gpt-4o | 1.6k | 71.2% | [Zep paper][zep], Table 2 |
| Full context | gpt-4o / gpt-4o | 115k | 60.2% | [Zep paper][zep], Table 2 |
| Full history (S), CoN | gpt-4o / gpt-4o-2024-08-06 | full haystack | 64.0% | [LongMemEval paper][lme], Figure 3(b) |
| Oracle sessions, CoN | gpt-4o / gpt-4o-2024-08-06 | — | 92.4% | [LongMemEval paper][lme], Figure 3(b) |

The LongMemEval paper reports no gpt-4o-mini accuracy on LongMemEval-S or on the oracle setting. Its only
gpt-4o-mini figure comes from a separate study of commercial chatbots (Table 7). Zep's per-type results with
gpt-4o-mini (Table 3, full context → Zep) are:

| Type | Full context | Zep | alaya `base` 4k |
|---|---|---|---|
| single-session-preference | 30.0% | 53.3% | pending |
| single-session-assistant | 81.8% | 75.0% | pending |
| temporal-reasoning | 36.5% | 54.1% | pending |
| multi-session | 40.6% | 47.4% | pending |
| knowledge-update | 76.9% | 74.4% | pending |
| single-session-user | 81.4% | 92.9% | pending |

Zep's Table 3 prints the same single-session-user figures for gpt-4o-mini and gpt-4o.

## Caveats

- **Different reader.** Every number here depends on the reader as much as on the memory system. alaya uses one
  fixed reader prompt per benchmark: LongMemEval's CoT template, and Mem0's `ANSWER_PROMPT_ZEP`. Mem0 ran its
  own full-context and RAG rows with a different, shorter prompt (`evaluation/src/rag.py`). Zep's paper does
  not give its LongMemEval reader prompt.
- **Different judge.** LongMemEval's paper judges with `gpt-4o-2024-08-06`, which it reports agrees with human
  experts more than 97% of the time. Its metrics script asserts that judge, and Zep also judged with GPT-4o. alaya
  uses gpt-4o-mini as the judge for both benchmarks, matching Mem0's released `llm_judge.py`. LongMemEval
  scores here are therefore not directly comparable with gpt-4o-judged figures. The Mem0 paper describes its judge only as "a separate, more
  capable LLM", while its released code calls `gpt-4o-mini`.
- **Different budget.** Published systems return whatever context they return: Zep averages 1.6k tokens on
  LongMemEval. alaya is reported at fixed token budgets. Compare rows at similar context sizes.
- **2024 model snapshot.** `gpt-4o-mini-2024-07-18` is pinned to stay as close as possible to the published
  runs, which used gpt-4o-mini but did not name a snapshot. If OpenAI retires it, the numbers cannot be reproduced exactly. A newer model would score differently and would
  need its own rows.
- **One run, temperature 0.** The Mem0 paper reports a mean ± SD over runs. One temperature-0 run is close to
  deterministic, but not exactly.
- **Category 5.** Adversarial LoCoMo questions have no gold answer in the dataset and are excluded from J, as
  in Mem0's protocol. alaya's retrieval-side abstention on them is reported in [locomo.md](locomo.md).

[mem0]: https://arxiv.org/abs/2504.19413 "Chhikara et al., Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory, 2025"
[zep]: https://arxiv.org/abs/2501.13956 "Rasmussen et al., Zep: A Temporal Knowledge Graph Architecture for Agent Memory, 2025"
[lme]: https://arxiv.org/abs/2410.10813 "Wu et al., LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory, ICLR 2025"
