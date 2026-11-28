# LongMemEval-S: retrieval results

**alaya `main` @ `908a2db`, 2026-11-28. All 470 non-abstention questions.**

LongMemEval-S gives each question a haystack of ~50 chat sessions (107k tokens on
average) and names the sessions that hold the answer. We load each haystack into a
fresh vault, index it, call `memory_recall(question, budget_tokens=N)`, and check
which gold sessions came back.

- `recall_all`: every gold session was returned. This is the headline metric,
  because a multi-session question can't be answered from part of its evidence.
- `recall_any`: at least one gold session was returned.

This is a **retrieval** benchmark. It measures whether the evidence reaches the
model, not whether the model then answers correctly. Don't compare these numbers
with the QA accuracy figures published for LongMemEval.

## Headline

| | context per question | recall_all | recall_any |
|---|---|---|---|
| Full context (all sessions) | 107,177 tokens | 1.000 by construction | 1.000 |
| **alaya, 4k budget** | **3,988 tokens (27× less)** | **0.945** | 0.987 |
| alaya, 2k budget | 1,995 tokens (54× less) | 0.843 | 0.972 |
| alaya, 1k budget | 996 tokens (108× less) | 0.713 | 0.949 |

Embedder `nomic-v1.5`, the default.

- **Tokens:** a 4k recall returns every needed session for 94.5% of questions at
  1/27 of the input tokens. LLM input cost for the recalled context drops by the
  same factor at any per-token price.
- **Money:** retrieval runs locally. No API key, no LLM calls, $0 per query.
- **Speed:** median query 113 ms, p95 167 ms, on a 4-vCPU GitHub runner.
- **Better embedder:** with EmbeddingGemma-300m (one env var, below), recall_all
  at 4k is **0.966**. With that strong embedder, plain dense retrieval scores
  0.979, so alaya's fusion doesn't add recall there yet. See below.

## Compared with standard retrieval

The baselines run over the same index, the same 20-candidate pool and the same
budget packing as alaya. Only the ranking differs.

- `bm25`: keyword only.
- `dense`: vector only.

| recall_all | 1k | 2k | 4k | ranked @5 | ranked @10 |
|---|---|---|---|---|---|
| **alaya base** | 0.713 | 0.843 | **0.945** | 0.877 | 0.951 |
| alaya + rerank | **0.745** | **0.857** | **0.951** | **0.881** | **0.953** |
| BM25 | 0.721 | 0.834 | 0.909 | 0.847 | 0.923 |
| Dense (nomic) | 0.704 | 0.845 | 0.906 | 0.855 | 0.911 |

### Which differences are real

Every comparison is paired over the same questions, from the per-question
`rows` in the result files. We count the questions one side
gets right and the other misses, then run an exact sign test on those
disagreements. With 470 questions, gaps under about 3 points are usually noise.

| comparison | budget | wins / losses | p | verdict |
|---|---|---|---|---|
| base vs BM25 | 4k | 24 / 7 | 0.003 | **alaya better (+3.6)** |
| base vs dense | 4k | 24 / 6 | 0.001 | **alaya better (+3.9)** |
| base vs BM25 / dense | 1k, 2k | 24/28, 19/15, 23/19, 14/15 | > 0.6 | tie |
| rerank vs base | 1k | 19 / 4 | 0.003 | **rerank better (+3.2)** |
| rerank vs base | 2k, 4k | 12/5, 4/1 | > 0.14 | no clear gain |
| hyde vs base | 4k | 3 / 13 | 0.02 | **hyde worse (−2.2)** |

**What this means:**

- **At 4k,** alaya's fusion pipeline beats keyword-only and vector-only retrieval
  by a real margin.
- **At 1k and 2k,** it ties them.
- **The cross-encoder reranker** pays off only at the tightest budget, and costs
  ~3.6 s per query (median; p95 5.0 s) on CPU.
- **The `hyde` variant** uses template rewriting, not an LLM. It hurts, so don't
  enable it.

## Model choice matters

Set the embedder with `ALAYA_EMBEDDING_MODEL=<key>`. Changing it triggers a
re-embed. The indexing figures below are on a 4-vCPU runner for one ~107k-token
haystack.

| embedder | index time | alaya 1k | 2k | 4k | dense-only 4k |
|---|---|---|---|---|---|
| `nomic-v1.5` (default) | 197 s | 0.713 | 0.843 | 0.945 | 0.906 |
| `embeddinggemma-300m` | 177 s | **0.762** | **0.885** | **0.966** | **0.979** |
| `potion-retrieval-32m` (static) | **1.1 s** | 0.717 | 0.862 | 0.943 | 0.911 |

- **EmbeddingGemma beats nomic at every budget** (paired: 30/7, 25/5 and 12/2;
  p ≤ 0.013).
- **Potion matches nomic** (4k: 9/10, p = 1) and indexes **180× faster**.
  - Potion is a static, model2vec-style embedding with no transformer at query
    or index time.
  - It is a candidate for large vaults, laptops on battery, or a fast first
    pass.
  - It leans on fusion: its dense-only score is the weakest row, and at 1k
    alaya-with-potion only ties BM25.
- **Fusion helps weak embedders and doesn't help strong ones.**
  - With potion, fusion lifts dense 0.911 to 0.943.
  - With EmbeddingGemma, plain dense is 0.979 against alaya's 0.966 at 4k
    (4/10, p = 0.18), and similar at 2k (9/19, p = 0.09).
  - Neither gap is significant. There is still no evidence that fusion adds
    anything on top of a strong embedder, and tuning the fusion weights per
    embedder is the next experiment.
- Two models were measured on a 120-question pilot and not run at full scale:
  - Granite-small-r2 roughly matched nomic (pilot only).
  - Qwen3-Embedding-0.6B indexed ~3.6× slower than nomic and scored lower. We did not
    investigate whether that came from its prompt format or pooling under
    fastembed, so it is "not evaluated", not "worse".

## By question type

Base pipeline, nomic, 4k, recall_all:

| knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|
| 1.000 | 0.917 | 1.000 | 0.967 | 0.969 | 0.898 |

Multi-session and temporal-reasoning remain the weak spots at every budget. At 1k
they are 0.488 and 0.575.

## What changed to get here

The first full run exposed four bugs, and #224 and #225 fixed them. Before the
fixes, alaya's own pipeline trailed plain dense search over its own index
(ranked recall_any@5 0.929 vs 0.962).

- **Hybrid search never ran.** LanceDB rejected the query text when it was passed
  to `search()` alongside `.vector()` and `.text()`. The error was logged at debug
  level, and every query silently fell back to vector-only search.
- **Corrective retrieval replaced good queries.**
  - Its 0.3 top-score bar sat above real scores, so it fired on every query.
  - It then swapped in a reformulation whenever that scored higher. Scores from
    different queries aren't comparable, so "Which airline ... in March and
    April?" could become "March and April?".
  - It now retries only when the original query finds nothing.
- **The temporal filter could return nothing.** A relative date window ("last
  month") with no hits now falls back to an unfiltered search.
- **Long chunks crashed embedding.** Batches pad to their longest text, so one
  5k-token chunk pushed peak memory past 30 GB and killed CI runners. Batches are
  now bounded by length: 413 s and 33.8 GB before, 25 s and 6.7 GB after, on the
  same input.

The before/after comparison below uses the same 423 questions; the pre-fix run, at
`bc9e61a` (`tests/eval/results/2026-11-26-bc9e61a-prefix.{json,md}`), lost 47
questions to the crashes.

| recall_all | before | after | wins / losses | p |
|---|---|---|---|---|
| base, 1k | 0.700 | 0.714 | 21 / 15 | 0.41 |
| base, 2k | 0.823 | 0.842 | 23 / 15 | 0.26 |
| base, 4k | 0.872 | **0.943** | 35 / 5 | 1e-6 |
| rerank, 4k | 0.853 | **0.950** | 45 / 4 | 8e-10 |

**Disclosure:** these bugs were found by studying this benchmark's failures.

- Hybrid search and corrective retrieval were generic bugs: the code didn't do
  what it said, and most queries run through them.
- The temporal fallback (retry without the date window when it returns nothing)
  probably helps LongMemEval more than typical use. Its sessions are dated years
  before "today", so relative dates miss.

## Negative result: a fixed-threshold chooser

We tested whether a "decision model" could pick exactly the needed sessions out of
the top 20 instead of filling a token budget.

- **Chooser:** the `ms-marco-MiniLM-L-6-v2` cross-encoder.
- **Rule:** keep a hit if its sigmoid score is at least *t*.

| variant | recall_all | recall_any | sessions returned | tokens |
|---|---|---|---|---|
| decide, *t* = 0.02 | 0.532 | 0.734 | 1.1 | 603 |
| decide, *t* = 0.1 | 0.411 | 0.609 | 0.8 | 449 |
| decide, *t* = 0.5 | 0.319 | 0.460 | 0.6 | 334 |

It fails: at every threshold it throws away gold sessions, and on 27% of questions
it keeps nothing relevant. The idea still has headroom:

- On a 48-question subset, every gold session was in the top 20 for 98% of
  questions.
- A perfect chooser would reach recall_all ≈ 0.98 at ~710 tokens.

What failed is this narrow setup: an absolute score cutoff on the
`ms-marco-MiniLM-L-6-v2` cross-encoder. Why it failed is undiagnosed. The same
model improves *ordering* (the rerank row above), so the scores rank well but
don't threshold well here. Next to try:

- relative cutoffs (keep hits within *x* of the top score);
- a cross-encoder tuned for conversations;
- a small instruction-tuned decision model.

## Caveats

- **Retrieval only.** No answer generation and no LLM judge.
- **Single seed and dataset.** One haystack per question, as LongMemEval-S ships
  it. Results on a real personal vault will differ.
- **Model counts.**
  - The full comparison covers three embedders.
  - The 120-question pilot lost shards to the crash fixed in #225: granite has 114
    questions and Qwen3 has 108.
- **Abstention questions are excluded.** They have no gold sessions to retrieve.
- **Latency comes from shared CI runners.** Laptops are usually faster. The
  baseline latencies (~10 ms) exclude alaya's tool overhead (formatting, graph
  expansion, budget packing), so they understate a real deployment.

## Reproduce

```bash
make eval-data                                   # ~280 MB, not committed
make eval EVAL_ARGS="--variants base,bm25,dense" # all 470 questions, local
# or on CI, sharded across 20 runners:
gh workflow run longmemeval.yml -f embedding_model=embeddinggemma-300m -f variants=base,dense
```

Raw results, with per-question rows and ranked session IDs:

- `tests/eval/results/2026-11-28-908a2db-nomic.{json,md}`
- `tests/eval/results/2026-11-28-908a2db-gemma.{json,md}`
- `tests/eval/results/2026-11-28-908a2db-potion.{json,md}`
