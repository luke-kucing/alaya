# LongMemEval-S: retrieval results

**alaya `main` after #231 (`daa336c` / `885636e`), 2026-11-29. All 470 answerable questions (+ 30 abstention questions on `nomic-v1.5`).**

LongMemEval-S gives each question a haystack of ~50 chat sessions (107k tokens on
average) and names the sessions and turns (`has_answer`) that hold the answer. We
load each haystack into a fresh vault, index it, call
`memory_recall(question, budget_tokens=N)`, and score what comes back:

- `recall_all`: every gold session was returned (session-level headline metric).
- `recall_any`: at least one gold session was returned.
- `evidence_hit`: at least one gold `has_answer` turn actually appears inside the
  recalled chunk text (chunk-level metric; catches cases where 1-chunk-per-session
  returns the right session file but the wrong chunk within it).

This is a **retrieval** benchmark. It measures whether the evidence reaches the
model, not whether the model then answers correctly. Don't compare these numbers
with the QA accuracy figures published for LongMemEval.

## Headline

| | context per question | recall_all | recall_any | evidence_hit |
|---|---|---|---|---|
| Full context (all sessions) | 106,845 tokens | 1.000 by construction | 1.000 | 1.000 |
| **alaya, 4k budget (`nomic-v1.5`)** | **3,984 tokens (27× less)** | **0.962** | 0.991 | 0.685 |
| alaya, 2k budget (`nomic-v1.5`) | 1,992 tokens (54× less) | 0.904 | 0.981 | 0.679 |
| alaya, 1k budget (`nomic-v1.5`) | 1,000 tokens (107× less) | 0.811 | 0.968 | 0.645 |
| **alaya, 4k (`embeddinggemma-300m`, `ALAYA_HYBRID_WEIGHT=0.7`)** | **3,984 tokens (27× less)** | **0.987** | 0.998 | **0.700** |

- **Tokens:** a 4k recall returns every needed session for **96.2%** of questions
  with the default `nomic-v1.5` embedder (**98.7%** with `embeddinggemma-300m` +
  `ALAYA_HYBRID_WEIGHT=0.7`) at 1/27 of the input tokens.
- **Money:** retrieval runs locally. No API key, no LLM calls, $0 per query.
- **Speed (unconfounded):** median query **92 ms** (p95 166 ms) for `nomic-v1.5`,
  **81 ms** (p95 132 ms) for `embeddinggemma-300m`, and **28 ms** (p95 51 ms) for
  `potion-retrieval-32m` on a 4-vCPU GitHub runner. Every variant now pays its own
  query embedding (cache cleared between variants), and the FTS index is built
  during indexing rather than charged to the first query.

## Compared with standard retrieval (`nomic-v1.5`)

The baselines run over the same index, the same 20-candidate pool and the same
budget packing as alaya. Only the ranking differs.

- `bm25`: keyword only.
- `dense`: cosine vector only.
- `lcr-0.8`: LanceDB `LinearCombinationReranker(weight=0.8)` (80% cosine, 20% BM25).
- `rerank`: ONNX 8K cross-encoder (`jinaai/jina-reranker-v1-turbo-en`, via `fastembed`, no PyTorch).

| variant | 1k recall_all | 2k recall_all | 4k recall_all | 4k evidence_hit | ranked @5 | ranked @10 | median ms |
|---|---|---|---|---|---|---|---|
| **alaya base (RRF)** | 0.811 | 0.904 | 0.962 | 0.685 | 0.883 | 0.951 | 92.0 |
| alaya `lcr-0.8` | 0.794 | 0.889 | 0.960 | 0.651 | 0.868 | 0.943 | 90.8 |
| alaya + `rerank` (ONNX 8K) | 0.826 | 0.921 | **0.970** | 0.685 | 0.909 | **0.964** | 4703.7 |
| alaya `decide-rel-4` | **0.830** | **0.928** | 0.964 | 0.687 | **0.913** | 0.960 | 2293.4 |
| BM25 | 0.766 | 0.866 | 0.915 | **0.745** | 0.857 | 0.911 | 15.8 |
| Dense (`nomic-v1.5`) | 0.787 | 0.874 | 0.943 | 0.589 | 0.860 | 0.926 | 64.9 |

### Which differences are real (`nomic-v1.5`)

Every comparison is paired over the same 470 questions using an exact two-sided
sign test on disagreements.

| comparison | budget | metric | wins / losses | p | verdict |
|---|---|---|---|---|---|
| base vs BM25 | 1k / 2k / 4k | `recall_all` | 34/13, 24/6, 25/3 | ≤ 0.003 | **alaya better (+4.5 / +3.8 / +4.7)** |
| base vs dense | 1k / 2k / 4k | `recall_all` | 18/7, 23/9, 12/3 | ≤ 0.043 | **alaya better (+2.4 / +3.0 / +1.9)** |
| base vs dense | 4k | `evidence_hit` | 60 / 15 | 1.6e-7 | **alaya better (+9.6)** |
| `decide-rel-4` vs base | 2k | `recall_all` | 18 / 7 | 0.043 | **chooser better (+2.4, fewer tokens)** |
| `rerank` vs base | 1k / 2k / 4k | `recall_all` | 20/13, 18/10, 9/5 | ≥ 0.18 | slight lift, not significant |

**What this means:**

- **On `nomic-v1.5`, alaya's default RRF hybrid search beats both BM25 and dense-only at every budget (1k, 2k, and 4k)**, and lifts chunk-level `evidence_hit` over dense-only by +9.6 points.
- **Template `hyde` was measured at `908a2db`** and hurt recall (`3/13`, `p = 0.02`, −2.2 points at 4k); don't enable it.

## Model choice & weighted fusion

Set the embedder with `ALAYA_EMBEDDING_MODEL=<key>` and optional linear-combination
vector weight with `ALAYA_HYBRID_WEIGHT=<0..1>`. Indexing figures are on a 4-vCPU
runner for one ~107k-token haystack (332 chunks).

| embedder | variant | index time | query ms | 1k | 2k | 4k `recall_all` | 4k `evidence_hit` |
|---|---|---|---|---|---|---|---|
| `nomic-v1.5` (default) | `base` (RRF) | 219 s | 92 ms | 0.811 | 0.904 | 0.962 | 0.685 |
| `embeddinggemma-300m` | `base` (RRF) | 178 s | 81 ms | 0.843 | 0.938 | 0.972 | 0.691 |
| **`embeddinggemma-300m`** | **`lcr-0.7`** | 178 s | 81 ms | **0.851** | 0.953 | **0.987** | **0.700** |
| `embeddinggemma-300m` | `lcr-0.8` | 178 s | 79 ms | 0.853 | **0.955** | **0.987** | 0.677 |
| `embeddinggemma-300m` | `dense` | 178 s | 54 ms | 0.855 | 0.955 | **0.987** | 0.598 |
| `potion-retrieval-32m` | `base` (RRF) | **1.1 s** | **28 ms** | 0.817 | 0.913 | 0.964 | 0.696 |
| `potion-retrieval-32m` | `dense` | **1.1 s** | **10 ms** | 0.749 | 0.883 | 0.951 | 0.626 |

- **Weighted fusion (`ALAYA_HYBRID_WEIGHT=0.7`) solves the EmbeddingGemma fusion gap.**
  - Under 50/50 RRF (`base`), `embeddinggemma-300m` trailed plain dense at 4k (`0.972` vs `0.987`, `2/9`, `p = 0.065`).
  - With `lcr-0.7` (or `lcr-0.8`), hybrid fusion **ties dense's 0.987 session recall** (`1/1`, `p = 1.0`) while lifting chunk-level **`evidence_hit` from `0.598` to `0.700`** (**+10.2 points**, paired `61/13`, `p = 1.4e-8`). Dense-only finds the right session file, but BM25 lexical matching pinpoints the actual chunk holding the answer turn.
- **EmbeddingGemma beats nomic at 1k and 2k** (`base`: `22/7`, `p = 0.008` at 1k; `17/1`, `p = 1.5e-4` at 2k; `8/3`, `p = 0.23` at 4k) and indexes faster.
- **Potion (`potion-retrieval-32m`) matches nomic** across every budget (`0.817 / 0.913 / 0.964` vs `0.811 / 0.904 / 0.962`, `p ≥ 0.48`), indexes **200× faster** (1.1 s vs 219 s), and answers queries in **28 ms**. Like nomic, it relies on RRF hybrid fusion (`base` beats `dense` by +6.8 points at 1k, `41/9`, `p = 5.6e-6`, and +7.0 points on `evidence_hit` at 4k, `43/10`, `p = 5.6e-6`).

## Relative-margin chooser & abstention

At `908a2db`, absolute sigmoid thresholds on `ms-marco-MiniLM-L-6-v2` (`decide-0.5 / 0.1 / 0.02`) failed (`recall_all` 0.319–0.532). Replacing the 512-token PyTorch cross-encoder with an 8K ONNX cross-encoder (`jinaai/jina-reranker-v1-turbo-en`) and using a **relative logit margin** (keep hits within *m* logits of the top hit) changes the picture:

| variant (`nomic-v1.5`) | 2k `recall_all` | 2k tokens | 4k `recall_all` | 4k tokens | 30 `_abs` questions (`abstain_rate` / tokens @4k) |
|---|---|---|---|---|---|
| `base` (budget-filled) | 0.904 | 1,992 | 0.962 | 3,984 | 0.000 / 3,979 |
| `decide-rel-2` | 0.885 | **1,220** | 0.915 | **1,633** | 0.000 / 2,544 |
| **`decide-rel-4`** | **0.928** | **1,839** | **0.964** | **3,370** | 0.000 / 3,861 |

- **`decide-rel-4` beats `base` at 2k** (`0.928` vs `0.904`, `18/7`, `p = 0.043`) while using less context, and trims ~15% of tokens at 4k without losing recall.
- **Relative margins cannot abstain**: by construction, the top hit is always within `0.0` of itself, so `abstain_rate` on the 30 `*_abs` questions is `0.000` (it never returns 0 sessions). True abstention requires combining a relative margin with a calibrated floor or an LLM verifier.

## By question type & the chunk-selection gap

`nomic-v1.5` `base`, 4k budget:

| question type | n | `recall_all` (session) | `evidence_hit` (chunk) |
|---|---|---|---|
| knowledge-update | 72 | 0.986 | 0.792 |
| multi-session | 121 | 0.959 | 0.736 |
| single-session-assistant | 56 | 1.000 | 0.732 |
| single-session-preference | 30 | 0.967 | 0.467 |
| single-session-user | 64 | 1.000 | 0.484 |
| temporal-reasoning | 127 | 0.913 | 0.709 |

The biggest remaining gap is **not session recall** (already 96–99%), it is **chunk recall (`evidence_hit`)**: `memory_recall` currently deduplicates to **1 chunk per note**, and LongMemEval sessions average 6–7 chunks. On `single-session-user` and `single-session-preference`, `memory_recall` finds the right session ~97–100% of the time but surfaces the specific `has_answer` chunk less than half the time. Allowing top-*k* chunks per note (or ±1 adjacent chunk expansion) is the highest-leverage next improvement.

## Progression across fixes

Three milestones on LongMemEval-S (`nomic-v1.5`, `recall_all`):

1. **`bc9e61a` (pre-#224/#225, 423 questions):** native hybrid search silently fell back to vector-only, corrective RAG swapped in cross-query reformulations, temporal filter dropped hits, and oversized chunks OOM'd runners.
2. **`908a2db` (post-#224/#225, 470 questions):** fixed hybrid search call, corrective retry, temporal fallback, and length-bounded embedding batches.
3. **`daa336c` (#231, 470 questions):**
   - Fixed `_dedup_by_path` / `_dedup_by_path_vector` rounding scores to 3 decimals before comparing/sorting (which let worse RRF chunks overwrite rank-1 chunks and collapsed ranks 1–4 into `0.016` ties).
   - Fixed `keyword_search` reading `_relevance_score` instead of LanceDB's `_score` (which returned `0.000` for every BM25 hit).
   - Fixed `_vector_search` to use `.metric("cosine")` instead of LanceDB's default squared L2.
   - Tightened default chunk size from 512 to 384 estimated tokens (splitting oversized prose paragraphs), added `Date:` and working `Section:` prefixes to chunks, and formatted `title:` for EmbeddingGemma.
   - Switched default cross-encoder to 8K ONNX (`jinaai/jina-reranker-v1-turbo-en`) and sorted by raw logit before sigmoid/rounding.
   - Fixed benchmark timing (FTS built during indexing, query cache cleared between variants, models warmed before timing).

| `recall_all` (paired on all 470 questions) | `908a2db` | `#231` (`daa336c`) | delta | wins / losses | p |
|---|---|---|---|---|---|
| `nomic` `base`, 1k | 0.713 | **0.811** | **+9.8** | 46 / 0 | 2.8e-14 |
| `nomic` `base`, 2k | 0.843 | **0.904** | **+6.2** | 30 / 1 | 3.0e-8 |
| `nomic` `base`, 4k | 0.945 | **0.962** | **+1.7** | 10 / 2 | 0.039 |
| `nomic` `rerank`, 1k / 2k / 4k | 0.745 / 0.857 / 0.951 | **0.826 / 0.921 / 0.970** | **+8.1 / +6.4 / +1.9** | 46/8, 34/4, 13/4 | ≤ 0.049 |
| `embeddinggemma` `base`, 1k / 2k / 4k | 0.762 / 0.885 / 0.966 | **0.843 / 0.938 / 0.972** | **+8.1 / +5.3 / +0.6** | 41/3, 25/0, 3/0 | ≤ 6e-8 (1k/2k) |
| `potion` `base`, 1k / 2k / 4k | 0.717 / 0.862 / 0.943 | **0.817 / 0.913 / 0.964** | **+10.0 / +5.1 / +2.1** | 57/10, 27/3, 12/2 | ≤ 0.013 |

*(Much of the 1k/2k gain comes from smaller chunks fitting ~3.1 / 5.7 sessions instead of 2.3 / 4.4 into the same token budget, plus fixed RRF deduplication and date prefixes; budget-independent `recall_all@5` and `recall_all@10` also improved across all three embedders.)*

## Caveats

- **Retrieval only.** No answer generation and no LLM judge.
- **Single seed and dataset.** One haystack per question, as LongMemEval-S ships it. Results on a real personal vault will differ.
- **Bugs were diagnosed from this benchmark.** The `#224`, `#225`, and `#231` fixes are generic correctness fixes (RRF precision, FTS `_score`, cosine metric, chunk bounds), not dataset-specific tuning, though chunk size (384) and the temporal fallback interact with LongMemEval's session length and 2023 dates.
- **Latency comes from shared CI runners.** Local CPUs/Apple Silicon are typically faster. `query_ms` times retrieval (`get_memory_context` / `baseline_context`), excluding Markdown formatting and budget packing.

## Reproduce

```bash
make eval-data                                              # ~280 MB, not committed
make eval EVAL_ARGS="--variants base,lcr-0.8,bm25,dense"    # all 470 questions, local
# or on CI, sharded across 20 runners:
gh workflow run longmemeval.yml -f embedding_model=embeddinggemma-300m -f variants=base,lcr-0.7,lcr-0.8,lcr-0.9,dense
```

Compact summaries committed in git (full per-question `.json` artifacts live on the linked GitHub Actions runs):

- `tests/eval/results/2026-11-29-daa336c-nomic.md` ([run 46202299642](https://github.com/luke-kucing/alaya/actions/runs/46202299642))
- `tests/eval/results/2026-11-29-daa336c-gemma.md` ([run 46202316272](https://github.com/luke-kucing/alaya/actions/runs/46202316272))
- `tests/eval/results/2026-11-29-daa336c-potion.md` ([run 46202326616](https://github.com/luke-kucing/alaya/actions/runs/46202326616))
