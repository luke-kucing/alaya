# LongMemEval-S: retrieval results

**alaya `main` (`9736937` / `v0.6.0`+), 2026-11-29. All 500 questions (470 answerable + 30 abstention) across `embeddinggemma-300m` (now default), `nomic-v1.5`, and `potion-retrieval-32m` (+ cached `lightonai/LateOn` MaxSim, zero-reranker `trim-0.25`, and tri-modal `minicoil`).**

LongMemEval-S gives each question a haystack of ~50 chat sessions (107k tokens on
average) and names the sessions and turns (`has_answer`) that hold the answer. We
load each haystack into a fresh vault, index it, call
`memory_recall(question, budget_tokens=N)`, and score what comes back:

- `recall_all`: every gold session was returned (session-level metric).
- `recall_any`: at least one gold session was returned.
- `evidence_hit`: at least one gold `has_answer` turn actually appears inside the
  recalled chunk text (chunk-level metric — the real measure of whether the
  answer itself reached the LLM).

This is a **retrieval** benchmark. It measures whether the evidence reaches the
model, not whether the model then answers correctly. Don't compare these numbers
with QA accuracy figures published for LongMemEval.

## Headline (`346e16e`, multi-chunk `memory_recall`, zero LLM calls)

| | context per question | `recall_all` | `recall_any` | `evidence_hit` | median ms |
|---|---|---|---|---|---|
| Full context (all sessions) | 106,845 tokens | 1.000 by construction | 1.000 | 1.000 | — |
| **alaya, 4k (`embeddinggemma-300m`, default `lcr-0.7`)** | **3,980 tokens (27× less)** | **0.979** | **0.998** | **0.904** | **105 ms** |
| **alaya, 2k (`embeddinggemma-300m` + `trim-0.25`)** | **1,190 tokens (90× less)** | 0.713 | 0.983 | **0.838** | **99.8 ms** |
| **alaya, 1k (`embeddinggemma-300m` + `trim-0.25`)** | **853 tokens (125× less)** | 0.691 | 0.977 | **0.736** | **99.8 ms** |
| alaya, 2k (`embeddinggemma-300m`, `base`) | 1,992 tokens (54× less) | 0.936 | 0.996 | 0.794 | 105 ms |
| alaya, 1k (`embeddinggemma-300m`, `base`) | 994 tokens (107× less) | 0.840 | 0.987 | 0.660 | 105 ms |
| **alaya, 4k (`embeddinggemma-300m` + `decide-rel-2`)** | **2,406 tokens (44× less)** | 0.940 | 0.996 | **0.917** | 6,852 ms |
| alaya, 4k (`nomic-v1.5`, default RRF) | 3,982 tokens (27× less) | 0.947 | 0.987 | **0.864** | 91 ms |
| alaya, 4k (`nomic-v1.5` + `jina-v1-turbo` rerank) | 3,976 tokens (27× less) | 0.962 | 0.994 | **0.909** | 6,624 ms |
| alaya, 4k (`potion-retrieval-32m`, 1.4 s index!) | 3,981 tokens (27× less) | 0.943 | 0.987 | **0.881** | **37 ms** |
| **alaya, 4k (`potion-retrieval-32m` + cached `LateOn` MaxSim)** | **3,981 tokens (27× less)** | **0.974** | **0.996** | **0.885** | **79.3 ms** |

- **Chunk-level evidence recall jumped +17.9 to +20.4 percentage points** across every embedder after shipping multi-chunk `memory_recall` (up to 3 chunks/note, scale-invariant `rank_penalty=3`, grouped document-order rendering) in #235 — breaking **90.4% `evidence_hit`** on `embeddinggemma-300m` with **no cross-encoder and no LLM calls** (and **91.7%** with `relevance_margin=2.0` / `decide-rel-2` in 40% fewer tokens).
- **Zero-reranker adaptive trimming (`relevance_margin=0.25`) beats `base` at tight budgets using fewer tokens:** on all 470 questions at **99.8 ms**, `trim-0.25` lifts 1k `evidence_hit` **+7.6 pp** (`0.736` vs `0.660`, `+44/-8`, `p = 4.0e-7`) in **853 tokens** (-14%) and 2k `evidence_hit` **+4.4 pp** (`0.838` vs `0.794`, `+37/-16`, `p = 5.5e-3`) in **1,190 tokens** (-40%, **90× compression**).
- **323× faster `LateOn` MaxSim via SQLite `float16` token-matrix caching (#242):** pre-computing passage token matrices in `late_vectors.db` during `upsert_note` drops `lightonai/LateOn` median query latency on 2-vCPU CI runners from **25,600 ms → 79.3 ms** (60-question verified slice @ `9736937`: `recall_all` **0.967** vs `0.917` base, **88× faster** than ONNX cross-encoder `jina-v1-turbo` at `7,056 ms`).
- **Zero 1k session-recall regression:** scale-invariant `rank_penalty=3` guarantees the top 4 distinct notes always lead at small budgets across RRF, linear combination, cosine, and BM25 (`1k recall_all`: `embeddinggemma` `0.840` vs `c1` `0.838`, `nomic` `0.794` vs `0.794`, `potion` `0.809` vs `0.809`).
- **Money:** retrieval runs 100% locally via ONNX (`fastembed`). No API key, no LLM calls, $0 per query.

## Model comparison & multi-chunk lift (`346e16e`, 470 answerable questions)

| embedder | variant | index time | query ms | 1k `ra` / `ev` | 2k `ra` / `ev` | 4k `ra` / `ev` |
|---|---|---|---|---|---|---|
| **`embeddinggemma-300m`** | **`base` (default `lcr-0.7` + c3)** | 183 s | 105 ms | **0.840** / 0.660 | 0.936 / 0.794 | **0.979** / **0.904** |
| `embeddinggemma-300m` | `c1` (v0.5.0 1 chunk/note) | 183 s | 79 ms | 0.838 / 0.653 | 0.951 / 0.689 | 0.985 / 0.700 |
| `embeddinggemma-300m` | `rrf` (50/50 RRF + c3) | 183 s | 85 ms | 0.834 / 0.636 | 0.923 / 0.779 | 0.966 / 0.906 |
| `embeddinggemma-300m` | `rerank` (`jina-v1-turbo`) | 183 s | 6,823 ms | 0.832 / **0.726** | 0.921 / **0.840** | 0.970 / **0.911** |
| `embeddinggemma-300m` | `dense` (cosine only, 1/note) | 183 s | 58 ms | 0.834 / 0.553 | 0.951 / 0.591 | 0.987 / 0.598 |
| `nomic-v1.5` | `base` (RRF + c3) | 195 s | 91 ms | 0.794 / 0.645 | 0.885 / 0.770 | 0.947 / 0.864 |
| `nomic-v1.5` | `c1` (v0.5.0 1 chunk/note) | 195 s | 72 ms | 0.794 / 0.645 | 0.902 / 0.679 | 0.962 / 0.685 |
| `nomic-v1.5` | `rerank` (`jina-v1-turbo`) | 195 s | 6,624 ms | 0.826 / 0.717 | 0.913 / 0.834 | 0.962 / 0.909 |
| `potion-retrieval-32m` | `base` (RRF + c3) | **1.4 s** | **37 ms** | 0.809 / 0.645 | 0.898 / 0.783 | 0.943 / 0.881 |
| `potion-retrieval-32m` | `c1` (v0.5.0 1 chunk/note) | **1.4 s** | **20 ms** | 0.809 / 0.645 | 0.913 / 0.685 | 0.964 / 0.696 |
| **`potion-retrieval-32m`** | **`rerank` (`lightonai/LateOn`, cached)** | **1.4 s** (+132 s cache) | **79.3 ms** | **0.855** / 0.687 | **0.940** / 0.791 | **0.974** / 0.885 |
| `embeddinggemma-300m` | `trim-0.25` (zero-rerank margin) | 191 s | **99.8 ms** | 0.691 / **0.736** (853 tok) | 0.713 / **0.838** (1,190 tok) | 0.717 / 0.845 (1,304 tok) |
| `embeddinggemma-300m` | `+ minicoil` tri-modal *(60q slice)* | 219 s | 146.4 ms | 0.867 / 0.650 | 0.900 / 0.767 (0.833 w/ `trim-0.15`) | 0.950 / 0.883 |
| *(all)* | `bm25` (keyword only) | — | 15 ms | 0.762 / 0.687 | 0.864 / 0.721 | 0.911 / 0.745 |

### Paired sign tests (all 470 answerable questions)

Exact two-sided sign test on per-question disagreements:

| embedder | comparison | budget | metric | wins / losses | p | verdict |
|---|---|---|---|---|---|---|
| `embeddinggemma-300m` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 52/3, **97/1** | 1.5e-12, **6.3e-28** | **multi-chunk +10.5 / +20.4 pp** |
| `embeddinggemma-300m` | `base` vs `c1` | 1k / 4k | `recall_all` | 2/1, 0/3 | 1.00, 0.25 | **no significant session loss** |
| `embeddinggemma-300m` | `base` vs `dense` | 4k | `evidence_hit` | **146 / 2** | **6.2e-41** | **hybrid multi-chunk +30.6 pp** |
| `embeddinggemma-300m` | `rerank` vs `base` | 1k / 2k | `evidence_hit` | 57/26, 40/18 | 8.8e-4, 5.4e-3 | **cross-encoder +6.6 / +4.6 pp** |
| `embeddinggemma-300m` | `trim-0.25` vs `base` | 1k / 2k | `evidence_hit` | **44/8**, **37/16** | **4.0e-7**, **5.5e-3** | **zero-rerank trim +7.6 / +4.4 pp (-14% / -40% tokens)** |
| `nomic-v1.5` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 44/1, **84/0** | 2.6e-12, **1.0e-25** | **multi-chunk +9.1 / +17.9 pp** |
| `nomic-v1.5` | `rerank` vs `base` | 1k / 2k / 4k | `evidence_hit` | 59/25, 46/16, 27/6 | ≤ 3.2e-4 | **cross-encoder +7.2 / +6.4 / +4.5 pp** |
| `potion-retrieval-32m` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 46/0, **88/1** | 2.8e-14, **2.9e-25** | **multi-chunk +9.8 / +18.5 pp** |
| `potion-retrieval-32m` | `LateOn` vs `base` | 1k / 2k / 4k | `recall_all` | 29/7, 26/6, 17/2 | ≤ 7.3e-4 | **LateOn +4.6 / +4.2 / +3.1 pp** |

## By question type (`embeddinggemma-300m` `base`, 4k budget, zero reranker)

| question type | n | `recall_all` (session) | `evidence_hit` (chunk) |
|---|---|---|---|
| knowledge-update | 72 | **1.000** | **0.958** |
| multi-session | 121 | 0.975 | **0.959** |
| single-session-assistant | 56 | **1.000** | **0.929** |
| single-session-preference | 30 | 0.967 | **0.800** |
| single-session-user | 64 | **1.000** | **0.844** |
| temporal-reasoning | 127 | 0.953 | **0.866** |
| **all** | **470** | **0.979** | **0.904** |

Every question type now sits at **80–96% chunk-level `evidence_hit`** without any LLM call. The smallest remaining gap is `single-session-preference` (0.800), where implicit preference queries share little wording with the raw conversation — directly addressed by Phase 4's sleep-time consolidation (`memory_consolidation_queue` / `memory_dream` writing distilled `memory/preferences/` cards).

## Progression across milestones

| Milestone | `nomic-v1.5` 4k `recall_all` / `evidence_hit` | `embeddinggemma-300m` 4k `recall_all` / `evidence_hit` | `potion-retrieval-32m` 4k `recall_all` / `evidence_hit` |
|---|---|---|---|
| `908a2db` (post-#224/#225) | `0.945` / — | `0.966` / — | `0.943` / — |
| `daa336c` (#231, v0.5.0) | `0.962` / `0.685` | `0.987` (`lcr-0.7`) / `0.700` | `0.964` / `0.696` |
| **`346e16e` (#235–#240)** | **`0.947` / `0.864`** (`0.962` / `0.909` w/ rerank) | **`0.979` / `0.904`** (`0.917` w/ `decide-rel-2`) | **`0.943` / `0.881`** (**`0.974` / `0.885`** w/ `LateOn`) |

## Phase 3 (Bi-Temporal Graph PPR) & Phase 4 (Dreaming) Evals

LongMemEval-S sessions have no `[[wikilinks]]`, `relations:`, or consolidated memory cards, so `make eval-graph-dream` benchmarks multi-hop graph reasoning, reveal-safe temporal gating, and sleep-time vault consolidation directly on `embeddinggemma-300m` (`tests/eval/graph_and_dream/run.py`, zero API keys):

### Multi-hop & reveal-safe Graph PPR (`budget_tokens=500`)

| Mode | `evidence_hit` | `spoiler_leak_rate` | Avg Tokens | Median ms |
|---|---|---|---|---|
| `baseline_hybrid` | `0.667` | `0.000` | 502 | 15.9 ms |
| **`graph_ppr` (`graph_expand=True`)** | **`1.000` (+33.3 pp)** | **`0.000`** | **502** | **18.7 ms** |

### Sleep-time Consolidation ("Dreaming") + Adaptive Token Trimming (`budget_tokens=1000`)

| Stage | `evidence_hit` | `stale_leak_rate` | Avg Tokens | Median ms |
|---|---|---|---|---|
| `raw_episodic` | `1.000` | `1.000` | 1,000 | 15.6 ms |
| `post_dream_1k` | `1.000` | **`0.000`** | 971 | 19.0 ms |
| **`post_dream_trimmed` (`relevance_margin=0.25`)** | **`1.000`** | **`0.000`** | **86 (-91.4% tokens)** | **13.7 ms** |

## Caveats

- **Retrieval only.** No answer generation and no LLM judge.
- **Single seed and dataset.** One haystack per question, as LongMemEval-S ships it. Results on a real personal vault will differ (and LongMemEval sessions have no `[[wikilinks]]`, so Phase 3's bi-temporal graph PPR is exercised in unit/vault tests rather than this table).
- **Relative-margin abstention:** `decide-rel-2` trims ~40% of 4k tokens (`3,980 → 2,406`) while raising `evidence_hit` to `0.917`, but relative margins cannot abstain (`abstain_rate = 0.000` on the 30 `*_abs` questions) because the top hit is always `0.0` from itself; true abstention needs a calibrated absolute floor or an LLM verifier.
- **Latency comes from shared CI runners.** Local CPUs/Apple Silicon are typically 2–5× faster. Compact summaries are archived in `tests/eval/results/2026-11-29-346e16e-*.md`.

## Reproduce

```bash
make eval-data
ALAYA_EMBEDDING_MODEL=embeddinggemma-300m make eval EVAL_ARGS="--variants base,c1,rrf,rerank,decide-rel-2,bm25,dense --include-abstention"
```

Or run the `LongMemEval` workflow from the Actions tab (20 parallel shards).
