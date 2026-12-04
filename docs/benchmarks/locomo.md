# LoCoMo: Retrieval & Token-Efficiency Results

**alaya `main` (`9736937`), 2026-11-29; retrieval numbers reproduced on CI at `44a13b2`, 2026-12-04. All 10 Snap Research LoCoMo conversations (1,540 answerable QA pairs across single-hop, multi-hop, temporal, and open-domain; avg 27.2 sessions / 21,836 tokens per conversation).**

LoCoMo was added **after** defaults (`embeddinggemma-300m`, `default_hybrid_weight=0.7`, `max_chunks_per_note=3`, `rank_penalty=3`, `trim-0.25`) were tuned on LongMemEval, making it our **untouched holdout set**. As expected on a holdout set with shorter sessions (~800 tokens/session vs ~2,100 in LongMemEval), gains remain positive but are smaller than on LongMemEval.

For each conversation, its sessions are indexed once into a local vault and every question is scored with `memory_recall(question, budget_tokens=N)` — **100% local ONNX, zero LLM calls, $0 per query**. The end-to-end J-score (`--answer`, with an LLM reader and judge) is covered in [accuracy.md](accuracy.md). The retrieval metrics are:

- `session_recall_all`: every gold session referenced by `evidence` was returned.
- `evidence_hit_any`: at least one gold `dia_id` utterance appears inside the recalled chunk text (matched on the first 80 whitespace-normalized characters).
- `evidence_hit_all`: every gold `dia_id` utterance appears inside the recalled chunk text.
- `compression`: mean full conversation tokens (21,836) divided by average recalled context tokens.

## Headline (`embeddinggemma-300m` default & `potion-retrieval-32m`)

The `embeddinggemma-300m` retrieval numbers below were reproduced on CI at `44a13b2` (single job, default variants): every `session_recall_all`, `evidence_hit_any`, `evidence_hit_all` and token cell matches the `9736937` run exactly. Latency differs because the CI runner is slower than the earlier machine: `base` median 89.5 ms (p95 117.6 ms), `trim-0.25` 89.1 ms, dense 56.7 ms, BM25 10.1 ms on CI. The median ms column below is from the earlier run, not CI. This is a machine difference, not a regression.

| Configuration | Avg Tokens | Compression | `session_recall_all` | `evidence_hit_any` | `evidence_hit_all` | Median ms (earlier run) |
|---|---:|---:|---:|---:|---:|---:|
| Full conversation history | 21,836 | 1.0× | 1.000 | 1.000 | 1.000 | — |
| **alaya `base`, 4k (`embeddinggemma-300m`)** | **3,969** | **5.6×** | **0.913** | **0.956** | **0.864** | **17.9 ms** |
| alaya `trim-0.25`, 4k (`relevance_margin=0.25`) | **1,341** | **16.6×** | 0.808 | **0.912** | 0.765 | **17.8 ms** |
| alaya `trim-0.25`, 2k (`relevance_margin=0.25`) | **1,106** | **20.1×** | 0.786 | 0.890 | 0.738 | **17.8 ms** |
| alaya `trim-0.25`, 1k (`relevance_margin=0.25`) | **776** | **28.7×** | 0.753 | 0.823 | 0.677 | **17.8 ms** |
| alaya `base`, 2k (`embeddinggemma-300m`) | 1,979 | 11.3× | 0.842 | 0.897 | 0.766 | 17.9 ms |
| alaya `base`, 1k (`embeddinggemma-300m`) | 988 | 22.5× | 0.776 | 0.808 | 0.662 | 17.9 ms |
| alaya `base`, 4k (`potion-retrieval-32m`, **2.0 s** index all 10) | 3,967 | 5.6× | 0.869 | 0.915 | 0.784 | **9.7 ms** |
| Standard RAG: dense-only, 4k (`embeddinggemma-300m`) | 3,968 | 5.6× | 0.894 | 0.881 | 0.758 | 12.6 ms |
| Standard RAG: BM25-only, 4k | 3,956 | 5.6× | 0.884 | 0.877 | 0.751 | 3.1 ms |
| Single-chunk `c1`, 4k (`embeddinggemma-300m`) | 3,968 | 5.6× | 0.915 | 0.908 | 0.791 | 17.1 ms |

### Key Takeaways (and Tradeoffs)

- **Multi-chunk hybrid beats every 4k baseline on the untouched holdout:** default `base` (`embeddinggemma-300m` `lcr-0.7` + 3 chunks/note) hits **95.6% `evidence_hit_any` / 86.4% `evidence_hit_all` / 91.3% `session_recall_all`** in **17.9 ms**, beating 4k BM25 (+7.9 / +11.3 pp), 4k dense-only (+7.5 / +10.6 pp), and single-chunk `c1` (+4.8 / +7.3 pp).
- **Adaptive trimming (`relevance_margin=0.25`) compresses heavily on single-hop, with a clear multi-hop tradeoff:**
  - At 4k budget, `trim-0.25` cuts context by **66%** (`3,969 → 1,341` tokens, 16.6× compression) while keeping **91.2% `evidence_hit_any`** (still ahead of 4k BM25 `0.877` and dense `0.881` on `evidence_hit_any`, and `0.957` `evidence_hit_all` on single-hop in 1,153 tokens).
  - **Tradeoff:** trimming stops early once scores drop, so overall `session_recall_all` drops (`0.913 → 0.808`, below 4k dense `0.894`) and multi-hop `evidence_hit_all` drops from **`0.543 → 0.259`**. Leave `relevance_margin=None` when multi-hop completeness is needed; use `relevance_margin=0.25` for single-fact / tight-budget queries (at 1k it reaches `0.823` vs `0.808` `base` in 21.5% fewer tokens).
- **Sub-10 ms static option (`potion-retrieval-32m`):** indexes all 10 conversations (218k tokens) in **2.02 seconds total** and reaches **91.5% `evidence_hit_any`** in **9.7 ms**.

## By Category (`embeddinggemma-300m`, 1,540 answerable QA pairs)

| Category | n | `base` 4k (`ev_any` / `ev_all` / `sess_all`) | `trim-0.25` 4k (`ev_any` / `ev_all`, tokens) | `trim-0.25` 1k (`ev_any` / `ev_all`, tokens) |
|---|---:|---|---|---|
| `single-hop` | 841 | **0.981 / 0.981 / 0.998** (3,969 tok) | **0.960 / 0.957** (1,153 tok, 19.5×) | **0.875 / 0.870** (732 tok, 30.7×) |
| `temporal` | 321 | **0.956 / 0.935 / 0.969** (3,968 tok) | 0.879 / 0.819 (1,235 tok, 17.6×) | 0.826 / 0.760 (773 tok, 28.2×) |
| `multi-hop` | 282 | **0.950 / 0.543 / 0.688** (3,969 tok) | 0.904 / 0.259 (1,874 tok, 11.9×) | 0.777 / 0.142 (887 tok, 25.1×) |
| `open-domain` | 96 | **0.760 / 0.552 / 0.646** (3,969 tok) | 0.635 / 0.385 (1,767 tok, 12.7×) | 0.500 / 0.281 (848 tok, 26.5×) |
| **all** | **1,540** | **0.956 / 0.864 / 0.913** (3,969 tok) | 0.912 / 0.765 (1,341 tok, 16.6×) | 0.823 / 0.677 (776 tok, 28.7×) |

## Caveats

- **Retrieval only.** No answer generation and no LLM judge; adversarial (category 5) questions are excluded from the answerable averages above and scored separately for abstention (below).
- **Paired significance tests** have not yet been computed on LoCoMo per-question diffs (unlike LongMemEval).
- **80-char prefix match:** `evidence_hit_*` checks the first 80 whitespace-normalized characters of each gold turn inside recalled chunks.

## Abstention (category 5, out of sample)

The harness now includes the 446 adversarial (category 5) questions by default (`--no-include-adversarial` skips them). They are scored as unanswerable: `abstain_rate` is the share where `memory_recall` returns nothing, reported per variant and budget next to `false_abstain_rate` (share of answerable categories 1–4 that return nothing), in the markdown table and the `.json` summary written beside it. They stay out of the answerable `all` row.

The `floor-<p>` variants (`memory_recall(min_score=p)`) reuse the floors **calibrated on LongMemEval only** (see [longmemeval.md](longmemeval.md#abstention-floor-min_score)). They were frozen before any LoCoMo run and must not be tuned here: LoCoMo is the holdout. Expect low `abstain_rate`: every category 5 question has an `evidence` turn, because it asks about something that was said, but attributes it to the wrong speaker ("What did Caroline realize after her charity race?" when Melanie ran it). A relevance floor sees a highly relevant turn and keeps it; catching a wrong premise needs an answer-level check. Floor variants rerank every question, so they are not in the workflow's default `variants`; add them by hand:

```bash
make eval-locomo EVAL_ARGS="--variants base,rerank,floor-0.1,floor-0.2,floor-0.4"
```

**Results (CI, `25e1aeb`, sharded run, `embeddinggemma-300m`, `jina-reranker-v1-turbo-en`).** 446 adversarial questions and 1,540 answerable questions from categories 1-4. The floors were not tuned on these numbers. Rates are identical at every budget, so one row per floor. Evidence and token columns are for the 1,540 answerable questions at 2k.

| variant | abstain_rate (n=446) | false_abstain_rate (n=1,540) | `evidence_hit_any`, 2k | `evidence_hit_all`, 2k | tokens, 2k |
|---|---|---|---|---|---|
| `base` (no floor) | 0.000 | 0.000 | 0.897 | 0.767 | 1,979 |
| `rerank` (no floor) | 0.000 | 0.000 | 0.869 | 0.736 | 1,977 |
| `floor-0.1` | 0.000 | 0.001 | 0.868 | 0.734 | 1,942 |
| `floor-0.2` | 0.018 | 0.014 | 0.854 | 0.716 | 1,734 |
| `floor-0.4` | 0.177 | 0.147 | 0.725 | 0.616 | 994 |

At budget 2000, `floor-0.2` abstains on 1.8% of adversarial questions and wrongly abstains on 1.4% of answerable ones. `floor-0.4` abstains on 17.7% and wrongly abstains on 14.7%. In counts, `floor-0.2` empties about 8 adversarial and 22 answerable questions, and `floor-0.4` about 79 and 226. The floors lose more answerable questions than adversarial ones. This matches the expectation above, since a floor cannot see the wrong speaker. Latency for the floor variants is the reranker's (about 6.8 s median per query on the CI runner).

## Reproduce

```bash
make eval-locomo-data
make eval-locomo
```

Or run the `LoCoMo` workflow from the GitHub Actions tab: it shards by conversation (`shards`, default 10, max 10) and merges the results. Locally, `--shard I/N` runs one shard and `--merge shard*.json` combines them; the floor variants rerank each question once and share that ranked list. Archived summaries live in `tests/eval/results/2026-11-29-9736937-locomo-*.md`, `tests/eval/results/2026-12-04-44a13b2-locomo-embeddinggemma-300m.md` (default variants, single job) and `tests/eval/results/2026-12-04-25e1aeb-locomo-floors.md` (sharded: `base`, `rerank`, `floor-*`).
