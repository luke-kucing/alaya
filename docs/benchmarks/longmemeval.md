# LongMemEval-S: retrieval results

**alaya `main` (`9736937` / `v0.6.1`+), 2026-11-29; reproduced on CI at `c337af7` (includes the #331 abstention floors), 2026-12-04. All 500 questions (470 answerable + 30 abstention) across `embeddinggemma-300m` (default), `nomic-v1.5`, and `potion-retrieval-32m`, plus controlled 60-question slice checks for cached `lightonai/LateOn` and tri-modal `minicoil`.**

LongMemEval-S gives each question a haystack of ~50 chat sessions (107k tokens on
average) and names the sessions and turns (`has_answer`) that hold the answer. We
load each haystack into a fresh vault, index it, call
`memory_recall(question, budget_tokens=N)`, and score what comes back:

- `recall_all`: every gold session was returned (session-level metric).
- `recall_any`: at least one gold session was returned.
- `evidence_hit`: at least one gold `has_answer` turn appears inside the recalled
  chunk text (checked via the first 80 whitespace-normalized characters of the
  turn — see Caveats).

This is a **retrieval** benchmark. It measures whether the evidence reaches the
model, not whether the model then answers correctly. Don't compare these numbers
with QA accuracy figures published for LongMemEval. End-to-end QA accuracy
(`--answer`) is covered in [accuracy.md](accuracy.md).

## Headline (all 470 answerable questions, zero LLM calls)

| | context per question | `recall_all` | `recall_any` | `evidence_hit` | median ms (CI) |
|---|---|---|---|---|---|
| Full context (all sessions) | 106,845 tokens | 1.000 by construction | 1.000 | 1.000 | — |
| **alaya, 4k (`embeddinggemma-300m`, default `lcr-0.7`)** | **3,980 tokens (27× less)** | **0.979** | **0.998** | **0.904** | **103.7 ms** |
| alaya, 2k (`embeddinggemma-300m`, `base`) | 1,992 tokens (54× less) | 0.936 | 0.996 | 0.794 | 103.7 ms |
| alaya, 1k (`embeddinggemma-300m`, `base`) | 994 tokens (107× less) | 0.840 | 0.987 | 0.660 | 103.7 ms |
| alaya, 2k (`embeddinggemma-300m` + `trim-0.25`) | **1,191 tokens (90× less)** | 0.713 | 0.983 | **0.838** | **98.2 ms** |
| alaya, 1k (`embeddinggemma-300m` + `trim-0.25`) | **854 tokens (125× less)** | 0.691 | 0.977 | **0.736** | **98.2 ms** |
| alaya, 4k (`embeddinggemma-300m` + `decide-rel-2`) | **2,406 tokens (44× less)** | 0.940 | 0.996 | **0.917** | 6,953 ms |
| alaya, 4k (`nomic-v1.5`, default RRF) | 3,982 tokens (27× less) | 0.947 | 0.987 | 0.864 | 86.8 ms |
| alaya, 4k (`nomic-v1.5` + `jina-v1-turbo` rerank) | 3,976 tokens (27× less) | 0.962 | 0.994 | 0.909 | 6,801 ms |
| alaya, 4k (`potion-retrieval-32m`, 1.6 s index) | 3,981 tokens (27× less) | 0.943 | 0.987 | 0.881 | **31.9 ms** |
| alaya, 4k (`potion-retrieval-32m` + `LateOn`, uncached `346e16e`) | 3,981 tokens (27× less) | 0.974 | 0.996 | 0.885 | 25.6 s |

- **Chunk-level evidence recall jumped +17.9 to +20.4 pp on LongMemEval** after shipping multi-chunk `memory_recall` (3 chunks/note, `rank_penalty=3`, grouped document-order rendering) in #235 — reaching **90.4% `evidence_hit`** on `embeddinggemma-300m` with zero cross-encoder and zero LLM calls (**91.7%** with `relevance_margin=2.0` / `decide-rel-2` in 40% fewer tokens). Because these defaults were tuned on LongMemEval, see the untouched holdout in [locomo.md](locomo.md) where the out-of-sample multi-chunk lift is smaller but still substantial (**+4.8 pp `ev_any` / +7.3 pp `ev_all`**).
- **`trim-0.25` (`relevance_margin=0.25`) trades multi-session completeness for tight-budget evidence density & token savings:** at 98.2 ms with no reranker, it lifts 1k `evidence_hit` **+7.6 pp** (`0.736` vs `0.660`, `p = 4.0e-7`) in **854 tokens** (-14%) and 2k `evidence_hit` **+4.4 pp** (`0.838` vs `0.794`, `p = 5.5e-3`) in **1,191 tokens** (-40%). **Tradeoff:** because it stops after ~1.8 high-scoring sessions, 4k `recall_all` drops from `0.979 → 0.717` (`evidence_hit` `0.904 → 0.845` in 1,305 tokens). Use `relevance_margin=0.25` for single-fact / tight-budget queries, and leave `relevance_margin=None` when multi-session completeness matters.
- **Session-recall tradeoff at 2k:** `rank_penalty=3` avoids 1k (`0.840` vs `0.838`, `p = 1.00`) and 4k (`0.979` vs `0.985`, `p = 0.25`) `recall_all` loss, while trading a small 2k session-recall dip (`0.936` vs `0.951`, `+1/-8`, `p = 3.9e-2`) for `+10.5 pp` chunk-level `evidence_hit` (`0.794` vs `0.689`, `p = 1.5e-12`).
- **Money:** retrieval runs 100% locally via ONNX (`fastembed`). No API key, no LLM calls, $0 per query.

## Model comparison & multi-chunk lift (all 470 answerable questions)

| embedder | variant | index time (CI) | query ms (CI) | 1k `ra` / `ev` | 2k `ra` / `ev` | 4k `ra` / `ev` |
|---|---|---|---|---|---|---|
| **`embeddinggemma-300m`** | **`base` (default `lcr-0.7` + c3)** | 184 s | 103.7 ms | **0.840** / 0.660 | 0.936 / 0.794 | **0.979** / **0.904** |
| `embeddinggemma-300m` | `c1` (v0.5.0 1 chunk/note) | 184 s | 81.7 ms | 0.838 / 0.653 | 0.951 / 0.689 | 0.985 / 0.700 |
| `embeddinggemma-300m` | `rrf` (50/50 RRF + c3) | 184 s | 87.8 ms | 0.834 / 0.636 | 0.923 / 0.779 | 0.966 / 0.906 |
| `embeddinggemma-300m` | `trim-0.25` (zero-rerank margin) | 184 s | **98.2 ms** | 0.691 / **0.736** (853 tok) | 0.713 / **0.838** (1,191 tok) | 0.717 / 0.845 (1,305 tok) |
| `embeddinggemma-300m` | `rerank` (`jina-v1-turbo`) | 184 s | 6,895 ms | 0.832 / 0.726 | 0.921 / 0.840 | 0.970 / **0.911** |
| `embeddinggemma-300m` | `dense` (cosine only, 1/note) | 184 s | 59.9 ms | 0.834 / 0.553 | 0.951 / 0.591 | 0.987 / 0.598 |
| `nomic-v1.5` | `base` (RRF + c3) | 197 s | 86.8 ms | 0.794 / 0.645 | 0.885 / 0.770 | 0.947 / 0.864 |
| `nomic-v1.5` | `c1` (v0.5.0 1 chunk/note) | 197 s | 69.8 ms | 0.794 / 0.645 | 0.902 / 0.679 | 0.962 / 0.685 |
| `nomic-v1.5` | `rerank` (`jina-v1-turbo`) | 197 s | 6,801 ms | 0.826 / 0.717 | 0.913 / 0.834 | 0.962 / 0.909 |
| `potion-retrieval-32m` | `base` (RRF + c3) | **1.6 s** | **31.9 ms** | 0.809 / 0.645 | 0.898 / 0.783 | 0.943 / 0.881 |
| `potion-retrieval-32m` | `c1` (v0.5.0 1 chunk/note) | **1.6 s** | **18.2 ms** | 0.809 / 0.645 | 0.913 / 0.685 | 0.964 / 0.696 |
| `potion-retrieval-32m` | `rerank` (`LateOn`, uncached `346e16e`) | **1.4 s** | 25.6 s | **0.855** / 0.687 | **0.940** / 0.791 | **0.974** / 0.885 |
| *(all)* | `bm25` (keyword only) | — | 15.4 ms | 0.762 / 0.687 | 0.864 / 0.721 | 0.911 / 0.745 |

All accuracy numbers in these tables reproduce the 2026-11-29 runs exactly (every `recall_*` and `evidence_hit` cell checked for the three embedders, 1k/2k/4k), apart from the `trim-0.25` token counts, which differ by 1. The only changes are the latency and index-time columns, which now come from the CI run: AMD EPYC 9V74, 4 cores, 16 GB RAM, Linux. Latency is machine-dependent, so compare only numbers from the same machine. The `LateOn` row and the 60-question slices below are from earlier runs and keep their original latency.

### 60-question slice comparisons (`per_type=10, seed=0`, commit `9736937`)

These two experiments were run on the same 60-question slice (`10` per question type) and are kept separate from the 470-question table above alongside exact same-slice baselines:

| embedder & setup (same 60 questions) | index time | query ms | 1k `ra` / `ev` | 2k `ra` / `ev` | 4k `ra` / `ev` |
|---|---|---|---|---|---|
| `potion-retrieval-32m` `base` (60q baseline) | 1.4 s | 37.0 ms | 0.833 / 0.683 | 0.883 / 0.733 | 0.917 / 0.850 |
| `potion-retrieval-32m` + cached `LateOn` (`LateVectorCache`) | 134.0 s | **79.3 ms** | **0.900** / 0.633 | **0.950** / 0.700 | **0.967** / 0.833 |
| `embeddinggemma-300m` `base` (`lcr-0.7`, 60q baseline) | 190.7 s | 107.8 ms | **0.917** / 0.650 | **0.967** / **0.833** | **0.983** / **0.917** |
| `embeddinggemma-300m` + `minicoil` tri-modal (RRF) | 218.5 s | 146.4 ms | 0.867 / 0.650 | 0.900 / 0.767 | 0.950 / 0.883 |

- **Cached `LateOn` (`LateVectorCache`, `float16` SQLite):** drops median query latency **323×** vs uncached `LateOn` (`25,600 ms → 79.3 ms` on 2-vCPU CI runners, **88× faster** than ONNX `jina-v1-turbo`), while lifting `recall_all` +5.0 to +6.7 pp on this 60-question slice. Note that `evidence_hit` on the 60q cached slice was slightly lower than `potion` `base` (`0.833` vs `0.850` at 4k; `0.633` vs `0.683` at 1k), and full 470-question cached accuracy has not yet been re-measured to verify `float16` quantization drift at scale.
- **Tri-modal `minicoil`:** on the exact same 60 questions, adding `minicoil` via `fuse_rrf` underperformed dual-modal `embeddinggemma-300m` (`lcr-0.7`) across all budgets because `fuse_rrf` reverts Gemma from weighted `0.7` fusion to equal-weight RRF. Dual-modal `embeddinggemma-300m` remains the default.

### Paired sign tests (all 470 answerable questions)

Exact two-sided sign test on per-question disagreements:

| embedder | comparison | budget | metric | wins / losses | p | verdict |
|---|---|---|---|---|---|---|
| `embeddinggemma-300m` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 52/3, **97/1** | 1.5e-12, **6.3e-28** | **multi-chunk +10.5 / +20.4 pp** |
| `embeddinggemma-300m` | `base` vs `c1` | 1k / 2k / 4k | `recall_all` | 2/1, **1/8**, 0/3 | 1.00, **3.9e-2**, 0.25 | neutral at 1k/4k; **-1.5 pp dip at 2k** |
| `embeddinggemma-300m` | `base` vs `dense` | 4k | `evidence_hit` | **146 / 2** | **6.2e-41** | **hybrid multi-chunk +30.6 pp** |
| `embeddinggemma-300m` | `rerank` vs `base` | 1k / 2k | `evidence_hit` | 57/26, 40/18 | 8.8e-4, 5.4e-3 | **cross-encoder +6.6 / +4.6 pp** |
| `embeddinggemma-300m` | `trim-0.25` vs `base` | 1k / 2k / 4k | `evidence_hit` | **44/8**, **37/16**, 5/33 | **4.0e-7**, **5.5e-3**, 4.3e-6 | **+7.6 / +4.4 pp at 1k–2k; -5.9 pp at 4k (-67% tokens)** |
| `nomic-v1.5` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 44/1, **84/0** | 2.6e-12, **1.0e-25** | **multi-chunk +9.1 / +17.9 pp** |
| `nomic-v1.5` | `rerank` vs `base` | 1k / 2k / 4k | `evidence_hit` | 59/25, 46/16, 27/6 | ≤ 3.2e-4 | **cross-encoder +7.2 / +6.4 / +4.5 pp** |
| `potion-retrieval-32m` | `base` vs `c1` | 2k / 4k | `evidence_hit` | 46/0, **88/1** | 2.8e-14, **2.9e-25** | **multi-chunk +9.8 / +18.5 pp** |
| `potion-retrieval-32m` | `LateOn` (uncached) vs `base` | 1k / 2k / 4k | `recall_all` | 29/7, 26/6, 17/2 | ≤ 7.3e-4 | **LateOn +4.6 / +4.2 / +3.1 pp** |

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

## Progression across milestones

| Milestone | `nomic-v1.5` 4k `recall_all` / `evidence_hit` | `embeddinggemma-300m` 4k `recall_all` / `evidence_hit` | `potion-retrieval-32m` 4k `recall_all` / `evidence_hit` |
|---|---|---|---|
| `908a2db` (post-#224/#225) | `0.945` / — | `0.966` / — | `0.943` / — |
| `daa336c` (#231, v0.5.0) | `0.962` / `0.685` | `0.987` (`lcr-0.7`) / `0.700` | `0.964` / `0.696` |
| `346e16e` / `9736937` (v0.6.x) | `0.947` / `0.864` (`0.962` / `0.909` w/ rerank) | `0.979` / `0.904` (`0.917` w/ `decide-rel-2`) | `0.943` / `0.881` (`0.974` / `0.885` w/ uncached `LateOn`) |

## Controlled Smoke / Regression Evals: Graph PPR & Dreaming (`make eval-graph-dream`)

LongMemEval-S sessions have no `[[wikilinks]]`, `relations:`, or consolidated memory cards. `tests/eval/graph_and_dream/run.py` is a **small controlled smoke/regression eval (6 handwritten queries per suite, not a large-scale benchmark)** exercising real ONNX `embeddinggemma-300m`, LanceDB, `SqliteGraphStore` PPR, and `memory_commit_consolidation`:

- **Multi-hop & reveal-safe Graph PPR (`budget_tokens=500`, 6 queries):** `baseline_hybrid` hits 4/6 (`0.667`), `graph_expand=True` hits 6/6 (`1.000`) with 0/1 future-chapter spoiler leaks (`19.6 ms`).
- **Consolidation + `relevance_margin=0.25` (`budget_tokens=1000`, 6 queries):** committing distilled cards + `supersessions` removes outdated superseded decisions (`stale_leak_rate` `2/2 → 0/2`, by design of `superseded_by` filtering) and trims recalled context from `1,000 → 86 tokens` (`14.1 ms`).

## Abstention floor (`min_score`)

`memory_recall(min_score=p)` returns nothing when no hit's reranker relevance probability reaches `p`. It is off by default, accepts `0 < p < 1`, and forces reranking. Abstention questions (`*_abs`) are now included by default (`--no-include-abstention` skips them). Each variant and budget reports `abstain_rate` (share of unanswerable questions returning nothing) next to `false_abstain_rate` (share of answerable questions returning nothing). Together they trace the tradeoff curve.

**Which score.** The floor needs a score that means the same thing in every query:

- **Fused hybrid score: no.** The default `lcr-0.7` min-max normalises vector and BM25 scores per query, so the top hit scores about 0.9–1.0 whether or not it is relevant (0.885–1.000 on every question in the slice below). RRF scores are ranks.
- **Cosine similarity: yes, per embedder, but not on every path.** The keyword route, BM25-only hybrid hits, and Qdrant's fused results carry no cosine.
- **Cross-encoder probability: yes, per reranker model, and on every path.** It is used on both store backends. The floor compares raw `_logit`s, so it isn't affected by the rounded `score` or by confidence weighting.

The floor therefore uses the reranker. A value is tied to `ALAYA_RERANKER_MODEL` (default `jina-reranker-v1-turbo-en`); recalibrate if you change the reranker.

**Calibration (LongMemEval only).** `--per-type 3`, seed 0: 18 answerable and 3 abstention questions, `embeddinggemma-300m`, commit `13e6b08` ([summary](../../tests/eval/results/2026-12-04-13e6b08-gemma-floor-calibration.md)). A first pass with floors from 0.0005 to 0.1 never abstained. The top hit's probability on answerable questions ranged 0.11–0.84, and on the three abstention questions it was 0.20, 0.40 and 0.77, because LongMemEval's `_abs` questions are near-miss edits of real ones. The floors were then frozen at values spanning that range:

| variant | abstain_rate (n=3) | false_abstain_rate (n=18) | recall_all, 4k | evidence_hit, 4k | tokens, 4k |
|---|---|---|---|---|---|
| `rerank` (no floor) | 0.000 | 0.000 | 1.000 | 0.889 | 3,955 |
| `floor-0.1` | 0.000 | 0.000 | 0.944 | 0.944 | 2,282 |
| `floor-0.2` | 0.333 | 0.111 | 0.833 | 0.778 | 1,329 |
| `floor-0.4` | 0.667 | 0.333 | 0.500 | 0.667 | 591 |

The same slice's top-1 cosine did no better: 0.27 / 0.46 / 0.51 on abstention against 0.31–0.67 on answerable.

**Full run (CI, `c337af7`, all 500 questions).** 30 abstention and 470 answerable questions per embedder, same reranker (`jina-reranker-v1-turbo-en`) and floors. Summaries: `tests/eval/results/2026-12-04-c337af7-{gemma,nomic,potion}.md`. Rates are the same at 1k, 2k and 4k. The evidence and recall columns are on the 470 answerable questions.

| embedder | variant | abstain_rate (n=30) | false_abstain_rate (n=470) | evidence_hit, 1k / 2k / 4k | recall_all, 4k | tokens, 4k |
|---|---|---|---|---|---|---|
| `embeddinggemma-300m` | `rerank` (no floor) | 0.000 | 0.000 | 0.726 / 0.840 / 0.911 | 0.970 | 3,979 |
| `embeddinggemma-300m` | `floor-0.1` | 0.100 | 0.023 | 0.745 / 0.832 / 0.877 | 0.819 | 1,896 |
| `embeddinggemma-300m` | `floor-0.2` | 0.600 | 0.181 | 0.657 / 0.709 / 0.711 | 0.621 | 986 |
| `embeddinggemma-300m` | `floor-0.4` | 0.800 | 0.479 | 0.434 / 0.447 / 0.447 | 0.351 | 408 |
| `nomic-v1.5` | `floor-0.1` | 0.067 | 0.023 | 0.734 / 0.826 / 0.868 | 0.821 | 1,919 |
| `nomic-v1.5` | `floor-0.2` | 0.567 | 0.174 | 0.655 / 0.709 / 0.711 | 0.623 | 992 |
| `nomic-v1.5` | `floor-0.4` | 0.800 | 0.481 | 0.436 / 0.449 / 0.449 | 0.349 | 409 |
| `potion-retrieval-32m` | `floor-0.1` | 0.100 | 0.028 | 0.732 / 0.823 / 0.857 | 0.815 | 1,890 |
| `potion-retrieval-32m` | `floor-0.2` | 0.600 | 0.183 | 0.649 / 0.700 / 0.702 | 0.619 | 970 |
| `potion-retrieval-32m` | `floor-0.4` | 0.800 | 0.494 | 0.428 / 0.440 / 0.440 | 0.340 | 393 |

The full run has the same shape as the calibration slice. `floor-0.2` abstains on 17–18% of answerable questions here, more than the 11% on the 18-question slice. The three embedders agree within a few points, because the floor acts on the reranker's score.

**How to choose a value.** Thirty abstention questions are still too few to fit a threshold. Read these values as the shape of the curve, not as tuned defaults.

- Use `0.1` to trim weak trailing hits (about 50% fewer tokens at 4k on the full run) with a false abstain rate near 2%.
- Use `0.2` when an empty answer is cheaper than noise. Expect about 1 in 6 answerable queries to come back empty (0.17–0.18 on the full run).
- Above `0.4`, the floor loses half the answerable questions.

To pick your own value, run the `floor-*` variants with abstention on, for your embedder and reranker, and choose the highest floor whose `false_abstain_rate` you can accept. Calibrate on LongMemEval only: LoCoMo is the holdout, and its adversarial questions are reported out of sample ([locomo.md](locomo.md#abstention-category-5-out-of-sample)).

## Caveats

- **In-sample tuning:** `default_hybrid_weight=0.7`, `max_chunks_per_note=3`, `rank_penalty=3` (now only on the cross-encoder path), the 0.8 sibling-chunk score decay (#365), and `trim-0.25` were selected by inspecting LongMemEval results. See [locomo.md](locomo.md) for untouched holdout numbers.
- **Retrieval only.** No answer generation and no LLM judge.
- **`evidence_hit` prefix matching:** `evidence_hit` checks whether the first 80 whitespace-normalized characters of any gold `has_answer` turn appear in the recalled context. If a chunk boundary splits a long turn after character 80, the check still counts as a hit; if the answer lies past character 80 of a turn whose start was truncated, it counts as a miss.
- **Relative-margin abstention:** `decide-rel-2` trims ~40% of 4k tokens (`3,980 → 2,406`) while raising `evidence_hit` to `0.917`, but relative margins cannot abstain (`abstain_rate = 0.000` on the 30 `*_abs` questions) because the top hit is always `0.0` from itself; for true abstention, see the absolute `min_score` floor above.
- **Latency comes from shared CI runners.** The 2026-12-04 run used AMD EPYC 9V74, 4 cores, 16 GB RAM. Local CPUs/Apple Silicon are typically 2–5× faster. Compact summaries are archived in `tests/eval/results/2026-11-29-*.md` and `tests/eval/results/2026-12-04-c337af7-*.md`.

## Reproduce

```bash
make eval-data
ALAYA_EMBEDDING_MODEL=embeddinggemma-300m make eval EVAL_ARGS="--variants base,c1,rrf,rerank,decide-rel-2,trim-0.25,floor-0.1,floor-0.2,floor-0.4,bm25,dense"
```

Or run the `LongMemEval` workflow from the Actions tab (20 parallel shards).
