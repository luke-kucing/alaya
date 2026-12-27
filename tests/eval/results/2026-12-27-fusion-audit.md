# Fusion audit of the #399 pooled-corpus result (2026-12-27)

Question: on the pooled 52,662-chunk LongMemEval-S corpus (`docs/design/stack.md` §1), BM25 scores `ev_hit@10`
0.570, dense 0.496 and hybrid 0.570. Is the hybrid = BM25 tie real or an artefact?
Script: `tests/eval/design/stack/audit_fusion.py`. It is retrieval only: no LLM calls, no re-embed. 470 questions;
intervals are paired 95% (1.96 SE).

**Data.** `$WORK/stack/` was missing, so it was rebuilt:
- `stack.corpus` regenerated 52,662 chunks and 470 questions.
- `stack.base_join` reused the cached 50k fp32 vectors and embedded only the 2,662-chunk gold supplement plus 470 queries.
- Gates, asserted in the script:
  - The doc's 0.570 / 0.496 / 0.570 reproduce.
  - The full BM25 matrix (`get_scores`) matches `bm25s.retrieve` top-50 exactly.
  - No question has empty evidence.
  - The truncation classifier recovers exactly each question's labelled evidence chunks.
- This script's own w=0.7 scores 0.574, not 0.570.
  - Its top-10 differs from score.py's `hybrid()` on 11 questions. All 11 have tied BM25 scores in their top 50, so the difference is tie order.
  - `ev_hit@10` differs on 2 questions.
- score.py's fusion is the same arithmetic as LanceDB's `LinearCombinationReranker`: min-max per list, a missing score counts as 0.

## Verdicts

1. **Truncation is not the cause.**
   - 95.4% of evidence chunks (842/883) have the `has_answer` turn wholly inside the 1,000-char cut, 4.5% partly, 0.1% wholly beyond.
   - The 41 questions with cut evidence score 0.951 on both BM25 and dense (mostly single-session-assistant).
   - BM25 on untruncated rounds is worse: 0.538, -0.032 ±0.030.
2. **Fusion: the tie is real, and w=0.7 is too dense-heavy for this corpus.**
   - The tie is a coincidence of means. score.py's hybrid and BM25 disagree on 74 questions, 37 each way.
   - Lowering the vector weight to 0.4-0.5 helps. With the weight chosen on half the questions and scored on the other half:
     - current min-max: +0.030 ±0.024 vs BM25 (0.600);
     - full-score min-max and z-score: +0.019 ±0.027.
   - So the normalisation method barely matters. The in-sample best is full-score z-score at w=0.4 (0.609, +0.038 ±0.022), but that weight was picked on the same 470 questions.
   - At w=0.7, list depth does not matter: 80 gives +0.006 ±0.011 and 120 gives +0.002 ±0.015 over 50.
   - At w=0.7, normalising over the full-score pool gives +0.026 ±0.022 (min-max) and +0.023 ±0.022 (z-score).
   - Fusion lifts `ev_all@50` at every weight from 0.1 to 0.8: +0.045 ±0.030 at w=0.7.
   - RRF scores 0.587 (+0.017 ±0.030). Stemming BM25 changes nothing (+0.002 ±0.025).
3. **Pooling flips dense vs BM25.**
   - Against each question's own haystack, dense beats BM25 by +0.045 ±0.022 (0.987 vs 0.943).
   - Hybrid w=0.7 beats BM25 (+0.043 ±0.020) but ties dense (0.985). This is unlike `models.py`'s 0.700 vs 0.598.
   - In the pooled corpus, 86% of every top-10 comes from other questions' sessions, for BM25 and dense alike.
   - The flip is not unlabelled positives. 162 questions have exact or near-duplicate (cosine ≥ 0.95) evidence in other sessions, yet counting those as hits moves dense only from 0.496 to 0.498 and BM25 not at all.
   - So the dense-below-BM25 ordering is a property of the pooled scope: mixed users, about 10k sessions. It is not label noise, and it does not carry to production's per-question shape.
   - Caveat: only about 52% of each haystack has vectors, so section 3 runs on partial haystacks (median 130 chunks).
     - For BM25, the partial haystack scores 0.943 and the complete one 0.917.
     - Everything is near ceiling, so these numbers are not comparable to `models.py`.
4. **By question type, dense - BM25 `ev_hit@10`:**
   - Dense wins only on single-session-preference: +0.233 ±0.154 (n=30).
   - BM25 wins on temporal-reasoning (-0.150 ±0.085, n=127) and multi-session (-0.140 ±0.090, n=121).
   - Knowledge-update, single-session-user and single-session-assistant are within noise.

## Key tables (pooled corpus unless noted; full output in `$WORK/stack/audit_fusion.md`)

| variant | ev_hit@10 | ev_all@10 | ev_all@50 | recall_any@10 | d_ev_hit vs BM25 |
|---|---|---|---|---|---|
| BM25 only | 0.570 | 0.336 | 0.526 | 0.647 | |
| dense only | 0.496 | 0.281 | 0.511 | 0.613 | -0.074 ±0.045 |
| min-max top-50, w=0.5 | 0.606 | 0.343 | 0.562 | 0.683 | +0.036 ±0.027 |
| min-max top-50, w=0.7 (doc: 0.570 via score.py) | 0.574 | 0.317 | 0.570 | 0.666 | +0.004 ±0.035 |
| RRF k=60 | 0.587 | 0.338 | 0.568 | 0.660 | +0.017 ±0.030 |
| full min-max, w=0.4 | 0.604 | 0.351 | 0.572 | 0.681 | +0.034 ±0.022 |
| **full z-score, w=0.4 (best, in-sample)** | **0.609** | 0.357 | 0.577 | 0.683 | +0.038 ±0.022 |
| full z-score, w=0.6 | 0.604 | 0.360 | 0.589 | 0.679 | +0.034 ±0.029 |

| per-question haystack | ev_hit@10 | ev_all@10 | ev_all@50 | d_ev_hit vs BM25 |
|---|---|---|---|---|
| BM25 (re-indexed per question) | 0.943 | 0.772 | 0.923 | |
| dense | 0.987 | 0.894 | 0.998 | +0.045 ±0.022 |
| hybrid w=0.7 | 0.985 | 0.911 | 0.998 | +0.043 ±0.020 |
| full z-score w=0.4 | 0.981 | 0.860 | 0.985 | +0.038 ±0.018 |

## Not checked

- Dense on untruncated text and dense on complete haystacks, because both need re-embedding.
- Production's tantivy FTS tokenizer. `FTS()` leaves `stem` to Lance's default.
- Production's note-level chunking and per-note dedup, so the gap to `models.py`'s per-question 0.700 / 0.598 is unexplained.
