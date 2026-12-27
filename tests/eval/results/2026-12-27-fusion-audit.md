# Fusion audit of the #399 pooled-corpus result (2026-12-27)

Question: on the pooled 52,662-chunk LongMemEval-S corpus (`docs/design/stack.md` §1), BM25 scores `ev_hit@10`
0.570, dense 0.496 and hybrid 0.570. Is the hybrid = BM25 tie real or an artefact?
Script: `tests/eval/design/stack/audit_fusion.py`. It is retrieval only: no LLM calls, no re-embed. 470 questions;
intervals are paired 95% (1.96 SE).

**Data.** `$WORK/stack/` was missing, so it was rebuilt:
- `stack.corpus` regenerated 52,662 chunks and 470 questions.
- `stack.base_join` reused the cached 50k fp32 vectors and embedded only the 2,662-chunk gold supplement plus 470 queries.
- Gates: the doc's 0.570 / 0.496 / 0.570 reproduce. The full BM25 matrix (`get_scores`) matches `bm25s.retrieve` top-50 exactly. No question has empty evidence.
- Through `score.py`'s own `hybrid()`, w=0.7 scores 0.570. This script's reimplementation scores 0.574, differing only in tie order among equal BM25 scores.
- score.py's fusion is the same arithmetic as LanceDB's `LinearCombinationReranker`: min-max per list, a missing score counts as 0. The difference is list depth: 50 here, 80-120 in production.

## Verdicts

1. **Truncation is not the cause.**
   - 95.4% of evidence chunks (842/883) have the `has_answer` turn wholly inside the 1,000-char cut, 4.5% partly, 0.1% wholly beyond.
   - The 41 questions with cut evidence score 0.951 on both BM25 and dense (mostly single-session-assistant).
   - BM25 on untruncated rounds is worse: 0.538, -0.032 ±0.030.
2. **Fusion: the tie is real, and w=0.7 is the wrong weight for this corpus.**
   - The tie is a coincidence of means: hybrid w=0.7 and BM25 disagree on 72 questions (37 vs 35).
   - Lowering the vector weight helps. In-sample, the best variant is full-score z-score fusion at w=0.4: 0.609 (+0.038 ±0.022 vs BM25, discordant 23 vs 5). The current min-max at w=0.5 scores 0.606 (+0.036 ±0.027).
   - With the weight chosen on half the questions and scored on the other half, the gain shrinks to +0.019 to +0.030 (±0.024-0.027).
   - Fusion lifts `ev_all@50` at every weight from 0.1 to 0.8: +0.045 ±0.030 at w=0.7 and +0.064 at the best.
   - RRF scores 0.587 (+0.017 ±0.030). Stemming BM25 changes nothing (+0.002 ±0.025).
3. **Pooling is the artefact.**
   - Against each question's own haystack, dense beats BM25 by +0.045 ±0.022 (0.987 vs 0.943). Hybrid w=0.7 scores 0.985, and the best pooled variant scores 0.981.
   - In the pooled corpus, 86% of every top-10 comes from other questions' sessions, for BM25 and dense alike.
   - Caveat: only about 52% of each haystack has vectors, so section 3 runs on partial haystacks (median 130 chunks). For BM25, the complete haystack scores 0.917 against 0.943 on the partial one. These numbers are near ceiling and not comparable to `models.py`'s 0.700 / 0.598.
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
| min-max top-50, w=0.7 (doc) | 0.574 | 0.317 | 0.570 | 0.666 | +0.004 ±0.035 |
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
- Production's note-level chunking and dedup, so the gap to `models.py`'s per-question 0.700 / 0.598 is unexplained.
