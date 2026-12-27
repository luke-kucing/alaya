# Single-user retrieval ruler on LongMemEval-M (#399, 2026-12-27)

Question: the fusion audit (`2026-12-27-fusion-audit.md`) showed that the two rulers used so far are flawed. The
pooled 52k LongMemEval-S corpus mixes 470 users, so BM25 wins there as a pooling artefact. One question's own S
haystack puts dense at 0.987 `ev_hit@10`, which is the ceiling. Does one user's LongMemEval-M haystack (about 475
sessions) sit below the ceiling, and which fusion weight does it pick?
Script: `tests/eval/design/stack/single_user.py` (`prep`, `embed`, `score`). It is retrieval only, with no LLM
calls. Intervals are paired 95% (1.96 SE).

## Data

- **Dataset.** Source: `longmemeval_m_cleaned.json` from the public `xiaowu0162/longmemeval-cleaned` Hugging Face
  dataset, 2,737,100,077 bytes, sha256 `9d79e552…495f`, matching the hub's LFS oid. It is the cleaned variant
  because the existing cache and the S results use `longmemeval_s_cleaned.json`. The file holds 500 questions, 470
  of them answerable.
- **Sample.**
  - 120 answerable questions, stratified by `question_type` with proportional allocation (largest remainder), seed 0:
    - temporal-reasoning 33
    - multi-session 31
    - knowledge-update 18
    - single-session-user 16
    - single-session-assistant 14
    - single-session-preference 8
  - No cut was needed.
- **Chunks.**
  - Chunking matches `corpus.py`: one user + assistant round, first 1,000 chars. A round is evidence when it holds a
    gold `has_answer` turn, by position.
  - A haystack has a median of 475 sessions (461-486) and 2,466 chunks (2,314-2,601). The median question has 2
    evidence chunks.
  - Totals: 295,349 haystack rows and 170,191 unique texts (sha1).
  - 34,798 vectors were reused from `$WORK/stack/vecs/base.npy`. 135,393 chunks were new.
- **Embedding.**
  - Today's embeddinggemma-300m, through `embed_chunks` / `embed_query` (production prefixes, `title=""` as in
    `base_join`).
  - 135,393 chunks took 5,543 s (24 chunks/s, CPU).
  - Gate: 64 cached chunks were re-embedded, min cosine 1.00000.
  - `alaya` was imported from the shared venv's editable install (the main checkout's `src/`), not from this
    branch. The parity gate shows it matches the cache.
- **Search and checks.**
  - Each question searches only its own haystack. BM25 is re-indexed per question with its own IDF (bm25s, en
    stopwords, as in `score.py`).
  - Fusion functions are `audit_fusion.py`'s:
    - min-max over each list's top 50, which is `score.py`'s `hybrid` and LanceDB's `LinearCombinationReranker`;
    - z-score over the dense top 200 + BM25 top 200 pool;
    - RRF k=60.
  - Asserted: min-max w=0 equals BM25 and w=1 equals dense on `ev_hit@10` and `recall_any@10`.
  - No evidence text is duplicated at a non-evidence position in any haystack, so there are no unlabelled positives.

## Verdicts

1. **The ruler is below the ceiling.**
   - Dense scores `ev_hit@10` 0.875, with 15 of 120 questions missed. That compares with 0.987 on the S haystacks.
   - Dense `ev_all@10` is 0.683 and `ev_all@50` 0.908.
   - Headroom is in multi-session (dense `ev_all@10` 0.516) and temporal-reasoning (0.485, `ev_hit@10` 0.758).
   - Knowledge-update and single-session-assistant are at 1.000 for dense, so 32 of the 120 questions carry no
     `ev_hit@10` signal. `ev_all@10` (0.683) is the metric with real headroom for model comparisons.
   - The cost is resolution. At n=120 a paired interval is about ±0.04-0.07, so only differences of about 5 points
     or more between models will separate. To halve that, run all 470 questions. The number of new chunks that
     takes was not measured. It is under 4x, because haystacks overlap: 295k rows held 170k unique texts.
2. **Dense beats BM25 on a single user**: +0.092 ±0.073 `ev_hit@10`, +0.083 ±0.082 `ev_all@10`. This reverses the
   pooled result, which was a pooling artefact. It is the only difference at n=120 that clears its interval.
3. **Hybrid is not separable from dense at n=120, and the weight is not identifiable.**
   - Min-max at w=0.5 scores 0.908 in-sample. Picked on each half and scored on the other, both halves pick 0.5:
     held-out 0.908, +0.033 ±0.046 vs dense, +0.125 ±0.059 vs BM25.
   - The bootstrap 95% range of the best weight is 0.4-0.9. Every weight from 0.4 to 1.0 is within 1.96 SE of the best.
   - **0.7 is inside the interval**: best − w=0.7 is +0.008 ±0.028, one question.
   - z-score and RRF k=60 land in the same place, 0.89-0.91.
   - The pooled corpus's 0.4-0.5 is consistent with this but not confirmed. The evidence does not justify changing
     production's 0.7.

## 1. Each question against its own M haystack (120 questions)

| variant | ev_hit@10 | ev_all@10 | ev_all@50 | recall_any@10 | ev_hit@10 vs dense | ev_hit@10 vs BM25 | ev_all@10 vs dense | ev_all@10 vs BM25 |
|---|---|---|---|---|---|---|---|---|
| BM25 (bm25s) | 0.783 | 0.6 | 0.767 | 0.875 | -0.092 ±0.073 | +0.000 ±0.000 | -0.083 ±0.082 | +0.000 ±0.000 |
| dense | 0.875 | 0.683 | 0.908 | 0.925 | +0.000 ±0.000 | +0.092 ±0.073 | +0.000 ±0.000 | +0.083 ±0.082 |
| min-max w=0.0 | 0.783 | 0.6 | 0.8 | 0.875 | -0.092 ±0.073 | +0.000 ±0.000 | -0.083 ±0.082 | +0.000 ±0.000 |
| min-max w=0.1 | 0.842 | 0.633 | 0.85 | 0.883 | -0.033 ±0.061 | +0.058 ±0.042 | -0.050 ±0.076 | +0.033 ±0.032 |
| min-max w=0.2 | 0.85 | 0.65 | 0.85 | 0.892 | -0.025 ±0.059 | +0.067 ±0.045 | -0.033 ±0.073 | +0.050 ±0.039 |
| min-max w=0.3 | 0.858 | 0.658 | 0.867 | 0.917 | -0.017 ±0.057 | +0.075 ±0.047 | -0.025 ±0.071 | +0.058 ±0.042 |
| min-max w=0.4 | 0.892 | 0.708 | 0.875 | 0.925 | +0.017 ±0.052 | +0.108 ±0.056 | +0.025 ±0.063 | +0.108 ±0.056 |
| min-max w=0.5 | 0.908 | 0.7 | 0.867 | 0.942 | +0.033 ±0.046 | +0.125 ±0.059 | +0.017 ±0.061 | +0.100 ±0.059 |
| min-max w=0.6 | 0.9 | 0.717 | 0.883 | 0.95 | +0.025 ±0.036 | +0.117 ±0.066 | +0.033 ±0.057 | +0.117 ±0.062 |
| min-max w=0.7 | 0.9 | 0.7 | 0.883 | 0.95 | +0.025 ±0.036 | +0.117 ±0.066 | +0.017 ±0.046 | +0.100 ±0.071 |
| min-max w=0.8 | 0.892 | 0.7 | 0.875 | 0.942 | +0.017 ±0.033 | +0.108 ±0.069 | +0.017 ±0.040 | +0.100 ±0.075 |
| min-max w=0.9 | 0.9 | 0.692 | 0.883 | 0.942 | +0.025 ±0.028 | +0.117 ±0.070 | +0.008 ±0.028 | +0.092 ±0.080 |
| min-max w=1.0 | 0.875 | 0.683 | 0.908 | 0.925 | +0.000 ±0.000 | +0.092 ±0.073 | +0.000 ±0.000 | +0.083 ±0.082 |
| z-score w=0.0 | 0.783 | 0.6 | 0.767 | 0.875 | -0.092 ±0.073 | +0.000 ±0.000 | -0.083 ±0.082 | +0.000 ±0.000 |
| z-score w=0.1 | 0.85 | 0.642 | 0.783 | 0.892 | -0.025 ±0.059 | +0.067 ±0.045 | -0.042 ±0.075 | +0.042 ±0.036 |
| z-score w=0.2 | 0.858 | 0.658 | 0.808 | 0.892 | -0.017 ±0.061 | +0.075 ±0.047 | -0.025 ±0.075 | +0.058 ±0.042 |
| z-score w=0.3 | 0.858 | 0.675 | 0.85 | 0.9 | -0.017 ±0.061 | +0.075 ±0.047 | -0.008 ±0.079 | +0.075 ±0.047 |
| z-score w=0.4 | 0.867 | 0.683 | 0.883 | 0.908 | -0.008 ±0.059 | +0.083 ±0.050 | +0.000 ±0.077 | +0.083 ±0.050 |
| z-score w=0.5 | 0.892 | 0.692 | 0.9 | 0.925 | +0.017 ±0.052 | +0.108 ±0.056 | +0.008 ±0.071 | +0.092 ±0.052 |
| z-score w=0.6 | 0.9 | 0.7 | 0.9 | 0.942 | +0.025 ±0.049 | +0.117 ±0.058 | +0.017 ±0.066 | +0.100 ±0.054 |
| z-score w=0.7 | 0.9 | 0.717 | 0.917 | 0.933 | +0.025 ±0.049 | +0.117 ±0.058 | +0.033 ±0.057 | +0.117 ±0.062 |
| z-score w=0.8 | 0.908 | 0.717 | 0.925 | 0.95 | +0.033 ±0.040 | +0.125 ±0.064 | +0.033 ±0.046 | +0.117 ±0.070 |
| z-score w=0.9 | 0.9 | 0.7 | 0.908 | 0.942 | +0.025 ±0.036 | +0.117 ±0.066 | +0.017 ±0.033 | +0.100 ±0.078 |
| z-score w=1.0 | 0.875 | 0.683 | 0.908 | 0.925 | +0.000 ±0.000 | +0.092 ±0.073 | +0.000 ±0.000 | +0.083 ±0.082 |
| RRF k=60 | 0.892 | 0.692 | 0.875 | 0.925 | +0.017 ±0.052 | +0.108 ±0.056 | +0.008 ±0.075 | +0.092 ±0.052 |

Min-max w=0 scores `ev_all@50` 0.800 against BM25's 0.767. Its BM25 tail (score 0 after normalisation) ties with
dense-only candidates, and the tie order favours dense. This is the same artefact the audit found, and it does not
affect the @10 columns.

## 2. Weight picked on one half, reported on the other

The halves are interleaved over the stratified order, and each half picks the weight by `ev_hit@10`.

| family | w picked (half A, half B) | held-out ev_hit@10 | held-out ev_all@10 | held-out ev_all@50 | held-out recall_any@10 | ev_hit@10 vs dense | ev_hit@10 vs BM25 | ev_hit@10 vs min-max w=0.7 |
|---|---|---|---|---|---|---|---|---|
| min-max | 0.5, 0.5 | 0.908 | 0.7 | 0.867 | 0.942 | +0.033 ±0.046 | +0.125 ±0.059 | +0.008 ±0.028 |
| z-score | 0.8, 0.5 | 0.892 | 0.708 | 0.925 | 0.933 | +0.017 ±0.046 | +0.108 ±0.060 | -0.008 ±0.028 |

## 3. Best weight and its interval

The interval comes from 2,000 question bootstraps, seed 0.

| family | metric | best w (in-sample) | score | bootstrap 95% of best w | best - w=0.7 | w within 1.96 SE of best |
|---|---|---|---|---|---|---|
| min-max | ev_hit@10 | 0.5 | 0.908 | 0.4-0.9 | +0.008 ±0.028 | 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |
| min-max | ev_all@10 | 0.6 | 0.717 | 0.4-1.0 | +0.017 ±0.033 | 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |
| z-score | ev_hit@10 | 0.8 | 0.908 | 0.5-0.8 | +0.008 ±0.028 | 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |
| z-score | ev_all@10 | 0.7 | 0.717 | 0.4-0.9 | +0.000 ±0.000 | 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0 |

## 4. ev_hit@10 by question type

| type | n | BM25 (bm25s) | dense | min-max w=0.5 | min-max w=0.7 | z-score w=0.5 | RRF k=60 | dense misses | dense ev_all@10 | dense - BM25 |
|---|---|---|---|---|---|---|---|---|---|---|
| knowledge-update | 18 | 0.889 | 1 | 1 | 1 | 1 | 1 | 0 | 0.889 | +0.111 ±0.149 |
| multi-session | 31 | 0.839 | 0.839 | 0.903 | 0.839 | 0.871 | 0.903 | 5 | 0.516 | +0.000 ±0.157 |
| single-session-assistant | 14 | 0.929 | 1 | 1 | 1 | 1 | 1 | 0 | 1 | +0.071 ±0.140 |
| single-session-preference | 8 | 0.5 | 0.875 | 0.875 | 0.875 | 0.75 | 0.75 | 1 | 0.625 | +0.375 ±0.359 |
| single-session-user | 16 | 0.875 | 0.938 | 1 | 1 | 1 | 1 | 1 | 0.938 | +0.062 ±0.217 |
| temporal-reasoning | 33 | 0.636 | 0.758 | 0.788 | 0.818 | 0.788 | 0.758 | 8 | 0.485 | +0.121 ±0.142 |
| all | 120 | 0.783 | 0.875 | 0.908 | 0.9 | 0.892 | 0.892 | 15 | 0.683 | +0.092 ±0.073 |

The per-type groups are small (8-33 questions) and only directional. Knowledge-update and single-session-assistant
are at the ceiling even on M.

## Not checked

- The same 120 questions on their complete S haystacks. The 0.987 is from the partial-coverage S haystacks of all
  470 questions in the audit.
- Dense on untruncated round text.
- All 470 questions on M.
- Production's candidate depths (80 / 120) on M.
- Any model other than today's.

## Reproduce

```
W=/tmp/alaya-design; export ALAYA_DESIGN_WORK=$W
mkdir $W/lme-m && curl -L -o $W/lme-m/longmemeval_m_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_m_cleaned.json
for p in "prep --data $W/lme-m/longmemeval_m_cleaned.json" embed score; do
  uv run --no-sync --with bm25s --with PyStemmer python -I tests/eval/design/stack/single_user.py $p; done
```

`embed` needs `$WORK/stack/{corpus.jsonl,vecs/base.npy}` from `stack.corpus` + `stack.base_join`. That is the
cache, and it holds the parity gate's reference vectors.
