# Design tests on the single-user ruler: token rerank, facts that change, time channel (#399, 2026-12-27)

Questions for the Rust port's storage design:

1. Is it worth keeping per-token embedder states for a second-stage MaxSim rerank, and at what precision?
2. How much would a `supersedes` link buy on facts that change, compared with a plain recency boost?
3. Does a rule-parsed time channel help temporal questions?

Script: `tests/eval/design/stack/design_tests.py` (`prep`, `embed`, `tokens`, `score`). It is retrieval only, with
no LLM calls. Intervals are paired 95% (1.96 SE) against the baseline. The baseline everywhere is the ruler's hybrid:
min-max over each list's top 50, vector weight 0.7, top 50 (`audit_fusion.lin_top`). Each question searches only its
own LongMemEval-M haystack.

## Verdicts

1. **Token-level rerank: adopt, at 4-bit.**
   - Fusing MaxSim with the hybrid score (a = 0.75, picked on held-out halves) lifts `ev_all@10` by +0.104 ±0.038
     on all 268 questions (0.720 → 0.825), and by +0.133 ±0.065 on the ruler's 120 alone.
   - `ev_hit@10` gains +0.030 ±0.020; it is near the ceiling (0.903).
   - Tokens needed to cover all evidence fall by 576 ±183 (1,553 → 978), with the same ~2,090 tokens in the top 10.
   - 4-bit token states score the same as f32 (fused +0.104 ±0.038 for both). Pooling to 20% keeps about
     three quarters of the gain (+0.075 ±0.035).
   - **Storage of the best arm (4-bit fused):** 218 content tokens per chunk × 388 bytes = 84.6 KB per chunk,
     27.6× today's 3,072-byte vector. That is 8.5 GB per 100k chunks.
   - The alternative is to store nothing and recompute the 50 candidates' token states at query time. That took
     about 2.5 s per question here on CPU (ONNX forward pass, not tuned).
   - MaxSim itself is cheap: 1.1 ms per 50 candidates in f32, 0.14 ms pooled (numpy, one thread; not a native
     number). The 4-bit figure of 6.3 ms is numpy dequantisation overhead.
2. **Facts that change: build the `supersedes` link; a recency boost alone is not worth it.**
   - On the 67 knowledge-update questions with evidence on two or more dates, the current fact outranks every stale
     one in only 0.448 of baseline rankings.
   - Oracle supersession raises that to 0.985 (+0.537 ±0.120). Current evidence in the top 10 goes 0.931 → 0.972
     (+0.042 ±0.046).
   - The held-out recency boost gets +0.060 ±0.057 on outranking and +0.028 ±0.038 on current@10. It picked the
     largest strength tried (0.2) on both halves, and it lost one question's `ev_hit@10` (1.000 → 0.986).
3. **Time channel: inconclusive, leaning not worth it now.**
   - Rules parse 29 of 127 temporal questions, and 22 of those windows hold an evidence session.
   - Hard filter with fallback: `ev_all@10` +0.024 ±0.034 on all 127, and +0.103 ±0.149 on the 29 that parse.
   - The boost moves nothing in the top 10 (held-out +0.000). At s ≤ 0.2 it only lifts `ev_all@50`
     (0.835 → 0.866).
   - The parsed questions are the hardest in the set (baseline `ev_hit@10` 0.448), so the headroom is real. But too
     few questions parse to separate the arms.

## Data and method

- **Sample.**
  - The ruler's 120 questions plus every remaining answerable LongMemEval-M question of type `knowledge-update`
    (54) and `temporal-reasoning` (94), for 268 in all. That is 72 knowledge-update and 127 temporal-reasoning.
  - No question lacked an evidence round, and no cut was needed.
  - The added haystacks have 364,694 rows. 63,080 of their texts were not in the ruler: 11,647 came from `base.npy`
    and 51,433 were new. Those 51,433 were embedded in 1,829 s through `single_user.embed`, which runs
    `embed_chunks` / `embed_query` with the same parity gate (64 cached chunks, min cosine 1.00000).
  - New files are under `$WORK/design`. The ruler's `$WORK/single` is read, never written.
- **Gates.** The baseline reproduces the ruler's 0.900 `ev_hit@10` on its 120 (asserted). The new metric code
  matches the ruler's `gold()` per question on `ev_hit@10`, `ev_all@10` and `ev_all@50`. The time parser has
  assert-based self-checks.
- **Tokens.** Counted with tiktoken `o200k_base` on the chunk text (no prefix). "cover tok" is the token count of
  the shortest top-k prefix that holds every evidence chunk (test 2: every current chunk). It is reported on the
  questions every arm in that table covers within 50, with n in the note.
- **Test 1.**
  - Token states are `last_hidden_state` (768-d) from the production ONNX file (`onnx-community/embeddinggemma-300m-ONNX`
    `onnx/model.onnx`, the file fastembed serves). The prefixes are production's.
  - Gate: the same forward pass's `sentence_embedding` matches the cached vectors (64 chunks and 8 queries, min
    cosine 1.00000), so sentence-transformers was not needed.
  - Special tokens and prefix tokens are dropped, and every token is L2-normalised.
  - Only the query and the baseline top 50 are encoded; there is no corpus token index.
  - MaxSim is the sum over query tokens of the best candidate token's cosine.
  - Arm choices are ours, not the papers':
    - 4-bit: asymmetric per-token quantisation, 16 levels between the token's min and max, with an fp16 min and an
      fp16 step, so 388 bytes per token. The query stays f32.
    - Pooling: Ward clustering of a chunk's tokens into ceil(0.2·n) clusters, mean, re-normalised.
    - Fused: (1−a)·minmax(hybrid) + a·minmax(MaxSim) over the 50, with a ∈ {0.25, 0.5, 0.75} picked on `ev_all@10`
      on one interleaved half and scored on the other.
  - `ev_all@50` cannot move, because a rerank keeps the same 50.
- **Test 2.**
  - current = evidence chunks in the latest-dated evidence session (`haystack_dates`); stale = evidence from earlier
    sessions.
  - Recency adds s · (session date, min-max over the haystack) to every candidate's fused score in the hybrid pool
    (both top-50 lists), with s ∈ {0.05, 0.1, 0.2} picked on "outranks" on one half.
  - The oracle removes stale evidence from the pool before the top-50 cut.
- **Test 3.**
  - Rules cover explicit dates (`2023/05/20`, `4/15`, `May 20th`, `20 May`), months (`in March`; bare `may` and
    short forms need a preposition), `N days/weeks/months/years ago`, `past/last N <unit>`, yesterday/today, last or
    this week/month/year, and last/on <weekday>. All are relative to `question_date`.
  - The boost adds s to in-window candidates in the pool, with s picked on `ev_all@10` on one half.
  - The hard filter runs the same hybrid over in-window chunks only, and falls back to the baseline when nothing
    parses or the window is empty.

## Not checked

- Combined 4-bit + pooled tokens (~17 KB per chunk), and a native (Rust) MaxSim timing.
- A recency strength above 0.2, which was the edge of the sweep and was picked on both halves.
- Whether the added knowledge-update and temporal-reasoning questions skew test 1. The ruler-120-only table is
  given for that reason.
- How well the time parser reads the questions. Only the parse rate and "window holds evidence" (22 of 29) were
  measured.

## Results (as printed by `score`)

### 0. Sample and baseline

Tokens: tiktoken o200k_base, chunk text only. Baseline = min-max hybrid w=0.7, top 50; reproduces the ruler's 0.900 ev_hit@10 on its 120 (asserted).

| set | n | ev_hit@10 | ev_all@10 | ev_all@50 | tok@10 | cover tok (n) |
|---|---|---|---|---|---|---|
| ruler 120 | 120 | 0.9 | 0.7 | 0.883 | 2,070 | 1498 (106) |
| added | 148 | 0.905 | 0.736 | 0.899 | 2,070 | 1598 (133) |
| knowledge-update | 72 | 1 | 0.819 | 0.986 | 2,095 | 1445 (71) |
| temporal-reasoning | 127 | 0.843 | 0.646 | 0.835 | 2,060 | 1630 (106) |
| all | 268 | 0.903 | 0.72 | 0.892 | 2,070 | 1553 (239) |

### 1. Token-level rerank of the baseline top 50, all 268 questions

MaxSim = sum over query tokens of the best candidate token (cosine). Fused = (1-a)·minmax(hybrid) + a·minmax(MaxSim) over the 50, a in (0.25, 0.5, 0.75) picked on ev_all@10 on one half, scored on the other. ev_all@50 cannot move (same 50). cover tok on the 239 questions every arm covers within 50.

| arm | ev_hit@10 | ev_all@10 | ev_all@50 | Δev_hit@10 vs base | Δev_all@10 vs base | tok@10 | cover tok | Δcover tok |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.903 | 0.72 | 0.892 |  |  | 2,070 | 1,553 |  |
| MaxSim f32 | 0.918 | 0.81 | 0.892 | +0.015 ±0.025 | +0.090 ±0.043 | 2,091 | 989 | -564.439 ±211.248 |
| f32 fused, a held-out (0.75, 0.75) | 0.933 | 0.825 | 0.892 | +0.030 ±0.020 | +0.104 ±0.038 | 2,086 | 978 | -575.941 ±182.902 |
| MaxSim q4 | 0.918 | 0.806 | 0.892 | +0.015 ±0.025 | +0.086 ±0.042 | 2,091 | 979 | -574.573 ±208.984 |
| q4 fused, a held-out (0.75, 0.75) | 0.933 | 0.825 | 0.892 | +0.030 ±0.020 | +0.104 ±0.038 | 2,085 | 968 | -585.649 ±183.229 |
| MaxSim pool20 | 0.918 | 0.787 | 0.892 | +0.015 ±0.023 | +0.067 ±0.041 | 2,102 | 1,113 | -440.360 ±184.528 |
| pool20 fused, a held-out (0.75, 0.5) | 0.929 | 0.795 | 0.892 | +0.026 ±0.019 | +0.075 ±0.035 | 2,088 | 1,149 | -404.297 ±144.773 |

### 1. Token-level rerank of the baseline top 50, ruler 120 only

MaxSim = sum over query tokens of the best candidate token (cosine). Fused = (1-a)·minmax(hybrid) + a·minmax(MaxSim) over the 50, a in (0.25, 0.5, 0.75) picked on ev_all@10 on one half, scored on the other. ev_all@50 cannot move (same 50). cover tok on the 106 questions every arm covers within 50.

| arm | ev_hit@10 | ev_all@10 | ev_all@50 | Δev_hit@10 vs base | Δev_all@10 vs base | tok@10 | cover tok | Δcover tok |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.9 | 0.7 | 0.883 |  |  | 2,070 | 1,498 |  |
| MaxSim f32 | 0.908 | 0.808 | 0.883 | +0.008 ±0.043 | +0.108 ±0.073 | 2,103 | 897 | -600.283 ±340.904 |
| f32 fused, a held-out (0.75, 0.75) | 0.933 | 0.833 | 0.883 | +0.033 ±0.032 | +0.133 ±0.065 | 2,097 | 861 | -636.906 ±304.076 |
| MaxSim q4 | 0.908 | 0.8 | 0.883 | +0.008 ±0.043 | +0.100 ±0.071 | 2,101 | 881 | -616.972 ±338.139 |
| q4 fused, a held-out (0.75, 0.75) | 0.933 | 0.833 | 0.883 | +0.033 ±0.032 | +0.133 ±0.065 | 2,097 | 849 | -648.934 ±303.354 |
| MaxSim pool20 | 0.917 | 0.783 | 0.883 | +0.017 ±0.040 | +0.083 ±0.068 | 2,114 | 1,005 | -492.934 ±296.756 |
| pool20 fused, a held-out (0.75, 0.5) | 0.933 | 0.792 | 0.883 | +0.033 ±0.032 | +0.092 ±0.057 | 2,097 | 1,040 | -457.434 ±242.070 |

### 1b. Storage and MaxSim CPU time (numpy, one thread; not a native number)

Token counts exclude special and prefix tokens; query tokens mean 18. 4-bit time includes dequantising the 50 candidates. Median of 7 runs per question. Model forward pass not included.

| arm | bytes/chunk | x single vector | tokens/chunk | MaxSim 50 cands p50 ms | p95 ms |
|---|---|---|---|---|---|
| single vector (today) | 3,072 | 1 |  |  |  |
| f32 tokens | 670,108 | 218 | 218 | 1.11 | 1.44 |
| 4-bit tokens (fp16 min+step) | 84,636 | 27.6 | 218 | 6.26 | 6.79 |
| pooled to 20% (f32) | 135,251 | 44 | 44 | 0.144 | 0.207 |

### 2. Facts that change: 72 knowledge-update questions (67 with evidence on 2+ dates)

current = evidence chunks in the latest-dated evidence session; stale = earlier evidence. outranks = share of the 67 multi-date questions where the best current chunk ranks above every stale chunk (stale outside the top 50 counts as below). Recency adds s·(session date, min-max over the haystack) to the fused score of every candidate in the hybrid pool; s in (0.05, 0.1, 0.2) picked on outranks on one half, scored on the other. Oracle drops stale evidence from the pool, so its ev_* use current evidence only. cover tok = tokens to reach the current evidence, on the 71 questions every arm covers.

| arm | ev_hit@10 | ev_all@10 | ev_all@50 | current@10 | outranks | Δcurrent@10 vs base | Δoutranks vs base | tok@10 | cover tok | Δcover tok |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 1 | 0.819 | 0.986 | 0.931 | 0.448 |  |  | 2,095 | 837 |  |
| recency s=0.05 (in-sample) | 1 | 0.847 | 0.986 | 0.958 | 0.463 | +0.028 ±0.038 | +0.015 ±0.029 | 2,096 | 788 | -49.380 ±33.159 |
| recency s=0.1 (in-sample) | 1 | 0.847 | 0.972 | 0.958 | 0.478 | +0.028 ±0.038 | +0.030 ±0.041 | 2,096 | 778 | -58.915 ±44.230 |
| recency s=0.2 (in-sample) | 0.986 | 0.847 | 0.972 | 0.958 | 0.507 | +0.028 ±0.038 | +0.060 ±0.057 | 2,102 | 750 | -86.704 ±54.655 |
| recency, s held-out (0.2, 0.2) | 0.986 | 0.847 | 0.972 | 0.958 | 0.507 | +0.028 ±0.038 | +0.060 ±0.057 | 2,102 | 750 | -86.704 ±54.655 |
| oracle supersession | 0.972 | 0.972 | 0.986 | 0.972 | 0.985 | +0.042 ±0.046 | +0.537 ±0.120 | 2,091 | 728 | -109.268 ±26.286 |

### 3. Time channel, all 127 temporal-reasoning questions

Parsed: 29 of 127; window holds any haystack session: 24; window holds an evidence session: 22. Boost adds s to the fused score of in-window candidates in the hybrid pool; s in (0.05, 0.1, 0.2) picked on ev_all@10 over all temporal questions on one half, scored on the other. Hard filter = the same hybrid over in-window chunks only. cover tok on the 104 questions every arm covers.

| arm | ev_hit@10 | ev_all@10 | ev_all@50 | Δev_hit@10 vs base | Δev_all@10 vs base | tok@10 | cover tok | Δcover tok |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.843 | 0.646 | 0.835 |  |  | 2,060 | 1,638 |  |
| boost s=0.05 (in-sample) | 0.843 | 0.646 | 0.858 | +0.000 ±0.000 | +0.000 ±0.000 | 2,061 | 1,624 | -14.163 ±15.635 |
| boost s=0.1 (in-sample) | 0.85 | 0.654 | 0.866 | +0.008 ±0.015 | +0.008 ±0.015 | 2,061 | 1,612 | -26.452 ±25.067 |
| boost s=0.2 (in-sample) | 0.85 | 0.654 | 0.866 | +0.008 ±0.015 | +0.008 ±0.015 | 2,061 | 1,599 | -38.596 ±33.021 |
| boost, s held-out (0.1, 0.05) | 0.843 | 0.646 | 0.866 | +0.000 ±0.000 | +0.000 ±0.000 | 2,061 | 1,620 | -18.375 ±22.705 |
| hard filter (fallback) | 0.866 | 0.669 | 0.874 | +0.024 ±0.034 | +0.024 ±0.034 | 2,056 | 1,590 | -48.173 ±41.028 |

### 3. Time channel, the 29 questions that parse

Parsed: 29 of 127; window holds any haystack session: 24; window holds an evidence session: 22. Boost adds s to the fused score of in-window candidates in the hybrid pool; s in (0.05, 0.1, 0.2) picked on ev_all@10 over all temporal questions on one half, scored on the other. Hard filter = the same hybrid over in-window chunks only. cover tok on the 12 questions every arm covers.

| arm | ev_hit@10 | ev_all@10 | ev_all@50 | Δev_hit@10 vs base | Δev_all@10 vs base | tok@10 | cover tok | Δcover tok |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.448 | 0.241 | 0.483 |  |  | 2,061 | 3,918 |  |
| boost s=0.05 (in-sample) | 0.448 | 0.241 | 0.586 | +0.000 ±0.000 | +0.000 ±0.000 | 2,064 | 3,795 | -122.750 ±123.224 |
| boost s=0.1 (in-sample) | 0.483 | 0.276 | 0.621 | +0.034 ±0.068 | +0.034 ±0.068 | 2,062 | 3,689 | -229.250 ±186.430 |
| boost s=0.2 (in-sample) | 0.483 | 0.276 | 0.621 | +0.034 ±0.068 | +0.034 ±0.068 | 2,064 | 3,584 | -334.500 ±232.208 |
| boost, s held-out (0.1, 0.05) | 0.448 | 0.241 | 0.621 | +0.000 ±0.000 | +0.000 ±0.000 | 2,064 | 3,759 | -159.250 ±184.388 |
| hard filter (fallback) | 0.552 | 0.345 | 0.655 | +0.103 ±0.149 | +0.103 ±0.149 | 2,041 | 3,501 | -417.500 ±287.670 |

### 3b. Parsed examples

- `What did I do with Rachel on the Wednesday two months ago?` (2023-04-01) -> 2023-01-16..2023-02-15
- `What was the significant buisiness milestone I mentioned four weeks ago?` (2023-03-28) -> 2023-02-25..2023-03-03
- `I mentioned that I participated in an art-related event two weeks ago. Where was that event held at?` (2023-02-01) -> 2023-01-15..2023-01-21
- `I mentioned cooking something for my friend a couple of days ago. What was it?` (2022-04-12) -> 2022-04-09..2022-04-11
- `What was the social media activity I participated 5 days ago?` (2023-03-20) -> 2023-03-14..2023-03-16
- `Which book did I finish a week ago?` (2023-02-07) -> 2023-01-28..2023-02-03
- `I mentioned visiting a museum two months ago. Did I visit with a friend or not?` (2023-03-11) -> 2022-12-26..2023-01-25
- `I mentioned an investment for a competition four weeks ago? What did I buy?` (2023-04-01) -> 2023-03-01..2023-03-07

