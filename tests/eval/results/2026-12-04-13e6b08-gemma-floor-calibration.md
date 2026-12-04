# LongMemEval-S retrieval — 2026-12-04 @ 13e6b08

21 questions (3 per type, seed 0), embedder `embeddinggemma-300m`, reranker `jinaai/jina-reranker-v1-turbo-en`, 9.1 min.

Per question: 103593 haystack tokens, 333 chunks, indexed in 22.2 s.

| variant | recall_any@5 | recall_all@5 | recall_any@10 | recall_all@10 | median query ms | p95 query ms |
|---|---|---|---|---|---|---|
| base | 1.000 | 1.000 | 1.000 | 1.000 | 26.2 | 34.9 |
| floor-0.1 | 1.000 | 0.944 | 1.000 | 0.944 | 966.4 | 987.8 |
| floor-0.2 | 0.889 | 0.833 | 0.889 | 0.833 | 966.0 | 991.2 |
| floor-0.4 | 0.667 | 0.500 | 0.667 | 0.500 | 968.3 | 984.9 |
| rerank | 1.000 | 1.000 | 1.000 | 1.000 | 970.8 | 1034.6 |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 1000 | 3 | 0.000 | 18 | 0.000 | 3.0 | 973 |
| base | 4000 | 3 | 0.000 | 18 | 0.000 | 8.3 | 3959 |
| floor-0.1 | 1000 | 3 | 0.000 | 18 | 0.000 | 2.7 | 977 |
| floor-0.1 | 4000 | 3 | 0.000 | 18 | 0.000 | 3.3 | 1830 |
| floor-0.2 | 1000 | 3 | 0.333 | 18 | 0.111 | 1.3 | 663 |
| floor-0.2 | 4000 | 3 | 0.333 | 18 | 0.111 | 1.3 | 891 |
| floor-0.4 | 1000 | 3 | 0.667 | 18 | 0.333 | 0.3 | 241 |
| floor-0.4 | 4000 | 3 | 0.667 | 18 | 0.333 | 0.3 | 241 |
| rerank | 1000 | 3 | 0.000 | 18 | 0.000 | 3.3 | 976 |
| rerank | 4000 | 3 | 0.000 | 18 | 0.000 | 8.7 | 3953 |

| variant | budget | question type | n | recall_any | recall_all | evidence_hit | sessions returned | context tokens |
|---|---|---|---|---|---|---|---|---|
| base | 1000 | all | 18 | 1.000 | 1.000 | 0.778 | 3.4 | 984 |
| base | 1000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 3.3 | 972 |
| base | 1000 | multi-session | 3 | 1.000 | 1.000 | 1.000 | 3.3 | 978 |
| base | 1000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 3.0 | 990 |
| base | 1000 | single-session-preference | 3 | 1.000 | 1.000 | 0.667 | 3.3 | 977 |
| base | 1000 | single-session-user | 3 | 1.000 | 1.000 | 0.333 | 3.3 | 980 |
| base | 1000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 4.0 | 1004 |
| base | 4000 | all | 18 | 1.000 | 1.000 | 0.944 | 8.4 | 3962 |
| base | 4000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 8.0 | 3959 |
| base | 4000 | multi-session | 3 | 1.000 | 1.000 | 1.000 | 7.7 | 3944 |
| base | 4000 | single-session-assistant | 3 | 1.000 | 1.000 | 1.000 | 8.0 | 3982 |
| base | 4000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 9.0 | 3963 |
| base | 4000 | single-session-user | 3 | 1.000 | 1.000 | 0.667 | 9.3 | 3949 |
| base | 4000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 8.3 | 3978 |
| floor-0.1 | 1000 | all | 18 | 1.000 | 0.944 | 0.889 | 2.7 | 952 |
| floor-0.1 | 1000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 2.7 | 900 |
| floor-0.1 | 1000 | multi-session | 3 | 1.000 | 0.667 | 1.000 | 2.3 | 840 |
| floor-0.1 | 1000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 3.3 | 1008 |
| floor-0.1 | 1000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 3.0 | 982 |
| floor-0.1 | 1000 | single-session-user | 3 | 1.000 | 1.000 | 0.667 | 2.3 | 977 |
| floor-0.1 | 1000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 2.3 | 1006 |
| floor-0.1 | 4000 | all | 18 | 1.000 | 0.944 | 0.944 | 4.2 | 2282 |
| floor-0.1 | 4000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 2.7 | 1435 |
| floor-0.1 | 4000 | multi-session | 3 | 1.000 | 0.667 | 1.000 | 2.3 | 2010 |
| floor-0.1 | 4000 | single-session-assistant | 3 | 1.000 | 1.000 | 1.000 | 4.3 | 2510 |
| floor-0.1 | 4000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 9.3 | 3954 |
| floor-0.1 | 4000 | single-session-user | 3 | 1.000 | 1.000 | 0.667 | 2.7 | 1518 |
| floor-0.1 | 4000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 4.0 | 2266 |
| floor-0.2 | 1000 | all | 18 | 0.889 | 0.833 | 0.778 | 1.8 | 794 |
| floor-0.2 | 1000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 2.0 | 900 |
| floor-0.2 | 1000 | multi-session | 3 | 0.667 | 0.667 | 0.667 | 1.7 | 664 |
| floor-0.2 | 1000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 1.7 | 927 |
| floor-0.2 | 1000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 3.0 | 986 |
| floor-0.2 | 1000 | single-session-user | 3 | 0.667 | 0.667 | 0.333 | 0.7 | 482 |
| floor-0.2 | 1000 | temporal-reasoning | 3 | 1.000 | 0.667 | 1.000 | 2.0 | 806 |
| floor-0.2 | 4000 | all | 18 | 0.889 | 0.833 | 0.778 | 1.9 | 1329 |
| floor-0.2 | 4000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 2.0 | 1160 |
| floor-0.2 | 4000 | multi-session | 3 | 0.667 | 0.667 | 0.667 | 1.7 | 1475 |
| floor-0.2 | 4000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 1.7 | 943 |
| floor-0.2 | 4000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 3.7 | 2227 |
| floor-0.2 | 4000 | single-session-user | 3 | 0.667 | 0.667 | 0.333 | 0.7 | 482 |
| floor-0.2 | 4000 | temporal-reasoning | 3 | 1.000 | 0.667 | 1.000 | 2.0 | 1688 |
| floor-0.4 | 1000 | all | 18 | 0.667 | 0.500 | 0.667 | 0.9 | 523 |
| floor-0.4 | 1000 | knowledge-update | 3 | 1.000 | 0.333 | 1.000 | 1.3 | 701 |
| floor-0.4 | 1000 | multi-session | 3 | 0.667 | 0.333 | 0.667 | 1.0 | 649 |
| floor-0.4 | 1000 | single-session-assistant | 3 | 0.667 | 0.667 | 0.667 | 0.7 | 462 |
| floor-0.4 | 1000 | single-session-preference | 3 | 0.667 | 0.667 | 0.667 | 0.7 | 481 |
| floor-0.4 | 1000 | single-session-user | 3 | 0.333 | 0.333 | 0.333 | 0.3 | 278 |
| floor-0.4 | 1000 | temporal-reasoning | 3 | 0.667 | 0.667 | 0.667 | 1.7 | 569 |
| floor-0.4 | 4000 | all | 18 | 0.667 | 0.500 | 0.667 | 0.9 | 591 |
| floor-0.4 | 4000 | knowledge-update | 3 | 1.000 | 0.333 | 1.000 | 1.3 | 701 |
| floor-0.4 | 4000 | multi-session | 3 | 0.667 | 0.333 | 0.667 | 1.0 | 736 |
| floor-0.4 | 4000 | single-session-assistant | 3 | 0.667 | 0.667 | 0.667 | 0.7 | 462 |
| floor-0.4 | 4000 | single-session-preference | 3 | 0.667 | 0.667 | 0.667 | 0.7 | 503 |
| floor-0.4 | 4000 | single-session-user | 3 | 0.333 | 0.333 | 0.333 | 0.3 | 278 |
| floor-0.4 | 4000 | temporal-reasoning | 3 | 0.667 | 0.667 | 0.667 | 1.7 | 864 |
| rerank | 1000 | all | 18 | 1.000 | 1.000 | 0.833 | 3.5 | 987 |
| rerank | 1000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 3.7 | 977 |
| rerank | 1000 | multi-session | 3 | 1.000 | 1.000 | 1.000 | 3.3 | 977 |
| rerank | 1000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 3.3 | 1008 |
| rerank | 1000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 3.0 | 982 |
| rerank | 1000 | single-session-user | 3 | 1.000 | 1.000 | 0.333 | 4.0 | 979 |
| rerank | 1000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 3.7 | 1001 |
| rerank | 4000 | all | 18 | 1.000 | 1.000 | 0.889 | 9.3 | 3955 |
| rerank | 4000 | knowledge-update | 3 | 1.000 | 1.000 | 1.000 | 9.3 | 3948 |
| rerank | 4000 | multi-session | 3 | 1.000 | 1.000 | 1.000 | 8.3 | 3949 |
| rerank | 4000 | single-session-assistant | 3 | 1.000 | 1.000 | 0.667 | 9.3 | 3968 |
| rerank | 4000 | single-session-preference | 3 | 1.000 | 1.000 | 1.000 | 9.3 | 3946 |
| rerank | 4000 | single-session-user | 3 | 1.000 | 1.000 | 0.667 | 10.3 | 3950 |
| rerank | 4000 | temporal-reasoning | 3 | 1.000 | 1.000 | 1.000 | 9.0 | 3972 |
