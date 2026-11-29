# LongMemEval-S retrieval — 2026-11-29 @ 9736937

60 questions (10 per type, seed 0), embedder `potion-retrieval-32m`, reranker `lateon`, 8.3 min.

Per question: 106969 haystack tokens, 335 chunks, indexed in 134.0 s.

| variant | recall_any@5 | recall_all@5 | recall_any@10 | recall_all@10 | median query ms | p95 query ms |
|---|---|---|---|---|---|---|
| base | 0.917 | 0.883 | 0.967 | 0.933 | 37.0 | 84.3 |
| decide-rel-2 | 0.983 | 0.967 | 0.983 | 0.967 | 106.7 | 222.1 |
| rerank | 0.967 | 0.933 | 1.000 | 0.983 | 79.3 | 201.9 |

| variant | budget | question type | n | recall_any | recall_all | evidence_hit | sessions returned | context tokens |
|---|---|---|---|---|---|---|---|---|
| base | 1000 | all | 60 | 0.900 | 0.833 | 0.683 | 3.0 | 999 |
| base | 1000 | knowledge-update | 10 | 1.000 | 1.000 | 0.900 | 3.0 | 997 |
| base | 1000 | multi-session | 10 | 0.900 | 0.600 | 0.700 | 2.8 | 982 |
| base | 1000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 3.0 | 1025 |
| base | 1000 | single-session-preference | 10 | 0.600 | 0.600 | 0.300 | 3.2 | 995 |
| base | 1000 | single-session-user | 10 | 1.000 | 1.000 | 0.700 | 2.9 | 992 |
| base | 1000 | temporal-reasoning | 10 | 0.900 | 0.800 | 0.500 | 3.1 | 1004 |
| base | 2000 | all | 60 | 0.917 | 0.883 | 0.733 | 4.9 | 1994 |
| base | 2000 | knowledge-update | 10 | 1.000 | 1.000 | 0.900 | 5.0 | 1995 |
| base | 2000 | multi-session | 10 | 0.900 | 0.800 | 0.700 | 4.7 | 1988 |
| base | 2000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 4.7 | 2011 |
| base | 2000 | single-session-preference | 10 | 0.700 | 0.700 | 0.300 | 5.1 | 1985 |
| base | 2000 | single-session-user | 10 | 1.000 | 1.000 | 0.800 | 4.8 | 1987 |
| base | 2000 | temporal-reasoning | 10 | 0.900 | 0.800 | 0.700 | 5.0 | 1998 |
| base | 4000 | all | 60 | 0.950 | 0.917 | 0.850 | 8.2 | 3979 |
| base | 4000 | knowledge-update | 10 | 1.000 | 1.000 | 1.000 | 8.2 | 3973 |
| base | 4000 | multi-session | 10 | 1.000 | 0.900 | 0.900 | 7.5 | 3969 |
| base | 4000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 8.1 | 3997 |
| base | 4000 | single-session-preference | 10 | 0.800 | 0.800 | 0.400 | 8.9 | 3977 |
| base | 4000 | single-session-user | 10 | 1.000 | 1.000 | 0.900 | 8.2 | 3973 |
| base | 4000 | temporal-reasoning | 10 | 0.900 | 0.800 | 0.900 | 8.0 | 3983 |
| decide-rel-2 | 1000 | all | 60 | 0.983 | 0.917 | 0.633 | 2.9 | 993 |
| decide-rel-2 | 1000 | knowledge-update | 10 | 1.000 | 1.000 | 0.800 | 3.0 | 987 |
| decide-rel-2 | 1000 | multi-session | 10 | 1.000 | 0.700 | 0.700 | 2.8 | 978 |
| decide-rel-2 | 1000 | single-session-assistant | 10 | 1.000 | 1.000 | 0.700 | 3.0 | 1023 |
| decide-rel-2 | 1000 | single-session-preference | 10 | 1.000 | 1.000 | 0.200 | 2.8 | 991 |
| decide-rel-2 | 1000 | single-session-user | 10 | 1.000 | 1.000 | 0.600 | 3.0 | 989 |
| decide-rel-2 | 1000 | temporal-reasoning | 10 | 0.900 | 0.800 | 0.800 | 3.0 | 992 |
| decide-rel-2 | 2000 | all | 60 | 0.983 | 0.967 | 0.700 | 4.8 | 1994 |
| decide-rel-2 | 2000 | knowledge-update | 10 | 1.000 | 1.000 | 0.800 | 4.9 | 1992 |
| decide-rel-2 | 2000 | multi-session | 10 | 1.000 | 0.900 | 0.700 | 5.0 | 1986 |
| decide-rel-2 | 2000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 4.5 | 2019 |
| decide-rel-2 | 2000 | single-session-preference | 10 | 1.000 | 1.000 | 0.300 | 4.9 | 1991 |
| decide-rel-2 | 2000 | single-session-user | 10 | 1.000 | 1.000 | 0.600 | 4.5 | 1982 |
| decide-rel-2 | 2000 | temporal-reasoning | 10 | 0.900 | 0.900 | 0.800 | 5.3 | 1997 |
| decide-rel-2 | 4000 | all | 60 | 0.983 | 0.967 | 0.817 | 8.0 | 3981 |
| decide-rel-2 | 4000 | knowledge-update | 10 | 1.000 | 1.000 | 1.000 | 8.0 | 3977 |
| decide-rel-2 | 4000 | multi-session | 10 | 1.000 | 0.900 | 1.000 | 7.6 | 3982 |
| decide-rel-2 | 4000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 8.0 | 4007 |
| decide-rel-2 | 4000 | single-session-preference | 10 | 1.000 | 1.000 | 0.400 | 8.1 | 3970 |
| decide-rel-2 | 4000 | single-session-user | 10 | 1.000 | 1.000 | 0.700 | 8.2 | 3977 |
| decide-rel-2 | 4000 | temporal-reasoning | 10 | 0.900 | 0.900 | 0.800 | 8.1 | 3976 |
| rerank | 1000 | all | 60 | 0.967 | 0.900 | 0.633 | 2.9 | 992 |
| rerank | 1000 | knowledge-update | 10 | 1.000 | 1.000 | 0.800 | 3.0 | 987 |
| rerank | 1000 | multi-session | 10 | 1.000 | 0.700 | 0.700 | 2.8 | 978 |
| rerank | 1000 | single-session-assistant | 10 | 1.000 | 1.000 | 0.700 | 3.0 | 1022 |
| rerank | 1000 | single-session-preference | 10 | 0.900 | 0.900 | 0.200 | 2.8 | 985 |
| rerank | 1000 | single-session-user | 10 | 1.000 | 1.000 | 0.600 | 3.0 | 990 |
| rerank | 1000 | temporal-reasoning | 10 | 0.900 | 0.800 | 0.800 | 3.0 | 992 |
| rerank | 2000 | all | 60 | 0.967 | 0.950 | 0.700 | 4.9 | 1993 |
| rerank | 2000 | knowledge-update | 10 | 1.000 | 1.000 | 0.800 | 4.9 | 1994 |
| rerank | 2000 | multi-session | 10 | 1.000 | 0.900 | 0.700 | 5.0 | 1985 |
| rerank | 2000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 4.6 | 2014 |
| rerank | 2000 | single-session-preference | 10 | 0.900 | 0.900 | 0.300 | 4.9 | 1993 |
| rerank | 2000 | single-session-user | 10 | 1.000 | 1.000 | 0.600 | 4.5 | 1976 |
| rerank | 2000 | temporal-reasoning | 10 | 0.900 | 0.900 | 0.800 | 5.3 | 1998 |
| rerank | 4000 | all | 60 | 0.983 | 0.967 | 0.833 | 8.0 | 3981 |
| rerank | 4000 | knowledge-update | 10 | 1.000 | 1.000 | 1.000 | 8.2 | 3984 |
| rerank | 4000 | multi-session | 10 | 1.000 | 0.900 | 1.000 | 7.6 | 3980 |
| rerank | 4000 | single-session-assistant | 10 | 1.000 | 1.000 | 1.000 | 8.0 | 4000 |
| rerank | 4000 | single-session-preference | 10 | 1.000 | 1.000 | 0.400 | 8.0 | 3969 |
| rerank | 4000 | single-session-user | 10 | 1.000 | 1.000 | 0.800 | 8.3 | 3977 |
| rerank | 4000 | temporal-reasoning | 10 | 0.900 | 0.900 | 0.800 | 8.1 | 3975 |
