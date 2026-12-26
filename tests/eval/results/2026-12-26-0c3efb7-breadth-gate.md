# LongMemEval-S retrieval — 2026-12-26 @ 0c3efb7

120 questions (20 per type, seed 0), embedder `embeddinggemma-300m`, 43.2 min.

Per question: 103436 haystack tokens, 333 chunks, indexed in 21.5 s.

| variant | recall_any@5 | recall_all@5 | recall_any@10 | recall_all@10 | median query ms | p95 query ms |
|---|---|---|---|---|---|---|
| base | 1.000 | 0.967 | 1.000 | 1.000 | 26.0 | 32.9 |
| c1 | 1.000 | 0.975 | 1.000 | 1.000 | 18.4 | 24.1 |
| c2 | 1.000 | 0.975 | 1.000 | 1.000 | 22.2 | 28.4 |
| c3 | 1.000 | 0.967 | 1.000 | 1.000 | 25.1 | 31.4 |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 1000 | 0 | — | 120 | 0.000 | — | — |
| base | 2000 | 0 | — | 120 | 0.000 | — | — |
| c1 | 1000 | 0 | — | 120 | 0.000 | — | — |
| c1 | 2000 | 0 | — | 120 | 0.000 | — | — |
| c2 | 1000 | 0 | — | 120 | 0.000 | — | — |
| c2 | 2000 | 0 | — | 120 | 0.000 | — | — |
| c3 | 1000 | 0 | — | 120 | 0.000 | — | — |
| c3 | 2000 | 0 | — | 120 | 0.000 | — | — |

| variant | budget | question type | n | recall_any | recall_all | evidence_hit | evidence_hit_all | sessions returned | context tokens |
|---|---|---|---|---|---|---|---|---|---|
| base | 1000 | all | 120 | 0.992 | 0.908 | 0.750 | 0.475 | 2.4 | 982 |
| base | 1000 | knowledge-update | 20 | 1.000 | 1.000 | 0.850 | 0.300 | 2.4 | 979 |
| base | 1000 | multi-session | 20 | 1.000 | 0.650 | 0.750 | 0.200 | 3.0 | 976 |
| base | 1000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.900 | 0.900 | 1.9 | 1000 |
| base | 1000 | single-session-preference | 20 | 0.950 | 0.950 | 0.750 | 0.500 | 2.3 | 978 |
| base | 1000 | single-session-user | 20 | 1.000 | 1.000 | 0.650 | 0.650 | 2.3 | 973 |
| base | 1000 | temporal-reasoning | 20 | 1.000 | 0.850 | 0.600 | 0.300 | 2.8 | 983 |
| base | 2000 | all | 120 | 1.000 | 0.967 | 0.817 | 0.600 | 4.4 | 1972 |
| base | 2000 | knowledge-update | 20 | 1.000 | 1.000 | 0.900 | 0.600 | 3.6 | 1967 |
| base | 2000 | multi-session | 20 | 1.000 | 0.950 | 0.800 | 0.250 | 5.0 | 1963 |
| base | 2000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.950 | 0.950 | 4.2 | 1994 |
| base | 2000 | single-session-preference | 20 | 1.000 | 1.000 | 0.850 | 0.600 | 4.4 | 1970 |
| base | 2000 | single-session-user | 20 | 1.000 | 1.000 | 0.750 | 0.750 | 4.5 | 1967 |
| base | 2000 | temporal-reasoning | 20 | 1.000 | 0.850 | 0.650 | 0.450 | 4.5 | 1973 |
| c1 | 1000 | all | 120 | 1.000 | 0.925 | 0.625 | 0.333 | 3.3 | 980 |
| c1 | 1000 | knowledge-update | 20 | 1.000 | 1.000 | 0.700 | 0.250 | 3.2 | 974 |
| c1 | 1000 | multi-session | 20 | 1.000 | 0.700 | 0.700 | 0.150 | 3.4 | 976 |
| c1 | 1000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.700 | 0.700 | 3.3 | 1004 |
| c1 | 1000 | single-session-preference | 20 | 1.000 | 1.000 | 0.500 | 0.150 | 3.2 | 977 |
| c1 | 1000 | single-session-user | 20 | 1.000 | 1.000 | 0.550 | 0.550 | 3.2 | 970 |
| c1 | 1000 | temporal-reasoning | 20 | 1.000 | 0.850 | 0.600 | 0.200 | 3.5 | 979 |
| c1 | 2000 | all | 120 | 1.000 | 0.992 | 0.633 | 0.342 | 6.2 | 1972 |
| c1 | 2000 | knowledge-update | 20 | 1.000 | 1.000 | 0.700 | 0.250 | 6.1 | 1973 |
| c1 | 2000 | multi-session | 20 | 1.000 | 0.950 | 0.750 | 0.150 | 6.1 | 1966 |
| c1 | 2000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.700 | 0.700 | 6.5 | 1990 |
| c1 | 2000 | single-session-preference | 20 | 1.000 | 1.000 | 0.500 | 0.150 | 6.1 | 1970 |
| c1 | 2000 | single-session-user | 20 | 1.000 | 1.000 | 0.550 | 0.550 | 6.2 | 1963 |
| c1 | 2000 | temporal-reasoning | 20 | 1.000 | 1.000 | 0.600 | 0.250 | 6.2 | 1971 |
| c2 | 1000 | all | 120 | 0.983 | 0.900 | 0.808 | 0.508 | 2.4 | 983 |
| c2 | 1000 | knowledge-update | 20 | 1.000 | 1.000 | 0.900 | 0.250 | 2.1 | 981 |
| c2 | 1000 | multi-session | 20 | 1.000 | 0.600 | 0.800 | 0.300 | 2.5 | 978 |
| c2 | 1000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.900 | 0.900 | 2.4 | 1003 |
| c2 | 1000 | single-session-preference | 20 | 0.950 | 0.950 | 0.750 | 0.450 | 2.5 | 978 |
| c2 | 1000 | single-session-user | 20 | 1.000 | 1.000 | 0.750 | 0.750 | 2.3 | 974 |
| c2 | 1000 | temporal-reasoning | 20 | 0.950 | 0.850 | 0.750 | 0.400 | 2.4 | 982 |
| c2 | 2000 | all | 120 | 1.000 | 0.950 | 0.842 | 0.550 | 4.4 | 1972 |
| c2 | 2000 | knowledge-update | 20 | 1.000 | 1.000 | 0.950 | 0.350 | 4.1 | 1966 |
| c2 | 2000 | multi-session | 20 | 1.000 | 0.800 | 0.850 | 0.400 | 4.3 | 1971 |
| c2 | 2000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.900 | 0.900 | 4.5 | 1991 |
| c2 | 2000 | single-session-preference | 20 | 1.000 | 1.000 | 0.800 | 0.450 | 4.7 | 1971 |
| c2 | 2000 | single-session-user | 20 | 1.000 | 1.000 | 0.750 | 0.750 | 4.5 | 1962 |
| c2 | 2000 | temporal-reasoning | 20 | 1.000 | 0.900 | 0.800 | 0.450 | 4.3 | 1974 |
| c3 | 1000 | all | 120 | 0.992 | 0.892 | 0.800 | 0.517 | 2.1 | 982 |
| c3 | 1000 | knowledge-update | 20 | 1.000 | 1.000 | 0.900 | 0.250 | 2.1 | 980 |
| c3 | 1000 | multi-session | 20 | 1.000 | 0.550 | 0.750 | 0.300 | 2.4 | 977 |
| c3 | 1000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.900 | 0.900 | 1.8 | 1000 |
| c3 | 1000 | single-session-preference | 20 | 0.950 | 0.950 | 0.750 | 0.500 | 2.3 | 978 |
| c3 | 1000 | single-session-user | 20 | 1.000 | 1.000 | 0.750 | 0.750 | 1.9 | 975 |
| c3 | 1000 | temporal-reasoning | 20 | 1.000 | 0.850 | 0.750 | 0.400 | 2.4 | 984 |
| c3 | 2000 | all | 120 | 1.000 | 0.942 | 0.892 | 0.708 | 3.8 | 1972 |
| c3 | 2000 | knowledge-update | 20 | 1.000 | 1.000 | 0.950 | 0.700 | 2.9 | 1966 |
| c3 | 2000 | multi-session | 20 | 1.000 | 0.800 | 0.850 | 0.500 | 3.6 | 1966 |
| c3 | 2000 | single-session-assistant | 20 | 1.000 | 1.000 | 0.950 | 0.950 | 4.1 | 1994 |
| c3 | 2000 | single-session-preference | 20 | 1.000 | 1.000 | 0.850 | 0.600 | 4.4 | 1970 |
| c3 | 2000 | single-session-user | 20 | 1.000 | 1.000 | 0.900 | 0.900 | 4.1 | 1965 |
| c3 | 2000 | temporal-reasoning | 20 | 1.000 | 0.850 | 0.850 | 0.600 | 3.5 | 1972 |
