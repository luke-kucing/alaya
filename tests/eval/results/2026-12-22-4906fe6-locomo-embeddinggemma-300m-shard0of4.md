# LoCoMo Retrieval & Token-Efficiency — 2026-12-22 @ 4906fe6

Embedder `embeddinggemma-300m`, 45.04 min.

3 conversations (avg 24.3 sessions, 19809 tokens, 64 chunks; all indexed in 12.06 s total).

| variant | queries | median query ms | p95 query ms |
|---|---|---|---|
| `base` | 637 | 15.7 | 18.2 |

End-to-end QA accuracy: reader and judge `claude:claude-haiku-5-5,agy:gemini-4-neon-low`, temperature 0. Estimated cost $0.00 (from token counts; check current pricing).

| variant | budget | group | n | accuracy | unscored | reader in / out | judge in / out | est. $ |
|---|---|---|---|---|---|---|---|---|
| base | 2000 | all | 486 | 0.767 | 0 | 1150083 / 7297 | 197577 / 2605 | — |
| base | 2000 | multi-hop | 100 | 0.590 | 0 | 236147 / 1376 | 40509 / 538 | — |
| base | 2000 | open-domain | 40 | 0.625 | 0 | 94972 / 592 | 16542 / 207 | — |
| base | 2000 | single-hop | 250 | 0.868 | 0 | 591918 / 3334 | 101306 / 1348 | — |
| base | 2000 | temporal | 96 | 0.750 | 0 | 227046 / 1995 | 39220 / 512 | — |
| full-context | — | all | 486 | 0.846 | 0 | 9944321 / 7286 | 197551 / 2665 | — |
| full-context | — | multi-hop | 100 | 0.800 | 0 | 2004349 / 1130 | 40263 / 518 | — |
| full-context | — | open-domain | 40 | 0.700 | 0 | 813317 / 614 | 16563 / 244 | — |
| full-context | — | single-hop | 250 | 0.896 | 0 | 5236718 / 3816 | 101778 / 1372 | — |
| full-context | — | temporal | 96 | 0.823 | 0 | 1889937 / 1726 | 38947 / 531 | — |
| oracle | — | all | 484 | 0.866 | 0 | 798204 / 6587 | 196071 / 2683 | — |
| oracle | — | multi-hop | 100 | 0.770 | 0 | 271263 / 1316 | 40442 / 547 | — |
| oracle | — | open-domain | 38 | 0.632 | 0 | 76949 / 626 | 15782 / 201 | — |
| oracle | — | single-hop | 250 | 0.932 | 0 | 323597 / 3035 | 101011 / 1410 | — |
| oracle | — | temporal | 96 | 0.885 | 0 | 126395 / 1610 | 38836 / 525 | — |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 2000 | 151 | 0.000 | 486 | 0.000 | 5.5 | 1965 |

| variant | budget | category | n | session_recall_all | evidence_hit_any | evidence_hit_all | avg tokens | compression |
|---|---|---|---|---|---|---|---|---|
| `base` | 2000 | all | 486 | 0.850 | 0.914 | 0.780 | 1964 | 10.2× |
| `base` | 2000 | adversarial | 151 | 0.980 | 0.960 | 0.954 | 1965 | 10.4× |
| `base` | 2000 | multi-hop | 100 | 0.580 | 0.920 | 0.440 | 1961 | 10.0× |
| `base` | 2000 | open-domain | 40 | 0.600 | 0.800 | 0.450 | 1969 | 10.1× |
| `base` | 2000 | single-hop | 250 | 0.976 | 0.944 | 0.940 | 1964 | 10.5× |
| `base` | 2000 | temporal | 96 | 0.906 | 0.875 | 0.854 | 1964 | 9.8× |
