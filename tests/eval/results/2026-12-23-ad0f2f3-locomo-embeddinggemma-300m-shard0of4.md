# LoCoMo Retrieval & Token-Efficiency — 2026-12-23 @ ad0f2f3

Embedder `embeddinggemma-300m`, 13.47 min.

3 conversations (avg 24.3 sessions, 19809 tokens, 64 chunks; all indexed in 13.45 s total).

| variant | queries | median query ms | p95 query ms |
|---|---|---|---|
| `base` | 637 | 16.9 | 20.3 |

End-to-end QA accuracy: reader and judge `claude:claude-haiku-5-5,agy:gemini-4-neon-low`, temperature 0. Estimated cost $0.00 (from token counts; check current pricing).

| variant | budget | group | n | accuracy | unscored | reader in / out | judge in / out | est. $ |
|---|---|---|---|---|---|---|---|---|
| base | 2000 | all | 486 | 0.782 | 0 | 1149924 / 6448 | 196728 / 2688 | — |
| base | 2000 | multi-hop | 100 | 0.630 | 0 | 236201 / 1311 | 40444 / 535 | — |
| base | 2000 | open-domain | 40 | 0.575 | 0 | 94926 / 543 | 16493 / 232 | — |
| base | 2000 | single-hop | 250 | 0.880 | 0 | 591964 / 2885 | 100853 / 1352 | — |
| base | 2000 | temporal | 96 | 0.771 | 0 | 226833 / 1709 | 38938 / 569 | — |
| full-context | — | all | 486 | 0.846 | 0 | 9944321 / 7286 | 197551 / 2662 | — |
| full-context | — | multi-hop | 100 | 0.800 | 0 | 2004349 / 1130 | 40263 / 518 | — |
| full-context | — | open-domain | 40 | 0.700 | 0 | 813317 / 614 | 16563 / 244 | — |
| full-context | — | single-hop | 250 | 0.896 | 0 | 5236718 / 3816 | 101778 / 1369 | — |
| full-context | — | temporal | 96 | 0.823 | 0 | 1889937 / 1726 | 38947 / 531 | — |
| oracle | — | all | 484 | 0.866 | 0 | 798204 / 6587 | 196071 / 2686 | — |
| oracle | — | multi-hop | 100 | 0.770 | 0 | 271263 / 1316 | 40442 / 547 | — |
| oracle | — | open-domain | 38 | 0.632 | 0 | 76949 / 626 | 15782 / 201 | — |
| oracle | — | single-hop | 250 | 0.932 | 0 | 323597 / 3035 | 101011 / 1413 | — |
| oracle | — | temporal | 96 | 0.885 | 0 | 126395 / 1610 | 38836 / 525 | — |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 2000 | 151 | 0.000 | 486 | 0.000 | 5.4 | 1965 |

| variant | budget | category | n | session_recall_all | evidence_hit_any | evidence_hit_all | avg tokens | compression |
|---|---|---|---|---|---|---|---|---|
| `base` | 2000 | all | 486 | 0.846 | 0.918 | 0.788 | 1963 | 10.2× |
| `base` | 2000 | adversarial | 151 | 0.980 | 0.967 | 0.967 | 1965 | 10.4× |
| `base` | 2000 | multi-hop | 100 | 0.560 | 0.920 | 0.450 | 1961 | 10.0× |
| `base` | 2000 | open-domain | 40 | 0.600 | 0.800 | 0.475 | 1967 | 10.1× |
| `base` | 2000 | single-hop | 250 | 0.976 | 0.944 | 0.940 | 1964 | 10.5× |
| `base` | 2000 | temporal | 96 | 0.906 | 0.896 | 0.875 | 1961 | 9.8× |
