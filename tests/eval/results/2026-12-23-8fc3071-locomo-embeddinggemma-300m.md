# LoCoMo Retrieval & Token-Efficiency — 2026-12-23 @ 8fc3071

Embedder `embeddinggemma-300m`, 91.78 min.

10 conversations (avg 27.2 sessions, 20987 tokens, 68 chunks; all indexed in 42.66 s total).

| variant | queries | median query ms | p95 query ms |
|---|---|---|---|
| `base` | 1986 | 16.5 | 20.0 |

End-to-end QA accuracy: reader and judge `claude:claude-haiku-5-5,agy:gemini-4-neon-low`, temperature 0. Estimated cost $0.00 (from token counts; check current pricing).

| variant | budget | group | n | accuracy | unscored | reader in / out | judge in / out | est. $ |
|---|---|---|---|---|---|---|---|---|
| base | 2000 | all | 1540 | 0.803 | 0 | 3645808 / 20815 | 623237 / 8536 | — |
| base | 2000 | multi-hop | 282 | 0.603 | 0 | 666448 / 3473 | 113716 / 1539 | — |
| base | 2000 | open-domain | 96 | 0.552 | 0 | 227437 / 1538 | 39372 / 532 | — |
| base | 2000 | single-hop | 841 | 0.893 | 0 | 1992947 / 9822 | 339619 / 4598 | — |
| base | 2000 | temporal | 321 | 0.816 | 0 | 758976 / 5982 | 130530 / 1867 | — |
| full-context | — | all | 1540 | 0.860 | 0 | 33543253 / 22893 | 625315 / 8415 | — |
| full-context | — | multi-hop | 282 | 0.762 | 0 | 6139177 / 3381 | 113631 / 1500 | — |
| full-context | — | open-domain | 96 | 0.656 | 0 | 2111016 / 1606 | 39446 / 552 | — |
| full-context | — | single-hop | 841 | 0.916 | 0 | 18465472 / 11755 | 341547 / 4599 | — |
| full-context | — | temporal | 321 | 0.863 | 0 | 6827588 / 6151 | 130691 / 1764 | — |
| oracle | — | all | 1535 | 0.890 | 0 | 2338867 / 20425 | 620902 / 8485 | — |
| oracle | — | multi-hop | 282 | 0.805 | 0 | 729487 / 3450 | 113689 / 1573 | — |
| oracle | — | open-domain | 92 | 0.663 | 0 | 172549 / 1522 | 37772 / 495 | — |
| oracle | — | single-hop | 841 | 0.938 | 0 | 1036947 / 9781 | 339599 / 4640 | — |
| oracle | — | temporal | 320 | 0.903 | 0 | 399884 / 5672 | 129842 / 1777 | — |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 2000 | 446 | 0.000 | 1540 | 0.000 | 5.4 | 1965 |

| variant | budget | category | n | session_recall_all | evidence_hit_any | evidence_hit_all | avg tokens | compression |
|---|---|---|---|---|---|---|---|---|
| `base` | 2000 | all | 1540 | 0.853 | 0.910 | 0.786 | 1964 | 10.9× |
| `base` | 2000 | adversarial | 446 | 0.987 | 0.966 | 0.966 | 1965 | 10.9× |
| `base` | 2000 | multi-hop | 282 | 0.504 | 0.901 | 0.362 | 1962 | 10.9× |
| `base` | 2000 | open-domain | 96 | 0.552 | 0.698 | 0.438 | 1965 | 11.0× |
| `base` | 2000 | single-hop | 841 | 0.979 | 0.939 | 0.938 | 1966 | 11.0× |
| `base` | 2000 | temporal | 321 | 0.919 | 0.907 | 0.866 | 1963 | 10.6× |
