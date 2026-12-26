# LoCoMo Retrieval & Token-Efficiency — 2026-12-26 @ 0c3efb7

Embedder `embeddinggemma-300m`, 0.81 min.

3 conversations (avg 24.3 sessions, 19809 tokens, 64 chunks; all indexed in 16.92 s total).

| variant | queries | median query ms | p95 query ms |
|---|---|---|---|
| `base` | 637 | 22.8 | 34.7 |
| `c3` | 637 | 23.7 | 33.7 |

| variant | budget | unanswerable n | abstain_rate | answerable n | false_abstain_rate | avg returned (unanswerable) | context tokens (unanswerable) |
|---|---|---|---|---|---|---|---|
| base | 1000 | 151 | 0.000 | 486 | 0.000 | 3.0 | 971 |
| base | 2000 | 151 | 0.000 | 486 | 0.000 | 5.4 | 1965 |
| c3 | 1000 | 151 | 0.000 | 486 | 0.000 | 3.0 | 971 |
| c3 | 2000 | 151 | 0.000 | 486 | 0.000 | 5.4 | 1965 |

| variant | budget | category | n | session_recall_all | evidence_hit_any | evidence_hit_all | avg tokens | compression |
|---|---|---|---|---|---|---|---|---|
| `base` | 1000 | all | 486 | 0.776 | 0.860 | 0.704 | 971 | 20.7× |
| `base` | 1000 | adversarial | 151 | 0.960 | 0.940 | 0.934 | 971 | 21.1× |
| `base` | 1000 | multi-hop | 100 | 0.380 | 0.860 | 0.280 | 970 | 20.3× |
| `base` | 1000 | open-domain | 40 | 0.550 | 0.625 | 0.325 | 970 | 20.6× |
| `base` | 1000 | single-hop | 250 | 0.948 | 0.908 | 0.904 | 972 | 21.1× |
| `base` | 1000 | temporal | 96 | 0.833 | 0.833 | 0.781 | 968 | 19.9× |
| `base` | 2000 | all | 486 | 0.846 | 0.918 | 0.788 | 1963 | 10.2× |
| `base` | 2000 | adversarial | 151 | 0.980 | 0.967 | 0.967 | 1965 | 10.4× |
| `base` | 2000 | multi-hop | 100 | 0.560 | 0.920 | 0.450 | 1961 | 10.0× |
| `base` | 2000 | open-domain | 40 | 0.600 | 0.800 | 0.475 | 1967 | 10.1× |
| `base` | 2000 | single-hop | 250 | 0.976 | 0.944 | 0.940 | 1964 | 10.5× |
| `base` | 2000 | temporal | 96 | 0.906 | 0.896 | 0.875 | 1961 | 9.8× |
| `c3` | 1000 | all | 486 | 0.776 | 0.860 | 0.704 | 971 | 20.7× |
| `c3` | 1000 | adversarial | 151 | 0.960 | 0.940 | 0.934 | 971 | 21.1× |
| `c3` | 1000 | multi-hop | 100 | 0.380 | 0.860 | 0.280 | 970 | 20.3× |
| `c3` | 1000 | open-domain | 40 | 0.550 | 0.625 | 0.325 | 970 | 20.6× |
| `c3` | 1000 | single-hop | 250 | 0.948 | 0.908 | 0.904 | 972 | 21.1× |
| `c3` | 1000 | temporal | 96 | 0.833 | 0.833 | 0.781 | 968 | 19.9× |
| `c3` | 2000 | all | 486 | 0.846 | 0.918 | 0.788 | 1963 | 10.2× |
| `c3` | 2000 | adversarial | 151 | 0.980 | 0.967 | 0.967 | 1965 | 10.4× |
| `c3` | 2000 | multi-hop | 100 | 0.560 | 0.920 | 0.450 | 1961 | 10.0× |
| `c3` | 2000 | open-domain | 40 | 0.600 | 0.800 | 0.475 | 1967 | 10.1× |
| `c3` | 2000 | single-hop | 250 | 0.976 | 0.944 | 0.940 | 1964 | 10.5× |
| `c3` | 2000 | temporal | 96 | 0.906 | 0.896 | 0.875 | 1961 | 9.8× |
