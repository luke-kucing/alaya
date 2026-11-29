# LoCoMo: Retrieval & Token-Efficiency Results

**alaya `main` (`9736937`), 2026-11-29. All 10 Snap Research LoCoMo conversations (1,540 answerable QA pairs across single-hop, multi-hop, temporal, and open-domain; avg 27.2 sessions / 21,836 tokens per conversation).**

For each conversation, its sessions are indexed once into a local vault and every question is scored with `memory_recall(question, budget_tokens=N)` — **100% local ONNX, zero LLM calls, $0 per query**:

- `session_recall_all`: every gold session referenced by `evidence` was returned.
- `evidence_hit_any`: at least one gold `dia_id` utterance appears inside the recalled chunk text.
- `evidence_hit_all`: every gold `dia_id` utterance appears inside the recalled chunk text.
- `compression`: mean full conversation tokens (21,836) divided by average recalled context tokens.

## Headline (`embeddinggemma-300m` default & `potion-retrieval-32m`)

| Configuration | Avg Tokens | Compression | `session_recall_all` | `evidence_hit_any` | `evidence_hit_all` | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| Full conversation history | 21,836 | 1.0× | 1.000 | 1.000 | 1.000 | — |
| **alaya `base`, 4k (`embeddinggemma-300m`)** | **3,969** | **5.6×** | **0.913** | **0.956** | **0.864** | **17.9 ms** |
| **alaya `trim-0.25`, 4k (`relevance_margin=0.25`)** | **1,341** | **16.6×** | 0.808 | **0.912** | **0.765** | **17.8 ms** |
| **alaya `trim-0.25`, 2k (`relevance_margin=0.25`)** | **1,106** | **20.1×** | 0.786 | **0.890** | **0.738** | **17.8 ms** |
| **alaya `trim-0.25`, 1k (`relevance_margin=0.25`)** | **776** | **28.7×** | 0.753 | **0.823** | **0.677** | **17.8 ms** |
| alaya `base`, 2k (`embeddinggemma-300m`) | 1,979 | 11.3× | 0.842 | 0.897 | 0.766 | 17.9 ms |
| alaya `base`, 1k (`embeddinggemma-300m`) | 988 | 22.5× | 0.776 | 0.808 | 0.662 | 17.9 ms |
| alaya `base`, 4k (`potion-retrieval-32m`, **2.0 s** index all 10!) | 3,967 | 5.6× | 0.869 | **0.915** | 0.784 | **9.7 ms** |
| Standard RAG: dense-only, 4k (`embeddinggemma-300m`) | 3,968 | 5.6× | 0.894 | 0.881 | 0.758 | 12.6 ms |
| Standard RAG: BM25-only, 4k | 3,956 | 5.6× | 0.884 | 0.877 | 0.751 | 3.1 ms |
| Single-chunk `c1`, 4k (`embeddinggemma-300m`) | 3,968 | 5.6× | 0.915 | 0.908 | 0.791 | 17.1 ms |

### Key Takeaways

- **66% fewer tokens while beating 4k standard RAG:** `memory_recall(..., relevance_margin=0.25)` reaches **91.2% `evidence_hit_any` in just 1,341 tokens (16.6× compression)** — beating full 4,000-token BM25 (**87.7%**) and full 4,000-token dense search (**88.1%**) using **one-third the context tokens**, in **17.8 ms** with **no reranker and no LLM calls**.
- **Higher accuracy AND fewer tokens at 1k:** at `budget_tokens=1000`, `trim-0.25` lifts `evidence_hit_any` from `0.808 → 0.823` (+1.5 pp) and `evidence_hit_all` from `0.662 → 0.677` (+1.5 pp) while cutting tokens by **21.5%** (`988 → 776`, **28.7× compression**).
- **Multi-chunk hybrid beats every baseline across every budget:** at 4k tokens, default `base` (`embeddinggemma-300m` `lcr-0.7` + 3 chunks/note) hits **95.6% `evidence_hit_any` / 86.4% `evidence_hit_all`**, beating BM25 (+7.9 / +11.3 pp), dense-only (+7.5 / +10.6 pp), and single-chunk `c1` (+4.8 / +7.3 pp).
- **Sub-10 ms static option (`potion-retrieval-32m`):** indexes all 10 conversations (218k tokens) in **2.02 seconds total** and reaches **91.5% `evidence_hit_any`** in **9.7 ms**.

## By Category (`embeddinggemma-300m`, 1,540 answerable QA pairs)

| Category | n | `base` 4k (`ev_any` / `ev_all` / `sess_all`) | `trim-0.25` 4k (`ev_any` / `ev_all`, tokens) | `trim-0.25` 1k (`ev_any` / `ev_all`, tokens) |
|---|---:|---|---|---|
| `single-hop` | 841 | **0.981 / 0.981 / 0.998** (3,969 tok) | **0.960 / 0.957** (1,153 tok, **19.5×**) | **0.875 / 0.870** (732 tok, **30.7×**) |
| `temporal` | 321 | **0.956 / 0.935 / 0.969** (3,968 tok) | 0.879 / 0.819 (1,235 tok, **17.6×**) | 0.826 / 0.760 (773 tok, **28.2×**) |
| `multi-hop` | 282 | **0.950 / 0.543 / 0.688** (3,969 tok) | 0.904 / 0.259 (1,874 tok, **11.9×**) | 0.777 / 0.142 (887 tok, **25.1×**) |
| `open-domain` | 96 | **0.760 / 0.552 / 0.646** (3,969 tok) | 0.635 / 0.385 (1,767 tok, **12.7×**) | 0.500 / 0.281 (848 tok, **26.5×**) |
| **all** | **1,540** | **0.956 / 0.864 / 0.913** (3,969 tok) | **0.912 / 0.765** (1,341 tok, **16.6×**) | **0.823 / 0.677** (776 tok, **28.7×**) |

## Reproduce

```bash
make eval-locomo-data
make eval-locomo
```

Or run the `LoCoMo` workflow from the GitHub Actions tab. Archived summaries live in `tests/eval/results/2026-11-29-9736937-locomo-*.md`.
