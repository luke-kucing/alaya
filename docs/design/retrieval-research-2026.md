# Retrieval for agent memory: what 2025-26 work says (literature review)

Written 2026-12-27. Companion to [storage-and-retrieval.md](storage-and-retrieval.md) (#389). No benchmarks were run for this review. Where a row says "own", the number is the project's own measurement from that doc or from the brief, not from the literature.

**How to read the source tables.** Every row has a date (arXiv v1 submission unless noted), the claim, the number behind it, a link, and a "read" mark:

- **R**: results section read (numbers taken from the paper's tables).
- **A**: abstract page only. Only numbers stated in the abstract are used.
- **V**: vendor or self-reported (the authors sell or ship the thing measured). Treat as a claim, not a finding.
- **U**: unverified. Could not open, or seen only in a search snippet. Not used for any recommendation.

Some long papers were cut off when read (about the first 100k characters). For those, "not found" means "not found in the part read", not "the paper does not report it".

---

## What this changes for the design

Ranked by expected gain within the budget (15 ms, ~1 GB, no LLM in the query path). Details and caveats are in the numbered sections.

### Adopt

1. **Keep linear fusion at vector weight 0.7 where dense leads; use RRF or ~0.5 where BM25 and dense are balanced.** Dense-weighted interpolation at 0.6-0.7 is the transferable default when dense leads; RRF only wins when the two are balanced. Per-user (dense +0.09) fits 0.7. For the pooled corpus where BM25 leads, the paper gives no rule; ~0.5 or RRF is our extrapolation. *The Fusion Tax*, 2026-10-22 (R); 2604.03676, 2026-04-04 (R).
2. **Keep embeddinggemma-300m over jina-v5-nano and Qwen3-0.6B.** Baseline Recall@10 on the three conversational sets (LoCoMo / LongMemEval / REALTALK): embeddinggemma 64.8 / 91.9 / 58.5, jina-nano 58.4 / 88.7 / 52.5, Qwen3-0.6B 46.9 / 84.8 / 46.6. MTEB ranks them the other way. jina-nano is CC BY-NC. EmbeddingGemma 2's text path is not better (MTEB eng mean 68.46 vs 69.67). 2610.13277, 2026-10-09 (R); 2610.37364, 2026-10-27 (R).

### Test

3. **Token-level evidence rerank from embeddinggemma's own token states** (training-free, no second model): Recall@10 LoCoMo 64.8 → 76.1, LongMemEval 91.9 → 95.7. Index ~12x single-vector with 4-bit token states; the +5 ms was measured on GPU, so CPU cost is unknown. Targets our all-evidence weak spot. 2610.13277, 2026-10-09 (R).
4. **Supersession / current-state tracking.** Every system fails on facts that change: BEAM contradiction resolution often near zero; MemoryAgentBench multi-hop conflict ≤ ~7%; StateMemBench strongest baseline 0.15-0.21 current-state accuracy. BEAM 2025-10-31 (R); MemoryAgentBench (R); StateMemBench 2026-08-20 (A).
5. **Inline results and a literal-match tool.** On 116 LongMemEval questions inline grep beat inline vector for all 6 agent/model pairs (93.1 vs 75.9 for one), but it is one preprint, the authors disclaim generality, and the order flipped under added distractors. *Is Grep All You Need?*, 2026-05-14 (R).
6. **Route PPR to compositional queries only.** Graph+RRF Recall@10: 2Wiki 0.697 → 0.794, HotpotQA 0.851 → 0.867; graphs lose on plain fact lookup. SPRIG, 2026-02 (R); GraphRAG-Bench, 2025-06 (R).
7. **If late interaction stays, pool tokens to 20%:** keeps 95.7% nDCG@10, cuts the 4.5-12 GB cache 5x. Expect small gains over a strong single vector (LateOn 57.22 vs single-vector DenseOn 56.20 BEIR, V). 2603.22434, 2026-03-23 (R).
8. **harrier-oss-v1-270m (MIT)**: vendor MMTEB all-task mean 66.5 vs 61.2 for the embeddinggemma it compares against. No primary retrieval-only comparison found. Bing blog, 2026-04-07 (R, V).
9. **Rule-based temporal channel and write-time fact keys.** Hindsight fuses a rule-based temporal channel via RRF (R, V). WhenLoss: write-side loss dominates in 4 of 6 systems (A).

### Ignore

- **LLM-chosen per-query fusion weight (DAT):** needs an LLM per query; unstable on BRIGHT. 2503.23013 (R); 2604.03676 (R).
- **LLM-built knowledge graphs:** 38k-331k tokens per query vs 879 for vanilla RAG; lose on fact lookup. 2506.05690 (R).
- **Qwen3-0.6B, jina-v5-nano, EmbeddingGemma 2 as embedder:** see adopt 2.
- **Late chunking by default:** ±0.02 nDCG@10 for most models, −0.16 for BGE-M3. 2504.19754 (R); 2602.16974 (R).
- **Proposition-only indexing:** worst of six chunkers for all four models. 2602.16974 (R).
- **Cross-encoder in the default path:** own 213-308 ms; MICE cuts FLOPs only 2.5x. 2602.16299 (A).
- **LoCoMo end-to-end scores as targets:** 6.4% wrong gold answers; judge accepts 62.8% of vague wrong answers. LoCoMo audit (R).

---

## 1. Sparse vs dense vs hybrid

**Answer.** Hybrid still wins on average, but 2026 work shows it is not free: fusion hurts a sizable share of queries and can hurt strong dense models outright. The best LLM-free fusion is linear interpolation with a weight keyed to the corpus. How dense and BM25 degrade with index size is contested.

- Fusion with BM25 helps weak or mid dense models and hurts the strongest ones (BRIGHT: +3.5 to +4.9 for weak models, −2.0 and −2.9 for the two strongest).
- Even the best fusion ranks relevant documents below dense-only on 8-21% of queries. The "tax" is a per-query ranking effect, so averages hide it.
- RRF only beats dense-only when BM25 and dense are balanced. Where dense clearly leads, dense-weighted interpolation (α 0.6-0.7) is the transferable default.
- Fusion failure is weakly predictable within one corpus and does not transfer across corpora, so per-query learned weights are a poor bet without in-corpus training data.
- **Scaling is conflicting.** One study (end-to-end QA, Qwen3-Embedding-0.6B, 1,200-token chunks) has BM25 ahead of dense at every one of 28 corpus sizes, with the gap widening from 16.6 to 20.6 points. Another (evidence recall with near-miss distractors built to defeat lexical match) has dense ahead at every scale, and BM25's all-evidence recall falling to 0.03. Neither tests hybrid. Our own pooled 52k result (BM25 > dense) matches the first.
- The LIMIT paper gives a reason BM25 must stay: on combinatorial queries BM25 reaches Recall@100 93.6, single-vector models 3.3-18.9.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| The Fusion Tax (Chauhan, Agarwal; IEEE Access) | 2026-10-22 | Fusion hurts many queries; RRF worst when dense leads; α 0.6-0.7 default where dense leads by ≥0.04 nDCG | Below dense-only on 8-21% of queries; α 0.6-0.7 recommended. (Means over 7 BEIR sets derived from its Table V, not reported by the paper: BM25 0.463, dense 0.541, RRF 0.551, α=0.7 0.560) | https://arxiv.org/abs/2610.30612 | R |
| Are LLM-Based Retrievers Worth Their Cost? | 2026-04-04 | Linear fusion beats RRF; fusion hurts strong retrievers; DAT unstable; retrieval scores poorly calibrated for routing | BGE 13.7 → 17.2; ReasonIR 24.1 → 21.2 with fusion; DAT drops ReasonIR to 14.6 | https://arxiv.org/abs/2604.03676 | R |
| DAT: Dynamic Alpha Tuning | 2025-03 (v1) | LLM picks α per query | P@1 SQuAD: fixed hybrid 0.846, DAT (GPT-4o) 0.874 | https://arxiv.org/abs/2503.23013 | R |
| BM25 Wins at Scale | 2026-07-29 | BM25 ahead of dense at every corpus tier | Combined score: BM25 74.7 vs dense 58.1 (1,144 docs); 50.5 vs 29.9 (512k docs) | https://arxiv.org/abs/2607.26497 | R |
| Beyond the Needle's Illusion (EverMemBench-S) | 2026-01-28 | Dense ahead of BM25 at all scales under semantic interference; all-evidence recall collapses | SR@10 Qwen3-0.6B 0.897 → 0.644 (64K → 326M tokens); BM25 FR@10 0.358 → 0.030 | https://arxiv.org/abs/2601.20276 | R |
| On the Theoretical Limitations of Embedding-Based Retrieval (ICLR 2026) | 2025-08-28 | Single-vector dimension caps the top-k sets that can be returned | LIMIT Recall@100: BM25 93.6, GTE-ModernColBERT 54.8, best single-vector 18.9 | https://arxiv.org/abs/2508.21038 | R |
| Background: Curse of dense low-dim retrieval | 2020 | Dense degrades faster than sparse with index size | (2020; one-line background) | https://arxiv.org/abs/2012.14210 | U |

Evidence gaps: no 2025-26 study measures hybrid (not just its parts) as corpus size grows. The scaling studies disagree because they build distractors differently.

## 2. Small CPU embedders (≤ ~600M)

**Answer.** Nothing is clearly better than embeddinggemma-300m at similar cost for this use. On MTEB retrieval, jina-v5-nano (239M) is +3.1 and Qwen3-0.6B (596M) is +6.1, but on memory-style benchmarks the order flips and embeddinggemma leads. Quantization and Matryoshka results support the current 768-d + quantized-scan design; truncation below 512 costs real retrieval quality.

- MTEB(eng v2) retrieval: jina-v5-nano 58.8, embeddinggemma 55.7, Qwen3-0.6B 61.8, voyage-4-nano 52.3. These come from Jina's own table (a competitor's evaluation, V).
- On 8 retrieval sets (3 conversational: LoCoMo, LongMemEval, REALTALK; 5 document QA), Recall@10 mean: embeddinggemma 72.8, jina-v5-nano 71.4, Qwen3-0.6B 65.6, Qwen3-4B 62.5. On each conversational set embeddinggemma leads (LoCoMo 64.8 vs 58.4 vs 46.9). Larger was not better here.
- EmbeddingGemma 2 (744M multimodal, 271M text path): MTEB eng mean 68.46 vs v1 69.67; multilingual 61.36 vs 61.15. No text gain.
- harrier-oss-v1-270m (MIT, needs a query instruction): MMTEB all-task mean 66.5 vs 61.2 for embeddinggemma per Microsoft's post (V). No retrieval-only primary comparison found; an aggregator shows it below embeddinggemma on English retrieval (U). Unresolved; worth one run on our haystack.
- Matryoshka on embeddinggemma, retrieval (eng v2): 768 → 512 → 256 → 128 = 55.7 → 54.0 → 51.4 → 46.0. Supports staying at 768 or at most 512.
- Weight quantization (QAT) on embeddinggemma: int4 per-block loses 0.36 on the eng mean (69.67 → 69.31). An int4 query encoder is a cheap way to cut the 7.3 ms query-embed floor; untested here.
- Binary embeddings without rescoring: −1.9 to −3.1 retrieval points (jina-v5). The design's 1-bit → int8 → f32 rescoring already recovers this (own: recall@10 0.998 vs f32).
- No source gives CPU latency for these models on comparable hardware.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| EmbeddingGemma | 2025-09 (v3 2025-11-01) | Best sub-500M on MMTEB; robust to MRL and int4 | Retrieval eng v2 55.7 (768d), 46.0 (128d); int4 mean 69.31 vs 69.67 bf16 | https://arxiv.org/abs/2509.20354 | R, V |
| jina-embeddings-v5-text | 2026-02-17 | nano (239M) beats same-size models on MTEB | Retrieval eng v2: nano 58.8, embeddinggemma 55.7, Qwen3-0.6B 61.8; binary −1.9 (with GOR loss) | https://arxiv.org/abs/2602.15547 | R, V |
| jina-v5-text-nano model card | 2026 | License | CC BY-NC 4.0 | https://huggingface.co/jinaai/jina-embeddings-v5-text-nano | R |
| Beyond the Final Embedding (token-level evidence) | 2026-10-09 | embeddinggemma has the best baseline recall among small models on conversational sets | R@10 LoCoMo/LongMemEval/REALTALK: embeddinggemma 64.8/91.9/58.5, jina-nano 58.4/88.7/52.5, Qwen3-0.6B 46.9/84.8/46.6 (appendix Table 8) | https://arxiv.org/abs/2610.13277 | R |
| EmbeddingGemma 2 | 2026-10-27 | Multimodal successor; text roughly flat | MTEB eng mean 68.46 vs 69.67 (v1) | https://arxiv.org/abs/2610.37364 | R, V |
| harrier-oss-v1-270m | 2026-04-07 | Small MIT embedder | MMTEB mean 66.5; query instruction required | https://huggingface.co/microsoft/harrier-oss-v1-270m | R, V |

## 3. Second stage: late interaction, small rerankers, learned sparse

**Answer.** The literature has almost no CPU millisecond numbers, so the project's own table (storage-and-retrieval.md §6) remains the cost basis. On quality per millisecond:

- **Best candidate: token-level evidence from the embedder already in use** (see Q4). It is the only 2026 method measured on memory benchmarks with small models and needs no second model. Its +5 ms was measured on GPU; CPU cost is unknown.
- **Cached late interaction** (own: 1.8-8.6 ms top-50) gives modest gains over a strong single vector: LateOn 57.22 vs DenseOn 56.20 BEIR (same base). mxbai-edge-colbert-17m (48-d) matches ColBERTv2 (0.490 vs 0.488 BEIR) at a third of the memory. Pooling to 20% of tokens keeps ~96% of nDCG, so the cache problem (open question 4) has a known fix.
- **Small cross-encoders** stay out of the default path. The best small rerankers are 0.5-0.6B (jina-reranker-v3 61.94 BEIR, V), an order of magnitude past the budget on CPU. A 3.6M-parameter reranker distilled from a cross-encoder over fused dense+lexical features got close to a large cross-encoder on LongMemEval at 28x less cost, but it is a single-author, single-seed report.
- **Learned sparse, inference-free (doc-side only).** Query cost is a tokenizer plus a weight lookup, so it fits the budget; the cost is at write time (own: 35 ms per chunk for opensearch-v3). opensearch doc-v3-gte reports 0.546 BEIR (vendor card, no BM25 row on the card). Li-LSR beats SPLADE-v3-Doc by 1.8 nDCG@10 (abstract). No 2025-26 source tests it on conversational memory. Worth it only if #391 finds vocabulary mismatch.
- LLM-scale sparse models (LACONIC 1-8B) need a large query encoder; out of scope.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| mxbai-edge-colbert-v0 | 2025-10-16 | 17M ColBERT matches ColBERTv2 at lower cost | BEIR 0.490 vs 0.488; NanoBEIR CPU 487 s vs 1,540 s; 275 vs 732 MB per 10k docs | https://arxiv.org/abs/2510.14880 | R, V |
| LateOn model card | 2026 (no date on card) | Late interaction vs same-base single vector | BEIR 57.22 (LateOn) vs 56.20 (DenseOn) | https://huggingface.co/lightonai/LateOn | R, V |
| Training-free multi-vector compression | 2026-03-23 | Token pooling beats pruning | Hier. pooling at 20% tokens: nDCG@10 95.7%, R@100 98.1% retained; pruning at 50%: 92.4% | https://arxiv.org/abs/2603.22434 | R |
| WARP engine (SIGIR 2025) | 2025-01-29 | Faster multi-vector engine | 3x faster than PLAID, 41x vs XTR reference | https://arxiv.org/abs/2501.17788 | A |
| jina-reranker-v3 | 2025-09-29 | 0.6B listwise reranker | BEIR 61.94 | https://arxiv.org/abs/2509.25085 | A, V |
| MICE (EMNLP 2026) | 2026-02-18 | Cross-encoder with fewer interactions | Up to 2.5x fewer FLOPs | https://arxiv.org/abs/2602.16299 | A |
| ConvMemory | 2026-05-27 | 3.6M learned reranker for memory | Within 0.025 R@10 of mxbai-rerank-large on LongMemEval at ~28x lower cost; gap 0.081 under 1,000 distractors | https://arxiv.org/abs/2605.28062 | A |
| Li-LSR (inference-free LSR) | 2025-04-30 | Query encoding becomes a lookup | +1.8 nDCG@10 BEIR over SPLADE-v3-Doc | https://arxiv.org/abs/2505.01452 | A |
| opensearch doc-v3-gte card | 2025 | Inference-free sparse | BEIR 0.546 (v3-distill 0.517) | https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-doc-v3-gte | R, V |
| LACONIC (SIGIR 2026) | 2026-01 | Llama-based sparse | — | https://arxiv.org/abs/2601.01684 | U |

## 4. "Find all of them" queries and single-vector limits

**Answer.** All-evidence recall is a recognised, structural weakness of single-vector retrieval, and it gets worse with scale and near-miss distractors. What works without an LLM is thin: lexical match, multi-vector or token-level matching, and graph expansion for compositional queries. Rerankers help only partly.

- The gap is large and grows with distractors: Qwen3-8B any-evidence SR@10 0.682 vs all-evidence FR@10 0.304 at 326M tokens (gap 0.13 at 64K → 0.38). An 8B reranker lifts FR@10 only to 0.400.
- Theory: for fixed dimension some top-k sets cannot be returned by any query (LIMIT). A 2026 follow-up argues domain shift matters more than dimension and that fine-tuning single vectors causes heavy forgetting; a second shows query encoders can be hard to learn even when the geometry allows the answer. So "train a better single vector" is not the fix.
- **Token-level evidence** (reusing the embedder's contextual token vectors, query-token → memory-token matches aggregated per memory) is the most relevant 2026 result: +7.0 R@10 for embeddinggemma, +5.6 for jina-nano, +8.6 for Qwen3-0.6B, training-free, on 8 benchmarks including LongMemEval and LoCoMo.
- **Graph expansion** helps compositional sets (2Wiki +0.097 R@10 over RRF) and barely helps bridge-style sets (HotpotQA +0.016). Graph-only from query entities is weak (0.46 / 0.36), so it needs BM25/dense seeds, as the design already does.
- Diversity reranking (MMR) is reported in a 2026 snippet to underperform plain dense ranking for multi-hop evidence (U). Coverage-aware reranking (PACE) is LLM-coupled (A).
- LongMemEval's own finding (2024, background): adding extracted facts to keys helps multi-session questions most.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| Beyond the Needle's Illusion | 2026-01-28 | All-evidence recall far below any-evidence; reranker partly helps | Qwen3-8B FR@10 0.304 vs SR@10 0.682 at 326M; +Qwen3-Reranker-8B FR@10 0.400 | https://arxiv.org/abs/2601.20276 | R |
| LIMIT (ICLR 2026) | 2025-08-28 | Dimension caps returnable top-k sets | Recall@2: best single-vector 3.0, ColBERT 23.1, BM25 85.7 | https://arxiv.org/abs/2508.21038 | R |
| Beyond Dimensionality | 2026-03-31 | Domain shift, not dimension; fine-tuned single vectors forget more | MS MARCO R@10 drops by more than half after LIMIT fine-tuning | https://arxiv.org/abs/2603.29519 | A |
| Learning Query Encoders Can Be Hard | 2026-10-02 | Encoders fall short of the index's recall ceiling | Theoretical (exponential SQ lower bound) | https://arxiv.org/abs/2610.02749 | A |
| Beyond the Final Embedding | 2026-10-09 | Token-level evidence from the same embedder | embeddinggemma R@10 72.8 → 79.8 (8-set mean); LoCoMo 64.8 → 76.1; +5 ms on GPU (SQ4); 26 MiB vs 2.2 MiB index on LoCoMo (Qwen3-0.6B) | https://arxiv.org/abs/2610.13277 | R |
| SPRIG (CPU-only GraphRAG) | 2026-02 (ID; page shows 2025-12-27) | PPR over cheap co-occurrence graph | R@10 2Wiki: RRF 0.697, GraphRRF 0.794; HotpotQA 0.851 vs 0.867; 1.2-2x RRF latency. Appendix lists different 2Wiki BM25/dense values than the main table | https://arxiv.org/abs/2602.23372 | R |
| PACE | 2026-08-25 | Coverage-aware (submodular) reranking | No numbers in abstract | https://arxiv.org/abs/2608.25115 | A |

## 5. Agent memory: benchmarks, systems, critiques

**Answer.** Headline LongMemEval/LoCoMo numbers mostly measure the LLM pipeline (write-time extraction, prompts, reader), not retrieval. Few papers isolate retrieval. The benchmarks have known defects. Newer benchmarks (BEAM, MemoryAgentBench, StateMemBench, AMA-Bench) all find the same hole: tracking facts that change.

**Results and systems**
- Hindsight (Dec 2025, self-reported): LongMemEval-S 83.6 with a 20B open model vs 39.0 full-context on the same model (a 91.4 figure with a larger model was seen only in a snippet, U). Retrieval is four channels (dense, BM25, graph spreading activation, temporal) fused by RRF then a MiniLM-L6 cross-encoder: essentially this design plus a temporal channel. No retrieval-only ablation was found, so the gain cannot be split between retrieval and LLM-side fact extraction.
- Mem0 (Apr 2025, V): +26% relative LLM-judge score over OpenAI memory on LoCoMo; 91% lower p95 latency than full context. Zep's re-run (V) puts Zep at 75.14 vs Mem0-graph 68.44 and full-context 72.90. A full-context baseline beating the memory system is a recurring result.
- Long context beats a Mem0-style fact store on LongMemEval and LoCoMo (2603.04814, A); full context scores 70-82% vs Mem0 30-45% under 150 conversations (ConvoMem, A). Memory pays off on cost: break-even ~10 turns at 100k tokens.
- WhenLoss: write-side loss exceeds retrieval-side loss for 4 of 6 systems on LongMemEval (A). This points at what gets stored and how it is keyed, not at the ANN.
- Agent harness and result delivery matter as much as the retriever (Is Grep All You Need?, R): Opus moved 77-93% across harnesses with the same retrieval.

**Newer benchmarks**
- BEAM (ICLR 2026): 100 conversations, 128K-10M tokens. Turn-level RAG with bge-small beats vanilla long context in 15 of 16 model/length cells (the exception is Qwen2.5 at 128K); contradiction resolution is the worst ability, often near zero; event ordering 0.16-0.27.
- MemoryAgentBench: BM25 60.5 and HippoRAG-v2 65.1 on accurate retrieval vs long-context GPT-4.1-mini 71.8; all methods fail multi-hop conflict resolution (best ~7%). Commercial memory agents score low (Mem0 21.1, Zep 24.0, MemGPT 28.3).
- StateMemBench (AAAI-27): the strongest baselines reach 0.15-0.21 current-state accuracy. Of the wrapper's +32 to +67 points, a cost-matched control attributes +15 to +32 to state structure.
- AMA-Bench: on agent trajectories (tool calls, observations) memory systems fail mainly from "lossy similarity-based retrieval" (A).
- EverMemBench-S: see Q1/Q4. It scores evidence access separately from answers, which is the right protocol for a retrieval server.

**Critiques**
- LoCoMo audit: 99/1,540 gold answers wrong (6.4%), ceiling 93.57%; judge accepts 62.81% of vague wrong answers; category 5 (446 questions) unused by every published result; one vendor's score exceeds two category ceilings; a third party reproduced 38.38% vs a claimed 92.32%.
- Zep: LoCoMo conversations (16-26k tokens) are short enough for full context to win; no knowledge-update questions.
- Small categories: LoCoMo category sizes range 96-841, and 5-7 of 16 adjacent leaderboard pairs are statistically indistinguishable (audit).
- Practical consequence: report retrieval metrics (evidence_hit, evidence_hit_all) with a fixed reader, as #389 already plans; do not chase end-to-end LoCoMo numbers.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| Hindsight | 2025-12-14 | Structured memory with 4-channel RRF + cross-encoder | LongMemEval-S 83.6 vs 39.0 full-context (20B); multi-session 79.7 vs 21.1 | https://arxiv.org/abs/2512.12818 | R, V |
| Mem0 | 2025-04-28 | Extract/consolidate memory | +26% vs OpenAI (LoCoMo J); −91% p95 latency vs full context | https://arxiv.org/abs/2504.19413 | A, V |
| Zep: "Is Mem0 really SOTA?" | 2025-05-06 | Re-run of Mem0's comparison; LoCoMo critique | Zep 75.14, Mem0-graph 68.44, full-context 72.90 | https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/ | R, V |
| LoCoMo audit | 2026 (data verified Feb 2026) | Answer-key and judge defects | 6.4% wrong gold; judge accepts 62.81% vague-wrong | https://github.com/dial481/locomo-audit | R |
| WhenLoss | 2026-05-23 | Write-side loss dominates | 4 of 6 systems write-dominant (LongMemEval, 500 q) | https://arxiv.org/abs/2605.24579 | A |
| Fact memory vs long context | 2026-03-05 | Long context recalls more; memory cheaper | Break-even ~10 turns at 100k tokens | https://arxiv.org/abs/2603.04814 | A |
| ConvoMem | 2025-11-13 | Full context wins under ~150 conversations | 70-82% vs Mem0 30-45% | https://arxiv.org/abs/2511.10523 | A |
| BEAM (ICLR 2026) | 2025-10-31 | 10M-token benchmark | RAG 0.211-0.249 vs vanilla 0.104-0.133 at 10M; LIGHT +3.5 to +12.7% | https://arxiv.org/abs/2510.27246 | R |
| MemoryAgentBench | 2025-07 (v3 2026-03-17) | Four competencies | Conflict resolution multi-hop ≤ ~7%; BM25 60.5 on accurate retrieval | https://arxiv.org/abs/2507.05257 | R |
| StateMemBench | 2026-08-20 | Systems fail to track current state | 0.205 → 0.363 with state-first method; wrapper +32 to +67 | https://arxiv.org/abs/2608.19652 | A |
| AMA-Bench | 2026-02-26 | Agent-trajectory memory | AMA-Agent 57.22%, +11.16 over best baseline | https://arxiv.org/abs/2602.22769 | A |
| Is Grep All You Need? | 2026-05-14 | Inline lexical beats inline vector on LongMemEval | Codex/GPT-5.4: grep 93.1 vs vector 75.9 | https://arxiv.org/abs/2605.15184 | R |
| LongMemEval | 2024-10 (v2 2025-03-04) | Background: granularity, key expansion, time-aware queries | Turn K=V+fact R@5 0.644 vs 0.582 | https://arxiv.org/abs/2410.10813 | R |
| Letta: filesystem on LoCoMo | 2025-08-12 | File tools alone score 74.0 on LoCoMo | (page returned 403) | https://www.letta.com/blog/benchmarking-ai-agent-memory | U |
| Vendor LongMemEval claims (Exabase 96.4, Redis 86.5, TiMem 76.88) | 2026 | — | — | (search snippets only) | U |

## 6. Graph-augmented retrieval

**Answer.** Graphs help multi-hop and summary-type questions and hurt simple fact lookup. Cost is dominated by LLM graph construction, which this design avoids (wikilinks). What remains is query latency and routing.

- GraphRAG-Bench: HippoRAG2 +10.5 on complex reasoning; HippoRAG (the read did not say which version) evidence recall 87.9% vs 64.5% for RAG; on fact retrieval RAG's evidence recall is 83.2% vs HippoRAG2's 70.3%. Paper read was truncated. MS-GraphRAG loses up to 26 points on a medical set.
- HippoRAG 2: +2.8 F1 average over NV-Embed-v2 (59.8 vs 57.0), mostly from 2Wiki (+9.5); near zero on NQ/PopQA/HotpotQA. Its ablation shows passage nodes in the graph matter (87.1 → 81.0 without). It uses one LLM extraction per passage at write time and one LLM filter per query.
- SPRIG (no LLM, CPU): graph helps 2Wiki clearly, HotpotQA marginally; 1.2-2x the latency of RRF.
- Token cost per query: vanilla RAG 879, HippoRAG2 1,008, MS-GraphRAG local 38,707, global 331,375.
- Evidence gap: no 2025-26 paper tests PPR over human-written note links (wikilinks) rather than extracted entities. The design's own PPR numbers are the only evidence for that graph type.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| HippoRAG 2 (ICML 2025) | 2025-02-20 | PPR over passage+phrase graph | F1 59.8 vs 57.0; 2Wiki 71.0 vs 61.5; R@5 78.2 vs 73.4 | https://arxiv.org/abs/2502.14802 | R |
| When to use Graphs in RAG (ICLR 2026) | 2025-06 | Graphs win reasoning/summary, lose fact retrieval | +10.5 reasoning (HippoRAG2); fact evidence recall 70.3 vs 83.2 | https://arxiv.org/abs/2506.05690 | R |
| SPRIG | 2026-02 | CPU-only PPR graph | see Q4 table | https://arxiv.org/abs/2602.23372 | R |
| EffiRAG | 2026-09-16 | Use the graph only to locate source passages | −57% cost vs LightRAG; no naive-RAG baseline | https://arxiv.org/abs/2609.18099 | A |
| BM25 Wins at Scale | 2026-07-29 | Graph RAG hits construction limits before deployment scale | (qualitative) | https://arxiv.org/abs/2607.26497 | R |

## 7. Chunking and context

**Answer.** Evidence is thin for our case: nothing read tests turn-level chunks of conversations or short notes. On document corpora, structure-based chunks (paragraph) are as good as anything, late chunking is model-dependent and small, and LLM context-prefixing helps at a write-time cost. LongMemEval's own table (2024) has session values above round values at recall@5 (0.706 vs 0.582), so finer is not automatically better.

- Pre-embedding, paragraph/fixed chunks are best or tied for all four models; propositions are worst (e.g. 0.389 vs 0.495 nDCG@10 for Jina-v3).
- Late (contextualized) chunking: +0.00 to +0.02 for most models; rescues propositions (+0.05 to +0.09); hurts semantic chunking; can collapse BGE-M3 (0.225 → 0.067) and Stella on MS MARCO (−0.127). It also degrades in-document retrieval.
- LLM-written chunk context (2024 background: −35% to −49% top-20 failure; 2025 replication on a small NFCorpus subset: 0.308 vs 0.291 nDCG@10) is a write-time option, not a query-time cost.
- Contextual-embedding models (pplx-embed-v2-context 0.6B, voyage-context-4) are new in 2026; vendor-only numbers, not opened or numbers not given.
- LongMemEval (background): keep raw text as the value, add extracted facts to the key; fact-only values hurt.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| Beyond Chunk-Then-Embed (reproduction) | 2026-02-19 | Structure-based chunking best; contextualized helps in-corpus only | Jina-v3 paragraph 0.4948 / 0.4949 (pre / late); proposition 0.3888 / 0.4785 | https://arxiv.org/abs/2602.16974 | R |
| Merola and Singh, late chunking vs contextual retrieval | 2025-04 | Late chunking model-dependent; contextual + fusion best but costly | BGE-M3 0.225 → 0.067; Jina-v3 contextual 0.308 vs 0.291 | https://arxiv.org/abs/2504.19754 | R |
| 36 chunking strategies | 2026-03-07 | Paragraph grouping best; fixed char worst | nDCG@5 ~0.459 vs < 0.244 | https://arxiv.org/abs/2603.06976 | A |
| ConTEB / InSeNT | 2025-05-30 | Context-dependent retrieval benchmark | No numbers in abstract | https://arxiv.org/abs/2505.24782 | A |
| Contextual Embeddings Beyond the Gold Chunk | 2026-10-28 | pplx-embed-v2-context (0.6B, 9B) | No numbers in abstract | https://arxiv.org/abs/2610.38854 | A, V |
| Anthropic: Contextual Retrieval | 2024-09-19 | Background: LLM chunk context | Top-20 failure −49% (emb + BM25), −67% with rerank | https://www.anthropic.com/news/contextual-retrieval | R, V |

## 8. What 2026 work raises that this design does not consider

1. **State and supersession.** The strongest consistent 2026 finding: every system fails on facts that change (BEAM, MemoryAgentBench, StateMemBench, Memora (U)). The design ranks by relevance only. A cheap start: a `supersedes` relation or valid-from/valid-to on events, and a rank rule that prefers the current version while keeping the old one retrievable.
2. **Token-level matching from the existing embedder.** Not late interaction with a second model, but the same forward pass's token states (Q4). Targets the all-evidence weak spot directly.
3. **Result delivery shape.** Inline results vs file pointers changed accuracy by up to 38 points with the same retriever (Is Grep All You Need?). The MCP response format is part of retrieval quality.
4. **Exact/regex lexical access.** LongMemEval answers hinge on literal spans (dates, counts, names). BM25 with stemming is not the same as literal match; a literal-match tool or phrase query is cheap.
5. **Score calibration for routing and abstention.** Retrieval scores are poorly calibrated across model families (2604.03676), and LoCoMo's unused adversarial category shows abstention is untested. Any router (#390) or "nothing relevant" signal needs calibration on our own data, not raw cosine thresholds.
6. **Agent-trajectory memory.** AMA-Bench shows tool-call/observation memory behaves differently from chat memory. If agents store tool traces, test on that, not only on LongMemEval.
7. **Near-miss distractors.** EverMemBench-S style hard negatives (semantically close, wrong) are what breaks both dense and BM25 at scale. A conformance set should include them, especially for team/pooled corpora.
8. **Small-corpus regime.** Below ~150 conversations full context beats retrieval-based memory (ConvoMem, A). For tiny namespaces, a "return everything under N tokens" path may beat any ranking. Cheap to test.

| Paper | Date | Claim | Number | Link | Read |
|---|---|---|---|---|---|
| Memora | 2026-04 | Forgetting-aware accuracy; agents reuse stale memories | — | arXiv ID not confirmed (search snippet) | U |
| LoCoMo-Plus | 2026-02 | Cue and trigger semantically disconnected | — | arXiv ID not confirmed (search snippet) | U |

---

## Where evidence is thin or conflicting

- **Dense vs BM25 at scale**: two 2026 studies disagree in direction; distractor construction drives the result.
- **CPU latency**: almost no 2025-26 paper reports CPU milliseconds for rerankers, late interaction or small embedders. Use the project's own numbers.
- **Retrieval vs LLM-side gains in memory systems**: no system paper found that ablates retrieval with a fixed reader except WhenLoss (abstract only). End-to-end scores mix the two.
- **Small-model rankings**: MTEB order and memory-benchmark order disagree, and one of the two sources for small-model MTEB numbers is a competitor's paper.
- **Vendor-only**: EmbeddingGemma 2, jina-v5, harrier, LateOn, opensearch v3, Hindsight, Mem0, Zep numbers are self-reported.

## Not verified

Letta filesystem blog (403); BEAM's and Mem0's blog-reported larger gains; LACONIC, SAE-SPLADE, AdaSparse, "Learn to Pool", LinearRAG, KET-RAG, Memora, LoCoMo-Plus, EvolMem (not opened); voyage-context-4 and Situated Embeddings (search snippets only); vendor LongMemEval scores (Exabase, Redis, TiMem); harrier vs embeddinggemma retrieval (aggregator only); MMR-hurts-multi-hop claim (snippet only); Qwen3-Embedding paper itself (numbers here are from third-party tables); Hindsight's 91.4; LongMemEval's venue.
