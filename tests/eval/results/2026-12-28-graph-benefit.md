# Does graph expansion help retrieval? Multi-hop benchmarks (#389, 2026-12-28)

Question: so far only the cost of graph expansion is measured (`bench_graph.py`). Does expansion over links a
person would write help retrieval on the standard multi-hop benchmarks, does it hurt plain fact lookup, does
production's gate tell the two apart, and which kind of link matters?
Script: `tests/eval/design/graph_benefit.py` (`links-hotpot`, `links-2wiki`, `prep`, `embed`, `score --check`).
Retrieval only, no LLM calls. Intervals are paired 95% (1.96 SE) over the 1,000 questions of each dataset.

## Verdict

All@10 = every gold passage in the returned top 10; deltas are paired against hybrid. "PPR" is production's
`memory_recall` expansion, "gate" is production's `_ASKS_VIA`. Mention edges on MuSiQue are `mention-one` (one
passage per title, as a wikilink resolves); NQ and PopQA lookup metrics are in the notes under the table.

| dataset | BM25 | dense | hybrid | + PPR always, hyperlink | + PPR always, mention | + PPR gated, mention | + 1-hop always, mention |
|---|---|---|---|---|---|---|---|
| HotpotQA | 0.723 | 0.868 | 0.879 | 0.966 (+0.087 ±0.020) | 0.924 (+0.045 ±0.018) | 0.905 (+0.026 ±0.011) | 0.941 (+0.062 ±0.016) |
| 2Wiki | 0.396 | 0.483 | 0.485 | 0.913 (+0.428 ±0.031) | 0.884 (+0.399 ±0.031) | 0.564 (+0.079 ±0.017) | 0.893 (+0.408 ±0.031) |
| MuSiQue | 0.159 | 0.337 | 0.350 | n/a | 0.378 (+0.028 ±0.026) | 0.355 (+0.005 ±0.017) | 0.423 (+0.073 ±0.020) |
| PopQA* | 0.006 | 0.053 | 0.049 | n/a | 0.412 (+0.363 ±0.031) | 0.049 (+0.000) | 0.417 (+0.368 ±0.031) |
| NQ** | 0.589 | 0.799 | 0.823 | n/a | 0.642 (-0.181 ±0.028) | 0.818 (-0.005 ±0.004) | 0.755 (-0.068 ±0.018) |

\* PopQA's gold is the subject's page plus the answer's own page ("Politician"), and the subject's page links to
it, so all@10 rewards a hop. Lookup is subject@k: is the subject's page returned.
\** NQ's gold is every passage holding the answer (median 3), so all@10 falls when a redundant copy is displaced.
Lookup is any@k: is at least one returned.

1. **Does expansion help multi-hop? Yes on HotpotQA and 2Wiki; on MuSiQue only 1-hop clearly does.**
   - HotpotQA: PPR +0.087 ±0.020 all@10 with hyperlinks, +0.045 ±0.018 with mentions.
   - 2Wiki: +0.43 ±0.03 and +0.40 ±0.03. Hybrid misses the second hop ("Lothair II's mother" -> her page), and the
     first passage links straight to it.
   - MuSiQue: PPR +0.028 ±0.026 (not significant), R@10 +0.004 ±0.013; 1-hop +0.073 ±0.020. With every
     repeated-title passage linked (`mention`), PPR was -0.015 ±0.029 all@10 and -0.029 ±0.015 R@10: the fan-out
     to 28 "New York City" passages, not the links, caused the harm (`mention-one - mention` +0.043 ±0.017).
   - The closed corpora flatter the graph (see "The graphs"), so read the HotpotQA and 2Wiki gains as near an
     upper bound.
2. **Does it hurt the single-hop control? Slightly, on lookup; a lot on redundant evidence.**
   - NQ, PPR always: any@5 -0.016 ±0.012, any@10 -0.014 ±0.008 (`mention-one`: -0.014 ±0.009, -0.007 ±0.006).
     It costs all@10 -0.181 ±0.028 and R@10 -0.080 ±0.013: it adds up to 10 neighbours at up to 0.85 x the top score
     and they push other answer-bearing passages out. 1-hop: any@10 -0.002 ±0.003, all@10 -0.068 ±0.018.
   - PopQA, PPR always: subject@5 -0.020 ±0.009, subject@10 -0.001 ±0.002. 1-hop: subject@5 +0.000.
3. **Does the gate separate them? Only by firing rarely, not by spotting multi-hop.**
   - It fires on 18.5% of HotpotQA, 11.5% of 2Wiki, 56.4% of MuSiQue, 0% of PopQA and 4.6% of NQ questions.
   - It does protect NQ: gated all@10 -0.005 ±0.004 against -0.181 always-on.
   - It leaves most of the gain behind. On 2Wiki the 88.5% it skips still gain +0.385 ±0.032 from PPR (hyperlinks),
     so gated is +0.087 against +0.428 always-on. On HotpotQA it keeps +0.037 of +0.087.
   - On MuSiQue the questions it fires on gain no more than the rest (fired +0.009 ±0.031, not fired +0.053 ±0.045).
   - `classify_query` has no graph branch. It routes 46-95% of each dataset to SEMANTIC (PopQA 46%, HotpotQA 62%,
     MuSiQue 86%, NQ 88%, 2Wiki 95%) and nearly all the rest to HYBRID, so it does not separate them either.
4. **Which edge variant matters? Real hyperlinks beat title mentions, but mentions carry most of the gain; links
   that fan out to many same-titled passages hurt.**
   - Paired, PPR always, hyperlink - mention: HotpotQA all@10 +0.042 ±0.014 (R@10 +0.021 ±0.007). 2Wiki +0.029
     ±0.018 (R@10 +0.011 ±0.008).
   - Mentions recover about half of the hyperlink gain on HotpotQA and 93% on 2Wiki.
   - One target per title beats all same-titled targets on MuSiQue (+0.043 ±0.017 all@10). On NQ the gap is within
     noise (+0.009 ±0.023 all@10, +0.024 ±0.011 R@10).

**Cost.**
- PPR on a resident graph adds 0.2-1.7 ms p50 per query in Python. Today's `SqliteGraphStore.ppr_search`, which
  reloads the graph on every call, takes 37-64 ms p50 on these graphs.
- `expand_with_graph` rebuilds its link index on every call: 1.5-10 ms p50, up to 44 ms p95.
- Tokens in the top 10 barely move on HotpotQA, 2Wiki and NQ. PPR adds about 210-230 on MuSiQue and about 500 on
  PopQA, where the added passages run longer.
- The gated arm's mean cost is the fire rate x the per-run cost.

**What this was not able to check.**
- Expansion over a corpus where every link resolves (a full-Wikipedia dilution run), so the closed-corpus upper
  bound is stated, not measured.
- Hyperlinks for MuSiQue, PopQA and NQ, which ship none.
- Answer accuracy (no LLM).
- A gate tuned for this. The finding is only that `_ASKS_VIA` is not one.

## Data

- **Benchmarks.** The HippoRAG 2 release, `osunlp/HippoRAG_2` on Hugging Face, pinned at revision `5ec05b38`.
  These are the 1,000-question subsets with one pooled passage corpus per dataset, as used in the HippoRAG papers.
  The Hugging Face card declares no licence. The data licences come from each source: HotpotQA CC BY-SA 4.0 (its
  site), 2WikiMultiHopQA Apache-2.0, MuSiQue CC BY 4.0, PopQA MIT (repo licences). NQ CC BY-SA 3.0 (its Hugging Face
  card); `nq_rear` is HippoRAG's reformatting.

  | dataset | role | questions | passages | gold passages per question |
  |---|---|---|---|---|
  | HotpotQA | multi-hop | 1,000 | 9,811 | 2 |
  | 2WikiMultiHopQA | multi-hop | 1,000 | 6,119 | 2-4 (median 2) |
  | MuSiQue | multi-hop | 1,000 | 11,656 | 2-4 (median 2) |
  | PopQA | single-hop control | 1,000 | 8,676 | 2: the subject's page and the answer's page |
  | NQ (`nq_rear`) | single-hop control | 1,000 | 9,633 | 1-10 (median 3): every passage holding the answer |

  Gold is `supporting_facts` titles for HotpotQA and 2Wiki (titles are unique there, asserted) and
  `is_supporting` paragraphs matched on title + text for the rest. Every gold passage resolves to a corpus row.
- **Passages.** One passage = one note = one chunk. The text is `"{title}\n{text}"` for BM25, dense and token
  counts. Embedded with today's default model through `embed_chunks` (`title=""`, as `embed_corpus.py`) and
  `embed_query`. 45,895 passages at about 38/s on CPU. `alaya` is imported from this branch's `src/` (asserted).
- **Edges, no LLM.**
  - *hyperlink*: real Wikipedia links.
    - HotpotQA: `text_with_links` from its 2017-10-01 abstracts dump. The official host refused connections, so
      this is a third-party Hugging Face mirror (`LovinYou/enwiki-20171001-pages-meta-current-withlinks-abstracts`,
      revision `dd869945`), streamed and filtered without storing it. 9,811 of 9,811 corpus titles were found.
    - 2Wiki: its own `para_with_hyperlink.zip` (1,900,740,270 bytes, `unzip -t` clean), read inside the zip. A
      link resolves by Wikipedia article id first, so redirects resolve, then by title. 6,119 of 6,119 found.
    - HotpotQA links resolve by title only (first letter case-insensitive, `#fragment` dropped); redirects do not.
    - MuSiQue, PopQA and NQ ship no hyperlinks, so this variant does not apply to them.
  - *mention* (the wikilink analogue): passage A links to B when A's text, not its title, contains B's exact
    title, case-sensitive, on word boundaries. A title shared by several passages links to all of them. Passages
    that share a title are one article and never link to each other. A title with a parenthetical ("Chris Evans
    (actor)") almost never appears verbatim, so those 739-1,554 titles per corpus are nearly unreachable.

### The graphs

Degree is undirected distinct neighbours. "Gold pair linked" counts questions where at least two of the gold
passages are directly linked, which is the case graph expansion can fix in one hop.

| dataset | edges | directed edges | isolated % | mean deg | p50 | p90 | p99 | max | questions with a gold pair linked |
|---|---|---|---|---|---|---|---|---|---|
| HotpotQA | hyperlink | 5,026 | 49.5 | 0.93 | 1 | 2 | 8 | 29 | 812 |
| HotpotQA | mention | 5,098 | 50.4 | 0.98 | 0 | 2 | 8 | 347 | 597 |
| 2Wiki | hyperlink | 2,200 | 56.0 | 0.65 | 0 | 2 | 4 | 10 | 690 |
| 2Wiki | mention | 2,313 | 54.8 | 0.71 | 0 | 2 | 5 | 81 | 673 |
| MuSiQue | mention | 36,040 | 34.5 | 6.11 | 1 | 14 | 72 | 1,467 | 371 |
| PopQA | mention | 8,148 | 28.4 | 1.87 | 1 | 3 | 15 | 421 | 308 |
| NQ | mention | 43,422 | 19.1 | 8.79 | 4 | 16 | 63 | 1,016 | 444 |
| MuSiQue | mention-one | 11,875 | 38.1 | 2.03 | 1 | 3 | 21 | 1,447 | 252 |
| NQ | mention-one | 14,862 | 26.1 | 3.04 | 1 | 5 | 26 | 1,008 | 339 |

Titles repeat in MuSiQue (9,838 titles for 11,656 passages), NQ (4,986 for 9,633) and PopQA (8,350 for 8,676).
82% of MuSiQue's and 85% of NQ's mention edges point at a repeated title, because `mention` links to every passage
carrying it. A wikilink names one note, so `mention-one` keeps one target per title: the last passage, which is
the one production's title index (`_note_index`, `_build_link_index`) keeps. PopQA has no mention edge to a
repeated title, so it has no `mention-one`.

**These corpora flatter the graph.** Each corpus is pooled from the questions' own gold and distractor passages,
so a link resolves only when it lands on another question's passage. Only 5,026 of 74,126 hyperlinks out of
HotpotQA passages (6.8%), and 2,200 of 35,178 out of 2Wiki passages (6.3%), land in the corpus. What survives
points disproportionately at gold: 69-81% of HotpotQA and 2Wiki questions have a directly linked gold pair, while
a typical passage has about one neighbour. In a vault where every link resolves, a gold note would have 7-8
neighbours to choose among, not one, so read the HotpotQA and 2Wiki gains as near an upper bound.

## Arms

- **BM25** (bm25s, `audit_fusion.bm25_matrix`), **dense** (cosine), **hybrid**: min-max fusion, vector weight
  0.7, each list normalised over its own top 80 and a missing score counts 0 (`audit_fusion.lin_top`, asserted
  equal). That is what `hybrid_search` does through LanceDB's `LinearCombinationReranker` (min-max per list over
  `candidate_limit` = 80 for these limits), so the scores the merge sees have production's [0, 1] scale.
  `single_user.py` uses depth 50.
- **hybrid + PPR always**: production's `expand_with_bitemporal_graph` (the `memory_recall` path), run verbatim
  on the top-20 hybrid pool with scores (`get_memory_context`'s pool), then cut to 10. It seeds PPR from the
  **top two** hits weighted by score, boosts pool hits by 0.45 x top x normalised PPR, and adds up to 10 new notes
  at 0.85 x top x (PPR / top PPR)^0.25 with their text.
- **hybrid + PPR gated**: the same, only when production's gate fires, plain hybrid otherwise.
- **hybrid + 1-hop always**: production's `expand_with_graph` (the `vault_search` path, `graph_expand=True`), run
  verbatim on the hybrid top 10, then cut to 10. It adds 1-hop in- and out-links at 0.5 x the parent's score.
- **What differs from production.**
  - The PPR `graph_store` is a resident CSR (`bench_graph.Csr`) with `ppr_search`'s semantics (restart mass from
    seed weights, bidirectional edges, damping 0.85, 20 iterations, tol 1e-6, seeds excluded, note nodes only).
    Against a real `SqliteGraphStore` built through `upsert_note_graph` from the same links, the top 10 matched
    on 100 of 100 queries for both hyperlink graphs. The check covers the hyperlink graphs only; the mention graphs
    with repeated titles would resolve differently in SQLite, where a title maps to one note.
  - `seed_terms` seed entity and tag nodes, and a passage graph has none, so they do nothing here.
  - `_weigh_memory` and `_prefer_newer` are skipped (no memory types or dates on passages). The note excerpt
    loader is patched to return the passage (production reads the file and strips frontmatter).
  - The 1-hop arm's link index is keyed by passage id. Keyed by title, as production does, it keeps one passage
    per repeated title and would run on a different graph from the PPR arms.
  - Production's `expand_with_graph` returns `text: ""` for the notes it adds: path and title only. Its token
    column counts the passage text anyway, since an agent must open the note to use it.
- **Gate.** The brief named `router.classify_query`, but it has no graph branch: it only picks keyword, semantic,
  hybrid or temporal retrieval. The gate that turns PPR on is `_ASKS_VIA` in `src/alaya/tools/memory.py` (used
  when `memory_recall`'s `graph_expand` is None), so that is the gated arm. `classify_query`'s mix is reported too.
- **Tokens**: tiktoken `o200k_base` over the returned top 10. **Added ms**: wall time of the expansion call per
  query, Python (NumPy/SciPy), resident graph, on the shared laptop.

## Results

Full tables, as printed by `score --check` (`$ALAYA_DESIGN_WORK/graph-benefit/derived/score.md`). In each table,
"expansion ms" for a gated row is the per-run cost when it fires.

### hotpotqa: 1000 questions, 9,811 passages (scored in 15 s)

| arm | R@5 | R@5 vs hybrid | R@10 | R@10 vs hybrid | all@10 | all@10 vs hybrid | tokens top-10 | expansion ms p50 / p95 (Python) |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.721 | -0.153 ±0.017 | 0.857 | -0.082 ±0.013 | 0.723 | -0.156 ±0.024 | 1,217 |  |
| dense | 0.87 | -0.004 ±0.009 | 0.931 | -0.007 ±0.007 | 0.868 | -0.011 ±0.013 | 1,259 |  |
| hybrid | 0.874 | +0.000 ±0.000 | 0.939 | +0.000 ±0.000 | 0.879 | +0.000 ±0.000 | 1,242 |  |
| hybrid + PPR always (mention) | 0.895 | +0.021 ±0.014 | 0.961 | +0.022 ±0.009 | 0.924 | +0.045 ±0.018 | 1,230 | 0.39 / 0.53 |
| hybrid + PPR gated (mention) | 0.891 | +0.018 ±0.007 | 0.952 | +0.013 ±0.005 | 0.905 | +0.026 ±0.011 | 1,239 | 0.39 / 0.53 |
| hybrid + 1-hop always (mention) | 0.893 | +0.019 ±0.007 | 0.969 | +0.030 ±0.008 | 0.941 | +0.062 ±0.016 | 1,237 | 3.35 / 30.68 |
| hybrid + PPR always (hyperlink) | 0.928 | +0.054 ±0.016 | 0.982 | +0.043 ±0.010 | 0.966 | +0.087 ±0.020 | 1,237 | 0.41 / 0.48 |
| hybrid + PPR gated (hyperlink) | 0.902 | +0.029 ±0.008 | 0.957 | +0.018 ±0.006 | 0.916 | +0.037 ±0.012 | 1,240 | 0.41 / 0.48 |
| hybrid + 1-hop always (hyperlink) | 0.906 | +0.033 ±0.009 | 0.986 | +0.048 ±0.010 | 0.974 | +0.095 ±0.019 | 1,242 | 3.16 / 30.49 |

### hotpotqa: gate split (``_ASKS_VIA`` fires on 18.5%; classify_query: HYBRID 378, SEMANTIC 618, TEMPORAL 4) and edge variants

| edges | subset | n | hybrid all@10 | paired delta |
|---|---|---|---|---|
| mention | gate fired: PPR always - hybrid, all@10 | 185 | 0.768 | +0.141 ±0.055 |
| mention | gate not fired: PPR always - hybrid, all@10 | 815 | 0.904 | +0.023 ±0.018 |
| hyperlink | gate fired: PPR always - hybrid, all@10 | 185 | 0.768 | +0.200 ±0.062 |
| hyperlink | gate not fired: PPR always - hybrid, all@10 | 815 | 0.904 | +0.061 ±0.020 |
| hyperlink - mention | all questions, PPR always, all@10 | 1000 |  | +0.042 ±0.014 |
| hyperlink - mention | all questions, PPR always, r@10 | 1000 |  | +0.021 ±0.007 |

### 2wikimultihopqa: 1000 questions, 6,119 passages (scored in 7 s)

| arm | R@5 | R@5 vs hybrid | R@10 | R@10 vs hybrid | all@10 | all@10 vs hybrid | tokens top-10 | expansion ms p50 / p95 (Python) |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.652 | -0.070 ±0.012 | 0.703 | -0.053 ±0.010 | 0.396 | -0.089 ±0.019 | 1,063 |  |
| dense | 0.719 | -0.004 ±0.006 | 0.753 | -0.003 ±0.005 | 0.483 | -0.002 ±0.010 | 1,383 |  |
| hybrid | 0.723 | +0.000 ±0.000 | 0.757 | +0.000 ±0.000 | 0.485 | +0.000 ±0.000 | 1,322 |  |
| hybrid + PPR always (mention) | 0.921 | +0.198 ±0.016 | 0.958 | +0.201 ±0.015 | 0.884 | +0.399 ±0.031 | 1,339 | 0.22 / 0.27 |
| hybrid + PPR gated (mention) | 0.758 | +0.035 ±0.007 | 0.798 | +0.041 ±0.008 | 0.564 | +0.079 ±0.017 | 1,310 | 0.22 / 0.27 |
| hybrid + 1-hop always (mention) | 0.885 | +0.162 ±0.014 | 0.957 | +0.201 ±0.015 | 0.892 | +0.407 ±0.031 | 1,348 | 1.62 / 26.10 |
| hybrid + PPR always (hyperlink) | 0.94 | +0.217 ±0.015 | 0.969 | +0.212 ±0.015 | 0.913 | +0.428 ±0.031 | 1,340 | 0.21 / 0.28 |
| hybrid + PPR gated (hyperlink) | 0.761 | +0.038 ±0.008 | 0.799 | +0.043 ±0.008 | 0.572 | +0.087 ±0.018 | 1,312 | 0.21 / 0.28 |
| hybrid + 1-hop always (hyperlink) | 0.893 | +0.170 ±0.014 | 0.968 | +0.211 ±0.015 | 0.92 | +0.435 ±0.031 | 1,351 | 1.51 / 1.92 |

### 2wikimultihopqa: gate split (``_ASKS_VIA`` fires on 11.5%; classify_query: HYBRID 28, SEMANTIC 954, TEMPORAL 18) and edge variants

| edges | subset | n | hybrid all@10 | paired delta |
|---|---|---|---|---|
| mention | gate fired: PPR always - hybrid, all@10 | 115 | 0.0435 | +0.687 ±0.089 |
| mention | gate not fired: PPR always - hybrid, all@10 | 885 | 0.542 | +0.362 ±0.032 |
| hyperlink | gate fired: PPR always - hybrid, all@10 | 115 | 0.0435 | +0.757 ±0.082 |
| hyperlink | gate not fired: PPR always - hybrid, all@10 | 885 | 0.542 | +0.385 ±0.032 |
| hyperlink - mention | all questions, PPR always, all@10 | 1000 |  | +0.029 ±0.018 |
| hyperlink - mention | all questions, PPR always, r@10 | 1000 |  | +0.011 ±0.008 |

### musique: 1000 questions, 11,656 passages (scored in 25 s)

| arm | R@5 | R@5 vs hybrid | R@10 | R@10 vs hybrid | all@10 | all@10 vs hybrid | tokens top-10 | expansion ms p50 / p95 (Python) |
|---|---|---|---|---|---|---|---|---|
| BM25 | 0.439 | -0.154 ±0.016 | 0.512 | -0.163 ±0.017 | 0.159 | -0.191 ±0.026 | 1,163 |  |
| dense | 0.576 | -0.017 ±0.010 | 0.663 | -0.012 ±0.008 | 0.337 | -0.013 ±0.016 | 1,280 |  |
| hybrid | 0.593 | +0.000 ±0.000 | 0.675 | +0.000 ±0.000 | 0.35 | +0.000 ±0.000 | 1,264 |  |
| hybrid + PPR always (mention) | 0.56 | -0.033 ±0.015 | 0.646 | -0.029 ±0.015 | 0.335 | -0.015 ±0.029 | 1,498 | 1.50 / 1.59 |
| hybrid + PPR gated (mention) | 0.565 | -0.028 ±0.011 | 0.647 | -0.028 ±0.011 | 0.327 | -0.023 ±0.020 | 1,390 | 1.50 / 1.59 |
| hybrid + 1-hop always (mention) | 0.612 | +0.019 ±0.009 | 0.705 | +0.029 ±0.010 | 0.41 | +0.060 ±0.022 | 1,340 | 8.77 / 44.06 |
| hybrid + PPR always (mention-one) | 0.587 | -0.006 ±0.013 | 0.679 | +0.004 ±0.013 | 0.378 | +0.028 ±0.026 | 1,477 | 1.01 / 1.09 |
| hybrid + PPR gated (mention-one) | 0.58 | -0.013 ±0.009 | 0.67 | -0.006 ±0.009 | 0.355 | +0.005 ±0.017 | 1,375 | 1.01 / 1.09 |
| hybrid + 1-hop always (mention-one) | 0.624 | +0.031 ±0.009 | 0.713 | +0.038 ±0.010 | 0.423 | +0.073 ±0.020 | 1,317 | 4.76 / 39.59 |

### musique: gate split (``_ASKS_VIA`` fires on 56.4%; classify_query: HYBRID 134, SEMANTIC 863, TEMPORAL 3) and edge variants

| edges | subset | n | hybrid all@10 | paired delta |
|---|---|---|---|---|
| mention | gate fired: PPR always - hybrid, all@10 | 564 | 0.319 | -0.041 ±0.035 |
| mention | gate not fired: PPR always - hybrid, all@10 | 436 | 0.39 | +0.018 ±0.048 |
| mention-one | gate fired: PPR always - hybrid, all@10 | 564 | 0.319 | +0.009 ±0.031 |
| mention-one | gate not fired: PPR always - hybrid, all@10 | 436 | 0.39 | +0.053 ±0.045 |
| mention-one - mention | all questions, PPR always, all@10 | 1000 |  | +0.043 ±0.017 |
| mention-one - mention | all questions, PPR always, r@10 | 1000 |  | +0.034 ±0.009 |

### popqa: 1000 questions, 8,676 passages (scored in 7 s)

| arm | R@5 | R@5 vs hybrid | R@10 | R@10 vs hybrid | all@10 | all@10 vs hybrid | subject@5 | subject@5 vs hybrid | subject@10 | subject@10 vs hybrid | tokens top-10 | expansion ms p50 / p95 (Python) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.38 | -0.119 ±0.013 | 0.487 | -0.036 ±0.008 | 0.006 | -0.043 ±0.013 | 0.759 | -0.231 ±0.026 | 0.969 | -0.030 ±0.011 | 1,215 |  |
| dense | 0.502 | +0.004 ±0.003 | 0.526 | +0.002 ±0.003 | 0.053 | +0.004 ±0.006 | 0.995 | +0.005 ±0.005 | 0.999 | +0.000 ±0.000 | 1,383 |  |
| hybrid | 0.498 | +0.000 ±0.000 | 0.524 | +0.000 ±0.000 | 0.049 | +0.000 ±0.000 | 0.99 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,341 |  |
| hybrid + PPR always (mention) | 0.625 | +0.127 ±0.015 | 0.705 | +0.181 ±0.015 | 0.412 | +0.363 ±0.031 | 0.97 | -0.020 ±0.009 | 0.998 | -0.001 ±0.002 | 1,839 | 0.71 / 0.78 |
| hybrid + PPR gated (mention) | 0.498 | +0.000 ±0.000 | 0.524 | +0.000 ±0.000 | 0.049 | +0.000 ±0.000 | 0.99 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,341 | 0.71 / 0.78 |
| hybrid + 1-hop always (mention) | 0.57 | +0.071 ±0.011 | 0.708 | +0.184 ±0.015 | 0.417 | +0.368 ±0.031 | 0.99 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,062 | 3.03 / 28.06 |

### popqa: gate split (``_ASKS_VIA`` fires on 0.0%; classify_query: HYBRID 543, SEMANTIC 457) and edge variants

| edges | subset | n | hybrid all@10 | paired delta |
|---|---|---|---|---|
| mention | gate fired: PPR always - hybrid, all@10 | 0 |  |  |
| mention | gate not fired: PPR always - hybrid, all@10 | 1000 | 0.049 | +0.363 ±0.031 |

### nq_rear: 1000 questions, 9,633 passages (scored in 26 s)

| arm | R@5 | R@5 vs hybrid | R@10 | R@10 vs hybrid | all@10 | all@10 vs hybrid | any@5 | any@5 vs hybrid | any@10 | any@10 vs hybrid | tokens top-10 | expansion ms p50 / p95 (Python) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.542 | -0.118 ±0.019 | 0.801 | -0.138 ±0.017 | 0.589 | -0.234 ±0.029 | 0.83 | -0.092 ±0.021 | 0.934 | -0.049 ±0.014 | 1,394 |  |
| dense | 0.672 | +0.012 ±0.013 | 0.932 | -0.007 ±0.007 | 0.799 | -0.024 ±0.016 | 0.936 | +0.014 ±0.011 | 0.985 | +0.002 ±0.005 | 1,399 |  |
| hybrid | 0.66 | +0.000 ±0.000 | 0.939 | +0.000 ±0.000 | 0.823 | +0.000 ±0.000 | 0.922 | +0.000 ±0.000 | 0.983 | +0.000 ±0.000 | 1,399 |  |
| hybrid + PPR always (mention) | 0.615 | -0.045 ±0.014 | 0.859 | -0.080 ±0.013 | 0.642 | -0.181 ±0.028 | 0.906 | -0.016 ±0.012 | 0.969 | -0.014 ±0.008 | 1,385 | 1.70 / 1.80 |
| hybrid + PPR gated (mention) | 0.656 | -0.005 ±0.003 | 0.937 | -0.002 ±0.002 | 0.818 | -0.005 ±0.004 | 0.919 | -0.003 ±0.003 | 0.983 | +0.000 ±0.000 | 1,399 | 1.70 / 1.80 |
| hybrid + 1-hop always (mention) | 0.66 | -0.000 ±0.001 | 0.919 | -0.020 ±0.006 | 0.755 | -0.068 ±0.018 | 0.922 | +0.000 ±0.000 | 0.981 | -0.002 ±0.003 | 1,394 | 9.56 / 44.00 |
| hybrid + PPR always (mention-one) | 0.626 | -0.035 ±0.010 | 0.884 | -0.055 ±0.009 | 0.651 | -0.172 ±0.025 | 0.908 | -0.014 ±0.009 | 0.976 | -0.007 ±0.006 | 1,390 | 1.07 / 1.14 |
| hybrid + PPR gated (mention-one) | 0.659 | -0.002 ±0.002 | 0.937 | -0.002 ±0.002 | 0.819 | -0.004 ±0.004 | 0.922 | +0.000 ±0.000 | 0.983 | +0.000 ±0.000 | 1,399 | 1.07 / 1.14 |
| hybrid + 1-hop always (mention-one) | 0.66 | -0.000 ±0.001 | 0.923 | -0.016 ±0.005 | 0.767 | -0.056 ±0.017 | 0.922 | +0.000 ±0.000 | 0.981 | -0.002 ±0.003 | 1,396 | 4.77 / 40.13 |

### nq_rear: gate split (``_ASKS_VIA`` fires on 4.6%; classify_query: HYBRID 117, SEMANTIC 880, TEMPORAL 3) and edge variants

| edges | subset | n | hybrid all@10 | paired delta |
|---|---|---|---|---|
| mention | gate fired: PPR always - hybrid, all@10 | 46 | 0.826 | -0.109 ±0.091 |
| mention | gate not fired: PPR always - hybrid, all@10 | 954 | 0.823 | -0.184 ±0.029 |
| mention-one | gate fired: PPR always - hybrid, all@10 | 46 | 0.826 | -0.087 ±0.082 |
| mention-one | gate not fired: PPR always - hybrid, all@10 | 954 | 0.823 | -0.176 ±0.026 |
| mention-one - mention | all questions, PPR always, all@10 | 1000 |  | +0.009 ±0.023 |
| mention-one - mention | all questions, PPR always, r@10 | 1000 |  | +0.024 ±0.011 |
| mention-one - mention | all questions, PPR always, any@10 | 1000 |  | +0.007 ±0.007 |

### Check: resident CSR PPR vs production SqliteGraphStore.ppr_search (same seeds and weights)

| dataset | edges | queries | top-10 overlap with SqliteGraphStore | min overlap | SqliteGraphStore.ppr_search p50 ms (reloads graph) |
|---|---|---|---|---|---|
| hotpotqa | hyperlink | 100 | 1 | 1 | 63.8 |
| 2wikimultihopqa | hyperlink | 100 | 1 | 1 | 36.8 |

### Summary: all-supporting-passages-in-top-10 (paired 95% interval vs hybrid)

| dataset | gate fires | BM25 | dense | hybrid | hybrid + PPR always (mention) | hybrid + PPR gated (mention) | hybrid + 1-hop always (mention) | hybrid + PPR always (hyperlink) | hybrid + PPR gated (hyperlink) | hybrid + 1-hop always (hyperlink) | hybrid + PPR always (mention-one) | hybrid + PPR gated (mention-one) | hybrid + 1-hop always (mention-one) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | 18.5% | 0.723 (-0.156 ±0.024) | 0.868 (-0.011 ±0.013) | 0.879 | 0.924 (+0.045 ±0.018) | 0.905 (+0.026 ±0.011) | 0.941 (+0.062 ±0.016) | 0.966 (+0.087 ±0.020) | 0.916 (+0.037 ±0.012) | 0.974 (+0.095 ±0.019) |  |  |  |
| 2wikimultihopqa | 11.5% | 0.396 (-0.089 ±0.019) | 0.483 (-0.002 ±0.010) | 0.485 | 0.884 (+0.399 ±0.031) | 0.564 (+0.079 ±0.017) | 0.892 (+0.407 ±0.031) | 0.913 (+0.428 ±0.031) | 0.572 (+0.087 ±0.018) | 0.920 (+0.435 ±0.031) |  |  |  |
| musique | 56.4% | 0.159 (-0.191 ±0.026) | 0.337 (-0.013 ±0.016) | 0.350 | 0.335 (-0.015 ±0.029) | 0.327 (-0.023 ±0.020) | 0.410 (+0.060 ±0.022) |  |  |  | 0.378 (+0.028 ±0.026) | 0.355 (+0.005 ±0.017) | 0.423 (+0.073 ±0.020) |
| popqa | 0.0% | 0.006 (-0.043 ±0.013) | 0.053 (+0.004 ±0.006) | 0.049 | 0.412 (+0.363 ±0.031) | 0.049 (+0.000 ±0.000) | 0.417 (+0.368 ±0.031) |  |  |  |  |  |  |
| nq_rear | 4.6% | 0.589 (-0.234 ±0.029) | 0.799 (-0.024 ±0.016) | 0.823 | 0.642 (-0.181 ±0.028) | 0.818 (-0.005 ±0.004) | 0.755 (-0.068 ±0.018) |  |  |  | 0.651 (-0.172 ±0.025) | 0.819 (-0.004 ±0.004) | 0.767 (-0.056 ±0.017) |
