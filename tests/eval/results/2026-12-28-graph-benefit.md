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
- Expansion over a corpus where every link resolves (a full-Wikipedia run). A 4.7x pooled dilution check is in
  the follow-up below.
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

## Follow-up: additive arms (graph hits may only take hybrid's last slots)

Question: always-on PPR gains a lot on multi-hop but costs NQ all@10, and `_ASKS_VIA` throws most of the 2Wiki
gain away. Is there a gate-free setting that protects single-hop by construction?
Script: `tests/eval/design/graph_additive.py` (`score`, `dilute`), on the cached passages, vectors and edges.
Retrieval only, no LLM calls.

**Arms.**
- The candidates are production's own:
  - PPR: every `via_graph` row of `expand_with_bitemporal_graph` (new notes and PPR-boosted pool hits), ranked by
    its merged score.
  - 1-hop: the up-to-5 notes `expand_with_graph` adds, at 0.5 x the parent's score.
  - Both run verbatim as above. Candidates already in hybrid's top 10 are skipped.
- **Reserve r** (r = 2, 3, 5): hybrid's top 10 - r stay, and the next r candidates take the last r slots.
- **Threshold**: the same, but from the bottom up the k-th candidate replaces hybrid's (10 - k)-th result only if its
  score is at least t x that result's score; filling stops at the first miss. t is from {0, 0.25, 0.5, 0.75, 1, 1.5,
  2, inf}.
  - t is picked per (edges, method, r) on one half of every dataset's questions (interleaved), maximising the mean
    over the five datasets of each one's own metric, then scored on the other half, both ways.
  - That metric is all@10 for multi-hop, any@10 for NQ (any answer-bearing passage) and subject@10 for PopQA.
  - Picks are shown as "t picked A/B" (the two folds).
- **Edges.** `[mention]` is mention edges everywhere. `[best]` is hyperlinks on HotpotQA and 2Wiki, `mention-one`
  on MuSiQue and NQ, and `mention` on PopQA.
- **1-hop ties.** `expand_with_graph` cuts tied candidates in set order, which depends on the hash seed. The same
  1-hop arm can therefore differ by a question or two between sections (MuSiQue 0.423 vs 0.422, NQ 0.754 vs 0.755).
- **Tokens and timing.** Tokens count each returned passage's full text, including PopQA's long ones. PPR's own
  excerpt is capped at 1,600 chars, so PPR-always tokens here run higher than in the first tables. Added ms is
  the expansion call (Python); the fill itself is negligible.
- **R@5.** For r <= 5 the top 5 is hybrid's by construction, so R@5 can only move in the always-on arms.

### Verdict

**Yes, there is one gate-free setting: PPR with `[best]` edges, r = 3, t = 1.5** (the same t on both folds).

Each dataset's own metric (paired 95% vs hybrid):

| dataset | metric | hybrid | PPR always | PPR r=3 t=1.5 | 1-hop always | 1-hop r=3 t=0.75/1 | tokens: hybrid / PPR always / PPR r=3 t=1.5 | PPR ms p50 |
|---|---|---|---|---|---|---|---|---|
| HotpotQA | all@10 | 0.879 | +0.087 ±0.020 | +0.088 ±0.019 | +0.095 ±0.019 | +0.097 ±0.019 | 1,242 / 1,238 / 1,238 | 0.39 |
| 2Wiki | all@10 | 0.485 | +0.428 ±0.031 | +0.399 ±0.031 | +0.437 ±0.031 | +0.438 ±0.031 | 1,322 / 1,373 / 1,351 | 0.21 |
| MuSiQue | all@10 | 0.350 | +0.028 ±0.026 | +0.054 ±0.021 | +0.072 ±0.020 | +0.065 ±0.021 | 1,264 / 1,479 / 1,357 | 1.01 |
| PopQA | subject@10 | 0.999 | -0.001 ±0.002 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | 1,341 / 2,562 / 2,116 | 0.71 |
| NQ | any@10 | 0.983 | -0.007 ±0.006 | -0.002 ±0.003 | -0.002 ±0.003 | -0.003 ±0.003 | 1,399 / 1,390 / 1,396 | 1.07 |

- **How it was chosen.** t is cross-fitted. PPR, r = 3 and `[best]` were chosen after seeing all questions, out of
  12 (method, r, edges) settings, so treat the pick as mildly optimistic. The thresholded r = 2 and r = 5 rows
  are within noise of it, so the conclusion does not hang on the pick.
- **Tokens.** These count full passage text; production caps an added note's excerpt at 1,600 chars. The chosen
  setting costs +58% on PopQA, whose added passages are long, and +7% on MuSiQue. It is flat elsewhere.

- **Multi-hop gain kept.** It keeps all of always-on PPR's HotpotQA gain, 93% of 2Wiki's, and doubles MuSiQue's
  (+0.054 against +0.028).
- **No significant single-hop loss.** NQ any@10 is -0.002 ±0.003, a net 2 of 1,000 questions, and PopQA
  subject@10 is +0.000. Only the top 7 is kept by construction (so R@5 cannot move), so these any@10 results are
  measured, not guaranteed.
- **What NQ still loses.** NQ all@10 is still -0.072 ±0.018, against -0.172 always-on. These are redundant
  answer-bearing copies pushed out of slots 8-10, not lookups that fail.
- **Pure reserve slots hurt as r grows.** At r = 5 (no threshold) NQ any@10 drops -0.047 ±0.015. The score
  threshold is what makes it safe.
- **1-hop does as well on these metrics.** That is no accident: production's `expand_with_graph` already orders
  added notes by 0.5 x parent score, so "1-hop always" equals "1-hop r=5 t=1" exactly.
  - But production returns those notes as path and title only (`text: ""`).
  - Its link index is rebuilt on every call: 1.5-4.8 ms p50 here, and 54-81 ms on the 46k pooled corpus, against
    PPR's 0.2-1.1 ms (1.8-7.5 ms pooled) on a resident graph.
- **The gain is an edge gain.** With `[mention]` edges the same PPR setting gives HotpotQA +0.057, 2Wiki +0.363 and
  MuSiQue +0.050, with NQ any@10 -0.002 ±0.003.

**Closed-corpus artefact: 13-20% of the chosen setting's gain goes at 4.7x the corpus. Only 2Wiki's shrink is
significant.**
- *Setup.*
  - All five corpora are pooled (45,895 passages, cached vectors), and each question searches the pool, about 36k
    extra distractors.
  - Edges are rebuilt over the pool, with a title resolving to its own corpus first. Every undiluted `[best]` edge
    survives, and the gold-pair-linked counts are unchanged (812, 690, 252, 308, 339).
  - Hyperlinks resolving in the pool rise from 7,226 to 19,639 (still only 18% of those leaving HotpotQA and 2Wiki
    passages). `mention-one` reaches mean degree 4.1, with hubs up to 2,311.
  - An exact copy of a gold passage counts as that passage: 12 questions have a copy in another corpus.
  - t stays fixed at the undiluted pick.
- *Gain change, paired per question (pooled gain - undiluted gain), PPR r=3 t=1.5:*
  - HotpotQA +0.088 -> +0.070 (-0.018 ±0.018);
  - 2Wiki +0.399 -> +0.344 (-0.055 ±0.021);
  - MuSiQue +0.054 -> +0.047 (-0.007 ±0.018);
  - NQ any@10 -0.003 ±0.003 pooled, PopQA +0.000.
- *Other arms.* Always-on PPR loses -0.014 ±0.019, -0.038 ±0.018 and -0.027 ±0.021 (MuSiQue's gain falls to +0.001),
  and its PopQA subject@10 cost grows to -0.008 ±0.006. 1-hop does not shrink measurably (+0.013 ±0.017, -0.003
  ±0.016, -0.011 ±0.015).
- *Extrapolation, not measured.* The pool is still closed: 82% of hyperlinks still dangle. In a vault where every
  link resolves, each gold note has 7-8 neighbours instead of about one. My guess is that a third to a half of the
  measured multi-hop gain would go there, leaving a clear positive effect. Measuring it needs the full 5.2M-article
  abstracts dump as the corpus, which was not run.

**Not checked.** Answer accuracy (no LLM). A full-Wikipedia corpus. Production `memory_recall` changes: the fill
is harness code wrapped around production's expansion output.

### Full tables

### hotpotqa: additive arms (paired 95% vs hybrid; t picked on the other half; [best] = hyperlink edges)

| arm | all@10 | all@10 vs hybrid | any@10 | any@10 vs hybrid | r@5 | r@5 vs hybrid | tokens top-10 | added ms p50 (Python) |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.879 | +0.000 ±0.000 | 0.998 | +0.000 ±0.000 | 0.874 | +0.000 ±0.000 | 1,242 |  |
| PPR always [mention] | 0.924 | +0.045 ±0.018 | 0.997 | -0.001 ±0.002 | 0.895 | +0.021 ±0.014 | 1,232 | 0.38 |
| PPR reserve r=2 [mention] | 0.931 | +0.052 ±0.016 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,235 | 0.38 |
| PPR r=2 t picked 0.75/1.5 [mention] | 0.934 | +0.055 ±0.015 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,234 | 0.38 |
| PPR reserve r=3 [mention] | 0.928 | +0.049 ±0.017 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,230 | 0.38 |
| PPR r=3 t picked 1.5/1.5 [mention] | 0.936 | +0.057 ±0.016 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,233 | 0.38 |
| PPR reserve r=5 [mention] | 0.897 | +0.018 ±0.021 | 0.996 | -0.002 ±0.003 | 0.874 | +0.000 ±0.000 | 1,238 | 0.38 |
| PPR r=5 t picked 1.5/1.5 [mention] | 0.931 | +0.052 ±0.017 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,233 | 0.38 |
| 1-hop always [mention] | 0.941 | +0.062 ±0.016 | 0.997 | -0.001 ±0.002 | 0.893 | +0.019 ±0.007 | 1,237 | 3.30 |
| 1-hop reserve r=2 [mention] | 0.934 | +0.055 ±0.018 | 0.996 | -0.002 ±0.003 | 0.874 | +0.000 ±0.000 | 1,225 | 3.30 |
| 1-hop r=2 t picked 1/1 [mention] | 0.944 | +0.065 ±0.016 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,237 | 3.30 |
| 1-hop reserve r=3 [mention] | 0.927 | +0.048 ±0.020 | 0.996 | -0.002 ±0.003 | 0.874 | +0.000 ±0.000 | 1,221 | 3.30 |
| 1-hop r=3 t picked 1/1 [mention] | 0.942 | +0.063 ±0.016 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,235 | 3.30 |
| 1-hop reserve r=5 [mention] | 0.899 | +0.020 ±0.023 | 0.996 | -0.002 ±0.003 | 0.874 | +0.000 ±0.000 | 1,218 | 3.30 |
| 1-hop r=5 t picked 1/1 [mention] | 0.941 | +0.062 ±0.016 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,237 | 3.30 |
| PPR always [best] | 0.966 | +0.087 ±0.020 | 0.997 | -0.001 ±0.002 | 0.928 | +0.054 ±0.016 | 1,238 | 0.39 |
| PPR reserve r=2 [best] | 0.962 | +0.083 ±0.019 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,241 | 0.39 |
| PPR r=2 t picked 1.5/1.5 [best] | 0.967 | +0.088 ±0.019 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,240 | 0.39 |
| PPR reserve r=3 [best] | 0.958 | +0.079 ±0.020 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,238 | 0.39 |
| PPR r=3 t picked 1.5/1.5 [best] | 0.967 | +0.088 ±0.019 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,238 | 0.39 |
| PPR reserve r=5 [best] | 0.935 | +0.056 ±0.023 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,237 | 0.39 |
| PPR r=5 t picked 1.5/1.5 [best] | 0.964 | +0.085 ±0.020 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,237 | 0.39 |
| 1-hop always [best] | 0.974 | +0.095 ±0.019 | 0.998 | +0.000 ±0.000 | 0.906 | +0.033 ±0.009 | 1,243 | 3.13 |
| 1-hop reserve r=2 [best] | 0.971 | +0.092 ±0.021 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,237 | 3.13 |
| 1-hop r=2 t picked 0.75/1 [best] | 0.977 | +0.098 ±0.019 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,243 | 3.13 |
| 1-hop reserve r=3 [best] | 0.963 | +0.084 ±0.023 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,230 | 3.13 |
| 1-hop r=3 t picked 0.75/1 [best] | 0.976 | +0.097 ±0.019 | 0.997 | -0.001 ±0.002 | 0.874 | +0.000 ±0.000 | 1,244 | 3.13 |
| 1-hop reserve r=5 [best] | 0.937 | +0.058 ±0.025 | 0.998 | +0.000 ±0.000 | 0.874 | +0.000 ±0.000 | 1,226 | 3.13 |
| 1-hop r=5 t picked 1/1 [best] | 0.974 | +0.095 ±0.019 | 0.998 | +0.000 ±0.000 | 0.874 | +0.000 ±0.000 | 1,243 | 3.13 |

### 2wikimultihopqa: additive arms (paired 95% vs hybrid; t picked on the other half; [best] = hyperlink edges)

| arm | all@10 | all@10 vs hybrid | any@10 | any@10 vs hybrid | r@5 | r@5 vs hybrid | tokens top-10 | added ms p50 (Python) |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.485 | +0.000 ±0.000 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,322 |  |
| PPR always [mention] | 0.884 | +0.399 ±0.031 | 1 | +0.000 ±0.000 | 0.921 | +0.198 ±0.016 | 1,384 | 0.22 |
| PPR reserve r=2 [mention] | 0.828 | +0.343 ±0.030 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,346 | 0.22 |
| PPR r=2 t picked 0.75/1.5 [mention] | 0.825 | +0.340 ±0.030 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,344 | 0.22 |
| PPR reserve r=3 [mention] | 0.857 | +0.372 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,354 | 0.22 |
| PPR r=3 t picked 1.5/1.5 [mention] | 0.848 | +0.363 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,349 | 0.22 |
| PPR reserve r=5 [mention] | 0.862 | +0.377 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,378 | 0.22 |
| PPR r=5 t picked 1.5/1.5 [mention] | 0.855 | +0.370 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,357 | 0.22 |
| 1-hop always [mention] | 0.894 | +0.409 ±0.031 | 1 | +0.000 ±0.000 | 0.886 | +0.163 ±0.014 | 1,348 | 1.59 |
| 1-hop reserve r=2 [mention] | 0.871 | +0.386 ±0.032 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,349 | 1.59 |
| 1-hop r=2 t picked 1/1 [mention] | 0.875 | +0.390 ±0.030 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,344 | 1.59 |
| 1-hop reserve r=3 [mention] | 0.885 | +0.400 ±0.032 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,360 | 1.59 |
| 1-hop r=3 t picked 1/1 [mention] | 0.889 | +0.404 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,347 | 1.59 |
| 1-hop reserve r=5 [mention] | 0.867 | +0.382 ±0.034 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,382 | 1.59 |
| 1-hop r=5 t picked 1/1 [mention] | 0.894 | +0.409 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,348 | 1.59 |
| PPR always [best] | 0.913 | +0.428 ±0.031 | 1 | +0.000 ±0.000 | 0.94 | +0.217 ±0.015 | 1,373 | 0.21 |
| PPR reserve r=2 [best] | 0.871 | +0.386 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,350 | 0.21 |
| PPR r=2 t picked 1.5/1.5 [best] | 0.867 | +0.382 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,349 | 0.21 |
| PPR reserve r=3 [best] | 0.889 | +0.404 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,352 | 0.21 |
| PPR r=3 t picked 1.5/1.5 [best] | 0.884 | +0.399 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,351 | 0.21 |
| PPR reserve r=5 [best] | 0.897 | +0.412 ±0.032 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,363 | 0.21 |
| PPR r=5 t picked 1.5/1.5 [best] | 0.891 | +0.406 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,360 | 0.21 |
| 1-hop always [best] | 0.922 | +0.437 ±0.031 | 1 | +0.000 ±0.000 | 0.893 | +0.170 ±0.014 | 1,351 | 1.53 |
| 1-hop reserve r=2 [best] | 0.906 | +0.421 ±0.032 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,365 | 1.53 |
| 1-hop r=2 t picked 0.75/1 [best] | 0.911 | +0.426 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,348 | 1.53 |
| 1-hop reserve r=3 [best] | 0.916 | +0.431 ±0.033 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,377 | 1.53 |
| 1-hop r=3 t picked 0.75/1 [best] | 0.923 | +0.438 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,352 | 1.53 |
| 1-hop reserve r=5 [best] | 0.895 | +0.410 ±0.035 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,392 | 1.53 |
| 1-hop r=5 t picked 1/1 [best] | 0.922 | +0.437 ±0.031 | 1 | +0.000 ±0.000 | 0.723 | +0.000 ±0.000 | 1,351 | 1.53 |

### musique: additive arms (paired 95% vs hybrid; t picked on the other half; [best] = mention-one edges)

| arm | all@10 | all@10 vs hybrid | any@10 | any@10 vs hybrid | r@5 | r@5 vs hybrid | tokens top-10 | added ms p50 (Python) |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.35 | +0.000 ±0.000 | 0.983 | +0.000 ±0.000 | 0.593 | +0.000 ±0.000 | 1,264 |  |
| PPR always [mention] | 0.335 | -0.015 ±0.029 | 0.961 | -0.022 ±0.010 | 0.56 | -0.033 ±0.015 | 1,501 | 1.49 |
| PPR reserve r=2 [mention] | 0.397 | +0.047 ±0.022 | 0.979 | -0.004 ±0.005 | 0.593 | +0.000 ±0.000 | 1,354 | 1.49 |
| PPR r=2 t picked 0.75/1.5 [mention] | 0.395 | +0.045 ±0.021 | 0.979 | -0.004 ±0.004 | 0.593 | +0.000 ±0.000 | 1,348 | 1.49 |
| PPR reserve r=3 [mention] | 0.386 | +0.036 ±0.024 | 0.976 | -0.007 ±0.006 | 0.593 | +0.000 ±0.000 | 1,393 | 1.49 |
| PPR r=3 t picked 1.5/1.5 [mention] | 0.4 | +0.050 ±0.021 | 0.98 | -0.003 ±0.003 | 0.593 | +0.000 ±0.000 | 1,367 | 1.49 |
| PPR reserve r=5 [mention] | 0.35 | +0.000 ±0.028 | 0.967 | -0.016 ±0.009 | 0.593 | +0.000 ±0.000 | 1,457 | 1.49 |
| PPR r=5 t picked 1.5/1.5 [mention] | 0.4 | +0.050 ±0.023 | 0.979 | -0.004 ±0.004 | 0.593 | +0.000 ±0.000 | 1,398 | 1.49 |
| 1-hop always [mention] | 0.408 | +0.058 ±0.021 | 0.982 | -0.001 ±0.002 | 0.611 | +0.018 ±0.009 | 1,341 | 9.00 |
| 1-hop reserve r=2 [mention] | 0.395 | +0.045 ±0.022 | 0.978 | -0.005 ±0.004 | 0.593 | +0.000 ±0.000 | 1,348 | 9.00 |
| 1-hop r=2 t picked 1/1 [mention] | 0.406 | +0.056 ±0.019 | 0.982 | -0.001 ±0.002 | 0.593 | +0.000 ±0.000 | 1,318 | 9.00 |
| 1-hop reserve r=3 [mention] | 0.38 | +0.030 ±0.024 | 0.975 | -0.008 ±0.006 | 0.593 | +0.000 ±0.000 | 1,381 | 9.00 |
| 1-hop r=3 t picked 1/1 [mention] | 0.405 | +0.055 ±0.020 | 0.982 | -0.001 ±0.002 | 0.593 | +0.000 ±0.000 | 1,332 | 9.00 |
| 1-hop reserve r=5 [mention] | 0.345 | -0.005 ±0.029 | 0.966 | -0.017 ±0.008 | 0.593 | +0.000 ±0.000 | 1,432 | 9.00 |
| 1-hop r=5 t picked 1/1 [mention] | 0.408 | +0.058 ±0.021 | 0.982 | -0.001 ±0.002 | 0.593 | +0.000 ±0.000 | 1,341 | 9.00 |
| PPR always [best] | 0.378 | +0.028 ±0.026 | 0.976 | -0.007 ±0.006 | 0.587 | -0.006 ±0.013 | 1,479 | 1.01 |
| PPR reserve r=2 [best] | 0.394 | +0.044 ±0.021 | 0.978 | -0.005 ±0.004 | 0.593 | +0.000 ±0.000 | 1,348 | 1.01 |
| PPR r=2 t picked 1.5/1.5 [best] | 0.401 | +0.051 ±0.020 | 0.981 | -0.002 ±0.003 | 0.593 | +0.000 ±0.000 | 1,333 | 1.01 |
| PPR reserve r=3 [best] | 0.386 | +0.036 ±0.024 | 0.977 | -0.006 ±0.006 | 0.593 | +0.000 ±0.000 | 1,387 | 1.01 |
| PPR r=3 t picked 1.5/1.5 [best] | 0.404 | +0.054 ±0.021 | 0.981 | -0.002 ±0.003 | 0.593 | +0.000 ±0.000 | 1,357 | 1.01 |
| PPR reserve r=5 [best] | 0.356 | +0.006 ±0.028 | 0.968 | -0.015 ±0.009 | 0.593 | +0.000 ±0.000 | 1,459 | 1.01 |
| PPR r=5 t picked 1.5/1.5 [best] | 0.402 | +0.052 ±0.023 | 0.981 | -0.002 ±0.003 | 0.593 | +0.000 ±0.000 | 1,386 | 1.01 |
| 1-hop always [best] | 0.422 | +0.072 ±0.020 | 0.982 | -0.001 ±0.002 | 0.623 | +0.030 ±0.009 | 1,319 | 4.84 |
| 1-hop reserve r=2 [best] | 0.407 | +0.057 ±0.023 | 0.98 | -0.003 ±0.005 | 0.593 | +0.000 ±0.000 | 1,348 | 4.84 |
| 1-hop r=2 t picked 0.75/1 [best] | 0.415 | +0.065 ±0.021 | 0.98 | -0.003 ±0.003 | 0.593 | +0.000 ±0.000 | 1,320 | 4.84 |
| 1-hop reserve r=3 [best] | 0.393 | +0.043 ±0.025 | 0.978 | -0.005 ±0.006 | 0.593 | +0.000 ±0.000 | 1,381 | 4.84 |
| 1-hop r=3 t picked 0.75/1 [best] | 0.415 | +0.065 ±0.021 | 0.98 | -0.003 ±0.003 | 0.593 | +0.000 ±0.000 | 1,333 | 4.84 |
| 1-hop reserve r=5 [best] | 0.35 | +0.000 ±0.029 | 0.97 | -0.013 ±0.009 | 0.593 | +0.000 ±0.000 | 1,430 | 4.84 |
| 1-hop r=5 t picked 1/1 [best] | 0.422 | +0.072 ±0.020 | 0.982 | -0.001 ±0.002 | 0.593 | +0.000 ±0.000 | 1,319 | 4.84 |

### popqa: additive arms (paired 95% vs hybrid; t picked on the other half; [best] = mention edges)

| arm | all@10 | all@10 vs hybrid | any@10 | any@10 vs hybrid | r@5 | r@5 vs hybrid | subject@10 | subject@10 vs hybrid | tokens top-10 | added ms p50 (Python) |
|---|---|---|---|---|---|---|---|---|---|---|
| hybrid | 0.049 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,341 |  |
| PPR always [mention] | 0.412 | +0.363 ±0.031 | 0.998 | -0.001 ±0.002 | 0.625 | +0.127 ±0.015 | 0.998 | -0.001 ±0.002 | 2,562 | 0.70 |
| PPR reserve r=2 [mention] | 0.36 | +0.311 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,932 | 0.70 |
| PPR r=2 t picked 0.75/1.5 [mention] | 0.36 | +0.311 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,921 | 0.70 |
| PPR reserve r=3 [mention] | 0.385 | +0.336 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,177 | 0.70 |
| PPR r=3 t picked 1.5/1.5 [mention] | 0.385 | +0.336 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,116 | 0.70 |
| PPR reserve r=5 [mention] | 0.387 | +0.338 ±0.033 | 0.994 | -0.005 ±0.004 | 0.498 | +0.000 ±0.000 | 0.993 | -0.006 ±0.005 | 2,634 | 0.70 |
| PPR r=5 t picked 1.5/1.5 [mention] | 0.391 | +0.342 ±0.033 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,325 | 0.70 |
| 1-hop always [mention] | 0.418 | +0.369 ±0.031 | 0.999 | +0.000 ±0.000 | 0.568 | +0.070 ±0.011 | 0.999 | +0.000 ±0.000 | 2,060 | 3.34 |
| 1-hop reserve r=2 [mention] | 0.386 | +0.337 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,042 | 3.34 |
| 1-hop r=2 t picked 1/1 [mention] | 0.388 | +0.339 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,885 | 3.34 |
| 1-hop reserve r=3 [mention] | 0.405 | +0.356 ±0.032 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,321 | 3.34 |
| 1-hop r=3 t picked 1/1 [mention] | 0.408 | +0.359 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,995 | 3.34 |
| 1-hop reserve r=5 [mention] | 0.398 | +0.349 ±0.034 | 0.994 | -0.005 ±0.004 | 0.498 | +0.000 ±0.000 | 0.991 | -0.008 ±0.006 | 2,735 | 3.34 |
| 1-hop r=5 t picked 1/1 [mention] | 0.418 | +0.369 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,060 | 3.34 |
| PPR always [best] | 0.412 | +0.363 ±0.031 | 0.998 | -0.001 ±0.002 | 0.625 | +0.127 ±0.015 | 0.998 | -0.001 ±0.002 | 2,562 | 0.71 |
| PPR reserve r=2 [best] | 0.36 | +0.311 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,932 | 0.71 |
| PPR r=2 t picked 1.5/1.5 [best] | 0.36 | +0.311 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,910 | 0.71 |
| PPR reserve r=3 [best] | 0.385 | +0.336 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,177 | 0.71 |
| PPR r=3 t picked 1.5/1.5 [best] | 0.385 | +0.336 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,116 | 0.71 |
| PPR reserve r=5 [best] | 0.387 | +0.338 ±0.033 | 0.994 | -0.005 ±0.004 | 0.498 | +0.000 ±0.000 | 0.993 | -0.006 ±0.005 | 2,634 | 0.71 |
| PPR r=5 t picked 1.5/1.5 [best] | 0.391 | +0.342 ±0.033 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,325 | 0.71 |
| 1-hop always [best] | 0.418 | +0.369 ±0.031 | 0.999 | +0.000 ±0.000 | 0.568 | +0.070 ±0.011 | 0.999 | +0.000 ±0.000 | 2,060 | 3.07 |
| 1-hop reserve r=2 [best] | 0.386 | +0.337 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,042 | 3.07 |
| 1-hop r=2 t picked 0.75/1 [best] | 0.39 | +0.341 ±0.030 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 1,903 | 3.07 |
| 1-hop reserve r=3 [best] | 0.405 | +0.356 ±0.032 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,321 | 3.07 |
| 1-hop r=3 t picked 0.75/1 [best] | 0.412 | +0.363 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,029 | 3.07 |
| 1-hop reserve r=5 [best] | 0.398 | +0.349 ±0.034 | 0.994 | -0.005 ±0.004 | 0.498 | +0.000 ±0.000 | 0.991 | -0.008 ±0.006 | 2,735 | 3.07 |
| 1-hop r=5 t picked 1/1 [best] | 0.418 | +0.369 ±0.031 | 0.999 | +0.000 ±0.000 | 0.498 | +0.000 ±0.000 | 0.999 | +0.000 ±0.000 | 2,060 | 3.07 |

### nq_rear: additive arms (paired 95% vs hybrid; t picked on the other half; [best] = mention-one edges)

| arm | all@10 | all@10 vs hybrid | any@10 | any@10 vs hybrid | r@5 | r@5 vs hybrid | tokens top-10 | added ms p50 (Python) |
|---|---|---|---|---|---|---|---|---|
| hybrid | 0.823 | +0.000 ±0.000 | 0.983 | +0.000 ±0.000 | 0.66 | +0.000 ±0.000 | 1,399 |  |
| PPR always [mention] | 0.642 | -0.181 ±0.028 | 0.969 | -0.014 ±0.008 | 0.615 | -0.045 ±0.014 | 1,385 | 1.70 |
| PPR reserve r=2 [mention] | 0.615 | -0.208 ±0.028 | 0.977 | -0.006 ±0.007 | 0.66 | +0.000 ±0.000 | 1,391 | 1.70 |
| PPR r=2 t picked 0.75/1.5 [mention] | 0.708 | -0.115 ±0.024 | 0.98 | -0.003 ±0.005 | 0.66 | +0.000 ±0.000 | 1,394 | 1.70 |
| PPR reserve r=3 [mention] | 0.532 | -0.291 ±0.031 | 0.971 | -0.012 ±0.008 | 0.66 | +0.000 ±0.000 | 1,384 | 1.70 |
| PPR r=3 t picked 1.5/1.5 [mention] | 0.758 | -0.065 ±0.019 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,394 | 1.70 |
| PPR reserve r=5 [mention] | 0.406 | -0.417 ±0.032 | 0.935 | -0.048 ±0.014 | 0.66 | +0.000 ±0.000 | 1,373 | 1.70 |
| PPR r=5 t picked 1.5/1.5 [mention] | 0.757 | -0.066 ±0.020 | 0.98 | -0.003 ±0.003 | 0.66 | +0.000 ±0.000 | 1,393 | 1.70 |
| 1-hop always [mention] | 0.755 | -0.068 ±0.018 | 0.981 | -0.002 ±0.003 | 0.66 | -0.000 ±0.001 | 1,394 | 9.58 |
| 1-hop reserve r=2 [mention] | 0.594 | -0.229 ±0.028 | 0.974 | -0.009 ±0.006 | 0.66 | +0.000 ±0.000 | 1,389 | 9.58 |
| 1-hop r=2 t picked 1/1 [mention] | 0.77 | -0.053 ±0.017 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,396 | 9.58 |
| 1-hop reserve r=3 [mention] | 0.515 | -0.308 ±0.031 | 0.967 | -0.016 ±0.008 | 0.66 | +0.000 ±0.000 | 1,383 | 9.58 |
| 1-hop r=3 t picked 1/1 [mention] | 0.756 | -0.067 ±0.018 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,395 | 9.58 |
| 1-hop reserve r=5 [mention] | 0.381 | -0.442 ±0.032 | 0.929 | -0.054 ±0.014 | 0.66 | +0.000 ±0.000 | 1,371 | 9.58 |
| 1-hop r=5 t picked 1/1 [mention] | 0.755 | -0.068 ±0.018 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,394 | 9.58 |
| PPR always [best] | 0.651 | -0.172 ±0.025 | 0.976 | -0.007 ±0.006 | 0.626 | -0.035 ±0.010 | 1,390 | 1.07 |
| PPR reserve r=2 [best] | 0.613 | -0.210 ±0.027 | 0.975 | -0.008 ±0.007 | 0.66 | +0.000 ±0.000 | 1,391 | 1.07 |
| PPR r=2 t picked 1.5/1.5 [best] | 0.756 | -0.067 ±0.017 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,396 | 1.07 |
| PPR reserve r=3 [best] | 0.539 | -0.284 ±0.030 | 0.971 | -0.012 ±0.009 | 0.66 | +0.000 ±0.000 | 1,387 | 1.07 |
| PPR r=3 t picked 1.5/1.5 [best] | 0.751 | -0.072 ±0.018 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,396 | 1.07 |
| PPR reserve r=5 [best] | 0.427 | -0.396 ±0.032 | 0.936 | -0.047 ±0.015 | 0.66 | +0.000 ±0.000 | 1,379 | 1.07 |
| PPR r=5 t picked 1.5/1.5 [best] | 0.751 | -0.072 ±0.018 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,395 | 1.07 |
| 1-hop always [best] | 0.768 | -0.055 ±0.017 | 0.981 | -0.002 ±0.003 | 0.66 | -0.000 ±0.001 | 1,396 | 4.73 |
| 1-hop reserve r=2 [best] | 0.596 | -0.227 ±0.028 | 0.976 | -0.007 ±0.006 | 0.66 | +0.000 ±0.000 | 1,391 | 4.73 |
| 1-hop r=2 t picked 0.75/1 [best] | 0.743 | -0.080 ±0.019 | 0.98 | -0.003 ±0.003 | 0.66 | +0.000 ±0.000 | 1,396 | 4.73 |
| 1-hop reserve r=3 [best] | 0.523 | -0.300 ±0.031 | 0.969 | -0.014 ±0.008 | 0.66 | +0.000 ±0.000 | 1,386 | 4.73 |
| 1-hop r=3 t picked 0.75/1 [best] | 0.729 | -0.094 ±0.020 | 0.98 | -0.003 ±0.003 | 0.66 | +0.000 ±0.000 | 1,395 | 4.73 |
| 1-hop reserve r=5 [best] | 0.415 | -0.408 ±0.032 | 0.941 | -0.042 ±0.013 | 0.66 | +0.000 ±0.000 | 1,381 | 4.73 |
| 1-hop r=5 t picked 1/1 [best] | 0.768 | -0.055 ±0.017 | 0.981 | -0.002 ±0.003 | 0.66 | +0.000 ±0.000 | 1,396 | 4.73 |

### Summary: each dataset's own metric, paired delta vs hybrid

| dataset | metric | hybrid | PPR always [mention] | PPR reserve r=2 [mention] | PPR r=2 t picked 0.75/1.5 [mention] | PPR reserve r=3 [mention] | PPR r=3 t picked 1.5/1.5 [mention] | PPR reserve r=5 [mention] | PPR r=5 t picked 1.5/1.5 [mention] | 1-hop always [mention] | 1-hop reserve r=2 [mention] | 1-hop r=2 t picked 1/1 [mention] | 1-hop reserve r=3 [mention] | 1-hop r=3 t picked 1/1 [mention] | 1-hop reserve r=5 [mention] | 1-hop r=5 t picked 1/1 [mention] | PPR always [best] | PPR reserve r=2 [best] | PPR r=2 t picked 1.5/1.5 [best] | PPR reserve r=3 [best] | PPR r=3 t picked 1.5/1.5 [best] | PPR reserve r=5 [best] | PPR r=5 t picked 1.5/1.5 [best] | 1-hop always [best] | 1-hop reserve r=2 [best] | 1-hop r=2 t picked 0.75/1 [best] | 1-hop reserve r=3 [best] | 1-hop r=3 t picked 0.75/1 [best] | 1-hop reserve r=5 [best] | 1-hop r=5 t picked 1/1 [best] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | all@10 | 0.879 | +0.045 ±0.018 | +0.052 ±0.016 | +0.055 ±0.015 | +0.049 ±0.017 | +0.057 ±0.016 | +0.018 ±0.021 | +0.052 ±0.017 | +0.062 ±0.016 | +0.055 ±0.018 | +0.065 ±0.016 | +0.048 ±0.020 | +0.063 ±0.016 | +0.020 ±0.023 | +0.062 ±0.016 | +0.087 ±0.020 | +0.083 ±0.019 | +0.088 ±0.019 | +0.079 ±0.020 | +0.088 ±0.019 | +0.056 ±0.023 | +0.085 ±0.020 | +0.095 ±0.019 | +0.092 ±0.021 | +0.098 ±0.019 | +0.084 ±0.023 | +0.097 ±0.019 | +0.058 ±0.025 | +0.095 ±0.019 |
| 2wikimultihopqa | all@10 | 0.485 | +0.399 ±0.031 | +0.343 ±0.030 | +0.340 ±0.030 | +0.372 ±0.031 | +0.363 ±0.031 | +0.377 ±0.031 | +0.370 ±0.031 | +0.409 ±0.031 | +0.386 ±0.032 | +0.390 ±0.030 | +0.400 ±0.032 | +0.404 ±0.031 | +0.382 ±0.034 | +0.409 ±0.031 | +0.428 ±0.031 | +0.386 ±0.031 | +0.382 ±0.031 | +0.404 ±0.031 | +0.399 ±0.031 | +0.412 ±0.032 | +0.406 ±0.031 | +0.437 ±0.031 | +0.421 ±0.032 | +0.426 ±0.031 | +0.431 ±0.033 | +0.438 ±0.031 | +0.410 ±0.035 | +0.437 ±0.031 |
| musique | all@10 | 0.35 | -0.015 ±0.029 | +0.047 ±0.022 | +0.045 ±0.021 | +0.036 ±0.024 | +0.050 ±0.021 | +0.000 ±0.028 | +0.050 ±0.023 | +0.058 ±0.021 | +0.045 ±0.022 | +0.056 ±0.019 | +0.030 ±0.024 | +0.055 ±0.020 | -0.005 ±0.029 | +0.058 ±0.021 | +0.028 ±0.026 | +0.044 ±0.021 | +0.051 ±0.020 | +0.036 ±0.024 | +0.054 ±0.021 | +0.006 ±0.028 | +0.052 ±0.023 | +0.072 ±0.020 | +0.057 ±0.023 | +0.065 ±0.021 | +0.043 ±0.025 | +0.065 ±0.021 | +0.000 ±0.029 | +0.072 ±0.020 |
| popqa | subject@10 | 0.999 | -0.001 ±0.002 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | -0.006 ±0.005 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | -0.008 ±0.006 | +0.000 ±0.000 | -0.001 ±0.002 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | -0.006 ±0.005 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | -0.008 ±0.006 | +0.000 ±0.000 |
| nq_rear | any@10 | 0.983 | -0.014 ±0.008 | -0.006 ±0.007 | -0.003 ±0.005 | -0.012 ±0.008 | -0.002 ±0.003 | -0.048 ±0.014 | -0.003 ±0.003 | -0.002 ±0.003 | -0.009 ±0.006 | -0.002 ±0.003 | -0.016 ±0.008 | -0.002 ±0.003 | -0.054 ±0.014 | -0.002 ±0.003 | -0.007 ±0.006 | -0.008 ±0.007 | -0.002 ±0.003 | -0.012 ±0.009 | -0.002 ±0.003 | -0.047 ±0.015 | -0.002 ±0.003 | -0.002 ±0.003 | -0.007 ±0.006 | -0.003 ±0.003 | -0.014 ±0.008 | -0.003 ±0.003 | -0.042 ±0.013 | -0.002 ±0.003 |

### Dilution: the five corpora pooled (45,895 passages), edges rebuilt over the pool

| edges | directed edges | isolated % | mean deg | p50 | p90 | p99 | max |
|---|---|---|---|---|---|---|---|
| hyperlink | 19639 | 71.3 | 0.825 | 0 | 2 | 8 | 618 |
| mention-one | 94641 | 17.7 | 4.08 | 2 | 6 | 34 | 2311 |

### Dilution: each dataset's own metric, paired delta vs pooled hybrid ([best] edges, t from the undiluted fold-A pick)

| dataset | metric | edges | hybrid | PPR always | PPR reserve r=2 | PPR r=2 t=1.5 | PPR reserve r=3 | PPR r=3 t=1.5 | PPR reserve r=5 | PPR r=5 t=1.5 | PPR ms p50 | 1-hop always | 1-hop reserve r=2 | 1-hop r=2 t=0.75 | 1-hop reserve r=3 | 1-hop r=3 t=0.75 | 1-hop reserve r=5 | 1-hop r=5 t=1 | 1-hop ms p50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | all@10 | hyperlink | 0.825 | +0.073 ±0.026 | +0.059 ±0.021 | +0.060 ±0.020 | +0.063 ±0.024 | +0.070 ±0.022 | +0.016 ±0.030 | +0.057 ±0.025 | 1.8 | +0.108 ±0.024 | +0.099 ±0.024 | +0.107 ±0.023 | +0.091 ±0.027 | +0.112 ±0.024 | +0.045 ±0.031 | +0.108 ±0.024 | 58.1 |
| 2wikimultihopqa | all@10 | hyperlink | 0.462 | +0.390 ±0.034 | +0.298 ±0.030 | +0.298 ±0.030 | +0.347 ±0.032 | +0.344 ±0.032 | +0.373 ±0.035 | +0.376 ±0.033 | 1.8 | +0.434 ±0.032 | +0.352 ±0.032 | +0.357 ±0.031 | +0.399 ±0.034 | +0.413 ±0.032 | +0.411 ±0.036 | +0.434 ±0.032 | 59.7 |
| musique | all@10 | mention-one | 0.285 | +0.001 ±0.026 | +0.028 ±0.020 | +0.035 ±0.018 | +0.031 ±0.022 | +0.047 ±0.020 | +0.004 ±0.026 | +0.049 ±0.022 | 7.6 | +0.061 ±0.021 | +0.052 ±0.022 | +0.051 ±0.021 | +0.040 ±0.023 | +0.047 ±0.022 | +0.014 ±0.027 | +0.061 ±0.021 | 85.4 |
| popqa | subject@10 | mention-one | 0.999 | -0.008 ±0.006 | +0.000 ±0.000 | +0.000 ±0.000 | -0.002 ±0.003 | +0.000 ±0.000 | -0.013 ±0.007 | +0.000 ±0.000 | 7.5 | +0.000 ±0.000 | +0.000 ±0.000 | +0.000 ±0.000 | -0.002 ±0.003 | -0.001 ±0.002 | -0.014 ±0.007 | +0.000 ±0.000 | 90.2 |
| nq_rear | any@10 | mention-one | 0.979 | -0.011 ±0.007 | -0.009 ±0.006 | -0.002 ±0.003 | -0.016 ±0.008 | -0.003 ±0.003 | -0.053 ±0.014 | -0.003 ±0.003 | 7.5 | -0.002 ±0.003 | -0.009 ±0.006 | -0.005 ±0.004 | -0.017 ±0.008 | -0.008 ±0.006 | -0.052 ±0.014 | -0.002 ±0.003 | 91.7 |

### Dilution: undiluted links kept in the pool (titles resolve to their own corpus first)

| dataset | undiluted [best] edges | surviving in the pool | gold pair linked, undiluted | gold pair linked, pooled |
|---|---|---|---|---|
| hotpotqa | hyperlink 5,026 | 5026 | 812 | 812 |
| 2wikimultihopqa | hyperlink 2,200 | 2200 | 690 | 690 |
| musique | mention-one 11,875 | 11875 | 252 | 252 |
| popqa | mention 8,148 | 8148 | 308 | 308 |
| nq_rear | mention-one 14,862 | 14862 | 339 | 339 |

### Dilution: gain shrink, paired per question (pooled gain - undiluted gain)

| dataset | metric | hybrid undiluted | hybrid pooled | PPR always (best): gain undiluted | PPR always (best): gain pooled | PPR always (best): pooled - undiluted | PPR r=3 t=1.5 (best): gain undiluted | PPR r=3 t=1.5 (best): gain pooled | PPR r=3 t=1.5 (best): pooled - undiluted | 1-hop always (best): gain undiluted | 1-hop always (best): gain pooled | 1-hop always (best): pooled - undiluted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hotpotqa | all@10 | 0.879 | 0.825 | +0.087 | +0.073 | -0.014 ±0.019 | +0.088 | +0.070 | -0.018 ±0.018 | +0.095 | +0.108 | +0.013 ±0.017 |
| 2wikimultihopqa | all@10 | 0.485 | 0.462 | +0.428 | +0.390 | -0.038 ±0.018 | +0.399 | +0.344 | -0.055 ±0.021 | +0.437 | +0.434 | -0.003 ±0.016 |
| musique | all@10 | 0.35 | 0.285 | +0.028 | +0.001 | -0.027 ±0.021 | +0.054 | +0.047 | -0.007 ±0.018 | +0.072 | +0.061 | -0.011 ±0.015 |
| popqa | subject@10 | 0.999 | 0.999 | -0.001 | -0.008 | -0.007 ±0.005 | +0.000 | +0.000 | +0.000 ±0.000 | +0.000 | +0.000 | +0.000 ±0.000 |
| nq_rear | any@10 | 0.983 | 0.979 | -0.007 | -0.011 | -0.004 ±0.006 | -0.002 | -0.003 | -0.001 ±0.003 | -0.002 | -0.002 | +0.000 ±0.003 |
