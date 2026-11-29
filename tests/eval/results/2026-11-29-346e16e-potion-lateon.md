# LongMemEval-S retrieval — 2026-11-29 @ 346e16e

500 questions (all per type, seed 0), embedder `potion-retrieval-32m`, reranker `lateon`, 27.0 min.

Per question: 106845 haystack tokens, 332 chunks, indexed in 1.4 s.

| variant | recall_any@5 | recall_all@5 | recall_any@10 | recall_all@10 | median query ms | p95 query ms |
|---|---|---|---|---|---|---|
| base | 0.970 | 0.889 | 0.989 | 0.953 | 37.0 | 63.6 |
| bm25 | 0.968 | 0.857 | 0.983 | 0.911 | 18.4 | 43.0 |
| c1 | 0.968 | 0.885 | 0.989 | 0.957 | 20.1 | 27.2 |
| decide-rel-2 | 0.996 | 0.943 | 0.998 | 0.977 | 25610.6 | 31208.7 |
| dense | 0.949 | 0.862 | 0.979 | 0.938 | 13.4 | 30.4 |
| rerank | 0.994 | 0.938 | 0.998 | 0.979 | 25599.8 | 31434.8 |

| variant | budget | abstention n | abstain_rate (0 returned) | avg returned | context tokens |
|---|---|---|---|---|---|
| base | 1000 | 30 | 0.000 | 3.0 | 994 |
| base | 2000 | 30 | 0.000 | 4.8 | 1982 |
| base | 4000 | 30 | 0.000 | 8.1 | 3979 |
| bm25 | 1000 | 30 | 0.000 | 2.9 | 997 |
| bm25 | 2000 | 30 | 0.000 | 5.5 | 1987 |
| bm25 | 4000 | 30 | 0.000 | 10.5 | 3912 |
| c1 | 1000 | 30 | 0.000 | 3.0 | 994 |
| c1 | 2000 | 30 | 0.000 | 5.3 | 1973 |
| c1 | 4000 | 30 | 0.000 | 10.9 | 3978 |
| decide-rel-2 | 1000 | 30 | 0.000 | 3.0 | 989 |
| decide-rel-2 | 2000 | 30 | 0.000 | 5.0 | 1988 |
| decide-rel-2 | 4000 | 30 | 0.000 | 8.0 | 3971 |
| dense | 1000 | 30 | 0.000 | 3.1 | 990 |
| dense | 2000 | 30 | 0.000 | 5.6 | 1980 |
| dense | 4000 | 30 | 0.000 | 11.3 | 3978 |
| rerank | 1000 | 30 | 0.000 | 3.0 | 992 |
| rerank | 2000 | 30 | 0.000 | 4.9 | 1985 |
| rerank | 4000 | 30 | 0.000 | 8.1 | 3969 |

| variant | budget | question type | n | recall_any | recall_all | evidence_hit | sessions returned | context tokens |
|---|---|---|---|---|---|---|---|---|
| base | 1000 | all | 470 | 0.951 | 0.809 | 0.645 | 3.0 | 996 |
| base | 1000 | knowledge-update | 72 | 1.000 | 0.958 | 0.778 | 3.0 | 993 |
| base | 1000 | multi-session | 121 | 0.983 | 0.686 | 0.702 | 3.0 | 991 |
| base | 1000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 3.0 | 1019 |
| base | 1000 | single-session-preference | 30 | 0.667 | 0.667 | 0.300 | 3.0 | 986 |
| base | 1000 | single-session-user | 64 | 0.969 | 0.969 | 0.500 | 3.0 | 991 |
| base | 1000 | temporal-reasoning | 127 | 0.929 | 0.709 | 0.661 | 3.1 | 999 |
| base | 2000 | all | 470 | 0.974 | 0.898 | 0.783 | 4.9 | 1992 |
| base | 2000 | knowledge-update | 72 | 1.000 | 0.972 | 0.889 | 4.8 | 1989 |
| base | 2000 | multi-session | 121 | 0.992 | 0.868 | 0.851 | 4.9 | 1988 |
| base | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.857 | 4.8 | 2009 |
| base | 2000 | single-session-preference | 30 | 0.867 | 0.867 | 0.433 | 5.3 | 1989 |
| base | 2000 | single-session-user | 64 | 0.984 | 0.984 | 0.656 | 4.8 | 1984 |
| base | 2000 | temporal-reasoning | 127 | 0.953 | 0.803 | 0.772 | 4.9 | 1993 |
| base | 4000 | all | 470 | 0.987 | 0.943 | 0.881 | 8.1 | 3981 |
| base | 4000 | knowledge-update | 72 | 1.000 | 1.000 | 0.917 | 7.9 | 3977 |
| base | 4000 | multi-session | 121 | 1.000 | 0.926 | 0.967 | 8.0 | 3979 |
| base | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.929 | 8.4 | 3997 |
| base | 4000 | single-session-preference | 30 | 0.900 | 0.900 | 0.600 | 9.0 | 3975 |
| base | 4000 | single-session-user | 64 | 1.000 | 1.000 | 0.812 | 8.2 | 3973 |
| base | 4000 | temporal-reasoning | 127 | 0.976 | 0.882 | 0.858 | 8.0 | 3983 |
| bm25 | 1000 | all | 470 | 0.936 | 0.762 | 0.687 | 3.0 | 993 |
| bm25 | 1000 | knowledge-update | 72 | 1.000 | 0.958 | 0.833 | 3.0 | 996 |
| bm25 | 1000 | multi-session | 121 | 0.959 | 0.537 | 0.694 | 3.0 | 991 |
| bm25 | 1000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.768 | 3.0 | 1020 |
| bm25 | 1000 | single-session-preference | 30 | 0.633 | 0.633 | 0.333 | 2.9 | 988 |
| bm25 | 1000 | single-session-user | 64 | 0.984 | 0.984 | 0.578 | 2.9 | 966 |
| bm25 | 1000 | temporal-reasoning | 127 | 0.898 | 0.677 | 0.701 | 3.0 | 997 |
| bm25 | 2000 | all | 470 | 0.970 | 0.864 | 0.721 | 5.5 | 1980 |
| bm25 | 2000 | knowledge-update | 72 | 1.000 | 0.986 | 0.833 | 5.5 | 1985 |
| bm25 | 2000 | multi-session | 121 | 0.992 | 0.769 | 0.760 | 5.5 | 1985 |
| bm25 | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.768 | 5.4 | 2008 |
| bm25 | 2000 | single-session-preference | 30 | 0.833 | 0.833 | 0.400 | 5.6 | 1989 |
| bm25 | 2000 | single-session-user | 64 | 1.000 | 1.000 | 0.578 | 5.3 | 1914 |
| bm25 | 2000 | temporal-reasoning | 127 | 0.937 | 0.764 | 0.748 | 5.5 | 1991 |
| bm25 | 4000 | all | 470 | 0.983 | 0.911 | 0.745 | 10.6 | 3951 |
| bm25 | 4000 | knowledge-update | 72 | 1.000 | 0.986 | 0.833 | 10.7 | 3975 |
| bm25 | 4000 | multi-session | 121 | 0.992 | 0.843 | 0.818 | 10.6 | 3965 |
| bm25 | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.768 | 10.5 | 3999 |
| bm25 | 4000 | single-session-preference | 30 | 0.867 | 0.867 | 0.400 | 10.9 | 3975 |
| bm25 | 4000 | single-session-user | 64 | 1.000 | 1.000 | 0.594 | 10.2 | 3783 |
| bm25 | 4000 | temporal-reasoning | 127 | 0.976 | 0.858 | 0.772 | 10.6 | 3982 |
| c1 | 1000 | all | 470 | 0.951 | 0.809 | 0.645 | 3.0 | 996 |
| c1 | 1000 | knowledge-update | 72 | 1.000 | 0.958 | 0.778 | 3.0 | 993 |
| c1 | 1000 | multi-session | 121 | 0.983 | 0.686 | 0.702 | 3.0 | 991 |
| c1 | 1000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 3.0 | 1018 |
| c1 | 1000 | single-session-preference | 30 | 0.667 | 0.667 | 0.300 | 3.0 | 986 |
| c1 | 1000 | single-session-user | 64 | 0.969 | 0.969 | 0.500 | 3.0 | 990 |
| c1 | 1000 | temporal-reasoning | 127 | 0.929 | 0.709 | 0.661 | 3.1 | 999 |
| c1 | 2000 | all | 470 | 0.977 | 0.913 | 0.685 | 5.5 | 1986 |
| c1 | 2000 | knowledge-update | 72 | 1.000 | 1.000 | 0.792 | 5.5 | 1981 |
| c1 | 2000 | multi-session | 121 | 0.992 | 0.876 | 0.802 | 5.6 | 1983 |
| c1 | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 5.6 | 2004 |
| c1 | 2000 | single-session-preference | 30 | 0.867 | 0.867 | 0.400 | 5.8 | 1988 |
| c1 | 2000 | single-session-user | 64 | 0.984 | 0.984 | 0.500 | 5.5 | 1977 |
| c1 | 2000 | temporal-reasoning | 127 | 0.961 | 0.835 | 0.685 | 5.5 | 1989 |
| c1 | 4000 | all | 470 | 0.989 | 0.964 | 0.696 | 10.9 | 3978 |
| c1 | 4000 | knowledge-update | 72 | 1.000 | 1.000 | 0.792 | 10.9 | 3975 |
| c1 | 4000 | multi-session | 121 | 1.000 | 0.967 | 0.810 | 10.9 | 3975 |
| c1 | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 11.0 | 3993 |
| c1 | 4000 | single-session-preference | 30 | 0.933 | 0.933 | 0.433 | 11.5 | 3974 |
| c1 | 4000 | single-session-user | 64 | 1.000 | 1.000 | 0.516 | 10.9 | 3970 |
| c1 | 4000 | temporal-reasoning | 127 | 0.976 | 0.913 | 0.701 | 10.8 | 3979 |
| decide-rel-2 | 1000 | all | 470 | 0.985 | 0.855 | 0.685 | 3.0 | 995 |
| decide-rel-2 | 1000 | knowledge-update | 72 | 1.000 | 0.972 | 0.750 | 3.0 | 991 |
| decide-rel-2 | 1000 | multi-session | 121 | 1.000 | 0.702 | 0.769 | 3.0 | 991 |
| decide-rel-2 | 1000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.607 | 3.1 | 1021 |
| decide-rel-2 | 1000 | single-session-preference | 30 | 0.933 | 0.933 | 0.367 | 2.8 | 989 |
| decide-rel-2 | 1000 | single-session-user | 64 | 0.984 | 0.984 | 0.516 | 3.0 | 990 |
| decide-rel-2 | 1000 | temporal-reasoning | 127 | 0.969 | 0.787 | 0.764 | 3.0 | 995 |
| decide-rel-2 | 2000 | all | 470 | 0.996 | 0.947 | 0.791 | 4.9 | 1991 |
| decide-rel-2 | 2000 | knowledge-update | 72 | 1.000 | 0.986 | 0.833 | 4.8 | 1989 |
| decide-rel-2 | 2000 | multi-session | 121 | 1.000 | 0.926 | 0.876 | 5.0 | 1990 |
| decide-rel-2 | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.839 | 4.6 | 2007 |
| decide-rel-2 | 2000 | single-session-preference | 30 | 0.967 | 0.967 | 0.567 | 4.8 | 1984 |
| decide-rel-2 | 2000 | single-session-user | 64 | 1.000 | 1.000 | 0.594 | 4.7 | 1980 |
| decide-rel-2 | 2000 | temporal-reasoning | 127 | 0.992 | 0.890 | 0.819 | 5.0 | 1994 |
| decide-rel-2 | 4000 | all | 470 | 0.998 | 0.974 | 0.883 | 8.2 | 3981 |
| decide-rel-2 | 4000 | knowledge-update | 72 | 1.000 | 0.986 | 0.958 | 8.0 | 3976 |
| decide-rel-2 | 4000 | multi-session | 121 | 1.000 | 0.967 | 0.967 | 8.0 | 3978 |
| decide-rel-2 | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.911 | 8.2 | 3999 |
| decide-rel-2 | 4000 | single-session-preference | 30 | 1.000 | 1.000 | 0.667 | 8.2 | 3977 |
| decide-rel-2 | 4000 | single-session-user | 64 | 1.000 | 1.000 | 0.750 | 8.3 | 3973 |
| decide-rel-2 | 4000 | temporal-reasoning | 127 | 0.992 | 0.945 | 0.866 | 8.4 | 3983 |
| dense | 1000 | all | 470 | 0.934 | 0.747 | 0.545 | 3.1 | 996 |
| dense | 1000 | knowledge-update | 72 | 1.000 | 0.861 | 0.667 | 3.1 | 995 |
| dense | 1000 | multi-session | 121 | 0.967 | 0.587 | 0.587 | 3.0 | 992 |
| dense | 1000 | single-session-assistant | 56 | 0.982 | 0.982 | 0.661 | 3.1 | 1011 |
| dense | 1000 | single-session-preference | 30 | 0.667 | 0.667 | 0.233 | 3.2 | 988 |
| dense | 1000 | single-session-user | 64 | 0.938 | 0.938 | 0.359 | 3.1 | 989 |
| dense | 1000 | temporal-reasoning | 127 | 0.906 | 0.654 | 0.551 | 3.1 | 999 |
| dense | 2000 | all | 470 | 0.960 | 0.881 | 0.606 | 5.7 | 1986 |
| dense | 2000 | knowledge-update | 72 | 1.000 | 0.931 | 0.694 | 5.6 | 1985 |
| dense | 2000 | multi-session | 121 | 0.975 | 0.868 | 0.719 | 5.7 | 1984 |
| dense | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 6.0 | 2000 |
| dense | 2000 | single-session-preference | 30 | 0.833 | 0.833 | 0.233 | 6.0 | 1982 |
| dense | 2000 | single-session-user | 64 | 0.953 | 0.953 | 0.406 | 5.6 | 1979 |
| dense | 2000 | temporal-reasoning | 127 | 0.937 | 0.787 | 0.614 | 5.7 | 1986 |
| dense | 4000 | all | 470 | 0.983 | 0.951 | 0.626 | 11.4 | 3977 |
| dense | 4000 | knowledge-update | 72 | 1.000 | 0.986 | 0.694 | 11.2 | 3969 |
| dense | 4000 | multi-session | 121 | 1.000 | 0.959 | 0.744 | 11.2 | 3974 |
| dense | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.661 | 11.8 | 3992 |
| dense | 4000 | single-session-preference | 30 | 0.900 | 0.900 | 0.300 | 12.0 | 3977 |
| dense | 4000 | single-session-user | 64 | 0.969 | 0.969 | 0.422 | 11.0 | 3970 |
| dense | 4000 | temporal-reasoning | 127 | 0.976 | 0.906 | 0.638 | 11.5 | 3980 |
| rerank | 1000 | all | 470 | 0.985 | 0.855 | 0.687 | 3.0 | 995 |
| rerank | 1000 | knowledge-update | 72 | 1.000 | 0.972 | 0.750 | 3.0 | 989 |
| rerank | 1000 | multi-session | 121 | 1.000 | 0.711 | 0.769 | 3.0 | 991 |
| rerank | 1000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.607 | 3.1 | 1022 |
| rerank | 1000 | single-session-preference | 30 | 0.900 | 0.900 | 0.367 | 2.8 | 987 |
| rerank | 1000 | single-session-user | 64 | 0.984 | 0.984 | 0.516 | 3.0 | 990 |
| rerank | 1000 | temporal-reasoning | 127 | 0.976 | 0.787 | 0.772 | 3.1 | 995 |
| rerank | 2000 | all | 470 | 0.994 | 0.940 | 0.791 | 4.9 | 1991 |
| rerank | 2000 | knowledge-update | 72 | 1.000 | 0.986 | 0.833 | 4.8 | 1990 |
| rerank | 2000 | multi-session | 121 | 1.000 | 0.909 | 0.868 | 5.0 | 1991 |
| rerank | 2000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.839 | 4.7 | 2009 |
| rerank | 2000 | single-session-preference | 30 | 0.933 | 0.933 | 0.567 | 4.8 | 1981 |
| rerank | 2000 | single-session-user | 64 | 1.000 | 1.000 | 0.594 | 4.7 | 1979 |
| rerank | 2000 | temporal-reasoning | 127 | 0.992 | 0.890 | 0.827 | 5.0 | 1993 |
| rerank | 4000 | all | 470 | 0.996 | 0.974 | 0.885 | 8.2 | 3981 |
| rerank | 4000 | knowledge-update | 72 | 1.000 | 0.986 | 0.958 | 8.1 | 3978 |
| rerank | 4000 | multi-session | 121 | 1.000 | 0.975 | 0.967 | 8.0 | 3979 |
| rerank | 4000 | single-session-assistant | 56 | 1.000 | 1.000 | 0.911 | 8.3 | 3997 |
| rerank | 4000 | single-session-preference | 30 | 0.967 | 0.967 | 0.633 | 8.1 | 3976 |
| rerank | 4000 | single-session-user | 64 | 1.000 | 1.000 | 0.766 | 8.2 | 3974 |
| rerank | 4000 | temporal-reasoning | 127 | 0.992 | 0.945 | 0.874 | 8.4 | 3983 |
