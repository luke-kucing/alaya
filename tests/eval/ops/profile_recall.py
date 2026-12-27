"""Where one ``memory_recall`` spends its time as the vault grows (#387). A diagnosis script, not a CI eval.

Per size: generate the ops harness's synthetic Obsidian vault (seed 0) under ``--work`` and index it the
normal way (``reindex_all``: one delete + ``table.add`` per note, then the FTS index). The vault and a
pristine copy of its index are kept, so reruns skip indexing. Then:

1. LanceDB layout: fragments, versions, files under data/ and _deletions/, indices and unindexed rows;
2. in-process ``memory_recall`` over the harness's 50 queries with a timer on every stage (monkeypatched,
   ``src/`` untouched), plus the LanceDB vector-only, vector-with-projection and FTS-only queries alone;
3. ``table.optimize()`` (compaction, old-version cleanup, index update), the layout again, step 2 again.

Each pass starts with a cold query-embedding cache and follows a discarded warm-up.

    uv run --no-sync python -m tests.eval.ops.profile_recall --sizes 1000,5000 --work /tmp/alaya-prof

``--profile`` also writes a cProfile top-40 (cumulative) to ``<work>/<n>/cprofile.txt``.
"""
from __future__ import annotations

import argparse
import cProfile
import functools
import importlib
import io
import json
import os
import pstats
import shutil
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from tests.eval.ops.run import N_QUERIES, percentile
from tests.eval.vault.generate import generate

# (row, module[:class], attribute). Times are inclusive: indented rows run inside the row above them.
STAGES = [
    ("embed query", "alaya.index.embedder", "embed_query"),
    ("store.count() / count_rows", "alaya.index.store:VaultStore", "count"),
    ("LanceDB hybrid query (vector + FTS + RRF)", "alaya.index.store", "_hybrid_search_native"),
    ("dedup by path", "alaya.index.store", "_dedup_by_path"),
    ("routed search, all calls (1 + corrective retries)", "alaya.tools.search", "_run_routed_search"),
    ("_weigh_memory (frontmatter read per hit note)", "alaya.tools.memory", "_weigh_memory"),
    ("graph expansion (PPR), gated by _ASKS_VIA", "alaya.index.graph_rag", "expand_with_bitemporal_graph"),
    ("  of which _load_resolved_graph (whole graph)", "alaya.index.graph_store:SqliteGraphStore",
     "_load_resolved_graph"),
    ("_prefer_newer", "alaya.tools.memory", "_prefer_newer"),
    ("get_memory_context (all of the above)", "alaya.tools.memory", "get_memory_context"),
    ("_note_day (frontmatter read per returned note)", "alaya.tools.memory", "_note_day"),
    ("_note_excerpt (whole-note read + BM25 over turns)", "alaya.tools.memory", "_note_excerpt"),
]

_acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])  # stage -> [seconds, calls] for one recall


def _instrument() -> None:
    for label, target, attr in STAGES:
        mod_name, _, cls = target.partition(":")
        owner = importlib.import_module(mod_name)
        owner = getattr(owner, cls) if cls else owner
        fn = getattr(owner, attr)

        @functools.wraps(fn)
        def timed(*a, _fn=fn, _label=label, **kw):
            t = time.perf_counter()
            try:
                return _fn(*a, **kw)
            finally:
                _acc[_label][0] += time.perf_counter() - t
                _acc[_label][1] += 1

        setattr(owner, attr, timed)


def _cold_embed_cache() -> None:
    import alaya.index.embedder as emb

    emb._embed_query_cached = None  # recreated empty on the next embed_query


def build(vault: Path, n: int, pristine: Path) -> tuple[list[str], float | None]:
    """Generate and index once; afterwards restore the index from *pristine* so every run starts equal."""
    from alaya.backend.config import get_backend, resolve_data_dir
    from alaya.index.reindex import reindex_all
    from alaya.index.store import get_store

    queries = [q["query"] for q in generate(vault, n, 0, "obsidian")] if not vault.exists() else None
    if queries is None:  # generate is deterministic: regenerate into a throwaway dir for the queries
        tmp = vault.parent / "q-tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        queries = [q["query"] for q in generate(tmp, n, 0, "obsidian")]
        shutil.rmtree(tmp)
    data = resolve_data_dir(vault)
    index_s = None
    if not pristine.exists():
        os.environ["ALAYA_VAULT_DIR"] = str(vault)
        store = get_store(vault, data_dir=get_backend(vault).config.vectors_dir)
        t = time.perf_counter()
        reindex_all(vault, store)
        store.ensure_fts_index()
        index_s = time.perf_counter() - t
        shutil.copytree(data, pristine)
    else:
        shutil.rmtree(data)
        shutil.copytree(pristine, data)
    return queries, index_s


def layout(table, table_dir: Path) -> dict:
    st = table.stats()
    out = {"rows": st["num_rows"], "deleted_rows": st["num_deleted_rows"],
           "fragments": st["fragment_stats"]["num_fragments"],
           "small_fragments": st["fragment_stats"]["num_small_fragments"],
           "versions": len(table.list_versions())}
    for sub in ("data", "_deletions", "_versions", "_indices"):
        d = table_dir / sub
        out[f"files_{sub.strip('_')}"] = sum(1 for p in d.rglob("*") if p.is_file()) if d.exists() else 0
    out["disk_mb"] = round(sum(p.stat().st_size for p in table_dir.rglob("*") if p.is_file()) / 2**20, 1)
    out["indices"] = {i.name: {"type": str(i.index_type), "indexed": i.num_indexed_rows,
                               "unindexed": i.num_unindexed_rows} for i in table.list_indices()}
    return out


def recall_pass(vault: Path, queries: list[str]) -> dict:
    from alaya.index.embedder import embed_query
    from alaya.tools.memory import _ASKS_VIA, memory_recall

    for q in queries[-5:]:  # warm-up, discarded
        memory_recall(q, vault)
    _cold_embed_cache()
    totals, gated, per_stage = [], [], defaultdict(lambda: [0.0, 0])
    for q in queries[:N_QUERIES]:
        _acc.clear()
        t = time.perf_counter()
        memory_recall(q, vault)
        totals.append((time.perf_counter() - t) * 1000)
        gated.append(bool(_ASKS_VIA.search(q)))
        for label, (s, c) in _acc.items():
            per_stage[label][0] += s * 1000
            per_stage[label][1] += c
    nq = len(totals)
    out = {"p50": percentile(totals, 50), "p95": percentile(totals, 95), "mean": sum(totals) / nq,
           "gated": sum(gated),
           "stages": {label: {"ms_per_recall": s / nq, "calls_per_recall": c / nq}
                      for label, (s, c) in per_stage.items()}}

    # The same table queries alone, embeddings already cached: split the hybrid call into its parts.
    from alaya.index.store import get_store

    table = get_store(vault)._get_table()
    vecs = [embed_query(q).tolist() for q in queries[:N_QUERIES]]
    probes = {
        "vector only, all columns": lambda q, v: table.search(v, vector_column_name="vector")
        .metric("cosine").limit(80).to_list(),
        "vector only, path+chunk_index": lambda q, v: table.search(v, vector_column_name="vector")
        .metric("cosine").select(["path", "chunk_index"]).limit(80).to_list(),
        "FTS only": lambda q, v: table.search(q, query_type="fts").limit(80).to_list(),
        "count_rows": lambda q, v: table.count_rows(),
    }
    out["probes"] = {}
    for name, fn in probes.items():
        lat = []
        for q, v in zip(queries[:N_QUERIES], vecs):
            t = time.perf_counter()
            fn(q, v)
            lat.append((time.perf_counter() - t) * 1000)
        out["probes"][name] = percentile(lat, 50)
    return out


def run_size(n: int, work: Path, profile: bool) -> dict:
    from alaya.backend.config import get_backend
    from alaya.index.store import _TABLE_NAME, get_store, reset_store

    root = work / str(n)
    root.mkdir(parents=True, exist_ok=True)
    vault = root / "vault"
    queries, index_s = build(vault, n, root / "pristine-data")
    os.environ["ALAYA_VAULT_DIR"] = str(vault)
    reset_store()
    store = get_store(vault, data_dir=get_backend(vault).config.vectors_dir)
    table = store._get_table()
    table_dir = Path(store.db_path) / f"{_TABLE_NAME}.lance"
    res = {"notes": n, "index_s": index_s, "before": {"layout": layout(table, table_dir)}}

    t = time.perf_counter()
    store.ensure_fts_index()  # what the first recall in every new server process pays (replace=True)
    res["fts_rebuild_s"] = time.perf_counter() - t
    # The harness's first 50 queries are all hops=0 at >= 1k notes, so none reaches graph expansion;
    # time the multi-hop queries (the _ASKS_VIA gate's target) as a second set.
    from alaya.tools.memory import _ASKS_VIA

    hops = [q for q in queries[N_QUERIES:] if _ASKS_VIA.search(q)][:N_QUERIES]
    res["before"]["recall"] = recall_pass(vault, queries)
    res["before"]["recall_hops"] = recall_pass(vault, hops)
    if profile:
        _cold_embed_cache()
        prof = cProfile.Profile()
        prof.enable()
        from alaya.tools.memory import memory_recall
        for q in queries[:N_QUERIES]:
            memory_recall(q, vault)
        prof.disable()
        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(40)
        (root / "cprofile.txt").write_text(buf.getvalue())

    t = time.perf_counter()
    table.optimize(cleanup_older_than=timedelta(0), delete_unverified=True)
    res["optimize_s"] = time.perf_counter() - t
    res["after"] = {"layout": layout(store._get_table(), table_dir), "recall": recall_pass(vault, queries),
                    "recall_hops": recall_pass(vault, hops)}
    return res


def markdown(r: dict) -> str:
    b, a = r["before"], r["after"]
    lines = [f"### {r['notes']} notes", "",
             f"index {r['index_s'] or 0:.0f} s (0 = reused), FTS rebuild on first recall {r['fts_rebuild_s']:.2f} s, "
             f"optimize {r['optimize_s']:.2f} s; _ASKS_VIA gate passed by {b['recall']['gated']}/{N_QUERIES} harness "
             f"and {b['recall_hops']['gated']}/{N_QUERIES} multi-hop queries",
             "", "| layout | before | after optimize |", "|---|---:|---:|"]
    for k in ("rows", "deleted_rows", "fragments", "small_fragments", "versions", "files_data", "files_deletions",
              "files_versions", "disk_mb"):
        lines.append(f"| {k} | {b['layout'][k]} | {a['layout'][k]} |")
    lines.append(f"| indices | {b['layout']['indices']} | {a['layout']['indices']} |")
    lines += ["", "ms per recall (calls per recall). Harness = ops.md's 50 queries; multi-hop = next 50 gated queries.",
              "", "| stage | harness, before | harness, after optimize | multi-hop, before | multi-hop, after |",
              "|---|---:|---:|---:|---:|"]
    zero = {"ms_per_recall": 0, "calls_per_recall": 0}
    sets = [(b, "recall"), (a, "recall"), (b, "recall_hops"), (a, "recall_hops")]
    for label, *_ in STAGES:
        cells = [s[k]["stages"].get(label, zero) for s, k in sets]
        lines.append(f"| {label} | " + " | ".join(
            f"{c['ms_per_recall']:.1f} ({c['calls_per_recall']:.2f})" for c in cells) + " |")
    for side in ("mean", "p50", "p95"):
        lines.append(f"| memory_recall {side} | " + " | ".join(f"{s[k][side]:.1f}" for s, k in sets) + " |")
    lines += ["", "| LanceDB probe, p50 ms | before | after |", "|---|---:|---:|"]
    for k in b["recall"]["probes"]:
        lines.append(f"| {k} | {b['recall']['probes'][k]:.2f} | {a['recall']['probes'][k]:.2f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", default="1000,5000")
    p.add_argument("--work", type=Path, required=True, help="kept between runs: vaults and pristine indexes")
    p.add_argument("--profile", action="store_true")
    args = p.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    _instrument()
    for n in (int(s) for s in args.sizes.split(",")):
        r = run_size(n, args.work, args.profile)
        (args.work / f"recall-scaling-{n}.json").write_text(json.dumps(r, indent=1, default=str))
        print(markdown(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
