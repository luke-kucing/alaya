"""Note-vault retrieval eval with graph expansion, zk and Obsidian link modes (#334). Opt-in: ``make eval-vault``.

For each (link mode, size) a seeded vault is generated (``tests/eval/vault/generate.py``),
indexed once, and every query is run through five variants:

- ``search`` / ``search+graph``: ``search_notes`` without and with ``graph_expand``
  (1-hop ``expand_with_graph``, called exactly as the MCP tool calls it);
- ``recall`` / ``recall+ppr``: ``memory_recall`` without and with ``graph_expand``
  (bi-temporal Personalized PageRank in ``graph_store``);
- ``recall+auto``: ``memory_recall`` with ``graph_expand`` left to the multi-hop query gate (#364).

Metrics per variant and query hop type (0 = direct match, 1/2 = gold only reachable by links):
recall@5/@10 of the ranked notes, anchor@10 (the note the query names was retrieved),
gold-in-budget at each token budget (``memory_recall`` output for recall variants; the first
*B* tokens of the result table for search variants), output tokens and median query latency.
No LLM or API key is needed. Full output goes to a log file; only the summary is printed.

    uv run python -m tests.eval.vault.run --sizes 1000 --link-modes zk,obsidian
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
import subprocess
import tempfile
import time
from collections import defaultdict
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tests.eval.vault.generate import LINK_MODES, generate

RESULTS = Path(__file__).parent.parent / "results"
logger = logging.getLogger("vault_eval")

VARIANTS = ("search", "search+graph", "recall", "recall+ppr", "recall+auto")
_SEARCH_ROW_RE = re.compile(r"^\| \[\[.*?\]\] \| `([^`]+)` \|", re.MULTILINE)
_RECALL_HEAD_RE = re.compile(r"^### .*?`([^`]+)`", re.MULTILINE)


def _run_variant(variant: str, query: str, vault: Path, budgets: list[int], cache) -> dict:
    """Ranked paths, latency, and per-budget (gold-visible paths, tokens) for one query."""
    from alaya.index.embedder import clear_query_cache
    from alaya.tokens import count_tokens, truncate_to_tokens
    from alaya.tools import memory
    from alaya.tools.search import search_notes

    clear_query_cache()  # every variant pays its own query embedding
    graph = None if variant.endswith("+auto") else variant.endswith(("+graph", "+ppr"))
    if variant.startswith("search"):
        t = time.perf_counter()
        out = search_notes(query, vault, limit=20, graph_expand=graph, cache=cache)
        ms = (time.perf_counter() - t) * 1000
        ranked = _SEARCH_ROW_RE.findall(out)
        per_budget = {b: (_SEARCH_ROW_RE.findall(truncate_to_tokens(out, b)[0]), min(count_tokens(out), b))
                      for b in budgets}
        return {"ranked": ranked, "ms": ms, "budgets": per_budget}

    real, memo = memory.get_memory_context, {}

    def once(*a, **kw):  # budgets only change packing: search once, time the first call
        if "hits" not in memo:
            t = time.perf_counter()
            memo["hits"] = real(*a, **kw)
            memo["ms"] = (time.perf_counter() - t) * 1000
        return memo["hits"]

    per_budget = {}
    with patch.object(memory, "get_memory_context", once):
        for b in budgets:
            out = memory.memory_recall(query, vault, budget_tokens=b, graph_expand=graph)
            per_budget[b] = (_RECALL_HEAD_RE.findall(out), count_tokens(out))
    ranked = list(dict.fromkeys(h["path"] for h in memo.get("hits") or []))
    return {"ranked": ranked, "ms": memo.get("ms", 0.0), "budgets": per_budget}


def run_vault(mode: str, n_notes: int, seed: int, per_hop: int | None, budgets: list[int],
              variants: list[str]) -> tuple[list[dict], dict]:
    """Generate, index and query one vault; returns per-(query, variant) rows and index cost."""
    from alaya.cache import VaultMetadataCache
    from alaya.index.reindex import reindex_all
    from alaya.index.store import get_store, reset_store

    with tempfile.TemporaryDirectory(prefix=f"alaya-vault-{mode}-") as tmp:
        vault = Path(tmp)
        queries = generate(vault, n_notes, seed, mode)
        if per_hop is not None:
            queries = [q for q in queries if int(q["id"].split("-")[1]) < per_hop]
        t0 = time.monotonic()
        store = get_store(vault)
        indexed = reindex_all(vault, store)  # also fills the SQLite graph store PPR reads
        store.ensure_fts_index()
        cost = {"link_mode": mode, "notes": n_notes, "queries": len(queries), "chunks": indexed.chunks_created,
                "index_seconds": round(time.monotonic() - t0, 1)}
        cache = VaultMetadataCache(vault)
        cache.warm()  # the MCP server passes a warm cache; without it expand_with_graph rereads the vault
        rows = []
        for i, q in enumerate(queries, 1):
            logger.info("%s/%d query %d/%d %s", mode, n_notes, i, len(queries), q["id"])
            for variant in variants:
                r = _run_variant(variant, q["query"], vault, budgets, cache)
                gold = set(q["gold"])
                rows.append({
                    "link_mode": mode, "notes": n_notes, "variant": variant, "id": q["id"], "hops": q["hops"],
                    "ranked": r["ranked"][:20], "gold": q["gold"], "anchor": q["anchor"],
                    "query_ms": round(r["ms"], 1),
                    "in_budget": {str(b): gold <= set(paths) for b, (paths, _) in r["budgets"].items()},
                    "tokens": {str(b): tok for b, (_, tok) in r["budgets"].items()},
                })
        reset_store()
    return rows, cost


def summarize(rows: list[dict]) -> list[dict]:
    """Mean metrics per (link mode, size, variant, hop type), with an ``all`` hop row."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        for hops in ("all", str(r["hops"])):
            groups[(r["link_mode"], r["notes"], r["variant"], hops)].append(r)
    order = {v: i for i, v in enumerate(VARIANTS)}
    out = []
    for (mode, notes, variant, hops), rs in sorted(groups.items(), key=lambda kv: (
            kv[0][0], kv[0][1], order.get(kv[0][2], 99), kv[0][3] != "all", kv[0][3])):
        n = len(rs)
        row = {"link_mode": mode, "notes": notes, "variant": variant, "hops": hops, "n": n,
               "median_ms": round(statistics.median(r["query_ms"] for r in rs), 1)}
        for k in (5, 10):
            row[f"recall@{k}"] = round(sum(set(r["gold"]) <= set(r["ranked"][:k]) for r in rs) / n, 3)
        row["anchor@10"] = round(sum(r["anchor"] in r["ranked"][:10] for r in rs) / n, 3)
        for b in rs[0]["in_budget"]:
            row[f"gold@{b}"] = round(sum(r["in_budget"][b] for r in rs) / n, 3)
            row[f"tokens@{b}"] = round(sum(r["tokens"][b] for r in rs) / n)
        out.append(row)
    return out


def markdown(summary: list[dict], costs: list[dict], meta: dict) -> str:
    budgets = meta["budgets"]
    lines = [f"# Vault retrieval with graph expansion — {meta['date']} @ {meta['git_sha']}", "",
             f"Seed {meta['seed']}, embedder `{meta['embedder']}`, {meta['minutes']} min.", ""]
    for c in costs:
        lines.append(f"- {c['link_mode']}, {c['notes']} notes: {c['queries']} queries, {c['chunks']} chunks, "
                     f"indexed in {c['index_seconds']} s")
    lines += ["", "| link mode | notes | variant | hops | n | recall@5 | recall@10 | anchor@10 | "
              + " | ".join(f"gold@{b}" for b in budgets) + f" | tokens@{budgets[-1]} | median ms |",
              "|---|---|---|---|---|---|---|---|" + "---|" * len(budgets) + "---|---|"]
    for r in summary:
        gold = " | ".join(f"{r[f'gold@{b}']:.3f}" for b in budgets)
        lines.append(f"| {r['link_mode']} | {r['notes']} | {r['variant']} | {r['hops']} | {r['n']} | "
                     f"{r['recall@5']:.3f} | {r['recall@10']:.3f} | {r['anchor@10']:.3f} | {gold} | "
                     f"{r[f'tokens@{budgets[-1]}']} | {r['median_ms']} |")
    return "\n".join(lines) + "\n"


def _write(stem: Path, meta: dict, rows: list[dict], costs: list[dict]) -> None:
    summary = summarize(rows)
    Path(f"{stem}.json").write_text(json.dumps(
        {"meta": meta, "summary": summary, "costs": costs, "rows": rows}, indent=1))
    text = markdown(summary, costs, meta)
    Path(f"{stem}.md").write_text(text)
    print(text)
    print(f"Results: {stem}.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", default="1000", help="vault sizes in notes, comma-separated")
    p.add_argument("--link-modes", default=",".join(LINK_MODES))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--per-hop", type=int, default=None, help="queries per hop type (default: all, up to 50)")
    p.add_argument("--budgets", default="1000,2000,4000")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--merge", nargs="+", type=Path, default=None, help="merge result JSON files and summarize")
    args = p.parse_args(argv)
    if args.merge:
        return merge(args.merge)

    sizes = [int(s) for s in args.sizes.split(",")]
    modes = args.link_modes.split(",")
    variants = args.variants.split(",")
    budgets = [int(b) for b in args.budgets.split(",")]
    for bad, allowed in ((set(modes) - set(LINK_MODES), LINK_MODES), (set(variants) - set(VARIANTS), VARIANTS)):
        if bad:
            p.error(f"unknown {', '.join(sorted(bad))}; choose from {', '.join(allowed)}")

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         check=False).stdout.strip() or "nogit"
    stem = RESULTS / f"vault-{date.today().isoformat()}-{sha}-{'_'.join(modes)}-{'_'.join(map(str, sizes))}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=f"{stem}.log", level=logging.INFO, force=True,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    from alaya.index.embedder import clear_query_cache, embed_query
    from alaya.index.models import get_active_model

    embed_query("warmup")  # load the model before any query is timed
    clear_query_cache()
    start = time.monotonic()
    rows, costs = [], []
    for mode in modes:
        for n in sizes:
            r, cost = run_vault(mode, n, args.seed, args.per_hop, budgets, variants)
            rows += r
            costs.append(cost)
    meta = {"date": date.today().isoformat(), "git_sha": sha, "seed": args.seed, "sizes": sizes,
            "link_modes": modes, "per_hop": args.per_hop, "budgets": budgets, "variants": variants,
            "embedder": get_active_model().key, "minutes": round((time.monotonic() - start) / 60, 1)}
    _write(stem, meta, rows, costs)
    return 0


def merge(paths: list[Path]) -> int:
    """Combine per-(mode, size) result files into one summary."""
    parts = [json.loads(p.read_text()) for p in paths]
    first = parts[0]["meta"]
    meta = {**first, "sizes": sorted({s for d in parts for s in d["meta"]["sizes"]}),
            "link_modes": sorted({m for d in parts for m in d["meta"]["link_modes"]}),
            "minutes": max(d["meta"]["minutes"] for d in parts)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    _write(RESULTS / f"vault-{meta['date']}-{meta['git_sha']}", meta,
           [r for d in parts for r in d["rows"]], [c for d in parts for c in d["costs"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
