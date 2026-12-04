"""Running-cost eval: what it costs to run alaya as an MCP server (#332). Opt-in: ``make eval-ops``.

For each vault size (``tests/eval/vault/generate.py``, Obsidian mode so no ``zk`` binary is needed):

- full index in a child process: wall time, notes/s and peak RSS of that process;
- the real server (``alaya.server:main``, stdio) spawned through the ``fastmcp`` client:
  connect time and time to the first ``memory_recall`` response, with models cached;
- the same with a cold model cache (empty ``FASTEMBED_CACHE_PATH``; downloads the model),
  at the smallest size only since it does not depend on vault size;
- ``memory_recall`` p50/p95 over about 50 queries, as seen by the MCP client (includes MCP overhead);
- edit-to-searchable: with the server's watcher running, append a unique token to one note and
  poll ``memory_recall`` until it shows up (timeout 60 s).

Every number is the median over ``--repeats``. Runners are noisy: compare only within one run.

    uv run python -m tests.eval.ops.run --sizes 100,1000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import secrets
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from tests.eval.vault.generate import generate

RESULTS = Path(__file__).parent.parent / "results"
EDIT_TIMEOUT_S = 60.0
POLL_S = 0.1
N_QUERIES = 50

_INDEX_CHILD = """
import time
from pathlib import Path
from alaya.backend.config import get_backend, get_vault_root
from alaya.index.reindex import reindex_all
from alaya.index.store import get_store
v = get_vault_root()
store = get_store(v, data_dir=get_backend(v).config.vectors_dir)
t = time.perf_counter()
reindex_all(v, store)
store.ensure_fts_index()
print(time.perf_counter() - t)
"""


# --- pure helpers (unit-tested) ------------------------------------------------------------

def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile (p in 0..100) of a non-empty list."""
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def rss_mb(ru_maxrss: int, system: str | None = None) -> float:
    """``ru_maxrss`` to MB: macOS reports bytes, Linux kilobytes."""
    system = system or platform.system()
    return ru_maxrss / (1024 * 1024) if system == "Darwin" else ru_maxrss / 1024


def median_of(runs: list[dict]) -> dict:
    """Per-key median over repeat dicts; None values (e.g. a timed-out edit) are skipped."""
    out = {}
    for k in runs[0]:
        vals = [r[k] for r in runs if r.get(k) is not None]
        out[k] = round(statistics.median(vals), 3) if vals else None
    return out


def fmt(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def markdown(results: list[dict], meta: dict) -> str:
    m = meta["machine"]
    lines = [
        f"Machine: {m['cpu']}, {m['cores']} cores, {m['ram_gb']} GB RAM, {m['os']}. "
        f"Median of {meta['repeats']} runs, embedder `{meta['embedder']}`.", "",
        "| notes | index s | notes/s | index peak RSS MB | start warm s | first recall warm s | "
        "recall p50 ms | recall p95 ms | edit to searchable s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['notes']} | {fmt(r['index_s'], 1)} | {fmt(r['notes_per_s'], 1)} | {fmt(r['index_rss_mb'], 0)} "
            f"| {fmt(r['connect_s'])} | {fmt(r['first_recall_s'])} | {fmt(r['recall_p50_ms'], 0)} "
            f"| {fmt(r['recall_p95_ms'], 0)} | {fmt(r['edit_to_searchable_s'])} |")
    cold = meta.get("cold")
    if cold:
        lines += ["", f"Cold model cache ({cold['notes']} notes): connect {fmt(cold['connect_s'])} s, "
                      f"first recall {fmt(cold['first_recall_s'], 1)} s (includes the model download)."]
    return "\n".join(lines)


def machine() -> dict:
    cpu, ram = platform.processor() or platform.machine(), None
    try:
        if platform.system() == "Darwin":
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 check=True).stdout.strip()
            ram = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                     check=True).stdout)
        else:
            cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
            ram = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal"))) * 1024
    except (OSError, StopIteration, subprocess.CalledProcessError, ValueError):
        pass  # fall back to the platform strings; RAM stays unknown
    return {"cpu": cpu, "cores": os.cpu_count(), "ram_gb": round(ram / 2**30) if ram else None,
            "os": f"{platform.system()} {platform.release()}"}


# --- measurements -------------------------------------------------------------------------

def _env(vault: Path, cache_dir: Path | None = None) -> dict:
    env = {**os.environ, "ALAYA_VAULT_DIR": str(vault)}
    if cache_dir:
        env["FASTEMBED_CACHE_PATH"] = str(cache_dir)
    return env


def measure_index(vault: Path) -> dict:
    """Full index in a child process; peak RSS of that child alone via wait4."""
    t = time.perf_counter()
    p = subprocess.Popen([sys.executable, "-c", _INDEX_CHILD], env=_env(vault),
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    out = p.stdout.read()
    _, status, usage = os.wait4(p.pid, 0)
    if status:
        raise RuntimeError(f"index child failed (status {status})")
    wall = time.perf_counter() - t
    return {"index_s": wall, "index_rss_mb": rss_mb(usage.ru_maxrss), "index_inner_s": float(out.strip())}


def _text(result) -> str:
    return "".join(getattr(c, "text", "") for c in result.content)


async def measure_server(vault: Path, queries: list[str], cache_dir: Path | None, full: bool) -> dict:
    """Spawn the server over stdio; time connect and first recall; optionally recall latency and edit latency."""
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    transport = StdioTransport(command=sys.executable, args=["-c", "from alaya.server import main; main()"],
                               env=_env(vault, cache_dir), keep_alive=False)
    t0 = time.perf_counter()
    async with Client(transport, timeout=600) as c:
        connect = time.perf_counter() - t0
        await c.call_tool("memory_recall", {"query": queries[0]})
        res = {"connect_s": connect, "first_recall_s": time.perf_counter() - t0 - connect}
        if not full:
            return res
        lat = []
        for q in queries[:N_QUERIES]:
            t = time.perf_counter()
            await c.call_tool("memory_recall", {"query": q})
            lat.append((time.perf_counter() - t) * 1000)
        res |= {"recall_p50_ms": percentile(lat, 50), "recall_p95_ms": percentile(lat, 95)}

        token = "zqx" + secrets.token_hex(4)
        note = sorted((vault / "daily").glob("*.md"))[0]
        with note.open("a") as f:
            f.write(f"\n\nOps probe {token} was added during the latency check.\n")
        t = time.perf_counter()
        res["edit_to_searchable_s"] = None
        while time.perf_counter() - t < EDIT_TIMEOUT_S:
            # The response echoes the query, so match the note's new body text, not the token.
            out = _text(await c.call_tool("memory_recall", {"query": f"Ops probe {token}"}))
            if "added during the latency check" in out:
                res["edit_to_searchable_s"] = time.perf_counter() - t
                break
            await asyncio.sleep(POLL_S)
        return res


def run_size(n: int, seed: int, cold: bool) -> dict:
    with tempfile.TemporaryDirectory(prefix="alaya-ops-") as tmp:
        vault = Path(tmp) / "vault"
        qs = generate(vault, n, seed, "obsidian")
        queries = [q["query"] for q in qs]
        out = {"notes": n, **measure_index(vault)}
        out["notes_per_s"] = n / out["index_s"]
        out |= asyncio.run(measure_server(vault, queries, None, full=True))
        if cold:
            with tempfile.TemporaryDirectory(prefix="alaya-ops-cold-") as cache:
                c = asyncio.run(measure_server(vault, queries, Path(cache), full=False))
            out |= {"cold_connect_s": c["connect_s"], "cold_first_recall_s": c["first_recall_s"]}
        return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sizes", default="100,1000", help="vault sizes in notes, comma-separated (minimum 60)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    sizes = [int(s) for s in args.sizes.split(",")]

    from alaya.index.models import get_active_model

    results, cold_runs = [], []
    for i, n in enumerate(sizes):
        runs = []
        for rep in range(args.repeats):
            print(f"size {n} repeat {rep + 1}/{args.repeats}", file=sys.stderr, flush=True)
            runs.append(run_size(n, args.seed, cold=(i == 0)))
        med = median_of([{k: v for k, v in r.items() if not k.startswith("cold_")} for r in runs])
        results.append(med)
        if i == 0:
            cold_runs = median_of([{k[5:]: v for k, v in r.items() if k.startswith("cold_")} for r in runs])
    meta = {"date": date.today().isoformat(), "repeats": args.repeats, "seed": args.seed, "sizes": sizes,
            "embedder": get_active_model().key, "machine": machine(),
            "cold": {"notes": sizes[0], **cold_runs}}
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         check=False).stdout.strip() or "nogit"
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"ops-{meta['date']}-{sha}-{'_'.join(map(str, sizes))}"
    meta["git_sha"] = sha
    text = markdown(results, meta)
    Path(f"{stem}.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    Path(f"{stem}.md").write_text(text)
    print(text)
    print(f"Results: {stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
