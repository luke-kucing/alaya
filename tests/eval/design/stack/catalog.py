"""Catalog engines for the hybrid store (#399): the #389 hybrid's exact per-note catalog transaction on SQLite,
Turso (the Rust SQLite rewrite, ``pyturso``), libSQL and DuckDB, through their Python DB-API drivers.

Notes are LongMemEval sessions from the #399 corpus (~5 chunks each). Per engine, on a fresh file:
- ``notes_s``: one transaction per note, ``--notes`` notes; ``reupsert_s``: 10% of them rewritten;
- ``batch32_s``: a fresh file written 32 notes per transaction;
- ``meta25_ms``: p50 of fetching metadata + chunk text for 25 random notes in one query (a recall's hits);
- ``open_ms``: reopen and first query. Vectors and BM25 are out of scope (arenas and tantivy, #389).
The drivers add similar per-call overhead, so compare engines with each other, not with native numbers.

    uv run --no-project --with pyturso --with libsql --with duckdb --with numpy python tests/eval/design/stack/catalog.py
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("ALAYA_DESIGN_WORK", "/tmp/alaya-design")) / "stack"
SCHEMA = [
    "CREATE TABLE IF NOT EXISTS notes(path TEXT PRIMARY KEY, meta TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS chunks(slot INTEGER PRIMARY KEY, path TEXT NOT NULL, idx INTEGER NOT NULL, text TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path)",
    "CREATE TABLE IF NOT EXISTS edges(src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS edges_src ON edges(src)",
    "CREATE TABLE IF NOT EXISTS free(slot INTEGER PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS dirty(path TEXT PRIMARY KEY)",
    "CREATE TABLE IF NOT EXISTS manifest(k TEXT PRIMARY KEY, v TEXT NOT NULL)",
]


def connect(engine: str, path: Path):
    if engine == "sqlite":
        import sqlite3
        c = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c
    if engine == "turso":
        import turso
        c = turso.connect(str(path), isolation_level=None)
        for p in ("PRAGMA journal_mode=WAL", "PRAGMA synchronous=NORMAL"):  # match SQLite's durability where accepted
            try:
                c.execute(p).fetchall()
            except Exception as e:  # noqa: BLE001
                print(f"turso: {p} rejected: {e!r}"[:120], file=sys.stderr)
        return c
    if engine == "libsql":
        import libsql
        c = libsql.connect(str(path), isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        return c
    if engine == "duckdb":
        import duckdb
        return duckdb.connect(str(path))
    raise ValueError(engine)


def begin(c, engine):
    c.execute("BEGIN TRANSACTION" if engine == "duckdb" else "BEGIN IMMEDIATE")


def write(c, engine: str, notes: list[dict], state: dict) -> None:
    begin(c, engine)
    for n in notes:
        old = [r[0] for r in c.execute("SELECT slot FROM chunks WHERE path = ?", (n["path"],)).fetchall()]
        c.execute("DELETE FROM chunks WHERE path = ?", (n["path"],))
        if old:
            c.executemany("INSERT INTO free(slot) VALUES(?)", [(x,) for x in old])
        slots = range(state["len"], state["len"] + len(n["texts"]))
        state["len"] += len(n["texts"])
        c.executemany("INSERT INTO chunks(slot, path, idx, text) VALUES(?,?,?,?)",
                      [(s, n["path"], i, t) for i, (s, t) in enumerate(zip(slots, n["texts"]))])
        c.execute("DELETE FROM edges WHERE src = ?", (n["path"],))
        c.executemany("INSERT INTO edges VALUES(?, ?, 'link')", [(n["path"], d) for d in n["links"]])
        c.execute("INSERT OR REPLACE INTO notes VALUES(?, ?)", (n["path"], json.dumps(n["meta"])))
        c.execute("INSERT OR IGNORE INTO dirty VALUES(?)", (n["path"],))
    c.execute("INSERT OR REPLACE INTO manifest VALUES('arena_len', ?)", (str(state["len"]),))
    c.execute("COMMIT")


def notes_from_corpus(n: int) -> list[dict]:
    by: dict[str, list[str]] = {}
    for line in (WORK / "corpus.jsonl").read_text().splitlines():
        r = json.loads(line)
        by.setdefault(r["sid"], []).append(r["text"])
    sids = list(by)[:n]
    rng = random.Random(0)
    return [{"path": f"{s}.md", "texts": by[s], "links": [f"{x}.md" for x in rng.sample(sids, 3)],
             "meta": {"type": "session", "date": "2026-01-01", "confidence": 0.9}} for s in sids]


def run(engine: str, notes: list[dict]) -> dict:
    d = WORK / "catalog" / engine
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    c = connect(engine, d / "catalog.db")
    for s in SCHEMA:
        c.execute(s)
    st = {"len": 0}
    t = time.perf_counter()
    for n in notes:
        write(c, engine, [n], st)
    notes_s = len(notes) / (time.perf_counter() - t)
    re = random.Random(1).sample(notes, len(notes) // 10)
    t = time.perf_counter()
    for n in re:
        write(c, engine, [n], st)
    re_s = len(re) / (time.perf_counter() - t)
    rng = random.Random(2)
    lat = []
    for _ in range(200):
        paths = [n["path"] for n in rng.sample(notes, 25)]
        t = time.perf_counter()
        q = ",".join("?" * len(paths))
        c.execute(f"SELECT n.path, n.meta, c.idx, c.text FROM notes n JOIN chunks c ON c.path = n.path "  # nosec - placeholders only
                  f"WHERE n.path IN ({q})", paths).fetchall()
        lat.append((time.perf_counter() - t) * 1e3)
    c.close()
    t = time.perf_counter()
    c = connect(engine, d / "catalog.db")
    c.execute("SELECT v FROM manifest WHERE k = 'arena_len'").fetchall()
    open_ms = (time.perf_counter() - t) * 1e3
    c.close()
    disk = sum(f.stat().st_size for f in d.iterdir()) / 1e6
    d2 = WORK / "catalog" / f"{engine}-b32"
    shutil.rmtree(d2, ignore_errors=True)
    d2.mkdir(parents=True)
    c = connect(engine, d2 / "catalog.db")
    for s in SCHEMA:
        c.execute(s)
    st = {"len": 0}
    t = time.perf_counter()
    for i in range(0, len(notes), 32):
        write(c, engine, notes[i:i + 32], st)
    b32 = len(notes) / (time.perf_counter() - t)
    c.close()
    pkg = {"sqlite": None, "turso": "pyturso", "libsql": "libsql", "duckdb": "duckdb"}[engine]
    ver = md.version(pkg) if pkg else __import__("sqlite3").sqlite_version
    return {"engine": f"{engine} {ver}", "notes": len(notes), "notes_s": round(notes_s), "reupsert_s": round(re_s),
            "batch32_s": round(b32), "meta25_p50_ms": round(float(np.percentile(lat, 50)), 3),
            "open_ms": round(open_ms, 1), "disk_mb": round(disk, 1)}


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    notes = notes_from_corpus(n)
    for e in ("sqlite", "turso", "libsql", "duckdb"):
        try:
            r = run(e, notes)
        except Exception as ex:  # noqa: BLE001 - report the engine's failure as a row
            r = {"engine": e, "error": repr(ex)[:120]}
        print(json.dumps(r), flush=True)
    shutil.rmtree(WORK / "catalog", ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
