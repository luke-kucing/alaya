"""Durable-store designs under one-note-at-a-time writes, crashes and concurrent clients (#389; not a CI eval).

Three designs, each holding chunks + vectors + BM25 + graph edges + per-note metadata:

- ``lance``:  LanceDB table (atomic ``merge_insert`` upsert per note, native FTS) with ``optimize()`` every
  ``--compact-every`` writes, plus a sidecar SQLite for edges/metadata (LanceDB has no relational side).
- ``sqlite``: ONE SQLite file, WAL, ``synchronous=NORMAL``; FTS5 (external content) for BM25, int8 + f32
  vectors as BLOBs, edges and metadata tables; one transaction per note. Int8 vectors are cached in RAM for
  the scan; the top-50 are rescored with f32 BLOBs fetched by rowid.
- ``custom``: candidate (c). Append-only vector arenas (``vec.i8``, ``vec.f32``; mmap'd), LMDB for metadata
  and the manifest (committed arena length, note -> slots, edges, chunk text), tantivy for BM25 with batched
  commits. Crash recovery: truncate arenas to the manifest's length, re-feed tantivy the notes marked dirty.
  No hand-rolled WAL: LMDB's commit is the only atomic step.

Notes are LongMemEval-S sessions (one chunk per round, vectors from ``embed_corpus.py``), cycled with a path
suffix past the real corpus. Each note links to 3 others. Subcommands:

    python -m tests.eval.design.bench_store ingest --store sqlite --notes 5000
    python -m tests.eval.design.bench_store crash --store custom --trials 10
    python -m tests.eval.design.bench_store concurrency --store sqlite --clients 1,8,32   # threads, one process
    python -m tests.eval.design.bench_store procs --store sqlite --clients 1,8,32         # reader processes + 1 writer
    python -m tests.eval.design.bench_store batch --store sqlite --batches 1,8,32         # group-commit gain
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import Future
from datetime import timedelta
from pathlib import Path
from queue import Empty, Queue

import numpy as np

from tests.eval.design.common import WORK, append_jsonl, dir_mb, percentile, rss_mb, table

DIM = 768
RRF_K = 60
TOKEN = re.compile(r"[A-Za-z0-9]{2,}")
SCALE = 127.0 / 0.25  # int8 scale for unit 768-d embeddings (|component| < 0.25 in practice; clipped)


# ---------------------------------------------------------------- data

class Corpus:
    def __init__(self):
        rows = [json.loads(line) for line in (WORK / "corpus.jsonl").read_text().splitlines()]
        vecs = np.load(WORK / "corpus_vecs.npy", mmap_mode="r")
        by_sid: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(rows):
            by_sid[r["sid"]].append(i)
        self.sessions = list(by_sid.values())
        self.text = [r["text"] for r in rows]
        self.sids = list(by_sid)
        self.vecs = vecs
        self.queries = [json.loads(line)["q"] for line in (WORK / "queries.jsonl").read_text().splitlines()]
        self.qvecs = np.load(WORK / "query_vecs.npy")

    def note(self, i: int) -> dict:
        s = self.sessions[i % len(self.sessions)]
        path = f"notes/{self.sids[i % len(self.sessions)]}-{i // len(self.sessions)}.md"
        rng = random.Random(i)
        links = [f"notes/{self.sids[j % len(self.sessions)]}-0.md" for j in rng.sample(range(len(self.sessions)), 3)]
        return {"path": path, "texts": [self.text[j] for j in s], "vecs": np.asarray(self.vecs[s]),
                "meta": {"type": "session", "confidence": 1.0, "date": f"2023-{1 + i % 12:02d}-01"}, "links": links}


def fts_query(q: str) -> list[str]:
    return list(dict.fromkeys(t.lower() for t in TOKEN.findall(q)))[:32]


def to_i8(v: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(v * SCALE), -127, 127).astype(np.int8)


def rrf(*ranked: list[str], limit: int = 10) -> list[str]:
    score: dict[str, float] = defaultdict(float)
    for lst in ranked:
        for r, p in enumerate(dict.fromkeys(lst)):
            score[p] += 1.0 / (RRF_K + r + 1)
    return sorted(score, key=score.get, reverse=True)[:limit]


class VecCache:
    """In-RAM int8 vectors with append + tombstones; readers see a consistent prefix without locking."""

    def __init__(self, cap: int = 1024):
        self.i8 = np.zeros((cap, DIM), dtype=np.int8)
        self.live = np.zeros(cap, dtype=bool)
        self.key = np.zeros(cap, dtype=np.int64)  # slot -> chunk id (sqlite) or slot (custom)
        self.path: list[str | None] = [None] * cap
        self.n = 0
        self.lock = threading.Lock()

    def put(self, slot: int, key: int, path: str, v8: np.ndarray) -> None:
        if slot >= len(self.live):
            cap = max(slot + 1, 2 * len(self.live))
            i8 = np.zeros((cap, DIM), dtype=np.int8)
            i8[: self.n] = self.i8[: self.n]
            live = np.zeros(cap, dtype=bool)
            live[: self.n] = self.live[: self.n]
            keys = np.zeros(cap, dtype=np.int64)
            keys[: self.n] = self.key[: self.n]
            self.path += [None] * (cap - len(self.path))
            self.i8, self.live, self.key = i8, live, keys
        self.i8[slot], self.key[slot], self.path[slot], self.live[slot] = v8, key, path, True
        self.n = max(self.n, slot + 1)

    def kill(self, slot: int) -> None:
        self.live[slot] = False

    def top(self, q8: np.ndarray, k: int) -> np.ndarray:
        n, i8, live = self.n, self.i8, self.live
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        import simsimd
        s = np.asarray(simsimd.cdist(q8[None], i8[:n], metric="dot", threads=1))[0]
        s[~live[:n]] = -1e18
        k = min(k, n)
        idx = np.argpartition(-s, k - 1)[:k]
        return idx[np.argsort(-s[idx])]


# ---------------------------------------------------------------- (b) one SQLite file

class SqliteStore:
    name = "sqlite"

    def __init__(self, path: Path, sync: str = "NORMAL"):
        self.path = path / "alaya.db"
        path.mkdir(parents=True, exist_ok=True)
        self.sync = sync
        self.local = threading.local()
        c = self.conn()
        c.executescript("""
            CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL, meta TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, note_id INTEGER NOT NULL, idx INTEGER NOT NULL,
                text TEXT NOT NULL, v8 BLOB NOT NULL, v32 BLOB NOT NULL);
            CREATE INDEX IF NOT EXISTS chunks_note ON chunks(note_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
            CREATE TABLE IF NOT EXISTS edges(src INTEGER NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS edges_src ON edges(src);
            CREATE INDEX IF NOT EXISTS edges_dst ON edges(dst);
        """)
        self.cache = VecCache()
        self.slot_of: dict[int, int] = {}
        rows = c.execute("SELECT c.id, n.path, c.v8 FROM chunks c JOIN notes n ON n.id = c.note_id").fetchall()
        for slot, (cid, path_, v8) in enumerate(rows):
            self.slot_of[cid] = slot
            self.cache.put(slot, cid, path_, np.frombuffer(v8, dtype=np.int8))
        self.wlock = threading.Lock()

    def conn(self) -> sqlite3.Connection:
        c = getattr(self.local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute(f"PRAGMA synchronous={self.sync}")
            c.execute("PRAGMA cache_size=-65536")
            self.local.c = c
        return c

    def _write(self, c: sqlite3.Connection, note: dict) -> list:
        """Statements for one note inside an open transaction; returns RAM-cache updates to apply on commit."""
        row = c.execute("SELECT id FROM notes WHERE path = ?", (note["path"],)).fetchone()
        dead = []
        if row:
            nid = row[0]
            for cid, text in c.execute("SELECT id, text FROM chunks WHERE note_id = ?", (nid,)).fetchall():
                c.execute("INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', ?, ?)", (cid, text))
                dead.append(cid)
            c.execute("DELETE FROM chunks WHERE note_id = ?", (nid,))
            c.execute("DELETE FROM edges WHERE src = ?", (nid,))
            c.execute("UPDATE notes SET meta = ? WHERE id = ?", (json.dumps(note["meta"]), nid))
        else:
            nid = c.execute("INSERT INTO notes(path, meta) VALUES(?, ?)",
                            (note["path"], json.dumps(note["meta"]))).lastrowid
        added = []
        v8s = to_i8(note["vecs"])
        for i, (text, v8, v32) in enumerate(zip(note["texts"], v8s, note["vecs"].astype(np.float32))):
            cid = c.execute("INSERT INTO chunks(note_id, idx, text, v8, v32) VALUES(?,?,?,?,?)",
                            (nid, i, text, v8.tobytes(), v32.tobytes())).lastrowid
            c.execute("INSERT INTO chunks_fts(rowid, text) VALUES(?, ?)", (cid, text))
            added.append((cid, note["path"], v8))
        c.executemany("INSERT INTO edges(src, dst, rel) VALUES(?, ?, 'link')", [(nid, d) for d in note["links"]])
        return [dead, added]

    def _apply(self, upd: list) -> None:
        dead, added = upd
        with self.cache.lock:
            for cid in dead:
                self.cache.kill(self.slot_of.pop(cid))
            for cid, path, v8 in added:
                self.slot_of[cid] = self.cache.n
                self.cache.put(self.cache.n, cid, path, v8)

    def upsert(self, note: dict) -> None:
        self.upsert_many([note])

    def upsert_many(self, notes: list[dict]) -> None:
        c = self.conn()
        with self.wlock:  # one writer at a time inside this process; WAL lets readers run alongside
            c.execute("BEGIN IMMEDIATE")
            try:
                upds = [self._write(c, n) for n in notes]
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                raise
            for u in upds:
                self._apply(u)

    def query(self, q: str, qv: np.ndarray, k: int = 10) -> list[str]:
        c = self.conn()
        toks = fts_query(q)
        bm = []
        if toks:
            bm = [r[0] for r in c.execute(
                "SELECT n.path FROM (SELECT rowid AS id, rank FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY rank LIMIT 50) f JOIN chunks ch ON ch.id = f.id JOIN notes n ON n.id = ch.note_id "
                "ORDER BY f.rank",
                (" OR ".join(f'"{t}"' for t in toks),))]
        slots = self.cache.top(to_i8(qv), 50)
        keys = [int(self.cache.key[s]) for s in slots]
        rows = c.execute(f"SELECT id, v32 FROM chunks WHERE id IN ({','.join('?' * len(keys))})", keys).fetchall()
        v32 = {cid: np.frombuffer(b, dtype=np.float32) for cid, b in rows}
        cand = [(float(v32[cid] @ qv), self.cache.path[s]) for s, cid in zip(slots, keys) if cid in v32]
        dense = [p for _, p in sorted(cand, reverse=True)]
        return rrf(dense, bm, limit=k)

    def check(self, expected: dict[str, int]) -> dict:
        c = self.conn()
        ok = c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        try:
            c.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
            fts_ok = True
        except sqlite3.DatabaseError:
            fts_ok = False
        counts = dict(c.execute("SELECT n.path, COUNT(c.id) FROM notes n LEFT JOIN chunks c ON c.note_id = n.id "
                                "GROUP BY n.id").fetchall())
        edges = dict(c.execute("SELECT n.path, COUNT(e.src) FROM notes n LEFT JOIN edges e ON e.src = n.id "
                               "GROUP BY n.id").fetchall())
        partial = sum(1 for p, n in counts.items() if n != expected.get(p, -1) or edges.get(p) != 3)
        return {"notes": len(counts), "partial": partial, "integrity": ok and fts_ok}

    def size_mb(self) -> float:
        return sum(dir_mb(p) for p in self.path.parent.glob("alaya.db*"))

    def close(self) -> None:
        c = getattr(self.local, "c", None)
        if c:
            c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            c.close()


# ---------------------------------------------------------------- (c) custom: arena + LMDB + tantivy

class CustomStore:
    name = "custom"

    def __init__(self, path: Path, commit_every: int = 64, commit_secs: float = 1.0, readonly: bool = False):
        import lmdb
        import tantivy
        path.mkdir(parents=True, exist_ok=True)
        self.dir, self.readonly = path, readonly
        self.env = lmdb.open(str(path / "meta.lmdb"), map_size=1 << 36, max_dbs=4, sync=False, metasync=False,
                             readonly=readonly)
        self.db_notes = self.env.open_db(b"notes", create=not readonly)
        self.db_dirty = self.env.open_db(b"dirty", create=not readonly)
        sb = tantivy.SchemaBuilder()
        sb.add_text_field("text", stored=False, tokenizer_name="en_stem")
        sb.add_text_field("path", stored=True, tokenizer_name="raw")
        (path / "bm25").mkdir(exist_ok=True)
        self.tindex = tantivy.Index(sb.build(), path=str(path / "bm25"))
        self.twriter = None if readonly else self.tindex.writer(heap_size=64 << 20, num_threads=1)
        self.commit_every, self.commit_secs = commit_every, commit_secs
        self.pending, self.last_commit = 0, time.monotonic()
        self.wlock = threading.Lock()
        self.f8 = open(path / "vec.i8", "rb" if readonly else "a+b")
        self.f32 = open(path / "vec.f32", "rb" if readonly else "a+b")
        self.last_reload = time.monotonic()
        self._recover()

    def _recover(self) -> None:
        with self.env.begin() as tx:
            n = int(tx.get(b"arena_len") or b"0")
            free = json.loads(tx.get(b"free") or b"[]")
            dirty = [k.decode() for k, _ in tx.cursor(db=self.db_dirty)]
        for f, width in ((self.f8, DIM), (self.f32, 4 * DIM)):
            if not self.readonly:
                f.truncate(n * width)  # drop arena rows written after the last manifest commit
        self.arena_len, self.free = n, set(free)
        self.cache = VecCache(max(1024, n))
        if n:
            self.cache.i8[:n] = np.fromfile(self.dir / "vec.i8", dtype=np.int8).reshape(n, DIM)
        with self.env.begin(db=self.db_notes) as tx:
            for k, v in tx.cursor():
                rec = json.loads(v)
                for s in rec["slots"]:
                    self.cache.key[s], self.cache.path[s], self.cache.live[s] = s, k.decode(), True
        self.cache.n = n
        if dirty and not self.readonly:  # notes whose BM25 docs may be missing or stale: re-feed tantivy from the manifest's text
            with self.env.begin(db=self.db_notes) as tx:
                for p in dirty:
                    self.twriter.delete_documents("path", p)
                    rec = tx.get(p.encode())
                    if rec:
                        self._tadd(p, json.loads(rec)["texts"])
            self._commit_bm25(force=True)
        self.tindex.reload()

    def _tadd(self, path: str, texts: list[str]) -> None:
        import tantivy
        for t in texts:
            self.twriter.add_document(tantivy.Document(text=t, path=path))

    def _commit_bm25(self, force: bool = False) -> None:
        if not force and self.pending < self.commit_every and time.monotonic() - self.last_commit < self.commit_secs:
            return
        self.twriter.commit()
        with self.env.begin(write=True) as tx:
            tx.drop(self.db_dirty, delete=False)
        self.pending, self.last_commit = 0, time.monotonic()
        self.tindex.reload()

    def upsert(self, note: dict) -> None:
        self.upsert_many([note])

    def upsert_many(self, notes: list[dict]) -> None:
        with self.wlock:
            recs, kills, adds = [], [], []
            with self.env.begin(db=self.db_notes) as tx:
                old = {n["path"]: tx.get(n["path"].encode()) for n in notes}
            start = self.arena_len
            v8_all, v32_all = [], []
            for n in notes:
                if old[n["path"]]:
                    kills += json.loads(old[n["path"]])["slots"]
                slots = list(range(self.arena_len, self.arena_len + len(n["texts"])))
                self.arena_len += len(slots)
                v8 = to_i8(n["vecs"])
                v8_all.append(v8)
                v32_all.append(n["vecs"].astype(np.float32))
                adds += [(s, n["path"], v) for s, v in zip(slots, v8)]
                recs.append((n["path"], {"slots": slots, "meta": n["meta"], "links": n["links"], "texts": n["texts"]}))
            # 1) arena append (beyond the committed length until step 2 commits)
            self.f8.seek(start * DIM)
            self.f8.write(np.concatenate(v8_all).tobytes())
            self.f8.flush()
            self.f32.seek(start * 4 * DIM)
            self.f32.write(np.concatenate(v32_all).tobytes())
            self.f32.flush()
            # 2) one LMDB transaction: records, manifest length, dirty marks. This is the commit point.
            self.free.update(kills)
            with self.env.begin(write=True) as tx:
                for p, rec in recs:
                    tx.put(p.encode(), json.dumps(rec).encode(), db=self.db_notes)
                    tx.put(p.encode(), b"1", db=self.db_dirty)
                tx.put(b"arena_len", str(self.arena_len).encode())
                tx.put(b"free", json.dumps(sorted(self.free)).encode())
            with self.cache.lock:
                for s in kills:
                    self.cache.kill(s)
                for s, p, v in adds:
                    self.cache.put(s, s, p, v)
            # 3) BM25: buffered in tantivy's writer, committed in batches
            for p, rec in recs:
                self.twriter.delete_documents("path", p)
                self._tadd(p, rec["texts"])
            self.pending += len(recs)
            self._commit_bm25()

    def flush(self) -> None:
        with self.wlock:
            self._commit_bm25(force=True)

    def query(self, q: str, qv: np.ndarray, k: int = 10) -> list[str]:
        if self.readonly and time.monotonic() - self.last_reload > 0.5:  # reader process: see new BM25 commits
            self.tindex.reload()
            self.last_reload = time.monotonic()
        toks = fts_query(q)
        bm = []
        if toks:
            s = self.tindex.searcher()
            query = self.tindex.parse_query(" ".join(toks), ["text"])
            bm = [s.doc(addr)["path"][0] for _, addr in s.search(query, 50).hits]
        slots = self.cache.top(to_i8(qv), 50)
        arena = np.memmap(self.dir / "vec.f32", dtype=np.float32, mode="r", shape=(self.cache.n, DIM))
        sc = arena[slots] @ qv
        dense = [self.cache.path[s] for s in slots[np.argsort(-sc)]]
        return rrf(dense, bm, limit=k)

    def check(self, expected: dict[str, int]) -> dict:
        size8 = os.path.getsize(self.dir / "vec.i8") // DIM
        with self.env.begin(db=self.db_notes) as tx:
            recs = {k.decode(): json.loads(v) for k, v in tx.cursor()}
        s = self.tindex.searcher()
        partial, bad_slots = 0, 0
        for p, rec in recs.items():
            hits = s.search(self.tindex.parse_query(f'path:"{p}"'), 1000).hits
            if len(rec["slots"]) != expected.get(p, -1) or len(hits) != len(rec["slots"]) or len(rec["links"]) != 3:
                partial += 1
            bad_slots += sum(1 for x in rec["slots"] if x >= size8)
        return {"notes": len(recs), "partial": partial, "integrity": bad_slots == 0 and s.num_docs ==
                sum(len(r["slots"]) for r in recs.values())}

    def size_mb(self) -> float:
        return dir_mb(self.dir)

    def close(self) -> None:
        if self.readonly:
            self.env.close()
            return
        self.flush()
        self.twriter.wait_merging_threads()  # consumes the writer and releases tantivy's directory lock
        self.env.sync(True)
        self.env.close()


# ---------------------------------------------------------------- (a) LanceDB + compaction + sidecar SQLite

class LanceStore:
    name = "lance"

    def __init__(self, path: Path, compact_every: int = 100):
        import lancedb
        path.mkdir(parents=True, exist_ok=True)
        self.dir = path
        self.db = lancedb.connect(path / "lance")
        self.compact_every, self.writes = compact_every, 0
        self.tbl = self.db.open_table("chunks") if "chunks" in self.db.table_names() else None
        self.side = sqlite3.connect(path / "side.db", isolation_level=None, check_same_thread=False, timeout=30)
        self.side.execute("PRAGMA journal_mode=WAL")
        self.side.execute("PRAGMA synchronous=NORMAL")
        self.side.executescript("""
            CREATE TABLE IF NOT EXISTS notes(path TEXT PRIMARY KEY, meta TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS edges(src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS edges_src ON edges(src);""")
        self.wlock = threading.Lock()
        self.compactions: list[float] = []

    def _rows(self, n: dict):
        import pyarrow as pa
        k = len(n["texts"])
        return pa.table({"id": [f"{n['path']}#{i}" for i in range(k)], "path": [n["path"]] * k,
                         "text": n["texts"],
                         "vector": pa.FixedSizeListArray.from_arrays(n["vecs"].astype(np.float32).ravel(), DIM)})

    def upsert(self, note: dict) -> None:
        self.upsert_many([note])

    def upsert_many(self, notes: list[dict]) -> None:
        import pyarrow as pa
        with self.wlock:
            data = pa.concat_tables([self._rows(n) for n in notes])
            if self.tbl is None:
                self.tbl = self.db.create_table("chunks", data)
                self.tbl.create_fts_index("text")
            else:
                paths = ",".join("'" + n["path"].replace("'", "''") + "'" for n in notes)
                (self.tbl.merge_insert("id").when_matched_update_all().when_not_matched_insert_all()
                 .when_not_matched_by_source_delete(f"path IN ({paths})").execute(data))
            self.side.execute("BEGIN")
            for n in notes:
                self.side.execute("INSERT OR REPLACE INTO notes VALUES(?, ?)", (n["path"], json.dumps(n["meta"])))
                self.side.execute("DELETE FROM edges WHERE src = ?", (n["path"],))
                self.side.executemany("INSERT INTO edges VALUES(?, ?, 'link')", [(n["path"], d) for d in n["links"]])
            self.side.execute("COMMIT")
            self.writes += len(notes)
            if self.writes % self.compact_every < len(notes):
                t = time.perf_counter()
                self.tbl.optimize(cleanup_older_than=timedelta(0))
                self.compactions.append(time.perf_counter() - t)

    def flush(self) -> None:
        with self.wlock:
            self.tbl.optimize(cleanup_older_than=timedelta(0))

    def query(self, q: str, qv: np.ndarray, k: int = 10) -> list[str]:
        from lancedb.rerankers import RRFReranker
        toks = fts_query(q)
        s = (self.tbl.search(query_type="hybrid", vector_column_name="vector").vector(qv.tolist())
             .text(" ".join(toks) or "x").rerank(RRFReranker()).limit(80).select(["path"]))
        return list(dict.fromkeys(s.to_arrow()["path"].to_pylist()))[:k]

    def check(self, expected: dict[str, int]) -> dict:
        counts = defaultdict(int)
        for p in self.tbl.to_arrow().column("path").to_pylist():
            counts[p] += 1
        side = dict(self.side.execute("SELECT n.path, COUNT(e.src) FROM notes n LEFT JOIN edges e ON e.src = n.path "
                                      "GROUP BY n.path").fetchall())
        partial = sum(1 for p, n in counts.items() if n != expected.get(p, -1))
        drift = len(set(counts) ^ set(side)) + sum(1 for v in side.values() if v != 3)
        return {"notes": len(counts), "partial": partial, "drift": drift, "integrity": drift == 0}

    def size_mb(self) -> float:
        return dir_mb(self.dir)

    def close(self) -> None:
        self.side.close()


# ---------------------------------------------------------------- (c') hybrid: arena + tantivy, SQLite manifest

class HybridStore(CustomStore):
    """Candidate (c) with SQLite in place of LMDB for metadata, edges, chunk text and the manifest.

    One SQLite transaction per write batch is the commit point; it records the arena length, so recovery
    truncates the arenas to it (and flags a rebuild if an arena is shorter than the manifest). Freed slots and
    dirty marks are rows; recovery re-feeds tantivy from the chunk text in SQLite.
    """

    name = "hybrid"

    def __init__(self, path: Path, commit_every: int = 64, commit_secs: float = 1.0, readonly: bool = False):
        import tantivy
        path.mkdir(parents=True, exist_ok=True)
        self.dir, self.readonly = path, readonly
        self.db = sqlite3.connect(path / "catalog.db", isolation_level=None, check_same_thread=False, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        if not readonly:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS notes(path TEXT PRIMARY KEY, meta TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks(slot INTEGER PRIMARY KEY, path TEXT NOT NULL, idx INTEGER NOT NULL,
                    text TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
                CREATE TABLE IF NOT EXISTS edges(src TEXT NOT NULL, dst TEXT NOT NULL, rel TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS edges_src ON edges(src);
                CREATE TABLE IF NOT EXISTS free(slot INTEGER PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS dirty(path TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS manifest(k TEXT PRIMARY KEY, v TEXT NOT NULL);""")
        sb = tantivy.SchemaBuilder()
        sb.add_text_field("text", stored=False, tokenizer_name="en_stem")
        sb.add_text_field("path", stored=True, tokenizer_name="raw")
        (path / "bm25").mkdir(exist_ok=True)
        self.tindex = tantivy.Index(sb.build(), path=str(path / "bm25"))
        self.twriter = None if readonly else self.tindex.writer(heap_size=64 << 20, num_threads=1)
        self.commit_every, self.commit_secs = commit_every, commit_secs
        self.pending, self.last_commit = 0, time.monotonic()
        self.wlock = threading.Lock()
        self.f8 = open(path / "vec.i8", "rb" if readonly else "a+b")
        self.f32 = open(path / "vec.f32", "rb" if readonly else "a+b")
        self.last_reload = time.monotonic()
        self.needs_rebuild = False
        self._recover()

    def _recover(self) -> None:
        row = self.db.execute("SELECT v FROM manifest WHERE k = 'arena_len'").fetchone()
        n = int(row[0]) if row else 0
        size8 = os.path.getsize(self.dir / "vec.i8") // DIM
        if size8 < n:  # the arena lost rows the manifest committed (power loss without fsync): rebuild
            self.needs_rebuild = True
            n = size8
        if not self.readonly:
            self.f8.truncate(n * DIM)
            self.f32.truncate(n * 4 * DIM)
        self.arena_len = n
        self.cache = VecCache(max(1024, n))
        if n:
            self.cache.i8[:n] = np.fromfile(self.dir / "vec.i8", dtype=np.int8, count=n * DIM).reshape(n, DIM)
        for slot, p in self.db.execute("SELECT slot, path FROM chunks WHERE slot < ?", (n,)):
            self.cache.key[slot], self.cache.path[slot], self.cache.live[slot] = slot, p, True
        self.cache.n = n
        dirty = [] if self.readonly else [r[0] for r in self.db.execute("SELECT path FROM dirty")]
        if dirty:
            for p in dirty:
                self.twriter.delete_documents("path", p)
                rows = self.db.execute("SELECT text FROM chunks WHERE path = ? ORDER BY idx", (p,))
                self._tadd(p, [r[0] for r in rows])
            self._commit_bm25(force=True)
        self.tindex.reload()

    def _commit_bm25(self, force: bool = False) -> None:
        if not force and self.pending < self.commit_every and time.monotonic() - self.last_commit < self.commit_secs:
            return
        self.twriter.commit()
        self.db.execute("DELETE FROM dirty")
        self.pending, self.last_commit = 0, time.monotonic()
        self.tindex.reload()

    def upsert_many(self, notes: list[dict]) -> None:
        with self.wlock:
            start, adds, v8_all, v32_all = self.arena_len, [], [], []
            for n in notes:
                v8 = to_i8(n["vecs"])
                slots = list(range(self.arena_len, self.arena_len + len(n["texts"])))
                self.arena_len += len(slots)
                v8_all.append(v8)
                v32_all.append(n["vecs"].astype(np.float32))
                adds.append((n, slots, v8))
            self.f8.write(np.concatenate(v8_all).tobytes())
            self.f8.flush()
            self.f32.write(np.concatenate(v32_all).tobytes())
            self.f32.flush()
            kills = []
            c = self.db
            c.execute("BEGIN IMMEDIATE")
            try:
                for n, slots, _ in adds:
                    old = [r[0] for r in c.execute("SELECT slot FROM chunks WHERE path = ?", (n["path"],))]
                    kills += old
                    c.execute("DELETE FROM chunks WHERE path = ?", (n["path"],))
                    c.executemany("INSERT INTO free(slot) VALUES(?)", [(x,) for x in old])
                    c.executemany("INSERT INTO chunks(slot, path, idx, text) VALUES(?,?,?,?)",
                                  [(s, n["path"], i, t) for i, (s, t) in enumerate(zip(slots, n["texts"]))])
                    c.execute("DELETE FROM edges WHERE src = ?", (n["path"],))
                    c.executemany("INSERT INTO edges VALUES(?, ?, 'link')", [(n["path"], d) for d in n["links"]])
                    c.execute("INSERT OR REPLACE INTO notes VALUES(?, ?)", (n["path"], json.dumps(n["meta"])))
                    c.execute("INSERT OR IGNORE INTO dirty VALUES(?)", (n["path"],))
                c.execute("INSERT OR REPLACE INTO manifest VALUES('arena_len', ?)", (str(self.arena_len),))
                c.execute("COMMIT")
            except BaseException:
                c.execute("ROLLBACK")
                self.arena_len = start
                raise
            with self.cache.lock:
                for s in kills:
                    self.cache.kill(s)
                for n, slots, v8 in adds:
                    for s, v in zip(slots, v8):
                        self.cache.put(s, s, n["path"], v)
            for n, _, _ in adds:
                self.twriter.delete_documents("path", n["path"])
                self._tadd(n["path"], n["texts"])
            self.pending += len(adds)
            self._commit_bm25()

    def check(self, expected: dict[str, int]) -> dict:
        ok = self.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and not self.needs_rebuild
        counts = dict(self.db.execute("SELECT n.path, COUNT(c.slot) FROM notes n LEFT JOIN chunks c ON c.path = n.path "
                                      "GROUP BY n.path").fetchall())
        edges = dict(self.db.execute("SELECT n.path, COUNT(e.src) FROM notes n LEFT JOIN edges e ON e.src = n.path "
                                     "GROUP BY n.path").fetchall())
        s = self.tindex.searcher()
        partial = 0
        for p, k in counts.items():
            hits = len(s.search(self.tindex.parse_query(f'path:"{p}"'), 1000).hits)
            if k != expected.get(p, -1) or hits != k or edges.get(p) != 3:
                partial += 1
        live = self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"notes": len(counts), "partial": partial, "integrity": ok and s.num_docs == live}

    def close(self) -> None:
        if not self.readonly:
            self.flush()
            self.twriter.wait_merging_threads()
            self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()


STORES = {"sqlite": SqliteStore, "custom": CustomStore, "hybrid": HybridStore, "lance": LanceStore}


def open_store(name: str, path: Path, **kw):
    return STORES[name](path, **kw)


# ---------------------------------------------------------------- benchmarks

def query_lat(store, corpus: Corpus, n: int = 200) -> tuple[float, float]:
    out = []
    for i in range(n + 5):
        t = time.perf_counter()
        store.query(corpus.queries[i], corpus.qvecs[i])
        if i >= 5:
            out.append((time.perf_counter() - t) * 1e3)
    return percentile(out, 50), percentile(out, 95)


def cmd_ingest(args) -> int:
    corpus = Corpus()
    path = WORK / "stores" / f"{args.store}-{args.notes}"
    shutil.rmtree(path, ignore_errors=True)
    store = open_store(args.store, path)
    marks, t0, chunks = [], time.perf_counter(), 0
    window = time.perf_counter()
    for i in range(args.notes):
        note = corpus.note(i)
        store.upsert(note)
        chunks += len(note["texts"])
        if (i + 1) % max(1, args.notes // 10) == 0:
            now = time.perf_counter()
            marks.append({"notes": i + 1, "notes_per_s": (args.notes // 10) / (now - window),
                          "size_mb": store.size_mb()})
            window = now
            print(json.dumps(marks[-1]), flush=True)
    if hasattr(store, "flush"):
        store.flush()
    total = time.perf_counter() - t0
    # re-upsert 10% of the notes (edits), then measure
    t = time.perf_counter()
    for i in range(0, args.notes, 10):
        store.upsert(corpus.note(i))
    reup = (args.notes // 10) / (time.perf_counter() - t)
    if hasattr(store, "flush"):
        store.flush()
    p50, p95 = query_lat(store, corpus)
    row = {"store": args.store, "notes": args.notes, "chunks": chunks, "ingest_s": total,
           "notes_per_s": args.notes / total, "reupsert_notes_per_s": reup, "size_mb": store.size_mb(),
           "query_p50_ms": p50, "query_p95_ms": p95, "rss_mb": rss_mb(),
           "compaction_p50_s": percentile(getattr(store, "compactions", []), 50),
           "compaction_max_s": max(getattr(store, "compactions", [0]) or [0])}
    store.close()
    st = startup(args.store, path)
    row.update(st)
    append_jsonl(WORK / "store.jsonl", row)
    print(table([row]))
    return 0


def startup(name: str, path: Path) -> dict:
    """Open + first query in a fresh process (imports excluded), median of 3."""
    res = []
    for _ in range(3):
        out = subprocess.run([sys.executable, "-c", (
            "import sys; sys.path.insert(0, '.');"
            "import tests.ev" "al.design.bench_store as b; b._startup_child(sys.argv[1], sys.argv[2])"), name, str(path)],
            capture_output=True, text=True, cwd=Path(__file__).resolve().parents[3])
        try:
            res.append(json.loads(out.stdout.strip().splitlines()[-1]))
        except (IndexError, json.JSONDecodeError):
            print(out.stderr[-2000:], file=sys.stderr)
            return {}
    res.sort(key=lambda r: r["open_ms"] + r["first_query_ms"])
    return res[1]


def _startup_child(name: str, path: str) -> None:
    import lancedb  # noqa: F401  (imports outside the timed window)
    import lmdb  # noqa: F401
    import simsimd  # noqa: F401
    import tantivy  # noqa: F401
    corpus_q = json.loads((WORK / "queries.jsonl").read_text().splitlines()[7])["q"]
    qv = np.load(WORK / "query_vecs.npy")[7]
    t = time.perf_counter()
    store = open_store(name, Path(path))
    t1 = time.perf_counter()
    store.query(corpus_q, qv)
    t2 = time.perf_counter()
    print(json.dumps({"open_ms": (t1 - t) * 1e3, "first_query_ms": (t2 - t1) * 1e3, "startup_rss_mb": rss_mb()}))


# ---- crash consistency

def _crash_child(name: str, path: str, start: int, progress: str) -> None:
    corpus = Corpus()
    store = open_store(name, Path(path))
    fd = os.open(progress, os.O_WRONLY | os.O_CREAT | os.O_APPEND)
    i = start
    while True:
        note = corpus.note(i % 3000)  # mix of new notes and re-upserts once i passes 3000
        note["meta"] = {**note["meta"], "seq": i}
        store.upsert(note)
        os.write(fd, f"{i}\n".encode())
        i += 1


def cmd_crash(args) -> int:
    corpus = Corpus()
    base = WORK / "stores" / f"crash-{args.store}"
    shutil.rmtree(base, ignore_errors=True)
    store = open_store(args.store, base)
    for i in range(args.seed_notes):
        store.upsert(corpus.note(i))
    store.close()
    expected = {corpus.note(i)["path"]: len(corpus.note(i)["texts"]) for i in range(3000)}
    rows = []
    rng = random.Random(0)
    for trial in range(args.trials):
        prog = base / f"progress-{trial}"
        prog.unlink(missing_ok=True)
        start = args.seed_notes + trial * 10_000
        child = subprocess.Popen([sys.executable, "-c", (
            "import sys; sys.path.insert(0, '.');"
            "import tests.ev" "al.design.bench_store as b; b._crash_child(*sys.argv[1:3], int(sys.argv[3]), sys.argv[4])"),
            args.store, str(base), str(start), str(prog)], cwd=Path(__file__).resolve().parents[3],
            stderr=subprocess.DEVNULL)
        time.sleep(3.0 + rng.random() * 4.0)  # past imports and open; kill lands mid-write
        child.send_signal(signal.SIGKILL)
        child.wait()
        done = [int(x) for x in prog.read_text().split()] if prog.exists() else []
        t = time.perf_counter()
        try:
            s = open_store(args.store, base)
            reopen = (time.perf_counter() - t) * 1e3
            chk = s.check(expected)
            lost = _lost(s, corpus, done)
            s.close()
            ok = True
        except Exception as e:  # noqa: BLE001  (a store that won't open is the finding)
            chk, reopen, lost, ok = {"error": repr(e)[:120]}, float("nan"), -1, False
        row = {"store": args.store, "trial": trial, "writes_before_kill": len(done), "opens": ok,
               "reopen_ms": reopen, "lost_acked_writes": lost, **chk}
        rows.append(row)
        append_jsonl(WORK / "crash.jsonl", row)
        print(table([row]).splitlines()[-1], flush=True)
    print(table(rows))
    return 0


def _lost(store, corpus: Corpus, done: list[int]) -> int:
    """Acknowledged writes (the child logged i after upsert returned) whose version is not visible after
    recovery: the note's stored ``seq`` must be >= i (a later write of the same path may supersede it)."""
    if isinstance(store, HybridStore):
        seq = {p: json.loads(m).get("seq", -1) for p, m in store.db.execute("SELECT path, meta FROM notes")}
    elif isinstance(store, SqliteStore):
        seq = {p: json.loads(m).get("seq", -1) for p, m in store.conn().execute("SELECT path, meta FROM notes")}
    elif isinstance(store, CustomStore):
        with store.env.begin(db=store.db_notes) as tx:
            seq = {k.decode(): json.loads(v)["meta"].get("seq", -1) for k, v in tx.cursor()}
    else:
        seq = {p: json.loads(m).get("seq", -1) for p, m in store.side.execute("SELECT path, meta FROM notes")}
    return sum(1 for i in done[-50:] if seq.get(corpus.note(i % 3000)["path"], -1) < i)


# ---- concurrency

def cmd_concurrency(args) -> int:
    corpus = Corpus()
    src = WORK / "stores" / f"{args.store}-{args.notes}"
    if not src.exists():
        print(f"build {src} first with ingest --notes {args.notes}", file=sys.stderr)
        return 2
    rows = []
    for mode in args.modes.split(","):
        for clients in [int(c) for c in args.clients.split(",")]:
            for mix in [float(m) for m in args.mix.split(",")]:
                path = WORK / "stores" / f"conc-{args.store}"
                shutil.rmtree(path, ignore_errors=True)
                shutil.copytree(src, path)
                store = open_store(args.store, path)
                rows.append(_conc_run(store, corpus, clients, mix, args.seconds, mode))
                store.close()
                append_jsonl(WORK / "concurrency.jsonl", rows[-1])
                print(table([rows[-1]]).splitlines()[-1], flush=True)
    print(table(rows))
    return 0


def _conc_run(store, corpus: Corpus, clients: int, read_frac: float, seconds: float, mode: str) -> dict:
    lat = {"r": [], "w": []}
    stop = time.monotonic() + seconds
    q: Queue = Queue()
    lk = threading.Lock()
    counter = [10**6]

    def writer_loop():  # group commit: drain up to 32 queued notes into one transaction
        while time.monotonic() < stop + 1:
            try:
                first = q.get(timeout=0.05)
            except Empty:
                continue
            batch = [first]
            while len(batch) < 32:
                try:
                    batch.append(q.get_nowait())
                except Empty:
                    break
            last = {n["path"]: n for n, _ in batch}  # two agents editing one note in a batch: last write wins
            try:
                store.upsert_many(list(last.values()))
                for _, f in batch:
                    f.set_result(True)
            except Exception as e:  # noqa: BLE001
                for _, f in batch:
                    f.set_exception(e)

    if mode == "group":
        threading.Thread(target=writer_loop, daemon=True).start()

    def client(cid: int):
        rng = random.Random(cid)
        while time.monotonic() < stop:
            t = time.perf_counter()
            if rng.random() < read_frac:
                i = rng.randrange(len(corpus.queries))
                store.query(corpus.queries[i], corpus.qvecs[i])
                kind = "r"
            else:
                with lk:
                    counter[0] += 1
                    i = counter[0] if rng.random() < 0.5 else rng.randrange(1000)  # new note or an edit
                note = corpus.note(i)
                if mode == "group":
                    f: Future = Future()
                    q.put((note, f))
                    f.result()
                else:
                    store.upsert(note)
                kind = "w"
            lat[kind].append((time.perf_counter() - t) * 1e3)

    ths = [threading.Thread(target=client, args=(c,)) for c in range(clients)]
    t0 = time.perf_counter()
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    el = time.perf_counter() - t0
    return {"store": store.name, "mode": mode, "clients": clients, "read_frac": read_frac,
            "reads_per_s": len(lat["r"]) / el, "writes_per_s": len(lat["w"]) / el,
            "read_p50_ms": percentile(lat["r"], 50), "read_p95_ms": percentile(lat["r"], 95),
            "write_p50_ms": percentile(lat["w"], 50), "write_p95_ms": percentile(lat["w"], 95)}


# ---- write batching (group commit) and process-parallel clients

def cmd_batch(args) -> int:
    """Notes/s when one writer commits B notes per transaction (what group commit buys N concurrent agents)."""
    corpus = Corpus()
    rows = []
    for b in [int(x) for x in args.batches.split(",")]:
        path = WORK / "stores" / f"batch-{args.store}"
        shutil.rmtree(path, ignore_errors=True)
        store = open_store(args.store, path)
        store.upsert(corpus.note(0))
        t = time.perf_counter()
        for lo in range(1, args.notes, b):
            store.upsert_many([corpus.note(i) for i in range(lo, min(args.notes, lo + b))])
        if hasattr(store, "flush"):
            store.flush()
        el = time.perf_counter() - t
        rows.append({"store": args.store, "batch": b, "notes": args.notes, "notes_per_s": (args.notes - 1) / el})
        store.close()
        append_jsonl(WORK / "batch.jsonl", rows[-1])
        print(table([rows[-1]]).splitlines()[-1], flush=True)
    print(table(rows))
    return 0


def _proc_child(name: str, path: str, role: str, seed: int, sync_dir: str) -> None:
    corpus = Corpus()
    store = open_store(name, Path(path), **({"readonly": True} if name in ("custom", "hybrid") and role == "r" else {}))
    sd = Path(sync_dir)
    (sd / f"ready-{role}{seed}").touch()
    while not (sd / "go").exists():
        time.sleep(0.005)
    end = float((sd / "go").read_text())
    rng = random.Random(seed)
    lat = []
    i = 10**6 + seed * 10**5
    while time.time() < end:
        t = time.perf_counter()
        if role == "r":
            j = rng.randrange(len(corpus.queries))
            store.query(corpus.queries[j], corpus.qvecs[j])
        else:
            i += 1
            store.upsert(corpus.note(i if rng.random() < 0.5 else rng.randrange(1000)))
        lat.append(round((time.perf_counter() - t) * 1e3, 3))
    print(json.dumps(lat))


def cmd_procs(args) -> int:
    """N reader processes + 1 writer process on one store: real parallelism (no GIL), stdio-style clients."""
    src = WORK / "stores" / f"{args.store}-{args.notes}"
    rows = []
    for n in [int(c) for c in args.clients.split(",")]:
        path = WORK / "stores" / f"procs-{args.store}"
        shutil.rmtree(path, ignore_errors=True)
        shutil.copytree(src, path)
        sync = WORK / "stores" / "procs-sync"
        shutil.rmtree(sync, ignore_errors=True)
        sync.mkdir(parents=True)
        roles = [("r", k) for k in range(n)] + ([("w", 0)] if args.writer else [])
        kids = [subprocess.Popen([sys.executable, "-c", (
            "import sys; sys.path.insert(0, '.');"
            "import tests.ev" "al.design.bench_store as b; b._proc_child(*sys.argv[1:4], int(sys.argv[4]), sys.argv[5])"),
            args.store, str(path), r, str(k), str(sync)], cwd=Path(__file__).resolve().parents[3],
            stdout=subprocess.PIPE, stderr=(sync / f"err-{r}{k}").open("w"), text=True) for r, k in roles]
        deadline = time.time() + 300
        while len(list(sync.glob("ready-*"))) < len(roles) and time.time() < deadline:
            time.sleep(0.05)
        (sync / "go").write_text(str(time.time() + 0.2 + args.seconds))
        outs = [json.loads(kid.communicate()[0].strip().splitlines()[-1] or "[]") for kid in kids]
        rl = [x for (r, _), o in zip(roles, outs) if r == "r" for x in o]
        wl = [x for (r, _), o in zip(roles, outs) if r == "w" for x in o]
        rows.append({"store": args.store, "reader_procs": n, "writer_proc": int(args.writer),
                     "reads_per_s": len(rl) / args.seconds, "read_p50_ms": percentile(rl, 50),
                     "read_p95_ms": percentile(rl, 95), "writes_per_s": len(wl) / args.seconds,
                     "write_p95_ms": percentile(wl, 95)})
        append_jsonl(WORK / "procs.jsonl", rows[-1])
        print(table([rows[-1]]).splitlines()[-1], flush=True)
        shutil.rmtree(path, ignore_errors=True)
    print(table(rows))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--store", choices=list(STORES), required=True)
    a.add_argument("--notes", type=int, default=5000)
    c = sub.add_parser("crash")
    c.add_argument("--store", choices=list(STORES), required=True)
    c.add_argument("--trials", type=int, default=10)
    c.add_argument("--seed-notes", type=int, default=500)
    k = sub.add_parser("concurrency")
    k.add_argument("--store", choices=list(STORES), required=True)
    k.add_argument("--notes", type=int, default=5000)
    k.add_argument("--clients", default="1,8,32")
    k.add_argument("--mix", default="0.9,0.5")
    k.add_argument("--modes", default="direct,group")
    k.add_argument("--seconds", type=float, default=8.0)
    b = sub.add_parser("batch")
    b.add_argument("--store", choices=list(STORES), required=True)
    b.add_argument("--notes", type=int, default=2000)
    b.add_argument("--batches", default="1,8,32")
    pp = sub.add_parser("procs")
    pp.add_argument("--store", choices=list(STORES), required=True)
    pp.add_argument("--notes", type=int, default=5000)
    pp.add_argument("--clients", default="1,8,32")
    pp.add_argument("--seconds", type=float, default=8.0)
    pp.add_argument("--no-writer", dest="writer", action="store_false")
    args = ap.parse_args(argv)
    return {"ingest": cmd_ingest, "crash": cmd_crash, "concurrency": cmd_concurrency, "batch": cmd_batch,
            "procs": cmd_procs}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
