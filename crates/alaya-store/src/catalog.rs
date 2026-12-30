//! The SQLite catalog: derived and deletable (the event log is the source of truth), so it runs at
//! `synchronous=NORMAL`. All SQL is parameterised.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, Transaction, params};

use crate::arena::ContentId;
use crate::log::Event;

pub const FORMAT_VERSION: &str = "1";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS manifest(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS namespaces(id TEXT PRIMARY KEY, vault TEXT, log TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS arenas(ns TEXT PRIMARY KEY, generation INTEGER NOT NULL, len INTEGER NOT NULL,
    dead INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sources(ns TEXT NOT NULL, source TEXT NOT NULL, seq INTEGER NOT NULL,
    deleted INTEGER NOT NULL, source_date TEXT, meta TEXT NOT NULL, PRIMARY KEY(ns, source));
CREATE TABLE IF NOT EXISTS chunks(ns TEXT NOT NULL, source TEXT NOT NULL, ord INTEGER NOT NULL,
    content_id BLOB NOT NULL, span_start INTEGER NOT NULL, span_end INTEGER NOT NULL, text TEXT NOT NULL,
    meta TEXT NOT NULL, PRIMARY KEY(ns, source, ord));
CREATE INDEX IF NOT EXISTS chunks_cid ON chunks(ns, content_id);
CREATE TABLE IF NOT EXISTS vectors(ns TEXT NOT NULL, content_id BLOB NOT NULL, model_id TEXT NOT NULL,
    slot INTEGER NOT NULL, PRIMARY KEY(ns, content_id, model_id));
CREATE TABLE IF NOT EXISTS edges(ns TEXT NOT NULL, source TEXT NOT NULL, dst TEXT NOT NULL, kind TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS edges_src ON edges(ns, source);
CREATE TABLE IF NOT EXISTS events(log TEXT NOT NULL, seq INTEGER NOT NULL, device TEXT NOT NULL,
    author TEXT NOT NULL, ns TEXT NOT NULL, hlc INTEGER NOT NULL, source TEXT NOT NULL,
    source_seq INTEGER NOT NULL, deleted INTEGER NOT NULL, content_hash TEXT NOT NULL,
    principal TEXT NOT NULL, agent TEXT NOT NULL, PRIMARY KEY(log, seq));
CREATE TABLE IF NOT EXISTS log_applied(log TEXT PRIMARY KEY, seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS dirty(ns TEXT NOT NULL, source TEXT NOT NULL, PRIMARY KEY(ns, source));
CREATE TABLE IF NOT EXISTS confirm_tokens(sig TEXT PRIMARY KEY, expires_at INTEGER NOT NULL);
";

pub fn open(path: &Path) -> rusqlite::Result<Connection> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(10))?;
    conn.pragma_update(None, "journal_mode", "WAL")?;
    conn.pragma_update(None, "synchronous", "NORMAL")?;
    conn.execute_batch(SCHEMA)?;
    Ok(conn)
}

pub fn manifest_get(conn: &Connection, key: &str) -> rusqlite::Result<Option<String>> {
    conn.query_row("SELECT value FROM manifest WHERE key = ?1", [key], |r| {
        r.get(0)
    })
    .optional()
}

pub fn manifest_set(conn: &Connection, key: &str, value: &str) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO manifest(key, value) VALUES (?1, ?2)",
        [key, value],
    )
    .map(|_| ())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaState {
    pub generation: u64,
    pub len: u64,
    pub dead: u64,
}

pub fn arena_get(conn: &Connection, ns: &str) -> rusqlite::Result<Option<ArenaState>> {
    conn.query_row(
        "SELECT generation, len, dead FROM arenas WHERE ns = ?1",
        [ns],
        |r| {
            Ok(ArenaState {
                generation: r.get(0)?,
                len: r.get(1)?,
                dead: r.get(2)?,
            })
        },
    )
    .optional()
}

pub fn arena_put(conn: &Connection, ns: &str, a: &ArenaState) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT OR REPLACE INTO arenas(ns, generation, len, dead) VALUES (?1, ?2, ?3, ?4)",
        params![ns, a.generation, a.len, a.dead],
    )
    .map(|_| ())
}

/// For each `(ns, source, seq)`, whether it is newer than the committed sequence for that source (and
/// than any earlier item in the list). A stale write is dropped (S&R "Write path" step 1).
pub fn newer(conn: &Connection, items: &[(&str, &str, u64)]) -> rusqlite::Result<Vec<bool>> {
    let mut cur: HashMap<(&str, &str), u64> = HashMap::new();
    let mut q = conn.prepare_cached("SELECT seq FROM sources WHERE ns = ?1 AND source = ?2")?;
    let mut out = Vec::with_capacity(items.len());
    for &(ns, source, seq) in items {
        let c = match cur.get(&(ns, source)) {
            Some(c) => *c,
            None => q
                .query_row([ns, source], |r| r.get::<_, u64>(0))
                .optional()?
                .unwrap_or(0),
        };
        out.push(seq > c);
        cur.insert((ns, source), c.max(seq));
    }
    Ok(out)
}

pub fn has_vector(
    conn: &Connection,
    ns: &str,
    cid: &ContentId,
    model: &str,
) -> rusqlite::Result<bool> {
    conn.prepare_cached(
        "SELECT 1 FROM vectors WHERE ns = ?1 AND content_id = ?2 AND model_id = ?3",
    )?
    .exists(params![ns, cid, model])
}

pub fn insert_vectors(
    tx: &Transaction,
    model: &str,
    vectors: &[(String, ContentId, u64)],
) -> rusqlite::Result<()> {
    let mut ins = tx.prepare_cached(
        "INSERT OR REPLACE INTO vectors(ns, content_id, model_id, slot) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for (ns, cid, slot) in vectors {
        ins.execute(params![ns, cid, model, slot])?;
    }
    Ok(())
}

/// One catalog transaction for a committed batch (S&R "Write path" step 3): replace each final
/// source's chunks, edges and meta; insert the new vector rows; count slots whose last reference went
/// as dead; set dirty marks; append the derived event rows and the last applied event per log.
pub fn apply(
    tx: &Transaction,
    model: &str,
    events: &[(&str, &Event)],
    finals: &[&Event],
    vectors: &[(String, ContentId, u64)],
    dead: &mut HashMap<String, u64>,
) -> rusqlite::Result<()> {
    insert_vectors(tx, model, vectors)?;
    let mut old_cids =
        tx.prepare_cached("SELECT content_id FROM chunks WHERE ns = ?1 AND source = ?2")?;
    let mut ins_chunk = tx.prepare_cached(
        "INSERT INTO chunks(ns, source, ord, content_id, span_start, span_end, text, meta) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
    )?;
    let mut ins_edge =
        tx.prepare_cached("INSERT INTO edges(ns, source, dst, kind) VALUES (?1, ?2, ?3, ?4)")?;
    let mut candidates: HashSet<(String, ContentId)> = HashSet::new();
    for ev in finals {
        let (ns, b) = (ev.ns.as_str(), &ev.body);
        for cid in old_cids.query_map([ns, &b.source], |r| r.get::<_, ContentId>(0))? {
            candidates.insert((ns.to_string(), cid?));
        }
        tx.execute(
            "DELETE FROM chunks WHERE ns = ?1 AND source = ?2",
            [ns, &b.source],
        )?;
        tx.execute(
            "DELETE FROM edges WHERE ns = ?1 AND source = ?2",
            [ns, &b.source],
        )?;
        for (ord, c) in b.chunks.iter().flatten().enumerate() {
            let cid = crate::content_id(&c.text);
            ins_chunk.execute(params![
                ns, b.source, ord, cid, c.span.0, c.span.1, c.text, c.meta
            ])?;
        }
        for e in &b.edges {
            ins_edge.execute(params![ns, b.source, e.dst, e.kind])?;
        }
        tx.execute(
            "INSERT OR REPLACE INTO sources(ns, source, seq, deleted, source_date, meta) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![ns, b.source, b.source_seq, b.chunks.is_none(), b.source_date, b.meta],
        )?;
        tx.execute(
            "INSERT OR IGNORE INTO dirty(ns, source) VALUES (?1, ?2)",
            [ns, &b.source],
        )?;
    }
    let mut free = tx.prepare_cached(
        "DELETE FROM vectors WHERE ns = ?1 AND content_id = ?2 AND NOT EXISTS (SELECT 1 FROM chunks WHERE ns = ?1 AND content_id = ?2)",
    )?;
    for (ns, cid) in &candidates {
        let n = free.execute(params![ns, cid])? as u64;
        *dead.entry(ns.clone()).or_default() += n;
    }
    let mut ins_ev = tx.prepare_cached(
        "INSERT OR IGNORE INTO events(log, seq, device, author, ns, hlc, source, source_seq, deleted, content_hash, principal, agent)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
    )?;
    let mut applied: HashMap<&str, u64> = HashMap::new();
    for (log, e) in events {
        ins_ev.execute(params![
            log,
            e.seq,
            e.device,
            e.author,
            e.ns,
            e.hlc,
            e.body.source,
            e.body.source_seq,
            e.body.chunks.is_none(),
            e.content_hash,
            e.principal,
            e.agent
        ])?;
        let a = applied.entry(log).or_default();
        *a = (*a).max(e.seq);
    }
    for (log, seq) in applied {
        tx.execute(
            "INSERT INTO log_applied(log, seq) VALUES (?1, ?2) ON CONFLICT(log) DO UPDATE SET seq = max(seq, excluded.seq)",
            params![log, seq],
        )?;
    }
    Ok(())
}
