//! The one writer thread: group commit (S&R "Write path" steps 2-5), recovery at open and compaction.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, OptionalExtension, TransactionBehavior, params};
use tantivy::{IndexWriter, TantivyDocument, Term};

use crate::arena::{self, ContentId, ModelHash};
use crate::catalog::{self, ArenaState};
use crate::log::{Body, Event, Log, hex};
use crate::{Config, Error, Outcome, Pending, Recent, Result, Shared, content_id};

pub struct Writer {
    sh: Arc<Shared>,
    conn: Connection,
    logs: HashMap<String, Log>,
    bm25: HashMap<String, IndexWriter>,
    bm25_dirty: HashSet<String>,
    arenas: HashMap<String, ArenaState>,
    model_hash: ModelHash,
    hlc: u64,
    pending_docs: usize,
    last_commit: Instant,
    tantivy_every: usize,
    tantivy_interval: Duration,
    /// The log and the arenas are on different devices: the log's cache flush does not cover the arenas.
    arena_full_sync: bool,
}

/// The last event per `(ns, source)`: coalescing collapses derived rows only, never event rows.
fn finals<'a>(evs: &[&'a Event]) -> Vec<&'a Event> {
    let mut last: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, e) in evs.iter().enumerate() {
        last.insert((&e.ns, &e.body.source), i);
    }
    evs.iter()
        .enumerate()
        .filter(|(i, e)| last[&(e.ns.as_str(), e.body.source.as_str())] == *i)
        .map(|(_, e)| *e)
        .collect()
}

impl Writer {
    pub(crate) fn new(
        sh: Arc<Shared>,
        conn: Connection,
        logs: HashMap<String, Log>,
        arenas: HashMap<String, ArenaState>,
        cfg: &Config,
        arena_full_sync: bool,
    ) -> Result<Writer> {
        let mut bm25 = HashMap::new();
        for (id, info) in &sh.ns {
            bm25.insert(
                id.clone(),
                info.bm25.index.writer_with_num_threads(1, 20_000_000)?,
            );
        }
        Ok(Writer {
            model_hash: arena::model_hash(&sh.model_id),
            sh,
            conn,
            logs,
            bm25,
            bm25_dirty: HashSet::new(),
            arenas,
            hlc: 0,
            pending_docs: 0,
            last_commit: Instant::now(),
            tantivy_every: cfg.tantivy_every.max(1),
            tantivy_interval: cfg.tantivy_interval,
            arena_full_sync,
        })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    /// Hybrid logical clock: physical milliseconds in the high bits, a counter in the low 16.
    fn next_hlc(&mut self) -> u64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64)
            << 16;
        self.hlc = now.max(self.hlc + 1);
        self.hlc
    }

    fn log_key(&self, ns: &str) -> &str {
        &self.sh.ns[ns].log_key
    }

    pub fn run(mut self) {
        loop {
            let wait = (self.pending_docs > 0).then(|| {
                self.tantivy_interval
                    .saturating_sub(self.last_commit.elapsed())
            });
            let (batch, done) = self.sh.pop_batch(wait);
            if !batch.is_empty() {
                self.flush(batch);
            }
            let due = self.pending_docs >= self.tantivy_every
                || (self.pending_docs > 0
                    && (done || self.last_commit.elapsed() >= self.tantivy_interval));
            if due && let Err(e) = self.commit_bm25() {
                self.fail(&e);
            }
            if done {
                return;
            }
        }
    }

    fn fail(&self, e: &Error) {
        self.sh
            .failed
            .lock()
            .unwrap()
            .get_or_insert_with(|| e.to_string());
    }

    fn flush(&mut self, batch: Vec<Pending>) {
        if let Some(m) = self.sh.failed.lock().unwrap().clone() {
            for p in batch {
                let _ = p.ack.send(Err(Error::Failed(m.clone())));
            }
            return;
        }
        match self.try_flush(&batch) {
            Ok((outcomes, touched)) => {
                for (p, o) in batch.into_iter().zip(outcomes) {
                    let _ = p.ack.send(Ok(o));
                }
                // After the acks: a write never waits for (or fails on) compaction.
                for ns in touched {
                    if let Err(e) = self.maybe_compact(&ns) {
                        self.fail(&e);
                    }
                }
            }
            Err(e) => {
                // Fail-stop: the log, arenas and catalog may disagree in memory; reopening recovers.
                self.fail(&e);
                for p in batch {
                    let _ = p.ack.send(Err(Error::Failed(e.to_string())));
                }
            }
        }
    }

    fn try_flush(&mut self, batch: &[Pending]) -> Result<(Vec<Outcome>, HashSet<String>)> {
        let items: Vec<_> = batch
            .iter()
            .map(|p| (p.w.ns.as_str(), p.w.source.as_str(), p.seq))
            .collect();
        let keep = catalog::newer(&self.conn, &items)?;
        let mut events = Vec::new();
        let mut provided = HashMap::new();
        for (p, &k) in batch.iter().zip(&keep) {
            if !k {
                continue;
            }
            let w = &p.w;
            let body = Body {
                source: w.source.clone(),
                source_seq: p.seq,
                source_date: w.source_date.clone(),
                meta: w.meta.clone(),
                chunks: w.chunks.clone(),
                edges: w.edges.clone(),
            };
            let hlc = self.next_hlc();
            events.push(Event::new(&w.ns, hlc, &w.principal, &w.agent, body));
            provided.extend(p.vectors.iter().map(|(c, v)| (*c, v.clone())));
        }
        // Group by log; per-source order is kept (stable sort, and a source's namespace has one log).
        events.sort_by(|a, b| self.log_key(&a.ns).cmp(self.log_key(&b.ns)));
        let refs: Vec<&Event> = events.iter().collect();
        let fin = finals(&refs);
        let vectors = self.ensure_vectors(&fin, &provided, &mut HashMap::new(), false)?;

        // Commit point: the batch is durable in the event log(s).
        let t = Instant::now();
        for group in
            events.chunk_by_mut(|a, b| self.sh.ns[&a.ns].log_key == self.sh.ns[&b.ns].log_key)
        {
            let key = self.sh.ns[&group[0].ns].log_key.clone();
            let log = self
                .logs
                .get_mut(&key)
                .expect("log opened for every namespace");
            log.commit(group)?;
            self.sh
                .rotations
                .lock()
                .unwrap()
                .insert(key, log.rotations.load(Ordering::Relaxed));
        }
        self.sh
            .counters
            .log_sync_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);

        let refs: Vec<&Event> = events.iter().collect();
        let fin = finals(&refs);
        let sh = self.sh.clone();
        let tagged: Vec<(&str, &Event)> = events
            .iter()
            .map(|e| (sh.ns[&e.ns].log_key.as_str(), e))
            .collect();
        self.apply(&tagged, &fin, &vectors)?;
        self.publish(&fin)?;
        self.sh.counters.batches.fetch_add(1, Ordering::Relaxed);
        self.sh
            .counters
            .writes
            .fetch_add(batch.len() as u64, Ordering::Relaxed);
        let touched: HashSet<String> = fin.iter().map(|e| e.ns.clone()).collect();
        let outcomes = batch
            .iter()
            .zip(keep)
            .map(|(p, k)| {
                if k {
                    Outcome::Applied { seq: p.seq }
                } else {
                    Outcome::Superseded { seq: p.seq }
                }
            })
            .collect();
        Ok((outcomes, touched))
    }

    /// Vectors the final rows need that the catalog lacks: adopt a salvaged arena row, else use the
    /// caller's embedding, else embed here. Appends to the arenas and syncs each touched arena once:
    /// `full` flushes the drive cache; otherwise the event log's commit that follows does (see `Generation::push`).
    fn ensure_vectors(
        &mut self,
        finals: &[&Event],
        provided: &HashMap<ContentId, Vec<f32>>,
        salvage: &mut HashMap<(String, ContentId), u64>,
        full: bool,
    ) -> Result<Vec<(String, ContentId, u64)>> {
        let items: Vec<(&str, &str)> = finals
            .iter()
            .flat_map(|e| {
                e.body
                    .chunks
                    .iter()
                    .flatten()
                    .map(move |c| (e.ns.as_str(), c.text.as_str()))
            })
            .collect();
        self.ensure_vectors_for(&items, provided, salvage, full)
    }

    fn ensure_vectors_for(
        &mut self,
        items: &[(&str, &str)],
        provided: &HashMap<ContentId, Vec<f32>>,
        salvage: &mut HashMap<(String, ContentId), u64>,
        full: bool,
    ) -> Result<Vec<(String, ContentId, u64)>> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        let mut need: Vec<(&str, ContentId, Option<Vec<f32>>)> = Vec::new();
        let mut to_embed: Vec<(usize, &str)> = Vec::new();
        for &(ns, text) in items {
            let cid = content_id(text);
            if !seen.insert((ns, cid))
                || catalog::has_vector(&self.conn, ns, &cid, &self.sh.model_id)?
            {
                continue;
            }
            if let Some(slot) = salvage.remove(&(ns.to_string(), cid)) {
                out.push((ns.to_string(), cid, slot));
                let a = self.arenas.get_mut(ns).expect("arena per namespace");
                a.dead = a.dead.saturating_sub(1);
                continue;
            }
            match provided.get(&cid) {
                Some(v) => need.push((ns, cid, Some(v.clone()))),
                None => {
                    to_embed.push((need.len(), text));
                    need.push((ns, cid, None));
                }
            }
        }
        if !to_embed.is_empty() {
            let texts: Vec<&str> = to_embed.iter().map(|(_, t)| *t).collect();
            let vs = self.sh.embedder.embed(&texts);
            self.sh.check_embeddings(&vs, texts.len())?;
            for ((i, _), v) in to_embed.iter().zip(vs) {
                need[*i].2 = Some(v);
            }
        }
        let mut by_ns: BTreeMap<&str, Vec<(ContentId, Vec<f32>)>> = BTreeMap::new();
        for (ns, cid, v) in need {
            by_ns
                .entry(ns)
                .or_default()
                .push((cid, v.expect("embedded")));
        }
        if by_ns.is_empty() {
            return Ok(out);
        }
        let gens = self.sh.gens.read().unwrap();
        let t = Instant::now();
        for (ns, rows) in &by_ns {
            let a = self.arenas.get_mut(*ns).expect("arena per namespace");
            gens[*ns].append(a.len, rows, self.model_hash)?;
            out.extend(
                rows.iter()
                    .enumerate()
                    .map(|(i, (cid, _))| (ns.to_string(), *cid, a.len + i as u64)),
            );
            a.len += rows.len() as u64;
        }
        for ns in by_ns.keys() {
            if full || self.arena_full_sync {
                gens[*ns].sync()?
            } else {
                gens[*ns].push()?
            }
        }
        let c = &self.sh.counters;
        c.arena_sync_ns
            .fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        c.arena_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    fn apply(
        &mut self,
        events: &[(&str, &Event)],
        finals: &[&Event],
        vectors: &[(String, ContentId, u64)],
    ) -> Result<()> {
        let mut dead = HashMap::new();
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        catalog::apply(&tx, &self.sh.model_id, events, finals, vectors, &mut dead)?;
        for (ns, n) in dead {
            if let Some(a) = self.arenas.get_mut(&ns) {
                a.dead += n;
            }
        }
        for (ns, a) in &self.arenas {
            catalog::arena_put(&tx, ns, a)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Step 4: publish arena lengths to readers, add tantivy documents, and keep the new chunks in the
    /// recent buffer until the next tantivy commit.
    fn publish(&mut self, finals: &[&Event]) -> Result<()> {
        {
            let gens = self.sh.gens.read().unwrap();
            for (ns, a) in &self.arenas {
                gens[ns].len.store(a.len, Ordering::SeqCst);
            }
        }
        let mut recent = self.sh.recent.lock().unwrap();
        for ev in finals {
            let Some(info) = self.sh.ns.get(&ev.ns) else {
                continue;
            };
            let b = &info.bm25;
            let w = &self.bm25[&ev.ns];
            w.delete_term(Term::from_field_text(b.source, &ev.body.source));
            recent.retain(|r| !(r.ns == ev.ns && r.source == ev.body.source));
            for c in ev.body.chunks.iter().flatten() {
                let cid = content_id(&c.text);
                let mut doc = TantivyDocument::new();
                doc.add_text(b.source, &ev.body.source);
                doc.add_text(b.cid, hex(&cid));
                doc.add_text(b.text, &c.text);
                w.add_document(doc)?;
                recent.push(Recent {
                    ns: ev.ns.clone(),
                    source: ev.body.source.clone(),
                    cid,
                    text: c.text.clone(),
                });
            }
            self.bm25_dirty.insert(ev.ns.clone());
        }
        self.pending_docs += finals.len();
        Ok(())
    }

    /// Commits tantivy, reloads readers and clears the recent buffer under one lock (a query grabs its
    /// searcher under the same lock, so a chunk is never in neither), then clears the dirty marks.
    fn commit_bm25(&mut self) -> Result<()> {
        for ns in &self.bm25_dirty {
            self.bm25
                .get_mut(ns)
                .expect("writer per namespace")
                .commit()?;
        }
        {
            let mut recent = self.sh.recent.lock().unwrap();
            for ns in &self.bm25_dirty {
                self.sh.ns[ns].bm25.reader.reload()?;
            }
            recent.clear();
        }
        self.conn.execute("DELETE FROM dirty", [])?;
        self.bm25_dirty.clear();
        self.pending_docs = 0;
        self.last_commit = Instant::now();
        Ok(())
    }

    /// Compacts a namespace's arenas once dead slots reach 25%: new generation files, then the manifest
    /// switch in one transaction. Readers holding the old generation keep it until they drop it.
    fn maybe_compact(&mut self, ns: &str) -> Result<()> {
        let a = self.arenas[ns];
        if a.len == 0 || a.dead * 4 < a.len {
            return Ok(());
        }
        let live: Vec<(ContentId, String, u64)> = self
            .conn
            .prepare("SELECT content_id, model_id, slot FROM vectors WHERE ns = ?1 ORDER BY slot")?
            .query_map([ns], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let old = self.sh.gens.read().unwrap()[ns].clone();
        let slots: Vec<u64> = live.iter().map(|l| l.2).collect();
        let g = arena::compact(&old, a.generation + 1, &slots)?;
        let st = ArenaState {
            generation: a.generation + 1,
            len: live.len() as u64,
            dead: 0,
        };
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        {
            let mut up = tx.prepare_cached(
                "UPDATE vectors SET slot = ?1 WHERE ns = ?2 AND content_id = ?3 AND model_id = ?4",
            )?;
            for (i, (cid, model, _)) in live.iter().enumerate() {
                up.execute(params![i as u64, ns, cid, model])?;
            }
        }
        catalog::arena_put(&tx, ns, &st)?;
        tx.commit()?;
        g.len.store(st.len, Ordering::SeqCst);
        self.sh
            .gens
            .write()
            .unwrap()
            .insert(ns.to_string(), Arc::new(g));
        old.mark_obsolete();
        self.arenas.insert(ns.to_string(), st);
        self.sh.counters.compactions.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Recovery at open: replay log entries past the catalog's last applied event (from the start for a
    /// deleted catalog), adopting salvaged arena rows instead of re-embedding; re-embed only chunks left
    /// without a vector; persist arena state; re-feed tantivy every dirty source from the catalog.
    pub fn recover(&mut self, salvage: &mut HashMap<(String, ContentId), u64>) -> Result<()> {
        let keys: Vec<String> = self.logs.keys().cloned().collect();
        for key in keys {
            let applied: u64 = self
                .conn
                .query_row("SELECT seq FROM log_applied WHERE log = ?1", [&key], |r| {
                    r.get(0)
                })
                .optional()?
                .unwrap_or(0);
            let evs = self.logs[&key].read_after(applied)?;
            if evs.is_empty() {
                continue;
            }
            // One pass over the whole unapplied tail: only each source's last version needs vectors, so
            // a superseded version whose rows compaction already dropped is never re-embedded.
            let items: Vec<_> = evs
                .iter()
                .map(|e| (e.ns.as_str(), e.body.source.as_str(), e.body.source_seq))
                .collect();
            let keep = catalog::newer(&self.conn, &items)?;
            let kept: Vec<&Event> = evs
                .iter()
                .zip(keep)
                .filter(|(e, k)| *k && self.sh.ns.contains_key(&e.ns))
                .map(|(e, _)| e)
                .collect();
            let fin = finals(&kept);
            let vectors = self.ensure_vectors(&fin, &HashMap::new(), salvage, true)?;
            let tagged: Vec<(&str, &Event)> = evs.iter().map(|e| (key.as_str(), e)).collect();
            self.apply(&tagged, &fin, &vectors)?;
        }
        // Chunks still without a vector (an arena that lost committed rows): adopt a verified arena row,
        // else embed. Only these are embedded.
        let missing: Vec<(String, String)> = self
            .conn
            .prepare(
                "SELECT DISTINCT c.ns, c.text FROM chunks c WHERE NOT EXISTS
                 (SELECT 1 FROM vectors v WHERE v.ns = c.ns AND v.content_id = c.content_id AND v.model_id = ?1)",
            )?
            .query_map([&self.sh.model_id], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let items: Vec<(&str, &str)> = missing
            .iter()
            .filter(|(ns, _)| self.sh.ns.contains_key(ns))
            .map(|(n, t)| (n.as_str(), t.as_str()))
            .collect();
        let vectors = self.ensure_vectors_for(&items, &HashMap::new(), salvage, true)?;
        let tx = self
            .conn
            .transaction_with_behavior(TransactionBehavior::Immediate)?;
        catalog::insert_vectors(&tx, &self.sh.model_id, &vectors)?;
        for (ns, a) in &self.arenas {
            catalog::arena_put(&tx, ns, a)?;
        }
        tx.commit()?;
        {
            let gens = self.sh.gens.read().unwrap();
            for (ns, a) in &self.arenas {
                gens[ns].len.store(a.len, Ordering::SeqCst);
            }
        }

        let dirty: Vec<(String, String)> = self
            .conn
            .prepare("SELECT ns, source FROM dirty")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        for (ns, source) in dirty {
            let (Some(info), Some(w)) = (self.sh.ns.get(&ns), self.bm25.get(&ns)) else {
                continue;
            };
            let b = &info.bm25;
            w.delete_term(Term::from_field_text(b.source, &source));
            let mut stmt = self.conn.prepare_cached(
                "SELECT content_id, text FROM chunks WHERE ns = ?1 AND source = ?2 ORDER BY ord",
            )?;
            for row in stmt.query_map([&ns, &source], |r| {
                Ok((r.get::<_, ContentId>(0)?, r.get::<_, String>(1)?))
            })? {
                let (cid, text) = row?;
                let mut doc = TantivyDocument::new();
                doc.add_text(b.source, &source);
                doc.add_text(b.cid, hex(&cid));
                doc.add_text(b.text, &text);
                w.add_document(doc)?;
            }
            self.bm25_dirty.insert(ns);
        }
        let hlc: u64 =
            self.conn
                .query_row("SELECT COALESCE(MAX(hlc), 0) FROM events", [], |r| r.get(0))?;
        self.hlc = self.hlc.max(hlc);
        self.commit_bm25()
    }
}
