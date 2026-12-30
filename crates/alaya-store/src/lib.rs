//! Alaya's store and write path (port M1, #406). Spec: `docs/design/storage-and-retrieval.md`,
//! "The recommended design in detail".
//!
//! - The signed per-device event log is the source of truth; appending a batch and syncing it is the
//!   commit point. The catalog (SQLite), the vector arenas and tantivy are derived and rebuildable.
//! - One writer thread does group commit; callers embed off the writer and are acked after publish, so
//!   a write is findable by keyword and by vector as soon as `write` returns.
//! - The store never parses Markdown: callers hand it chunks.

pub mod arena;
mod catalog;
pub mod embed;
pub mod log;
mod writer;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::{self, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use rusqlite::{Connection, OptionalExtension, params};
use tantivy::collector::{Count, TopDocs};
use tantivy::directory::MmapDirectory;
use tantivy::query::{QueryParser, TermQuery};
use tantivy::schema::{Field, IndexRecordOption, STORED, STRING, Schema, TEXT, Value};
use tantivy::{Index, IndexReader, ReloadPolicy, TantivyDocument, Term};

pub use arena::{ContentId, Generation};
pub use embed::{Embedder, StubEmbedder};
pub use log::{ChunkData as Chunk, EdgeData as Edge};

/// BLAKE3 content id of a chunk's text (p2p constraint 2).
pub fn content_id(text: &str) -> ContentId {
    *blake3::hash(text.as_bytes()).as_bytes()
}

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    Sql(rusqlite::Error),
    Index(tantivy::TantivyError),
    /// Another process owns the data dir.
    Locked(PathBuf),
    QueueFull,
    Invalid(String),
    /// The writer hit an error and stopped accepting writes (fail-stop); reopen to recover.
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "io: {e}"),
            Error::Sql(e) => write!(f, "catalog: {e}"),
            Error::Index(e) => write!(f, "tantivy: {e}"),
            Error::Locked(p) => write!(f, "data dir {} is owned by another process", p.display()),
            Error::QueueFull => write!(f, "write queue full"),
            Error::Invalid(m) => write!(f, "invalid: {m}"),
            Error::Failed(m) => write!(f, "store failed: {m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<rusqlite::Error> for Error {
    fn from(e: rusqlite::Error) -> Self {
        Error::Sql(e)
    }
}
impl From<tantivy::TantivyError> for Error {
    fn from(e: tantivy::TantivyError) -> Self {
        Error::Index(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// A namespace and where its event log lives: in its vault (`<vault>/.alaya/events/<device-id>/`), or
/// in the data dir for `private` namespaces, whose events never enter a vault.
#[derive(Clone, Debug)]
pub struct NamespaceSpec {
    pub id: String,
    pub vault: Option<PathBuf>,
}

impl NamespaceSpec {
    pub fn vault(id: &str, vault: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            vault: Some(vault.into()),
        }
    }
    pub fn private(id: &str) -> Self {
        Self {
            id: id.into(),
            vault: None,
        }
    }
}

pub struct Config {
    pub data_dir: PathBuf,
    /// Every namespace the store serves. A deleted catalog cannot say where the logs are, so they are
    /// configuration, not catalog state.
    pub namespaces: Vec<NamespaceSpec>,
    pub embedder: Arc<dyn Embedder>,
    pub segment_bytes: u64,
    pub queue_cap: usize,
    pub queue_timeout: Duration,
    pub tantivy_every: usize,
    pub tantivy_interval: Duration,
}

impl Config {
    pub fn new(
        data_dir: impl Into<PathBuf>,
        namespaces: Vec<NamespaceSpec>,
        embedder: Arc<dyn Embedder>,
    ) -> Self {
        Config {
            data_dir: data_dir.into(),
            namespaces,
            embedder,
            segment_bytes: 4 << 20,
            queue_cap: 1024,
            queue_timeout: Duration::from_secs(30),
            tantivy_every: 64,
            tantivy_interval: Duration::from_secs(1),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Interactive,
    Bulk,
}

/// A whole source (note, memory, ...) as chunks. `chunks: None` deletes it.
#[derive(Clone, Debug)]
pub struct SourceWrite {
    pub ns: String,
    pub source: String,
    pub chunks: Option<Vec<Chunk>>,
    pub edges: Vec<Edge>,
    pub meta: String,
    pub source_date: Option<String>,
    pub principal: String,
    pub agent: String,
    pub priority: Priority,
}

impl SourceWrite {
    pub fn upsert(ns: &str, source: &str, texts: &[&str]) -> Self {
        let chunks = texts
            .iter()
            .map(|t| Chunk {
                text: t.to_string(),
                span: (0, 0),
                meta: "{}".into(),
            })
            .collect();
        SourceWrite {
            ns: ns.into(),
            source: source.into(),
            chunks: Some(chunks),
            edges: vec![],
            meta: "{}".into(),
            source_date: None,
            principal: "local".into(),
            agent: String::new(),
            priority: Priority::Interactive,
        }
    }
    pub fn delete(ns: &str, source: &str) -> Self {
        SourceWrite {
            chunks: None,
            ..Self::upsert(ns, source, &[])
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Committed and published.
    Applied { seq: u64 },
    /// Dropped: a newer write for the same source was already committed.
    Superseded { seq: u64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub source: String,
    pub content_id: ContentId,
    pub text: String,
    pub score: f32,
}

#[derive(Clone, Debug)]
pub struct SourceRow {
    pub seq: u64,
    pub deleted: bool,
    pub meta: String,
    pub chunks: Vec<(ContentId, String)>,
    pub edges: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ArenaStats {
    pub generation: u64,
    pub len: u64,
    pub dead: u64,
}

/// Writer counters, for the fsync measurement (S&R open question 8).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub batches: u64,
    pub writes: u64,
    pub arena_sync_ns: u64,
    pub arena_syncs: u64,
    pub log_sync_ns: u64,
    pub log_rotations: u64,
    pub compactions: u64,
}

/// A reader's hold on one arena generation: compaction never unlinks files a snapshot still reads.
pub struct Snapshot {
    pub generation: Arc<Generation>,
    pub len: u64,
    ns: String,
}

struct Bm25 {
    index: Index,
    reader: IndexReader,
    source: Field,
    cid: Field,
    text: Field,
}

impl Bm25 {
    fn open(dir: &Path) -> Result<Bm25> {
        let mut sb = Schema::builder();
        let source = sb.add_text_field("source", STRING | STORED);
        let cid = sb.add_text_field("cid", STRING | STORED);
        let text = sb.add_text_field("text", TEXT);
        let mmap = MmapDirectory::open(dir).map_err(tantivy::TantivyError::from)?;
        let index = Index::open_or_create(mmap, sb.build())?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(Bm25 {
            index,
            reader,
            source,
            cid,
            text,
        })
    }
}

struct NsInfo {
    log_key: String,
    dir: PathBuf,
    bm25: Bm25,
}

struct Recent {
    ns: String,
    source: String,
    cid: ContentId,
    text: String,
}

struct Pending {
    w: SourceWrite,
    seq: u64,
    vectors: HashMap<ContentId, Vec<f32>>,
    ack: mpsc::SyncSender<Result<Outcome>>,
}

#[derive(Default)]
struct Queue {
    interactive: VecDeque<Pending>,
    bulk: VecDeque<Pending>,
    shutdown: bool,
}

impl Queue {
    fn len(&self) -> usize {
        self.interactive.len() + self.bulk.len()
    }
}

#[derive(Default)]
struct Counters {
    batches: AtomicU64,
    writes: AtomicU64,
    arena_sync_ns: AtomicU64,
    arena_syncs: AtomicU64,
    log_sync_ns: AtomicU64,
    compactions: AtomicU64,
}

struct Shared {
    embedder: Arc<dyn Embedder>,
    model_id: String,
    dim: usize,
    ns: HashMap<String, NsInfo>,
    // shortcut: one read connection behind a mutex; a reader pool when queries run concurrently (M3).
    read: Mutex<Connection>,
    gens: RwLock<HashMap<String, Arc<Generation>>>,
    queue: Mutex<Queue>,
    work: Condvar,
    space: Condvar,
    queue_cap: usize,
    queue_timeout: Duration,
    next_seq: AtomicU64,
    recent: Mutex<Vec<Recent>>,
    failed: Mutex<Option<String>>,
    counters: Counters,
    rotations: Mutex<HashMap<String, u64>>,
}

pub const GROUP_COMMIT_CAP: usize = 32;

impl Shared {
    fn push(&self, p: Pending) -> Result<()> {
        let deadline = Instant::now() + self.queue_timeout;
        let mut q = self.queue.lock().unwrap();
        loop {
            if q.shutdown {
                return Err(Error::Failed("store is closing".into()));
            }
            if q.len() < self.queue_cap {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(Error::QueueFull);
            }
            q = self.space.wait_timeout(q, deadline - now).unwrap().0;
        }
        match p.w.priority {
            Priority::Interactive => q.interactive.push_back(p),
            Priority::Bulk => q.bulk.push_back(p),
        }
        self.work.notify_one();
        Ok(())
    }

    /// Whatever queued (interactive first), up to the cap; no timer. `wait` bounds the idle wait so the
    /// writer can make the 1 s tantivy commit. Returns `true` once closed and drained.
    fn pop_batch(&self, wait: Option<Duration>) -> (Vec<Pending>, bool) {
        let deadline = wait.map(|w| Instant::now() + w);
        let mut q = self.queue.lock().unwrap();
        while q.len() == 0 && !q.shutdown {
            match deadline {
                None => q = self.work.wait(q).unwrap(),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return (vec![], false);
                    }
                    q = self.work.wait_timeout(q, d - now).unwrap().0;
                }
            }
        }
        let mut out = Vec::new();
        while out.len() < GROUP_COMMIT_CAP {
            match q.interactive.pop_front().or_else(|| q.bulk.pop_front()) {
                Some(p) => out.push(p),
                None => break,
            }
        }
        self.space.notify_all();
        let done = q.shutdown && q.len() == 0;
        (out, done)
    }

    fn check_embeddings(&self, vs: &[Vec<f32>], n: usize) -> Result<()> {
        if vs.len() != n
            || vs
                .iter()
                .any(|v| v.len() != self.dim || v.iter().any(|x| !x.is_finite()))
        {
            return Err(Error::Invalid(format!(
                "embedder returned {} vectors for {n} texts, or a wrong dim / non-finite value",
                vs.len()
            )));
        }
        Ok(())
    }
}

pub struct Store {
    sh: Arc<Shared>,
    writer: Option<JoinHandle<()>>,
    _owner: File,
}

fn valid_ns(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_:".contains(c))
}

fn device_key(data_dir: &Path) -> Result<SigningKey> {
    let path = data_dir.join("device.key");
    match fs::read(&path) {
        Ok(b) => {
            let seed: [u8; 32] = b
                .try_into()
                .map_err(|_| Error::Invalid("device.key must be 32 bytes".into()))?;
            Ok(SigningKey::from_bytes(&seed))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let mut seed = [0u8; 32];
            getrandom::fill(&mut seed).map_err(|e| io::Error::other(e.to_string()))?;
            let tmp = data_dir.join("device.key.tmp");
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .mode(0o600)
                .open(&tmp)?;
            f.write_all(&seed)?;
            f.sync_all()?;
            fs::rename(&tmp, &path)?;
            File::open(data_dir)?.sync_all()?;
            Ok(SigningKey::from_bytes(&seed))
        }
        Err(e) => Err(e.into()),
    }
}

fn terms(s: &str) -> HashSet<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(str::to_lowercase)
        .collect()
}

impl Store {
    /// Takes the owner lock, recovers (replays the log past the catalog, truncates arenas, re-feeds
    /// tantivy) and starts the writer. A second open of the same data dir fails with `Error::Locked`.
    pub fn open(cfg: Config) -> Result<Store> {
        fs::create_dir_all(&cfg.data_dir)?;
        let owner = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(cfg.data_dir.join("owner.lock"))?;
        match owner.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => return Err(Error::Locked(cfg.data_dir.clone())),
            Err(TryLockError::Error(e)) => return Err(e.into()),
        }
        let key = device_key(&cfg.data_dir)?;
        let device = log::device_id(&key.verifying_key());
        let cat_path = cfg.data_dir.join("catalog.db");
        let fresh = !cat_path.exists();
        let conn = catalog::open(&cat_path)?;
        let model_id = cfg.embedder.model_id().to_string();
        let dim = cfg.embedder.dim();
        for (k, want) in [
            ("format_version", catalog::FORMAT_VERSION),
            ("model_id", model_id.as_str()),
        ] {
            match catalog::manifest_get(&conn, k)? {
                Some(have) if have != want => {
                    // shortcut: a model or format change needs a re-embed into fresh arenas; refuse until M2 adds it.
                    return Err(Error::Invalid(format!(
                        "catalog {k} is {have}, this build has {want}: delete the data dir's catalog.db and ns/ to rebuild"
                    )));
                }
                _ => catalog::manifest_set(&conn, k, want)?,
            }
        }

        let mut ns = HashMap::new();
        let mut logs = HashMap::new();
        for spec in &cfg.namespaces {
            if !valid_ns(&spec.id) {
                return Err(Error::Invalid(format!("namespace id {:?}", spec.id)));
            }
            let log_dir = match &spec.vault {
                Some(v) => v.join(".alaya").join("events").join(&device),
                None => cfg.data_dir.join("events").join(&spec.id),
            };
            let log_key = log_dir.to_string_lossy().into_owned();
            conn.execute(
                "INSERT OR REPLACE INTO namespaces(id, vault, log) VALUES (?1, ?2, ?3)",
                params![
                    spec.id,
                    spec.vault
                        .as_ref()
                        .map(|v| v.to_string_lossy().into_owned()),
                    log_key
                ],
            )?;
            if !logs.contains_key(&log_key) {
                logs.insert(
                    log_key.clone(),
                    log::Log::open(&log_dir, key.clone(), cfg.segment_bytes)?,
                );
            }
            let dir = cfg.data_dir.join("ns").join(&spec.id);
            let bm25_dir = dir.join("bm25");
            if fresh && bm25_dir.exists() {
                fs::remove_dir_all(&bm25_dir)?; // derived: rebuilt from the replayed catalog
            }
            fs::create_dir_all(&bm25_dir)?;
            let bm25 = Bm25::open(&bm25_dir)?;
            if bm25.reader.searcher().num_docs() == 0 {
                // A lost or wiped tantivy dir: re-feed every source from the catalog.
                conn.execute("INSERT OR IGNORE INTO dirty(ns, source) SELECT ns, source FROM sources WHERE ns = ?1 AND deleted = 0", [&spec.id])?;
            }
            ns.insert(spec.id.clone(), NsInfo { log_key, dir, bm25 });
        }

        let mh = arena::model_hash(&model_id);
        let (mut gens, mut arenas, mut salvage) = (HashMap::new(), HashMap::new(), HashMap::new());
        for (id, info) in &ns {
            let (complete, files) = arena::scan(&info.dir)?;
            let row = catalog::arena_get(&conn, id)?
                .filter(|a| complete.contains(&a.generation) || a.len == 0);
            // Without a usable manifest row (deleted catalog, or one that lost a compaction's commit), the
            // newest complete generation: compaction renames only finished files.
            let generation =
                row.map_or_else(|| complete.last().copied().unwrap_or(0), |a| a.generation);
            for (g, path) in files {
                if g != Some(generation) {
                    fs::remove_file(path)?; // orphan: an older generation or a crash mid-compaction
                }
            }
            let g = Generation::open(&info.dir, generation, dim)?;
            let disk = g.rows_on_disk()?;
            // Trusted: the manifest names these files and they hold every row it committed. Rows past its
            // length were synced before a log commit the catalog never saw. Otherwise nothing in the
            // catalog's slot map is trusted: drop it and treat every verified row as salvage.
            let trusted = row.filter(|a| disk >= a.len);
            if trusted.is_none() {
                conn.execute("DELETE FROM vectors WHERE ns = ?1", [id])?;
            }
            let from = trusted.map_or(0, |a| a.len);
            let (end, rows) = g.verify(from, disk, mh)?;
            for (slot, cid) in rows {
                salvage.entry((id.clone(), cid)).or_insert(slot);
            }
            g.truncate(end)?;
            // Salvaged rows count as dead until replay or repair adopts them.
            let st = catalog::ArenaState {
                generation,
                len: end,
                dead: trusted.map_or(0, |a| a.dead) + (end - from),
            };
            g.len.store(st.len, Ordering::SeqCst);
            gens.insert(id.clone(), Arc::new(g));
            arenas.insert(id.clone(), st);
        }

        let sh = Arc::new(Shared {
            embedder: cfg.embedder.clone(),
            model_id,
            dim,
            ns,
            read: Mutex::new(catalog::open(&cat_path)?),
            gens: RwLock::new(gens),
            queue: Mutex::new(Queue::default()),
            work: Condvar::new(),
            space: Condvar::new(),
            queue_cap: cfg.queue_cap.max(1),
            queue_timeout: cfg.queue_timeout,
            next_seq: AtomicU64::new(0),
            recent: Mutex::new(Vec::new()),
            failed: Mutex::new(None),
            counters: Counters::default(),
            rotations: Mutex::new(HashMap::new()),
        });
        let data_dev = fs::metadata(&cfg.data_dir)?.dev();
        let split = logs
            .values()
            .map(|l| fs::metadata(l.dir()).map(|m| m.dev() != data_dev))
            .collect::<io::Result<Vec<_>>>()?
            .contains(&true);
        let mut w = writer::Writer::new(sh.clone(), conn, logs, arenas, &cfg, split)?;
        w.recover(&mut salvage)?;
        let max_seq: u64 =
            w.conn()
                .query_row("SELECT COALESCE(MAX(seq), 0) FROM sources", [], |r| {
                    r.get(0)
                })?;
        sh.next_seq.store(max_seq + 1, Ordering::SeqCst);
        let writer = std::thread::Builder::new()
            .name("alaya-writer".into())
            .spawn(move || w.run())?;
        Ok(Store {
            sh,
            writer: Some(writer),
            _owner: owner,
        })
    }

    fn check_failed(&self) -> Result<()> {
        match &*self.sh.failed.lock().unwrap() {
            Some(m) => Err(Error::Failed(m.clone())),
            None => Ok(()),
        }
    }

    fn ns(&self, ns: &str) -> Result<&NsInfo> {
        self.sh
            .ns
            .get(ns)
            .ok_or_else(|| Error::Invalid(format!("unknown namespace {ns:?}")))
    }

    /// Accepts a write: assigns the source's sequence number, embeds the chunks the namespace's arena
    /// lacks (here, off the writer), queues it and blocks until it is committed and published.
    pub fn write(&self, w: SourceWrite) -> Result<Outcome> {
        self.check_failed()?;
        self.ns(&w.ns)?;
        let seq = self.sh.next_seq.fetch_add(1, Ordering::SeqCst);
        let mut vectors = HashMap::new();
        if let Some(chunks) = &w.chunks {
            let mut missing: Vec<(ContentId, &str)> = Vec::new();
            {
                let conn = self.sh.read.lock().unwrap();
                for c in chunks {
                    let cid = content_id(&c.text);
                    if !missing.iter().any(|(m, _)| *m == cid)
                        && !catalog::has_vector(&conn, &w.ns, &cid, &self.sh.model_id)?
                    {
                        missing.push((cid, &c.text));
                    }
                }
            }
            if !missing.is_empty() {
                let texts: Vec<&str> = missing.iter().map(|(_, t)| *t).collect();
                let vs = self.sh.embedder.embed(&texts);
                self.sh.check_embeddings(&vs, texts.len())?;
                vectors.extend(missing.iter().map(|(c, _)| *c).zip(vs));
            }
        }
        let (ack, rx) = mpsc::sync_channel(1);
        self.sh.push(Pending {
            w,
            seq,
            vectors,
            ack,
        })?;
        rx.recv()
            .map_err(|_| Error::Failed("writer stopped".into()))?
    }

    /// Keyword search: tantivy plus the recent buffer of chunks not yet in a tantivy commit. Every hit is
    /// checked against the catalog's current chunks, so text of an edited or deleted source never returns.
    // shortcut: recent-buffer hits rank first by matched-term count; BM25 parity and fusion are M2 (#407).
    pub fn keyword_search(&self, ns: &str, query: &str, k: usize) -> Result<Vec<Hit>> {
        let info = self.ns(ns)?;
        let b = &info.bm25;
        let q = terms(query);
        let (mut cands, searcher) = {
            let recent = self.sh.recent.lock().unwrap(); // held across the searcher grab: see Writer::commit_bm25
            let mut c: Vec<(f32, String, ContentId)> = recent
                .iter()
                .filter(|r| r.ns == ns)
                .map(|r| {
                    (
                        terms(&r.text).intersection(&q).count() as f32,
                        r.source.clone(),
                        r.cid,
                    )
                })
                .filter(|(s, ..)| *s > 0.0)
                .collect();
            c.sort_by(|a, b| b.0.total_cmp(&a.0));
            (c, b.reader.searcher())
        };
        let (parsed, _) = QueryParser::for_index(&b.index, vec![b.text]).parse_query_lenient(query);
        for (score, addr) in
            searcher.search(&parsed, &TopDocs::with_limit(k.max(1) * 2).order_by_score())?
        {
            let doc: TantivyDocument = searcher.doc(addr)?;
            let source = doc
                .get_first(b.source)
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string();
            let cid = doc
                .get_first(b.cid)
                .and_then(|v| v.as_str())
                .and_then(unhex);
            if let Some(cid) = cid {
                cands.push((score, source, cid));
            }
        }
        let conn = self.sh.read.lock().unwrap();
        let mut stmt = conn.prepare_cached(
            "SELECT text FROM chunks WHERE ns = ?1 AND source = ?2 AND content_id = ?3 LIMIT 1",
        )?;
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (score, source, cid) in cands {
            if out.len() >= k || !seen.insert((source.clone(), cid)) {
                continue;
            }
            if let Some(text) = stmt
                .query_row(params![ns, source, cid], |r| r.get::<_, String>(0))
                .optional()?
            {
                out.push(Hit {
                    source,
                    content_id: cid,
                    text,
                    score,
                });
            }
        }
        Ok(out)
    }

    pub fn snapshot(&self, ns: &str) -> Result<Snapshot> {
        self.ns(ns)?;
        let g = self.sh.gens.read().unwrap()[ns].clone();
        let len = g.len.load(Ordering::SeqCst);
        Ok(Snapshot {
            generation: g,
            len,
            ns: ns.into(),
        })
    }

    pub fn vector_search(&self, ns: &str, query: &[f32], k: usize) -> Result<Vec<Hit>> {
        self.vector_search_in(&self.snapshot(ns)?, query, k)
    }

    /// Exact f32 scan of one snapshot; hits map through the snapshot's own slot ids to the catalog's
    /// current chunks, so a snapshot of a replaced generation still reads correctly.
    // shortcut: reads the f32 arena per query; the resident binary -> int8 -> f32 scan is M2 (#407).
    pub fn vector_search_in(&self, snap: &Snapshot, query: &[f32], k: usize) -> Result<Vec<Hit>> {
        if query.len() != self.sh.dim {
            return Err(Error::Invalid(format!(
                "query has dim {}, store has {}",
                query.len(),
                self.sh.dim
            )));
        }
        let ids = snap.generation.read_ids(0, snap.len)?;
        let rows = snap.generation.read_f32(0, snap.len)?;
        let mut scored: Vec<(f32, usize)> = rows
            .chunks_exact(self.sh.dim)
            .enumerate()
            .map(|(i, r)| (r.iter().zip(query).map(|(a, b)| a * b).sum(), i))
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let conn = self.sh.read.lock().unwrap();
        let mut stmt = conn.prepare_cached("SELECT source, text FROM chunks WHERE ns = ?1 AND content_id = ?2 ORDER BY source, ord")?;
        let (mut out, mut seen) = (Vec::new(), HashSet::new());
        for (score, i) in scored {
            if out.len() >= k {
                break;
            }
            // Dead slots map to no current chunk; a re-added text's old dead slot duplicates its live one.
            if !seen.insert(ids[i]) {
                continue;
            }
            let rows = stmt.query_map(params![snap.ns, ids[i]], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?;
            for row in rows {
                let (source, text) = row?;
                out.push(Hit {
                    source,
                    content_id: ids[i],
                    text,
                    score,
                });
            }
        }
        out.truncate(k);
        Ok(out)
    }

    pub fn get_source(&self, ns: &str, source: &str) -> Result<Option<SourceRow>> {
        let conn = self.sh.read.lock().unwrap();
        let Some((seq, deleted, meta)) = conn
            .query_row(
                "SELECT seq, deleted, meta FROM sources WHERE ns = ?1 AND source = ?2",
                [ns, source],
                |r| {
                    Ok((
                        r.get::<_, u64>(0)?,
                        r.get::<_, bool>(1)?,
                        r.get::<_, String>(2)?,
                    ))
                },
            )
            .optional()?
        else {
            return Ok(None);
        };
        let chunks = conn
            .prepare_cached(
                "SELECT content_id, text FROM chunks WHERE ns = ?1 AND source = ?2 ORDER BY ord",
            )?
            .query_map([ns, source], |r| {
                Ok((r.get::<_, ContentId>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let edges = conn.query_row(
            "SELECT COUNT(*) FROM edges WHERE ns = ?1 AND source = ?2",
            [ns, source],
            |r| r.get::<_, usize>(0),
        )?;
        Ok(Some(SourceRow {
            seq,
            deleted,
            meta,
            chunks,
            edges,
        }))
    }

    /// Every source id in a namespace (including deleted ones).
    pub fn sources(&self, ns: &str) -> Result<Vec<String>> {
        let conn = self.sh.read.lock().unwrap();
        let mut stmt =
            conn.prepare_cached("SELECT source FROM sources WHERE ns = ?1 ORDER BY source")?;
        let out = stmt
            .query_map([ns], |r| r.get(0))?
            .collect::<rusqlite::Result<Vec<String>>>()?;
        Ok(out)
    }

    /// The stored vector for a chunk text in a namespace, from the current generation.
    pub fn chunk_vector(&self, ns: &str, cid: &ContentId) -> Result<Option<Vec<f32>>> {
        // A compaction commits new slots just before it swaps the generation: check the slot's id in the
        // snapshot and retry across that window.
        for _ in 0..1000 {
            let snap = self.snapshot(ns)?;
            let slot: Option<u64> = self
                .sh
                .read
                .lock()
                .unwrap()
                .query_row(
                    "SELECT slot FROM vectors WHERE ns = ?1 AND content_id = ?2 AND model_id = ?3",
                    params![ns, cid, self.sh.model_id],
                    |r| r.get(0),
                )
                .optional()?;
            let Some(s) = slot else { return Ok(None) };
            if s < snap.len && snap.generation.read_ids(s, s + 1)?[0] == *cid {
                return Ok(Some(snap.generation.read_f32(s, s + 1)?));
            }
            std::thread::yield_now();
        }
        Ok(None)
    }

    /// Committed tantivy documents of a source (not counting the recent buffer).
    pub fn keyword_doc_count(&self, ns: &str, source: &str) -> Result<usize> {
        let b = &self.ns(ns)?.bm25;
        let q = TermQuery::new(
            Term::from_field_text(b.source, source),
            IndexRecordOption::Basic,
        );
        Ok(b.reader.searcher().search(&q, &Count)?)
    }

    pub fn arena_stats(&self, ns: &str) -> Result<ArenaStats> {
        let a = catalog::arena_get(&self.sh.read.lock().unwrap(), ns)?.unwrap_or_default();
        Ok(ArenaStats {
            generation: a.generation,
            len: a.len,
            dead: a.dead,
        })
    }

    pub fn stats(&self) -> Stats {
        let c = &self.sh.counters;
        Stats {
            batches: c.batches.load(Ordering::Relaxed),
            writes: c.writes.load(Ordering::Relaxed),
            arena_sync_ns: c.arena_sync_ns.load(Ordering::Relaxed),
            arena_syncs: c.arena_syncs.load(Ordering::Relaxed),
            log_sync_ns: c.log_sync_ns.load(Ordering::Relaxed),
            log_rotations: self.sh.rotations.lock().unwrap().values().sum(),
            compactions: c.compactions.load(Ordering::Relaxed),
        }
    }

    /// Records a confirm-token signature as used; `false` if it was already used and has not expired.
    /// Used signatures persist across restarts until they expire (S&R "What is not a note").
    pub fn use_confirm_token(&self, sig: &str, expires_at_unix: i64) -> Result<bool> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs() as i64);
        let conn = self.sh.read.lock().unwrap();
        conn.execute("DELETE FROM confirm_tokens WHERE expires_at < ?1", [now])?;
        Ok(conn.execute(
            "INSERT OR IGNORE INTO confirm_tokens(sig, expires_at) VALUES (?1, ?2)",
            params![sig, expires_at_unix],
        )? == 1)
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        self.sh.queue.lock().unwrap().shutdown = true;
        self.sh.work.notify_all();
        self.sh.space.notify_all();
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

fn unhex(s: &str) -> Option<ContentId> {
    let mut out = [0u8; 32];
    if s.len() != 64 {
        return None;
    }
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}
