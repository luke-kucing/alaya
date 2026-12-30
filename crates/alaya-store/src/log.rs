//! Per-device, append-only, segmented, ed25519-signed event log: the source of truth (S&R "Write path"
//! step 3). Appending a batch and syncing it is the commit point. Record: `u32 LE len | payload | sig[64]`,
//! the signature covers the payload bytes exactly as stored.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ChunkData {
    pub text: String,
    pub span: (u32, u32),
    pub meta: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EdgeData {
    pub dst: String,
    pub kind: String,
}

/// What a source write says. `chunks: None` deletes the source.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Body {
    pub source: String,
    pub source_seq: u64,
    pub source_date: Option<String>,
    pub meta: String,
    pub chunks: Option<Vec<ChunkData>>,
    pub edges: Vec<EdgeData>,
}

/// p2p constraint 1: author key, namespace, hybrid logical clock, content hash, signature (in the frame).
/// The principal and agent are attribution: agents need no keys of their own.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Event {
    pub v: u32,
    pub device: String,
    pub author: String,
    pub seq: u64,
    pub ns: String,
    pub hlc: u64,
    pub principal: String,
    pub agent: String,
    pub content_hash: String,
    pub body: Body,
}

impl Event {
    pub fn new(ns: &str, hlc: u64, principal: &str, agent: &str, body: Body) -> Event {
        let content_hash = blake3::hash(&serde_json::to_vec(&body).expect("body serializes"))
            .to_hex()
            .to_string();
        Event {
            v: 1,
            device: String::new(),
            author: String::new(),
            seq: 0,
            ns: ns.into(),
            hlc,
            principal: principal.into(),
            agent: agent.into(),
            content_hash,
            body,
        }
    }
}

pub fn device_id(key: &VerifyingKey) -> String {
    blake3::hash(key.as_bytes()).to_hex()[..16].to_string()
}

fn seg_name(first_seq: u64) -> String {
    format!("{first_seq:020}.log")
}

fn segments(dir: &Path) -> io::Result<Vec<(u64, PathBuf)>> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        let first = p
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".log"))
            .and_then(|s| s.parse().ok());
        if let Some(first) = first {
            out.push((first, p));
        }
    }
    out.sort();
    Ok(out)
}

/// Reads valid records from one segment. Returns the events and the byte length of the valid prefix.
/// An incomplete last frame, or zeroed bytes to the end (power loss), is a torn tail and ends the
/// prefix. A complete frame that fails its signature is corruption or a foreign key: an error, so the
/// caller never truncates data it cannot verify.
fn read_segment(path: &Path, vk: &VerifyingKey) -> io::Result<(Vec<Event>, u64)> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    let (mut pos, mut out) = (0usize, Vec::new());
    let corrupt = |what: &str| io::Error::other(format!("event log {}: {what}", path.display()));
    while let Some(len) = data
        .get(pos..pos + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
    {
        let Some(payload) = data.get(pos + 4..pos + 4 + len) else {
            break;
        };
        let Some(sig) = data.get(pos + 4 + len..pos + 4 + len + 64) else {
            break;
        };
        if vk
            .verify(payload, &Signature::from_bytes(sig.try_into().unwrap()))
            .is_err()
        {
            if data[pos..].iter().all(|b| *b == 0) {
                break;
            }
            return Err(corrupt(
                "bad signature (corrupt segment or another device's key)",
            ));
        }
        out.push(serde_json::from_slice::<Event>(payload).map_err(|e| corrupt(&e.to_string()))?);
        pos += 4 + len + 64;
    }
    Ok((out, pos as u64))
}

pub struct Log {
    dir: PathBuf,
    key: SigningKey,
    device: String,
    author: String,
    file: File,
    seg_len: u64,
    next_seq: u64,
    segment_bytes: u64,
    pub rotations: AtomicU64,
}

impl Log {
    /// Opens (or creates) the log in `dir`, truncating a torn tail of the last segment.
    pub fn open(dir: &Path, key: SigningKey, segment_bytes: u64) -> io::Result<Log> {
        fs::create_dir_all(dir)?;
        let vk = key.verifying_key();
        let segs = segments(dir)?;
        let (path, seg_len, next_seq) = match segs.last() {
            Some((first, path)) => {
                let (evs, valid) = read_segment(path, &vk)?;
                (
                    path.clone(),
                    valid,
                    evs.last().map_or(*first, |e| e.seq + 1),
                )
            }
            None => (dir.join(seg_name(1)), 0, 1),
        };
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        if file.metadata()?.len() != seg_len {
            file.set_len(seg_len)?; // torn tail from a crash mid-append: never acknowledged
            file.sync_all()?;
        }
        File::open(dir)?.sync_all()?;
        let mut log = Log {
            dir: dir.into(),
            device: device_id(&vk),
            author: hex(vk.as_bytes()),
            key,
            file,
            seg_len,
            next_seq,
            segment_bytes,
            rotations: AtomicU64::new(0),
        };
        log.seek_end()?;
        Ok(log)
    }

    fn seek_end(&mut self) -> io::Result<()> {
        use std::io::Seek;
        self.file.seek(io::SeekFrom::End(0)).map(|_| ())
    }

    /// Appends the batch, fills each event's seq, device and author, and syncs (`F_FULLFSYNC` on macOS,
    /// which std's `sync_all` issues). Returns once the batch is durable: the commit point.
    pub fn commit(&mut self, events: &mut [Event]) -> io::Result<()> {
        let (mut buf, mut new_file) = (Vec::new(), false);
        for ev in events.iter_mut() {
            ev.seq = self.next_seq;
            ev.device.clone_from(&self.device);
            ev.author.clone_from(&self.author);
            let payload = serde_json::to_vec(ev).map_err(io::Error::other)?;
            let rec_len = (4 + payload.len() + 64) as u64;
            if self.seg_len + buf.len() as u64 > 0
                && self.seg_len + buf.len() as u64 + rec_len > self.segment_bytes
            {
                // The finished segment is durable before the next exists: only the last one can be torn.
                self.file.write_all(&buf)?;
                self.file.sync_all()?;
                buf.clear();
                self.file = OpenOptions::new()
                    .create_new(true)
                    .append(true)
                    .open(self.dir.join(seg_name(self.next_seq)))?;
                self.seg_len = 0;
                new_file = true;
                self.rotations.fetch_add(1, Ordering::Relaxed);
            }
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(&payload);
            buf.extend_from_slice(&self.key.sign(&payload).to_bytes());
            self.next_seq += 1;
        }
        self.file.write_all(&buf)?;
        self.seg_len += buf.len() as u64;
        self.file.sync_all()?;
        if new_file {
            File::open(&self.dir)?.sync_all()?;
        }
        Ok(())
    }

    /// Events with `seq > after`, in order. Fails on an invalid record anywhere but the tail of the
    /// last segment (`open` has already truncated that).
    pub fn read_after(&self, after: u64) -> io::Result<Vec<Event>> {
        let vk = self.key.verifying_key();
        let segs = segments(&self.dir)?;
        let mut out = Vec::new();
        for (i, (_, path)) in segs.iter().enumerate() {
            if segs
                .get(i + 1)
                .is_some_and(|(next_first, _)| *next_first <= after + 1)
            {
                continue;
            }
            let (evs, valid) = read_segment(path, &vk)?;
            if valid != fs::metadata(path)?.len() {
                return Err(io::Error::other(format!(
                    "corrupt event log segment {}",
                    path.display()
                )));
            }
            // shortcut: replay holds the whole unapplied log in memory; stream it once logs grow large.
            out.extend(evs.into_iter().filter(|e| e.seq > after));
        }
        Ok(out)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(n: u64) -> Body {
        Body {
            source: format!("s{n}"),
            source_seq: n,
            source_date: None,
            meta: "{}".into(),
            chunks: Some(vec![ChunkData {
                text: "x".repeat(100),
                span: (0, 100),
                meta: "{}".into(),
            }]),
            edges: vec![],
        }
    }

    #[test]
    fn append_rotate_reopen_truncates_torn_tail() {
        let dir = tempfile::tempdir().unwrap();
        let key = SigningKey::from_bytes(&[7; 32]);
        let mut log = Log::open(dir.path(), key.clone(), 1000).unwrap();
        for n in 0..10 {
            let mut evs: Vec<_> = (0..3)
                .map(|i| Event::new("ns", n * 3 + i, "p", "a", body(n * 3 + i)))
                .collect();
            log.commit(&mut evs).unwrap();
        }
        assert!(segments(dir.path()).unwrap().len() > 1, "rotated");
        assert_eq!(log.read_after(0).unwrap().len(), 30);
        assert_eq!(
            log.read_after(25)
                .unwrap()
                .iter()
                .map(|e| e.seq)
                .collect::<Vec<_>>(),
            vec![26, 27, 28, 29, 30]
        );
        drop(log);
        // torn tail: half a record
        let last = segments(dir.path()).unwrap().pop().unwrap().1;
        let mut f = OpenOptions::new().append(true).open(&last).unwrap();
        f.write_all(&[200, 0, 0, 0, 1, 2, 3]).unwrap();
        let mut log = Log::open(dir.path(), key.clone(), 1000).unwrap();
        assert_eq!(log.read_after(0).unwrap().len(), 30);
        let mut evs = vec![Event::new("ns", 99, "p", "a", body(99))];
        log.commit(&mut evs).unwrap();
        assert_eq!(evs[0].seq, 31);
        drop(log);
        // a different key does not verify, and opening with it must not truncate anything
        let last = segments(dir.path()).unwrap().pop().unwrap().1;
        let before = fs::metadata(&last).unwrap().len();
        assert!(Log::open(dir.path(), SigningKey::from_bytes(&[8; 32]), 1000).is_err());
        assert_eq!(fs::metadata(&last).unwrap().len(), before);
    }
}
