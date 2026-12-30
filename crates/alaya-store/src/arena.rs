//! Per-namespace append-only vector arenas (`vec.<gen>.f32|i8|b1`) plus an `ids` sidecar: one row per
//! slot of `content id | model hash | checksum`. The sidecar is what lets a deleted catalog be rebuilt
//! without re-embedding: it maps each slot back to its `(content id, model id)` and proves the row whole.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub type ContentId = [u8; 32];
pub type ModelHash = [u8; 8];
const IDS_ROW: usize = 48;
const EXTS: [&str; 4] = ["f32", "i8", "b1", "ids"];

pub fn model_hash(model_id: &str) -> ModelHash {
    blake3::hash(model_id.as_bytes()).as_bytes()[..8]
        .try_into()
        .unwrap()
}

fn file_path(dir: &Path, generation: u64, ext: &str) -> PathBuf {
    dir.join(format!("vec.{generation}.{ext}"))
}

/// One generation of a namespace's arena files. Readers hold it in an `Arc`; once compaction replaces
/// it, it is marked obsolete and its files are unlinked when the last reference drops.
pub struct Generation {
    pub generation: u64,
    dir: PathBuf,
    dim: usize,
    files: [File; 4],
    /// Rows published to readers (set after the catalog commit that references them).
    pub len: AtomicU64,
    obsolete: AtomicBool,
}

impl Generation {
    pub fn open(dir: &Path, generation: u64, dim: usize) -> io::Result<Generation> {
        fs::create_dir_all(dir)?;
        let open = |ext| {
            OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(file_path(dir, generation, ext))
        };
        let files = [
            open(EXTS[0])?,
            open(EXTS[1])?,
            open(EXTS[2])?,
            open(EXTS[3])?,
        ];
        Ok(Generation {
            generation,
            dir: dir.into(),
            dim,
            files,
            len: AtomicU64::new(0),
            obsolete: AtomicBool::new(false),
        })
    }

    fn row_sizes(&self) -> [u64; 4] {
        [
            self.dim as u64 * 4,
            self.dim as u64,
            self.dim.div_ceil(8) as u64,
            IDS_ROW as u64,
        ]
    }

    /// Whole rows present in all four files.
    pub fn rows_on_disk(&self) -> io::Result<u64> {
        let mut n = u64::MAX;
        for (f, sz) in self.files.iter().zip(self.row_sizes()) {
            n = n.min(f.metadata()?.len() / sz);
        }
        Ok(n)
    }

    pub fn append(
        &self,
        start: u64,
        rows: &[(ContentId, Vec<f32>)],
        model: ModelHash,
    ) -> io::Result<()> {
        let mut bufs: [Vec<u8>; 4] = Default::default();
        for (cid, v) in rows {
            assert_eq!(
                v.len(),
                self.dim,
                "embedder returned a vector of the wrong dim"
            );
            for (buf, part) in bufs.iter_mut().zip(encode(v, cid, model)) {
                buf.extend_from_slice(&part);
            }
        }
        for ((f, sz), buf) in self.files.iter().zip(self.row_sizes()).zip(&bufs) {
            f.write_all_at(buf, start * sz)?;
        }
        Ok(())
    }

    /// `fdatasync`; on macOS std issues `F_FULLFSYNC`, which also flushes the drive's whole write cache.
    pub fn sync(&self) -> io::Result<()> {
        self.files.iter().try_for_each(File::sync_data)
    }

    /// Hands the rows to the drive without the cache flush: on macOS plain `fsync`, elsewhere
    /// `fdatasync`. The write path follows it with the event log's `F_FULLFSYNC`, which flushes the drive
    /// cache, so the rows are durable before the catalog commit that references them, at one full flush
    /// per batch instead of five (measured in the PR: ~3 ms each).
    pub fn push(&self) -> io::Result<()> {
        #[cfg(target_vendor = "apple")]
        for f in &self.files {
            use std::os::fd::AsRawFd;
            // SAFETY: fsync(2) on a file descriptor this struct owns and keeps open; std has no plain fsync on macOS.
            if unsafe { libc::fsync(f.as_raw_fd()) } != 0 {
                return Err(io::Error::last_os_error());
            }
        }
        #[cfg(not(target_vendor = "apple"))]
        self.sync()?;
        Ok(())
    }

    pub fn truncate(&self, rows: u64) -> io::Result<()> {
        for (f, sz) in self.files.iter().zip(self.row_sizes()) {
            f.set_len(rows * sz)?;
        }
        self.sync()
    }

    fn read(&self, which: usize, from: u64, to: u64) -> io::Result<Vec<u8>> {
        let sz = self.row_sizes()[which];
        let mut buf = vec![0u8; ((to - from) * sz) as usize];
        self.files[which].read_exact_at(&mut buf, from * sz)?;
        Ok(buf)
    }

    /// f32 rows `[from, to)`, flattened.
    pub fn read_f32(&self, from: u64, to: u64) -> io::Result<Vec<f32>> {
        Ok(self
            .read(0, from, to)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Content id of each slot in `[from, to)`.
    pub fn read_ids(&self, from: u64, to: u64) -> io::Result<Vec<ContentId>> {
        Ok(self
            .read(3, from, to)?
            .as_chunks::<IDS_ROW>()
            .0
            .iter()
            .map(|r| r[..32].try_into().unwrap())
            .collect())
    }

    /// Checks rows `[from, to)` against their checksums and stops at the first bad one. Returns the end
    /// of the verified prefix and the `(slot, content id)` of verified rows embedded by `model`.
    pub fn verify(
        &self,
        from: u64,
        to: u64,
        model: ModelHash,
    ) -> io::Result<(u64, Vec<(u64, ContentId)>)> {
        let sz = self.row_sizes().map(|s| s as usize);
        let mut out = Vec::new();
        let mut start = from;
        while start < to {
            let end = to.min(start + 4096);
            let parts = [
                self.read(0, start, end)?,
                self.read(1, start, end)?,
                self.read(2, start, end)?,
                self.read(3, start, end)?,
            ];
            for i in 0..(end - start) as usize {
                let row = |k: usize| &parts[k][i * sz[k]..(i + 1) * sz[k]];
                let ids = row(3);
                if checksum(row(0), row(1), row(2)) != ids[40..48] {
                    return Ok((start + i as u64, out));
                }
                if ids[32..40] == model {
                    out.push((start + i as u64, ids[..32].try_into().unwrap()));
                }
            }
            start = end;
        }
        Ok((to.max(from), out))
    }

    pub fn mark_obsolete(&self) {
        self.obsolete.store(true, Ordering::SeqCst);
    }
}

impl Drop for Generation {
    fn drop(&mut self) {
        if self.obsolete.load(Ordering::SeqCst) {
            for ext in EXTS {
                let _ = fs::remove_file(file_path(&self.dir, self.generation, ext));
            }
        }
    }
}

fn checksum(f: &[u8], i: &[u8], b: &[u8]) -> [u8; 8] {
    let mut h = blake3::Hasher::new();
    h.update(f).update(i).update(b);
    h.finalize().as_bytes()[..8].try_into().unwrap()
}

fn encode(v: &[f32], cid: &ContentId, model: ModelHash) -> [Vec<u8>; 4] {
    let f: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let i: Vec<u8> = v
        .iter()
        .map(|x| (x * 127.0).round().clamp(-127.0, 127.0) as i8 as u8)
        .collect();
    let mut b = vec![0u8; v.len().div_ceil(8)];
    for (k, x) in v.iter().enumerate() {
        if *x > 0.0 {
            b[k / 8] |= 1 << (k % 8);
        }
    }
    let mut ids = Vec::with_capacity(IDS_ROW);
    ids.extend_from_slice(cid);
    ids.extend_from_slice(&model);
    ids.extend_from_slice(&checksum(&f, &i, &b));
    [f, i, b, ids]
}

/// Generations with complete files in `dir`, and every arena file path (including `.tmp` leftovers).
/// Arena files with their generation (`None` for `.tmp` leftovers).
type ArenaFiles = Vec<(Option<u64>, PathBuf)>;

pub fn scan(dir: &Path) -> io::Result<(Vec<u64>, ArenaFiles)> {
    let (mut gens, mut files) = (Vec::new(), Vec::new());
    if !dir.exists() {
        return Ok((gens, files));
    }
    for e in fs::read_dir(dir)? {
        let p = e?.path();
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_string();
        let Some(rest) = name.strip_prefix("vec.") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('.').collect();
        let generation = parts.first().and_then(|g| g.parse::<u64>().ok());
        if parts.len() == 2 && parts[1] == "ids" {
            gens.extend(generation);
        }
        files.push((if parts.len() == 2 { generation } else { None }, p));
    }
    gens.sort();
    Ok((gens, files))
}

/// Copies the rows at `slots` (in order) into generation `new_gen`: written under `.tmp` names, synced,
/// renamed, directory synced. A crash before the rename leaves only `.tmp` files, removed at open.
pub fn compact(old: &Generation, new_gen: u64, slots: &[u64]) -> io::Result<Generation> {
    let dir = &old.dir;
    for (k, ext) in EXTS.iter().enumerate() {
        let tmp = dir.join(format!("vec.{new_gen}.{ext}.tmp"));
        let mut buf = Vec::with_capacity(slots.len() * old.row_sizes()[k] as usize);
        for &s in slots {
            buf.extend_from_slice(&old.read(k, s, s + 1)?);
        }
        let f = File::create(&tmp)?;
        f.write_all_at(&buf, 0)?;
        f.sync_data()?;
    }
    for ext in EXTS {
        fs::rename(
            dir.join(format!("vec.{new_gen}.{ext}.tmp")),
            file_path(dir, new_gen, ext),
        )?;
    }
    File::open(dir)?.sync_all()?;
    Generation::open(dir, new_gen, old.dim)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn append_verify_compact_and_unlink_on_last_drop() {
        let dir = tempfile::tempdir().unwrap();
        let g = Generation::open(dir.path(), 0, 10).unwrap();
        let m = model_hash("m");
        let rows: Vec<_> = (0..4u8)
            .map(|i| ([i; 32], vec![i as f32 / 10.0; 10]))
            .collect();
        g.append(0, &rows, m).unwrap();
        g.sync().unwrap();
        assert_eq!(g.rows_on_disk().unwrap(), 4);
        let (end, ok) = g.verify(0, 4, m).unwrap();
        assert_eq!((end, ok.len()), (4, 4));
        assert_eq!(g.verify(0, 4, model_hash("other")).unwrap().1.len(), 0);
        // corrupt row 2's f32 bytes: verified prefix stops there
        g.files[0].write_all_at(&[9; 4], 2 * 40).unwrap();
        assert_eq!(g.verify(0, 4, m).unwrap().0, 2);
        let g2 = compact(&g, 1, &[1, 3]).unwrap();
        assert_eq!(g2.read_ids(0, 2).unwrap(), vec![[1; 32], [3; 32]]);
        assert_eq!(g2.read_f32(1, 2).unwrap(), vec![0.3; 10]);
        g.mark_obsolete();
        drop(g);
        let (gens, files) = scan(dir.path()).unwrap();
        assert_eq!((gens, files.len()), (vec![1], 4));
    }
}
