//! `kill -9` crash test: a child process (this test binary, re-executed) writes from several threads and
//! prints each ack after `write` returns; the parent SIGKILLs it at a random point, reopens the store and
//! checks every source. Iterations: `ALAYA_CRASH_ITERS` (default 5; the PR's number used 300).

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use alaya_store::*;

const DIM: usize = 16;
const THREADS: usize = 4;
const PER_THREAD: usize = 6;

fn cfg(root: &Path) -> Config {
    let mut c = Config::new(
        root.join("data"),
        vec![
            NamespaceSpec::vault("notes", root.join("vault")),
            NamespaceSpec::private("scratch"),
        ],
        Arc::new(StubEmbedder::new(DIM)),
    );
    c.segment_bytes = 64 << 10; // rotate often, so kills also land around rotations
    c
}

fn sources() -> Vec<(&'static str, String)> {
    (0..THREADS)
        .flat_map(|t| {
            (0..PER_THREAD).map(move |i| {
                (
                    if i % 2 == 0 { "notes" } else { "scratch" },
                    format!("t{t}s{i}"),
                )
            })
        })
        .collect()
}

/// Version `v` of a source: a constant first chunk (its slot is reused across versions) and 1-3 versioned ones.
fn expected(src: &str, v: u64) -> Vec<String> {
    let mut out = vec![format!("{src} stable header")];
    out.extend((0..1 + v % 3).map(|j| format!("{src} version {v} part {j} body")));
    out
}

fn version(row: &SourceRow) -> u64 {
    row.meta
        .trim_start_matches("{\"v\":")
        .trim_end_matches('}')
        .parse()
        .unwrap()
}

#[test]
fn crash_child() {
    let Ok(root) = std::env::var("ALAYA_CRASH_CHILD") else {
        return;
    };
    let s = Arc::new(Store::open(cfg(Path::new(&root))).unwrap());
    let deadline = Instant::now() + Duration::from_secs(30);
    let hs: Vec<_> = (0..THREADS)
        .map(|t| {
            let s = s.clone();
            std::thread::spawn(move || {
                let mine: Vec<_> = sources()
                    .into_iter()
                    .filter(|(_, n)| n.starts_with(&format!("t{t}s")))
                    .collect();
                while Instant::now() < deadline {
                    for (ns, name) in &mine {
                        let v = s.get_source(ns, name).unwrap().map_or(0, |r| version(&r)) + 1;
                        let texts = expected(name, v);
                        let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                        let mut w = SourceWrite::upsert(ns, name, &refs);
                        w.meta = format!("{{\"v\":{v}}}");
                        w.edges = (0..2)
                            .map(|k| Edge {
                                dst: format!("{name}-e{v}-{k}"),
                                kind: "link".into(),
                            })
                            .collect();
                        if let Outcome::Applied { .. } = s.write(w).unwrap() {
                            let mut out = std::io::stdout().lock();
                            writeln!(out, "ACK {ns} {name} {v}").unwrap();
                            out.flush().unwrap();
                        }
                    }
                }
            })
        })
        .collect();
    hs.into_iter().for_each(|h| h.join().unwrap());
}

#[test]
fn kill_9_loses_no_acked_write_and_tears_no_note() {
    let iters: usize = std::env::var("ALAYA_CRASH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let root = tempfile::tempdir().unwrap();
    let mut rng = Instant::now().elapsed().as_nanos() as u64 | 1;
    let mut acked: HashMap<(String, String), u64> = HashMap::new();
    let (mut total_acks, mut torn, mut lost) = (0usize, Vec::new(), Vec::new());
    for it in 0..iters {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["crash_child", "--exact", "--nocapture", "--test-threads=1"])
            .env("ALAYA_CRASH_CHILD", root.path())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let out = child.stdout.take().unwrap();
        let (tx, rx) = mpsc::channel();
        let reader = std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(std::io::Result::ok) {
                if let Some(rest) = line.strip_prefix("ACK ") {
                    let _ = tx.send(rest.to_string());
                }
            }
        });
        let first = rx
            .recv_timeout(Duration::from_secs(30))
            .expect("child acked nothing");
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        std::thread::sleep(Duration::from_millis(rng % 300));
        child.kill().unwrap(); // SIGKILL
        child.wait().unwrap();
        reader.join().unwrap();
        for line in std::iter::once(first).chain(rx.try_iter()) {
            let p: Vec<&str> = line.split(' ').collect();
            let v: u64 = p[2].parse().unwrap();
            let e = acked.entry((p[0].into(), p[1].into())).or_default();
            *e = (*e).max(v);
            total_acks += 1;
        }

        let s = Store::open(cfg(root.path())).unwrap();
        for (ns, name) in sources() {
            let want = acked
                .get(&(ns.to_string(), name.clone()))
                .copied()
                .unwrap_or(0);
            let Some(row) = s.get_source(ns, &name).unwrap() else {
                if want > 0 {
                    lost.push(format!("iter {it}: {ns}/{name} acked v{want}, missing"));
                }
                continue;
            };
            let v = version(&row);
            if v < want {
                lost.push(format!("iter {it}: {ns}/{name} acked v{want}, found v{v}"));
            }
            let texts: Vec<String> = row.chunks.iter().map(|c| c.1.clone()).collect();
            let vectors_ok = row.chunks.iter().all(|(cid, t)| {
                s.chunk_vector(ns, cid).unwrap() == Some(StubEmbedder::vector(DIM, t))
            });
            let docs = s.keyword_doc_count(ns, &name).unwrap();
            if texts != expected(&name, v) || row.edges != 2 || !vectors_ok || docs != texts.len() {
                torn.push(format!("iter {it}: {ns}/{name} v{v}: {texts:?} edges {} vectors_ok {vectors_ok} docs {docs}", row.edges));
            }
        }
    }
    if let Ok(path) = std::env::var("ALAYA_CRASH_REPORT") {
        let line = format!(
            "kill -9 iterations {iters}, acked writes {total_acks}, torn {}, lost acked {}\n",
            torn.len(),
            lost.len()
        );
        std::fs::write(path, line).unwrap();
    }
    assert!(total_acks > 0);
    assert!(torn.is_empty(), "torn notes: {torn:#?}");
    assert!(lost.is_empty(), "lost acknowledged writes: {lost:#?}");
}
