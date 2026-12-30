//! Fsync cost per batch (S&R open question 8). Ignored by default; run with
//! `ALAYA_BENCH_OUT=fsync.md cargo test --release -p alaya-store --test bench -- --ignored`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use alaya_store::*;

fn per_op_ms(n: u32, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    for _ in 0..n {
        f();
    }
    t.elapsed().as_secs_f64() * 1e3 / n as f64
}

#[test]
#[ignore]
fn fsync_cost() {
    let mut md =
        String::from("### Primitives (4 KiB append, then sync)\n\n| op | ms |\n|---|---|\n");
    let dir = tempfile::tempdir().unwrap();
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.path().join("a"))
        .unwrap();
    let buf = vec![7u8; 4096];
    let n = 200;
    let full = per_op_ms(n, || {
        f.write_all(&buf).unwrap();
        f.sync_all().unwrap();
    });
    let data = per_op_ms(n, || {
        f.write_all(&buf).unwrap();
        f.sync_data().unwrap();
    });
    let plain = per_op_ms(n, || {
        f.write_all(&buf).unwrap();
        // SAFETY: plain fsync(2) on an open fd, for comparison with std's F_FULLFSYNC.
        assert_eq!(unsafe { libc::fsync(f.as_raw_fd()) }, 0);
    });
    let mut k = 0;
    let rotate = per_op_ms(50, || {
        k += 1;
        let g = File::create(dir.path().join(format!("seg{k}"))).unwrap();
        g.sync_all().unwrap();
        File::open(dir.path()).unwrap().sync_all().unwrap();
    });
    md += &format!(
        "| `File::sync_all` | {full:.2} |\n| `File::sync_data` | {data:.2} |\n| `libc::fsync` (no F_FULLFSYNC) | {plain:.3} |\n"
    );
    md += &format!("| new segment: create + sync + dir sync | {rotate:.2} |\n\n");

    md += "### Store, 2,000 writes of 3 chunks (~0.7 KB event), stub embedder, one namespace\n\n";
    md += "| segment | clients | writes/s | writes/batch | arena sync ms/batch | log sync ms/batch | rotations |\n|---|---|---|---|---|---|---|\n";
    for seg in [64u64 << 10, 1 << 20, 4 << 20, 16 << 20] {
        for clients in [1usize, 8, 32] {
            let root = tempfile::tempdir().unwrap();
            let mut c = Config::new(
                root.path().join("data"),
                vec![NamespaceSpec::vault("notes", root.path().join("vault"))],
                Arc::new(StubEmbedder::new(768)),
            );
            c.segment_bytes = seg;
            c.tantivy_interval = Duration::from_secs(1);
            let s = Arc::new(Store::open(c).unwrap());
            let total = 2000 / clients * clients;
            let t = Instant::now();
            let hs: Vec<_> = (0..clients)
                .map(|cl| {
                    let s = s.clone();
                    std::thread::spawn(move || {
                        for i in 0..total / clients {
                            let texts: Vec<String> = (0..3)
                                .map(|j| {
                                    format!(
                                        "client {cl} note {i} chunk {j} {}",
                                        "lorem ipsum ".repeat(15)
                                    )
                                })
                                .collect();
                            let refs: Vec<&str> = texts.iter().map(String::as_str).collect();
                            s.write(SourceWrite::upsert("notes", &format!("c{cl}n{i}"), &refs))
                                .unwrap();
                        }
                    })
                })
                .collect();
            hs.into_iter().for_each(|h| h.join().unwrap());
            let secs = t.elapsed().as_secs_f64();
            let st = s.stats();
            let b = st.batches as f64;
            md += &format!(
                "| {} KiB | {clients} | {:.0} | {:.1} | {:.2} | {:.2} | {} |\n",
                seg >> 10,
                total as f64 / secs,
                st.writes as f64 / b,
                st.arena_sync_ns as f64 / 1e6 / st.arena_syncs.max(1) as f64,
                st.log_sync_ns as f64 / 1e6 / b,
                st.log_rotations
            );
        }
    }
    let out = std::env::var("ALAYA_BENCH_OUT").unwrap_or_else(|_| "fsync-bench.md".into());
    std::fs::write(out, md).unwrap();
}
