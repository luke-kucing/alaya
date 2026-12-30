use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use alaya_store::*;

const DIM: usize = 32;

fn cfg(root: &Path, emb: Arc<dyn Embedder>) -> Config {
    let mut c = Config::new(
        root.join("data"),
        vec![
            NamespaceSpec::vault("notes", root.join("vault")),
            NamespaceSpec::private("scratch"),
        ],
        emb,
    );
    c.tantivy_interval = Duration::from_secs(3600); // keep writes in the recent buffer unless 64 accrue
    c
}

fn stub() -> Arc<StubEmbedder> {
    Arc::new(StubEmbedder::new(DIM))
}

#[test]
fn read_your_writes_keyword_and_vector() {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    for ns in ["notes", "scratch"] {
        let out = s
            .write(SourceWrite::upsert(
                ns,
                "m1",
                &["the zebra crossed the river", "second chunk"],
            ))
            .unwrap();
        assert!(matches!(out, Outcome::Applied { .. }));
        // acked => findable at once: no tantivy commit yet (interval 1 h, 1 write < 64), so the recent buffer serves it
        assert_eq!(s.keyword_doc_count(ns, "m1").unwrap(), 0);
        let kw = s.keyword_search(ns, "zebra", 5).unwrap();
        assert_eq!(kw.len(), 1, "{ns}");
        assert_eq!(kw[0].text, "the zebra crossed the river");
        let q = StubEmbedder::vector(DIM, "the zebra crossed the river");
        let vh = s.vector_search(ns, &q, 1).unwrap();
        assert_eq!(vh[0].text, "the zebra crossed the river");
        assert!((vh[0].score - 1.0).abs() < 1e-5);
    }
    // an edit: the old text is gone from both paths before any tantivy commit
    s.write(SourceWrite::upsert(
        "notes",
        "m1",
        &["the okapi slept", "second chunk"],
    ))
    .unwrap();
    assert!(s.keyword_search("notes", "zebra", 5).unwrap().is_empty());
    assert_eq!(s.keyword_search("notes", "okapi", 5).unwrap().len(), 1);
    let old = s
        .vector_search(
            "notes",
            &StubEmbedder::vector(DIM, "the zebra crossed the river"),
            3,
        )
        .unwrap();
    assert!(old.iter().all(|h| h.text != "the zebra crossed the river"));
    // after a tantivy commit (64 writes), committed docs serve, and stale committed text is still filtered
    for i in 0..70 {
        s.write(SourceWrite::upsert(
            "notes",
            &format!("bulk{i}"),
            &[&format!("filler {i}")],
        ))
        .unwrap();
    }
    assert_eq!(s.keyword_doc_count("notes", "m1").unwrap(), 2);
    s.write(SourceWrite::delete("notes", "m1")).unwrap();
    assert!(
        s.keyword_search("notes", "okapi", 5).unwrap().is_empty(),
        "deleted source must not return"
    );
    assert!(s.get_source("notes", "m1").unwrap().unwrap().deleted);
}

#[test]
fn logs_live_in_the_vault_and_private_logs_in_the_data_dir() {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    s.write(SourceWrite::upsert("notes", "a", &["x"])).unwrap();
    s.write(SourceWrite::upsert("scratch", "b", &["y"]))
        .unwrap();
    let devs: Vec<_> = std::fs::read_dir(dir.path().join("vault/.alaya/events"))
        .unwrap()
        .collect();
    assert_eq!(devs.len(), 1, "one device dir in the vault");
    assert!(
        dir.path()
            .join("data/events/scratch")
            .read_dir()
            .unwrap()
            .next()
            .is_some()
    );
    // the private namespace's event never enters the vault
    let dev = devs[0].as_ref().unwrap().path();
    let vault_log: Vec<u8> = std::fs::read_dir(&dev)
        .unwrap()
        .flat_map(|e| std::fs::read(e.unwrap().path()).unwrap())
        .collect();
    let text = String::from_utf8_lossy(&vault_log);
    assert!(text.contains("\"ns\":\"notes\"") && !text.contains("\"ns\":\"scratch\""));
}

#[test]
fn edit_reembeds_only_changed_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let e = stub();
    let s = Store::open(cfg(dir.path(), e.clone())).unwrap();
    s.write(SourceWrite::upsert(
        "notes",
        "n",
        &["alpha", "beta", "gamma", "delta", "epsilon"],
    ))
    .unwrap();
    assert_eq!(e.texts_embedded(), 5);
    let before = s.arena_stats("notes").unwrap();
    s.write(SourceWrite::upsert(
        "notes",
        "n",
        &["alpha", "beta changed", "gamma", "delta", "epsilon"],
    ))
    .unwrap();
    assert_eq!(e.texts_embedded(), 6, "only the changed chunk is embedded");
    let after = s.arena_stats("notes").unwrap();
    assert_eq!(
        (after.len, after.dead),
        (before.len + 1, 1),
        "unchanged chunks keep their slots"
    );
    // identical text in two sources shares one slot, and it stays live while either references it
    s.write(SourceWrite::upsert("notes", "m", &["alpha"]))
        .unwrap();
    assert_eq!(e.texts_embedded(), 6);
    s.write(SourceWrite::delete("notes", "n")).unwrap();
    assert!(
        s.chunk_vector("notes", &content_id("alpha"))
            .unwrap()
            .is_some()
    );
    assert_eq!(
        s.vector_search("notes", &StubEmbedder::vector(DIM, "alpha"), 1)
            .unwrap()[0]
            .source,
        "m"
    );
}

#[test]
fn deleted_catalog_rebuilds_from_the_log_without_reembedding() {
    let dir = tempfile::tempdir().unwrap();
    let texts: Vec<Vec<String>> = (0..40)
        .map(|i| {
            (0..3)
                .map(|j| format!("source {i} chunk {j} word{}", i * 3 + j))
                .collect()
        })
        .collect();
    let mut seqs = vec![];
    {
        let s = Store::open(cfg(dir.path(), stub())).unwrap();
        for (i, t) in texts.iter().enumerate() {
            let refs: Vec<&str> = t.iter().map(String::as_str).collect();
            let ns = if i % 2 == 0 { "notes" } else { "scratch" };
            let mut w = SourceWrite::upsert(ns, &format!("s{i}"), &refs);
            w.edges = vec![Edge {
                dst: format!("s{}", i + 1),
                kind: "link".into(),
            }];
            s.write(w).unwrap();
        }
        // an edit and a delete, so the rebuild has dead slots and superseded rows to get right
        s.write(SourceWrite::upsert("notes", "s0", &["source 0 rewritten"]))
            .unwrap();
        s.write(SourceWrite::delete("scratch", "s1")).unwrap();
        for i in 0..40 {
            let ns = if i % 2 == 0 { "notes" } else { "scratch" };
            seqs.push(s.get_source(ns, &format!("s{i}")).unwrap().unwrap().seq);
        }
    }
    for f in ["catalog.db", "catalog.db-wal", "catalog.db-shm"] {
        let _ = std::fs::remove_file(dir.path().join("data").join(f));
    }
    let e = stub();
    let s = Store::open(cfg(dir.path(), e.clone())).unwrap();
    assert_eq!(e.texts_embedded(), 0, "every vector came from the arenas");
    for (i, t) in texts.iter().enumerate() {
        let ns = if i % 2 == 0 { "notes" } else { "scratch" };
        let row = s.get_source(ns, &format!("s{i}")).unwrap().unwrap();
        assert_eq!(row.seq, seqs[i]);
        let want: Vec<String> = match i {
            0 => vec!["source 0 rewritten".into()],
            1 => vec![],
            _ => t.clone(),
        };
        assert_eq!(
            row.chunks.iter().map(|c| c.1.clone()).collect::<Vec<_>>(),
            want
        );
        assert_eq!(row.edges, if i < 2 { 0 } else { 1 });
        for (cid, text) in &row.chunks {
            assert_eq!(
                s.chunk_vector(ns, cid).unwrap().unwrap(),
                StubEmbedder::vector(DIM, text)
            );
        }
        assert_eq!(
            s.keyword_doc_count(ns, &format!("s{i}")).unwrap(),
            want.len(),
            "tantivy re-fed"
        );
    }
    assert_eq!(
        s.keyword_search("notes", "word30", 5).unwrap()[0].source,
        "s10"
    );
    // a new write after the rebuild is not taken for stale
    assert!(matches!(
        s.write(SourceWrite::upsert("notes", "s2", &["after rebuild"]))
            .unwrap(),
        Outcome::Applied { .. }
    ));
    assert_eq!(e.texts_embedded(), 1);
}

/// Embeds text containing "SLOW" slowly, so an older write can still be embedding when a newer one lands.
struct SlowEmbedder(StubEmbedder);
impl Embedder for SlowEmbedder {
    fn model_id(&self) -> &str {
        self.0.model_id()
    }
    fn dim(&self) -> usize {
        self.0.dim()
    }
    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        if texts.iter().any(|t| t.contains("SLOW")) {
            std::thread::sleep(Duration::from_millis(400));
        }
        self.0.embed(texts)
    }
}

#[test]
fn an_older_write_never_lands_after_a_newer_one() {
    let dir = tempfile::tempdir().unwrap();
    let s = Arc::new(
        Store::open(cfg(
            dir.path(),
            Arc::new(SlowEmbedder(StubEmbedder::new(DIM))),
        ))
        .unwrap(),
    );
    let s2 = s.clone();
    let old = std::thread::spawn(move || {
        s2.write(SourceWrite::upsert("notes", "x", &["v1 SLOW"]))
            .unwrap()
    });
    std::thread::sleep(Duration::from_millis(100)); // v1 has its sequence number and is embedding
    let new = s
        .write(SourceWrite::upsert("notes", "x", &["v2 fast"]))
        .unwrap();
    let old = old.join().unwrap();
    let (Outcome::Applied { seq: new_seq }, Outcome::Superseded { seq: old_seq }) = (new, old)
    else {
        panic!("expected v2 applied and v1 superseded, got {new:?} / {old:?}");
    };
    assert!(old_seq < new_seq);
    let row = s.get_source("notes", "x").unwrap().unwrap();
    assert_eq!(row.chunks[0].1, "v2 fast");
    assert!(s.keyword_search("notes", "v1", 5).unwrap().is_empty());
    // and the drop survives a reopen: the log never held v1
    drop(row);
    let s = Arc::try_unwrap(s).ok().unwrap();
    drop(s);
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    assert_eq!(
        s.get_source("notes", "x").unwrap().unwrap().chunks[0].1,
        "v2 fast"
    );
}

#[test]
fn compaction_at_25_percent_with_old_generation_readers_and_orphan_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    for i in 0..20 {
        s.write(SourceWrite::upsert(
            "notes",
            &format!("s{i}"),
            &[&format!("keep {i}")],
        ))
        .unwrap();
    }
    // 4 overwrites: 4 dead of 24 slots (17%), no compaction yet
    for i in 0..4 {
        s.write(SourceWrite::upsert(
            "notes",
            &format!("s{i}"),
            &[&format!("new {i}")],
        ))
        .unwrap();
    }
    let a = s.arena_stats("notes").unwrap();
    assert_eq!((a.generation, a.len, a.dead), (0, 24, 4));
    let snap = s.snapshot("notes").unwrap();
    let ns_dir = dir.path().join("data/ns/notes");
    // 3 more: 7 dead of 27 (26%) => compaction on the 7th
    for i in 4..7 {
        s.write(SourceWrite::upsert(
            "notes",
            &format!("s{i}"),
            &[&format!("new {i}")],
        ))
        .unwrap();
    }
    // compaction runs on the writer right after the ack; the next write is processed after it
    s.write(SourceWrite::upsert("scratch", "barrier", &["b"]))
        .unwrap();
    let a = s.arena_stats("notes").unwrap();
    assert_eq!((a.generation, a.len, a.dead), (1, 20, 0));
    assert_eq!(s.stats().compactions, 1);
    // the old generation's files stay while a reader holds them, and its slots still resolve correctly
    assert!(ns_dir.join("vec.0.f32").exists());
    let q = StubEmbedder::vector(DIM, "keep 10");
    let hit = &s.vector_search_in(&snap, &q, 1).unwrap()[0];
    assert_eq!((hit.source.as_str(), hit.text.as_str()), ("s10", "keep 10"));
    // text the snapshot holds but the catalog dropped is never returned
    let gone = s
        .vector_search_in(&snap, &StubEmbedder::vector(DIM, "keep 5"), 1)
        .unwrap();
    assert_ne!(gone[0].text, "keep 5");
    assert_eq!(s.vector_search("notes", &q, 1).unwrap()[0].text, "keep 10");
    drop(snap);
    assert!(
        !ns_dir.join("vec.0.f32").exists(),
        "unlinked when the last reader drops"
    );
    drop(s);
    // orphans: a stale generation and a half-written compaction
    std::fs::write(ns_dir.join("vec.0.f32"), b"stale").unwrap();
    std::fs::write(ns_dir.join("vec.2.ids.tmp"), b"partial").unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    assert!(!ns_dir.join("vec.0.f32").exists() && !ns_dir.join("vec.2.ids.tmp").exists());
    assert!(ns_dir.join("vec.1.f32").exists());
    for i in 0..20 {
        let t = if i < 7 {
            format!("new {i}")
        } else {
            format!("keep {i}")
        };
        assert_eq!(
            s.vector_search("notes", &StubEmbedder::vector(DIM, &t), 1)
                .unwrap()[0]
                .text,
            t
        );
    }
}

#[test]
fn a_second_open_fails_on_the_owner_lock() {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    assert!(matches!(
        Store::open(cfg(dir.path(), stub())),
        Err(Error::Locked(_))
    ));
    drop(s);
    Store::open(cfg(dir.path(), stub())).unwrap();
}

#[test]
fn used_confirm_tokens_survive_a_restart() {
    let dir = tempfile::tempdir().unwrap();
    let far = 4_000_000_000;
    {
        let s = Store::open(cfg(dir.path(), stub())).unwrap();
        assert!(s.use_confirm_token("sig-a", far).unwrap());
        assert!(!s.use_confirm_token("sig-a", far).unwrap());
    }
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    assert!(!s.use_confirm_token("sig-a", far).unwrap());
    assert!(s.use_confirm_token("sig-b", 1).unwrap());
    assert!(
        s.use_confirm_token("sig-b", far).unwrap(),
        "expired signatures are purged"
    );
}

#[test]
fn group_commit_batches_concurrent_writers() {
    let dir = tempfile::tempdir().unwrap();
    let s = Arc::new(Store::open(cfg(dir.path(), stub())).unwrap());
    let hs: Vec<_> = (0..16)
        .map(|t| {
            let s = s.clone();
            std::thread::spawn(move || {
                for i in 0..20 {
                    s.write(SourceWrite::upsert(
                        "notes",
                        &format!("t{t}-{i}"),
                        &[&format!("text {t} {i}")],
                    ))
                    .unwrap();
                }
            })
        })
        .collect();
    hs.into_iter().for_each(|h| h.join().unwrap());
    let st = s.stats();
    assert_eq!(st.writes, 320);
    assert!(
        st.batches < st.writes,
        "batches {} for {} writes",
        st.batches,
        st.writes
    );
}

#[test]
fn rebuild_after_many_edits_and_compactions_embeds_nothing() {
    let dir = tempfile::tempdir().unwrap();
    {
        let s = Store::open(cfg(dir.path(), stub())).unwrap();
        for v in 0..300 {
            s.write(SourceWrite::upsert(
                "notes",
                &format!("e{}", v % 3),
                &["shared header", &format!("version {v}")],
            ))
            .unwrap();
        }
        assert!(s.stats().compactions > 0);
    }
    for f in ["catalog.db", "catalog.db-wal", "catalog.db-shm"] {
        let _ = std::fs::remove_file(dir.path().join("data").join(f));
    }
    let e = stub();
    let s = Store::open(cfg(dir.path(), e.clone())).unwrap();
    assert_eq!(
        e.texts_embedded(),
        0,
        "superseded versions are not re-embedded"
    );
    for (k, v) in [(0, 297), (1, 298), (2, 299)] {
        let row = s.get_source("notes", &format!("e{k}")).unwrap().unwrap();
        assert_eq!(row.chunks[1].1, format!("version {v}"));
    }
}

#[test]
fn a_catalog_that_lost_a_compaction_commit_reuses_the_new_generation() {
    let dir = tempfile::tempdir().unwrap();
    {
        let s = Store::open(cfg(dir.path(), stub())).unwrap();
        for i in 0..8 {
            s.write(SourceWrite::upsert(
                "notes",
                &format!("s{i}"),
                &[&format!("first {i}")],
            ))
            .unwrap();
        }
        for i in 0..4 {
            s.write(SourceWrite::upsert(
                "notes",
                &format!("s{i}"),
                &[&format!("second {i}")],
            ))
            .unwrap();
        }
        s.write(SourceWrite::upsert("scratch", "barrier", &["b"]))
            .unwrap();
        assert_eq!(s.arena_stats("notes").unwrap().generation, 1);
    }
    // power loss after the old files were unlinked, losing the catalog's last commit
    let db = rusqlite::Connection::open(dir.path().join("data/catalog.db")).unwrap();
    db.execute(
        "UPDATE arenas SET generation = 0, len = 12, dead = 3 WHERE ns = 'notes'",
        [],
    )
    .unwrap();
    drop(db);
    let e = stub();
    let s = Store::open(cfg(dir.path(), e.clone())).unwrap();
    assert_eq!(e.texts_embedded(), 0);
    assert_eq!(s.arena_stats("notes").unwrap().generation, 1);
    for i in 0..8 {
        let t = if i < 4 {
            format!("second {i}")
        } else {
            format!("first {i}")
        };
        assert_eq!(
            s.vector_search("notes", &StubEmbedder::vector(DIM, &t), 1)
                .unwrap()[0]
                .text,
            t
        );
    }
}

#[test]
fn rejects_unknown_namespaces_and_bad_ids() {
    let dir = tempfile::tempdir().unwrap();
    let s = Store::open(cfg(dir.path(), stub())).unwrap();
    assert!(matches!(
        s.write(SourceWrite::upsert("nope", "a", &["x"])),
        Err(Error::Invalid(_))
    ));
    drop(s);
    let mut c = cfg(dir.path(), stub());
    c.namespaces.push(NamespaceSpec::private("../escape"));
    assert!(matches!(Store::open(c), Err(Error::Invalid(_))));
}
