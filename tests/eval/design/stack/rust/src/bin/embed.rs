//! Native embedder cold start, query latency and RSS for the port (#399): `ort` (ONNX Runtime) and model2vec-rs.
//!
//!     embed --onnx model.onnx --tok tokenizer.json [--threads N] [--cold] [--prefix "task: search result | query: "]
//!     embed --m2v <model dir> [--cold]
//!
//! `--cold` first copies the model files to a fresh directory with `F_NOCACHE` writes, so the load reads from the
//! SSD, not the page cache (the state after a reboot). Prints one JSON line. Queries: the first 100 LongMemEval
//! questions from `$ALAYA_DESIGN_WORK/stack/labels.jsonl`, one per call, after 3 warm-ups.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn rss_mb() -> f64 {
    let out = std::process::Command::new("ps").args(["-o", "rss=", "-p", &std::process::id().to_string()]).output().unwrap();
    String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().unwrap_or(0.0) / 1024.0
}

/// Copy `src` into `dir` without leaving its pages in the page cache.
fn nocache_copy(src: &Path, dir: &Path) -> PathBuf {
    use std::os::fd::AsRawFd;
    let dst = dir.join(src.file_name().unwrap());
    let mut r = std::fs::File::open(src).unwrap();
    unsafe { libc::fcntl(r.as_raw_fd(), libc::F_NOCACHE, 1) };
    let mut w = std::fs::File::create(&dst).unwrap();
    unsafe { libc::fcntl(w.as_raw_fd(), libc::F_NOCACHE, 1) };
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = r.read(&mut buf).unwrap();
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n]).unwrap();
    }
    w.sync_all().unwrap();
    dst
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    if let Some(src) = get("--nocache-copy") {
        // for other runtimes (llama-server): `embed --nocache-copy <file> <dir>` prints the copy's path
        let dir = PathBuf::from(&args[args.len() - 1]);
        std::fs::create_dir_all(&dir).unwrap();
        println!("{}", nocache_copy(Path::new(&src), &dir).display());
        return;
    }
    let cold = args.iter().any(|a| a == "--cold");
    let work = std::env::var("ALAYA_DESIGN_WORK").unwrap_or("/tmp/alaya-design".into());
    let qs: Vec<String> = std::fs::read_to_string(format!("{work}/stack/labels.jsonl")).unwrap().lines().take(103)
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["q"].as_str().unwrap().to_owned()).collect();
    let prefix = get("--prefix").unwrap_or_default();
    let tmp = PathBuf::from(format!("{work}/cold-{}", std::process::id()));

    let (load_ms, mut embed): (f64, Box<dyn FnMut(&str) -> Vec<f32>>) = if let Some(dir) = get("--m2v") {
        let mut dir = PathBuf::from(dir);
        if cold {
            std::fs::create_dir_all(&tmp).unwrap();
            for f in ["model.safetensors", "tokenizer.json", "config.json"] {
                nocache_copy(&dir.join(f), &tmp);
            }
            dir = tmp.clone();
        }
        let t = Instant::now();
        let m = model2vec_rs::model::StaticModel::from_pretrained(&dir, None, Some(true), None).unwrap();
        (t.elapsed().as_secs_f64() * 1e3, Box::new(move |q: &str| m.encode_single(q)))
    } else {
        let mut onnx = PathBuf::from(get("--onnx").expect("--onnx or --m2v"));
        let mut tokp = PathBuf::from(get("--tok").expect("--tok"));
        if cold {
            std::fs::create_dir_all(&tmp).unwrap();
            let data = PathBuf::from(format!("{}_data", onnx.display()));
            if data.exists() {
                nocache_copy(&data, &tmp);
            }
            onnx = nocache_copy(&onnx, &tmp);
            tokp = nocache_copy(&tokp, &tmp);
        }
        let t = Instant::now();
        let mut tok = tokenizers::Tokenizer::from_file(&tokp).unwrap();
        tok.with_truncation(Some(tokenizers::TruncationParams { max_length: 2048, ..Default::default() })).unwrap();
        let env = ort::init().build().unwrap();
        // ort's default policy on macOS registers CoreML, which gives NaN for embeddinggemma; pin CPU unless asked
        let policy = if get("--ep").as_deref() == Some("auto") {
            ort::session::builder::AutoDevicePolicy::MaxEfficiency
        } else {
            ort::session::builder::AutoDevicePolicy::PreferCPU
        };
        let mut b = ort::session::Session::builder(&env).unwrap().with_auto_device(policy).unwrap();
        // `--save-opt p`: write the optimized graph once; `--no-opt`: load a pre-optimized graph without re-optimizing
        if let Some(p) = get("--save-opt") {
            b = b.with_optimized_model_path(p).unwrap();
        }
        if args.iter().any(|a| a == "--no-opt") {
            b = b.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Disable).unwrap();
        }
        if let Some(n) = get("--threads") {
            b = b.with_intra_threads(n.parse().unwrap()).unwrap();
        }
        let mut s = b.commit_from_file(&onnx).unwrap();
        let names: Vec<String> = s.inputs().iter().map(|i| i.name().to_owned()).collect();
        let load = t.elapsed().as_secs_f64() * 1e3;
        (load, Box::new(move |q: &str| {
            let enc = tok.encode(q, true).unwrap();
            let n = enc.get_ids().len();
            let ids: Vec<i64> = enc.get_ids().iter().map(|&x| x as i64).collect();
            let mask: Vec<i64> = enc.get_attention_mask().iter().map(|&x| x as i64).collect();
            let mut feed: Vec<(String, ort::value::DynValue)> = vec![
                ("input_ids".into(), ort::value::Tensor::from_array(([1usize, n], ids)).unwrap().into_dyn()),
                ("attention_mask".into(), ort::value::Tensor::from_array(([1usize, n], mask)).unwrap().into_dyn()),
            ];
            for name in &names {
                if name == "token_type_ids" {
                    feed.push((name.clone(), ort::value::Tensor::from_array(([1usize, n], vec![0i64; n])).unwrap().into_dyn()));
                } else if name.ends_with("_features") {
                    feed.push((name.clone(), ort::value::Tensor::from_array(([0usize, 512], Vec::<f32>::new())).unwrap().into_dyn()));
                }
            }
            let out = s.run(feed).unwrap();
            out["sentence_embedding"].try_extract_tensor::<f32>().unwrap().1.to_vec()
        }))
    };
    let rss_load = rss_mb();
    let t = Instant::now();
    let v = embed(&format!("{prefix}{}", qs[0]));
    let first_ms = t.elapsed().as_secs_f64() * 1e3;
    for q in &qs[1..3] {
        embed(&format!("{prefix}{q}"));
    }
    let mut lat: Vec<f64> = qs[3..].iter().map(|q| {
        let t = Instant::now();
        std::hint::black_box(embed(&format!("{prefix}{q}")));
        t.elapsed().as_secs_f64() * 1e3
    }).collect();
    let _ = std::fs::remove_dir_all(&tmp);
    println!("{}", serde_json::json!({
        "cold": cold, "load_ms": load_ms, "first_query_ms": first_ms, "load_plus_first_ms": load_ms + first_ms,
        "q_p50_ms": pct(&mut lat, 0.5), "q_p95_ms": pct(&mut lat, 0.95), "rss_load_mb": rss_load, "rss_after_mb": rss_mb(),
        "dim": v.len(), "threads": get("--threads"), "model": get("--onnx").or(get("--m2v")),
    }));
}
