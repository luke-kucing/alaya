//! Micro-benchmarks for the port (#399), one thread each:
//! - binary Hamming scan (768-bit codes) and int8 rescoring: plain Rust `count_ones` vs NumKong (ex-SimSIMD);
//! - token counting: tiktoken-rs (o200k / cl100k) vs the embedder's own tokenizer (HF `tokenizers`), on corpus text;
//! - BLAKE3 content ids and ed25519 event signatures.
//!
//!     micro --tok <embeddinggemma tokenizer.json>   # reads $ALAYA_DESIGN_WORK/stack/corpus.jsonl
use ed25519_dalek::{Signer, SigningKey, Verifier};
use std::time::Instant;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

fn per(t: Instant, n: usize) -> f64 {
    t.elapsed().as_secs_f64() * 1e3 / n as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let tokp = args.iter().position(|a| a == "--tok").map(|i| args[i + 1].clone());
    let work = std::env::var("ALAYA_DESIGN_WORK").unwrap_or("/tmp/alaya-design".into());
    let mut s = 0x9E3779B97F4A7C15u64;

    println!("## Binary Hamming scan, 768-bit codes (96 B), one thread, ms per query (distances only, no top-k)\n");
    println!("| rows | plain u64 count_ones | NumKong u1x8 per row | NumKong / plain |\n|---|---|---|---|");
    for &n in &[262_144usize, 2_000_000] {
        let codes: Vec<u64> = (0..n * 12).map(|_| rng(&mut s)).collect();
        let q: Vec<u64> = (0..12).map(|_| rng(&mut s)).collect();
        let mut out = vec![0u32; n];
        let reps = if n > 1_000_000 { 10 } else { 50 };
        let t = Instant::now();
        for _ in 0..reps {
            for (i, row) in codes.chunks_exact(12).enumerate() {
                out[i] = row.iter().zip(&q).map(|(a, b)| (a ^ b).count_ones()).sum();
            }
            std::hint::black_box(&out);
        }
        let plain = per(t, reps);
        let bytes: &[numkong::u1x8] = unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const numkong::u1x8, n * 96) };
        let qb: &[numkong::u1x8] = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const numkong::u1x8, 96) };
        let t = Instant::now();
        for _ in 0..reps {
            for (i, row) in bytes.chunks_exact(96).enumerate() {
                out[i] = <numkong::u1x8 as numkong::Hamming>::hamming(row, qb).unwrap();
            }
            std::hint::black_box(&out);
        }
        let nk = per(t, reps);
        println!("| {n} | {plain:.2} | {nk:.2} | {:.2} |", nk / plain);
    }

    println!("\n## int8 rescoring of 1,000 candidates x 768-d, µs per query\n");
    let c8: Vec<i8> = (0..1000 * 768).map(|_| rng(&mut s) as i8).collect();
    let q8: Vec<i8> = (0..768).map(|_| rng(&mut s) as i8).collect();
    let reps = 2000;
    let t = Instant::now();
    for _ in 0..reps {
        let v: Vec<i32> = c8.chunks_exact(768).map(|r| r.iter().zip(&q8).map(|(&a, &b)| a as i32 * b as i32).sum()).collect();
        std::hint::black_box(v);
    }
    let plain = per(t, reps) * 1e3;
    let t = Instant::now();
    for _ in 0..reps {
        let v: Vec<f32> = c8.chunks_exact(768).map(|r| <i8 as numkong::Dot>::dot(r, &q8).unwrap() as f32).collect();
        std::hint::black_box(v);
    }
    println!("| plain i32 loop | NumKong i8 dot |\n|---|---|\n| {plain:.1} | {:.1} |", per(t, reps) * 1e3);

    println!("\n## Token counting on 2,000 corpus chunks (<= 1,000 chars)\n");
    let texts: Vec<String> = std::fs::read_to_string(format!("{work}/stack/corpus.jsonl")).unwrap().lines().take(2000)
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()["text"].as_str().unwrap().to_owned()).collect();
    println!("| tokenizer | µs per chunk | tokens per chunk | load ms |\n|---|---|---|---|");
    for (name, f) in [("tiktoken-rs o200k_base", tiktoken_rs::o200k_base as fn() -> _), ("tiktoken-rs cl100k_base", tiktoken_rs::cl100k_base)] {
        let t = Instant::now();
        let bpe = f().unwrap();
        let load = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let n: usize = texts.iter().map(|x| bpe.encode_ordinary(x).len()).sum();
        println!("| {name} | {:.1} | {:.1} | {load:.0} |", per(t, texts.len()) * 1e3, n as f64 / texts.len() as f64);
    }
    if let Some(p) = tokp {
        let t = Instant::now();
        let tok = tokenizers::Tokenizer::from_file(p).unwrap();
        let load = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let n: usize = texts.iter().map(|x| tok.encode(x.as_str(), false).unwrap().len()).sum();
        println!("| HF tokenizers, embeddinggemma (Gemma 262k vocab) | {:.1} | {:.1} | {load:.0} |", per(t, texts.len()) * 1e3, n as f64 / texts.len() as f64);
    }
    let chars: usize = texts.iter().map(|x| x.chars().count()).sum();
    println!("| chars / 4 heuristic | ~0 | {:.1} | 0 |", chars as f64 / 4.0 / texts.len() as f64);

    println!("\n## Content ids and event signatures\n");
    let chunk = vec![7u8; 1000];
    let reps = 200_000;
    let t = Instant::now();
    for i in 0..reps {
        std::hint::black_box(blake3::hash(&[&chunk[..], &(i as u64).to_le_bytes()].concat()));
    }
    let b3 = per(t, reps) * 1e3;
    let key = SigningKey::from_bytes(&[42u8; 32]);
    let vk = key.verifying_key();
    let msg = vec![1u8; 200];
    let reps = 20_000;
    let t = Instant::now();
    let mut sig = key.sign(&msg);
    for _ in 0..reps {
        sig = std::hint::black_box(key.sign(&msg));
    }
    let sign = per(t, reps) * 1e3;
    let t = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(vk.verify(&msg, &sig).is_ok());
    }
    println!("| BLAKE3 1 KB chunk | ed25519 sign 200 B event | ed25519 verify |\n|---|---|---|\n| {b3:.2} µs | {sign:.1} µs | {:.1} µs |", per(t, reps) * 1e3);
}
