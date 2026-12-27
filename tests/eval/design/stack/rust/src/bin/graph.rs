//! Graph crates for the port (#399): a hand-written CSR personalized PageRank (the #389 design) against
//! petgraph's `page_rank`, on preferential-attachment note graphs (3-8 links per note, like `bench_graph`).
//! 20 iterations, damping 0.85, one thread.
//!
//!     cargo run --release --bin graph
use std::time::Instant;

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn edges(n: usize) -> Vec<(u32, u32)> {
    let mut s = 7u64;
    let mut e: Vec<(u32, u32)> = vec![];
    for v in 1..n as u32 {
        for _ in 0..(3 + rng(&mut s) % 6) {
            // preferential attachment: pick an endpoint of a random existing edge, else a random node
            let u = if !e.is_empty() && rng(&mut s) % 2 == 0 { e[(rng(&mut s) % e.len() as u64) as usize].1 } else { (rng(&mut s) % v as u64) as u32 };
            e.push((v, u));
        }
    }
    e
}

fn csr_ppr(n: usize, e: &[(u32, u32)], seeds: &[u32]) -> Vec<f32> {
    // bidirectional, like today's PPR
    let mut deg = vec![0u32; n + 1];
    for &(a, b) in e {
        deg[a as usize + 1] += 1;
        deg[b as usize + 1] += 1;
    }
    for i in 0..n {
        deg[i + 1] += deg[i];
    }
    let mut pos = deg.clone();
    let mut adj = vec![0u32; e.len() * 2];
    for &(a, b) in e {
        adj[pos[a as usize] as usize] = b;
        pos[a as usize] += 1;
        adj[pos[b as usize] as usize] = a;
        pos[b as usize] += 1;
    }
    let mut p = vec![0f32; n];
    let mut r = vec![0f32; n];
    for &s in seeds {
        r[s as usize] = 1.0 / seeds.len() as f32;
    }
    let tele = r.clone();
    for _ in 0..20 {
        p.iter_mut().for_each(|x| *x = 0.0);
        for v in 0..n {
            let d = deg[v + 1] - deg[v];
            if d == 0 {
                continue;
            }
            let share = 0.85 * r[v] / d as f32;
            for &u in &adj[deg[v] as usize..deg[v + 1] as usize] {
                p[u as usize] += share;
            }
        }
        for v in 0..n {
            p[v] += 0.15 * tele[v];
        }
        std::mem::swap(&mut p, &mut r);
    }
    r
}

fn main() {
    println!("| notes | edges | CSR PPR, 20 iters (ms) | petgraph page_rank, 20 iters (ms) |\n|---|---|---|---|");
    for &n in &[1_000usize, 3_000, 10_000, 100_000] {
        let e = edges(n);
        let t = Instant::now();
        let reps = 5;
        for i in 0..reps {
            std::hint::black_box(csr_ppr(n, &e, &[i, i + 1, i + 2, i + 3, i + 4]));
        }
        let csr = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let pg = if n <= 3_000 {
            let mut g = petgraph::Graph::<(), ()>::with_capacity(n, e.len());
            for _ in 0..n {
                g.add_node(());
            }
            for &(a, b) in &e {
                g.add_edge(a.into(), b.into(), ());
            }
            let t = Instant::now();
            std::hint::black_box(petgraph::algo::page_rank(&g, 0.85f32, 20));
            format!("{:.0}", t.elapsed().as_secs_f64() * 1e3)
        } else {
            "not run (O(V^2) per iteration)".into()
        };
        println!("| {n} | {} | {csr:.2} | {pg} |", e.len());
    }
}
