//! iroh spike for #397 (#399): two endpoints in one process, relays disabled (no network beyond loopback / LAN
//! addresses), dial by public key + direct address. Times bind, connect (QUIC + TLS handshake), a 200 B event
//! round trip, and a 64 MB transfer. Not a build: no discovery, no blobs/docs, no persistence.
//!
//!     cargo run --release
use iroh::{Endpoint, RelayMode, endpoint::presets};
use std::time::Instant;

const ALPN: &[u8] = b"alaya-spike/0";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let t = Instant::now();
    let a = Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled).alpns(vec![ALPN.to_vec()]).bind().await?;
    let b = Endpoint::builder(presets::Minimal).relay_mode(RelayMode::Disabled).bind().await?;
    let bind_ms = t.elapsed().as_secs_f64() * 1e3 / 2.0;
    tokio::spawn({
        let a = a.clone();
        async move {
            while let Some(inc) = a.accept().await {
                tokio::spawn(async move {
                    let conn = inc.await?;
                    loop {
                        let Ok((mut s, mut r)) = conn.accept_bi().await else { break };
                        let n = tokio::io::copy(&mut r, &mut tokio::io::sink()).await?;
                        s.write_all(&n.to_le_bytes()).await?;
                        s.finish()?;
                    }
                    anyhow::Ok(())
                });
            }
        }
    });
    let t = Instant::now();
    let conn = b.connect(a.addr(), ALPN).await?;
    let connect_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut rtts = vec![];
    for _ in 0..200 {
        let t = Instant::now();
        let (mut s, mut r) = conn.open_bi().await?;
        s.write_all(&[7u8; 200]).await?;
        s.finish()?;
        r.read_to_end(16).await?;
        rtts.push(t.elapsed().as_secs_f64() * 1e3);
    }
    rtts.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let big = vec![1u8; 64 << 20];
    let t = Instant::now();
    let (mut s, mut r) = conn.open_bi().await?;
    s.write_all(&big).await?;
    s.finish()?;
    r.read_to_end(16).await?;
    let mbps = 64.0 / t.elapsed().as_secs_f64();
    println!("{{\"iroh\": \"1.7.0\", \"bind_ms\": {bind_ms:.1}, \"connect_ms\": {connect_ms:.1}, \"event_rtt_p50_ms\": {:.3}, \"transfer_MB_s\": {mbps:.0}}}", rtts[100]);
    conn.close(0u32.into(), b"bye");
    a.close().await;
    b.close().await;
    Ok(())
}
