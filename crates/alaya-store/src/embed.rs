//! Embedder trait and the deterministic stub used until the real runtime lands (M2, #407).

use std::sync::atomic::{AtomicU64, Ordering};

pub trait Embedder: Send + Sync {
    /// Must name the model, its precision and the model file hash (S&R p2p constraint 4): vectors are
    /// keyed by `(content id, model id)` and reused only on an exact match.
    fn model_id(&self) -> &str;
    fn dim(&self) -> usize;
    /// One vector of `dim()` floats per text, in order.
    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>>;
}

/// Hash-seeded unit vectors: the same text always gives the same vector. Counts the texts it embeds so
/// tests can assert what was (not) re-embedded.
pub struct StubEmbedder {
    dim: usize,
    id: String,
    texts: AtomicU64,
}

impl StubEmbedder {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            id: format!("stub-blake3:f32:d{dim}:v1"),
            texts: AtomicU64::new(0),
        }
    }

    pub fn texts_embedded(&self) -> u64 {
        self.texts.load(Ordering::SeqCst)
    }

    pub fn vector(dim: usize, text: &str) -> Vec<f32> {
        let mut bytes = vec![0u8; dim * 4];
        blake3::Hasher::new()
            .update(text.as_bytes())
            .finalize_xof()
            .fill(&mut bytes);
        let mut v: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b) as f32 / u32::MAX as f32 * 2.0 - 1.0)
            .collect();
        let norm = v
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(f32::MIN_POSITIVE);
        v.iter_mut().for_each(|x| *x /= norm);
        v
    }
}

impl Embedder for StubEmbedder {
    fn model_id(&self) -> &str {
        &self.id
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn embed(&self, texts: &[&str]) -> Vec<Vec<f32>> {
        self.texts.fetch_add(texts.len() as u64, Ordering::SeqCst);
        texts.iter().map(|t| Self::vector(self.dim, t)).collect()
    }
}
