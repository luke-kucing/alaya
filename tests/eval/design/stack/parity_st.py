"""Parity gate for a non-reference runtime (#399): sentence-transformers reference vs a llama.cpp GGUF.

Embeds 20 LongMemEval questions (query prefix) and 20 corpus chunks (document prefix) with the model's reference
sentence-transformers pipeline, and the same texts through the variant's saved vectors from ``embed.py --sample``.
Prints min / mean cosine. A low value means a pooling, projection or prefix mismatch, not quantization drift.

    uv run --no-project --with sentence-transformers --with transformers --with torch \\
        python tests/eval/design/stack/parity_st.py google/embeddinggemma-2 eg2-q8-s64
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

WORK = Path(os.environ.get("ALAYA_DESIGN_WORK", "/tmp/alaya-design")) / "stack"


def main(model: str, variant: str, qp: str = "task: search result | query: ", dp: str = "title: none | text: ") -> int:
    from sentence_transformers import SentenceTransformer
    kw = {"config_kwargs": {"vision_config": None, "audio_config": None}} if "embeddinggemma-2" in model else {}
    m = SentenceTransformer(model, device="cpu", **kw)
    texts = [json.loads(line)["text"] for line in (WORK / "corpus.jsonl").open() if line][:20]
    qs = [json.loads(line)["q"] for line in (WORK / "labels.jsonl").open() if line][:20]
    ref_d = m.encode([dp + t for t in texts], normalize_embeddings=True)
    ref_q = m.encode([qp + q for q in qs], normalize_embeddings=True)
    d = np.load(WORK / "vecs" / f"{variant}.npy")[:20]
    q = np.load(WORK / "vecs" / f"{variant}.q.npy")[:20]
    cd, cq = (ref_d * d).sum(1), (ref_q * q).sum(1)
    print(f"{variant} vs {model}: doc cos min {cd.min():.4f} mean {cd.mean():.4f}; query cos min {cq.min():.4f} mean {cq.mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
