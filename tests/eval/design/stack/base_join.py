"""fp32 baseline vectors for the #399 corpus, reusing a finished ``embed_corpus --n 50000`` run (not a CI eval).

Rows 0-49,999 of the #399 corpus are exactly ``embed_corpus``'s 50k rounds, so they are read from
``--shared`` (``corpus_vecs.npy``, read-only) after checking the texts match. Only the gold supplement and the 470
questions are embedded here, with production's ``embed_chunks`` / ``embed_query``. Writes ``vecs/base.npy`` and
``vecs/base.q.npy`` under ``$WORK/stack``.

    python -m tests.eval.design.stack.base_join --shared /tmp/alaya-design
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tests.eval.design.common import WORK

OUT = WORK / "stack"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", type=Path, required=True)
    args = ap.parse_args(argv)
    from alaya.index.embedder import Chunk, embed_chunks, embed_query

    mine = [json.loads(line) for line in (OUT / "corpus.jsonl").read_text().splitlines()]
    theirs = [json.loads(line) for line in (args.shared / "corpus.jsonl").read_text().splitlines()]
    shared = np.load(args.shared / "corpus_vecs.npy")
    n = len(shared)
    assert n == len(theirs) and all(a["text"] == b["text"] for a, b in zip(mine[:n], theirs)), "corpora differ"
    rest = [Chunk(path=f"{c['sid']}.md", title="", tags=[], directory="", modified_date="", chunk_index=c["round"],
                  text=c["text"]) for c in mine[n:]]
    vecs = np.concatenate([shared, np.stack(embed_chunks(rest))]).astype(np.float32)
    qs = [json.loads(line)["q"] for line in (OUT / "labels.jsonl").read_text().splitlines()]
    (OUT / "vecs").mkdir(exist_ok=True)
    np.save(OUT / "vecs" / "base.npy", vecs)
    np.save(OUT / "vecs" / "base.q.npy", np.stack([embed_query(q) for q in qs]))
    s64 = OUT / "vecs" / "base-s64.npy"
    if s64.exists():
        print("cos vs base-s64 (min):", float((np.load(s64) * vecs[:64]).sum(1).min()))
    print(f"base: {len(vecs)} rows ({n} shared + {len(rest)} embedded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
