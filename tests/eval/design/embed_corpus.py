"""Embed a real LongMemEval-S chunk corpus with alaya's default embedder (#389 design benchmarks).

One chunk per conversation round (user turn + assistant reply, first 1,000 chars), from unique haystack
sessions in a seeded random order, until ``--n`` chunks. Uses ``alaya.index.embedder.embed_chunks`` and
``embed_query``, so prefixes, batching and normalisation are exactly production's. Writes to ``$WORK``:

- ``corpus_vecs.npy`` (n x 768 f32), ``corpus.jsonl`` (session id, round, text) for the store benchmarks;
- ``query_vecs.npy`` (500 x 768 f32) and ``queries.jsonl``: the 500 LongMemEval questions.

    python -m tests.eval.design.embed_corpus --n 60000
"""
from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from tests.eval.design.common import LME, WORK


def rounds(data: list[dict], seed: int):
    seen: dict[str, list] = {}
    for q in data:
        for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            seen.setdefault(sid, sess)
    order = sorted(seen)
    random.Random(seed).shuffle(order)
    for sid in order:
        turns = seen[sid]
        for r, i in enumerate(range(0, len(turns), 2)):
            text = "\n".join(f"{t['role']}: {t['content']}" for t in turns[i : i + 2])[:1000]
            yield sid, r, text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from alaya.index.embedder import Chunk, embed_chunks, embed_query

    data = json.loads(LME.read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    chunks = []
    for sid, r, text in rounds(data, args.seed):
        chunks.append((sid, r, text))
        if len(chunks) >= args.n:
            break
    with (WORK / "corpus.jsonl").open("w") as fh:
        for sid, r, text in chunks:
            fh.write(json.dumps({"sid": sid, "round": r, "text": text}) + "\n")

    t0 = time.perf_counter()
    vecs = np.empty((len(chunks), 768), dtype=np.float32)
    step = 2048
    for lo in range(0, len(chunks), step):
        batch = [Chunk(path=f"{s}.md", title="", tags=[], directory="", modified_date="", chunk_index=r, text=t)
                 for s, r, t in chunks[lo : lo + step]]
        vecs[lo : lo + len(batch)] = np.stack(embed_chunks(batch))
        done = lo + len(batch)
        print(f"{done}/{len(chunks)} {done / (time.perf_counter() - t0):.0f} chunks/s", flush=True)
    np.save(WORK / "corpus_vecs.npy", vecs)

    qs = [q["question"] for q in data]
    np.save(WORK / "query_vecs.npy", np.stack([embed_query(q) for q in qs]))
    (WORK / "queries.jsonl").write_text("".join(json.dumps({"q": q}) + "\n" for q in qs))
    print(f"done: {len(chunks)} chunks in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
