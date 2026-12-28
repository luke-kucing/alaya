"""Labelled retrieval corpus for the #399 embedder study (not a CI eval).

The #389 corpus (``embed_corpus.rounds``, seed 0, first 50,000 rounds) covers every gold evidence round for only
156 of the 470 answerable LongMemEval-S questions. So this corpus is those 50,000 rounds **plus every round of
every gold session that is missing** (the "gold supplement"), and all 470 questions can be scored. Chunk text is
exactly ``embed_corpus``'s (user + assistant turn, first 1,000 characters).

Evidence is labelled by position, not by substring: a round is evidence for a question when it holds a gold
``has_answer`` turn (round = turn index // 2). Writes ``$WORK/stack/corpus.jsonl`` and ``labels.jsonl``.

    python -m tests.eval.design.stack.corpus
"""
from __future__ import annotations

import json

from tests.eval.design.common import LME, WORK
from tests.eval.design.embed_corpus import rounds

OUT = WORK / "stack"


def main() -> int:
    data = json.loads(LME.read_text())
    every = list(rounds(data, 0))
    base = every[:50_000]
    have = {(s, r) for s, r, _ in base}
    gold_sids = {sid for q in data for sid in (q.get("answer_session_ids") or [])}
    extra = [c for c in every[50_000:] if c[0] in gold_sids and (c[0], c[1]) not in have]
    chunks = base + extra
    index = {(s, r): i for i, (s, r, _) in enumerate(chunks)}
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "corpus.jsonl").open("w") as fh:
        for s, r, t in chunks:
            fh.write(json.dumps({"sid": s, "round": r, "text": t}) + "\n")
    n = 0
    with (OUT / "labels.jsonl").open("w") as fh:
        for q in data:
            gold = set(q.get("answer_session_ids") or [])
            if not gold or q["question_id"].endswith("_abs"):
                continue
            ev = sorted({index[(sid, i // 2)]
                         for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]) if sid in gold
                         for i, t in enumerate(sess) if t.get("has_answer") and (sid, i // 2) in index})
            fh.write(json.dumps({"qid": q["question_id"], "type": q["question_type"], "q": q["question"],
                                 "gold": sorted(gold), "evidence": ev}) + "\n")
            n += 1
    print(f"corpus {len(chunks)} chunks ({len(base)} base + {len(extra)} gold supplement); {n} questions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
