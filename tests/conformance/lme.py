"""LongMemEval-sample ``evidence_hit_all`` against the target server, over MCP (#405). Opt-in, slow.

Thin entry point over ``tests/eval/longmemeval/run.py``: same sampling, notes and scoring, but
each question's vault is served by ALAYA_SERVER_CMD (see tests/conformance/conftest.py) and
queried with ``memory_recall`` over MCP instead of in-process.

    uv run python -m tests.conformance.lme --per-type 1 --budgets 2000
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path

from tests.conformance.conftest import SERVER_CMD, Server, confirmed, is_error
from tests.eval.longmemeval.run import DATA, _answer_turns, evidence_hit, evidence_hit_all, note_name, sample, \
    session_note


def run_question(entry: dict, budgets: list[int]) -> list[dict]:
    turns = _answer_turns(entry)
    with tempfile.TemporaryDirectory(prefix="alaya-conf-lme-") as tmp:
        vault = Path(tmp) / "vault"
        (vault / ".obsidian").mkdir(parents=True)
        (vault / "sessions").mkdir()
        for sid, when, session in zip(entry["haystack_session_ids"], entry["haystack_dates"],
                                      entry["haystack_sessions"]):
            (vault / "sessions" / f"{note_name(sid)}.md").write_text(session_note(sid, when, session))
        server = Server(vault).start()
        try:
            out = confirmed(server, "reindex_vault")
            if is_error(out) or "failed" in out.lower():
                raise RuntimeError(f"reindex failed: {out[:300]}")
            rows = []
            for b in budgets:
                out = server.call("memory_recall", query=entry["question"], budget_tokens=b)
                rows.append({"question_id": entry["question_id"], "question_type": entry["question_type"],
                             "budget": b, "evidence_hit": evidence_hit(out, turns),
                             "evidence_hit_all": evidence_hit_all(out, turns)})
            return rows
        finally:
            server.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--per-type", type=int, default=1, help="questions per type (default 1)")
    p.add_argument("--budgets", default="2000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="stop after this many questions")
    args = p.parse_args(argv)
    budgets = [int(b) for b in args.budgets.split(",")]
    questions = sample(json.loads(args.data.read_text()), args.per_type, args.seed)[:args.limit]
    rows = [r for q in questions for r in run_question(q, budgets)]
    print(f"server: {' '.join(SERVER_CMD)}; questions: {len(questions)}")
    for b in budgets:
        rs = [r for r in rows if r["budget"] == b]
        print(json.dumps({"budget": b, "n": len(rs),
                          "evidence_hit": round(statistics.mean(r["evidence_hit"] for r in rs), 3),
                          "evidence_hit_all": round(statistics.mean(r["evidence_hit_all"] for r in rs), 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
