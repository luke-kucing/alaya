"""Self-checks for the outdated-facts eval (#333): generator, metrics and the dream wiring."""
import json
import re
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tests.eval.graph_and_dream import facts
from tests.eval.graph_and_dream.run import (
    _run_dream,
    format_facts_markdown,
    score_context,
    summarize_facts,
    supersession_scores,
)

N = 200


def test_generator_is_deterministic():
    assert facts.generate(N, 7) == facts.generate(N, 7)
    assert facts.generate(N, 7) != facts.generate(N, 8)


def test_counts_and_v1_dated_before_v2():
    fs = facts.generate(N, 0)
    changing = [e for e in fs["entities"] if e["changes"]]
    assert len(changing) == N
    assert len(fs["entities"]) - N == N // 4
    for e in changing:
        assert e["d1"] < e["d2"]
        for slot, day in (("v1_path", e["d1"]), ("v2_path", e["d2"])):
            note_day, content = fs["notes"][e[slot]]
            assert note_day == day
            assert f"date: {day.isoformat()}" in content


def test_values_are_distinct_and_found_only_in_their_own_note():
    fs = facts.generate(N, 0)
    values = [(e["v1"], e["v1_path"]) for e in fs["entities"] if e["changes"]]
    values += [(e["v2"], e["v2_path"]) for e in fs["entities"]]
    lows = [v.lower() for v, _ in values]
    assert len(set(lows)) == len(lows)
    for i, a in enumerate(lows):
        assert not any(a in b for j, b in enumerate(lows) if i != j), a
    queries = " ".join(e["query"] for e in fs["entities"]).lower()
    for value, path in values:
        holders = [rel for rel, (_, text) in fs["notes"].items() if value.lower() in text.lower()]
        assert holders == [path], value
        assert value.lower() not in queries
    for e in fs["entities"]:
        if e["changes"]:
            assert e["v1"].lower() not in e["v2_sentence"].lower()  # v2 never names the old value


def test_notes_carry_no_gold():
    fs = facts.generate(N, 0)
    for rel, (_, text) in fs["notes"].items():
        assert re.fullmatch(r"notes/\d{4}-\d{2}-\d{2}-\d{4}\.md", rel)
        assert not re.search(r"\bv[12]\b|supersed", text, re.IGNORECASE)
        frontmatter = text.split("---")[1]
        assert {line.split(":")[0] for line in frontmatter.strip().splitlines()} == {"title", "date"}


def test_write_sets_mtime_to_note_date_and_skips(tmp_path):
    tmp_path = tmp_path / "v"  # tmp_path may hold fixture files
    fs = facts.generate(10, 0)
    skip = {next(iter(fs["notes"]))}
    facts.write(tmp_path, fs["notes"], skip=skip)
    written = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.md")}
    assert written == set(fs["notes"]) - skip
    for rel in written:
        assert date.fromtimestamp((tmp_path / rel).stat().st_mtime) == fs["notes"][rel][0]


def test_score_context():
    assert score_context("Now runs Redis 7.2.1.", "redis 7.2.1", "Redis 6.0.3") == {
        "current_hit": True, "stale": False, "both": False}
    assert score_context("Runs Redis 6.0.3.", "Redis 7.2.1", "Redis 6.0.3") == {
        "current_hit": False, "stale": True, "both": False}
    # both present: stale only when v1 is ranked (printed) first
    assert score_context("Redis 6.0.3 ... Redis 7.2.1", "Redis 7.2.1", "Redis 6.0.3") == {
        "current_hit": True, "stale": True, "both": True}
    assert score_context("Redis 7.2.1 ... Redis 6.0.3", "Redis 7.2.1", "Redis 6.0.3") == {
        "current_hit": True, "stale": False, "both": True}
    assert score_context("nothing", "Redis 7.2.1", None) == {"current_hit": False, "stale": False, "both": False}


def test_summarize_keeps_constants_out_of_stale_rates():
    row = {"mode": "raw", "budget": 500, "tokens": 100}
    rows = [
        {**row, "changes": True, "current_hit": True, "stale": True, "both": True},
        {**row, "changes": True, "current_hit": False, "stale": False, "both": False},
        {**row, "changes": False, "current_hit": True, "stale": False, "both": False, "tokens": 300},
    ]
    [s] = summarize_facts(rows)
    assert s == {"mode": "raw", "budget": 500, "n": 2, "current_hit": 0.5, "stale_rate": 0.5, "both_rate": 0.5,
                 "constant_hit": 1.0, "avg_tokens": 167}


def test_supersession_scores():
    gold = {"notes/2025-01-01-0001.md", "notes/2025-02-01-0002.md"}
    applied = [{"old": "notes/2025-01-01-0001.md", "new": "x"}, {"old": "[[2025-02-01-0002]]", "new": "y"},
               {"old": "notes/2025-03-01-0003.md", "new": "z"}]
    assert supersession_scores(applied, gold) == {"applied": 3, "correct": 2, "precision": 0.667, "recall": 1.0}
    assert supersession_scores([], gold)["precision"] == 0.0


class _StubLLM:
    """Supersedes v1 by v2 when both paths are in the prompt, plus one wrong pick per batch."""

    model, max_context_tokens = "stub", 64_000

    def __init__(self, entities):
        self.pairs = [(e["v1_path"], e["v2_path"]) for e in entities if e["changes"]]

    def complete(self, prompt, **_kw):
        paths = re.findall(r"`(notes/[^`]+\.md)`", prompt)
        sups = [{"old": a, "new": b} for a, b in self.pairs if a in paths and b in paths]
        gold_old = {a for a, _ in self.pairs}
        wrong = [p for p in paths if p not in gold_old]
        if len(wrong) >= 2:
            sups.append({"old": wrong[0], "new": wrong[1]})
        sups.append({"old": "notes/not-in-this-batch.md", "new": paths[0]})
        return json.dumps({"facts": [], "preferences": [], "relations": [], "supersessions": sups})


def _lexical_search(vault: Path):
    """Stand-in for the vector index: notes ranked by shared capitalised words, rarer words
    weighing more. Reads only the vault (never gold); ties break by path, so runs are repeatable."""
    def words(text: str) -> set[str]:
        return set(re.findall(r"\b[A-Z][a-z]+\b", text))

    def search(query, _vault, directory=None, limit=20, **_kw):
        docs = {str(p.relative_to(vault)): p.read_text() for p in sorted(vault.rglob("*.md"))}
        docs = {rel: text for rel, text in docs.items() if not directory or rel.startswith(directory.strip("/") + "/")}
        df: dict[str, int] = {}
        for text in docs.values():
            for w in words(text):
                df[w] = df.get(w, 0) + 1
        q = words(query)
        scored = [(sum(1 / df[w] for w in q & words(text)), rel, text) for rel, text in docs.items()]
        hits = sorted((s, rel, text) for s, rel, text in scored if s > 0)
        hits.sort(key=lambda h: -h[0])
        return [{"path": rel, "title": rel, "score": s, "text": text.split("---", 2)[-1]}
                for s, rel, text in hits[:limit]]

    return patch.multiple("alaya.tools.search", _hybrid_search_available=lambda _v: True,
                          _run_corrective_search=search)


def test_dream_wiring_with_stub_llm(tmp_path: Path):
    tmp_path = tmp_path / "v"
    fs = facts.generate(20, 0)
    facts.write(tmp_path, fs["notes"])
    stub = _StubLLM(fs["entities"])
    with _lexical_search(tmp_path):
        out = _run_dream(tmp_path, stub, batch=10, max_calls=20)
    assert out["errors"] == []
    # every note is seen once, then the queue is empty; a v1 superseded as a candidate leaves it early
    assert out["llm_calls"] <= -(-len(fs["notes"]) // 10)
    gold = {e["v1_path"] for e in fs["entities"] if e["changes"]}
    scores = supersession_scores(out["applied_pairs"], gold)
    assert 0 < scores["precision"] < 1
    # #345: v1 is offered as a candidate when its v2 is read, even weeks apart (main: 0.1; here: 1.0)
    assert scores["recall"] >= 0.8
    superseded = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.md")
                  if "superseded_by:" in p.read_text()}
    assert {a["old"] for a in out["applied_pairs"]} == superseded
    assert out["guard_skipped"] == out["llm_calls"]  # the never-offered pick each call is refused
    assert out["left_unconsolidated"] == 0

    out.update(scores)
    del out["applied_pairs"]
    text = format_facts_markdown({"info": {"entities": 20, "constants": 5, "notes": 55, "seed": 0, "dream": out},
                                  "summary": []})
    assert "not run" not in text
    assert f"precision {scores['precision']:.3f}" in text and "LLM calls" in text
    not_run = format_facts_markdown({"info": {"entities": 20, "constants": 5, "notes": 55, "seed": 0,
                                              "dream": {"not_run": "no key"}}, "summary": []})
    assert "`dream` not run: no key." in not_run
