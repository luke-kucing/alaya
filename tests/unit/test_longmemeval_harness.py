"""Self-check for the LongMemEval eval harness's scoring (#173)."""
from pathlib import Path

from tests.eval.longmemeval.run import (
    VARIANTS,
    decided_context,
    evidence_hit,
    evidence_hit_all,
    markdown,
    note_name,
    recalled_sessions,
    sample,
    score,
    session_note,
    summarize,
)


def test_recalled_sessions_read_from_recall_headers() -> None:
    out = (
        "## Recall: q\n\n### [[Session a]] — `sessions/a_1.md` (score 0.90)\n\n"
        "body mentioning `sessions/not_recalled.md` should be ignored\n\n"
        "### [[Other]] — `ideas/x.md` (score 0.50)\n\n### [[Session b]] — `sessions/b.md` (score 0.40)"
    )
    assert recalled_sessions(out) == ["a_1", "b"]


def test_session_note_uses_iso_frontmatter_date() -> None:
    text = session_note("s1", "2023/05/20 (Sat) 02:21", [{"role": "user", "content": "hi"}])
    assert "date: 2023-05-20" in text
    assert "# Session s1 (2023/05/20 (Sat) 02:21)" in text


def test_evidence_hit_checks_gold_turn_text() -> None:
    out = "### [[Session a]] — `sessions/a.md`\n\nI graduated with a BS in Computer Science."
    assert evidence_hit(out, ["I graduated with a BS in Computer Science."]) is True
    assert evidence_hit(out, ["The farmer transported a fox."]) is False


def test_evidence_hit_all_needs_every_gold_turn() -> None:
    out = "### [[Session a]]\n\nI bought a fern.\n\n### [[Session b]]\n\nI bought a cactus."
    assert evidence_hit_all(out, ["I bought a fern.", "I bought a cactus."]) is True
    assert evidence_hit_all(out, ["I bought a fern.", "I bought a monstera."]) is False
    assert evidence_hit(out, ["I bought a fern.", "I bought a monstera."]) is True
    assert evidence_hit_all(out, []) is False


def test_score_any_and_all() -> None:
    assert score(["a", "b"], ["a", "c"]) == {"recall_any": True, "recall_all": False, "returned": 2}
    assert score(["a", "c"], ["a", "c"])["recall_all"] is True
    assert score([], ["a"])["recall_any"] is False


def test_note_name_is_one_safe_segment() -> None:
    assert note_name("answer/4be1 b6:2") == "answer_4be1_b6_2"


def test_sample_drops_abstention_and_caps_per_type() -> None:
    entries = [
        {"question_id": f"q{i}", "question_type": t, "answer_session_ids": ["s"]}
        for i, t in enumerate(["temporal"] * 5 + ["multi"] * 2)
    ] + [{"question_id": "q9_abs", "question_type": "temporal", "answer_session_ids": []}]
    picked = sample(entries, per_type=3, seed=0)
    assert sorted(e["question_type"] for e in picked) == ["multi"] * 2 + ["temporal"] * 3
    assert all(not e["question_id"].endswith("_abs") for e in picked)
    assert len(sample(entries, None, 0)) == 7


def test_summarize_groups_overall_and_by_type() -> None:
    rows = [
        {"variant": "base", "budget": 1000, "question_type": "t", "recall_any": True, "recall_all": False, "returned": 2},
        {"variant": "base", "budget": 1000, "question_type": "u", "recall_any": False, "recall_all": False, "returned": 4},
    ]
    s = summarize(rows)["rows"]
    assert s[0] == {"variant": "base", "budget": 1000, "question_type": "all", "n": 2,
                    "recall_any": 0.5, "recall_all": 0.0, "avg_returned": 3.0, "avg_context_tokens": 0}
    assert [r["question_type"] for r in s] == ["all", "t", "u"]


def test_summarize_ranked_recall_and_cost() -> None:
    retrieval = [
        {"variant": "base", "gold": ["g"], "ranked": ["x", "x2", "x3", "x4", "x5", "g"], "query_ms": 10.0},
        {"variant": "base", "gold": ["g", "h"], "ranked": ["g", "h"], "query_ms": 30.0},
    ]
    questions = [{"haystack_tokens": 1000, "index_seconds": 2.0, "chunks": 10},
                 {"haystack_tokens": 3000, "index_seconds": 4.0, "chunks": 30}]
    s = summarize([], retrieval, questions)
    r = s["ranked"][0]
    assert (r["recall_any@5"], r["recall_all@5"], r["recall_any@10"], r["recall_all@10"]) == (0.5, 0.5, 1.0, 1.0)
    assert r["median_query_ms"] == 20.0
    assert s["cost"] == {"mean_haystack_tokens": 2000, "mean_index_seconds": 3.0, "mean_chunks": 20}


def test_merge_combines_shards(tmp_path, monkeypatch) -> None:
    import json

    from tests.eval.longmemeval import run
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    meta = {"date": "2026-11-26", "git_sha": "abc", "per_type": None, "seed": 0, "embedder": "e",
            "budgets": [1000], "variants": ["base"]}
    for i, (ok, ms) in enumerate([(True, 10.0), (False, 30.0)]):
        row = {"question_id": f"q{i}", "question_type": "t", "variant": "base", "budget": 1000,
               "recall_any": ok, "recall_all": ok, "returned": 1, "context_tokens": 100}
        ret = {"question_id": f"q{i}", "variant": "base", "gold": ["g"], "ranked": ["g"] if ok else ["x"], "query_ms": ms}
        q = {"question_id": f"q{i}", "haystack_tokens": 1000, "index_seconds": 1.0, "chunks": 5}
        (tmp_path / f"s{i}.json").write_text(json.dumps(
            {"meta": {**meta, "questions": 1, "minutes": 1.0 + i}, "rows": [row], "retrieval": [ret], "questions": [q]}))
    assert run.merge([tmp_path / "s0.json", tmp_path / "s1.json"]) == 0
    out = json.loads((tmp_path / "2026-11-26-abc.json").read_text())
    assert out["meta"]["questions"] == 2 and out["meta"]["shards"] == 2 and out["meta"]["minutes"] == 2.0
    assert out["summary"]["rows"][0]["recall_any"] == 0.5
    assert out["summary"]["ranked"][0]["recall_any@5"] == 0.5


def test_decided_context_keeps_hits_the_chooser_accepts(monkeypatch):
    from alaya.index import store
    probs = {"gold": 0.9, "noise": 0.01}

    def fake_rerank(query, results, limit):
        for r in results:
            r["score"] = probs[r["text"]]
        return sorted(results, key=lambda r: r["score"], reverse=True)[:limit]

    monkeypatch.setattr(store, "_cross_encoder_rerank", fake_rerank)
    hits = [{"path": "a.md", "text": "noise", "score": 0.03}, {"path": "b.md", "text": "gold", "score": 0.02}]
    out = decided_context(0.1, lambda q, v, **kw: hits, "q", Path("."), k=None)
    assert [h["path"] for h in out] == ["b.md"]
    assert hits[0]["score"] == 0.03  # caller's hits are not mutated
    assert decided_context(0.1, lambda q, v, **kw: None, "q", Path(".")) is None


def test_decided_context_relative_margin(monkeypatch):
    from alaya.index import store
    logits = {"top": -1.0, "near": -2.5, "far": -8.0}

    def fake_rerank(query, results, limit):
        out = []
        for r in results:
            item = dict(r)
            item["_logit"] = logits[r["text"]]
            item["score"] = 0.01
            out.append(item)
        return sorted(out, key=lambda r: r["_logit"], reverse=True)[:limit]

    monkeypatch.setattr(store, "_cross_encoder_rerank", fake_rerank)
    hits = [{"path": "a.md", "text": "far"}, {"path": "b.md", "text": "top"}, {"path": "c.md", "text": "near"}]
    out = decided_context(0.0, lambda q, v, **kw: hits, "q", Path("."), relative_margin=2.0)
    assert [h["path"] for h in out] == ["b.md", "c.md"]


def test_sample_and_summarize_abstention() -> None:
    entries = [
        {"question_id": "q1", "question_type": "t", "answer_session_ids": ["s"]},
        {"question_id": "q2_abs", "question_type": "t", "answer_session_ids": []},
    ]
    picked = sample(entries, per_type=None, seed=0, include_abstention=True)
    assert len(picked) == 2
    s = summarize([
        {"variant": "base", "budget": 1000, "question_type": "t", "recall_any": True, "recall_all": True, "returned": 2, "context_tokens": 500},
        {"variant": "base", "budget": 1000, "question_type": "t", "recall_any": False, "recall_all": False, "returned": 0, "context_tokens": 20, "is_abstention": True},
    ])
    assert len(s["rows"]) == 2  # "all" + "t" for answerable only
    assert s["abstention"] == [{"variant": "base", "budget": 1000, "n": 1, "abstain_rate": 1.0,
                                "answerable_n": 1, "false_abstain_rate": 0.0,
                                "avg_returned": 0.0, "avg_context_tokens": 20}]


def _row(variant, returned, abstention=False, budget=1000):
    r = {"variant": variant, "budget": budget, "question_type": "t", "recall_any": returned > 0,
         "recall_all": returned > 0, "returned": returned, "context_tokens": 10 + 100 * returned}
    return {**r, "is_abstention": True} if abstention else r


def test_summarize_abstain_and_false_abstain_per_variant_and_budget() -> None:
    rows = [
        # floor: abstains on 2/2 unanswerable, but also on 1/4 answerable
        _row("floor", 0, abstention=True), _row("floor", 0, abstention=True),
        _row("floor", 0), _row("floor", 1), _row("floor", 2), _row("floor", 3),
        # base never abstains
        _row("base", 3, abstention=True), _row("base", 2), _row("base", 1, budget=4000),
    ]
    by_key = {(a["variant"], a["budget"]): a for a in summarize(rows)["abstention"]}
    floor = by_key[("floor", 1000)]
    assert (floor["n"], floor["abstain_rate"], floor["answerable_n"], floor["false_abstain_rate"]) == (2, 1.0, 4, 0.25)
    assert (by_key[("base", 1000)]["abstain_rate"], by_key[("base", 1000)]["false_abstain_rate"]) == (0.0, 0.0)
    # A (variant, budget) with no unanswerable rows still reports false_abstain_rate.
    assert by_key[("base", 4000)]["n"] == 0 and by_key[("base", 4000)]["abstain_rate"] is None
    assert by_key[("base", 4000)]["false_abstain_rate"] == 0.0


def test_markdown_shows_abstain_pair() -> None:
    s = summarize([_row("floor", 0, abstention=True), _row("floor", 0), _row("floor", 2, budget=4000)])
    text = markdown(s, {"date": "d", "git_sha": "x", "questions": 2, "per_type": 1, "seed": 0,
                        "embedder": "e", "minutes": 0})
    assert "| abstain_rate | answerable n | false_abstain_rate |" in text
    assert "| floor | 1000 | 1 | 1.000 | 1 | 1.000 |" in text
    assert "| floor | 4000 | 0 | — | 1 | 0.000 |" in text


def test_floor_variants_pass_min_score_with_rerank() -> None:
    floors = {k: v for k, v in VARIANTS.items() if k.startswith("floor-")}
    assert floors and all(v["rerank"] is True and 0 < v["min_score"] < 1 for v in floors.values())

