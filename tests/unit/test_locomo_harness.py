"""Unit tests for the LoCoMo retrieval & token-efficiency benchmark harness."""
from tests.eval.locomo.run import (
    extract_sessions,
    format_session_note,
    markdown,
    parse_evidence_ids,
    parse_locomo_date,
    score_qa,
    summarize,
)


def test_parse_evidence_ids_handles_single_and_semicolon_lists() -> None:
    assert parse_evidence_ids(["D1:3", "D2:5; D4:12"]) == ["D1:3", "D2:5", "D4:12"]
    assert parse_evidence_ids("d1:1, d1:1") == ["D1:1"]
    assert parse_evidence_ids([]) == []


def test_parse_locomo_date_formats() -> None:
    assert parse_locomo_date("1:56 pm on 8 May, 2023") == "2023-05-08"
    assert parse_locomo_date("7 May 2023, 10:00") == "2023-05-07"
    assert parse_locomo_date("2023/11/04 09:00") == "2023-11-04"
    assert parse_locomo_date("") == ""


def test_extract_sessions_and_format_note_includes_blip_caption() -> None:
    conv = {
        "speaker_a": "Caroline",
        "speaker_b": "Melanie",
        "session_2_date_time": "10 May 2023, 14:00",
        "session_2": [{"speaker": "Melanie", "dia_id": "D2:1", "text": "Second session"}],
        "session_1_date_time": "8 May 2023, 10:00",
        "session_1": [
            {
                "speaker": "Caroline",
                "dia_id": "D1:1",
                "text": "Look at this painting",
                "blip_caption": "a watercolor sunrise over mountains",
            }
        ],
    }
    sessions = extract_sessions(conv)
    assert [s[0] for s in sessions] == [1, 2]
    md = format_session_note(1, sessions[0][1], sessions[0][2], "Caroline", "Melanie")
    assert "date: 2023-05-08" in md
    assert "watercolor sunrise over mountains" in md


def test_score_qa_and_summarize() -> None:
    recall_output = (
        "## Recall: q\n\n"
        "### [[Session 1]] — `sessions/session_01.md` (score 0.850)\n\n"
        "**Caroline:** I adopted a golden retriever named Max last week.\n"
    )
    m = score_qa(
        recall_output,
        gold_sessions=["session_01", "session_02"],
        gold_turn_texts=[
            "I adopted a golden retriever named Max last week.",
            "We took Max to the beach.",
        ],
    )
    assert m["session_recall_any"] is True
    assert m["session_recall_all"] is False
    assert m["evidence_hit_any"] is True
    assert m["evidence_hit_all"] is False

    summary = summarize(
        rows=[
            {
                "sample_id": "c1",
                "qa_idx": 0,
                "category": "multi-hop",
                "variant": "base",
                "budget": 1000,
                "conv_tokens": 20000,
                "context_tokens": 1000,
                **m,
            }
        ],
        latencies=[{"sample_id": "c1", "qa_idx": 0, "category": "multi-hop", "variant": "base", "query_ms": 42.0}],
        conv_costs=[{"sample_id": "c1", "sessions": 20, "conv_tokens": 20000, "chunks": 60, "index_seconds": 1.2}],
    )
    all_row = next(r for r in summary["rows"] if r["category"] == "all")
    assert all_row["compression_x"] == 20.0
    assert summary["timing"][0]["median_query_ms"] == 42.0


def test_summarize_scores_adversarial_as_unanswerable() -> None:
    def row(category, returned, **extra):
        return {"sample_id": "c1", "qa_idx": 0, "category": category, "variant": "floor", "budget": 1000,
                "conv_tokens": 2000, "context_tokens": 100 * returned, "session_recall_any": False,
                "session_recall_all": False, "evidence_hit_any": False, "evidence_hit_all": False,
                "returned": returned, **extra}

    summary = summarize(
        rows=[row("adversarial", 0, is_abstention=True), row("adversarial", 2, is_abstention=True),
              row("single-hop", 0), row("multi-hop", 3)],
        latencies=[], conv_costs=[],
    )
    (ab,) = summary["abstention"]
    assert (ab["n"], ab["abstain_rate"], ab["answerable_n"], ab["false_abstain_rate"]) == (2, 0.5, 2, 0.5)
    all_row = next(r for r in summary["rows"] if r["category"] == "all")
    assert all_row["n"] == 2  # adversarial stays out of the answerable average
    assert "false_abstain_rate" in markdown(summary, {"date": "d", "git_sha": "x", "embedder": "e", "minutes": 0})


def test_merge_shards_matches_single_run(tmp_path, monkeypatch) -> None:
    import json

    from tests.eval.locomo import run

    monkeypatch.setattr(run, "RESULTS", tmp_path)
    meta = {"date": "2026-12-04", "git_sha": "abc", "embedder": "e", "reranker": "", "minutes": 1.0}

    def row(sid: str, i: int, hit: bool) -> dict:
        return {"sample_id": sid, "qa_idx": i, "category": "single-hop", "variant": "base", "budget": 500,
                "conv_tokens": 1000, "context_tokens": 100, "session_recall_any": hit,
                "session_recall_all": hit, "evidence_hit_any": hit, "evidence_hit_all": hit, "returned": 1}

    def lat(r: dict) -> dict:
        return {k: r[k] for k in ("sample_id", "qa_idx", "category", "variant")} | {"query_ms": 10.0 * (r["qa_idx"] + 1)}

    def cost(sid: str) -> dict:
        return {"sample_id": sid, "sessions": 2, "conv_tokens": 1000, "chunks": 5, "index_seconds": 1.0}

    # Shard 0 has one question, shard 1 has three: merged means must weight by question count.
    shards = [[row("a", 0, True)], [row("b", i, False) for i in range(3)]]
    for i, rows in enumerate(shards):
        (tmp_path / f"s{i}.json").write_text(json.dumps({
            "meta": {**meta, "minutes": 1.0 + i}, "rows": rows, "latencies": [lat(r) for r in rows],
            "conversations": [cost(rows[0]["sample_id"])], "answers": []}))
    assert run.merge([tmp_path / "s0.json", tmp_path / "s1.json"]) == 0
    out = json.loads((tmp_path / "2026-12-04-abc-locomo-e.json").read_text())
    every = [r for rs in shards for r in rs]
    assert out["summary"] == run.summarize(every, [lat(r) for r in every], [cost("a"), cost("b")])
    assert out["meta"]["shards"] == 2 and out["meta"]["minutes"] == 2.0
    assert out["summary"]["rows"][0]["n"] == 4 and out["summary"]["rows"][0]["evidence_hit_any"] == 0.25
