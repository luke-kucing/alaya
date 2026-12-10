"""--answer mode of the LongMemEval / LoCoMo harnesses (#335), with a stub LLM: no network."""
import json

import pytest

from tests.eval import answer as A
from tests.eval.locomo import run as locomo
from tests.eval.longmemeval import run as lme


class StubLLM:
    """Records every prompt; replies via *reply(prompt)*."""

    def __init__(self, reply=lambda prompt: "yes"):
        self.reply = reply
        self.prompts: list[str] = []
        self.kwargs: list[dict] = []

    def complete(self, prompt, **kw):
        self.prompts.append(prompt)
        self.kwargs.append(kw)
        return self.reply(prompt)


def _entry(qid="q1", qtype="temporal-reasoning"):
    return {"question_id": qid, "question_type": qtype, "question": "When did I move?",
            "answer": "2021", "question_date": "2023/05/20 (Sat) 02:21"}


def test_cache_hit_skips_the_call_and_model_or_prompt_change_misses(tmp_path) -> None:
    llm = StubLLM(lambda p: f"answer to {p}")
    ans = A.Answerer(llm, "m1", cache_dir=tmp_path)
    assert ans.call("p", max_tokens=10) == "answer to p"
    assert ans.call("p", max_tokens=10) == "answer to p"
    assert len(llm.prompts) == 1  # hit
    # a fresh Answerer (a rerun) reads the same on-disk cache
    assert A.Answerer(llm, "m1", cache_dir=tmp_path).call("p", max_tokens=10) == "answer to p"
    assert len(llm.prompts) == 1
    A.Answerer(llm, "m2", cache_dir=tmp_path).call("p", max_tokens=10)  # other model
    ans.call("p2", max_tokens=10)  # other prompt
    assert len(llm.prompts) == 3
    assert all(kw["temperature"] == 0 for kw in llm.kwargs)
    assert not list(tmp_path.glob("*.tmp"))


def test_lme_verdict_follows_upstream_yes_substring() -> None:
    assert A.lme_verdict("Yes.") and A.lme_verdict(" yes")
    assert not A.lme_verdict("No.") and not A.lme_verdict("")


@pytest.mark.parametrize(("text", "expected"), [
    ('{"label": "CORRECT"}', True),
    ('{"label": "WRONG"}', False),
    ('```json\n{"label": "CORRECT"}\n```', True),
    ("The answer matches. CORRECT", True),  # non-JSON fallback
    ("CORRECT or WRONG", False),
    ("garbage", False),
])
def test_mem0_verdict_parsing(text, expected) -> None:
    assert A.mem0_verdict(text) is expected


def test_lme_picks_type_prompt_and_abstention_prompt(tmp_path) -> None:
    llm = StubLLM(lambda p: "yes" if "Is the model" in p or "Does the model" in p else "hyp")
    ans = A.Answerer(llm, "m", cache_dir=tmp_path)
    res = ans.longmemeval(_entry(), "CONTEXT")
    assert res["correct"] is True and res["hypothesis"] == "hyp"
    reader, judge = llm.prompts
    assert reader == A.LME_READER.format("CONTEXT", "2023/05/20 (Sat) 02:21", "When did I move?")
    assert "off-by-one" in judge and judge.startswith("I will give you a question")
    assert llm.kwargs[1]["max_tokens"] == A.LME_JUDGE_MAX_TOKENS

    ans.longmemeval(_entry("q2_abs", "multi-session"), "CONTEXT")
    assert llm.prompts[-1].startswith("I will give you an unanswerable question")
    assert llm.prompts[-1] == A.LME_ABSTENTION_JUDGE.format("When did I move?", "2021", "hyp")


def test_locomo_renders_mem0_prompts_and_json_judge(tmp_path) -> None:
    llm = StubLLM(lambda p: '{"label": "CORRECT"}' if "Gold answer" in p else "Paris")
    ans = A.Answerer(llm, "m", cache_dir=tmp_path)
    res = ans.locomo({"question": "Where {x}?", "answer": 7}, "mem {{question}}")
    assert res["correct"] is True
    reader, judge = llm.prompts
    assert "Memories:\n\n    mem {{question}}\n\n    Question: Where {x}?\n" in reader  # one pass, like Jinja
    assert "Gold answer: 7\nGenerated answer: Paris\n" in judge
    assert llm.kwargs[1]["json_mode"] is True


def test_failed_call_is_unscored_not_fatal(tmp_path) -> None:
    def boom(_):
        raise RuntimeError("429")
    ans = A.Answerer(StubLLM(boom), "m", cache_dir=tmp_path, retries=0)
    assert ans.longmemeval(_entry(), "C") == {"correct": None, "error": "RuntimeError"}


def _rec(variant, qtype, correct, abs_=False, budget=1000):
    return {"variant": variant, "budget": budget, "question_type": qtype, "correct": correct,
            "reader_in": 1000, "reader_out": 100, "judge_in": 200, "judge_out": 1,
            **({"is_abstention": True} if abs_ else {})}


def test_lme_accuracy_summary_per_type_overall_and_abstention() -> None:
    answers = [_rec("base", "temporal-reasoning", True), _rec("base", "temporal-reasoning", False),
               _rec("base", "multi-session", True), _rec("base", "multi-session", True, abs_=True),
               _rec("base", "multi-session", None)]
    s = lme.summarize([], answers=answers, answer_model="gpt-4o-mini-2024-07-18")["accuracy"]
    by = {r["group"]: r for r in s}
    assert [r["group"] for r in s] == ["all", "abstention", "multi-session", "temporal-reasoning"]
    assert by["all"]["n"] == 4 and by["all"]["accuracy"] == 0.75 and by["all"]["unscored"] == 1
    assert by["temporal-reasoning"]["accuracy"] == 0.5
    assert by["multi-session"]["n"] == 2 and by["multi-session"]["accuracy"] == 1.0  # abstention counted in its type
    assert by["abstention"]["n"] == 1
    assert by["all"]["reader_in"] == 5000
    # 5*(1000+200) in at $0.15/M + 5*(100+1) out at $0.60/M
    assert by["all"]["cost_usd"] == round((6000 * 0.15 + 505 * 0.60) / 1e6, 4)
    assert A.cost_usd("some-other-model", 1, 1) is None


def test_lme_merge_keeps_answers_without_calling_the_api(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(lme, "RESULTS", tmp_path)
    meta = {"date": "2026-12-04", "git_sha": "abc", "questions": 1, "per_type": None, "seed": 0,
            "embedder": "e", "minutes": 1, "answer_model": "gpt-4o-mini-2024-07-18"}
    for i, ok in enumerate((True, False)):
        (tmp_path / f"s{i}.json").write_text(json.dumps(
            {"meta": meta, "rows": [], "answers": [_rec("oracle", "multi-session", ok, budget=0)]}))
    assert lme.merge([tmp_path / "s0.json", tmp_path / "s1.json"]) == 0
    out = json.loads((tmp_path / "2026-12-04-abc.json").read_text())
    assert len(out["answers"]) == 2
    assert out["summary"]["accuracy"][0]["accuracy"] == 0.5
    md = (tmp_path / "2026-12-04-abc.md").read_text()
    assert "| oracle | — | all | 2 | 0.500 |" in md


def test_locomo_category_5_is_excluded_from_accuracy() -> None:
    answers = [{"variant": "base", "budget": 500, "category": c, "correct": ok}
               for c, ok in (("single-hop", True), ("temporal", False), ("adversarial", True))]
    s = locomo.summarize([], [], [], answers, "m")["accuracy"]
    assert {r["group"] for r in s} == {"all", "single-hop", "temporal"}
    assert next(r for r in s if r["group"] == "all")["n"] == 2


def test_locomo_context_jobs_skip_category_5_and_build_oracle(tmp_path) -> None:
    llm = StubLLM(lambda p: '{"label": "CORRECT"}' if "Gold answer" in p else "x")
    ans = A.Answerer(llm, "m", cache_dir=tmp_path)
    qa = [{"question": "q1", "answer": "a", "category": 4, "evidence": ["D2:1"]},
          {"question": "q5", "adversarial_answer": "a", "category": 5, "evidence": ["D1:1"]}]
    notes = {"session_01": "ONE", "session_02": "TWO"}
    jobs = locomo.context_jobs("c", qa, notes, {"D1:1": "session_01", "D2:1": "session_02"}, 100, ans)
    assert [(r["variant"], r["qa_idx"]) for r, _ in jobs] == [("oracle", 0), ("full-context", 0)]
    A.answer_all(jobs, workers=2)
    readers = [p for p in llm.prompts if "Memories:" in p]
    assert any("TWO" in p and "ONE" not in p for p in readers)  # oracle: gold session only
    assert any("ONE\n\nTWO" in p for p in readers)  # full context
    too_long = locomo.context_jobs("c", qa, notes, {"D2:1": "session_02"}, A.CONTEXT_WINDOW, ans)
    assert [r["variant"] for r, _ in too_long] == ["oracle"]


def test_lme_oracle_uses_gold_sessions_only(tmp_path) -> None:
    entry = {**_entry(), "answer_session_ids": ["s2"], "haystack_session_ids": ["s1", "s2"],
             "haystack_dates": ["2023/05/01", "2023/05/02"],
             "haystack_sessions": [[{"role": "user", "content": "noise"}], [{"role": "user", "content": "moved 2021"}]]}
    ans = A.Answerer(StubLLM(), "m", cache_dir=tmp_path)
    [(rec, job)] = lme.oracle_job(entry, {"question_id": "q1"}, ans)
    assert rec["variant"] == "oracle" and rec["budget"] == 0
    assert lme.oracle_job({**entry, "answer_session_ids": []}, {}, ans) == []
    assert job()["correct"] is True
    assert "moved 2021" in ans.llm.prompts[0] and "noise" not in ans.llm.prompts[0]


def test_make_answerer_preflights_the_key_uncached(monkeypatch, tmp_path) -> None:
    from alaya.index import llm as llm_mod

    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(A, "CACHE", tmp_path)
    monkeypatch.setattr(llm_mod.OpenAICompatibleLLM, "complete", lambda self, p, **kw: calls.append(kw) or "OK")
    ans = A.make_answerer("gpt-4o-mini-2024-07-18")
    assert ans.llm.base_url == A.OPENAI_URL and ans.llm.api_key == "sk-test"
    assert calls == [{"max_tokens": 1, "temperature": 0}]

    def denied(self, p, **kw):
        raise RuntimeError("401")
    monkeypatch.setattr(llm_mod.OpenAICompatibleLLM, "complete", denied)
    with pytest.raises(RuntimeError):
        A.make_answerer("gpt-4o-mini-2024-07-18")


def test_answer_flag_without_key_exits_before_work(monkeypatch, capsys) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert lme.main(["--answer"]) == 2
    assert locomo.main(["--answer"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_separate_judge_gets_only_judge_prompts(tmp_path) -> None:
    reader, judge = StubLLM(lambda p: "2021"), StubLLM(lambda p: "yes")
    ans = A.Answerer(reader, "r", cache_dir=tmp_path, judge_llm=judge, judge_model="j")
    assert ans.longmemeval(_entry(), "context")["correct"] is True
    assert len(reader.prompts) == 1 and len(judge.prompts) == 1
    assert "2021" in judge.prompts[0] and "context" not in judge.prompts[0]


@pytest.mark.parametrize(("spec", "stdout", "code"), [
    ("claude:m", json.dumps({"result": "Usage limit reached", "is_error": True}), 0),
    ("claude:m", json.dumps({"result": "", "is_error": False}), 0),
    ("claude:m", "", 1),
    ("agy:m", json.dumps({"status": "ERROR", "response": "quota"}), 0),
    ("agy:m", json.dumps({"status": "SUCCESS", "response": "ok", "num_turns": 3}), 0),  # used tools
])
def test_cli_llm_failures_raise_so_they_are_never_cached(monkeypatch, tmp_path, spec, stdout, code) -> None:
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, code, stdout, "boom"))
    ans = A.Answerer(A.CliLLM(spec), spec, cache_dir=tmp_path, retries=0)
    with pytest.raises(RuntimeError):
        ans.call("p", max_tokens=10)
    assert not list(tmp_path.glob("*.json"))


def test_cli_llm_rejects_unknown_cli() -> None:
    with pytest.raises(ValueError):
        A.CliLLM("bash:rm")
