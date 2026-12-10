"""End-to-end QA accuracy for the LongMemEval and LoCoMo harnesses (#335): ``--answer``.

A reader LLM answers each question from the context alaya recalled, and a judge LLM grades
the answer against the gold one. Both default to the dated GPT-4o-mini snapshot at
temperature 0, for comparability with published Mem0 / Zep / LongMemEval numbers.

The prompts are copied verbatim from the official sources; do not edit them:

- LongMemEval: xiaowu0162/LongMemEval@9e0b455 ``src/generation/run_generation.py``
  (reader, default ``con`` method = CoT template, 800 max tokens) and
  ``src/evaluation/evaluate_qa.py`` (per-type judge and abstention prompts, max_tokens 10,
  verdict = ``'yes' in response.lower()``).
- LoCoMo J-score: mem0ai/mem0@aae5989 ``evaluation/prompts.py`` (``ANSWER_PROMPT_ZEP``, the
  single-context reader) and ``evaluation/metrics/llm_judge.py`` (``ACCURACY_PROMPT``, JSON
  mode, verdict = ``label == "CORRECT"``; category 5 skipped).

Every call is cached on disk under ``tests/eval/results/cache/`` (gitignored), keyed by a
sha256 of (model, rendered prompt, max_tokens, json_mode), so reruns never call the API
again. Answers, verdicts and token counts are stored in the result JSON, so shard merges
and summaries need neither the cache nor the key. See docs/benchmarks/accuracy.md.

``--answer-model`` also takes local CLI logins instead of the OpenAI API: ``claude:<model>``
(``claude -p``) or ``agy:<model>``, and ``reader,judge`` to grade with a different model than
the one answering, e.g. ``claude:claude-haiku-5-5,agy:gemini-4-neon-low``. Those numbers are
not comparable with the published GPT-4o-mini ones.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

logger = logging.getLogger("answer")

DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"
OPENAI_URL = "https://api.openai.com/v1"
CACHE = Path(__file__).parent / "results" / "cache"
CONTEXT_WINDOW = 128_000  # gpt-4o-mini
WORKERS = 16
# USD per 1M tokens (input, output), matched by model prefix.
# Check current pricing (https://openai.com/api/pricing/); these are the gpt-4o-mini list prices.
PRICES: dict[str, tuple[float, float]] = {"gpt-4o-mini": (0.15, 0.60)}
TOKEN_KEYS = ("reader_in", "reader_out", "judge_in", "judge_out")

# --- LongMemEval (xiaowu0162/LongMemEval@9e0b455) ---------------------------------------------
# run_generation.py, prepare_prompt(): retrieval reader, cot=True (the default ``con`` reading method).
LME_READER = 'I will give you several history chats between you and a user. Please answer the question based on the relevant chat history. Answer the question step by step: first extract all the relevant information, and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\nQuestion: {}\nAnswer (step by step):'
LME_READER_MAX_TOKENS = 800  # gen_length for cot
# evaluate_qa.py, get_anscheck_prompt().
_LME_DEFAULT_JUDGE = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
LME_JUDGE: dict[str, str] = {
    "single-session-user": _LME_DEFAULT_JUDGE,
    "single-session-assistant": _LME_DEFAULT_JUDGE,
    "multi-session": _LME_DEFAULT_JUDGE,
    "temporal-reasoning": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "knowledge-update": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "single-session-preference": "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
}
LME_ABSTENTION_JUDGE = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
LME_JUDGE_MAX_TOKENS = 10

# --- LoCoMo J-score (mem0ai/mem0@aae5989 evaluation/) -----------------------------------------
# prompts.py ANSWER_PROMPT_ZEP: Mem0's reader for a memory system with one context block (Jinja).
MEM0_READER = (
    '\n'
    '    You are an intelligent memory assistant tasked with retrieving accurate information from conversation memories.\n'
    '\n'
    '    # CONTEXT:\n'
    '    You have access to memories from a conversation. These memories contain\n'
    '    timestamped information that may be relevant to answering the question.\n'
    '\n'
    '    # INSTRUCTIONS:\n'
    '    1. Carefully analyze all provided memories\n'
    '    2. Pay special attention to the timestamps to determine the answer\n'
    '    3. If the question asks about a specific event or fact, look for direct evidence in the memories\n'
    '    4. If the memories contain contradictory information, prioritize the most recent memory\n'
    '    5. If there is a question about time references (like "last year", "two months ago", etc.), \n'
    '       calculate the actual date based on the memory timestamp. For example, if a memory from \n'
    '       4 May 2022 mentions "went to India last year," then the trip occurred in 2021.\n'
    '    6. Always convert relative time references to specific dates, months, or years. For example, \n'
    '       convert "last year" to "2022" or "two months ago" to "March 2023" based on the memory \n'
    '       timestamp. Ignore the reference while answering the question.\n'
    '    7. Focus only on the content of the memories. Do not confuse character \n'
    '       names mentioned in memories with the actual users who created those memories.\n'
    '    8. The answer should be less than 5-6 words.\n'
    '\n'
    '    # APPROACH (Think step by step):\n'
    '    1. First, examine all memories that contain information related to the question\n'
    '    2. Examine the timestamps and content of these memories carefully\n'
    '    3. Look for explicit mentions of dates, times, locations, or events that answer the question\n'
    '    4. If the answer requires calculation (e.g., converting relative time references), show your work\n'
    '    5. Formulate a precise, concise answer based solely on the evidence in the memories\n'
    '    6. Double-check that your answer directly addresses the question asked\n'
    '    7. Ensure your final answer is specific and avoids vague time references\n'
    '\n'
    '    Memories:\n'
    '\n'
    '    {{memories}}\n'
    '\n'
    '    Question: {{question}}\n'
    '    Answer:\n'
    '    '
)
MEM0_READER_MAX_TOKENS = 2048  # upstream sets none; this is the client default
# metrics/llm_judge.py ACCURACY_PROMPT (curly quotes are upstream's).
MEM0_JUDGE = (
    '\n'
    'Your task is to label an answer to a question as ’CORRECT’ or ’WRONG’. You will be given the following data:\n'
    '    (1) a question (posed by one user to another user), \n'
    '    (2) a ’gold’ (ground truth) answer, \n'
    '    (3) a generated answer\n'
    'which you will score as CORRECT/WRONG.\n'
    '\n'
    'The point of the question is to ask about something one user should know about the other user based on their prior conversations.\n'
    'The gold answer will usually be a concise and short answer that includes the referenced topic, for example:\n'
    'Question: Do you remember what I got the last time I went to Hawaii?\n'
    'Gold answer: A shell necklace\n'
    'The generated answer might be much longer, but you should be generous with your grading - as long as it touches on the same topic as the gold answer, it should be counted as CORRECT. \n'
    '\n'
    'For time related questions, the gold answer will be a specific date, month, year, etc. The generated answer might be much longer or use relative time references (like "last Tuesday" or "next month"), but you should be generous with your grading - as long as it refers to the same date or time period as the gold answer, it should be counted as CORRECT. Even if the format differs (e.g., "May 7th" vs "7 May"), consider it CORRECT if it\'s the same date.\n'
    '\n'
    "Now it's time for the real question:\n"
    'Question: {question}\n'
    'Gold answer: {gold_answer}\n'
    'Generated answer: {generated_answer}\n'
    '\n'
    'First, provide a short (one sentence) explanation of your reasoning, then finish with CORRECT or WRONG. \n'
    'Do NOT include both CORRECT and WRONG in your response, or it will break the evaluation script.\n'
    '\n'
    'Just return the label CORRECT or WRONG in a json format with the key as "label".\n'
)
MEM0_JUDGE_MAX_TOKENS = 2048

_JINJA_VAR = re.compile(r"\{\{(\w+)\}\}")
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def lme_judge_prompt(qtype: str, question: str, answer: str, response: str, abstention: bool) -> str:
    template = LME_ABSTENTION_JUDGE if abstention else LME_JUDGE[qtype]
    return template.format(question, answer, response)


def lme_verdict(text: str) -> bool:
    """evaluate_qa.py: ``label = 'yes' in eval_response.lower()``."""
    return "yes" in text.strip().lower()


def mem0_verdict(text: str) -> bool:
    """llm_judge.py: ``json.loads(extract_json(content))["label"] == "CORRECT"``.

    Upstream crashes on non-JSON; here that falls back to a lone CORRECT word.
    """
    m = _JSON_FENCE.search(text)
    try:
        return json.loads(m.group(1) if m else text.strip()).get("label") == "CORRECT"
    except (ValueError, AttributeError):
        return bool(re.search(r"\bCORRECT\b", text)) and not re.search(r"\bWRONG\b", text)


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float | None:
    price = next((p for prefix, p in PRICES.items() if model.startswith(prefix)), None)
    if price is None:
        return None
    return round((tokens_in * price[0] + tokens_out * price[1]) / 1e6, 4)


class CliLLM:
    """``complete()`` through a local CLI login: ``claude:<model>`` (``claude -p``) or ``agy:<model>``.

    Neither CLI takes max_tokens or temperature, so those are ignored. Every failure raises
    (a non-zero exit, an error result, an empty reply, an agent turn that used tools), so an
    error or usage-limit message is never cached and graded as an answer. Calls run from an
    empty directory with no tools, at most ``EVAL_CLI_WORKERS`` (default 4) at a time.
    """

    max_context_tokens = 128_000
    _slots = threading.BoundedSemaphore(int(os.environ.get("EVAL_CLI_WORKERS", "4")))
    _cwd = tempfile.mkdtemp(prefix="alaya-eval-cli-")

    def __init__(self, spec: str) -> None:
        self.cli, _, self.model_id = spec.partition(":")
        if self.cli not in ("claude", "agy") or not self.model_id:
            raise ValueError(f"bad model spec {spec!r}: want claude:<model> or agy:<model>")
        self.model = spec

    def complete(self, prompt: str, *, system: str | None = None, json_mode: bool = False,
                 max_tokens: int = 0, temperature: float = 0.0) -> str:
        if self.cli == "claude":
            cmd = ["claude", "-p", "--model", self.model_id, "--tools", "", "--strict-mcp-config",
                   "--setting-sources", "", "--no-session-persistence", "--output-format", "json",
                   "--system-prompt", system or "Follow the user's instructions exactly."]
            stdin = prompt
        else:  # agy has no system-prompt flag; plan mode so the agent cannot edit anything
            cmd = ["agy", "--model", self.model_id, "--mode", "plan", "--disable-slash-commands",
                   "--print-timeout", "300s", "--output-format", "json",
                   "-p", f"{system}\n\n{prompt}" if system else prompt]
            stdin = None
        with self._slots:
            proc = subprocess.run(cmd, input=stdin, capture_output=True, text=True, cwd=self._cwd, timeout=600)
        if proc.returncode:
            raise RuntimeError(f"{self.cli} exited {proc.returncode}: {proc.stderr.strip()[-300:]}")
        out = json.loads(proc.stdout)
        if self.cli == "claude":
            text, bad = out.get("result"), out.get("is_error")
        else:
            text, bad = out.get("response"), out.get("status") != "SUCCESS" or out.get("num_turns") != 1
        if bad or not (text or "").strip():
            raise RuntimeError(f"{self.cli} failed: {str(text)[:300]!r}")
        return text


class Answerer:
    """Reader + judge calls through an ``OpenAICompatibleLLM``-like client, with an on-disk cache."""

    def __init__(self, llm, model: str, cache_dir: Path = CACHE, retries: int = 4,
                 judge_llm=None, judge_model: str = "") -> None:
        self.llm = llm
        self.model = model
        self.judge_llm = judge_llm or llm
        self.judge_model = judge_model or model
        self.cache_dir = cache_dir
        self.retries = retries
        cache_dir.mkdir(parents=True, exist_ok=True)

    def call(self, prompt: str, *, max_tokens: int, json_mode: bool = False, judge: bool = False) -> str:
        llm, model = (self.judge_llm, self.judge_model) if judge else (self.llm, self.model)
        key = hashlib.sha256(json.dumps([model, prompt, max_tokens, json_mode]).encode()).hexdigest()
        path = self.cache_dir / f"{key}.json"
        try:
            return json.loads(path.read_text())["text"]
        except (OSError, ValueError, KeyError):
            pass
        for attempt in range(self.retries + 1):
            try:
                text = llm.complete(prompt, max_tokens=max_tokens, temperature=0, json_mode=json_mode)
                break
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(2 * 2**attempt)  # the client's own retries are too short for 429 bursts
        tmp = path.with_name(f"{key}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"model": model, "text": text}))
        os.replace(tmp, path)  # content-addressed: concurrent writers write the same bytes
        return text

    def _grade(self, reader: str, reader_max: int, judge: Callable[[str], str], judge_max: int,
               json_mode: bool, verdict: Callable[[str], bool]) -> dict:
        from alaya.tokens import count_tokens

        try:
            hyp = self.call(reader, max_tokens=reader_max).strip()
            judge_prompt = judge(hyp)
            graded = self.call(judge_prompt, max_tokens=judge_max, json_mode=json_mode, judge=True)
        except Exception as e:  # unscored, reported as a count; never abort the run
            logger.warning("answer failed: %s", type(e).__name__)
            return {"correct": None, "error": type(e).__name__}
        return {"hypothesis": hyp, "correct": verdict(graded),
                "reader_in": count_tokens(reader), "reader_out": count_tokens(hyp),
                "judge_in": count_tokens(judge_prompt), "judge_out": count_tokens(graded)}

    def longmemeval(self, entry: dict, context: str) -> dict:
        abstention = "_abs" in entry["question_id"]
        return self._grade(
            LME_READER.format(context, entry.get("question_date", ""), entry["question"]), LME_READER_MAX_TOKENS,
            lambda hyp: lme_judge_prompt(entry["question_type"], entry["question"], str(entry["answer"]), hyp,
                                         abstention),
            LME_JUDGE_MAX_TOKENS, False, lme_verdict)

    def locomo(self, qa: dict, context: str) -> dict:
        values = {"memories": context, "question": str(qa["question"])}
        return self._grade(
            _JINJA_VAR.sub(lambda m: values[m.group(1)], MEM0_READER), MEM0_READER_MAX_TOKENS,
            lambda hyp: MEM0_JUDGE.format(question=qa["question"], gold_answer=str(qa["answer"]),
                                          generated_answer=hyp),
            MEM0_JUDGE_MAX_TOKENS, True, mem0_verdict)


def make_answerer(model: str) -> Answerer | None:
    """The OpenAI-backed answerer, or None without ``OPENAI_API_KEY``. The key is never logged.

    One uncached 1-token call first, so a bad key or a retired model fails before any indexing
    instead of leaving every question unscored after retries."""
    from alaya.index.llm import OpenAICompatibleLLM

    reader, _, judge = model.partition(",")
    if reader.startswith(("claude:", "agy:")):
        llm = CliLLM(reader)
        judge_llm = CliLLM(judge) if judge else llm
        for client in {id(c): c for c in (llm, judge_llm)}.values():
            client.complete("Reply OK.")
        return Answerer(llm, reader, cache_dir=CACHE, judge_llm=judge_llm, judge_model=judge or reader)
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        return None
    llm = OpenAICompatibleLLM(OPENAI_URL, model, api_key=key)
    llm.complete("Reply OK.", max_tokens=1, temperature=0)
    return Answerer(llm, model, cache_dir=CACHE)


def answer_all(jobs: list[tuple[dict, Callable[[], dict]]], workers: int = WORKERS) -> list[dict]:
    """Run ``(record, grade)`` jobs in a thread pool; each result is merged into its record."""
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda job: job[1](), jobs))
    return [{**record, **res} for (record, _), res in zip(jobs, results)]


def accuracy_summary(answers: list[dict], groups_of: Callable[[dict], list[str]], model: str) -> list[dict]:
    """Accuracy, tokens and estimated cost per (variant, budget, group); groups_of names a record's groups."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for a in answers:
        for g in groups_of(a):
            groups[(a["variant"], a["budget"], g)].append(a)
    out = []
    for (variant, budget, group), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "all",
                                                                               kv[0][2])):
        scored = [r for r in rs if r.get("correct") is not None]
        tokens = {k: sum(r.get(k, 0) for r in rs) for k in TOKEN_KEYS}
        out.append({
            "variant": variant, "budget": budget, "group": group, "n": len(scored), "unscored": len(rs) - len(scored),
            "accuracy": round(sum(r["correct"] for r in scored) / len(scored), 3) if scored else None,
            **tokens,
            "cost_usd": cost_usd(model, tokens["reader_in"] + tokens["judge_in"],
                                 tokens["reader_out"] + tokens["judge_out"]),
        })
    return out


def accuracy_markdown(rows: list[dict], model: str) -> list[str]:
    """Table lines; budget 0 marks a context row (oracle, full-context) that has no budget."""
    total = sum(r["cost_usd"] or 0 for r in rows if r["group"] == "all")
    lines = [f"End-to-end QA accuracy: reader and judge `{model}`, temperature 0. "
             f"Estimated cost ${total:.2f} (from token counts; check current pricing).", "",
             "| variant | budget | group | n | accuracy | unscored | reader in / out | judge in / out | est. $ |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        acc = "—" if r["accuracy"] is None else f"{r['accuracy']:.3f}"
        cost = "—" if r["cost_usd"] is None else f"{r['cost_usd']:.2f}"
        lines.append(f"| {r['variant']} | {r['budget'] or '—'} | {r['group']} | {r['n']} | {acc} | {r['unscored']} | "
                     f"{r['reader_in']} / {r['reader_out']} | {r['judge_in']} / {r['judge_out']} | {cost} |")
    return lines + [""]
