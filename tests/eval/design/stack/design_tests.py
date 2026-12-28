"""Three storage-design retrieval tests on the single-user LongMemEval-M ruler (#399; retrieval only, no LLM).

Baseline everywhere: ``single_user.py``'s ruler, hybrid min-max over each list's top 50, vector weight 0.7, top 50
(``audit_fusion.lin_top``). Every question searches only its own M haystack.

1. Token-level rerank: embeddinggemma-300m's per-token states (``last_hidden_state`` of the production ONNX file)
   for the query and the baseline top-50 only; rerank by MaxSim. Arms: f32, 4-bit, token pooling to 20%.
2. Facts that change (``knowledge-update``): current = evidence in the latest-dated session, stale = earlier ones.
   Arms: baseline, recency boost by session date, oracle supersession (stale evidence removed).
3. Time channel (``temporal-reasoning``): rule-parsed windows from the question, relative to its date. Arms:
   baseline, in-window boost, hard filter (fallback to baseline when nothing parses or the window is empty).

Phases, all under ``$WORK/design`` (the ruler's ``$WORK/single`` is read, never written):

- ``prep``: every remaining answerable knowledge-update then temporal-reasoning question, chunked as the ruler,
  deduped against the ruler's 170k texts and ``base.npy``; cut at ``--max-new`` new chunks. Prints counts.
- ``embed``: ``single_user.embed`` (same functions, parity gate) on the new chunks and queries.
- ``tokens``: test 1's token states and MaxSim scores, per question (resumable, scores only on disk).
- ``score``: all tables, written to ``$WORK/design/design_tests.md``.

    W=/Users/malas/.local/share/alaya-design
    ALAYA_DESIGN_WORK=$W HF_HUB_OFFLINE=1 uv run --no-sync --with bm25s --with PyStemmer --with scipy \
      --with tiktoken python -I tests/eval/design/stack/design_tests.py prep --data $W/lme-m/longmemeval_m_cleaned.json
"""
from __future__ import annotations

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # numpy single-thread for the MaxSim timing; must precede the numpy import

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date, timedelta  # noqa: E402
from functools import lru_cache, partial  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run with python -I: the repo root is not on sys.path

import numpy as np  # noqa: E402

from tests.eval.design.common import WORK, table  # noqa: E402
from tests.eval.design.stack import single_user as su  # noqa: E402

OUT = WORK / "design"
TYPES = ("knowledge-update", "temporal-reasoning")
K = 50
W = 0.7
GQ, GD = "task: search result | query: ", "title: none | text: "  # production prefixes (title="" -> "none")
STRENGTHS = (0.05, 0.1, 0.2)
ALPHAS = (0.25, 0.5, 0.75)


def lines(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines()]


def day(s: str) -> date:
    return date(int(s[:4]), int(s[5:7]), int(s[8:10]))  # "2023/05/20 (Sat) 02:21"


# ---------------------------------------------------------------- prep / embed

def prep(args) -> int:
    data = json.loads(Path(args.data).read_text())
    single = lines(su.OUT / "questions.jsonl")
    have = {r["qid"] for r in single}
    seen = {c["h"]: c["cache"] for c in lines(su.OUT / "chunks.jsonl")}  # embedded by the ruler (base or new)
    base = {su.sha(json.loads(x)["text"]): i for i, x in enumerate((su.CACHE / "corpus.jsonl").read_text().splitlines())}
    dates = {q["question_id"]: {"qdate": q["question_date"], "sdates": dict(zip(q["haystack_session_ids"],
                                                                                 q["haystack_dates"]))}
             for q in data if q["question_id"] in have or q["question_type"] in TYPES}
    todo = sorted((q for q in data if q["question_type"] in TYPES and q["question_id"] not in have
                   and q.get("answer_session_ids") and not q["question_id"].endswith("_abs")),
                  key=lambda q: (TYPES.index(q["question_type"]), q["question_id"]))
    texts: dict[str, str] = {}
    qrows, new, cut, no_ev = [], 0, None, []
    for q in todo:
        gold = set(q["answer_session_ids"])
        sids, hashes, ev, mine = [], [], [], {}
        for sid, sess in zip(q["haystack_session_ids"], q["haystack_sessions"]):
            ans = {i // 2 for i, t in enumerate(sess) if t.get("has_answer")} if sid in gold else set()
            for r, text in enumerate(su.rounds(sess)):
                if r in ans:
                    ev.append(len(sids))
                h = su.sha(text)
                sids.append(sid)
                hashes.append(h)
                if h not in seen and h not in texts:
                    mine[h] = text
        if not ev:
            no_ev.append(q["question_id"])
            continue
        add = sum(h not in base for h in mine)
        if new + add > args.max_new:
            cut = q["question_id"]
            break
        new += add
        texts.update(mine)
        qrows.append({"qid": q["question_id"], "type": q["question_type"], "q": q["question"], "gold": sorted(gold),
                      "sessions": len(q["haystack_session_ids"]), "sids": sids, "hashes": hashes, "evidence": ev})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "questions.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in qrows)
    rows = [{"h": h, "text": t, "cache": base.get(h)} for h, t in texts.items()]
    if sum(r["cache"] is not None for r in rows) < 64:  # the parity gate in su.embed needs cached rows
        chunks = lines(su.OUT / "chunks.jsonl")
        rows += [c for c in chunks if c["cache"] is not None and c["h"] not in texts][:64]
    with (OUT / "chunks.jsonl").open("w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    with (OUT / "dates.jsonl").open("w") as fh:
        fh.writelines(json.dumps({"qid": k, **v}) + "\n" for k, v in dates.items())
    per = {t: sum(r["type"] == t for r in qrows) for t in TYPES}
    print(table([{"fact": k, "value": v} for k, v in (
        ("remaining answerable KU / TR", ", ".join(f"{sum(q['question_type'] == t for q in todo)}" for t in TYPES)),
        ("added (KU, TR)", f"{per[TYPES[0]]}, {per[TYPES[1]]}"),
        ("skipped, no evidence round", len(no_ev)),
        ("cut at", cut or "none"),
        ("haystack rows", f"{sum(len(r['hashes']) for r in qrows):,}"),
        ("texts not in the ruler", f"{len(texts):,}"),
        ("of which in base.npy", f"{len(texts) - new:,}"),
        ("NEW to embed", f"{new:,}"),
        ("ETA at 28 chunks/s", f"{new / 28 / 60:.0f} min"))]))
    return 0


def embed(args) -> int:
    su.OUT = OUT  # same functions, same parity gate, own directory
    return su.embed(args)


# ---------------------------------------------------------------- shared data

class Data:
    """All questions (ruler's 120, then added), their vectors, texts and dates."""

    def __init__(self):
        qs = [*lines(su.OUT / "questions.jsonl"), *lines(OUT / "questions.jsonl")]
        self.n120 = sum(1 for _ in (su.OUT / "questions.jsonl").read_text().splitlines())
        dates = {r["qid"]: r for r in lines(OUT / "dates.jsonl")}
        for r in qs:
            r["qdate"], r["sdates"] = day(dates[r["qid"]]["qdate"]), dates[r["qid"]]["sdates"]
        self.qs = qs
        self.qv = np.concatenate([np.load(su.OUT / "vecs" / "q.npy"), np.load(OUT / "vecs" / "q.npy")])
        assert len(self.qv) == len(qs)
        self.text, self.row, self.src = {}, {}, {"base": np.load(su.CACHE / "vecs" / "base.npy", mmap_mode="r")}
        for tag, d in (("single", su.OUT), ("design", OUT)):
            self.src[tag] = np.concatenate([np.load(p) for p in sorted((d / "vecs").glob("new_*.npy"))
                                            if ".tmp" not in p.name])
            k = 0
            for c in lines(d / "chunks.jsonl"):
                self.text.setdefault(c["h"], c["text"])
                if c["cache"] is not None:
                    self.row.setdefault(c["h"], ("base", c["cache"]))
                else:
                    self.row.setdefault(c["h"], (tag, k))
                    k += 1
            assert k == len(self.src[tag]), f"{tag}: embed phase is not finished"

    def vecs(self, r: dict) -> np.ndarray:
        return np.stack([self.src[self.row[h][0]][self.row[h][1]] for h in r["hashes"]])


def pool(d, b, w=W, depth=K) -> dict[int, float]:
    """``audit_fusion.lin_top``'s fused scores for its whole candidate pool (both lists' top 50)."""
    from tests.eval.design.stack.audit_fusion import top
    from tests.eval.design.stack.score import mm
    s: dict[int, float] = {}
    for j, v in zip(top(d, depth), mm(d[top(d, depth)])):
        s[int(j)] = w * v
    for j, v in zip(top(b, depth), mm(b[top(b, depth)])):
        s[int(j)] = s.get(int(j), 0.0) + (1 - w) * v
    return s


def rank(s: dict[int, float], k=K) -> list[int]:
    return sorted(s, key=s.get, reverse=True)[:k]


def baselines(data: Data) -> list[dict]:
    """Per question: dense and BM25 score vectors are recomputed on demand; the fused pool is cached."""
    from tests.eval.design.stack.audit_fusion import bm25_matrix, lin_top
    path = OUT / "base.jsonl"
    done = {r["qid"]: r for r in lines(path)} if path.exists() else {}
    out = []
    with path.open("a") as fh:
        for i, r in enumerate(data.qs):
            if r["qid"] not in done:
                d = (data.vecs(r) @ data.qv[i]).astype(np.float32)
                b = bm25_matrix([data.text[h] for h in r["hashes"]], [r["q"]])[0]
                s = pool(d, b)
                assert rank(s) == lin_top(d, b, W).tolist()
                done[r["qid"]] = {"qid": r["qid"], "pool": [[j, float(v)] for j, v in s.items()],
                                  "d": d.tolist(), "b": b.tolist()}
                fh.write(json.dumps(done[r["qid"]]) + "\n")
            out.append(done[r["qid"]])
    return out


# ---------------------------------------------------------------- test 1: token states

def quant4(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-token asymmetric 4-bit: 16 levels between the token's min and max (fp16 min + fp16 step)."""
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    step = np.maximum(hi - lo, 1e-8) / 15
    lo, step = lo.astype(np.float16), step.astype(np.float16)
    codes = np.clip(np.round((x - lo.astype(np.float32)) / step.astype(np.float32)), 0, 15).astype(np.uint8)
    return codes, lo, step


def dequant(codes, lo, step) -> np.ndarray:
    return lo.astype(np.float32) + codes.astype(np.float32) * step.astype(np.float32)


def pool_tokens(x: np.ndarray, keep=0.2) -> np.ndarray:
    """Ward clustering of the (unit) token vectors into ceil(keep * n) clusters, mean, re-normalised."""
    from scipy.cluster.hierarchy import fcluster, linkage
    k = max(1, math.ceil(keep * len(x)))
    if len(x) <= 2 or k >= len(x):
        return x
    lab = fcluster(linkage(x, "ward"), k, "maxclust")
    m = np.stack([x[lab == c].mean(0) for c in np.unique(lab)])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def maxsim(q: np.ndarray, docs: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sum over query tokens of the best doc token, for docs concatenated row-wise (``starts`` = first rows)."""
    return np.maximum.reduceat(docs @ q.T, starts, axis=0).sum(1)


def maxsim4(q, codes, lo, step, starts) -> np.ndarray:
    return maxsim(q, dequant(codes, lo, step), starts)


def tokens(args) -> int:
    from tests.eval.design.stack.embed import Ort
    ort = Ort("onnx-community/embeddinggemma-300m-ONNX:onnx/model.onnx")  # the file fastembed serves production
    ort.tok.no_padding()

    def states(texts: list[str], prefix: str) -> tuple[list[np.ndarray], np.ndarray]:
        """Unit token vectors without special and prefix tokens, plus the ONNX sentence vector."""
        toks, sent = [None] * len(texts), np.empty((len(texts), 768), np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for lo in range(0, len(order), 16):
            idx = order[lo: lo + 16]
            enc = ort.tok.encode_batch([prefix + texts[i] for i in idx])
            n = max(len(e.ids) for e in enc)
            ids = np.array([e.ids + [0] * (n - len(e.ids)) for e in enc], np.int64)
            am = np.array([[1] * len(e.ids) + [0] * (n - len(e.ids)) for e in enc], np.int64)
            hid, emb = ort.s.run(["last_hidden_state", "sentence_embedding"], {"input_ids": ids, "attention_mask": am})
            for k, (i, e) in enumerate(zip(idx, enc)):
                keep = [t for t, (sp, (_, end)) in enumerate(zip(e.special_tokens_mask, e.offsets))
                        if not sp and end > len(prefix)]
                h = hid[k, keep]
                toks[i] = h / np.linalg.norm(h, axis=1, keepdims=True)
                sent[i] = emb[k] / np.linalg.norm(emb[k])
        return toks, sent

    data = Data()
    base = baselines(data)
    # gate: this tokenizer + feed + prefixes give the cached sentence vectors
    cached = [(h, r) for h, r in data.row.items() if r[0] == "base"]
    cached = cached[:: max(1, len(cached) // 64)][:64]
    _, sv = states([data.text[h] for h, _ in cached], GD)
    cos = (sv * np.stack([data.src["base"][r[1]] for _, r in cached])).sum(1)
    _, qsv = states([r["q"] for r in data.qs[:8]], GQ)
    qcos = (qsv * data.qv[:8]).sum(1)
    print(f"parity: {len(cached)} chunks min cos {cos.min():.5f}; 8 queries min cos {qcos.min():.5f}", flush=True)
    assert cos.min() >= 0.999 and qcos.min() >= 0.999, "ONNX token path differs from the cached vectors"

    path = OUT / "tokens.jsonl"
    done = {r["qid"] for r in lines(path)} if path.exists() else set()
    t0 = time.perf_counter()
    with path.open("a") as fh:
        for i, (r, bq) in enumerate(zip(data.qs, base)):
            if r["qid"] in done:
                continue
            cands = rank(dict(map(tuple, bq["pool"])))
            dt, _ = states([data.text[r["hashes"][j]] for j in cands], GD)
            (qt,), _ = states([r["q"]], GQ)
            q4 = [quant4(x) for x in dt]
            pl = [pool_tokens(x) for x in dt]
            arms = {"f32": np.concatenate(dt), "pool20": np.concatenate(pl)}
            starts = {"f32": np.cumsum([0] + [len(x) for x in dt[:-1]]),
                      "pool20": np.cumsum([0] + [len(x) for x in pl[:-1]])}
            codes, lo, step = (np.concatenate(z) for z in zip(*q4))
            out = {"qid": r["qid"], "cands": cands, "ntok": [len(x) for x in dt], "npool": [len(x) for x in pl],
                   "qtok": len(qt), "ms": {}}
            fns = {"f32": partial(maxsim, qt, arms["f32"], starts["f32"]),
                   "q4": partial(maxsim4, qt, codes, lo, step, starts["f32"]),
                   "pool20": partial(maxsim, qt, arms["pool20"], starts["pool20"])}
            for a, f in fns.items():
                out[a] = f().tolist()
                ts = []
                for _ in range(7):
                    t = time.perf_counter()
                    f()
                    ts.append((time.perf_counter() - t) * 1e3)
                out["ms"][a] = float(np.median(ts))
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"{i + 1}/{len(data.qs)} {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


# ---------------------------------------------------------------- test 3: time parser

MONTHS = {m: i + 1 for i, m in enumerate(("january", "february", "march", "april", "may", "june", "july", "august",
                                          "september", "october", "november", "december"))}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items()) if m != "may"} | {"sept": 9})
NUMS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
        "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a couple of": 2, "couple of": 2, "a few": 3, "few": 3}
UNIT = {"day": 1, "week": 7, "month": 30, "year": 365}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_NUM = "|".join(sorted(map(re.escape, NUMS), key=len, reverse=True)) + r"|\d+"
_MON = "|".join(sorted(MONTHS, key=len, reverse=True))


def _month(y: int, m: int) -> tuple[date, date]:
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return date(y, m, 1), nxt - timedelta(days=1)


def _latest(m: int, d: int | None, q: date, y: int | None) -> date:
    """The latest (month, day) on or before the question date, unless the year is given."""
    y = y or (q.year if (m, d or 1) <= (q.month, q.day) else q.year - 1)
    return date(y, m, min(d or 1, 28 if m == 2 else 30 if m in (4, 6, 9, 11) else 31))


def parse_windows(question: str, q: date) -> list[tuple[date, date]]:
    """Rule-only date windows for a question asked on ``q`` (empty when nothing parses)."""
    s = question.lower()
    out: list[tuple[date, date]] = []
    one = timedelta(days=1)

    def around(d: date, r: int = 1):
        out.append((d - timedelta(days=r), d + timedelta(days=r)))

    for y, m, d in re.findall(r"\b(\d{4})[/-](\d{1,2})[/-](\d{1,2})\b", s):
        around(date(int(y), int(m), int(d)))
    for m, d, y in re.findall(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?(?![\d/])", s):
        if 1 <= int(m) <= 12 and 1 <= int(d) <= 31:
            around(_latest(int(m), int(d), q, int(y) % 100 + 2000 if y else None))
    for mon, d, y in re.findall(rf"\b({_MON})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(\d{{4}}))?", s):
        around(_latest(MONTHS[mon], int(d), q, int(y) if y else None))
    for d, mon in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b", s):
        around(_latest(MONTHS[mon], int(d), q, None))
    if not out:  # a bare month, only when no day was given; "may" needs a preposition
        for pre, mon, y in re.findall(rf"\b(in|during|of|early|late|mid|since|from|until|by|last)?\s*-?({_MON})\b"
                                      rf"(?:\s+(\d{{4}}))?", s):
            if not pre and (mon == "may" or len(mon) <= 4):  # "May I ...", "mar", "dec" are words too
                continue
            start = _latest(MONTHS[mon], None, q, int(y) if y else None)
            out.append(_month(start.year, start.month))
    for n, u in re.findall(rf"\b({_NUM})\s+(day|week|month|year)s?\s+ago\b", s):
        k = NUMS.get(n) or int(n)
        around(q - timedelta(days=k * UNIT[u]), {"day": 1, "week": 3, "month": 15, "year": 183}[u])
    for n, u in re.findall(rf"\b(?:past|last|previous)\s+({_NUM})\s+(day|week|month|year)s?\b", s):
        out.append((q - timedelta(days=(NUMS.get(n) or int(n)) * UNIT[u]), q))
    if re.search(r"\byesterday\b|\blast night\b", s):
        around(q - one)
    if re.search(r"\btoday\b|\btonight\b|\bthis morning\b", s):
        around(q)
    for w, u in re.findall(r"\b(last|this|past|previous)\s+(week(?:end)?|month|year)\b", s):
        if u == "month":
            prev = q.replace(day=1) - one
            out.append(_month(prev.year, prev.month) if w in ("last", "previous") else (q.replace(day=1), q))
        elif u == "year":
            out.append((date(q.year - 1, 1, 1), date(q.year - 1, 12, 31)) if w in ("last", "previous")
                       else (date(q.year, 1, 1), q))
        else:
            out.append((q - timedelta(days=14 if w in ("last", "previous") else 7), q))
    for _, wd in re.findall(rf"\b(last|this|on|past)\s+({'|'.join(WEEKDAYS)})\b", s):
        back = (q.weekday() - WEEKDAYS.index(wd)) % 7 or 7
        around(q - timedelta(days=back))
    return out


def _self_check() -> None:
    q = date(2023, 5, 30)  # a Tuesday
    inside = lambda text, d: any(a <= d <= b for a, b in parse_windows(text, q))  # noqa: E731
    assert inside("What did I do last Saturday?", date(2023, 5, 27))
    assert inside("Where did I go two weeks ago?", date(2023, 5, 16))
    assert inside("What did I buy in March?", date(2023, 3, 15))
    assert not inside("What did I buy in March?", date(2023, 4, 15))
    assert inside("Who did I meet on 4/15?", date(2023, 4, 15))
    assert inside("What happened on December 3rd?", date(2022, 12, 3))
    assert inside("What did I cook last month?", date(2023, 4, 10))
    assert inside("Which book did I finish 3 days ago?", date(2023, 5, 27))
    assert not parse_windows("May I know how many days passed between my trip and the concert?", q)
    assert not parse_windows("Which did I do first, the hike or the museum visit?", q)
    assert not parse_windows("How many days ago did I attend the workshop?", q)


# ---------------------------------------------------------------- scoring

def tok_counter():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
        return (lambda t: len(enc.encode(t, disallowed_special=()))), "tiktoken o200k_base"
    except Exception as e:  # noqa: BLE001 - fall back as the brief allows
        print(f"tiktoken unavailable ({type(e).__name__}); counting chars/4", flush=True)
        return (lambda t: len(t) / 4), "chars/4 (tiktoken unavailable)"


def measure(ranked: list[int], ev: set[int], tok) -> dict[str, float]:
    """Evidence metrics, tokens of the top 10, tokens of the shortest prefix holding every chunk in ``ev``."""
    t10 = set(ranked[:10])
    pos = {j: p for p, j in enumerate(ranked)}
    cover = (sum(tok(j) for j in ranked[: max(pos[e] for e in ev) + 1]) if ev <= pos.keys() else float("nan"))
    return {"ev_hit@10": float(bool(t10 & ev)), "ev_all@10": float(ev <= t10), "ev_all@50": float(ev <= set(ranked[:50])),
            "tok@10": float(sum(tok(j) for j in ranked[:10])), "cover": float(cover)}


def measure_ku(ranked: list[int], ev: set[int], cur: set[int], stale: set[int], tok) -> dict[str, float]:
    """``measure`` plus current evidence in the top 10 and whether it outranks every stale chunk."""
    x = measure(ranked, ev, tok)
    pos = {j: q for q, j in enumerate(ranked)}
    x["current@10"] = float(bool(cur & set(ranked[:10])))
    best = min((pos[c] for c in cur if c in pos), default=None)
    x["outranks"] = float(best is not None and all(pos.get(s, K) > best for s in stale)) if stale else np.nan
    x["cover"] = measure(ranked, cur, tok)["cover"]  # tokens to reach the current evidence
    return x


def heldout(per: dict, metric: str, n: int) -> tuple[list, dict]:
    """Pick the parameter on one half (interleaved), score it on the other, both ways."""
    held: dict[str, np.ndarray] = {}
    picks = []
    for fold in (0, 1):
        tr, te = np.arange(n) % 2 != fold, np.arange(n) % 2 == fold
        p = max(per, key=lambda p: (np.nanmean(per[p][metric][tr]), -p))
        picks.append(p)
        for m, v in per[p].items():
            held.setdefault(m, np.empty(n))[te] = v[te]
    return picks, held


def ci(a: np.ndarray, b: np.ndarray) -> str:
    """Paired mean difference and 95% interval (1.96 SE) over the questions where both are defined."""
    d = (a - b)[~np.isnan(a - b)]
    return f"{d.mean():+.3f} ±{1.96 * d.std(ddof=1) / np.sqrt(len(d)):.3f}"


def rows_vs(arms: dict[str, dict], base: str, cols: tuple, ci_cols: tuple) -> tuple[list[dict], int]:
    """One row per arm; cover tokens on the questions every arm covers (n returned)."""
    common = np.all([~np.isnan(a["cover"]) for a in arms.values()], axis=0)
    out = []
    for name, a in arms.items():
        row = {"arm": name, **{c: float(np.nanmean(a[c])) for c in cols}}
        for c in ci_cols:
            row[f"Δ{c} vs base"] = ci(a[c], arms[base][c]) if name != base else ""
        row["tok@10"] = float(a["tok@10"].mean())
        row["cover tok"] = float(a["cover"][common].mean())
        row["Δcover tok"] = ci(a["cover"][common], arms[base]["cover"][common]) if name != base else ""
        out.append(row)
    return out, int(common.sum())


def score(args) -> int:
    _self_check()
    data = Data()
    base = baselines(data)
    from tests.eval.design.stack.audit_fusion import lin_top
    from tests.eval.design.stack.score import gold, mm
    tok_of, tok_name = tok_counter()
    n120 = data.n120
    md: list[str] = []

    def show(title: str, rows, note: str = "") -> None:
        md.append(f"\n### {title}\n\n{note}{table(rows) if isinstance(rows, list) else rows}")
        print(md[-1], flush=True)

    @lru_cache(maxsize=None)
    def count(h: str) -> float:
        return tok_of(data.text[h])

    def tk(r):
        return lambda j: count(r["hashes"][j])

    def stack(ms: list[dict]) -> dict[str, np.ndarray]:
        return {m: np.array([x[m] for x in ms]) for m in ms[0]}

    pools = [dict(map(tuple, b["pool"])) for b in base]
    bl = stack([measure(rank(p), set(r["evidence"]), tk(r)) for p, r in zip(pools, data.qs)])
    for i, (p, r) in enumerate(zip(pools[:n120], data.qs)):  # measure() agrees with the ruler's gold()
        g = gold(np.array(rank(p))[None], [{"evidence": r["evidence"], "gold": r["gold"]}], r["sids"])
        assert all(g[m][0] == bl[m][i] for m in ("ev_hit@10", "ev_all@10", "ev_all@50"))
    assert round(bl["ev_hit@10"][:n120].mean(), 3) == 0.900, bl["ev_hit@10"][:n120].mean()
    types = np.array([r["type"] for r in data.qs])
    show("0. Sample and baseline", [
        {"set": name, "n": int(sel.sum()), **{m: float(bl[m][sel].mean()) for m in ("ev_hit@10", "ev_all@10",
                                                                                   "ev_all@50", "tok@10")},
         "cover tok (n)": f"{np.nanmean(bl['cover'][sel]):.0f} ({int((~np.isnan(bl['cover'][sel])).sum())})"}
        for name, sel in (("ruler 120", np.arange(len(types)) < n120), ("added", np.arange(len(types)) >= n120),
                          *((t, types == t) for t in TYPES), ("all", np.ones(len(types), bool)))],
        f"Tokens: {tok_name}, chunk text only. Baseline = min-max hybrid w=0.7, top 50; reproduces the ruler's "
        f"0.900 ev_hit@10 on its 120 (asserted).\n\n")

    # ---- test 1
    tpath = OUT / "tokens.jsonl"
    if tpath.exists():
        tr = {r["qid"]: r for r in lines(tpath)}
        idx = [i for i, r in enumerate(data.qs) if r["qid"] in tr]
        t1: dict[str, list] = {}
        for i in idx:
            r, t = data.qs[i], tr[data.qs[i]["qid"]]
            c = np.array(t["cands"])
            assert c.tolist() == rank(pools[i])
            h = np.array([pools[i][j] for j in c])
            ev = set(r["evidence"])
            t1.setdefault("baseline", []).append(measure(c.tolist(), ev, tk(r)))
            for a in ("f32", "q4", "pool20"):
                s = np.array(t[a])
                t1.setdefault(f"MaxSim {a}", []).append(measure(c[np.argsort(-s, kind="stable")].tolist(), ev, tk(r)))
                for al in ALPHAS:
                    f = (1 - al) * mm(h) + al * mm(s)
                    t1.setdefault(f"{a} fused a={al}", []).append(
                        measure(c[np.argsort(-f, kind="stable")].tolist(), ev, tk(r)))
        t1 = {k: stack(v) for k, v in t1.items()}
        nq = len(idx)
        sel120 = np.array(idx) < n120
        for title, sel in ((f"all {nq} questions", np.ones(nq, bool)), ("ruler 120 only", sel120)):
            arms = {"baseline": {m: v[sel] for m, v in t1["baseline"].items()}}
            for a in ("f32", "q4", "pool20"):
                arms[f"MaxSim {a}"] = {m: v[sel] for m, v in t1[f"MaxSim {a}"].items()}
                picks, held = heldout({al: {m: v[sel] for m, v in t1[f"{a} fused a={al}"].items()} for al in ALPHAS},
                                      "ev_all@10", int(sel.sum()))
                arms[f"{a} fused, a held-out ({picks[0]}, {picks[1]})"] = held
            rows, nc = rows_vs(arms, "baseline", ("ev_hit@10", "ev_all@10", "ev_all@50"), ("ev_hit@10", "ev_all@10"))
            show(f"1. Token-level rerank of the baseline top 50, {title}", rows,
                 f"MaxSim = sum over query tokens of the best candidate token (cosine). Fused = (1-a)·minmax(hybrid) + "
                 f"a·minmax(MaxSim) over the 50, a in {ALPHAS} picked on ev_all@10 on one half, scored on the other. "
                 f"ev_all@50 cannot move (same 50). cover tok on the {nc} questions every arm covers within 50.\n\n")
        ntok = np.concatenate([tr[data.qs[i]["qid"]]["ntok"] for i in idx])
        npool = np.concatenate([tr[data.qs[i]["qid"]]["npool"] for i in idx])
        ms = {a: np.array([tr[data.qs[i]["qid"]]["ms"][a] for i in idx]) for a in ("f32", "q4", "pool20")}
        qtok = np.array([tr[data.qs[i]["qid"]]["qtok"] for i in idx])
        show("1b. Storage and MaxSim CPU time (numpy, one thread; not a native number)", [
            {"arm": "single vector (today)", "bytes/chunk": 768 * 4.0, "x single vector": 1.0},
            {"arm": "f32 tokens", "tokens/chunk": float(ntok.mean()), "bytes/chunk": float(ntok.mean() * 768 * 4),
             "x single vector": float(ntok.mean() / 1), "MaxSim 50 cands p50 ms": float(np.median(ms["f32"])),
             "p95 ms": float(np.percentile(ms["f32"], 95))},
            {"arm": "4-bit tokens (fp16 min+step)", "tokens/chunk": float(ntok.mean()),
             "bytes/chunk": float(ntok.mean() * (384 + 4)), "x single vector": float(ntok.mean() * 388 / 3072),
             "MaxSim 50 cands p50 ms": float(np.median(ms["q4"])), "p95 ms": float(np.percentile(ms["q4"], 95))},
            {"arm": "pooled to 20% (f32)", "tokens/chunk": float(npool.mean()),
             "bytes/chunk": float(npool.mean() * 768 * 4), "x single vector": float(npool.mean()),
             "MaxSim 50 cands p50 ms": float(np.median(ms["pool20"])),
             "p95 ms": float(np.percentile(ms["pool20"], 95))}],
             f"Token counts exclude special and prefix tokens; query tokens mean {qtok.mean():.0f}. 4-bit time "
             f"includes dequantising the 50 candidates. Median of 7 runs per question. Model forward pass not "
             f"included.\n\n")

    # ---- test 2
    ku = [i for i, r in enumerate(data.qs) if r["type"] == "knowledge-update"]
    t2: dict = {}
    multi = []
    for i in ku:
        r, p = data.qs[i], pools[i]
        # full timestamp in days: 3 questions have evidence sessions on one day at different times
        sd = [day(t).toordinal() + int(t[-5:-3]) / 24 + int(t[-2:]) / 1440 for t in (r["sdates"][s] for s in r["sids"])]
        ev = r["evidence"]
        latest = max(sd[e] for e in ev)
        cur, stale = {e for e in ev if sd[e] == latest}, {e for e in ev if sd[e] < latest}
        multi.append(bool(stale))
        lo, span = min(sd), max(1e-9, max(sd) - min(sd))

        m2 = partial(measure_ku, cur=cur, stale=stale, tok=tk(r))
        t2.setdefault("baseline", []).append(m2(rank(p), set(ev)))
        for st in STRENGTHS:
            t2.setdefault(st, []).append(m2(rank({j: v + st * (sd[j] - lo) / span for j, v in p.items()}), set(ev)))
        t2.setdefault("oracle", []).append(m2(rank({j: v for j, v in p.items() if j not in stale}), cur))
    t2 = {k: stack(v) for k, v in t2.items()}
    picks, held = heldout({st: t2[st] for st in STRENGTHS}, "outranks", len(ku))
    arms = {"baseline": t2["baseline"], **{f"recency s={st} (in-sample)": t2[st] for st in STRENGTHS},
            f"recency, s held-out ({picks[0]}, {picks[1]})": held, "oracle supersession": t2["oracle"]}
    rows, nc = rows_vs(arms, "baseline", ("ev_hit@10", "ev_all@10", "ev_all@50", "current@10", "outranks"),
                       ("current@10", "outranks"))
    show(f"2. Facts that change: {len(ku)} knowledge-update questions ({sum(multi)} with evidence at 2+ session times)", rows,
         f"current = evidence chunks in the latest evidence session (date and time); stale = earlier evidence. outranks = share "
         f"of the {sum(multi)} questions with stale evidence where the best current chunk ranks above every stale chunk "
         f"(stale outside the top 50 counts as below). Recency adds s·(session date, min-max over the haystack) to the "
         f"fused score of every candidate in the hybrid pool; s in {STRENGTHS} picked on outranks on one half, scored "
         f"on the other. Oracle drops stale evidence from the pool, so its ev_* use current evidence only. cover tok = "
         f"tokens to reach the current evidence, on the {nc} questions every arm covers.\n\n")

    # ---- test 3
    trq = [i for i, r in enumerate(data.qs) if r["type"] == "temporal-reasoning"]
    t3: dict = {}
    parsed, nonempty, ev_in = [], 0, 0
    examples = []
    for i in trq:
        r, p, bq = data.qs[i], pools[i], base[i]
        win = parse_windows(r["q"], r["qdate"])
        sd = [day(r["sdates"][s]) for s in r["sids"]]
        inw = np.array([any(a <= x <= b for a, b in win) for x in sd])
        parsed.append(bool(win))
        if win and len(examples) < 8:
            examples.append(f"- `{r['q'][:110]}` ({r['qdate']}) -> "
                            + ", ".join(f"{a}..{b}" for a, b in win[:3]))
        nonempty += bool(inw.any())
        ev_in += bool(inw[r["evidence"]].any())
        ev = set(r["evidence"])
        t3.setdefault("baseline", []).append(measure(rank(p), ev, tk(r)))
        for st in STRENGTHS:
            t3.setdefault(st, []).append(measure(rank({j: v + st * inw[j] for j, v in p.items()}), ev, tk(r)))
        if inw.any():
            sub = np.flatnonzero(inw)
            ranked = sub[lin_top(np.array(bq["d"], np.float32)[sub], np.array(bq["b"], np.float32)[sub], W)].tolist()
        else:
            ranked = rank(p)
        t3.setdefault("filter", []).append(measure(ranked, ev, tk(r)))
    t3 = {k: stack(v) for k, v in t3.items()}
    parsed = np.array(parsed)
    picks, held = heldout({st: t3[st] for st in STRENGTHS}, "ev_all@10", len(trq))
    for title, sel in ((f"all {len(trq)} temporal-reasoning questions", np.ones(len(trq), bool)),
                       (f"the {int(parsed.sum())} questions that parse", parsed)):
        arms = {"baseline": t3["baseline"], **{f"boost s={st} (in-sample)": t3[st] for st in STRENGTHS},
                f"boost, s held-out ({picks[0]}, {picks[1]})": held, "hard filter (fallback)": t3["filter"]}
        arms = {k: {m: v[sel] for m, v in a.items()} for k, a in arms.items()}
        rows, nc = rows_vs(arms, "baseline", ("ev_hit@10", "ev_all@10", "ev_all@50"), ("ev_hit@10", "ev_all@10"))
        show(f"3. Time channel, {title}", rows,
             f"Parsed: {int(parsed.sum())} of {len(trq)}; window holds any haystack session: {nonempty}; window holds "
             f"an evidence session: {ev_in}. Boost adds s to the fused score of in-window candidates in the hybrid "
             f"pool; s in {STRENGTHS} picked on ev_all@10 over all temporal questions on one half, scored on the "
             f"other. Hard filter = the same hybrid over in-window chunks only. cover tok on the {nc} questions every "
             f"arm covers.\n\n")
    show("3b. Parsed examples", "\n".join(examples) + "\n")
    (OUT / "design_tests.md").write_text("\n".join(md) + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prep", "embed", "tokens", "score", "check"))
    ap.add_argument("--data", type=Path)
    ap.add_argument("--max-new", type=int, default=150_000)
    args = ap.parse_args(argv)
    if args.phase == "check":
        _self_check()
        print("parser self-check ok")
        return 0
    return {"prep": prep, "embed": embed, "tokens": tokens, "score": score}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
