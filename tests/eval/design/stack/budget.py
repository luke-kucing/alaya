"""Memory and disk budget of the retrieval server on the single-user ruler (#389; retrieval only, no LLM).

A (RAM): does a 4-bit embedder cost retrieval against 8-bit? Documents and queries embedded with the GGUF Q8_0
(ggml-org, the only GGUF with the projection head) and its Q4_K_M requantization through llama-server, scored
against the cached fp32 vectors on the same questions (dense and the ruler's hybrid).

B (disk): gain of a MaxSim rerank of the baseline top 50 against bytes per chunk, for embeddinggemma's own token
states (bits, Ward pooling, PCA / random projection) and for separate small late-interaction models.

Baseline and questions are ``design_tests.py``'s: hybrid min-max, vector weight 0.7, top 50; the ruler's 120 then
148 added knowledge-update / temporal-reasoning questions, each against its own LongMemEval-M haystack.

Phases, all under ``$WORK/budget`` (``$WORK/single`` and ``$WORK/design`` are read, never written):

- ``gguf --variant q8|q4km --probe``: parity gate, rate on 1,000 random chunks, RSS and footprint (Metal and CPU).
- ``gguf --variant q8|q4km [--questions N]``: queries and the questions' unique chunks, in resumable slabs.
- ``score-a``: tables for A.
- ``states``: own token states (f16) of the top-50 candidates and the query, per question, gated against the
  scores in ``$WORK/design/tokens.jsonl``; plus a held-out sample of chunks outside every haystack.
- ``colbert --model mxbai|small``: the same for a late-interaction model through fastembed.
- ``score-b``: the grid and the per-budget picks.

    W=/Users/malas/.local/share/alaya-design
    ALAYA_DESIGN_WORK=$W HF_HUB_OFFLINE=1 uv run --no-sync --with bm25s --with PyStemmer --with scipy \
      --with tiktoken python -I tests/eval/design/stack/budget.py gguf --variant q8 --probe
"""
from __future__ import annotations

import os

for _v in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # numpy single-thread for the MaxSim timing; must precede the numpy import

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))  # run with python -I: the repo root is not on sys.path

import numpy as np  # noqa: E402

from tests.eval.design.common import WORK, append_jsonl, rss_mb, table  # noqa: E402
from tests.eval.design.stack import design_tests as dt  # noqa: E402
from tests.eval.design.stack import single_user as su  # noqa: E402

OUT = WORK / "budget"
GGUF = {"q8": "ggml-org/embeddinggemma-300M-GGUF:embeddinggemma-300M-Q8_0.gguf",
        "q4km": "local:eg300m-rq-Q4_K_M.gguf"}  # llama-quantize --allow-requantize Q8_0 -> Q4_K_M, $WORK/models
COLBERT = {"mxbai": "mixedbread-ai/mxbai-edge-colbert-v0-17m", "small": "answerdotai/answerai-colbert-small-v1"}
SLAB = 4096
KEEPS = (1.0, 0.5, 0.2, 0.1)
DIMS = (256, 128, 64)
BITS = (16, 4, 2, 1)
BUDGETS = (4096, 8192, 16384)
lines = dt.lines


def questions() -> list[dict]:
    return [*lines(su.OUT / "questions.jsonl"), *lines(dt.OUT / "questions.jsonl")]


def footprint_mb(pid: int) -> float:
    """macOS phys_footprint (dirty + compressed memory, incl. Metal/IOKit buffers; excludes clean mmapped pages)."""
    out = subprocess.run(["footprint", "-f", "bytes", "-p", str(pid)], capture_output=True, text=True).stdout
    m = re.search(r"Footprint: (\d+) B", out)
    return int(m.group(1)) / 2**20 if m else float("nan")


# ---------------------------------------------------------------- A: GGUF embedder

def gguf(args) -> int:
    from alaya.index.embedder import _length_batches  # production's length-bounded batching
    from tests.eval.design.stack.embed import Llama, norm

    qs = questions()
    sel = qs[: args.questions or None]
    hashes = list(dict.fromkeys(h for r in sel for h in r["hashes"]))
    text: dict[str, str] = {}
    cached: dict[str, int] = {}
    for p in (su.OUT / "chunks.jsonl", dt.OUT / "chunks.jsonl"):
        for c in lines(p):
            text.setdefault(c["h"], c["text"])
            if c["cache"] is not None:
                cached.setdefault(c["h"], c["cache"])
    t0 = time.perf_counter()
    em = Llama(GGUF[args.variant], ngl=args.ngl)
    load_s = time.perf_counter() - t0
    pid = em.p.pid
    mem = {"rss_load_mb": rss_mb(pid), "fp_load_mb": footprint_mb(pid), "load_s": load_s}

    def emb(texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), 768), np.float32)
        for idx in _length_batches(texts):
            out[idx] = norm(em([texts[j] for j in idx]))
        return out

    # parity: cached fp32 chunk vectors and the ruler's first 8 query vectors
    base = np.load(su.CACHE / "vecs" / "base.npy", mmap_mode="r")
    old = sorted(h for h in hashes if h in cached)[:64]
    cos = (emb([dt.GD + text[h] for h in old]) * base[[cached[h] for h in old]]).sum(1)
    qcos = (emb([dt.GQ + r["q"] for r in qs[:8]]) * np.load(su.OUT / "vecs" / "q.npy")[:8]).sum(1)
    print(f"parity {args.variant} ngl={args.ngl}: {len(old)} chunks cos min/mean {cos.min():.4f}/{cos.mean():.4f}; "
          f"8 queries {qcos.min():.4f}/{qcos.mean():.4f}", flush=True)
    assert cos.min() > 0.9 and qcos.min() > 0.9, "not today's vector space (missing projection head?)"

    if args.probe:
        pick = random.Random(0).sample(hashes, 1000)
        t = time.perf_counter()
        emb([dt.GD + text[h] for h in pick])
        rate = len(pick) / (time.perf_counter() - t)
        row = {"variant": args.variant, "ngl": args.ngl, **mem, "rss_after_mb": rss_mb(pid),
               "fp_after_mb": footprint_mb(pid), "chunks_per_s": rate, "chunks": len(hashes),
               "eta_min": len(hashes) / rate / 60, "doc_cos_min": float(cos.min()), "doc_cos_mean": float(cos.mean())}
        append_jsonl(OUT / "mem.jsonl", row)
        print(json.dumps(row), flush=True)
        em.close()
        return 0

    d = OUT / "vecs" / args.variant
    d.mkdir(parents=True, exist_ok=True)
    order = d / "hashes.txt"
    if order.exists():
        assert order.read_text().split() == hashes, "different question set than the slabs on disk"
    else:
        order.write_text("\n".join(hashes) + "\n")
    np.save(d / "q.npy", emb([dt.GQ + r["q"] for r in qs]))
    t0, done = time.perf_counter(), 0
    for s, lo in enumerate(range(0, len(hashes), SLAB)):
        path = d / f"new_{s:04d}.npy"
        if path.exists():
            continue
        part = hashes[lo: lo + SLAB]
        np.save(path.with_suffix(".tmp.npy"), emb([dt.GD + text[h] for h in part]))
        path.with_suffix(".tmp.npy").rename(path)
        done += len(part)
        rate = done / (time.perf_counter() - t0)
        print(f"{lo + len(part)}/{len(hashes)} {rate:.1f} chunks/s, ETA {(len(hashes) - lo - len(part)) / rate / 60:.0f}"
              f" min", flush=True)
    em.close()
    print(f"embedded {done} chunks in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


def score_a(args) -> int:
    from tests.eval.design.stack.audit_fusion import lin_top, top
    data = dt.Data()
    base = dt.baselines(data)
    arms: dict[str, dict] = {}
    nq = None
    for v in GGUF:
        d = OUT / "vecs" / v
        if not (d / "hashes.txt").exists():
            continue
        hs = (d / "hashes.txt").read_text().split()
        slabs = sorted(p for p in d.glob("new_*.npy") if ".tmp" not in p.name)
        if sum(len(np.load(p, mmap_mode="r")) for p in slabs) != len(hs):
            print(f"{v}: not finished, skipped", flush=True)
            continue
        cover = set(hs)
        n = next((i for i, r in enumerate(data.qs) if not set(r["hashes"]) <= cover), len(data.qs))
        nq = n if nq is None else min(nq, n)
        arms[v] = {"vec": np.concatenate([np.load(p) for p in slabs]), "row": {h: i for i, h in enumerate(hs)},
                   "q": np.load(d / "q.npy")}
    assert arms, "no finished gguf variant"
    qs = data.qs[:nq]
    res: dict[str, dict[str, list]] = {}
    drift: dict[str, list] = {}

    def add(name, ranked, ev):
        m = dt.measure(list(map(int, ranked)), ev, lambda j: 0.0)
        for k in ("ev_hit@10", "ev_all@10", "ev_all@50"):
            res.setdefault(name, {}).setdefault(k, []).append(m[k])

    for i, r in enumerate(qs):
        ev = set(r["evidence"])
        b = np.array(base[i]["b"], np.float32)
        d32 = (data.vecs(r) @ data.qv[i]).astype(np.float32)
        top32 = {"dense": top(d32)[:10], "hybrid": lin_top(d32, b, dt.W)[:10]}
        add("fp32 dense", top(d32), ev)
        add("fp32 hybrid", lin_top(d32, b, dt.W), ev)
        for v, a in arms.items():
            cv = a["vec"][[a["row"][h] for h in r["hashes"]]]
            dv = (cv @ a["q"][i]).astype(np.float32)
            for mode, ranked in (("dense", top(dv)), ("hybrid", lin_top(dv, b, dt.W))):
                add(f"{v} {mode}", ranked, ev)
                drift.setdefault(f"{v} {mode} ov10", []).append(len(set(ranked[:10]) & set(top32[mode])) / 10)
            drift.setdefault(f"{v} doc cos", []).append(float((cv * data.vecs(r)).sum(1).mean()))
            drift.setdefault(f"{v} q cos", []).append(float(a["q"][i] @ data.qv[i]))
    res = {k: {m: np.array(x) for m, x in g.items()} for k, g in res.items()}
    if nq >= data.n120:
        assert round(res["fp32 hybrid"]["ev_hit@10"][: data.n120].mean(), 3) == 0.900
    rows = []
    for mode in ("dense", "hybrid"):
        f = res[f"fp32 {mode}"]
        for v in ("fp32", *arms):
            g = res[f"{v} {mode}"]
            row = {"arm": f"{v} {mode}", **{m: float(g[m].mean()) for m in g}}
            if v != "fp32":
                row.update({f"Δ{m} vs fp32": dt.ci(g[m], f[m]) for m in g})
                row["top-10 overlap with fp32"] = float(np.mean(drift[f"{v} {mode} ov10"]))
                if v == "q4km" and "q8" in arms:
                    row.update({f"Δ{m} vs q8": dt.ci(g[m], res[f"q8 {mode}"][m]) for m in g})
            rows.append(row)
    md = [f"### A1. GGUF embedder vs cached fp32, {nq} questions (each its own haystack)\n\n"
          f"Both sides embedded by the variant; hybrid = min-max w=0.7 over each list's top 50 with the same BM25. "
          f"Paired 95% intervals.\n\n{table(rows)}",
          "### A2. Vector drift against fp32\n\n" + table(
              [{"variant": v, "doc cos (mean over haystack chunks)": float(np.mean(drift[f"{v} doc cos"])),
                "query cos (mean)": float(np.mean(drift[f"{v} q cos"])),
                "query cos (min)": float(np.min(drift[f"{v} q cos"]))} for v in arms])]
    if (OUT / "mem.jsonl").exists():
        md.append("### A3. Loaded model memory (llama-server process; machine under load)\n\n" + table(
            [{k: r[k] for k in ("variant", "ngl", "load_s", "rss_load_mb", "fp_load_mb", "rss_after_mb",
                                "fp_after_mb", "chunks_per_s")} for r in lines(OUT / "mem.jsonl")]))
    text = "\n\n".join(md) + "\n"
    (OUT / "score_a.md").write_text(text)
    print(text, flush=True)
    return 0


# ---------------------------------------------------------------- B: token states

def candidates(data: dt.Data) -> list[list[int]]:
    return [dt.rank(dict(map(tuple, b["pool"]))) for b in dt.baselines(data)]


def heldout_texts(data: dt.Data, n: int = 500) -> list[str]:
    """Chunks of the pooled S corpus that sit in no question's haystack (PCA / quantizer fit only)."""
    used = {h for r in data.qs for h in r["hashes"]}
    pool = [t for t in (json.loads(x)["text"] for x in (su.CACHE / "corpus.jsonl").read_text().splitlines())
            if su.sha(t) not in used]
    return random.Random(0).sample(pool, n)


def save_states(d: Path, qid: str, docs: list[np.ndarray], q: np.ndarray) -> None:
    np.save(d / f"{qid}.d.npy", np.concatenate(docs).astype(np.float16))
    np.save(d / f"{qid}.q.npy", q.astype(np.float32))
    append_jsonl(d / "index.jsonl", {"qid": qid, "ntok": [len(x) for x in docs]})


def states(args) -> int:
    from tests.eval.design.stack.embed import Ort
    ort = Ort("onnx-community/embeddinggemma-300m-ONNX:onnx/model.onnx")  # the file fastembed serves production
    ort.tok.no_padding()
    data = dt.Data()
    d = OUT / "states" / "own"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "heldout.npy").exists():
        toks, _ = dt.token_states(ort, heldout_texts(data), dt.GD)
        np.save(d / "heldout.npy", np.concatenate(toks).astype(np.float16))
    old = {r["qid"]: r for r in lines(dt.OUT / "tokens.jsonl")}
    done = {r["qid"] for r in lines(d / "index.jsonl")} if (d / "index.jsonl").exists() else set()
    worst, t0 = 0.0, time.perf_counter()
    for i, (r, cands) in enumerate(zip(data.qs, candidates(data))):
        if r["qid"] in done:
            continue
        o = old[r["qid"]]
        assert o["cands"] == cands
        docs, _ = dt.token_states(ort, [data.text[r["hashes"][j]] for j in cands], dt.GD)
        (qt,), _ = dt.token_states(ort, [r["q"]], dt.GQ)
        s = dt.maxsim(qt, np.concatenate(docs), np.cumsum([0] + [len(x) for x in docs[:-1]]))
        worst = max(worst, float(np.abs(s - np.array(o["f32"])).max()))
        assert worst < 1e-3, f"{r['qid']}: token states differ from design_tests' ({worst})"
        save_states(d, r["qid"], docs, qt)
        if i % 20 == 0:
            print(f"{i + 1}/{len(data.qs)} {time.perf_counter() - t0:.0f} s, max |Δ f32 MaxSim| {worst:.2e}", flush=True)
    print(f"states done in {time.perf_counter() - t0:.0f} s; max |Δ f32 MaxSim| vs tokens.jsonl {worst:.2e}")
    return 0


def colbert(args) -> int:
    from fastembed import LateInteractionTextEmbedding
    name = COLBERT[args.model]
    t0 = time.perf_counter()
    m = LateInteractionTextEmbedding(name, cache_dir=os.environ.get("FASTEMBED_CACHE_PATH"))
    list(m.embed(["warm up"]))  # the tokenizers load lazily
    load_s = time.perf_counter() - t0
    tok = m.model.tokenizer
    info = {"model": name, "load_s": load_s, "doc_trunc": (tok.truncation or {}).get("max_length"),
            "files_mb": sum(f.stat().st_size for f in Path(m.model._model_dir).glob("*") if f.is_file()) / 1e6}
    data = dt.Data()
    d = OUT / "states" / args.model
    d.mkdir(parents=True, exist_ok=True)

    def unit(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    if not (d / "heldout.npy").exists():
        np.save(d / "heldout.npy", np.concatenate([unit(x) for x in m.embed(heldout_texts(data), batch_size=16)])
                .astype(np.float16))
    qs = [r["q"] for r in data.qs]
    for q in qs[:3]:
        list(m.query_embed([q]))
    lat = []
    for q in qs:
        t = time.perf_counter()
        list(m.query_embed([q]))
        lat.append((time.perf_counter() - t) * 1e3)
    info |= {"q_p50_ms": float(np.median(lat)), "q_p95_ms": float(np.percentile(lat, 95))}
    done = {r["qid"] for r in lines(d / "index.jsonl")} if (d / "index.jsonl").exists() else set()
    longest, t0 = 0, time.perf_counter()
    for r, cands in zip(data.qs, candidates(data)):
        if r["qid"] in done:
            continue
        texts = [data.text[r["hashes"][j]] for j in cands]
        docs = [unit(x) for x in m.embed(texts, batch_size=16)]
        longest = max(longest, max(len(x) for x in docs))
        (qt,) = [unit(x) for x in m.query_embed([r["q"]])]
        save_states(d, r["qid"], docs, qt)
    info |= {"embed_s": time.perf_counter() - t0, "longest_doc_tokens": longest}
    (d / "info.json").write_text(json.dumps(info))
    print(json.dumps(info), flush=True)
    return 0


# ---------------------------------------------------------------- B: scoring

def lloyd_max(bits: int, n: int = 400_000, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Lloyd-Max levels and thresholds for a standard normal (empirical, seed 0)."""
    x = np.sort(np.random.default_rng(0).standard_normal(n))
    lv = np.quantile(x, (np.arange(2**bits) + 0.5) / 2**bits)
    for _ in range(iters):
        th = (lv[1:] + lv[:-1]) / 2
        lab = np.searchsorted(th, x)
        lv = np.array([x[lab == k].mean() for k in range(2**bits)])
    return lv, (lv[1:] + lv[:-1]) / 2


class Space:
    """Projection of unit token vectors (none / centred PCA / Gaussian random) plus per-dimension quantizer stats."""

    def __init__(self, kind: str, held: np.ndarray, k: int | None = None):
        self.kind, self.k = kind, k or held.shape[1]
        if kind == "pca":
            self.mu = held.mean(0)
            w, v = np.linalg.eigh(np.cov(held - self.mu, rowvar=False))
            self.P = v[:, np.argsort(-w)[:k]].astype(np.float32)
            self.var = float(w[np.argsort(-w)[:k]].sum() / w.sum())
        elif kind == "rp":
            self.P = (np.random.default_rng(0).standard_normal((held.shape[1], k)) / math.sqrt(k)).astype(np.float32)
        y = self(held)
        self.m, self.s = y.mean(0), np.maximum(y.std(0), 1e-6)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "native":
            return x
        y = (x - self.mu) @ self.P if self.kind == "pca" else x @ self.P
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)

    def quant(self, y: np.ndarray, bits: int) -> np.ndarray:
        """Decoded vectors after per-dimension standardised Lloyd-Max scalar quantization (stats stored once)."""
        if bits == 16:
            return y.astype(np.float16).astype(np.float32)
        lv, th = CODEBOOK[bits]
        return (lv[np.searchsorted(th, (y - self.m) / self.s)] * self.s + self.m).astype(np.float32)


CODEBOOK: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def pool_labels(x: np.ndarray) -> dict[float, np.ndarray | None]:
    """``design_tests.pool_tokens``'s Ward clusters, one linkage for every keep ratio (None = unpooled)."""
    from scipy.cluster.hierarchy import fcluster, linkage
    z = linkage(x, "ward") if len(x) > 2 else None
    out: dict[float, np.ndarray | None] = {}
    for keep in KEEPS:
        k = max(1, math.ceil(keep * len(x)))
        out[keep] = None if z is None or k >= len(x) else fcluster(z, k, "maxclust")
    return out


def pooled(x: np.ndarray, lab: np.ndarray | None) -> np.ndarray:
    if lab is None:
        return x
    m = np.stack([x[lab == c].mean(0) for c in np.unique(lab)])
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def score_b(args) -> int:
    for b in (1, 2, 4):
        CODEBOOK[b] = lloyd_max(b)
    assert abs(CODEBOOK[1][0][1] - 0.798) < 0.01 and abs(CODEBOOK[2][0][3] - 1.510) < 0.02
    data = dt.Data()
    cands = candidates(data)
    tok_of, tok_name = dt.tok_counter()

    @lru_cache(maxsize=None)
    def count(h: str) -> float:
        return tok_of(data.text[h])

    models = [m for m in ("own", *COLBERT) if (OUT / "states" / m / "index.jsonl").exists()]
    spaces: dict[str, dict[str, Space]] = {}
    info: dict[str, dict] = {}
    for m in models:
        d = OUT / "states" / m
        held = np.load(d / "heldout.npy").astype(np.float32)
        held = held[np.random.default_rng(0).choice(len(held), min(len(held), 60_000), replace=False)]
        spaces[m] = {"native": Space("native", held)}
        if m == "own":
            for k in DIMS:
                spaces[m][f"pca{k}"] = Space("pca", held, k)
                spaces[m][f"rp{k}"] = Space("rp", held, k)
        info[m] = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
        idx = {r["qid"]: r for r in lines(d / "index.jsonl")}
        assert all(r["qid"] in idx for r in data.qs), f"{m}: states phase not finished"
        info[m]["idx"] = idx
    n = len(data.qs)
    per: dict[str, dict[str, list]] = {}  # arm -> metric -> per question
    cost: dict[str, dict] = {}  # arm -> bytes per chunk list, read per query list, pages list, ms list
    t0 = time.perf_counter()
    for i, (r, c) in enumerate(zip(data.qs, cands)):
        ev, tk = set(r["evidence"]), (lambda j, r=r: count(r["hashes"][j]))
        c = np.array(c)

        def add(arm: str, s: np.ndarray, ntok: list[int], bpt: float, ms: float, c=c, ev=ev, tk=tk) -> None:
            x = dt.measure(c[np.argsort(-s, kind="stable")].tolist(), ev, tk)
            for k, v in x.items():
                per.setdefault(arm, {}).setdefault(k, []).append(v)
            by = np.array(ntok) * bpt
            g = cost.setdefault(arm, {"bpc": [], "read": [], "pages": [], "ms": []})
            g["bpc"].extend(by.tolist())
            g["read"].append(float(by.sum()))
            g["pages"].append(float(np.ceil(by / 4096).sum() * 4096))
            g["ms"].append(ms)

        add("baseline", -np.arange(len(c), dtype=float), [0] * len(c), 0, 0.0)
        for m in models:
            d = OUT / "states" / m
            nt = info[m]["idx"][r["qid"]]["ntok"]
            flat = np.load(d / f"{r['qid']}.d.npy").astype(np.float32)
            docs = np.split(flat, np.cumsum(nt)[:-1])
            docs = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in docs]
            q = np.load(d / f"{r['qid']}.q.npy")
            labs = [pool_labels(x) for x in docs]
            if m == "own":  # #399 reference arms: f32 and per-token min-max 4-bit (+4 B fp16 min and step)
                st = np.cumsum([0] + nt[:-1])
                add("own f32 (as #399)", dt.maxsim(q, np.concatenate(docs), st), nt, 768 * 4, 0.0)
                codes, lo, step = (np.concatenate(z) for z in zip(*[dt.quant4(x) for x in docs]))
                add("own 4-bit min-max (as #399)", dt.maxsim4(q, codes, lo, step, st), nt, 384 + 4, 0.0)
            for keep in KEEPS:
                pl = [pooled(x, lab[keep]) for x, lab in zip(docs, labs)]
                npl = [len(x) for x in pl]
                st = np.cumsum([0] + npl[:-1])
                cat = np.concatenate(pl)
                for sn, sp in spaces[m].items():
                    y, qy = sp(cat), sp(q)
                    reps = []
                    for _ in range(5):
                        t = time.perf_counter()
                        dt.maxsim(qy, y, st)
                        reps.append((time.perf_counter() - t) * 1e3)
                    ms = float(np.median(reps))
                    for b in BITS:
                        add(f"{m} {sn} {b}b pool{int(keep * 100)}", dt.maxsim(qy, sp.quant(y, b), st), npl,
                            sp.k * b / 8, ms)
        if i % 20 == 0:
            print(f"{i + 1}/{n} {time.perf_counter() - t0:.0f} s", flush=True)
    per = {a: {k: np.array(v) for k, v in g.items()} for a, g in per.items()}
    bl = per["baseline"]
    cover_ok = ~np.isnan(bl["cover"])  # a rerank keeps the same 50, so every arm covers the same questions
    np.savez_compressed(OUT / "score_b.npz", **{f"{a}|{k}": v for a, g in per.items() for k, v in g.items()})

    def row(a: str) -> dict:
        g, cs = per[a], cost[a]
        return {"arm": a, "bytes/chunk": float(np.mean(cs["bpc"])), "ev_all@10": float(g["ev_all@10"].mean()),
                "Δev_all@10": dt.ci(g["ev_all@10"], bl["ev_all@10"]) if a != "baseline" else "",
                "Δev_hit@10": dt.ci(g["ev_hit@10"], bl["ev_hit@10"]) if a != "baseline" else "",
                "cover tok": float(g["cover"][cover_ok].mean()),
                "Δcover tok": dt.ci(g["cover"][cover_ok], bl["cover"][cover_ok]) if a != "baseline" else "",
                "KB read/query": float(np.mean(cs["read"]) / 1024),
                "4K pages KB/query": float(np.mean(cs["pages"]) / 1024),
                "MaxSim p50 ms": float(np.median(cs["ms"])) if cs["ms"][0] else ""}

    md: list[str] = []
    ref = ["baseline", "own f32 (as #399)", "own 4-bit min-max (as #399)", "own native 4b pool100",
           "own native 16b pool20"]
    md.append(f"### B1. Reference arms ({n} questions; #399 measured f32 +0.090 ±0.043, 4-bit +0.086 ±0.042, "
              f"pool20 +0.067 ±0.041 on ev_all@10)\n\n" + table([row(a) for a in ref]))
    arms = sorted((a for a in per if a not in ref[:3]), key=lambda a: np.mean(cost[a]["bpc"]))
    md.append(f"### B2. Every arm, by bytes per chunk ({n} questions; cover tok on the {int(cover_ok.sum())} with "
              f"all evidence in the 50; tokens: {tok_name})\n\n" + table([row(a) for a in arms]))
    # pick per budget on one interleaved half by ev_all@10, report on the other (both ways)
    rows = []
    for cap in BUDGETS:
        ok = [a for a in arms if np.mean(cost[a]["bpc"]) <= cap]
        held = {k: np.empty(n) for k in bl}
        picks = []
        for fold in (0, 1):
            tr, te = np.arange(n) % 2 != fold, np.arange(n) % 2 == fold
            p = max(ok, key=lambda a: (per[a]["ev_all@10"][tr].mean(), -np.mean(cost[a]["bpc"])))
            picks.append(p)
            for k in held:
                held[k][te] = per[p][k][te]
        best = max(ok, key=lambda a: (per[a]["ev_all@10"].mean(), -np.mean(cost[a]["bpc"])))
        rows.append({"budget": f"≤ {cap // 1024} KB", "arms": len(ok), "picked (half A; half B)": "; ".join(picks),
                     "held-out Δev_all@10": dt.ci(held["ev_all@10"], bl["ev_all@10"]),
                     "held-out Δev_hit@10": dt.ci(held["ev_hit@10"], bl["ev_hit@10"]),
                     "in-sample best": best, "its Δev_all@10": dt.ci(per[best]["ev_all@10"], bl["ev_all@10"]),
                     "its bytes/chunk": float(np.mean(cost[best]["bpc"]))})
    md.append("### B3. Best arm per budget (picked on ev_all@10 on one interleaved half, scored on the other)\n\n"
              + table(rows))
    extra = [{"model": info[m].get("model", m), "files MB": info[m].get("files_mb"),
              "doc truncation": info[m].get("doc_trunc"), "longest doc tokens": info[m].get("longest_doc_tokens"),
              "query encode p50 ms": info[m].get("q_p50_ms"), "p95 ms": info[m].get("q_p95_ms"),
              "load s": info[m].get("load_s")} for m in models if m != "own"]
    if extra:
        md.append("### B4. Separate late-interaction models (fastembed ONNX, CPU; machine under load)\n\n" + table(extra))
    pca = {k: spaces["own"][f"pca{k}"].var for k in DIMS} if "own" in spaces else {}
    md.append(f"PCA variance kept on held-out tokens: {', '.join(f'{k}-d {v:.2f}' for k, v in pca.items())}. "
              f"Scored in {time.perf_counter() - t0:.0f} s.")
    text = "\n\n".join(md) + "\n"
    (OUT / "score_b.md").write_text(text)
    print("\n\n".join(md[:1] + md[2:]), flush=True)  # B2 is long: in the file only
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("gguf", "score-a", "states", "colbert", "score-b"))
    ap.add_argument("--variant", choices=sorted(GGUF))
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--questions", type=int, default=0, help="first N questions only (0 = all 268)")
    ap.add_argument("--model", choices=sorted(COLBERT))
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    return {"gguf": gguf, "score-a": score_a, "states": states, "colbert": colbert, "score-b": score_b}[args.phase](args)


if __name__ == "__main__":
    raise SystemExit(main())
