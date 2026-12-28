"""Embed the #399 labelled corpus with one embedder variant and time it (not a CI eval).

One fresh process per variant (run it once per ``--variant``). It records:
- ``load_s``: import + model load until the first embedding can be served (llama.cpp: server start to /health);
- ``rss_load_mb`` and ``rss_peak_mb``: resident set after load, and peak while embedding;
- ``q_p50_ms`` / ``q_p95_ms``: one query per call, 100 LongMemEval questions, 3 warm-ups;
- ``chunk_ms``: wall time per chunk while embedding the corpus in length-sorted batches of 16 (production's policy).

Vectors go to ``$WORK/stack/vecs/<variant>.npy`` (corpus) and ``.q.npy`` (the 470 questions), L2-normalised.
``--sample N`` embeds only the first N chunks (timing and drift only; gold metrics need the full corpus).

    python -m tests.eval.design.stack.embed --variant base
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from tests.eval.design.common import WORK, append_jsonl, percentile, rss_mb

OUT = WORK / "stack"
FE_CACHE = Path(os.environ.get("FASTEMBED_CACHE_PATH") or Path(os.environ.get("TMPDIR", "/tmp")) / "fastembed_cache")
GQ, GD = "task: search result | query: ", "title: none | text: "  # embeddinggemma 1 and 2 prefixes
ARCTIC_Q = "Represent this sentence for searching relevant passages: "

# name: (backend, model, query prefix, doc prefix, extra)
VARIANTS: dict[str, tuple] = {
    # embeddinggemma-300m, today's vector space
    "base": ("prod", "embeddinggemma-300m", GQ, GD, {}),
    "ort-fp32": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model.onnx", GQ, GD, {}),
    "ort-fp32-coreml": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model.onnx", GQ, GD, {"ep": "coreml"}),
    "ort-fp32-coreml-mlp": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model.onnx", GQ, GD,
                            {"ep": "coreml", "ep_opts": {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU",
                                                         "AllowLowPrecisionAccumulationOnGPU": "0"}}),
    "ort-fp16": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model_fp16.onnx", GQ, GD, {}),
    "ort-int8": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model_quantized.onnx", GQ, GD, {}),
    "ort-q4": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model_q4.onnx", GQ, GD, {}),
    "ort-q4-coreml": ("ort", "onnx-community/embeddinggemma-300m-ONNX:onnx/model_q4.onnx", GQ, GD, {"ep": "coreml"}),
    "gguf-f32": ("llama", "unsloth/embeddinggemma-300m-GGUF:embeddinggemma-300M-F32.gguf", GQ, GD, {}),
    "gguf-q8": ("llama", "ggml-org/embeddinggemma-300M-GGUF:embeddinggemma-300M-Q8_0.gguf", GQ, GD, {}),
    "gguf-q4": ("llama", "unsloth/embeddinggemma-300m-GGUF:embeddinggemma-300m-Q4_0.gguf", GQ, GD, {}),
    "gguf-qat-q4": ("llama", "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF:embeddinggemma-300M-qat-Q4_0.gguf", GQ, GD, {}),
    "gguf-qat-q8": ("llama", "ggml-org/embeddinggemma-300m-qat-q8_0-GGUF:embeddinggemma-300m-qat-Q8_0.gguf", GQ, GD, {}),
    # requantized from the Q8_0 file with llama-quantize --allow-requantize (the only GGUF that carries the dense head)
    "gguf-rq-q4_0": ("llama", "local:eg300m-rq-Q4_0.gguf", GQ, GD, {}),
    "gguf-rq-q4km": ("llama", "local:eg300m-rq-Q4_K_M.gguf", GQ, GD, {}),
    "gguf-rq-q5km": ("llama", "local:eg300m-rq-Q5_K_M.gguf", GQ, GD, {}),
    "gguf-rq-q6k": ("llama", "local:eg300m-rq-Q6_K.gguf", GQ, GD, {}),
    "gguf-q8-cpu": ("llama", "ggml-org/embeddinggemma-300M-GGUF:embeddinggemma-300M-Q8_0.gguf", GQ, GD, {"ngl": 0}),
    "gguf-f32-cpu": ("llama", "unsloth/embeddinggemma-300m-GGUF:embeddinggemma-300M-F32.gguf", GQ, GD, {"ngl": 0}),
    # other models (their own vector space: scored on gold evidence only)
    "eg2-q8": ("llama", "ggml-org/embeddinggemma-2-GGUF:embeddinggemma-2-Q8_0.gguf", GQ, GD, {}),
    "eg2-bf16": ("llama", "ggml-org/embeddinggemma-2-GGUF:embeddinggemma-2-BF16.gguf", GQ, GD, {}),
    "eg2-ort-fp32": ("ort", "onnx-community/embeddinggemma-2-ONNX:onnx/model.onnx", GQ, GD, {}),
    "eg2-ort-int8": ("ort", "onnx-community/embeddinggemma-2-ONNX:onnx/model_quantized.onnx", GQ, GD, {}),
    "eg2-ort-q4": ("ort", "onnx-community/embeddinggemma-2-ONNX:onnx/model_q4.onnx", GQ, GD, {}),
    "potion-retrieval-32m": ("m2v", "minishlab/potion-retrieval-32M", "", "", {}),
    "granite-small-r2": ("fastembed", "ibm-granite/granite-embedding-small-english-r2", "", "", {}),
    "arctic-m-v1.5": ("ort", "Snowflake/snowflake-arctic-embed-m-v1.5:onnx/model.onnx", ARCTIC_Q, "", {"max_len": 512}),
    # LEAF: a 23M student aligned to arctic-m-v1.5's space; asymmetric use = LEAF queries x arctic documents
    "leaf-ir": ("ort", "onnx-community/mdbr-leaf-ir-ONNX:onnx/model.onnx", ARCTIC_Q, "", {"max_len": 512}),
}


def hf_file(spec: str) -> Path:
    from huggingface_hub import hf_hub_download
    repo, fn = spec.split(":")
    if repo == "local":  # built by the study itself (requantized GGUFs) under $WORK/models
        return WORK / "models" / fn
    if fn.endswith(".onnx"):  # the external-data sidecar has to sit beside it
        try:
            hf_hub_download(repo, fn + "_data", cache_dir=FE_CACHE)
        except Exception:  # noqa: BLE001 - not every export has one
            pass
    return Path(hf_hub_download(repo, fn, cache_dir=FE_CACHE))


class Ort:
    def __init__(self, spec: str, ep: str | None = None, ep_opts: dict | None = None, max_len: int = 2048):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        path = hf_file(spec)
        from huggingface_hub import hf_hub_download
        self.tok = Tokenizer.from_file(hf_hub_download(spec.split(":")[0], "tokenizer.json", cache_dir=FE_CACHE))
        self.tok.enable_truncation(max_len)
        self.tok.enable_padding(pad_id=0)
        prov = ([("CoreMLExecutionProvider", ep_opts or {}), "CPUExecutionProvider"] if ep == "coreml"
                else ["CPUExecutionProvider"])
        so = ort.SessionOptions()  # fastembed's settings, so ort rows compare with production
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.enable_mem_pattern = False
        if os.environ.get("ORT_THREADS"):
            so.intra_op_num_threads = int(os.environ["ORT_THREADS"])
        self.s = ort.InferenceSession(str(path), sess_options=so, providers=prov)

    def __call__(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
        for i in self.s.get_inputs():  # BERT token types; EmbeddingGemma 2's (empty) media features
            if i.name == "token_type_ids":
                feed[i.name] = np.zeros_like(ids)
            elif i.name.endswith("_features"):
                feed[i.name] = np.zeros((0, i.shape[1]), dtype=np.float32)
        return self.s.run(["sentence_embedding"], feed)[0]


class Llama:
    """llama-server with --embedding; one HTTP call per batch (~0.1-0.3 ms of localhost overhead per call)."""

    def __init__(self, spec: str, ngl: int = 99):
        path = Path(os.environ["MODEL_OVERRIDE"]) if os.environ.get("MODEL_OVERRIDE") else hf_file(spec)  # cold copy
        self.port = 18000 + os.getpid() % 1000
        log = open(OUT / f"llama-{self.port}.log", "w")
        self.p = subprocess.Popen(["llama-server", "-m", str(path), "--embedding", "--port", str(self.port),
                                   "-ngl", str(ngl), "-c", "8192", "-b", "8192", "-ub", "8192", "--parallel", "1"],
                                  stdout=log, stderr=log)
        for _ in range(600):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.01)
        else:
            raise RuntimeError("llama-server did not start")

    def __call__(self, texts: list[str]) -> np.ndarray:
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/embeddings",
                                     data=json.dumps({"input": texts}).encode(),
                                     headers={"Content-Type": "application/json"})
        data = json.loads(urllib.request.urlopen(req, timeout=600).read())["data"]
        return np.array([d["embedding"] for d in sorted(data, key=lambda d: d["index"])], dtype=np.float32)

    def rss(self) -> float:
        return rss_mb(self.p.pid)

    def close(self):
        self.p.terminate()


def load(backend: str, model: str, extra: dict):
    if backend == "prod":
        os.environ["ALAYA_EMBEDDING_MODEL"] = model
        from alaya.index import embedder
        m, _ = embedder.get_model()
        return lambda t: np.array(list(m.embed(t, batch_size=len(t))))
    if backend == "ort":
        return Ort(model, extra.get("ep"), extra.get("ep_opts"), extra.get("max_len", 2048))
    if backend == "llama":
        return Llama(model, extra.get("ngl", 99))
    if backend == "fastembed":
        from fastembed import TextEmbedding
        m = TextEmbedding(model)
        return lambda t: np.array(list(m.embed(t, batch_size=len(t))))
    if backend == "m2v":
        from model2vec import StaticModel
        m = StaticModel.from_pretrained(model)
        return lambda t: m.encode(t)
    raise ValueError(backend)


def norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    ap.add_argument("--sample", type=int, default=0, help="embed only the first N chunks (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args(argv)
    backend, model, qp, dp, extra = VARIANTS[args.variant]
    texts = [json.loads(line)["text"] for line in (OUT / "corpus.jsonl").read_text().splitlines()]
    if args.sample:
        texts = texts[: args.sample]
    qs = [json.loads(line)["q"] for line in (OUT / "labels.jsonl").read_text().splitlines()]

    t0 = time.perf_counter()
    emb = load(backend, model, extra)
    emb([qp + "warm up"])
    load_s = time.perf_counter() - t0
    rss = emb.rss if hasattr(emb, "rss") else (lambda: rss_mb())
    rss_load = rss()

    for q in qs[:3]:
        emb([qp + q])
    lat = []
    for q in qs[3:103]:
        t = time.perf_counter()
        emb([qp + q])
        lat.append((time.perf_counter() - t) * 1e3)
    qv = norm(np.concatenate([emb([qp + q]) for q in qs]))

    from alaya.index.embedder import _length_batches  # production's length-bounded batching
    docs = [dp + t for t in texts]
    vecs = np.empty((len(docs), qv.shape[1]), dtype=np.float32)
    t = time.perf_counter()
    peak = rss_load
    for i, idx in enumerate(_length_batches(docs) if args.batch == 16 else
                            [list(range(lo, min(lo + args.batch, len(docs)))) for lo in range(0, len(docs), args.batch)]):
        vecs[idx] = norm(emb([docs[j] for j in idx]))
        if i % 50 == 0:
            peak = max(peak, rss())
            print(f"{idx[-1]} {(time.perf_counter() - t) / max(1, i + 1) / len(idx) * 1e3:.1f} ms/chunk", flush=True)
    wall = time.perf_counter() - t
    peak = max(peak, rss(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if backend != "llama" else 0)
    (OUT / "vecs").mkdir(exist_ok=True)
    tag = args.variant + ("-cold" if os.environ.get("MODEL_OVERRIDE") else "") + (f"-s{args.sample}" if args.sample else "") + (f"-b{args.batch}" if args.batch != 16 else "")
    np.save(OUT / "vecs" / f"{tag}.npy", vecs)
    np.save(OUT / "vecs" / f"{tag}.q.npy", qv)
    if hasattr(emb, "close"):
        emb.close()
    row = {"variant": tag, "backend": backend, "model": model, "n": len(docs), "dim": int(qv.shape[1]),
           "load_s": load_s, "rss_load_mb": rss_load, "rss_peak_mb": peak, "q_p50_ms": percentile(lat, 50),
           "q_p95_ms": percentile(lat, 95), "chunk_ms": wall / len(docs) * 1e3, "chunks_per_s": len(docs) / wall}
    append_jsonl(OUT / "embed.jsonl", row)
    print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
