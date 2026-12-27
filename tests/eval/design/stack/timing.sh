#!/bin/bash
# #399 timing battery: every latency / load / RSS / throughput number in docs/design/stack.md, strictly sequential.
# Run on an otherwise idle machine (CPU idle and GPU utilisation are printed before each step; check them).
# Prerequisites: `python -m tests.eval.design.stack.corpus` and `... yaml_cases` have run (timing needs only
# corpus.jsonl / labels.jsonl, not the embedded corpus), `llama-server` on PATH, the models in the caches (one online
# `embed --sample 64` per variant downloads them), and eg300m-rq-Q4_K_M.gguf in $ALAYA_DESIGN_WORK/models
# (see the doc's Reproduce section).
#
#   ALAYA_DESIGN_WORK=/tmp/alaya-design bash tests/eval/design/stack/timing.sh [all|python|native|other]
#   (~45 min for all; results in $ALAYA_DESIGN_WORK/timing/)
set -u
cd "$(dirname "$0")/../../../.." || exit 1
W=${ALAYA_DESIGN_WORK:-/tmp/alaya-design}; export ALAYA_DESIGN_WORK=$W HF_HUB_OFFLINE=1
FE=${FASTEMBED_CACHE_PATH:-${TMPDIR:-/tmp}/fastembed_cache}
HFH=${HF_HOME:-$HOME/.cache/huggingface}/hub
O=$W/timing; mkdir -p "$O"
ONLY=${1:-all}
run() { [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]; }
idle() { top -l 2 -n 0 -s 1 | grep "CPU usage" | tail -1 | sed -E 's/.* ([0-9.]+)% idle.*/\1/'; }
gpu() { ioreg -r -d 1 -c IOAccelerator 2>/dev/null | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2; }
state() { echo "STATE $1 cpu_idle=$(idle) gpu=$(gpu) $(date +%H:%M:%S)" | tee -a "$O/state.log"; }
emb() { tag=$1; shift; state "$tag"; uv run --no-sync ${WITH:-} python -m tests.eval.design.stack.embed "$@" >"$O/$tag.log" 2>&1; echo "$tag exit $?"; }
# a failed native step records null (its stderr is kept in $O/<tag>.err)
nat() { tag=$1; shift; state "$tag"; out=$("$@" 2>"$O/$tag.err" | tail -1); echo "{\"tag\": \"$tag\", \"r\": ${out:-null}}" >>"$O/native.jsonl"; }
# ONNX Runtime refuses external data behind the HF cache's symlinks ("path escapes model directory"), so native runs
# use flat copies in $W/m/<name>/ (~4 GB, removed at the end of the section)
flat() { d=$W/m/$1; src=$2; shift 2; mkdir -p "$d"; for f in "$@"; do cp -L "$src/$f" "$d/$(basename "$f")"; done; echo "$d"; }

(cd tests/eval/design/stack/rust && CARGO_TARGET_DIR=$W/target cargo build -q --release) || exit 1
(cd tests/eval/design/stack/rust-iroh && CARGO_TARGET_DIR=$W/target-iroh cargo build -q --release) || exit 1
B=$W/target/release

# 1. runtimes through Python (load, RSS, query p50, ingest ms/chunk on 500 chunks)
if run python; then
  for v in base ort-fp32 ort-fp16 ort-int8 ort-q4 gguf-q8-cpu eg2-ort-fp32 eg2-ort-int8 eg2-ort-q4 leaf-ir granite-small-r2; do
    emb t-$v --variant $v --sample 500
  done
  WITH="--with model2vec" emb t-potion --variant potion-retrieval-32m --sample 500
  for v in gguf-q8 gguf-rq-q4km eg2-q8; do emb t-$v --variant $v --sample 500; emb t-$v-b64 --variant $v --sample 2000 --batch 64; done
  for t in 1 4 6; do ORT_THREADS=$t emb t-ort-fp32-t$t --variant ort-fp32 --sample 300 --batch 8; done
fi

# 2. native Rust: ort and model2vec-rs, warm and cold (F_NOCACHE copy); optimized-graph cache; llama-server cold
if run native; then
  GQ="task: search result | query: "; AQ="Represent this sentence for searching relevant passages: "
  S1=$(ls -d "$FE"/models--onnx-community--embeddinggemma-300m-ONNX/snapshots/*)
  S2=$(ls -d "$FE"/models--onnx-community--embeddinggemma-2-ONNX/snapshots/*)
  SL=$(ls -d "$FE"/models--onnx-community--mdbr-leaf-ir-ONNX/snapshots/*)
  G1=$(flat g1 "$S1" tokenizer.json onnx/model.onnx onnx/model.onnx_data onnx/model_fp16.onnx onnx/model_fp16.onnx_data \
       onnx/model_quantized.onnx onnx/model_quantized.onnx_data onnx/model_q4.onnx onnx/model_q4.onnx_data)
  G2=$(flat g2 "$S2" tokenizer.json onnx/model.onnx onnx/model.onnx_data onnx/model_quantized.onnx onnx/model_quantized.onnx_data \
       onnx/model_q4.onnx onnx/model_q4.onnx_data)
  LF=$(flat lf "$SL" tokenizer.json onnx/model.onnx onnx/model.onnx_data)
  PO=$(ls -d "$HFH"/models--minishlab--potion-retrieval-32M/snapshots/* | head -1)
  for mode in warm cold; do
    c=""; [ $mode = cold ] && c="--cold"
    for f in model model_fp16 model_quantized model_q4; do nat eg300m-$f-$mode $B/embed --onnx $G1/$f.onnx --tok $G1/tokenizer.json --prefix "$GQ" $c; done
    for t in 1 4; do nat eg300m-model-t$t-$mode $B/embed --onnx $G1/model.onnx --tok $G1/tokenizer.json --prefix "$GQ" --threads $t $c; done
    for f in model model_quantized model_q4; do nat eg2-$f-$mode $B/embed --onnx $G2/$f.onnx --tok $G2/tokenizer.json --prefix "$GQ" $c; done
    nat leaf-ir-$mode $B/embed --onnx $LF/model.onnx --tok $LF/tokenizer.json --prefix "$AQ" $c
    nat potion-$mode $B/embed --m2v $PO $c
  done
  for f in model model_q4; do  # ONNX Runtime optimized-graph cache: optimize once, then load with optimization off
    $B/embed --onnx $G1/$f.onnx --tok $G1/tokenizer.json --save-opt $G1/$f.opt.onnx >/dev/null 2>&1
    nat eg300m-$f-default-warm $B/embed --onnx $G1/$f.onnx --tok $G1/tokenizer.json --prefix "$GQ"
    nat eg300m-$f-optcache-warm $B/embed --onnx $G1/$f.opt.onnx --tok $G1/tokenizer.json --prefix "$GQ" --no-opt
  done
  for v in gguf-q8:ggml-org--embeddinggemma-300M-GGUF gguf-q8-cpu:ggml-org--embeddinggemma-300M-GGUF eg2-q8:ggml-org--embeddinggemma-2-GGUF; do
    f=$(ls "$FE"/models--${v#*:}/snapshots/*/*Q8_0.gguf | head -1)
    MODEL_OVERRIDE=$($B/embed --nocache-copy "$f" "$W/coldgguf") emb cold-${v%%:*} --variant ${v%%:*} --sample 64
    rm -rf "$W/coldgguf"
  done
  rm -rf "$W/m"
fi

# 3. parsing, scans, tokens, crypto, graph, MCP, catalog engines, Leiden, iroh
if run other; then
  state micro; $B/micro --tok "$(ls -d "$FE"/models--onnx-community--embeddinggemma-300m-ONNX/snapshots/*)/tokenizer.json" >"$O/micro.md" 2>&1
  for b in yaml md graph; do state $b; $B/$b >"$O/$b.md" 2>&1; done
  mkdir -p "$W/vault/.obsidian"
  for i in 1 2 3; do state mcp; uv run --no-sync python tests/eval/design/stack/mcp_client.py -- $B/mcp >>"$O/mcp.jsonl" 2>/dev/null; done
  for i in 1 2 3; do state pymcp; ALAYA_VAULT_DIR=$W/vault uv run --no-sync python tests/eval/design/stack/mcp_client.py --calls 0 -- "$PWD/.venv/bin/alaya" >>"$O/mcp.jsonl" 2>/dev/null; done
  state catalog; uv run --no-project --with pyturso --with libsql --with duckdb --with numpy python tests/eval/design/stack/catalog.py 20000 >"$O/catalog.jsonl" 2>/dev/null
  state leiden; uv run --no-project --with graspologic-native --with igraph python tests/eval/design/stack/leiden.py >"$O/leiden.jsonl" 2>/dev/null
  state iroh; $W/target-iroh/release/irohspike >"$O/iroh.json" 2>/dev/null
fi
echo "TIMING DONE ($ONLY): results in $O (embed rows also appended to $W/stack/embed.jsonl)"
