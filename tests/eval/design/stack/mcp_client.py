"""Time an MCP stdio server (#399): process spawn → ``initialize`` response, then sequential ``tools/call``.

    python tests/eval/design/stack/mcp_client.py --tool recall --arg query -- <server command...>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="recall")
    ap.add_argument("--arg", default="query")
    ap.add_argument("--calls", type=int, default=200)
    ap.add_argument("cmd", nargs="+")
    a = ap.parse_args()
    t0 = time.perf_counter()
    p = subprocess.Popen(a.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

    def call(obj, want_id=None):
        p.stdin.write(json.dumps(obj) + "\n")
        p.stdin.flush()
        while want_id is not None:
            msg = json.loads(p.stdout.readline())
            if msg.get("id") == want_id:
                return msg
        return None

    call({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "bench", "version": "0"}}}, 1)
    init_ms = (time.perf_counter() - t0) * 1e3
    call({"jsonrpc": "2.0", "method": "notifications/initialized"})
    lat = []
    for i in range(a.calls):
        t = time.perf_counter()
        r = call({"jsonrpc": "2.0", "id": 100 + i, "method": "tools/call",
                  "params": {"name": a.tool, "arguments": {a.arg: f"what did I decide about q{i}"}}}, 100 + i)
        lat.append((time.perf_counter() - t) * 1e3)
        assert "result" in r, r
    p.terminate()
    print(json.dumps({"cmd": " ".join(a.cmd)[-60:], "spawn_to_initialize_ms": round(init_ms, 1),
                      "call_p50_ms": round(float(np.percentile(lat, 50)), 3) if lat else None,
                      "call_p95_ms": round(float(np.percentile(lat, 95)), 3) if lat else None}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
