#!/usr/bin/env python3
"""Concurrent streamed chat requests against the running rexl3-serve (stdlib only).

Start the server with SLOTS at or above the largest level (VISION=0 for multi-slot text-only serving), then:

    python3 scripts/bench_concurrency.py                 # C=1, C=2, C=4
    GREEDY=1 python3 scripts/bench_concurrency.py        # greedy t=0
    python3 scripts/bench_concurrency.py --levels 4      # one level

Per round, all client-side, using completion_tokens / (end - first token):
  per_stream_tok_s_client[i] = completion_tokens_i / (t_end_i - t_first_token_i)
  total_tok_s_client         = sum(completion_tokens_i) / (max t_end_i - min t_first_token_i)
  per_stream_tok_s_server[i] = usage.completion_tokens_per_sec from that stream's usage block

Default sampling matches generation_config.json (temperature 1.0, top_p 0.95, top_k 20); --greedy
(or GREEDY=1) uses temperature 0. Pass --thinking for reasoning_effort="on" (default: "off").
The server address defaults to HOST and PORT from the environment (scripts/env.sh sets both).
"""
import argparse
import asyncio
import json
import math
import os
import statistics
import sys
import time
import urllib.request

MIN_DECODE_WINDOW_S = 0.05

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
    "Describe how a transistor amplifies a signal, then give a worked example with numbers.",
]


def headers(key):
    h = {"Content-Type": "application/json"}
    if key:
        h["Authorization"] = f"Bearer {key}"
    return h


def num(v):
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def count(v):
    f = num(v)
    if f is None or f < 0 or f != int(f):
        return None
    return int(f)


def run_one(base, model, prompt, max_tokens, key, effort, temperature, top_p, top_k, seed, barrier):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": effort,
            "stream": True, "stream_options": {"include_usage": True}}
    if temperature > 0:
        body["top_p"] = top_p
        body["top_k"] = top_k
        body["seed"] = seed
    barrier.wait()
    t0 = time.time()
    ttft, usage, err = None, None, None
    try:
        req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers(key))
        with urllib.request.urlopen(req, timeout=1800) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                ev = json.loads(line[5:])
                if ev.get("usage"):
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    if ((d.get("content") or "") + (d.get("reasoning_content") or "")) and ttft is None:
                        ttft = time.time()
    except Exception as e:
        err = repr(e)[:200]
    t1 = time.time()
    u = usage or {}
    return {"t0": t0, "ttft": ttft, "t1": t1, "n": count(u.get("completion_tokens")),
            "server_tps": num(u.get("completion_tokens_per_sec")), "err": err}


async def run_round(base, model, prompts, max_tokens, key, effort, temperature, top_p, top_k, seed):
    import threading
    barrier = threading.Barrier(len(prompts))
    tasks = [
        asyncio.to_thread(run_one, base, model, p, max_tokens, key, effort, temperature, top_p, top_k, seed, barrier)
        for p in prompts
    ]
    return await asyncio.gather(*tasks)


def resolve_model(base, requested, key):
    url = base.rstrip("/") + "/models"
    try:
        req = urllib.request.Request(url, headers=headers(key))
        with urllib.request.urlopen(req, timeout=30) as resp:
            ids = [m.get("id") for m in (json.load(resp).get("data") or []) if m.get("id")]
    except Exception:
        return requested
    if requested in ids:
        return requested
    if len(ids) == 1:
        print(f"NOTE: server advertises model id {ids[0]!r} (requested {requested!r}); using it",
              file=sys.stderr, flush=True)
        return ids[0]
    return requested


def main():
    default_base = f"http://{os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', '18096')}/v1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=default_base)
    ap.add_argument("--model", default=os.environ.get("PACK_NAME", "Ling-3.3-Flash-SAGE-REXL3-1.60bpw"))
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4], help="concurrency levels (default 1 2 4)")
    ap.add_argument("--concurrencies", type=int, nargs="+", default=None,
                    help="alias for --levels (e.g. --concurrencies 2)")
    ap.add_argument("--n", type=int, default=None, help="single concurrency level (alias for --levels N)")
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--greedy", action="store_true", default=os.environ.get("GREEDY", "0") == "1",
                    help="temperature 0 (also GREEDY=1)")
    ap.add_argument("--thinking", action="store_true", default=os.environ.get("THINKING", "0") == "1",
                    help="reasoning_effort=on (default: off)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--json", default=None)
    ap.add_argument("--key", default=os.environ.get("REXL3_API_KEY"))
    a = ap.parse_args()
    levels = [a.n] if a.n is not None else (a.concurrencies if a.concurrencies else a.levels)
    temperature = a.temperature if a.temperature is not None else (0.0 if a.greedy else 1.0)
    effort = "on" if a.thinking else "off"
    model = resolve_model(a.base, a.model, a.key)
    label = f"mode={'greedy' if temperature == 0 else 'sampled'} temperature={temperature:g} effort={effort}"

    all_rows = []
    for level in levels:
        totals = []
        for rep in range(a.repeats):
            prompts = [PROMPTS[(i + rep) % len(PROMPTS)] for i in range(level)]
            out = asyncio.run(run_round(a.base, model, prompts, a.max_tokens, a.key,
                                        effort, temperature, a.top_p, a.top_k, a.seed))
            ok = [o for o in out if o and o["n"] and o["ttft"] and (o["t1"] - o["ttft"]) >= MIN_DECODE_WINDOW_S]
            rec = {"tag": a.tag, "c": level, "rep": rep, "ok": len(ok),
                   "errs": [o["err"] for o in out if o and o["err"]]}
            if ok:
                window = max(o["t1"] for o in ok) - min(o["ttft"] for o in ok)
                rec["total_tok_s_client"] = round(sum(o["n"] for o in ok) / window, 2) if window > 0 else None
                rec["per_stream_tok_s_client"] = [round(o["n"] / max(o["t1"] - o["ttft"], 1e-9), 2) for o in ok]
                rec["per_stream_tok_s_server"] = [o["server_tps"] for o in ok]
                rec["ttft_s"] = [round(o["ttft"] - o["t0"], 2) for o in ok]
                rec["tokens"] = [o["n"] for o in ok]
                if rec["total_tok_s_client"]:
                    totals.append(rec["total_tok_s_client"])
            all_rows.append(rec)
            print("CONC " + json.dumps(rec), flush=True)
        if totals:
            print(f"SUMMARY C={level} {label} {a.tag}: aggregate client tok/s median "
                  f"{statistics.median(totals):.1f}, min {min(totals):.1f}, max {max(totals):.1f} "
                  f"over {len(totals)} rounds")
        else:
            print(f"SUMMARY C={level} {label} {a.tag}: no round produced a numeric total")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(all_rows, f, indent=1)


if __name__ == "__main__":
    main()
