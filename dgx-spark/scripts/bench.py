#!/usr/bin/env python3
"""Single-stream speed check against the running rexl3-serve (stdlib only).

Each prompt is sent streamed, one request at a time. Default sampling matches generation_config.json
(temperature 1.0, top_p 0.95, top_k 20); --greedy (or GREEDY=1) uses temperature 0. Pass --thinking
to measure with reasoning_effort="on" instead of "off".

Every request reports:
  client  usage.completion_tokens / (total_dt - ttft). completion_tokens is the server's usage
          count; the window is the client's clock from the first streamed token to the end of
          the stream. This is the headline number. Streamed chunks are never counted.
  prefill prompt_tokens / ttft (client end-to-end prefill rate on long prompts).
  server  usage.completion_tokens_per_sec / prompt_tokens_per_sec when present (cross-check).

    python3 scripts/bench.py                              3 short prompts x 4 repeats, 256 new tokens
    GREEDY=1 python3 scripts/bench.py                     greedy t=0
    python3 scripts/bench.py --greedy --repeats 4
    python3 scripts/bench.py --greedy --prompt-tokens 4096 8192 16384 32768
    python3 scripts/bench.py --json out.json              every request as JSON

The server address defaults to HOST and PORT from the environment (scripts/env.sh sets both).
"""
import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three unit tests.",
    "prose": "Explain how DNS caching works, from the stub resolver to the authoritative server, in about 250 words.",
    "devops": "Write a systemd unit file for a Python web service with automatic restart, then explain each directive.",
}
MIN_DECODE_WINDOW_S = 0.05
WORDS = ("harbor", "copper", "lantern", "meadow", "quartz", "willow", "ember", "falcon", "garnet", "isle")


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


def fmt(v, spec=".1f"):
    return "n/a" if v is None else format(v, spec)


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


def tokenize_count(base, text, key):
    url = base.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    req = urllib.request.Request(url + "/tokenize", json.dumps({"text": text}).encode(), headers(key))
    with urllib.request.urlopen(req, timeout=300) as resp:
        return count(json.load(resp).get("count"))


def long_prompt(base, n_tokens, nonce, key):
    lines, i = [f"Run id {nonce}. Reference log follows."], 0
    while True:
        lines.append(f"Entry {i}: the {WORDS[i % 10]} team moved item {i * 7919 % 100003} to bay {i % 97} at step {i * 31 % 1009}.")
        i += 1
        if i % 200 == 0:
            text = "\n".join(lines)
            length = tokenize_count(base, text, key)
            if length is None:
                raise RuntimeError("tokenize returned no usable count")
            if length >= n_tokens:
                return text + "\n\nSummarize the pattern in the log above in three sentences."


def run(base, model, prompt, max_tokens, key, effort="off", temperature=0.0, top_p=None, top_k=None, seed=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "reasoning_effort": effort,
            "stream": True, "stream_options": {"include_usage": True}}
    if temperature > 0:
        if top_p is not None:
            body["top_p"] = top_p
        if top_k is not None:
            body["top_k"] = top_k
        if seed is not None:
            body["seed"] = seed
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), headers(key))
    t0 = time.time()
    ttft, usage, finish, chars = None, None, None, 0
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
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and ttft is None:
                    ttft = time.time() - t0
                chars += len(piece)
                finish = ch.get("finish_reason") or finish
    total_dt = time.time() - t0
    u = usage or {}
    pt = count(u.get("prompt_tokens"))
    n = count(u.get("completion_tokens"))
    decode_dt = (total_dt - ttft) if ttft is not None else None
    client = (n / decode_dt) if (n and decode_dt and decode_dt >= MIN_DECODE_WINDOW_S) else None
    prefill = (pt / ttft) if (pt and ttft and ttft > 0.05) else None
    return {
        "prompt_tokens": pt,
        "completion_tokens": n,
        "client_decode_tok_s": round(client, 2) if client else None,
        "client_prefill_tok_s": round(prefill, 1) if prefill else None,
        "server_decode_tok_s": num(u.get("completion_tokens_per_sec")),
        "server_prefill_tok_s": num(u.get("prompt_tokens_per_sec")),
        "client_ttft_s": round(ttft, 3) if ttft is not None else None,
        "client_total_s": round(total_dt, 3),
        "client_decode_window_s": round(decode_dt, 3) if decode_dt else None,
        "finish_reason": finish,
        "chars": chars,
    }


def summarize(rows, label):
    short = [r for r in rows if r["name"] in PROMPTS]
    rated = 0
    for kind, key in (("client completion_tokens/(total_dt-ttft)", "client_decode_tok_s"),
                      ("server usage.completion_tokens_per_sec", "server_decode_tok_s")):
        vals = [v for v in (num(r.get(key)) for r in short) if v is not None]
        if key == "client_decode_tok_s":
            rated = len(vals)
        if vals:
            print(f"SUMMARY {label}, {len(vals)} short requests, {kind}: "
                  f"median {statistics.median(vals):.1f}, min {min(vals):.1f}, max {max(vals):.1f}")
        else:
            print(f"SUMMARY {label}, {kind}: no numeric values")
        for name in PROMPTS:
            pv = [v for v in (num(r.get(key)) for r in short if r["name"] == name) if v is not None]
            if pv:
                print(f"  {name:<8} median {statistics.median(pv):.1f} (n={len(pv)})")
    long_rows = [r for r in rows if r["name"] not in PROMPTS]
    for r in long_rows:
        print(f"SUMMARY {r['name']}: prompt_tokens={fmt(r['prompt_tokens'], 'd')} "
              f"prefill client={fmt(r['client_prefill_tok_s'])} server={fmt(r['server_prefill_tok_s'])} "
              f"decode client={fmt(r['client_decode_tok_s'])} ttft_s={fmt(r['client_ttft_s'], '.3f')}")
    if rated == 0 and not short:
        # --repeats 0 with --prompt-tokens: no short prompts ran, so rate the long-prompt rows instead.
        rated = sum(1 for r in long_rows if num(r.get("client_decode_tok_s")) is not None)
    return rated


def main():
    default_base = f"http://{os.environ.get('HOST', '127.0.0.1')}:{os.environ.get('PORT', '18096')}/v1"
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=default_base)
    ap.add_argument("--model", default=os.environ.get("PACK_NAME", "Ling-3.3-Flash-SAGE-REXL3-1.60bpw"))
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--greedy", action="store_true", default=os.environ.get("GREEDY", "0") == "1",
                    help="temperature 0 (also GREEDY=1)")
    ap.add_argument("--thinking", action="store_true", default=os.environ.get("THINKING", "0") == "1",
                    help="reasoning_effort=on (default: off)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override temperature (default: 0 with --greedy, else 1.0)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--prompt-tokens", type=int, nargs="*", default=[],
                    help="also send one filler prompt of about each length")
    ap.add_argument("--key", default=os.environ.get("REXL3_API_KEY"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    temperature = a.temperature if a.temperature is not None else (0.0 if a.greedy else 1.0)
    effort = "on" if a.thinking else "off"
    model = resolve_model(a.base, a.model, a.key)
    label = f"mode={'greedy' if temperature == 0 else 'sampled'} temperature={temperature:g} effort={effort}"
    try:
        run(a.base, model, "Say hi.", 16, a.key, effort, temperature, a.top_p, a.top_k, a.seed)  # warm-up
        rows = []
        for rep in range(a.repeats):
            for name, prompt in PROMPTS.items():
                r = run(a.base, model, prompt, a.max_tokens, a.key, effort, temperature, a.top_p, a.top_k, a.seed)
                r.update(name=name, rep=rep)
                rows.append(r)
                print(json.dumps(r), flush=True)
        for idx, n_tok in enumerate(a.prompt_tokens):
            text = long_prompt(a.base, n_tok, int(time.time()) + idx, a.key)
            r = run(a.base, model, text, a.max_tokens, a.key, effort, temperature, a.top_p, a.top_k, a.seed)
            r.update(name=f"long-{n_tok}", rep=0)
            rows.append(r)
            print(json.dumps(r), flush=True)
    except Exception as e:
        print(f"BENCH FAIL: {e!r}", file=sys.stderr)
        sys.exit(1)
    rated = summarize(rows, label)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    if rated == 0:
        print("BENCH FAIL: no request produced a numeric client rate", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
