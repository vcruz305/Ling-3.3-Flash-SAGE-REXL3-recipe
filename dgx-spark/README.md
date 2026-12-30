# Ling-3.3-Flash (`1.60 bpw` SAGE REXL3) on 1× DGX Spark

End-to-end serving recipe for **`Ling-3.3-Flash-SAGE-REXL3-1.60bpw`** on one **NVIDIA DGX Spark** (`GB10`, `sm_121a`, `121.68 GiB` unified memory) using **`REXL3`** (`rexl3-serve`, PR [`#295`](https://github.com/REXL3/REXL3/pull/295), commit `4828c7d5081cceb1d8c70f50aec8027aa8ee44d3`).

All commands below are run from inside `dgx-spark/`.

## What this runs

- **Target pack:** [`vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw`](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw) @ `ddace83cbe200972958b1e091f594c5c657f579a` (`45` payload files, `109.81 GiB` on disk: `26` trunk+vision shards + bundled `2.09 GiB` `dspark/` draft + tokenizer/processor/configs).
- **Quality vs FP8 reference (`inclusionAI/Ling-3.3-flash`):** **Top-1 agreement `88.02%`**, **Mean KLD `0.1301`** (`157,184` vocab, float64).
- **Two verified operating modes on 1× DGX Spark (`121.68 GiB`):**
  1. **Default — Full VLM Vision (`VISION=1 SLOTS=1`, `262,144` context):** loads the full 333-tensor BF16 vision tower (`vision_reserve_gib=1.49`), `chunk=4096`, `262,144` KV pool, bundled DSpark (`--spec auto`), and disk-backed prefix cache (`--prefix-cache on`). Ready in `~31 s`, `~2.16 GiB` free headroom after boot.
  2. **Multi-slot Text-Only (`VISION=0 SLOTS=4 KV_TOKENS=286720`):** passes `--no-vision`, keeps batched multi-slot DSpark active across all 4 concurrent streams, `floor_gib=3.0`, `chunk=512`, `window=258,048` (`kv_pool_tokens=282,624`). Ready in `~25 s`.

## Prerequisites

- **Hardware:** 1× NVIDIA DGX Spark (`GB10`, `sm_121a`, `121.68 GiB` unified memory) with at least **`125 GiB`** free under `MODELS_DIR` (`$HOME/models`) for a fresh pack download and **`10 GiB`** free under `RECIPE_HOME` (`$HOME/ling33-flash-rexl3`) during the source build.
- **Software verified on:** Ubuntu `24.04.5 LTS`, kernel `7.0.0-1019-nvidia` (`aarch64`), NVIDIA driver `580.178.04`, CUDA `13.0` (`nvcc 13.0.88`), Rust `1.89.0` (`rustup toolchain install 1.89.0`), `git`, `build-essential`, `curl`, `python3`, and Hugging Face CLI (`pip install 'huggingface_hub[hf_xet]'`).
- **Gated Hugging Face access:** Request access on [vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw), then authenticate with `hf auth login` (or `export HF_TOKEN=...`; never printed or logged by any script).

## One-command bring-up

```bash
# Default: full VLM vision ON, 262K context, SLOTS=1, bundled DSpark auto
bash scripts/run.sh

# 4-slot text-only serving with batched DSpark across all 4 streams
VISION=0 SLOTS=4 KV_TOKENS=286720 bash scripts/run.sh

# Full bring-up + single-stream benchmark (and C=1,2,4 concurrency when SLOTS>=4)
RUN_BENCH=1 bash scripts/run.sh
```

`run.sh` runs `setup.sh` → `download_and_verify.sh` → `serve.sh` → `guard.sh watch` → `smoke.sh` (and `bench.py` / `bench_concurrency.py` when `RUN_BENCH=1`). Every stage is standalone and re-runnable.

## Step-by-step commands

```bash
# 1. Fetch pinned REXL3 PR #295 (4828c7d5) and build rexl3-serve for sm_121a (~13 min clean)
bash scripts/setup.sh
bash scripts/setup.sh --check

# 2. Download all 45 payload files at pinned revision ddace83cbe20 and verify SHA-256
bash scripts/download_and_verify.sh

# 3. Launch rexl3-serve detached (use DRY_RUN=1 to inspect the exact command first)
bash scripts/serve.sh
bash scripts/guard.sh watch

# 4. Run end-to-end smoke checks (greedy, sampled, thinking split, tool_calls, live VLM vision, /metrics DSpark acceptance)
bash scripts/smoke.sh

# 5. Benchmark single-stream decode & long-prompt prefill
python3 scripts/bench.py --repeats 4
python3 scripts/bench.py --greedy --repeats 4
python3 scripts/bench.py --greedy --thinking --max-tokens 384 --repeats 3
python3 scripts/bench.py --greedy --repeats 0 --prompt-tokens 4096 8192 16384 32768

# 6. Optional: stop and relaunch in 4-slot text-only mode for concurrent benchmarking
bash scripts/guard.sh stop
VISION=0 SLOTS=4 KV_TOKENS=286720 bash scripts/serve.sh
bash scripts/guard.sh watch
VISION=0 bash scripts/smoke.sh
python3 scripts/bench_concurrency.py --levels 1 2 4 --repeats 3

# 7. Stop cleanly (verifies server.pid ownership before signalling; never uses pkill)
bash scripts/guard.sh stop
```

## Measured performance (1× DGX Spark, stock clocks, `REXL3` PR `#295` @ `4828c7d5`)

All streaming rates are client-side `usage.completion_tokens / (total_dt - ttft)` using `stream_options.include_usage=true` (`0` errors across every run).

### Single-stream decode (`VISION=1 SLOTS=1`, `262,144` ctx, `--spec auto`, clean FP8 defaults)

| Mode | n | Median | Min | Max | Code | DevOps | Prose |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sampled (`t=1.0`, `top_p=0.95`, `top_k=20`, `effort=off`, 256 tok) | 12 | **37.8 tok/s** | 29.7 | 57.9 | **57.7** | 37.8 | 30.6 |
| Greedy (`t=0`, `effort=off`, 256 tok) | 12 | **36.4 tok/s** | 31.8 | 56.6 | **56.2** | 36.4 | 32.7 |
| Thinking ON (`t=0`, `effort=on`, 384 tok) | 9 | **32.8 tok/s** | 29.5 | 34.0 | 33.9 | 33.9 | 30.8 |

### Long-prompt prefill (`VISION=1 SLOTS=1`, `chunk=4096`, greedy, `effort=off`)

| Case | Prompt tokens | Client prefill | TTFT | Client decode | Completion tokens |
|---|---:|---:|---:|---:|---:|
| `long-4096` | `5,950` | **863.1 tok/s** | `6.894 s` | `25.27 tok/s` | `97` |
| `long-8192` | `11,963` | **962.8 tok/s** | `12.426 s` | `25.32 tok/s` | `94` |
| `long-16384` | `17,981` | **988.2 tok/s** | `18.196 s` | `24.63 tok/s` | `94` |
| `long-32768` | `36,238` | **1,037.1 tok/s** | `34.940 s` | `29.17 tok/s` | `134` |

### Multi-slot concurrency (`VISION=0 SLOTS=4 KV_TOKENS=286720`, batched DSpark ON)

| Mode | Concurrency `C` | Aggregate median | Min | Max | Per-stream p50 (n) |
|---|---:|---:|---:|---:|---:|
| Sampled (`t=1.0`, `top_p=0.95`, `top_k=20`, `effort=off`, 200 tok) | 1 | `37.2 tok/s` | 29.8 | 54.8 | `37.2` (3) |
| | 2 | `44.0 tok/s` | 41.6 | 46.9 | `23.7` (6) |
| | 4 | **54.1 tok/s** | 53.0 | 57.1 | `16.3` (12) |
| Greedy (`t=0`, `effort=off`, 200 tok) | 1 | `36.0 tok/s` | 31.7 | 52.6 | `36.0` (3) |
| | 2 | `49.7 tok/s` | 48.2 | 53.0 | `27.3` (6) |
| | 4 | **62.7 tok/s** | 60.7 | 67.4 | `18.4` (12) |
| Thinking ON (`t=1.0`, `effort=on`, 300 tok) | 1 | `30.1 tok/s` | 27.3 | 30.2 | `30.1` (3) |
| | 2 | `41.1 tok/s` | 41.0 | 48.3 | `22.2` (6) |
| | 4 | **56.4 tok/s** | 56.4 | 57.6 | `15.1` (12) |

### Stability & runtime telemetry (captured from `/metrics` after full Pass 1 suite)

- **CUDA graphs:** `rexl3_graph_cache_replays_total = 3302`, `captures_total = 7`, `evictions_total = 0`, `capture_failures_total = 0`.
- **Errors & caches:** `rexl3_stream_failures_total = 0`, `rexl3_failed_sequences_total = 0`, `rexl3_vision_cache_evictions_total = 0`, `rexl3_prefix_cache_restore_failures_total = 0`.
- **DSpark speculative acceptance (from `smoke.sh`):** `3.29` accepted draft positions/round (`4.29 tokens/round`) in `VISION=1 SLOTS=1`, `3.34` accepted/round (`4.34 tokens/round`) in `VISION=0 SLOTS=4`.
- **Sixcat `v0.9.0` `challenge-v2` 64K (`VISION=0 SLOTS=4`, `t=1.0`, `top_p=0.95`, `top_k=20`, thinking on):** `80.83%` (`97/120` — Knowledge `65`, Math `100`, Truth `45`, Instruct `95`, Code `95`, Tools `85`), `987,460` completion tokens in `230.5 min` (`71.4 tok/s` sustained aggregate, `0` errors).

## Configuration knobs (`scripts/env.sh`)

Override any variable in the environment before running a script:

| Variable | Default | Notes |
|---|---|---|
| `VISION` | `1` | `1` = full BF16 vision tower enabled (pairs with `SLOTS=1`); `0` = passes `--no-vision` for multi-slot text-only serving |
| `SLOTS` | `1` | `1` for VLM (`VISION=1`); set `VISION=0 SLOTS=4` for 4-way concurrent text-only serving |
| `MAX_MODEL_LEN` | `262144` | Context window in tokens |
| `KV_TOKENS` | `auto` | Optional `--kv-tokens N` override (e.g. `286720` with `VISION=0 SLOTS=4`) |
| `PREFILL_CHUNK` | `auto` | `auto` admits `4096` rows at `SLOTS=1` on Spark (`512` at `SLOTS=4`), or set explicit `512..4096` |
| `SPEC_MODE` | `auto` | `auto` uses the bundled `dspark/` drafter; `none` disables speculative decoding |
| `DEFAULT_THINKING` | `template` | `template` keeps Ling-3.3's native thinking-ON default; `off` disables default thinking |
| `PREFIX_CACHE` | `on` | `on` (disk-backed), `pool`, or `off` |
| `NVFP4_PREFILL` | `0` | Opt-in `1` sets `REXL3_LING_FMOE_PREFILL_NVFP4=1` for faster long-context prefill MoE; `0` keeps exact FP8 default |
| `HOST` / `PORT` | `127.0.0.1` / `18096` | OpenAI-compatible endpoint `http://$HOST:$PORT/v1` |
| `MODELS_DIR` / `RECIPE_HOME` | `$HOME/models` / `$HOME/ling33-flash-rexl3` | Pack storage and runtime install directory |

## Troubleshooting

- **`401 Unauthorized` / `403 Forbidden` during `download_and_verify.sh`:** The HF pack is manually gated. Request access on [vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw), wait for approval, and run `hf auth login` (or export `HF_TOKEN`).
- **`SERVE FAIL: VISION=1 with SLOTS=... exceeds 1x DGX Spark memory`:** On `121.68 GiB` unified memory, keep `VISION=1 SLOTS=1` for multimodal serving or switch to `VISION=0 SLOTS=4` for multi-slot text-only serving.
- **Toggling thinking per request:** Ling-3.3 uses `reasoning_effort: "on"` / `"off"` (or `enable_thinking: true` / `false`). With `DEFAULT_THINKING=template`, requests that omit both fields think by default and return separate `reasoning_content` and `content` fields.
- **Clean shutdown:** Always stop the server with `bash scripts/guard.sh stop` — never `pkill` or `fuser -k`.
