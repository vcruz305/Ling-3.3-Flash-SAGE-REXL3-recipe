# Ling-3.3-Flash SAGE REXL3 Serving Recipe

Agent contract for serving **`Ling-3.3-Flash`** (`Ling-3.3-Flash-SAGE-REXL3-1.60bpw`, `573B` total / `~25B` active hybrid KDA+CSA MoE VLM) with its bundled **3-layer DSpark speculative drafter** (`--spec auto`) and **full BF16 vision tower** on **`REXL3`** (`rexl3-serve`, PR `#295`, commit `4828c7d5`). Enter `dgx-spark/`, read `dgx-spark/README.md`, and run all scripts from inside that folder.

## Required repositories and model links

| Artifact | URL | Pinned revision / notes |
|---|---|---|
| Runtime (`REXL3` PR `#295`) | https://github.com/REXL3/REXL3/pull/295 | Branch `engine/ling-3-3-flash`, commit `4828c7d5081cceb1d8c70f50aec8027aa8ee44d3`, built from source for `sm_121a` (`Rust 1.89.0`, `CUDA 13.0`) |
| Target pack (`1.60 bpw`, gated) | https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw | `ddace83cbe200972958b1e091f594c5c657f579a` (`45` payload files, `109.81 GiB` disk incl. `2.09 GiB` bundled `dspark/` draft; Top-1 `88.02%`, Mean KLD `0.1301`) |
| Upstream base model (reference) | https://huggingface.co/inclusionAI/Ling-3.3-flash | Unquantized FP8 reference (MIT) |
| Upstream draft model (reference) | https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark | `75169994ab632375fed7c84011b090390ab04abc` (MIT; already bundled inside the target pack's `dspark/` folder) |

## One-command bring-up

Run from inside `dgx-spark/` (`sm_121a`, GB10, `121.68 GiB` unified memory, after authenticating to HF for the gated pack):

```bash
# Default: full VLM vision ON, 262,144 context, SLOTS=1, bundled DSpark auto
bash scripts/run.sh

# 4-slot text-only serving with batched DSpark across all 4 concurrent streams
VISION=0 SLOTS=4 KV_TOKENS=286720 bash scripts/run.sh

# Also run benchmarks after smoke passes
RUN_BENCH=1 bash scripts/run.sh
```

`scripts/run.sh` runs `setup.sh` → `download_and_verify.sh` → `serve.sh` → `guard.sh watch` → `smoke.sh` (and `bench.py` / `bench_concurrency.py` when `RUN_BENCH=1`). Stop the server cleanly with `bash scripts/guard.sh stop`.

## Definition of done

1. `bash scripts/setup.sh --check` prints `RUNTIME CHECK PASS: version 0.1.6 (4828c7d5081cceb1d8c70f50aec8027aa8ee44d3)` and exits `0` (`cuda_arch sm_121a`, real `nvcc` and `kernel_hash`, rejecting CPU-only stubs).
2. `bash scripts/download_and_verify.sh` prints `VERIFY PASS: 45 files match SHA256SUMS.1.60bpw (Ling-3.3-Flash-SAGE-REXL3-1.60bpw)` and `DOWNLOAD AND VERIFY DONE`, exiting `0`.
3. `bash scripts/guard.sh watch` prints `MILESTONE=SERVE_UP` and `bash scripts/guard.sh status` reports the server PID alive, `/health` `200`, and `Ling-3.3-Flash-SAGE-REXL3-1.60bpw` listed in `/v1/models`.
4. `bash scripts/smoke.sh` prints `SMOKE PASS` and exits `0` (verifies greedy `t=0`, sampled `t=1.0, top_p=0.95, top_k=20, seed=1`, separate `reasoning_content`/`content` channels with `reasoning_effort="on"`, `tool_calls` parsing, live VLM `image_url` PNG recognition when `VISION=1`, zero leaked Bailing markers, and `/metrics` DSpark `accepted_per_round > 1.0`).
5. Optional benchmark checks (`RUN_BENCH=1`): `python3 scripts/bench.py` reports streaming TTFT and client decode `tok/s` via `stream_options.include_usage=true` (`0` errors); when `VISION=0 SLOTS=4`, `python3 scripts/bench_concurrency.py --levels 1 2 4` completes all rounds with `0` errors.

## Platform traps (in the order you will hit them)

- **Gated HF repo requires prior access + auth.** `vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw` uses manual gating on Hugging Face. Request access first and run `hf auth login` (or export `HF_TOKEN`) before calling `download_and_verify.sh`.
- **Always pass `--allow-unvalidated-pack`.** `serve.sh` passes `--allow-unvalidated-pack` automatically because `REXL3` PR `#295` is experimental and has not yet been sealed into `runtimes/`; omitting it causes boot refusal.
- **Vision ON requires `SLOTS=1` on 1× DGX Spark.** The full pack + BF16 vision tower (`vision_reserve_gib=1.49`) + `262,144` KV + DSpark fits cleanly at `VISION=1 SLOTS=1` (`~2.16 GiB` free after boot). For concurrent serving (`SLOTS=2..4`), pass `VISION=0 SLOTS=4` (`--no-vision`); `serve.sh` fails closed if `VISION=1` and `SLOTS > 1`.
- **No separate `--draft` repo.** The 3-layer DSpark drafter (`2.09 GiB`) is bundled inside `dspark/` of the target pack; `--spec auto` loads it automatically and runs batched multi-slot DSpark across all active slots.
- **Thinking controls use `reasoning_effort: "on" | "off"` (or `enable_thinking`).** Ling-3.3's native chat template thinks by default (`--default-thinking template`). Do not pass `"no_think"` — use `"off"` / `"on"` (or `enable_thinking: false` / `true`).
- **Keep clean FP8 defaults unless opting into NVFP4 prefill.** `NVFP4_PREFILL=0` (default) uses exact FP8 prefill with zero `REXL3_*` env overrides. Set `NVFP4_PREFILL=1` only if you want opt-in Direct LUT NVFP4 prefill MoE (`REXL3_LING_FMOE_PREFILL_NVFP4=1`).
- **Never use `pkill` or `fuser -k` to stop the server.** Always use `bash scripts/guard.sh stop`, which verifies ownership of `server.pid` against the recorded model path before signalling.
- **Never print, log, or commit `HF_TOKEN` or `REXL3_API_KEY`.**
