# Ling-3.3-Flash-SAGE-REXL3-recipe

[![Follow @ViC305 on X](https://img.shields.io/badge/X-@ViC305-000000?logo=x&logoColor=white)](https://x.com/ViC305)

Serving recipe for **`Ling-3.3-Flash`** (`inclusionAI/Ling-3.3-flash`, `573B` total / `~25B` active MoE VLM) quantized to **1.60 bpw SAGE REXL3** with its bundled **3-layer DSpark speculative drafter** (`--spec auto`) and **full BF16 vision tower**, served through **`REXL3`** (`rexl3-serve`, PR [`#295`](https://github.com/REXL3/REXL3/pull/295), commit `4828c7d5`).

SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

## Hardware

| Folder | Machine | GPU / memory | Mode | Context |
|---|---|---|---|---|
| [`dgx-spark/`](dgx-spark/README.md) | 1× NVIDIA DGX Spark | GB10 (`sm_121a`), `121.68 GiB` unified | Full VLM (`VISION=1 SLOTS=1`, default) or 4-slot text-only (`VISION=0 SLOTS=4`) | `262,144` tokens |

## Model pack

| Pack | Hugging Face | Footprint | Quality vs FP8 reference |
|---|---|---|---|
| `Ling-3.3-Flash-SAGE-REXL3-1.60bpw` | [vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw) (gated — request access on HF) | `109.81 GiB` disk (`107.71 GiB` trunk + vision + `2.09 GiB` bundled `dspark/`); `105.63 GiB` GPU weights planned | **Top-1 agreement: `88.02%`** · **Mean KLD: `0.1301`** (`157,184` vocab, float64) |

Architecture: `72`-layer hybrid trunk (`63` KDA linear-attention layers + `9` CSA sparse MLA layers with indexer, `512` routed top-8 + `1` shared expert, `H=4096`, `I=1280`), unquantized BF16 Qwen3-MoE-ViT vision encoder + projector, and bundled 3-layer MLA + SWA-2048 DSpark drafter (`dspark/`, taps `[55, 63, 71]`).

> **Gated repository:** Request access on [vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw) and authenticate once (`hf auth login` or `export HF_TOKEN=...`) before running `download_and_verify.sh`.

## Measured on 1× DGX Spark (`REXL3` PR `#295` @ `4828c7d5`, stock clocks)

All numbers below were measured client-side (`usage.completion_tokens / (total_dt - ttft)`) with this recipe's own scripts on one NVIDIA DGX Spark (`NVIDIA GB10`, Ubuntu 24.04.5 LTS, driver `580.178.04`, CUDA `13.0` / `nvcc 13.0.88`, Rust `1.89.0`, clean default FP8 prefill, `--spec auto`, `--prefix-cache on`, `262,144` context).

### Single-stream decode (`VISION=1 SLOTS=1`, full VLM active)

| Mode | Overall median | Code | DevOps | Prose | Range (n) |
|---|---:|---:|---:|---:|---:|
| Sampled (`t=1.0`, `top_p=0.95`, `top_k=20`, `effort=off`, 256 tok) | **37.8 tok/s** | 57.7 | 37.8 | 30.6 | 29.7–57.9 (12) |
| Greedy (`t=0`, `effort=off`, 256 tok) | **36.4 tok/s** | 56.2 | 36.4 | 32.7 | 31.8–56.6 (12) |
| Thinking ON (`t=0`, `effort=on`, 384 tok) | **32.8 tok/s** | 33.9 | 33.9 | 30.8 | 29.5–34.0 (9) |

### Long-prompt prefill (`VISION=1 SLOTS=1`, `chunk=4096`, greedy, `effort=off`)

| Prompt tokens | Client prefill | TTFT | Decode after prefill |
|---:|---:|---:|---:|
| `5,950` | **863.1 tok/s** | `6.89 s` | `25.3 tok/s` |
| `11,963` | **962.8 tok/s** | `12.43 s` | `25.3 tok/s` |
| `17,981` | **988.2 tok/s** | `18.20 s` | `24.6 tok/s` |
| `36,238` | **1,037.1 tok/s** | `34.94 s` | `29.2 tok/s` |

### Multi-slot concurrency (`VISION=0 SLOTS=4 KV_TOKENS=286720`, batched DSpark active across all 4 slots)

| Mode | `C=1` aggregate | `C=2` aggregate (per-stream p50) | `C=4` aggregate (per-stream p50) |
|---|---:|---:|---:|
| Sampled (`t=1.0`, `top_p=0.95`, `top_k=20`, `effort=off`) | `37.2 tok/s` | `44.0 tok/s` (`23.7`) | **54.1 tok/s** (`16.3`) |
| Greedy (`t=0`, `effort=off`) | `36.0 tok/s` | `49.7 tok/s` (`27.3`) | **62.7 tok/s** (`18.4`, max `67.4`) |
| Thinking ON (`t=1.0`, `effort=on`, 300 tok) | `30.1 tok/s` | `41.1 tok/s` (`22.2`) | **56.4 tok/s** (`15.1`) |

### Sixcat `v0.9.0` `challenge-v2` 64K (1× DGX Spark, `VISION=0 SLOTS=4`, `t=1.0`, thinking on)

`120/120` completed in a single `230.5 min` segment (`0` errors, `0` prefix-cache restore failures): **`80.83%` overall (`97/120`)** — Knowledge `65`, Math `100`, Truth `45`, Instruct `95`, Code `95`, Tools `85` — **`987,460` completion tokens** at **`71.4 tok/s`** sustained aggregate throughput.

## Quick start

Run from inside `dgx-spark/` on a DGX Spark (after requesting HF access and logging in with `hf auth login`):

```bash
cd dgx-spark

# Default: full VLM vision ON, 262K context, SLOTS=1, bundled DSpark auto
bash scripts/run.sh

# 4-slot text-only serving (batched DSpark across all 4 concurrent streams)
VISION=0 SLOTS=4 KV_TOKENS=286720 bash scripts/run.sh

# Also run single-stream (and concurrency when SLOTS>=4) benchmarks after smoke passes
RUN_BENCH=1 bash scripts/run.sh
```

Stop the server cleanly at any time:

```bash
bash scripts/guard.sh stop
```

See [`dgx-spark/README.md`](dgx-spark/README.md) for step-by-step commands, full verification output, optional switches (including opt-in `NVFP4_PREFILL=1`), and troubleshooting, and [`AGENTS.md`](AGENTS.md) for the automation contract.

## Pinned revisions

- **Engine (`REXL3`):** [`REXL3/REXL3` PR `#295`](https://github.com/REXL3/REXL3/pull/295) (`engine/ling-3-3-flash` @ `4828c7d5081cceb1d8c70f50aec8027aa8ee44d3`, built from source for `sm_121a` with Rust `1.89.0` and CUDA `13.0`)
- **Quantized pack:** [`vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw`](https://huggingface.co/vcruz305/Ling-3.3-Flash-SAGE-REXL3-1.60bpw) @ `ddace83cbe200972958b1e091f594c5c657f579a` (`45` payload files pinned in [`dgx-spark/SHA256SUMS.1.60bpw`](dgx-spark/SHA256SUMS.1.60bpw))
- **Upstream base model:** [`inclusionAI/Ling-3.3-flash`](https://huggingface.co/inclusionAI/Ling-3.3-flash) (MIT)
- **Upstream draft model (bundled in `dspark/`):** [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (MIT)

## License

Recipe scripts and documentation are MIT-licensed ([`LICENSE`](LICENSE)). Upstream model weights remain under their upstream MIT licenses.
