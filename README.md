# Qwen4-35B-A3B on AMD Strix Halo (`gfx1151`, Pure GPU) — Custom Gufo

[English](README.md) | [中文说明](README_CN.md) | [Upstream Gufo README](docs/UPSTREAM_README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-2f5d3a.svg)](LICENSE)
[![Target: gfx1151](https://img.shields.io/badge/AMD_GPU-Radeon_8060S_(gfx1151)-ed1c24.svg)](#)
[![KV Cache: FP16](https://img.shields.io/badge/KV_Cache-FP16_Lossless-0a7ea4.svg)](#)
[![Parity: Bit-Exact](https://img.shields.io/badge/T%3D0_Parity-0%2F42_Bit--Exact-2f5d3a.svg)](#)

High-throughput **pure-GPU (no NPU)** ROCm/HIP kernel, scheduler, and LoRA optimizations for **Qwen4-35B-A3B** on **AMD Strix Halo** (`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`, 128 GB LPDDR5X unified memory), built on top of [gufo-org/gufo](https://github.com/gufo-org/gufo) (MIT License).

---

## Performance Summary

- **Hardware**: AMD Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`, **Pure GPU — XDNA2 NPU unused**) / 128 GB LPDDR5X / ROCm 10.0
- **Stack**: `Qwen4-35B-A3B` (`Q4_K_parity`) + Full LoRA (`220/220` pairs, `scale=1.0`, F16 pre-merged cache `200/200`) + `MTP v2` (`Q8D_Q4E`) + `BF16 Vision` + **Unquantized FP16 KV Cache** + `524K` Context + `4` Concurrent Sessions

### 1. Prefill & Standard `gufo bench` (`tok/s`)

| Measurement | 4K / 8K | 16K / 18K | 32K | Notes |
|---|---:|---:|---:|---|
| **`gufo bench` (4K fixed chunk)** | `4,149` / `4,182` | **`4,206`** | `4,142` | Peak **`4,257`**; `tg128` **`185.9`** (peak `187.6`; base w/o MTP `77.7`) |
| **Pure-GPU 16K Wide Prefill** *(standalone `serve`, no MTP/cache)* | `4,223` *(8K)* | **`4,365`** *(16K)* | `4,339` | Pure GPU kernel body peak **`4,480 tok/s`** (`16K`, `3.36 s`) |
| **Full-Stack Production API** *(LoRA + MTP + Vision + 524K + Cache)* | **`4,127`** *(8K)* | `4,088` *(18K)* | `4,095` | `8K` cold TTFT **`1.98 s`** (uncached) |

### 2. Multi-Stream Serving Decode (`1–4` Concurrent, Production API, `T = 0`, Uncached)

| Workload | Streams | Engine Decode Agg (`tok/s`) | Per-Stream Avg (`tok/s`) | End-to-End E2E (`tok/s`) |
|---|---:|---:|---:|---:|
| **Code Editing** *(~1.3K-tok real Python file edit)* | 1 / 2 / 3 / 4 | `334.4` / `337.4` / `354.4` / **`363.0`** | `334.4` / `168.7` / `118.1` / `90.7` | `299.5` / `301.8` / `310.9` / **`314.9`** |
| **Structured JSON** *(official Gufo `json_records`)* | 1 / 2 / 3 / 4 | `184.9` / `234.5` / `275.3` / **`334.7`** | `184.9` / `117.3` / `91.8` / `83.7` | `169.5` / `201.5` / `231.5` / **`288.6`** |
| **Code Generation** *(C++/Python/Rust/Go from scratch)* | 1 / 2 / 3 / 4 | `169.3` / `225.0` / `276.2` / **`283.9`** | `169.3` / `112.5` / `92.1` / `71.0` | `159.5` / `201.6` / `245.3` / **`247.9`** |
| **Chinese High-Reasoning** *(`reasoning=high`)* | 1 / 2 / 3 / 4 | `104.2` / `148.5` / `181.2` / **`200.3`** | `104.2` / `74.2` / `60.4` / `50.1` | `100.4` / `140.1` / `165.2` / **`181.6`** |

> **Verification**: Pure GPU (0 NPU) · FP16 KV Cache · `T=0` 21-prompt suite **`0/42` bit-exact** (1x & 4x) · 34K Needle-in-a-Haystack (10%/50%/90%) **`3/3 PASS`** · BF16 Vision **`PASS`** · Zero register spills (`spill=0`) across all custom HIP kernels.

### 3. `W8` (`v1.1.0`) Highlights — Upstream High-Value Lossless Ports

- **Numbered-line Prompt Lookup (`#2140`)**: Automatically strips line-number prefixes (`12: `, `cat -n`, `12→`) during speculative suffix matching for coding agents; live surgical edit verified with `lookup_accepted` active (`193.36 tok/s` decode).
- **Binary-Search Full-Vocab Sampled Verification (`#2140`)**: Replaces `O(V)` sort on `top_k=0` sampled speculative verification with exact `O(V)` binary-search `ProposalSupport` (`133.57 tok/s` C1 / `182.82 tok/s` C4 at `T=0.7, top_k=0`).
- **Deep-Context & Decode Kernel Upgrades (`#2088`)**: Fixed-grid `SelectScoreKernel` (`kSelectScoreGroups=128`), side-stream overlapped `IndexerDecodeFused`, chunk-first epilogue/MTP grids, LDS `PenaltyArgmaxSpanKernel`, and `2×16` sketch wave geometry — **`32K` deep-context decode reaches `133.21 tok/s`** (`PP 4,113.3 tok/s`) and **`T0_21 C4` reaches `221.45 tok/s`** (`0/42` bit-exact).
- **Eager 4-Token Indexer Block Pooling (`#2151`, Snapshot Payload `v21`)**: Pools completed indexer blocks on every pass (before the 2,048-token budget too), shrinking each prefix checkpoint by **~11–12 MiB** with bit-identical post-budget cache hits (`2,176 ms → 590 ms`).
- **Tool-Call JSON Constraint Fix (`#2141`)**: Allows JSON tool-call syntax without requiring a closing literal.
- **Sampled MTP Draft Gate Tuning (`v1.1.1` / `W9`)**: Lowered `kMtpSampledGateProbability` from `0.95` → `0.80` (`greedy` unchanged, still exact under ICLR 2025 `VerifyMtpBlock`), delivering **`+4.97%` mean `T=1.0` speedup across 5 suites** (`ThinkCode_T1` **`+7.78%`**, `107.34 → 115.69 tok/s`; `Golden_T1_High` C1 **`+5.18%`** / C4 **`+3.13%`**; `Sampled_T1_Off` C1 **`+4.65%`** / C4 **`+4.12%`**).

---

## Why Full `220/220` LoRA — Quality Gains & Zero-Tax Optimization

Most community benchmarks drop LoRA adapters to avoid runtime overhead. In real coding/reasoning production, we keep **[wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)** (`r=16, alpha=32, scale=1.0`, `36.56 MiB` F16 GGUF, coding-agent LoRA by [@wolfiesch](https://huggingface.co/wolfiesch)) bound to **all `220/220` target projections** across all 40 layers:
- **10 QSA layers**: `q_proj`, `k_proj`, `v_proj`, `o_proj` (40 pairs)
- **30 GDN (Gated DeltaNet) layers**: `in_proj_qkv` (`block_diag_split=30`), `in_proj_z`, `out_proj` (60/90 split-mapped pairs)
- **40 Shared-Expert MLP layers**: `gate_proj`, `up_proj`, `down_proj` (120 pairs)

### 1. Measured Quality & Thinking-Efficiency Gains (`LoRA scale=1.0` vs Stock Base)

| Eval Suite | Stock Base | Full `220/220` LoRA | Gain |
|---|---:|---:|---|
| **Hard15** *(hard coding + multi-turn agent + reasoning)* | `8/15` (53.3%) · `60,135 tok` · `443.1 s` | **`10/15` (66.7%)** · **`52,566 tok`** · **`378.5 s`** | **`+13.4 pt` accuracy**, **`-12.6%` tokens**, **`-14.6%` wall time** |
| **Golden20** *(long-horizon thinking stress)* | `269,993 tok` · `2,352.2 s` | **`187,782 tok`** · **`1,812.7 s`** | **`-30.5%` redundant thinking**, **`-22.9%` wall time** |
| **12-Task Coding / Chinese / Vision Suite** | `12/12` · `7,566 tok` · MTP accept `65.98%` | `12/12` · **`6,431 tok`** · MTP accept **`68.57%`** | **`-15.0%` tokens** (coding `-22.9%`), **`+2.6 pt` MTP accept** |

### 2. How We Turned `-16.9%` LoRA Tax Into a Net Speedup

Naive runtime LoRA (`B(A(x))` per layer) originally dropped `16K` prefill by **`-16.9%`** (`3,253 → 2,704 tok/s`) and decode by **`-8.6%`** (`128.6 → 117.6 tok/s`). We eliminated this penalty end-to-end:

1. **Load-Time F16 Pre-Merged Weight Cache (`f16_cache=200/200`, `2.62 GiB`, `114 ms` build)** (`lora_adapter.hip`):
   - At startup, base weights are dequantized and merged in memory (`W_merged = W_base + (alpha/r) * scale * (B @ A)`) into permanent F16 slabs — **no offline re-quantization** (avoiding quantization dead-zones where small LoRA deltas get rounded away in `Q4_K`), while preserving instant `GUFO_QWEN4_LORA_SCALE` / adapter hot-swapping.
2. **110 Packed Panel Projection Views (`[PP_W5]`)** (`pp_projection.hpp`):
   - Prefill consumes the pre-merged F16 cache directly as hardware-tiled panel views, **skipping both dynamic LoRA matmuls and live Q4/Q8 weight dequantization**.
   - **Measured result (`gufo bench`, identical machine)**: full `220/220` LoRA (`pp4096 = 4,149`, `pp16384 = 4,206`) is actually **faster than no-LoRA** (`pp4096 = 4,110`, `pp16384 = 4,197`).
3. **GDN Block-Diagonal Split Binding (`block_diag_split=30`)**:
   - Automatically splits and binds PEFT `linear_attn.in_proj_qkv` adapters across Gufo's fused GDN projection layouts so all `220/220` pairs execute cleanly with zero skipped layers.
4. **Dedicated Low-Batch Decode HIP Kernels & Pinned F16 Algos**:
   - Unrolled `lora_down`/`lora_up` HIP kernels with activation reuse for non-cached paths, plus 16 pinned hipBLASLt F16 algorithms (`GUFO_QWEN4_F16_ALGOS`) for deterministic **`0/42` bit-exact** parity.
5. **LoRA-Aligned MTP v2 Draft Head (`Q8D_Q4E`)**:
   - Keeps speculative draft acceptance at **`85.9%` (1x) / `88.9%` (4x)** under the LoRA-adapted token distribution instead of degrading when strong adapters shift logits.

---

## Key Optimizations Over Upstream Gufo

All 14 commits on top of upstream `gufo` (`816c2f8`) are preserved with clean, auditable history:

1. **Zero-Overhead Pre-Merged F16 LoRA & Packed Projection Views** (`lora_adapter.hip`, `pp_projection.hpp`):
   - Pre-merges `200/200` F16 adapter pairs (`2.62 GiB`) and packs `110` projection views (`[PP_W5]`) directly for panel GEMM, eliminating live Q4/Q8 dequantization so full `220/220` LoRA runs with zero slowdown.
2. **Single-Wave `32×256` GDN WY WMMA V2 Kernel** (`1678c4d`):
   - Eliminates `y_ring` overhead in the 30 Gated DeltaNet layers (`vgpr=240, spill=0, priv=0`, 0-bit-diff).
3. **16K Wide Prefill & Multi-Slice Panel Outputs** (`49a201e`, `53ca697`):
   - Unlocks `16,512`-token wide prefill chunks (`GUFO_WIDE_PREFILL=1`, hot-configurable via `GUFO_WIDE_PREFILL_CHUNK` with `+128` tail absorption), shared `PackInput<2048>` via `BlasLt::GemmF16Pair`, and multi-slice direct panel outputs for 30L GDN `ssm_out` and 10L QSA `attn_out`.
4. **Pair-Row Vec4 `HcCombine` Kernel (80× LDS Reduction)** (`ffda24c`, `47c93f1`):
   - `HcCombineVec4PairRowsKernel` drops LDS usage from `20,608 B` to **`256 B`**, cuts `block_out` reads 4×→1×, shares `gamma`/`inject_w` across paired tokens (`vgpr=91/94, spill=0`), and uses non-temporal residual stores (`GUFO_NT_RES=1`).
5. **Zero-Extra-LDS Capped Sparse Attention (`kWmmaUnionCap=640`)** (`1123202`):
   - Ports upstream PR `#2062` `kWmmaUnionCap=640` (`GUFO_SPARSE_UNION_CAP`, set `0` for exact uncapped) to both `WmmaCausalAttentionKernel` and `CompactAttentionKernel` with 16-bit packed `high_index`, reusing idle 16B-aligned `k_lds` for **0 extra LDS bytes** (`32K` QSA `-192 ms`).
6. **Wave32 Q4_K Decode, Batched MoE & Speculative Verification** (`f538d8e..76d665d`, `16ea96e`):
   - Fused shared-expert gate/up, Wave32 Q4_K projection layouts, MoE expert grouping reuse, `BatchAttention`, HIP Graph decode capture, `Prompt Lookup + MTP v2`, plus ported upstream PRs `#1759`, `#1814`, `#1861`, `#1935`, `#1937`, `#2018`, `#2035`, `#2068`.
7. **In-Process GPU Vision EmbedCache** (`src/families/qwen/vision/encoder.hip`):
   - Zero-idle-VRAM LRU cache with single-flight dedup for repeated multimodal image frames.

---

## Build Instructions (Linux / ROCm / `gfx1151`)

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS=qwen4_35b_a3b \
  -DBUILD_TESTING=OFF

cmake --build build --target gufo
```

## Recommended Runtime Flags

```bash
export GPU_MAX_HW_QUEUES=1
export GUFO_STABLE_PREFILL=1
export GUFO_SHARE_COMPLETE=1
export GUFO_NT_RES=1
export GUFO_BATCH_ATTN=1
export GUFO_GDN_WY_WMMA=1
export GUFO_WIDE_PREFILL=1
export GUFO_SPARSE_UNION_CAP=640        # Set 0 for uncapped exact sparse prefill
# Optional: export GUFO_WIDE_PREFILL_CHUNK=8192 for lower mixed-concurrency TTFT
# Optional: export GUFO_QWEN4_LORA=/path/to/lora-f16.gguf GUFO_QWEN4_LORA_SCALE=1.0

./build/gufo serve \
  --host 127.0.0.1 --port 8081 --sessions 4 \
  llm \
  --model /path/to/Qwen4-35B-A3B-Q4_K_parity.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --speculative mtp --mtp-model /path/to/mtp-Q8D_Q4E.gguf \
  --context 524288 \
  --reasoning-effort high --reasoning-budget 10000
```

## Credits & License

- **LoRA & MTP Draft Weights**: **[wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)** and **[wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)** by [@wolfiesch](https://huggingface.co/wolfiesch).
- **Base Model**: **[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**.
- Built on **[gufo-org/gufo](https://github.com/gufo-org/gufo)** — huge thanks to the upstream Gufo contributors for the Strix Halo foundation and PRs `#1759`, `#1814`, `#1861`, `#1935`, `#1937`, `#2018`, `#2035`, `#2062`, `#2068`.
- Licensed under the **MIT License** — see [LICENSE](LICENSE).
