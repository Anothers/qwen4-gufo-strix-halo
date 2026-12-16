# Strix Halo（8060S · 纯 GPU）× Qwen4-35B-A3B 深度定制版 Gufo

[English](README.md) | [中文说明](README_CN.md) | [上游 Gufo 原版说明](docs/UPSTREAM_README.md)

基于 [gufo-org/gufo](https://github.com/gufo-org/gufo)（MIT 协议）面向 **AMD Strix Halo**（`Ryzen AI Max+ 395` / `Radeon 8060S`, `gfx1151`, 128 GB 统一内存）深度定制的 `Qwen4-35B-A3B` 纯 GPU 高性能推理源码。

---

## 性能实测

- **平台**：Ryzen AI Max+ 395 / Radeon 8060S（`gfx1151`，**纯 GPU 零 NPU**）/ 128GB LPDDR5X / 定制 Gufo（ROCm 10.0）
- **配置**：`Q4_K_parity` + 满挂 LoRA（`220/220`）+ `MTP v2`（`Q8D_Q4E`）+ `BF16 Vision` + **无损 FP16 KV** + `524K` 上下文 + `4` 并发

### 1. 预填充 & 标准 `gufo bench`（tok/s）

| 口径 | 4K / 8K | 16K / 18K | 32K | 备注 |
|---|---:|---:|---:|---|
| **`gufo bench`（4K 块）** | `4,149` / `4,182` | **`4,206`** | `4,142` | 峰 **`4,257`**；`tg128` **`185.9`**（峰 `187.6`，无 MTP `77.7`） |
| **纯 GPU 16K 宽块** *(独立 `serve`，无 MTP/缓存)* | `4,223` *(8K)* | **`4,365`** *(16K)* | `4,339` | 纯 GPU 算子主体峰值 **`4,480 tok/s`** |
| **满配生产 API** *(LoRA + MTP + 视觉 + 524K + 缓存)* | **`4,127`** *(8K)* | `4,088` *(18K)* | `4,095` | 8K 首字延迟 **`1.98 s`**（全冷无缓存） |

### 2. 1–4 路并发生成（满配生产 API，`T = 0`，全冷请求）

| 场景 | 并发 | 引擎解码聚合（tok/s） | 单路均值（tok/s） | 端到端 E2E（tok/s） |
|---|---:|---:|---:|---:|
| **Code Editing**（~1.3K 真实源码改写） | 1 / 2 / 3 / 4 | `334.4` / `337.4` / `354.4` / **`363.0`** | `334.4` / `168.7` / `118.1` / `90.7` | `299.5` / `301.8` / `310.9` / **`314.9`** |
| **Structured**（官方 `json_records`） | 1 / 2 / 3 / 4 | `184.9` / `234.5` / `275.3` / **`334.7`** | `184.9` / `117.3` / `91.8` / `83.7` | `169.5` / `201.5` / `231.5` / **`288.6`** |
| **代码生成**（C++/Py/Rust/Go） | 1 / 2 / 3 / 4 | `169.3` / `225.0` / `276.2` / **`283.9`** | `169.3` / `112.5` / `92.1` / `71.0` | `159.5` / `201.6` / `245.3` / **`247.9`** |
| **中文高思**（`reasoning=high`） | 1 / 2 / 3 / 4 | `104.2` / `148.5` / `181.2` / **`200.3`** | `104.2` / `74.2` / `60.4` / `50.1` | `100.4` / `140.1` / `165.2` / **`181.6`** |

> **质量校验**：纯 GPU 零 NPU · 无损 FP16 KV · `T=0` 21 题 `0/42` 逐位零漂移 · 34K 大海捞针 `3/3 PASS` · BF16 视觉 `PASS` · 全部定制 HIP 内核 `0 spill`。

---

## 核心优化清单（相对上游 `gufo` 14 个独立提交）

1. **F16 LoRA 预合并缓存（`200/200`）与 `110` 投影视图预打包**：消除运行期反量化与适配开销，满挂 `220/220` 业务 LoRA 零掉速。
2. **单波 `32×256` GDN WY WMMA V2 内核**（`1678c4d`）：取消 `y_ring` 中间往返，零寄存器溢出、逐位一致。
3. **16K 宽块预填充 + 多切片 Panel 直出**（`49a201e`, `53ca697`）：支持 `GUFO_WIDE_PREFILL=1` 与热配 `GUFO_WIDE_PREFILL_CHUNK`（+128 尾块吸收），30 层 GDN `ssm_out` 与 10 层 QSA `attn_out` 直出 panel。
4. **Pair-Row Vec4 `HcCombine` 内核（LDS 降 80 倍）**（`ffda24c`, `47c93f1`）：LDS 由 `20,608 B` 压缩至 **`256 B`**，`block_out` 4 读合 1 读，双 token 配对共享归一化参数并启用非时态写回（`GUFO_NT_RES=1`）。
5. **零额外 LDS 稀疏注意力封顶（`kWmmaUnionCap=640`）**（`1123202`）：移植上游 PR `#2062` 至双注意力内核并复用空闲 `k_lds`，32K QSA 耗时直降 `192 ms`，支持 `GUFO_SPARSE_UNION_CAP=0` 随时切回无封顶精确模式。
6. **Wave32 Q4_K 解码、MoE 分组复用、共享专家融合与多路批量校验**：同时合入上游 PR `#1759/#1814/#1861/#1935/#1937/#2018/#2035/#2068`。
7. **视觉编码器 GPU LRU EmbedCache**：支持重复多模态图像单飞去重与显存零闲置占用。

---

## 编译与运行

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DGUFO_EXTENSIONS=qwen4_35b_a3b \
  -DBUILD_TESTING=OFF

cmake --build build --target gufo
```

推荐启动环境变量：
```bash
export GPU_MAX_HW_QUEUES=1
export GUFO_STABLE_PREFILL=1
export GUFO_SHARE_COMPLETE=1
export GUFO_NT_RES=1
export GUFO_BATCH_ATTN=1
export GUFO_GDN_WY_WMMA=1
export GUFO_WIDE_PREFILL=1
export GUFO_SPARSE_UNION_CAP=640
```

## 致谢与协议

本项目基于 [gufo-org/gufo](https://github.com/gufo-org/gufo) 二次开发，遵循原仓库 **MIT License**（见 [LICENSE](LICENSE)）。
