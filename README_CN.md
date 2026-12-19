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

### 3. `W8`（`v1.1.0`）新增无损优化亮点

- **带行号代码 Prompt Lookup 加速（`#2140`）**：自动剥离 `12: ` / `cat -n` / `12→` 等编码 Agent 行号前缀参与投机后缀匹配，带行号源码改写成功触发 `lookup_accepted` 加速（线上局部编辑 `decode 193.36 tok/s`）。
- **`top_k=0` 全词表采样二分验证（`#2140`）**：用精确 `O(V)` 二分 `ProposalSupport` 替代每步 `O(V log V)` 全词表排序，`T=0.7, top_k=0` 采样实测单路 `133.57 tok/s`、四路 `182.82 tok/s`。
- **深上下文与解码核函数升级（`#2088`）**：固定网格 `SelectScoreKernel`（`kSelectScoreGroups=128` 消除 524K 空 wave）、`side_stream_` 重叠 `IndexerDecodeFused`、chunk-first epilogue/MTP 网格、LDS `PenaltyArgmaxSpanKernel` 与 `2×16` sketch 几何——**32K 深上下文解码达 `133.21 tok/s`（PP `4,113.3 tok/s`）**，**`T0_21` 四路达 `221.45 tok/s`**（`0/42` 逐位零漂移）。
- **4-token Indexer Block 提前池化（`#2151`，快照 `v21`）**：每轮提前池化已完成块，单份前缀缓存快照体积缩小约 **11–12 MiB**，跨预算复用耗时从 `2,176 ms → 590 ms` 且输出逐位一致。
- **工具调用 JSON 约束修复（`#2141`）**：支持无闭合字面量的 JSON 工具调用语法。
- **采样 MTP 停链门控调优（`v1.1.1` / `W9`）**：将 `kMtpSampledGateProbability` 从 `0.95` 下调至 **`0.80`**（`greedy` 分支不动，继续走 ICLR 2025 精确联合块验证 `VerifyMtpBlock`），**5 项 `T=1.0` 测试全部上涨、均值 `+4.97%`**（真实高思编程 `ThinkCode_T1` **`+7.78%`**，`107.34 → 115.69 tok/s`；`Golden_T1_High` 单路 **`+5.18%`** / 四路 **`+3.13%`**；`Sampled_T1_Off` 单路 **`+4.65%`** / 四路 **`+4.12%`**）。

---

## 为什么满挂 `220/220` LoRA？—— 质量收益与零损耗工程优化

社区常见跑分通常会卸掉 LoRA 以免拖慢速度，但真实代码与推理业务需要全层挂载微调适配器。我们采用开源社区作者 [@wolfiesch](https://huggingface.co/wolfiesch) 发布的 **[wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)**（编码 Agent 微调 LoRA，`r=16, alpha=32, scale=1.0`，原始 F16 GGUF 仅 `36.56 MiB`），完整绑定全部 40 层共 **`220/220` 对 LoRA 权重**：
- **10 层全注意力（QSA）**：`q_proj / k_proj / v_proj / o_proj`
- **30 层线性注意力（GDN）**：`in_proj_qkv`（自动块对角拆分 `block_diag_split=30`）、`in_proj_z / out_proj`
- **40 层共享专家（Shared Expert）**：`gate_proj / up_proj / down_proj`

### 1. 挂载 LoRA 的实测收益（`scale=1.0` vs 原生裸基座）

| 评测集 | 原生裸基座 | 满挂 `220/220` LoRA | 实际收益 |
|---|---:|---:|---|
| **Hard15**（高难代码 + 多轮 Agent + 复杂推理） | `8/15`（53.3%）· `60,135 tok` · `443.1 s` | **`10/15`（66.7%）** · **`52,566 tok`** · **`378.5 s`** | **通过率 `+13.4%`**（推理满分 `5/5`）、**token `-12.6%`**、**总耗时 `-14.6%`** |
| **Golden20**（长思维链压力题） | `269,993 tok` · `2,352.2 s` | **`187,782 tok`** · **`1,812.7 s`** | **砍掉 `30.5%` 冗余废话思考**、**端到端提速 `22.9%`** |
| **12 题综合（代码 / 中文 / 视觉）** | `12/12` · `7,566 tok` · MTP 接受率 `65.98%` | `12/12` · **`6,431 tok`** · MTP 接受率 **`68.57%`** | **输出精简 `-15.0%`**（代码 `-22.9%`），**MTP 接受率反升 `+2.6%`** |

### 2. 针对 LoRA 的 5 项核心优化（把 `-16.9%` 掉速逆转为“挂了比不挂更快”）

未优化前，动态跑完 220 对 `B(A(x))` 会让 16K 预填充暴跌 **`-16.9%`**（`3,253 → 2,704 tok/s`）、解码掉 **`-8.6%`**（`128.6 → 117.6 tok/s`）。我们做了五层针对性改造：

1. **加载期 F16 预合并权重缓存（`f16_cache=200/200`，`2.62 GiB`，启动仅 `114 ms`）**（`lora_adapter.hip`）：
   - 启动时直接将主权重反量化并执行 `W_merged = W_base + (alpha/r) * scale * (B @ A)` 常驻显存，既**避免了离线合并再做 Q4 重导致的“量化死区”精度损失**，又保留了无需改 GGUF、随时按环境变量切换 `scale`/适配器的灵活性。
2. **110 组预打包 Panel 投影视图（`[PP_W5]`）**（`pp_projection.hpp`）：
   - 预填充直接消费 F16 合并缓存的硬件分块视图，**同时省去运行期动态 LoRA 计算 + Q4/Q8 实时反量化两道开销**。
   - **同机 `gufo bench` 实测**：满挂 `220/220` LoRA（`pp4096=4,149` / `pp16384=4,206`）反而**快于不挂 LoRA**（`pp4096=4,110` / `pp16384=4,197`）。
3. **GDN 30 层块对角自动拆分绑定（`block_diag_split=30`）**：
   - 将 PEFT 的 `linear_attn.in_proj_qkv` 精准拆配到 Gufo 融合张量布局，实现 `220/220` 零遗漏全绑定。
4. **低批量解码专用 HIP 内核与 F16 算法固化**：
   - 针对未入缓存路径手写循环展开 + 激活复用内核，并固化 16 组 hipBLASLt F16 矩阵算法（`GUFO_QWEN4_F16_ALGOS`），确保多并发下 **`0/42` 逐位零漂移**。
5. **对齐 LoRA 分布的专用 MTP v2 草稿头（`Q8D_Q4E`）**：
   - 防止 LoRA 改变输出分布拖垮投机解码，满挂 LoRA 下单/四路草稿接受率仍高达 **`85.9%` / `88.9%`**。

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

- **LoRA 与配套 MTP 草稿头**：感谢 [@wolfiesch](https://huggingface.co/wolfiesch) 开源 **[wolfiesch/Qwen4-35B-A3B-omp-v3-lora](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora)** 与 **[wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF](https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-mtp-GGUF)**。
- **基座模型**：**[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)**。
- **推理引擎上游**：本项目基于 [gufo-org/gufo](https://github.com/gufo-org/gufo) 二次开发，遵循原仓库 **MIT License**（见 [LICENSE](LICENSE)）。
