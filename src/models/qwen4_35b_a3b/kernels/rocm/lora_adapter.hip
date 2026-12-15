#include "src/models/qwen4_35b_a3b/kernels/rocm/lora_adapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/qwen4_35b_a3b/kernels/rocm/device_model.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

[[nodiscard]] inline std::uint16_t FloatToF16BitsHost(float f) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant = (mant | 0x00800000U) >> static_cast<std::uint32_t>(1 - exp);
    return static_cast<std::uint16_t>(sign | ((mant + 0x00001000U) >> 13U));
  }
  if (exp == 0xFF - 127 + 15) {
    if (mant == 0) return static_cast<std::uint16_t>(sign | 0x7C00U);
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mant >> 13U) | 1U);
  }
  if (exp > 30) return static_cast<std::uint16_t>(sign | 0x7C00U);
  mant += 0x00001000U;
  if (mant & 0x00800000U) {
    mant = 0;
    ++exp;
    if (exp > 30) return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    (mant >> 13U));
}

[[nodiscard]] inline float Bf16BitsToFloatHost(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

bool ExtractToF16RowMajor(const GgufTensorInfo& info, std::vector<std::uint16_t>& dst,
                          std::uint64_t expected_elems, std::string* error_msg) {
  dst.resize(expected_elems);
  if (info.type == GgmlType::kF16) {
    std::memcpy(dst.data(), info.data, expected_elems * sizeof(std::uint16_t));
    return true;
  }
  if (info.type == GgmlType::kF32) {
    const auto* src = static_cast<const float*>(info.data);
    for (std::uint64_t i = 0; i < expected_elems; ++i) {
      dst[i] = FloatToF16BitsHost(src[i]);
    }
    return true;
  }
  if (info.type == GgmlType::kBF16) {
    const auto* src = static_cast<const std::uint16_t*>(info.data);
    for (std::uint64_t i = 0; i < expected_elems; ++i) {
      dst[i] = FloatToF16BitsHost(Bf16BitsToFloatHost(src[i]));
    }
    return true;
  }
  if (error_msg) {
    *error_msg = "LoRA tensor " + std::string(info.name) + " has unsupported type " +
                 std::string(core::ToString(info.type));
  }
  return false;
}

struct PendingSlice {
  std::vector<std::uint16_t> a_f16;   // [rank, cols]
  std::vector<std::uint16_t> bt_f16;  // [rank, out_rows]
  std::uint32_t rank{0};
  std::uint32_t cols{0};
  std::uint32_t out_rows{0};
  std::uint32_t row_offset{0};
  float scale{1.0f};
  std::size_t a_byte_off{0};
  std::size_t bt_byte_off{0};
};

struct PendingBinding {
  DeviceTensor* target{nullptr};
  std::vector<PendingSlice> slices;
};

[[nodiscard]] constexpr std::size_t Align256(std::size_t n) noexcept {
  return (n + 255U) & ~std::size_t{255U};
}

__device__ __forceinline__ float Bf16BitsToFloat(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16U);
}

__device__ __forceinline__ std::uint16_t FloatToBf16Bits(float v) {
  std::uint32_t u = __float_as_uint(v);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
    return static_cast<std::uint16_t>((u >> 16U) | 0x0040U);
  }
  const std::uint32_t lsb = (u >> 16U) & 1U;
  u += 0x7FFFU + lsb;
  return static_cast<std::uint16_t>(u >> 16U);
}

__device__ __forceinline__ float4 UnpackHalf4(uint2 v) {
  const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
  const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 PackHalf4(float4 v) {
  const __half2 lo = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
  const __half2 hi = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
  uint2 out;
  out.x = *reinterpret_cast<const std::uint32_t*>(&lo);
  out.y = *reinterpret_cast<const std::uint32_t*>(&hi);
  return out;
}

__device__ __forceinline__ float4 UnpackBf164(uint2 v) {
  return make_float4(
      Bf16BitsToFloat(static_cast<std::uint16_t>(v.x & 0xFFFFU)),
      Bf16BitsToFloat(static_cast<std::uint16_t>(v.x >> 16U)),
      Bf16BitsToFloat(static_cast<std::uint16_t>(v.y & 0xFFFFU)),
      Bf16BitsToFloat(static_cast<std::uint16_t>(v.y >> 16U)));
}

__device__ __forceinline__ uint2 PackBf164(float4 v) {
  const std::uint32_t b0 = FloatToBf16Bits(v.x);
  const std::uint32_t b1 = FloatToBf16Bits(v.y);
  const std::uint32_t b2 = FloatToBf16Bits(v.z);
  const std::uint32_t b3 = FloatToBf16Bits(v.w);
  return make_uint2(b0 | (b1 << 16U), b2 | (b3 << 16U));
}

template <LoraFmt InFmt>
__device__ __forceinline__ float4 LoadInput4(const void* x, std::size_t row_off,
                                             std::uint32_t k4) {
  if constexpr (InFmt == LoraFmt::kF32) {
    const auto* p = static_cast<const float*>(x) + row_off;
    return reinterpret_cast<const float4*>(p)[k4];
  } else if constexpr (InFmt == LoraFmt::kF16) {
    const auto* p = static_cast<const __half*>(x) + row_off;
    return UnpackHalf4(reinterpret_cast<const uint2*>(p)[k4]);
  } else {
    const auto* p = static_cast<const std::uint16_t*>(x) + row_off;
    return UnpackBf164(reinterpret_cast<const uint2*>(p)[k4]);
  }
}

template <LoraFmt InFmt>
__device__ __forceinline__ float LoadInput1(const void* x, std::size_t idx) {
  if constexpr (InFmt == LoraFmt::kF32) {
    return static_cast<const float*>(x)[idx];
  } else if constexpr (InFmt == LoraFmt::kF16) {
    return __half2float(static_cast<const __half*>(x)[idx]);
  } else {
    return Bf16BitsToFloat(static_cast<const std::uint16_t*>(x)[idx]);
  }
}

template <LoraFmt OutFmt>
__device__ __forceinline__ void AddOutput1(void* dst, std::size_t idx, float delta) {
  if constexpr (OutFmt == LoraFmt::kF32) {
    static_cast<float*>(dst)[idx] += delta;
  } else if constexpr (OutFmt == LoraFmt::kF16) {
    auto* p = static_cast<__half*>(dst);
    p[idx] = __float2half_rn(__half2float(p[idx]) + delta);
  } else {
    auto* p = static_cast<std::uint16_t*>(dst);
    p[idx] = FloatToBf16Bits(Bf16BitsToFloat(p[idx]) + delta);
  }
}

template <LoraFmt OutFmt>
__device__ __forceinline__ void AddOutput4(void* dst, std::size_t elem_off, float4 d) {
  if constexpr (OutFmt == LoraFmt::kF32) {
    auto* p = reinterpret_cast<float4*>(static_cast<float*>(dst) + elem_off);
    float4 cur = *p;
    cur.x += d.x; cur.y += d.y; cur.z += d.z; cur.w += d.w;
    *p = cur;
  } else if constexpr (OutFmt == LoraFmt::kF16) {
    auto* p = reinterpret_cast<uint2*>(static_cast<__half*>(dst) + elem_off);
    float4 cur = UnpackHalf4(*p);
    cur.x += d.x; cur.y += d.y; cur.z += d.z; cur.w += d.w;
    *p = PackHalf4(cur);
  } else {
    auto* p = reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(dst) + elem_off);
    float4 cur = UnpackBf164(*p);
    cur.x += d.x; cur.y += d.y; cur.z += d.z; cur.w += d.w;
    *p = PackBf164(cur);
  }
}

// Fast decode-width Down kernel: 1 single Wave32 per (global_r, token), ZERO barriers/shared mem!
// Supports 1..3 slices in a single launch (fuses ssm_in 2-slice and attn_qkv 3-slice).
struct MultiLoraDesc {
  const __half* a[LoraBinding::kMaxSlices];
  const __half* b_t[LoraBinding::kMaxSlices];
  std::uint32_t rank[LoraBinding::kMaxSlices];
  std::uint32_t rank_off[LoraBinding::kMaxSlices];
  std::uint32_t out_rows[LoraBinding::kMaxSlices];
  std::uint32_t row_offset[LoraBinding::kMaxSlices];
  std::uint32_t blk_start[LoraBinding::kMaxSlices];
  std::uint32_t blk_end[LoraBinding::kMaxSlices];
  float scale[LoraBinding::kMaxSlices];
  std::uint32_t num_slices;
  std::uint32_t total_rank;
  std::uint32_t cols;
};

template <LoraFmt InFmt, int kMaxNt, int kBlockThreads>
__launch_bounds__(kBlockThreads) __global__ void LoraDownMultiWaveKernel(
    const void* __restrict__ x, MultiLoraDesc desc, float* __restrict__ mid,
    std::uint32_t n_tokens, std::uint32_t x_stride) {
  const std::uint32_t gr = blockIdx.x;
  const std::uint32_t t0 = blockIdx.y * static_cast<std::uint32_t>(kMaxNt);
  if (gr >= desc.total_rank || t0 >= n_tokens) return;
  const std::uint32_t nt =
      (n_tokens - t0 < static_cast<std::uint32_t>(kMaxNt))
          ? (n_tokens - t0)
          : static_cast<std::uint32_t>(kMaxNt);

  std::uint32_t si = 0;
  while (si + 1U < desc.num_slices && gr >= desc.rank_off[si + 1U]) {
    ++si;
  }
  const std::uint32_t r = gr - desc.rank_off[si];
  const std::uint32_t cols4 = desc.cols >> 2U;
  const auto* a4 = reinterpret_cast<const uint2*>(
      desc.a[si] + static_cast<std::size_t>(r) * desc.cols);

  float acc[kMaxNt];
#pragma unroll
  for (int dt = 0; dt < kMaxNt; ++dt) acc[dt] = 0.0f;

  if constexpr (kMaxNt == 1 && kBlockThreads == 32 && InFmt == LoraFmt::kF32) {
  #pragma unroll 4
  for (std::uint32_t k4 = threadIdx.x; k4 < cols4; k4 += kBlockThreads) {
    const float4 av = UnpackHalf4(a4[k4]);
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        const float4 xv = LoadInput4<InFmt>(
            x, static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * x_stride, k4);
        acc[dt] = fmaf(av.x, xv.x,
                       fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc[dt]))));
      }
    }
  }
  } else {
  for (std::uint32_t k4 = threadIdx.x; k4 < cols4; k4 += kBlockThreads) {
    const float4 av = UnpackHalf4(a4[k4]);
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        const float4 xv = LoadInput4<InFmt>(
            x, static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * x_stride, k4);
        acc[dt] = fmaf(av.x, xv.x,
                       fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc[dt]))));
      }
    }
  }
  }
  if constexpr (kBlockThreads == 32) {
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        float v = acc[dt];
        v += __shfl_down(v, 16, 32);
        v += __shfl_down(v, 8, 32);
        v += __shfl_down(v, 4, 32);
        v += __shfl_down(v, 2, 32);
        v += __shfl_down(v, 1, 32);
        if (threadIdx.x == 0U) {
          mid[static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * desc.total_rank + gr] =
              v * desc.scale[si];
        }
      }
    }
  } else {
    __shared__ float smem[kMaxNt][64];
    const std::uint32_t tid = threadIdx.x;
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        smem[dt][tid] = acc[dt];
      }
    }
    __syncthreads();
    if (tid < 32U) {
#pragma unroll
      for (int dt = 0; dt < kMaxNt; ++dt) {
        if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
          float v = smem[dt][tid] + smem[dt][tid + 32U];
          v += __shfl_down(v, 16, 32);
          v += __shfl_down(v, 8, 32);
          v += __shfl_down(v, 4, 32);
          v += __shfl_down(v, 2, 32);
          v += __shfl_down(v, 1, 32);
          if (tid == 0U) {
            mid[static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * desc.total_rank + gr] =
                v * desc.scale[si];
          }
        }
      }
    }
  }
}

// Fast 64-thread Multi-Slice Up+Add kernel (64 threads x float4 = 256 rows/WG):
// 4x more workgroups than 256-thread version + LDS-cached smid!
template <LoraFmt OutFmt, int kMaxNt>
__launch_bounds__(64) __global__ void LoraUpAddMultiVec4Kernel(
    const float* __restrict__ mid, MultiLoraDesc desc, void* __restrict__ out,
    std::uint32_t out_stride, void* __restrict__ out2,
    std::uint32_t out2_stride, std::uint32_t split_row,
    std::uint32_t n_tokens) {
  const std::uint32_t bx = blockIdx.x;
  const std::uint32_t t0 = blockIdx.y * static_cast<std::uint32_t>(kMaxNt);
  if (t0 >= n_tokens) return;
  const std::uint32_t nt =
      (n_tokens - t0 < static_cast<std::uint32_t>(kMaxNt))
          ? (n_tokens - t0)
          : static_cast<std::uint32_t>(kMaxNt);

  std::uint32_t si = 0;
  while (si + 1U < desc.num_slices && bx >= desc.blk_end[si]) {
    ++si;
  }
  const std::uint32_t local_bx = bx - desc.blk_start[si];
  const std::uint32_t out_rows = desc.out_rows[si];
  const std::uint32_t out_rows4 = out_rows >> 2U;
  const std::uint32_t j4 = local_bx * 64U + threadIdx.x;
  const std::uint32_t rank = desc.rank[si];
  const std::uint32_t r_base = desc.rank_off[si];
  const auto* bt4 = reinterpret_cast<const uint2*>(desc.b_t[si]);

  __shared__ float smid[kMaxNt][64];
  float4 acc[kMaxNt];
#pragma unroll
  for (int dt = 0; dt < kMaxNt; ++dt) acc[dt] = make_float4(0, 0, 0, 0);

  // One decode token and rank 16: the mid vector is wave-uniform.
  // Read it directly and expose independent B loads before the FMA chain.
  if (kMaxNt == 1 && OutFmt == LoraFmt::kF32 && rank == 16 && j4 < out_rows4) {
    const float* values = mid + std::size_t{t0} * desc.total_rank + r_base;
#pragma unroll
    for (unsigned r = 0; r < 16; ++r) {
      const float4 bv = UnpackHalf4(bt4[std::size_t{r} * out_rows4 + j4]);
      acc[0].x = fmaf(values[r], bv.x, acc[0].x);
      acc[0].y = fmaf(values[r], bv.y, acc[0].y);
      acc[0].z = fmaf(values[r], bv.z, acc[0].z);
      acc[0].w = fmaf(values[r], bv.w, acc[0].w);
    }
  } else if (kMaxNt != 1 || OutFmt != LoraFmt::kF32 || rank != 16) {
  for (std::uint32_t r0 = 0; r0 < rank; r0 += 64U) {
    const std::uint32_t rc = (rank - r0 < 64U) ? (rank - r0) : 64U;
    const std::uint32_t total = nt * rc;
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += 64U) {
      const std::uint32_t dt = idx / rc;
      const std::uint32_t rr = idx - dt * rc;
      smid[dt][rr] = mid[static_cast<std::size_t>(t0 + dt) * desc.total_rank + (r_base + r0 + rr)];
    }
    __syncthreads();
    if (j4 < out_rows4) {
      for (std::uint32_t rr = 0; rr < rc; ++rr) {
        const float4 bv = UnpackHalf4(bt4[static_cast<std::size_t>(r0 + rr) * out_rows4 + j4]);
#pragma unroll
        for (int dt = 0; dt < kMaxNt; ++dt) {
          if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
            const float m = smid[dt][rr];
            acc[dt].x = fmaf(m, bv.x, acc[dt].x);
            acc[dt].y = fmaf(m, bv.y, acc[dt].y);
            acc[dt].z = fmaf(m, bv.z, acc[dt].z);
            acc[dt].w = fmaf(m, bv.w, acc[dt].w);
          }
        }
      }
    }
    if (r0 + 64U < rank) __syncthreads();
  }

  }

  if (j4 < out_rows4) {
    const std::uint32_t gr = desc.row_offset[si] + (j4 << 2U);
    const bool to_out2 = (out2 != nullptr && split_row > 0U && gr >= split_row);
    void* dst = to_out2 ? out2 : out;
    const std::size_t stride = to_out2 ? out2_stride : out_stride;
    const std::size_t col = to_out2 ? (gr - split_row) : gr;
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        AddOutput4<OutFmt>(
            dst, static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * stride + col,
            acc[dt]);
      }
    }
  }
}

// Fused Wave32 Up+Add+SwiGLU for Shared-Expert Gate+Up decode/verify:
//   g = gate_out + B_gate @ mid_gate,  u = up_out + B_up @ mid_up,
//   gate_out = (g / (1 + expf(-g))) * u
template <int kMaxNt>
__launch_bounds__(32) __global__ void LoraUpAddSwigluF32Kernel(
    const float* __restrict__ mid, const __half* __restrict__ bt_gate,
    const __half* __restrict__ bt_up, std::uint32_t r_gate, std::uint32_t r_up,
    float* __restrict__ gate_out, const float* __restrict__ up_out,
    std::uint32_t out_rows, std::uint32_t n_tokens) {
  const std::uint32_t out_rows4 = out_rows >> 2U;
  const std::uint32_t j4 = blockIdx.x * 32U + threadIdx.x;
  const std::uint32_t t0 = blockIdx.y * static_cast<std::uint32_t>(kMaxNt);
  if (j4 >= out_rows4 || t0 >= n_tokens) return;
  const std::uint32_t nt =
      (n_tokens - t0 < static_cast<std::uint32_t>(kMaxNt))
          ? (n_tokens - t0)
          : static_cast<std::uint32_t>(kMaxNt);
  const std::uint32_t total_rank = r_gate + r_up;
  const auto* bg4 = reinterpret_cast<const uint2*>(bt_gate);
  const auto* bu4 = reinterpret_cast<const uint2*>(bt_up);

  float4 dg[kMaxNt];
  float4 du[kMaxNt];
#pragma unroll
  for (int dt = 0; dt < kMaxNt; ++dt) {
    dg[dt] = make_float4(0, 0, 0, 0);
    du[dt] = make_float4(0, 0, 0, 0);
  }
  if (kMaxNt == 1 && r_gate == 16 && r_up == 16) {
    const float* values = mid + std::size_t{t0} * 32;
#pragma unroll
    for (unsigned r = 0; r < 16; ++r) {
      const auto at = std::size_t{r} * out_rows4 + j4;
      const float4 bg = UnpackHalf4(bg4[at]);
      const float4 bu = UnpackHalf4(bu4[at]);
      dg[0].x = fmaf(values[r], bg.x, dg[0].x);
      dg[0].y = fmaf(values[r], bg.y, dg[0].y);
      dg[0].z = fmaf(values[r], bg.z, dg[0].z);
      dg[0].w = fmaf(values[r], bg.w, dg[0].w);
      du[0].x = fmaf(values[16 + r], bu.x, du[0].x);
      du[0].y = fmaf(values[16 + r], bu.y, du[0].y);
      du[0].z = fmaf(values[16 + r], bu.z, du[0].z);
      du[0].w = fmaf(values[16 + r], bu.w, du[0].w);
    }
  } else {
  for (std::uint32_t r = 0; r < r_gate; ++r) {
    const float4 bv = UnpackHalf4(bg4[static_cast<std::size_t>(r) * out_rows4 + j4]);
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        const float m =
            mid[static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * total_rank + r];
        dg[dt].x = fmaf(m, bv.x, dg[dt].x);
        dg[dt].y = fmaf(m, bv.y, dg[dt].y);
        dg[dt].z = fmaf(m, bv.z, dg[dt].z);
        dg[dt].w = fmaf(m, bv.w, dg[dt].w);
      }
    }
  }
  for (std::uint32_t r = 0; r < r_up; ++r) {
    const float4 bv = UnpackHalf4(bu4[static_cast<std::size_t>(r) * out_rows4 + j4]);
#pragma unroll
    for (int dt = 0; dt < kMaxNt; ++dt) {
      if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
        const float m =
            mid[static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * total_rank +
                (r_gate + r)];
        du[dt].x = fmaf(m, bv.x, du[dt].x);
        du[dt].y = fmaf(m, bv.y, du[dt].y);
        du[dt].z = fmaf(m, bv.z, du[dt].z);
        du[dt].w = fmaf(m, bv.w, du[dt].w);
      }
    }
  }
  }
  auto silu_mul = [](float g, float u) -> float {
    return (g * (1.0f / (1.0f + expf(-g)))) * u;
  };
#pragma unroll
  for (int dt = 0; dt < kMaxNt; ++dt) {
    if (kMaxNt == 1 || static_cast<std::uint32_t>(dt) < nt) {
      const std::size_t off =
          static_cast<std::size_t>(t0 + static_cast<std::uint32_t>(dt)) * out_rows;
      auto* gp = reinterpret_cast<float4*>(gate_out + off) + j4;
      const float4 g0 = *gp;
      const float4 u0 = reinterpret_cast<const float4*>(up_out + off)[j4];
      float4 res;
      res.x = silu_mul(g0.x + dg[dt].x, u0.x + du[dt].x);
      res.y = silu_mul(g0.y + dg[dt].y, u0.y + du[dt].y);
      res.z = silu_mul(g0.z + dg[dt].z, u0.z + du[dt].z);
      res.w = silu_mul(g0.w + dg[dt].w, u0.w + du[dt].w);
      *gp = res;
    }
  }
}

bool LoraF16CacheEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_QWEN4_LORA_F16_CACHE");
    if (v == nullptr || *v == '\0') return true;
    const std::string_view sv(v);
    return !(sv == "0" || sv == "off" || sv == "false" || sv == "OFF" || sv == "FALSE");
  }();
  return enabled;
}

std::uint32_t LoraDecodeMaxNt() {
  static const std::uint32_t max_nt = [] {
    const char* v = std::getenv("GUFO_QWEN4_LORA_DECODE_MAX_NT");
    if (v != nullptr && *v != '\0') {
      const long p = std::strtol(v, nullptr, 10);
      if (p == 1 || p == 2 || p == 4 || p == 8) return static_cast<std::uint32_t>(p);
    }
    return 8U;
  }();
  return max_nt;
}

std::uint32_t LoraDownBlockThreads(std::uint32_t cols) {
  static const int env_thr = [] {
    const char* v = std::getenv("GUFO_QWEN4_LORA_DOWN_THREADS");
    if (v != nullptr && *v != '\0') {
      const long p = std::strtol(v, nullptr, 10);
      if (p == 32 || p == 64) return static_cast<int>(p);
    }
    return 32;  // Wave32 zero-barrier exact parity
  }();
  (void)cols;
  return static_cast<std::uint32_t>(env_thr);
}

// General fallback kernels (arbitrary cols/out_rows/BF16/side_stream/non-blas paths)
template <LoraFmt InFmt>
__global__ void LoraDownGeneralKernel(const void* __restrict__ x,
                                      const __half* __restrict__ a,
                                      float* __restrict__ mid,
                                      std::uint32_t n_tokens,
                                      std::uint32_t cols,
                                      std::uint32_t x_stride,
                                      std::uint32_t rank) {
  constexpr int kThreads = 256;
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t t0 = blockIdx.y * 4U;
  if (r >= rank || t0 >= n_tokens) return;
  const std::uint32_t nt = (n_tokens - t0 < 4U) ? (n_tokens - t0) : 4U;
  const int tid = static_cast<int>(threadIdx.x);
  const __half* a_row = a + static_cast<std::size_t>(r) * cols;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const bool vec4 = ((cols & 3U) == 0U) && ((x_stride & 3U) == 0U);
  if (vec4) {
    const std::uint32_t cols4 = cols >> 2U;
    const auto* a4 = reinterpret_cast<const uint2*>(a_row);
    const std::size_t ro0 = static_cast<std::size_t>(t0) * x_stride;
    const std::size_t ro1 = static_cast<std::size_t>(t0 + 1U) * x_stride;
    const std::size_t ro2 = static_cast<std::size_t>(t0 + 2U) * x_stride;
    const std::size_t ro3 = static_cast<std::size_t>(t0 + 3U) * x_stride;
    for (std::uint32_t k4 = tid; k4 < cols4; k4 += kThreads) {
      const float4 av = UnpackHalf4(a4[k4]);
      const float4 x0 = LoadInput4<InFmt>(x, ro0, k4);
      acc0 = fmaf(av.x, x0.x, fmaf(av.y, x0.y, fmaf(av.z, x0.z, fmaf(av.w, x0.w, acc0))));
      if (nt > 1U) {
        const float4 x1 = LoadInput4<InFmt>(x, ro1, k4);
        acc1 = fmaf(av.x, x1.x, fmaf(av.y, x1.y, fmaf(av.z, x1.z, fmaf(av.w, x1.w, acc1))));
      }
      if (nt > 2U) {
        const float4 x2 = LoadInput4<InFmt>(x, ro2, k4);
        acc2 = fmaf(av.x, x2.x, fmaf(av.y, x2.y, fmaf(av.z, x2.z, fmaf(av.w, x2.w, acc2))));
      }
      if (nt > 3U) {
        const float4 x3 = LoadInput4<InFmt>(x, ro3, k4);
        acc3 = fmaf(av.x, x3.x, fmaf(av.y, x3.y, fmaf(av.z, x3.z, fmaf(av.w, x3.w, acc3))));
      }
    }
  } else {
    for (std::uint32_t k = tid; k < cols; k += kThreads) {
      const float av = __half2float(a_row[k]);
      acc0 = fmaf(av, LoadInput1<InFmt>(x, static_cast<std::size_t>(t0) * x_stride + k), acc0);
      if (nt > 1U) acc1 = fmaf(av, LoadInput1<InFmt>(x, static_cast<std::size_t>(t0 + 1U) * x_stride + k), acc1);
      if (nt > 2U) acc2 = fmaf(av, LoadInput1<InFmt>(x, static_cast<std::size_t>(t0 + 2U) * x_stride + k), acc2);
      if (nt > 3U) acc3 = fmaf(av, LoadInput1<InFmt>(x, static_cast<std::size_t>(t0 + 3U) * x_stride + k), acc3);
    }
  }

  for (int off = warpSize >> 1; off > 0; off >>= 1) {
    acc0 += __shfl_down(acc0, off);
    if (nt > 1U) acc1 += __shfl_down(acc1, off);
    if (nt > 2U) acc2 += __shfl_down(acc2, off);
    if (nt > 3U) acc3 += __shfl_down(acc3, off);
  }
  __shared__ float smem[4][16];
  const int lane = tid & (warpSize - 1);
  const int wid = tid / warpSize;
  const int nwaves = kThreads / warpSize;
  if (lane == 0) {
    smem[0][wid] = acc0;
    if (nt > 1U) smem[1][wid] = acc1;
    if (nt > 2U) smem[2][wid] = acc2;
    if (nt > 3U) smem[3][wid] = acc3;
  }
  __syncthreads();
  if (wid == 0) {
    float v0 = (lane < nwaves) ? smem[0][lane] : 0.0f;
    float v1 = (nt > 1U && lane < nwaves) ? smem[1][lane] : 0.0f;
    float v2 = (nt > 2U && lane < nwaves) ? smem[2][lane] : 0.0f;
    float v3 = (nt > 3U && lane < nwaves) ? smem[3][lane] : 0.0f;
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
      v0 += __shfl_down(v0, off);
      if (nt > 1U) v1 += __shfl_down(v1, off);
      if (nt > 2U) v2 += __shfl_down(v2, off);
      if (nt > 3U) v3 += __shfl_down(v3, off);
    }
    if (lane == 0) {
      mid[static_cast<std::size_t>(t0) * rank + r] = v0;
      if (nt > 1U) mid[static_cast<std::size_t>(t0 + 1U) * rank + r] = v1;
      if (nt > 2U) mid[static_cast<std::size_t>(t0 + 2U) * rank + r] = v2;
      if (nt > 3U) mid[static_cast<std::size_t>(t0 + 3U) * rank + r] = v3;
    }
  }
}

template <LoraFmt OutFmt>
__global__ void LoraUpAddGeneralKernel(const float* __restrict__ mid,
                                       const __half* __restrict__ b_t,
                                       void* __restrict__ out,
                                       std::uint32_t out_stride,
                                       void* __restrict__ out2,
                                       std::uint32_t out2_stride,
                                       std::uint32_t split_row,
                                       std::uint32_t n_tokens,
                                       std::uint32_t out_rows,
                                       std::uint32_t row_offset,
                                       std::uint32_t rank,
                                       float scale) {
  const std::uint32_t j = blockIdx.x * 256U + threadIdx.x;
  const std::uint32_t t0 = blockIdx.y * 4U;
  if (t0 >= n_tokens) return;
  const std::uint32_t nt = (n_tokens - t0 < 4U) ? (n_tokens - t0) : 4U;

  __shared__ float smid[4][64];
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (std::uint32_t r0 = 0; r0 < rank; r0 += 64U) {
    const std::uint32_t rc = (rank - r0 < 64U) ? (rank - r0) : 64U;
    const std::uint32_t total = nt * rc;
    if (threadIdx.x < total) {
      const std::uint32_t dt = threadIdx.x / rc;
      const std::uint32_t rr = threadIdx.x - dt * rc;
      smid[dt][rr] = mid[static_cast<std::size_t>(t0 + dt) * rank + (r0 + rr)] * scale;
    }
    __syncthreads();
    if (j < out_rows) {
      for (std::uint32_t rr = 0; rr < rc; ++rr) {
        const float bv = __half2float(b_t[static_cast<std::size_t>(r0 + rr) * out_rows + j]);
        acc0 = fmaf(smid[0][rr], bv, acc0);
        if (nt > 1U) acc1 = fmaf(smid[1][rr], bv, acc1);
        if (nt > 2U) acc2 = fmaf(smid[2][rr], bv, acc2);
        if (nt > 3U) acc3 = fmaf(smid[3][rr], bv, acc3);
      }
    }
    if (r0 + 64U < rank) __syncthreads();
  }
  if (j < out_rows) {
    const std::uint32_t gr = row_offset + j;
    const bool to_out2 = (out2 != nullptr && split_row > 0U && gr >= split_row);
    void* dst = to_out2 ? out2 : out;
    const std::size_t stride = to_out2 ? out2_stride : out_stride;
    const std::size_t col = to_out2 ? (gr - split_row) : gr;
    AddOutput1<OutFmt>(dst, static_cast<std::size_t>(t0) * stride + col, acc0);
    if (nt > 1U) AddOutput1<OutFmt>(dst, static_cast<std::size_t>(t0 + 1U) * stride + col, acc1);
    if (nt > 2U) AddOutput1<OutFmt>(dst, static_cast<std::size_t>(t0 + 2U) * stride + col, acc2);
    if (nt > 3U) AddOutput1<OutFmt>(dst, static_cast<std::size_t>(t0 + 3U) * stride + col, acc3);
  }
}

__global__ void NarrowF32ToF16Kernel(const float* __restrict__ src,
                                     __half* __restrict__ dst,
                                     std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    dst[i] = __float2half_rn(src[i]);
  }
}

[[nodiscard]] constexpr std::size_t ElemBytes(LoraFmt fmt) noexcept {
  return fmt == LoraFmt::kF32 ? 4U : 2U;
}

[[nodiscard]] constexpr hipDataType ToHipDataType(LoraFmt fmt) noexcept {
  switch (fmt) {
    case LoraFmt::kF32: return HIP_R_32F;
    case LoraFmt::kF16: return HIP_R_16F;
    case LoraFmt::kBF16: return HIP_R_16BF;
  }
  return HIP_R_32F;
}

void LaunchDownGeneral(LoraFmt fmt, const void* x, const __half* a, float* mid,
                       std::uint32_t n_tokens, std::uint32_t cols,
                       std::uint32_t x_stride, std::uint32_t rank,
                       hipStream_t stream) {
  const dim3 grid(rank, (n_tokens + 3U) / 4U);
  const dim3 block(256);
  switch (fmt) {
    case LoraFmt::kF32:
      hipLaunchKernelGGL(LoraDownGeneralKernel<LoraFmt::kF32>, grid, block, 0, stream,
                         x, a, mid, n_tokens, cols, x_stride, rank);
      break;
    case LoraFmt::kF16:
      hipLaunchKernelGGL(LoraDownGeneralKernel<LoraFmt::kF16>, grid, block, 0, stream,
                         x, a, mid, n_tokens, cols, x_stride, rank);
      break;
    case LoraFmt::kBF16:
      hipLaunchKernelGGL(LoraDownGeneralKernel<LoraFmt::kBF16>, grid, block, 0, stream,
                         x, a, mid, n_tokens, cols, x_stride, rank);
      break;
  }
}

void LaunchUpAddGeneral(LoraFmt fmt, const float* mid, const __half* b_t, void* out,
                        std::uint32_t out_stride, void* out2,
                        std::uint32_t out2_stride, std::uint32_t split_row,
                        std::uint32_t n_tokens, std::uint32_t out_rows,
                        std::uint32_t row_offset, std::uint32_t rank, float scale,
                        hipStream_t stream) {
  const dim3 grid((out_rows + 255U) / 256U, (n_tokens + 3U) / 4U);
  const dim3 block(256);
  switch (fmt) {
    case LoraFmt::kF32:
      hipLaunchKernelGGL(LoraUpAddGeneralKernel<LoraFmt::kF32>, grid, block, 0, stream,
                         mid, b_t, out, out_stride, out2, out2_stride, split_row,
                         n_tokens, out_rows, row_offset, rank, scale);
      break;
    case LoraFmt::kF16:
      hipLaunchKernelGGL(LoraUpAddGeneralKernel<LoraFmt::kF16>, grid, block, 0, stream,
                         mid, b_t, out, out_stride, out2, out2_stride, split_row,
                         n_tokens, out_rows, row_offset, rank, scale);
      break;
    case LoraFmt::kBF16:
      hipLaunchKernelGGL(LoraUpAddGeneralKernel<LoraFmt::kBF16>, grid, block, 0, stream,
                         mid, b_t, out, out_stride, out2, out2_stride, split_row,
                         n_tokens, out_rows, row_offset, rank, scale);
      break;
  }
}

// Try Tensor-Core hipBLAS GemmEx for one slice on prefill (n_tokens >= 32).
bool TryBlasGemmSlice(hipblasHandle_t blas, const LoraSlice& s,
                      const void* x, LoraFmt x_fmt, std::uint32_t x_stride,
                      void* out, LoraFmt out_fmt, std::uint32_t out_stride,
                      void* out2, std::uint32_t out2_stride,
                      std::uint32_t split_row, std::uint32_t chunk,
                      float* mid_scratch, hipStream_t /*stream*/) {
  // BF16 output with F16 inputs isn't universally supported in hipblasGemmEx; let Vec4 handle BF16 out.
  if (out_fmt == LoraFmt::kBF16) return false;
  const float one = 1.0f;
  const float zero = 0.0f;
  auto* mid_f16 = reinterpret_cast<__half*>(mid_scratch);

  if (x_fmt == LoraFmt::kF16) {
    // mid_f16 [rank, chunk] col-major = A^T [rank, cols] * X [cols, chunk]
    if (hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                      static_cast<int>(s.rank), static_cast<int>(chunk),
                      static_cast<int>(s.cols), &one,
                      s.a, HIP_R_16F, static_cast<int>(s.cols),
                      x, HIP_R_16F, static_cast<int>(x_stride),
                      &zero, mid_f16, HIP_R_16F, static_cast<int>(s.rank),
                      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) !=
        HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
  } else {
    // Run Down into float mid_scratch, then narrow into mid_f16 in place (safe: count*2 <= count*4, use upper half? No: write into separate offset or check capacity!).
    return false;
  }

  const hipDataType otype = ToHipDataType(out_fmt);
  const std::size_t oeb = ElemBytes(out_fmt);
  const std::uint32_t r_begin = s.row_offset;
  const std::uint32_t r_end = s.row_offset + s.out_rows;

  auto run_up = [&](const __half* b_ptr, int m_rows, void* dst, std::uint32_t col,
                    std::uint32_t stride) -> bool {
    if (m_rows <= 0) return true;
    void* c_ptr = static_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(col) * oeb;
    return hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                         m_rows, static_cast<int>(chunk), static_cast<int>(s.rank),
                         &s.scale,
                         b_ptr, HIP_R_16F, static_cast<int>(s.out_rows),
                         mid_f16, HIP_R_16F, static_cast<int>(s.rank),
                         &one, c_ptr, otype, static_cast<int>(stride),
                         HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) ==
           HIPBLAS_STATUS_SUCCESS;
  };

  if (out2 == nullptr || split_row == 0U || r_end <= split_row) {
    return run_up(s.b_t, static_cast<int>(s.out_rows), out, r_begin, out_stride);
  }
  if (r_begin >= split_row) {
    return run_up(s.b_t, static_cast<int>(s.out_rows), out2, r_begin - split_row,
                  out2_stride);
  }
  // Straddles split_row
  const std::uint32_t n1 = split_row - r_begin;
  const std::uint32_t n2 = s.out_rows - n1;
  return run_up(s.b_t, static_cast<int>(n1), out, r_begin, out_stride) &&
         run_up(s.b_t + n1, static_cast<int>(n2), out2, 0U, out2_stride);
}

bool TryAutoSplitBlockDiag(const PendingSlice& merged, std::uint32_t channels,
                           std::uint32_t value_dim, PendingSlice* out_qkv,
                           PendingSlice* out_z) {
  if (merged.rank < 2U || (merged.rank & 1U) != 0U ||
      merged.out_rows != channels + value_dim) {
    return false;
  }
  const std::uint32_t hr = merged.rank / 2U;
  for (std::uint32_t r = hr; r < merged.rank; ++r) {
    const std::uint16_t* row =
        merged.bt_f16.data() + static_cast<std::size_t>(r) * merged.out_rows;
    for (std::uint32_t j = 0; j < channels; ++j) {
      if ((row[j] & 0x7FFFU) != 0U) return false;
    }
  }
  for (std::uint32_t r = 0; r < hr; ++r) {
    const std::uint16_t* row =
        merged.bt_f16.data() + static_cast<std::size_t>(r) * merged.out_rows;
    for (std::uint32_t j = channels; j < merged.out_rows; ++j) {
      if ((row[j] & 0x7FFFU) != 0U) return false;
    }
  }

  const std::size_t a_half_elems = static_cast<std::size_t>(hr) * merged.cols;
  out_qkv->rank = hr;
  out_qkv->cols = merged.cols;
  out_qkv->out_rows = channels;
  out_qkv->row_offset = 0U;
  out_qkv->scale = merged.scale;
  out_qkv->a_f16.assign(merged.a_f16.begin(), merged.a_f16.begin() + a_half_elems);
  out_qkv->bt_f16.resize(static_cast<std::size_t>(hr) * channels);
  for (std::uint32_t r = 0; r < hr; ++r) {
    std::memcpy(out_qkv->bt_f16.data() + static_cast<std::size_t>(r) * channels,
                merged.bt_f16.data() + static_cast<std::size_t>(r) * merged.out_rows,
                channels * sizeof(std::uint16_t));
  }

  out_z->rank = hr;
  out_z->cols = merged.cols;
  out_z->out_rows = value_dim;
  out_z->row_offset = channels;
  out_z->scale = merged.scale;
  out_z->a_f16.assign(merged.a_f16.begin() + a_half_elems, merged.a_f16.end());
  out_z->bt_f16.resize(static_cast<std::size_t>(hr) * value_dim);
  for (std::uint32_t r = 0; r < hr; ++r) {
    std::memcpy(
        out_z->bt_f16.data() + static_cast<std::size_t>(r) * value_dim,
        merged.bt_f16.data() + static_cast<std::size_t>(hr + r) * merged.out_rows + channels,
        value_dim * sizeof(std::uint16_t));
  }
  return true;
}

}  // namespace

LoraAdapter::~LoraAdapter() {
  if (f16_cache_slab != nullptr) {
    (void)hipFree(f16_cache_slab);
    f16_cache_slab = nullptr;
  }
  if (device_slab != nullptr) {
    (void)hipFree(device_slab);
    device_slab = nullptr;
  }
}

std::unique_ptr<LoraAdapter> LoraAdapter::LoadGguf(
    const std::string& path, float user_scale, const Config& config,
    std::vector<DeviceLayer>& layers, std::string* error_msg) {
  auto reader = GgufReader::OpenFile(path, error_msg);
  if (!reader) return nullptr;

  const auto alpha_opt = reader->GetMetadataFloat32("adapter.lora.alpha");
  const float alpha = alpha_opt.value_or(0.0f);

  std::string full_sha;
  if (reader->GetData() != nullptr && reader->GetSize() > 0) {
    full_sha = crypto::Sha256Hex(
        {static_cast<const std::uint8_t*>(reader->GetData()), reader->GetSize()});
  } else {
    full_sha = "unknown000000000";
  }

  std::uint32_t total_lora_a = 0;
  for (const auto& t : reader->GetTensors()) {
    if (t.name.size() > 7 &&
        t.name.compare(t.name.size() - 7, 7, ".lora_a") == 0) {
      ++total_lora_a;
    }
  }

  auto adapter = std::make_unique<LoraAdapter>();
  adapter->path = path;
  adapter->sha256_hex = full_sha.substr(0, std::min<std::size_t>(16, full_sha.size()));
  adapter->alpha = alpha;
  adapter->user_scale = user_scale;

  std::vector<PendingBinding> pending;
  pending.reserve(layers.size() * 10);

  auto load_pair = [&](const std::string& base_name, std::uint32_t expected_cols,
                       std::uint32_t expected_rows, std::uint32_t row_offset,
                       PendingSlice* out_slice, bool* found) -> bool {
    *found = false;
    const auto* ta = reader->FindTensor(base_name + ".lora_a");
    const auto* tb = reader->FindTensor(base_name + ".lora_b");
    if (ta == nullptr && tb == nullptr) return true;
    if (ta == nullptr || tb == nullptr) {
      if (error_msg) *error_msg = "LoRA missing paired tensor for " + base_name;
      return false;
    }
    if (ta->dimensions.size() != 2 || tb->dimensions.size() != 2) {
      if (error_msg) *error_msg = "LoRA tensor " + base_name + " is not 2-D";
      return false;
    }
    const std::uint64_t a_cols = ta->dimensions[0];
    const std::uint64_t a_rank = ta->dimensions[1];
    const std::uint64_t b_rank = tb->dimensions[0];
    const std::uint64_t b_rows = tb->dimensions[1];
    if (a_cols != expected_cols || b_rows != expected_rows || a_rank != b_rank ||
        a_rank == 0) {
      if (error_msg) {
        *error_msg = "LoRA shape mismatch for " + base_name + ": lora_a=[" +
                     std::to_string(a_cols) + "," + std::to_string(a_rank) +
                     "] lora_b=[" + std::to_string(b_rank) + "," +
                     std::to_string(b_rows) + "], expected cols=" +
                     std::to_string(expected_cols) + " rows=" +
                     std::to_string(expected_rows);
      }
      return false;
    }
    PendingSlice s;
    s.rank = static_cast<std::uint32_t>(a_rank);
    s.cols = expected_cols;
    s.out_rows = expected_rows;
    s.row_offset = row_offset;
    const float eff_alpha = (alpha > 0.0f) ? alpha : static_cast<float>(s.rank);
    s.scale = (eff_alpha / static_cast<float>(s.rank)) * user_scale;
    if (!ExtractToF16RowMajor(*ta, s.a_f16, a_rank * a_cols, error_msg)) {
      return false;
    }
    std::vector<std::uint16_t> b_raw;
    if (!ExtractToF16RowMajor(*tb, b_raw, b_rows * b_rank, error_msg)) {
      return false;
    }
    s.bt_f16.resize(b_rank * b_rows);
    for (std::uint64_t j = 0; j < b_rows; ++j) {
      for (std::uint64_t r = 0; r < b_rank; ++r) {
        s.bt_f16[r * b_rows + j] = b_raw[j * b_rank + r];
      }
    }
    adapter->max_rank = std::max(adapter->max_rank, s.rank);
    ++adapter->bound_pairs;
    *out_slice = std::move(s);
    *found = true;
    return true;
  };

  auto add_single = [&](DeviceTensor* target, const std::string& name,
                        std::uint32_t cols, std::uint32_t rows) -> bool {
    if (target == nullptr || target->empty()) return true;
    PendingSlice s;
    bool found = false;
    if (!load_pair(name, cols, rows, 0, &s, &found)) return false;
    if (found) {
      PendingBinding pb;
      pb.target = target;
      pb.slices.push_back(std::move(s));
      pending.push_back(std::move(pb));
    }
    return true;
  };

  const std::uint32_t H = config.hidden_size;
  const std::uint32_t channels = config.SsmConvChannels();
  const std::uint32_t value_dim = config.SsmValueDim();
  const std::uint32_t q_dim = config.AttentionQDim();
  const std::uint32_t kv_dim = config.AttentionKvDim();
  const std::uint32_t sf = config.shared_expert_ff;

  for (std::uint32_t il = 0; il < layers.size(); ++il) {
    DeviceLayer& d = layers[il];
    const std::string p = "blk." + std::to_string(il) + ".";

    if (d.linear) {
      if (!d.ssm_in.empty()) {
        PendingSlice merged;
        bool has_merged = false;
        if (!load_pair(p + "attn_qkv_gate.weight", H, channels + value_dim, 0,
                       &merged, &has_merged)) {
          return nullptr;
        }
        if (has_merged) {
          PendingBinding pb;
          pb.target = &d.ssm_in;
          PendingSlice s_qkv, s_z;
          if (TryAutoSplitBlockDiag(merged, channels, value_dim, &s_qkv, &s_z)) {
            pb.slices.push_back(std::move(s_qkv));
            pb.slices.push_back(std::move(s_z));
            ++adapter->split_block_diag;
          } else {
            pb.slices.push_back(std::move(merged));
          }
          pending.push_back(std::move(pb));
        } else {
          PendingBinding pb;
          pb.target = &d.ssm_in;
          PendingSlice s_qkv, s_gate;
          bool f_qkv = false, f_gate = false;
          if (!load_pair(p + "attn_qkv.weight", H, channels, 0, &s_qkv, &f_qkv) ||
              !load_pair(p + "attn_gate.weight", H, value_dim, channels, &s_gate, &f_gate)) {
            return nullptr;
          }
          if (f_qkv) pb.slices.push_back(std::move(s_qkv));
          if (f_gate) pb.slices.push_back(std::move(s_gate));
          if (!pb.slices.empty()) pending.push_back(std::move(pb));
        }
      } else {
        PendingSlice merged;
        bool has_merged = false;
        if (!load_pair(p + "attn_qkv_gate.weight", H, channels + value_dim, 0,
                       &merged, &has_merged)) {
          return nullptr;
        }
        if (has_merged) {
          PendingSlice s_qkv, s_gate;
          if (TryAutoSplitBlockDiag(merged, channels, value_dim, &s_qkv, &s_gate)) {
            s_gate.row_offset = 0U;
            ++adapter->split_block_diag;
          } else {
            s_qkv.a_f16 = merged.a_f16;
            s_qkv.rank = merged.rank;
            s_qkv.cols = H;
            s_qkv.out_rows = channels;
            s_qkv.row_offset = 0;
            s_qkv.scale = merged.scale;
            s_qkv.bt_f16.resize(std::size_t(merged.rank) * channels);
            s_gate.a_f16 = merged.a_f16;
            s_gate.rank = merged.rank;
            s_gate.cols = H;
            s_gate.out_rows = value_dim;
            s_gate.row_offset = 0;
            s_gate.scale = merged.scale;
            s_gate.bt_f16.resize(std::size_t(merged.rank) * value_dim);
            for (std::uint32_t r = 0; r < merged.rank; ++r) {
              const std::uint16_t* src_r = merged.bt_f16.data() +
                                           std::size_t(r) * (channels + value_dim);
              std::memcpy(s_qkv.bt_f16.data() + std::size_t(r) * channels,
                          src_r, channels * sizeof(std::uint16_t));
              std::memcpy(s_gate.bt_f16.data() + std::size_t(r) * value_dim,
                          src_r + channels, value_dim * sizeof(std::uint16_t));
            }
          }
          if (!d.ssm_qkv.empty()) {
            PendingBinding pb;
            pb.target = &d.ssm_qkv;
            pb.slices.push_back(std::move(s_qkv));
            pending.push_back(std::move(pb));
          }
          if (!d.ssm_gate.empty()) {
            PendingBinding pb;
            pb.target = &d.ssm_gate;
            pb.slices.push_back(std::move(s_gate));
            pending.push_back(std::move(pb));
          }
        } else {
          if (!add_single(&d.ssm_qkv, p + "attn_qkv.weight", H, channels) ||
              !add_single(&d.ssm_gate, p + "attn_gate.weight", H, value_dim)) {
            return nullptr;
          }
        }
      }
      if (!add_single(&d.ssm_out, p + "ssm_out.weight", value_dim, H)) {
        return nullptr;
      }
    } else {
      if (!d.attn_qkv.empty()) {
        PendingBinding pb;
        pb.target = &d.attn_qkv;
        PendingSlice sq, sk, sv;
        bool fq = false, fk = false, fv = false;
        if (!load_pair(p + "attn_q.weight", H, 2U * q_dim, 0, &sq, &fq) ||
            !load_pair(p + "attn_k.weight", H, kv_dim, 2U * q_dim, &sk, &fk) ||
            !load_pair(p + "attn_v.weight", H, kv_dim, 2U * q_dim + kv_dim, &sv, &fv)) {
          return nullptr;
        }
        if (fq) pb.slices.push_back(std::move(sq));
        if (fk) pb.slices.push_back(std::move(sk));
        if (fv) pb.slices.push_back(std::move(sv));
        if (!pb.slices.empty()) pending.push_back(std::move(pb));
      } else {
        if (!add_single(&d.attn_q, p + "attn_q.weight", H, 2U * q_dim) ||
            !add_single(&d.attn_k, p + "attn_k.weight", H, kv_dim) ||
            !add_single(&d.attn_v, p + "attn_v.weight", H, kv_dim)) {
          return nullptr;
        }
      }
      if (!add_single(&d.attn_out, p + "attn_output.weight", q_dim, H)) {
        return nullptr;
      }
    }

    if (!add_single(&d.shexp_gate, p + "ffn_gate_shexp.weight", H, sf) ||
        !add_single(&d.shexp_up, p + "ffn_up_shexp.weight", H, sf) ||
        !add_single(&d.shexp_down, p + "ffn_down_shexp.weight", sf, H)) {
      return nullptr;
    }
  }

  if (adapter->bound_pairs == 0) {
    if (error_msg) *error_msg = "LoRA GGUF bound 0 tensors for Qwen4-35B-A3B: " + path;
    return nullptr;
  }
  if (adapter->bound_pairs != total_lora_a) {
    if (error_msg) {
      *error_msg = "LoRA GGUF has unbound tensors: bound " +
                   std::to_string(adapter->bound_pairs) + " of " +
                   std::to_string(total_lora_a) + " pairs";
    }
    return nullptr;
  }

  std::size_t total_bytes = 0;
  for (auto& pb : pending) {
    for (auto& s : pb.slices) {
      s.a_byte_off = total_bytes;
      total_bytes += Align256(s.a_f16.size() * sizeof(std::uint16_t));
      s.bt_byte_off = total_bytes;
      total_bytes += Align256(s.bt_f16.size() * sizeof(std::uint16_t));
    }
  }

  std::vector<std::uint8_t> host_slab(total_bytes, 0);
  for (const auto& pb : pending) {
    for (const auto& s : pb.slices) {
      std::memcpy(host_slab.data() + s.a_byte_off, s.a_f16.data(),
                  s.a_f16.size() * sizeof(std::uint16_t));
      std::memcpy(host_slab.data() + s.bt_byte_off, s.bt_f16.data(),
                  s.bt_f16.size() * sizeof(std::uint16_t));
    }
  }

  void* d_slab = nullptr;
  const hipError_t alloc_rc = hipMalloc(&d_slab, total_bytes);
  if (alloc_rc != hipSuccess) {
    if (error_msg) {
      *error_msg = "hipMalloc failed for LoRA slab (" + std::to_string(total_bytes) +
                   " bytes): " + hipGetErrorString(alloc_rc);
    }
    return nullptr;
  }
  const hipError_t copy_rc =
      hipMemcpy(d_slab, host_slab.data(), total_bytes, hipMemcpyHostToDevice);
  if (copy_rc != hipSuccess) {
    (void)hipFree(d_slab);
    if (error_msg) {
      *error_msg = "hipMemcpy failed for LoRA slab: " +
                   std::string(hipGetErrorString(copy_rc));
    }
    return nullptr;
  }
  adapter->device_slab = d_slab;
  adapter->device_bytes = total_bytes;

  adapter->bindings.reserve(pending.size());
  auto* base_ptr = static_cast<std::uint8_t*>(d_slab);
  for (const auto& pb : pending) {
    LoraBinding b;
    b.num_slices = static_cast<std::uint32_t>(pb.slices.size());
    for (std::uint32_t i = 0; i < b.num_slices; ++i) {
      const auto& ps = pb.slices[i];
      LoraSlice ls;
      ls.a = reinterpret_cast<const __half*>(base_ptr + ps.a_byte_off);
      ls.b_t = reinterpret_cast<const __half*>(base_ptr + ps.bt_byte_off);
      ls.rank = ps.rank;
      ls.cols = ps.cols;
      ls.out_rows = ps.out_rows;
      ls.row_offset = ps.row_offset;
      ls.scale = ps.scale;
      b.slices[i] = ls;
    }
    adapter->bindings.push_back(b);
    pb.target->lora = &adapter->bindings.back();
  }

  double f16_build_ms = 0.0;
  if (LoraF16CacheEnabled() && !pending.empty()) {
    std::vector<std::size_t> f16_offs(pending.size(), std::size_t(-1));
    std::size_t f16_total = 0;
    for (std::size_t i = 0; i < pending.size(); ++i) {
      DeviceTensor* t = pending[i].target;
      if (t == nullptr || t->data == nullptr || t->experts != 1U ||
          t->format_state != nullptr || (t->cols % 32U) != 0U) {
        continue;
      }
      if (t->type != GgmlType::kQ8_0 && t->type != GgmlType::kQ4_K &&
          t->type != GgmlType::kQ5_K && t->type != GgmlType::kQ6_K) {
        continue;
      }
      f16_offs[i] = f16_total;
      const std::size_t bytes =
          static_cast<std::size_t>(t->rows) * t->cols * sizeof(__half);
      // Keep contiguous packing when bytes is already 256-aligned (e.g. shexp_gate + shexp_up)
      f16_total += Align256(bytes);
    }
    std::size_t free_mem = 0, total_mem = 0;
    const bool mem_ok =
        (f16_total > 0U) &&
        (hipMemGetInfo(&free_mem, &total_mem) == hipSuccess) &&
        (free_mem > f16_total + (std::size_t{4} << 30));
    if (mem_ok) {
      void* f16_slab = nullptr;
      if (hipMalloc(&f16_slab, f16_total) == hipSuccess) {
        hipblasHandle_t blas = nullptr;
        if (hipblasCreate(&blas) == HIPBLAS_STATUS_SUCCESS) {
          const auto t0 = std::chrono::steady_clock::now();
          std::uint32_t cached = 0;
          bool all_ok = true;
          auto* f16_base = static_cast<std::uint8_t*>(f16_slab);
          for (std::size_t i = 0; i < pending.size(); ++i) {
            if (f16_offs[i] == std::size_t(-1)) continue;
            DeviceTensor* t = pending[i].target;
            auto* dst = reinterpret_cast<__half*>(f16_base + f16_offs[i]);
            if (!DequantRowsToF16(t->data, static_cast<int>(t->type), dst,
                                  t->rows, t->cols, nullptr) ||
                !MergeLoraIntoF16Weight(adapter->bindings[i], dst, 0, t->rows,
                                        t->cols, blas)) {
              all_ok = false;
              break;
            }
            t->f16_merged_data = dst;
            ++cached;
          }
          const hipError_t sync_rc = hipStreamSynchronize(nullptr);
          (void)hipblasDestroy(blas);
          f16_build_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count();
          if (all_ok && sync_rc == hipSuccess) {
            adapter->f16_cache_slab = f16_slab;
            adapter->f16_cache_bytes = f16_total;
            adapter->f16_cached_tensors = cached;
          } else {
            for (auto& pb : pending) {
              if (pb.target != nullptr) pb.target->f16_merged_data = nullptr;
            }
            (void)hipFree(f16_slab);
          }
        } else {
          (void)hipFree(f16_slab);
        }
      }
    }
  }

  std::fprintf(stderr,
               "[LORA] Loaded %s: bound=%u/%u pairs (block_diag_split=%u), "
               "f16_cache=%u/%zu (%.2f GiB, %.1f ms), alpha=%.2f, "
               "scale=%.4f, max_rank=%u, vram=%.2f MiB, sha=%s\n",
               path.c_str(), adapter->bound_pairs, total_lora_a,
               adapter->split_block_diag, adapter->f16_cached_tensors,
               pending.size(),
               static_cast<double>(adapter->f16_cache_bytes) /
                   (1024.0 * 1024.0 * 1024.0),
               f16_build_ms, alpha, user_scale, adapter->max_rank,
               static_cast<double>(total_bytes) / (1024.0 * 1024.0),
               adapter->sha256_hex.c_str());
  return adapter;
}

void ApplyLoraBinding(const LoraBinding& binding, const void* x, LoraFmt x_fmt,
                      std::uint32_t x_stride, void* out, LoraFmt out_fmt,
                      std::uint32_t out_stride, std::uint32_t n_tokens,
                      float* mid_scratch, std::uint32_t mid_cap_floats,
                      hipStream_t stream, void* out2,
                      std::uint32_t out2_stride, std::uint32_t split_row,
                      hipblasHandle_t blas) {
  if (binding.empty() || n_tokens == 0 || mid_scratch == nullptr ||
      mid_cap_floats == 0) {
    return;
  }
  const std::size_t x_eb = ElemBytes(x_fmt);
  const std::size_t o_eb = ElemBytes(out_fmt);

  // Fast path 1: Fused multi-slice Wave32(NT=8) + Vec4(NT=8) for decode/verify & mid prompts (<512),
  // plus any BF16-output or no-blas case (reads A and B_T once per 8 tokens!).
  bool can_multi_vec4 = true;
  std::uint32_t total_rank = 0;
  std::uint32_t total_blks = 0;
  const std::uint32_t common_cols = binding.slices[0].cols;
  if (can_multi_vec4) {
    can_multi_vec4 = ((common_cols & 3U) == 0U) && ((x_stride & 3U) == 0U) &&
                     ((out_stride & 3U) == 0U) &&
                     (out2 == nullptr ||
                      (((split_row & 3U) == 0U) && ((out2_stride & 3U) == 0U)));
    for (std::uint32_t si = 0; si < binding.num_slices && can_multi_vec4; ++si) {
      const LoraSlice& s = binding.slices[si];
      if (s.cols != common_cols || s.rank == 0U || (s.out_rows & 3U) != 0U ||
          (s.row_offset & 3U) != 0U) {
        can_multi_vec4 = false;
        break;
      }
      // Make sure no slice straddles split_row inside a 4-element group (guaranteed since split_row % 4 == 0).
      total_rank += s.rank;
      total_blks += ((s.out_rows >> 2U) + 63U) / 64U;
    }
  }

  // Only use fused Wave32 multi-slice for decode/verify or when hipBLAS isn't usable.
  // For n_tokens >= 32 with blas != nullptr and x_fmt == kF16 and out_fmt != kBF16, use hipBLAS below!
  const bool use_blas = (blas != nullptr && n_tokens >= 512U && x_fmt == LoraFmt::kF16 &&
                         out_fmt != LoraFmt::kBF16);

  if (!use_blas && can_multi_vec4 && total_rank > 0U && total_blks > 0U) {
    MultiLoraDesc desc{};
    desc.num_slices = binding.num_slices;
    desc.total_rank = total_rank;
    desc.cols = common_cols;
    std::uint32_t r_off = 0U, b_off = 0U;
    for (std::uint32_t si = 0; si < binding.num_slices; ++si) {
      const LoraSlice& s = binding.slices[si];
      desc.a[si] = s.a;
      desc.b_t[si] = s.b_t;
      desc.rank[si] = s.rank;
      desc.rank_off[si] = r_off;
      desc.out_rows[si] = s.out_rows;
      desc.row_offset[si] = s.row_offset;
      desc.blk_start[si] = b_off;
      const std::uint32_t nblk = ((s.out_rows >> 2U) + 63U) / 64U;
      b_off += nblk;
      desc.blk_end[si] = b_off;
      desc.scale[si] = s.scale;
      r_off += s.rank;
    }
    const std::uint32_t max_chunk = std::max(1U, mid_cap_floats / total_rank);
    for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk) {
      const std::uint32_t chunk = std::min(max_chunk, n_tokens - t0);
      const void* x_p = static_cast<const std::uint8_t*>(x) +
                        static_cast<std::size_t>(t0) * x_stride * x_eb;
      void* o_p = static_cast<std::uint8_t*>(out) +
                  static_cast<std::size_t>(t0) * out_stride * o_eb;
      void* o2_p = out2 != nullptr
                       ? static_cast<std::uint8_t*>(out2) +
                             static_cast<std::size_t>(t0) * out2_stride * o_eb
                       : nullptr;
      const std::uint32_t down_thr = LoraDownBlockThreads(common_cols);
      auto launch_multi = [&]<int kNt>() {
        const dim3 dgrid(total_rank, (chunk + static_cast<std::uint32_t>(kNt) - 1U) /
                                         static_cast<std::uint32_t>(kNt));
        if (down_thr == 64U) {
          const dim3 dblk(64);
          switch (x_fmt) {
            case LoraFmt::kF32:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF32, kNt, 64>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
            case LoraFmt::kF16:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF16, kNt, 64>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
            case LoraFmt::kBF16:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kBF16, kNt, 64>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
          }
        } else {
          const dim3 dblk(32);
          switch (x_fmt) {
            case LoraFmt::kF32:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF32, kNt, 32>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
            case LoraFmt::kF16:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF16, kNt, 32>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
            case LoraFmt::kBF16:
              hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kBF16, kNt, 32>), dgrid, dblk, 0,
                                 stream, x_p, desc, mid_scratch, chunk, x_stride);
              break;
          }
        }
        const dim3 ugrid(total_blks, (chunk + static_cast<std::uint32_t>(kNt) - 1U) /
                                         static_cast<std::uint32_t>(kNt));
        const dim3 ublk(64);
        switch (out_fmt) {
          case LoraFmt::kF32:
            hipLaunchKernelGGL((LoraUpAddMultiVec4Kernel<LoraFmt::kF32, kNt>), ugrid, ublk, 0,
                               stream, mid_scratch, desc, o_p, out_stride, o2_p,
                               out2_stride, split_row, chunk);
            break;
          case LoraFmt::kF16:
            hipLaunchKernelGGL((LoraUpAddMultiVec4Kernel<LoraFmt::kF16, kNt>), ugrid, ublk, 0,
                               stream, mid_scratch, desc, o_p, out_stride, o2_p,
                               out2_stride, split_row, chunk);
            break;
          case LoraFmt::kBF16:
            hipLaunchKernelGGL((LoraUpAddMultiVec4Kernel<LoraFmt::kBF16, kNt>), ugrid, ublk, 0,
                               stream, mid_scratch, desc, o_p, out_stride, o2_p,
                               out2_stride, split_row, chunk);
            break;
        }
      };
      const std::uint32_t max_nt = LoraDecodeMaxNt();
      if (chunk <= 16U || max_nt <= 1U) {
        launch_multi.template operator()<1>();
      } else if (chunk <= 64U || max_nt <= 4U) {
        launch_multi.template operator()<4>();
      } else {
        launch_multi.template operator()<8>();
      }
    }
    return;
  }

  // Wide prefill path: per-slice hipBLAS Tensor-Core GEMM (with Vec4 / General fallback).
  for (std::uint32_t si = 0; si < binding.num_slices; ++si) {
    const LoraSlice& s = binding.slices[si];
    if (s.rank == 0 || s.scale == 0.0f) continue;
    const std::uint32_t max_chunk = std::max(1U, mid_cap_floats / s.rank);
    for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk) {
      const std::uint32_t chunk = std::min(max_chunk, n_tokens - t0);
      const void* x_p = static_cast<const std::uint8_t*>(x) +
                        static_cast<std::size_t>(t0) * x_stride * x_eb;
      void* o_p = static_cast<std::uint8_t*>(out) +
                  static_cast<std::size_t>(t0) * out_stride * o_eb;
      void* o2_p = out2 != nullptr
                       ? static_cast<std::uint8_t*>(out2) +
                             static_cast<std::size_t>(t0) * out2_stride * o_eb
                       : nullptr;
      if (use_blas &&
          TryBlasGemmSlice(blas, s, x_p, x_fmt, x_stride, o_p, out_fmt,
                           out_stride, o2_p, out2_stride, split_row, chunk,
                           mid_scratch, stream)) {
        continue;
      }
      // If blas available for Up GEMM (even if x_fmt == kF32 or kBF16), we can still use
      // DownGeneral -> narrow mid to F16 -> hipBLAS Up, else fallback to General/Vec4!
      LaunchDownGeneral(x_fmt, x_p, s.a, mid_scratch, chunk, s.cols, x_stride,
                        s.rank, stream);
      bool up_done = false;
      if (blas != nullptr && chunk >= 32U && out_fmt != LoraFmt::kBF16) {
        // Place mid_f16 right after float mid if capacity allows, else narrow in a small second half.
        const std::size_t mid_elems = static_cast<std::size_t>(chunk) * s.rank;
        if (mid_elems * 2U <= mid_cap_floats) {
          auto* mid_f16 = reinterpret_cast<__half*>(mid_scratch + mid_elems);
          hipLaunchKernelGGL(NarrowF32ToF16Kernel,
                             dim3(static_cast<unsigned int>((mid_elems + 255U) / 256U)),
                             dim3(256), 0, stream, mid_scratch, mid_f16, mid_elems);
          const hipDataType otype = ToHipDataType(out_fmt);
          const float one = 1.0f;
          const std::uint32_t r_begin = s.row_offset;
          const std::uint32_t r_end = s.row_offset + s.out_rows;
          auto run_up = [&](const __half* b_ptr, int m_rows, void* dst, std::uint32_t col,
                            std::uint32_t stride) -> bool {
            if (m_rows <= 0) return true;
            void* c_ptr = static_cast<std::uint8_t*>(dst) + static_cast<std::size_t>(col) * o_eb;
            return hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                                 m_rows, static_cast<int>(chunk), static_cast<int>(s.rank),
                                 &s.scale, b_ptr, HIP_R_16F, static_cast<int>(s.out_rows),
                                 mid_f16, HIP_R_16F, static_cast<int>(s.rank),
                                 &one, c_ptr, otype, static_cast<int>(stride),
                                 HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) ==
                   HIPBLAS_STATUS_SUCCESS;
          };
          if (o2_p == nullptr || split_row == 0U || r_end <= split_row) {
            up_done = run_up(s.b_t, static_cast<int>(s.out_rows), o_p, r_begin, out_stride);
          } else if (r_begin >= split_row) {
            up_done = run_up(s.b_t, static_cast<int>(s.out_rows), o2_p, r_begin - split_row, out2_stride);
          } else {
            const std::uint32_t n1 = split_row - r_begin;
            up_done = run_up(s.b_t, static_cast<int>(n1), o_p, r_begin, out_stride) &&
                      run_up(s.b_t + n1, static_cast<int>(s.out_rows - n1), o2_p, 0U, out2_stride);
          }
        }
      }
      if (!up_done) {
        LaunchUpAddGeneral(out_fmt, mid_scratch, s.b_t, o_p, out_stride, o2_p,
                           out2_stride, split_row, chunk, s.out_rows, s.row_offset,
                           s.rank, s.scale, stream);
      }
    }
  }
}

bool MergeLoraIntoF16Weight(const LoraBinding& binding, __half* w_f16,
                            std::uint32_t w_row_begin, std::uint32_t w_rows,
                            std::uint32_t cols, hipblasHandle_t blas) {
  if (binding.empty() || w_f16 == nullptr || blas == nullptr || w_rows == 0) {
    return true;
  }
  const float one = 1.0f;
  const std::uint32_t w_row_end = w_row_begin + w_rows;
  for (std::uint32_t si = 0; si < binding.num_slices; ++si) {
    const LoraSlice& s = binding.slices[si];
    if (s.rank == 0 || s.scale == 0.0f) continue;
    if (s.cols != cols) return false;
    const std::uint32_t s_begin = s.row_offset;
    const std::uint32_t s_end = s.row_offset + s.out_rows;
    const std::uint32_t ov_begin = std::max(w_row_begin, s_begin);
    const std::uint32_t ov_end = std::min(w_row_end, s_end);
    if (ov_begin >= ov_end) continue;
    const std::uint32_t n_rows = ov_end - ov_begin;
    const __half* bt_ptr = s.b_t + (ov_begin - s_begin);
    __half* dst_ptr = w_f16 + static_cast<std::size_t>(ov_begin - w_row_begin) * cols;
    // Row-major W[n_rows, cols] += scale * B[n_rows, rank] @ A[rank, cols]
    // Col-major W^T[cols, n_rows] += scale * A^T[cols, rank] @ (B_T^T)[rank, n_rows]
    if (hipblasGemmEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_T,
                      static_cast<int>(cols), static_cast<int>(n_rows),
                      static_cast<int>(s.rank), &s.scale,
                      s.a, HIP_R_16F, static_cast<int>(cols),
                      bt_ptr, HIP_R_16F, static_cast<int>(s.out_rows),
                      &one, dst_ptr, HIP_R_16F, static_cast<int>(cols),
                      HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT) !=
        HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
  }
  return true;
}

void ApplyLoraGatedSwigluF32(const LoraBinding& gate_binding,
                             const LoraBinding& up_binding,
                             const float* x, std::uint32_t cols,
                             float* gate_out, const float* up_out,
                             std::uint32_t out_rows, std::uint32_t n_tokens,
                             float* mid_scratch, std::uint32_t mid_cap_floats,
                             hipStream_t stream) {
  if (n_tokens == 0U || mid_scratch == nullptr || mid_cap_floats == 0U) return;
  const bool can_fast =
      gate_binding.num_slices == 1U && up_binding.num_slices == 1U &&
      gate_binding.slices[0].row_offset == 0U &&
      up_binding.slices[0].row_offset == 0U &&
      gate_binding.slices[0].cols == cols &&
      up_binding.slices[0].cols == cols &&
      gate_binding.slices[0].out_rows == out_rows &&
      up_binding.slices[0].out_rows == out_rows &&
      gate_binding.slices[0].rank > 0U && up_binding.slices[0].rank > 0U &&
      ((cols & 3U) == 0U) && ((out_rows & 3U) == 0U);
  if (!can_fast) {
    ApplyLoraBinding(gate_binding, x, LoraFmt::kF32, cols, gate_out,
                     LoraFmt::kF32, out_rows, n_tokens, mid_scratch,
                     mid_cap_floats, stream);
    ApplyLoraBinding(up_binding, x, LoraFmt::kF32, cols,
                     const_cast<float*>(up_out), LoraFmt::kF32, out_rows,
                     n_tokens, mid_scratch, mid_cap_floats, stream);
    Swiglu(gate_out, up_out, static_cast<std::size_t>(n_tokens) * out_rows,
           stream);
    return;
  }

  const LoraSlice& sg = gate_binding.slices[0];
  const LoraSlice& su = up_binding.slices[0];
  const std::uint32_t total_rank = sg.rank + su.rank;
  MultiLoraDesc desc{};
  desc.num_slices = 2U;
  desc.total_rank = total_rank;
  desc.cols = cols;
  desc.a[0] = sg.a;
  desc.b_t[0] = sg.b_t;
  desc.rank[0] = sg.rank;
  desc.rank_off[0] = 0U;
  desc.out_rows[0] = out_rows;
  desc.row_offset[0] = 0U;
  desc.scale[0] = sg.scale;
  desc.a[1] = su.a;
  desc.b_t[1] = su.b_t;
  desc.rank[1] = su.rank;
  desc.rank_off[1] = sg.rank;
  desc.out_rows[1] = out_rows;
  desc.row_offset[1] = 0U;
  desc.scale[1] = su.scale;

  const std::uint32_t max_chunk = std::max(1U, mid_cap_floats / total_rank);
  const std::uint32_t ublks = ((out_rows >> 2U) + 31U) / 32U;
  const std::uint32_t down_thr = LoraDownBlockThreads(cols);
  const std::uint32_t max_nt = LoraDecodeMaxNt();

  for (std::uint32_t t0 = 0; t0 < n_tokens; t0 += max_chunk) {
    const std::uint32_t chunk = std::min(max_chunk, n_tokens - t0);
    const float* x_p = x + static_cast<std::size_t>(t0) * cols;
    float* g_p = gate_out + static_cast<std::size_t>(t0) * out_rows;
    const float* u_p = up_out + static_cast<std::size_t>(t0) * out_rows;

    auto launch_fused = [&]<int kNt>() {
      const std::uint32_t gy =
          (chunk + static_cast<std::uint32_t>(kNt) - 1U) /
          static_cast<std::uint32_t>(kNt);
      if (down_thr == 64U) {
        hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF32, kNt, 64>),
                           dim3(total_rank, gy), dim3(64), 0, stream, x_p, desc,
                           mid_scratch, chunk, cols);
      } else {
        hipLaunchKernelGGL((LoraDownMultiWaveKernel<LoraFmt::kF32, kNt, 32>),
                           dim3(total_rank, gy), dim3(32), 0, stream, x_p, desc,
                           mid_scratch, chunk, cols);
      }
      hipLaunchKernelGGL((LoraUpAddSwigluF32Kernel<kNt>), dim3(ublks, gy),
                         dim3(32), 0, stream, mid_scratch, sg.b_t, su.b_t,
                         sg.rank, su.rank, g_p, u_p, out_rows, chunk);
    };

    if (chunk <= 16U || max_nt <= 1U) {
      launch_fused.template operator()<1>();
    } else if (chunk <= 64U || max_nt <= 4U) {
      launch_fused.template operator()<4>();
    } else {
      launch_fused.template operator()<8>();
    }
  }
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
