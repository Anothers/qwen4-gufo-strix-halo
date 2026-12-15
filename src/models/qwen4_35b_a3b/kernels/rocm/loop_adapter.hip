#include "src/models/qwen4_35b_a3b/kernels/rocm/loop_adapter.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

#include "gufo/ext/crypto.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

struct FileHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t max_passes;
  std::uint32_t core_start;
  std::uint32_t core_end;
  std::uint32_t hc_count;
  std::uint32_t hidden_size;
  std::uint32_t rank;
  std::uint32_t num_mixers;
  std::uint32_t mixer_layers[4];
  float eps;
  std::uint32_t flags;
};

static_assert(sizeof(FileHeader) == 64, "GUFOLQ4 header must be 64 bytes");

constexpr std::size_t kDataBase = 256;
constexpr std::size_t kOffNormS = 0;
constexpr std::size_t kOffNormA = 32768;
constexpr std::size_t kOffMixerNorm = 65536;
constexpr std::size_t kOffEntryGs = 196608;
constexpr std::size_t kOffEntryGm = 294912;
constexpr std::size_t kOffMixerDk = 393216;
constexpr std::size_t kOffMixerGamma = 786432;
constexpr std::size_t kOffEntryA = 1179648;
constexpr std::size_t kOffEntryB = 5373952;
constexpr std::size_t kOffMixA = 7471104;
constexpr std::size_t kOffMixB = 15859712;
constexpr std::size_t kExpectedPayloadBytes = 24248320;

template <int OFF>
__device__ __forceinline__ std::uint32_t shfl_xor_u32_gfx1151(std::uint32_t u) {
  if constexpr (OFF == 1) {
    return __builtin_amdgcn_mov_dpp8(u, 067452301u);
  } else if constexpr (OFF == 2) {
    return __builtin_amdgcn_mov_dpp8(u, 054761032u);
  } else if constexpr (OFF == 4) {
    return __builtin_amdgcn_mov_dpp8(u, 032107654u);
  } else if constexpr (OFF == 8) {
    return __builtin_amdgcn_permlane16(u, u, 0xfedcba98u, 0x76543210u, false, false);
  } else if constexpr (OFF == 16) {
    return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
  }
  return u;
}

__device__ __forceinline__ float wsum32(float v) {
  v += __uint_as_float(shfl_xor_u32_gfx1151<16>(__float_as_uint(v)));
  v += __uint_as_float(shfl_xor_u32_gfx1151<8>(__float_as_uint(v)));
  v += __uint_as_float(shfl_xor_u32_gfx1151<4>(__float_as_uint(v)));
  v += __uint_as_float(shfl_xor_u32_gfx1151<2>(__float_as_uint(v)));
  v += __uint_as_float(shfl_xor_u32_gfx1151<1>(__float_as_uint(v)));
  return v;
}

__device__ __forceinline__ float bf16_to_f32(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16(float x) {
  std::uint32_t u = __float_as_uint(x);
  u += ((u >> 16) & 1u) + 0x7FFFu;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float v[8]) {
  uint4 out;
  out.x = static_cast<std::uint32_t>(f32_to_bf16(v[0])) |
          (static_cast<std::uint32_t>(f32_to_bf16(v[1])) << 16);
  out.y = static_cast<std::uint32_t>(f32_to_bf16(v[2])) |
          (static_cast<std::uint32_t>(f32_to_bf16(v[3])) << 16);
  out.z = static_cast<std::uint32_t>(f32_to_bf16(v[4])) |
          (static_cast<std::uint32_t>(f32_to_bf16(v[5])) << 16);
  out.w = static_cast<std::uint32_t>(f32_to_bf16(v[6])) |
          (static_cast<std::uint32_t>(f32_to_bf16(v[7])) << 16);
  return out;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float v[8]) {
  v[0] = bf16_to_f32(static_cast<std::uint16_t>(u.x));
  v[1] = bf16_to_f32(static_cast<std::uint16_t>(u.x >> 16));
  v[2] = bf16_to_f32(static_cast<std::uint16_t>(u.y));
  v[3] = bf16_to_f32(static_cast<std::uint16_t>(u.y >> 16));
  v[4] = bf16_to_f32(static_cast<std::uint16_t>(u.z));
  v[5] = bf16_to_f32(static_cast<std::uint16_t>(u.z >> 16));
  v[6] = bf16_to_f32(static_cast<std::uint16_t>(u.w));
  v[7] = bf16_to_f32(static_cast<std::uint16_t>(u.w >> 16));
}

__launch_bounds__(256, 4) __global__ void LoopEntryPrepKernel(
    const float* __restrict__ anchor,
    const float* __restrict__ s_prev,
    const float* __restrict__ norm_s_w,
    const float* __restrict__ norm_a_w,
    const float* __restrict__ gs_tanh,
    float* __restrict__ out_res,
    std::uint16_t* __restrict__ cat_bf16,
    float* __restrict__ stats_rms_a,
    float eps) {
  __shared__ float s_red[2][8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const std::size_t off = static_cast<std::size_t>(r) * 8192 + h * 2048 + tid * 8;
  const std::size_t c_off = h * 2048 + tid * 8;

  const float4 a0 = *reinterpret_cast<const float4*>(anchor + off);
  const float4 a1 = *reinterpret_cast<const float4*>(anchor + off + 4);
  const float4 s0 = *reinterpret_cast<const float4*>(s_prev + off);
  const float4 s1 = *reinterpret_cast<const float4*>(s_prev + off + 4);

  const float af[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  float sa2 = 0.0f, ss2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    sa2 = fmaf(af[j], af[j], sa2);
    ss2 = fmaf(sf[j], sf[j], ss2);
  }
  sa2 = wsum32(sa2);
  ss2 = wsum32(ss2);
  if (lane == 0) {
    s_red[0][warp] = sa2;
    s_red[1][warp] = ss2;
  }
  __syncthreads();

  const float tot_a2 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                       s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
  const float tot_s2 = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                       s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
  const float rms_a = sqrtf(tot_a2 * (1.0f / 2048.0f) + eps);
  const float inv_rms_a = 1.0f / rms_a;
  const float inv_rms_s = rsqrtf(tot_s2 * (1.0f / 2048.0f) + eps);

  const float4 ws0 = *reinterpret_cast<const float4*>(norm_s_w + c_off);
  const float4 ws1 = *reinterpret_cast<const float4*>(norm_s_w + c_off + 4);
  const float4 wa0 = *reinterpret_cast<const float4*>(norm_a_w + c_off);
  const float4 wa1 = *reinterpret_cast<const float4*>(norm_a_w + c_off + 4);
  const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
  const float wa[8] = {wa0.x, wa0.y, wa0.z, wa0.w, wa1.x, wa1.y, wa1.z, wa1.w};

  float ns[8], na[8];
  float sns2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ns[j] = sf[j] * inv_rms_s * ws[j];
    na[j] = af[j] * inv_rms_a * wa[j];
    sns2 = fmaf(ns[j], ns[j], sns2);
  }
  __syncthreads();
  sns2 = wsum32(sns2);
  if (lane == 0) {
    s_red[0][warp] = sns2;
  }
  __syncthreads();

  const float tot_ns2 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                        s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
  const float scale_shat = rms_a * rsqrtf(tot_ns2 * (1.0f / 2048.0f) + eps);

  const float4 g0 = *reinterpret_cast<const float4*>(gs_tanh + c_off);
  const float4 g1 = *reinterpret_cast<const float4*>(gs_tanh + c_off + 4);
  const float gs[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  float mixed[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    mixed[j] = af[j] + gs[j] * (ns[j] * scale_shat - af[j]);
  }
  *reinterpret_cast<float4*>(out_res + off) =
      make_float4(mixed[0], mixed[1], mixed[2], mixed[3]);
  *reinterpret_cast<float4*>(out_res + off + 4) =
      make_float4(mixed[4], mixed[5], mixed[6], mixed[7]);

  const std::size_t cat_base = static_cast<std::size_t>(r) * 16384;
  *reinterpret_cast<uint4*>(cat_bf16 + cat_base + c_off) = pack_bf16x8(ns);
  *reinterpret_cast<uint4*>(cat_bf16 + cat_base + 8192 + c_off) = pack_bf16x8(na);

  if (tid == 0) {
    stats_rms_a[r * 4 + h] = rms_a;
  }
}

[[maybe_unused]] __launch_bounds__(256, 4) __global__ void LoopMixerNormKernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ norm_w,
    std::uint16_t* __restrict__ out_bf16,
    float eps) {
  __shared__ float s_red[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const std::size_t off = static_cast<std::size_t>(r) * 8192 + h * 2048 + tid * 8;
  const std::size_t c_off = h * 2048 + tid * 8;

  const float4 s0 = *reinterpret_cast<const float4*>(s_prev + off);
  const float4 s1 = *reinterpret_cast<const float4*>(s_prev + off + 4);
  const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  float ss2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    ss2 = fmaf(sf[j], sf[j], ss2);
  }
  ss2 = wsum32(ss2);
  if (lane == 0) {
    s_red[warp] = ss2;
  }
  __syncthreads();

  const float tot_s2 = s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                       s_red[4] + s_red[5] + s_red[6] + s_red[7];
  const float inv_rms = rsqrtf(tot_s2 * (1.0f / 2048.0f) + eps);

  const float4 w0 = *reinterpret_cast<const float4*>(norm_w + c_off);
  const float4 w1 = *reinterpret_cast<const float4*>(norm_w + c_off + 4);
  const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

  float u[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    u[j] = sf[j] * inv_rms * wf[j];
  }
  *reinterpret_cast<uint4*>(out_bf16 + off) = pack_bf16x8(u);
}

template <int IN_COLS>
__launch_bounds__(128, 8) __global__ void LoopProjAKernel(
    const std::uint16_t* __restrict__ x_bf16,
    const std::uint16_t* __restrict__ mat_a,
    float* __restrict__ out_mid,
    std::uint32_t rows) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t k = blockIdx.x * 4u + warp;
  const std::uint32_t r0 = blockIdx.y * 4u;

  const std::uint16_t* w_row = mat_a + static_cast<std::size_t>(k) * IN_COLS;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  for (int col = static_cast<int>(lane) * 8; col < IN_COLS; col += 256) {
    float wf[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(w_row + col), wf);

    if (r0 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0) * IN_COLS + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc0 = fmaf(xf[j], wf[j], acc0);
    }
    if (r0 + 1 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 1) * IN_COLS + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc1 = fmaf(xf[j], wf[j], acc1);
    }
    if (r0 + 2 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 2) * IN_COLS + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc2 = fmaf(xf[j], wf[j], acc2);
    }
    if (r0 + 3 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 3) * IN_COLS + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc3 = fmaf(xf[j], wf[j], acc3);
    }
  }

  acc0 = wsum32(acc0);
  acc1 = wsum32(acc1);
  acc2 = wsum32(acc2);
  acc3 = wsum32(acc3);

  if (lane == 0) {
    if (r0 < rows) out_mid[static_cast<std::size_t>(r0) * 128 + k] = bf16_to_f32(f32_to_bf16(acc0));
    if (r0 + 1 < rows) out_mid[static_cast<std::size_t>(r0 + 1) * 128 + k] = bf16_to_f32(f32_to_bf16(acc1));
    if (r0 + 2 < rows) out_mid[static_cast<std::size_t>(r0 + 2) * 128 + k] = bf16_to_f32(f32_to_bf16(acc2));
    if (r0 + 3 < rows) out_mid[static_cast<std::size_t>(r0 + 3) * 128 + k] = bf16_to_f32(f32_to_bf16(acc3));
  }
}

template <bool IS_MIXER>
__launch_bounds__(256, 4) __global__ void LoopProjBEpilogueKernel(
    const float* __restrict__ mid,
    const std::uint16_t* __restrict__ mat_b,
    const float* __restrict__ stats_rms_a,
    const float* __restrict__ one_plus_dk_tanh,
    const float* __restrict__ gate_tanh,
    float* __restrict__ inout_res,
    float eps) {
  __shared__ float s_mid[128];
  __shared__ float s_red[2][8];

  const std::uint32_t h = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  if (tid < 128) {
    s_mid[tid] = mid[static_cast<std::size_t>(r) * 128 + tid];
  }
  __syncthreads();

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const std::uint16_t* b_ptr = mat_b + static_cast<std::size_t>(h) * (128 * 2048) + tid * 8;
  for (int k = 0; k < 128; ++k) {
    const float mk = s_mid[k];
    float bf[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(b_ptr + k * 2048), bf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      acc[j] = fmaf(mk, bf[j], acc[j]);
    }
  }

  const std::size_t off = static_cast<std::size_t>(r) * 8192 + h * 2048 + tid * 8;
  const std::size_t c_off = h * 2048 + tid * 8;
  const float4 x0 = *reinterpret_cast<const float4*>(inout_res + off);
  const float4 x1 = *reinterpret_cast<const float4*>(inout_res + off + 4);
  const float xf[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};

  float sd2 = 0.0f, sx2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    sd2 = fmaf(acc[j], acc[j], sd2);
    if constexpr (IS_MIXER) {
      sx2 = fmaf(xf[j], xf[j], sx2);
    }
  }
  sd2 = wsum32(sd2);
  if constexpr (IS_MIXER) {
    sx2 = wsum32(sx2);
  }
  if (lane == 0) {
    s_red[0][warp] = sd2;
    if constexpr (IS_MIXER) {
      s_red[1][warp] = sx2;
    }
  }
  __syncthreads();

  const float tot_d2 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                       s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
  float ref_rms;
  if constexpr (IS_MIXER) {
    const float tot_x2 = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                         s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
    ref_rms = sqrtf(tot_x2 * (1.0f / 2048.0f) + eps);
  } else {
    ref_rms = stats_rms_a[r * 4 + h];
  }
  const float scale_d = ref_rms * rsqrtf(tot_d2 * (1.0f / 2048.0f) + eps);

  const float4 g0 = *reinterpret_cast<const float4*>(gate_tanh + c_off);
  const float4 g1 = *reinterpret_cast<const float4*>(gate_tanh + c_off + 4);
  const float gf[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};

  float out[8];
  if constexpr (IS_MIXER) {
    const float4 d0 = *reinterpret_cast<const float4*>(one_plus_dk_tanh + c_off);
    const float4 d1 = *reinterpret_cast<const float4*>(one_plus_dk_tanh + c_off + 4);
    const float dk[8] = {d0.x, d0.y, d0.z, d0.w, d1.x, d1.y, d1.z, d1.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      out[j] = fmaf(dk[j], xf[j], gf[j] * (acc[j] * scale_d));
    }
  } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      out[j] = fmaf(gf[j], acc[j] * scale_d, xf[j]);
    }
  }
  *reinterpret_cast<float4*>(inout_res + off) =
      make_float4(out[0], out[1], out[2], out[3]);
  *reinterpret_cast<float4*>(inout_res + off + 4) =
      make_float4(out[4], out[5], out[6], out[7]);
}

__launch_bounds__(256, 4) __global__ void LoopCdHiddenKernel(
    const float* __restrict__ s_ref,
    float* __restrict__ inout_res,
    float omega,
    float outlier_thresh,
    float eps) {
  __shared__ float s_red[3][8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const std::size_t off = static_cast<std::size_t>(r) * 8192 + h * 2048 + tid * 8;
  const float4 m0 = *reinterpret_cast<const float4*>(inout_res + off);
  const float4 m1 = *reinterpret_cast<const float4*>(inout_res + off + 4);
  const float4 r0 = *reinterpret_cast<const float4*>(s_ref + off);
  const float4 r1 = *reinterpret_cast<const float4*>(s_ref + off + 4);
  const float mf[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
  const float rf[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

  float sm2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    sm2 = fmaf(mf[j], mf[j], sm2);
  }
  sm2 = wsum32(sm2);
  if (lane == 0) {
    s_red[0][warp] = sm2;
  }
  __syncthreads();

  const float tot_m2 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                       s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
  const float rms_m = sqrtf(tot_m2 * (1.0f / 2048.0f) + eps);
  const float lim = outlier_thresh > 0.0f ? (outlier_thresh * rms_m) : 1e30f;

  float ext[8];
  bool keep[8];
  float src_sq = 0.0f, ref_sq = 0.0f, cnt = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    keep[j] = fabsf(mf[j]) <= lim;
    ext[j] = keep[j] ? fmaf(omega, mf[j] - rf[j], mf[j]) : mf[j];
    if (keep[j]) {
      src_sq = fmaf(ext[j], ext[j], src_sq);
      ref_sq = fmaf(mf[j], mf[j], ref_sq);
      cnt += 1.0f;
    }
  }
  __syncthreads();
  src_sq = wsum32(src_sq);
  ref_sq = wsum32(ref_sq);
  cnt = wsum32(cnt);
  if (lane == 0) {
    s_red[0][warp] = src_sq;
    s_red[1][warp] = ref_sq;
    s_red[2][warp] = cnt;
  }
  __syncthreads();

  const float tot_src = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                        s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
  const float tot_ref = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                        s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
  const float tot_cnt = fmaxf(1.0f, s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] +
                                    s_red[2][4] + s_red[2][5] + s_red[2][6] + s_red[2][7]);
  const float scale = sqrtf(tot_ref / tot_cnt + eps) * rsqrtf(tot_src / tot_cnt + eps);

  float out[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    out[j] = keep[j] ? (ext[j] * scale) : mf[j];
  }
  *reinterpret_cast<float4*>(inout_res + off) =
      make_float4(out[0], out[1], out[2], out[3]);
  *reinterpret_cast<float4*>(inout_res + off + 4) =
      make_float4(out[4], out[5], out[6], out[7]);
}

// K8.2/K9 Kernel 1: Wave32 Outlier-Cleaned EchoLock Innovation Metric (Grid 1, Block 256)
// Evaluates max(sr_clean) and min(exit_cos) across all `rows` in the batch (0 ds_bpermute).
__launch_bounds__(256, 4) __global__ void LoopEchoLockMetricKernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ s_cur,
    float* __restrict__ d_out_stats,
    std::uint32_t rows,
    float eps) {
  __shared__ float s_red[3][8];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  float worst_sr = 0.0f;
  float worst_cos = 1.0f;
  const std::uint32_t nr = rows >= 2u ? 2u : 1u;
  for (std::uint32_t r = 0; r < nr; ++r) {
    const float* sp_r = s_prev + static_cast<std::size_t>(r) * 8192u;
    const float* sc_r = s_cur + static_cast<std::size_t>(r) * 8192u;
    float p_sq = 0.0f, c_sq = 0.0f, pc_dot = 0.0f;
    for (std::uint32_t base = tid * 4u; base < 8192u; base += 1024u) {
      const float4 pv = *reinterpret_cast<const float4*>(sp_r + base);
      const float4 cv = *reinterpret_cast<const float4*>(sc_r + base);
      p_sq = fmaf(pv.x, pv.x, fmaf(pv.y, pv.y, fmaf(pv.z, pv.z, fmaf(pv.w, pv.w, p_sq))));
      c_sq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, fmaf(cv.w, cv.w, c_sq))));
      pc_dot = fmaf(pv.x, cv.x, fmaf(pv.y, cv.y, fmaf(pv.z, cv.z, fmaf(pv.w, cv.w, pc_dot))));
    }
    p_sq = wsum32(p_sq);
    c_sq = wsum32(c_sq);
    pc_dot = wsum32(pc_dot);
    if (lane == 0) {
      s_red[0][warp] = p_sq;
      s_red[1][warp] = c_sq;
      s_red[2][warp] = pc_dot;
    }
    __syncthreads();

    const float tot_p2 = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                         s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
    const float tot_c2 = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                         s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
    const float tot_dot = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3] +
                          s_red[2][4] + s_red[2][5] + s_red[2][6] + s_red[2][7];
    const float lim_p = 8.0f * sqrtf(tot_p2 * (1.0f / 8192.0f) + eps);
    const float lim_c = 8.0f * sqrtf(tot_c2 * (1.0f / 8192.0f) + eps);

    float p_clean_sq = 0.0f, d_clean_sq = 0.0f;
    for (std::uint32_t base = tid * 4u; base < 8192u; base += 1024u) {
      const float4 pv = *reinterpret_cast<const float4*>(sp_r + base);
      const float4 cv = *reinterpret_cast<const float4*>(sc_r + base);
      const float pf[4] = {pv.x, pv.y, pv.z, pv.w};
      const float cf[4] = {cv.x, cv.y, cv.z, cv.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        if (fabsf(pf[j]) <= lim_p && fabsf(cf[j]) <= lim_c) {
          const float df = cf[j] - pf[j];
          p_clean_sq = fmaf(pf[j], pf[j], p_clean_sq);
          d_clean_sq = fmaf(df, df, d_clean_sq);
        }
      }
    }
    __syncthreads();
    p_clean_sq = wsum32(p_clean_sq);
    d_clean_sq = wsum32(d_clean_sq);
    if (lane == 0) {
      s_red[0][warp] = p_clean_sq;
      s_red[1][warp] = d_clean_sq;
    }
    __syncthreads();

    if (tid == 0) {
      const float tot_pc = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3] +
                           s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
      const float tot_dc = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3] +
                           s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
      const float sr_clean = sqrtf(tot_dc) / (sqrtf(tot_pc) + eps);
      const float raw_cos = fminf(1.0f, fmaxf(-1.0f, tot_dot * rsqrtf(tot_p2 + eps) * rsqrtf(tot_c2 + eps)));
      worst_sr = fmaxf(worst_sr, sr_clean);
      worst_cos = fminf(worst_cos, raw_cos);
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_out_stats[0] = worst_sr;
    d_out_stats[1] = worst_cos;
  }
}

// K9.6 Kernel: Prefill Pass 0 -> Pass 1 & Pass 2 QSA KV/Indexer/BlockK State-Fork
__launch_bounds__(128, 8) __global__ void LoopPromptSplitKvForkKernel(
    PromptSplitKvForkArgs args) {
  const std::uint32_t m = blockIdx.x;  // 0..3 (4 QSA layers in Core)
  const std::uint32_t tid = threadIdx.x;

  const __half* __restrict__ sk = args.src_k[m];
  const __half* __restrict__ sv = args.src_v[m];
  __half* __restrict__ d1k = args.dst1_k[m];
  __half* __restrict__ d1v = args.dst1_v[m];
  __half* __restrict__ d2k = args.dst2_k[m];
  __half* __restrict__ d2v = args.dst2_v[m];

  const float* __restrict__ sik = args.src_ik[m];
  float* __restrict__ d1ik = args.dst1_ik[m];
  float* __restrict__ d2ik = args.dst2_ik[m];
  const bool copy_ik = (sik != nullptr && d1ik != nullptr && d2ik != nullptr &&
                        args.idx_cap > 0u);

  for (std::uint32_t t = blockIdx.y; t < args.n_tokens; t += gridDim.y) {
    const std::size_t p = static_cast<std::size_t>(args.start_pos) + t;
    const std::size_t kv_base = p * args.kv_dim;
    for (std::uint32_t i = tid * 8u; i < args.kv_dim; i += 1024u) {
      const uint4 kv = *reinterpret_cast<const uint4*>(sk + kv_base + i);
      *reinterpret_cast<uint4*>(d1k + kv_base + i) = kv;
      *reinterpret_cast<uint4*>(d2k + kv_base + i) = kv;
      const uint4 vv = *reinterpret_cast<const uint4*>(sv + kv_base + i);
      *reinterpret_cast<uint4*>(d1v + kv_base + i) = vv;
      *reinterpret_cast<uint4*>(d2v + kv_base + i) = vv;
    }
    if (copy_ik) {
      const std::size_t ik_base = (p % args.idx_cap) * args.idx_dim;
      for (std::uint32_t i = tid * 4u; i < args.idx_dim; i += 512u) {
        const float4 iv = *reinterpret_cast<const float4*>(sik + ik_base + i);
        *reinterpret_cast<float4*>(d1ik + ik_base + i) = iv;
        *reinterpret_cast<float4*>(d2ik + ik_base + i) = iv;
      }
    }
  }

  const __half* __restrict__ sbk = args.src_bk[m];
  __half* __restrict__ d1bk = args.dst1_bk[m];
  __half* __restrict__ d2bk = args.dst2_bk[m];
  if (sbk != nullptr && d1bk != nullptr && d2bk != nullptr && args.n_blocks > 0u) {
    for (std::uint32_t b = blockIdx.y; b < args.n_blocks; b += gridDim.y) {
      const std::size_t bk_base =
          (static_cast<std::size_t>(args.first_block) + b) * args.idx_dim;
      for (std::uint32_t i = tid * 8u; i < args.idx_dim; i += 1024u) {
        const uint4 bv = *reinterpret_cast<const uint4*>(sbk + bk_base + i);
        *reinterpret_cast<uint4*>(d1bk + bk_base + i) = bv;
        *reinterpret_cast<uint4*>(d2bk + bk_base + i) = bv;
      }
    }
  }
}

// K8.2 Kernel 2: Position-independent Pass 1 -> Pass 2 QSA KV & Indexer Forward-Copy
// Safe inside hipGraphCapture because it reads *args.d_pos on the device!
__launch_bounds__(128, 8) __global__ void LoopEchoLockKvForwardKernel(
    EchoLockKvCopyArgs args) {
  const std::uint32_t m = blockIdx.x;  // 0..3 (4 QSA layers in Core)
  const std::uint32_t t = blockIdx.y;  // 0..rows-1
  const std::uint32_t tid = threadIdx.x;
  const std::size_t p = static_cast<std::size_t>(*args.d_pos) + t;

  // Copy k_cache and v_cache (kv_dim halves, e.g. 512 halves = 64 uint4s)
  const std::size_t kv_base = p * args.kv_dim;
  for (std::uint32_t i = tid * 8u; i < args.kv_dim; i += 1024u) {
    *reinterpret_cast<uint4*>(args.dst_k[m] + kv_base + i) =
        *reinterpret_cast<const uint4*>(args.src_k[m] + kv_base + i);
    *reinterpret_cast<uint4*>(args.dst_v[m] + kv_base + i) =
        *reinterpret_cast<const uint4*>(args.src_v[m] + kv_base + i);
  }

  // Copy sparse indexer ring & compressed block key when present
  if (args.src_ik[m] != nullptr && args.dst_ik[m] != nullptr && args.idx_cap > 0) {
    const std::size_t ik_base = (p % args.idx_cap) * args.idx_dim;
    for (std::uint32_t i = tid * 4u; i < args.idx_dim; i += 512u) {
      *reinterpret_cast<float4*>(args.dst_ik[m] + ik_base + i) =
          *reinterpret_cast<const float4*>(args.src_ik[m] + ik_base + i);
    }
  }
  if (args.src_bk[m] != nullptr && args.dst_bk[m] != nullptr && args.compress_ratio > 0) {
    const std::size_t bk_base = (p / args.compress_ratio) * args.idx_dim;
    for (std::uint32_t i = tid * 8u; i < args.idx_dim; i += 1024u) {
      *reinterpret_cast<uint4*>(args.dst_bk[m] + bk_base + i) =
          *reinterpret_cast<const uint4*>(args.src_bk[m] + bk_base + i);
    }
  }
}

// K9.2 Batched 4-Mixer Norm + ProjA for decode/speculative batches (rows <= 16):
// Cuts 8 separate kernel launches per extra Core pass down to 2 launches!
__launch_bounds__(256, 4) __global__ void LoopMixerNorm2Kernel(
    const float* __restrict__ s_prev,
    const float* __restrict__ mixer_norm_w,
    std::uint16_t* __restrict__ out_bf16_2,
    std::uint32_t rows,
    float eps) {
  __shared__ float s_red[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const std::uint32_t m = blockIdx.z;  // 0..1
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t lane = tid & 31u;

  const std::size_t in_off = static_cast<std::size_t>(r) * 8192 + h * 2048 + tid * 8;
  const std::size_t c_off = h * 2048 + tid * 8;
  const std::size_t out_off = (static_cast<std::size_t>(m) * rows + r) * 8192 + c_off;
  const float* norm_w = mixer_norm_w + static_cast<std::size_t>(m) * 8192;

  const float4 s0 = *reinterpret_cast<const float4*>(s_prev + in_off);
  const float4 s1 = *reinterpret_cast<const float4*>(s_prev + in_off + 4);
  const float sf[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

  float ss2 = 0.0f;
  #pragma unroll
  for (int j = 0; j < 8; ++j) ss2 = fmaf(sf[j], sf[j], ss2);
  ss2 = wsum32(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();

  const float tot_s2 = s_red[0] + s_red[1] + s_red[2] + s_red[3] +
                       s_red[4] + s_red[5] + s_red[6] + s_red[7];
  const float inv_rms = rsqrtf(tot_s2 * (1.0f / 2048.0f) + eps);

  const float4 w0 = *reinterpret_cast<const float4*>(norm_w + c_off);
  const float4 w1 = *reinterpret_cast<const float4*>(norm_w + c_off + 4);
  const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};

  float u[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) u[j] = sf[j] * inv_rms * wf[j];
  *reinterpret_cast<uint4*>(out_bf16_2 + out_off) = pack_bf16x8(u);
}

__launch_bounds__(128, 8) __global__ void LoopProjA2Kernel(
    const std::uint16_t* __restrict__ x_bf16_2,
    const std::uint16_t* __restrict__ mix_a_2,
    float* __restrict__ out_mid_2,
    std::uint32_t rows) {
  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t k = blockIdx.x * 4u + warp;
  const std::uint32_t r0 = blockIdx.y * 4u;
  const std::uint32_t m = blockIdx.z;  // 0..1

  const std::uint16_t* x_bf16 = x_bf16_2 + static_cast<std::size_t>(m) * rows * 8192;
  const std::uint16_t* w_row = mix_a_2 + (static_cast<std::size_t>(m) * 128 + k) * 8192;
  float* out_mid = out_mid_2 + static_cast<std::size_t>(m) * rows * 128;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int col = static_cast<int>(lane) * 8; col < 8192; col += 256) {
    float wf[8];
    unpack_bf16x8(*reinterpret_cast<const uint4*>(w_row + col), wf);
    if (r0 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0) * 8192 + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc0 = fmaf(xf[j], wf[j], acc0);
    }
    if (r0 + 1 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 1) * 8192 + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc1 = fmaf(xf[j], wf[j], acc1);
    }
    if (r0 + 2 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 2) * 8192 + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc2 = fmaf(xf[j], wf[j], acc2);
    }
    if (r0 + 3 < rows) {
      float xf[8];
      unpack_bf16x8(*reinterpret_cast<const uint4*>(x_bf16 + static_cast<std::size_t>(r0 + 3) * 8192 + col), xf);
      #pragma unroll
      for (int j = 0; j < 8; ++j) acc3 = fmaf(xf[j], wf[j], acc3);
    }
  }
  acc0 = wsum32(acc0);
  acc1 = wsum32(acc1);
  acc2 = wsum32(acc2);
  acc3 = wsum32(acc3);
  if (lane == 0) {
    if (r0 < rows) out_mid[static_cast<std::size_t>(r0) * 128 + k] = bf16_to_f32(f32_to_bf16(acc0));
    if (r0 + 1 < rows) out_mid[static_cast<std::size_t>(r0 + 1) * 128 + k] = bf16_to_f32(f32_to_bf16(acc1));
    if (r0 + 2 < rows) out_mid[static_cast<std::size_t>(r0 + 2) * 128 + k] = bf16_to_f32(f32_to_bf16(acc2));
    if (r0 + 3 < rows) out_mid[static_cast<std::size_t>(r0 + 3) * 128 + k] = bf16_to_f32(f32_to_bf16(acc3));
  }
}

// K9.1 Kernel: Full Pass-2 GDN State/Ring/Conv Forward-Copy (Grid (12, 32), Block 256)
// Safe inside hipGraphCapture: reads *args.d_chain on GPU, keeping Pass 2 GDN state,
// ring slots, conv_state, and speculative conv_snapshots 100% consistent with Pass 1!
__launch_bounds__(256, 4) __global__ void LoopEchoLockGdnForwardKernel(
    EchoLockGdnCopyArgs args) {
  const std::uint32_t m = blockIdx.x;   // 0..11 (12 GDN layers in Core)
  const std::uint32_t bx = blockIdx.y;  // 0..31
  const std::uint32_t tid = bx * 256u + threadIdx.x;
  const std::uint32_t stride = 32u * 256u;  // 8192 threads per layer

  const GdnChainWords cw = *args.d_chain;

  // 1. Copy conv_state (24576 floats = 6144 float4s)
  const std::uint32_t conv_v4 = args.conv_floats >> 2;
  const auto* scv = reinterpret_cast<const float4*>(args.src_conv[m]);
  auto* dcv = reinterpret_cast<float4*>(args.dst_conv[m]);
  for (std::uint32_t i = tid; i < conv_v4; i += stride) {
    dcv[i] = scv[i];
  }

  // 2. Copy n_rows new ring slots at (cw.start + cw.rows + r) % kGdnChainSlots
  if (args.src_ring[m] != nullptr && args.dst_ring[m] != nullptr) {
    const std::uint32_t ring_v4 = args.ring_row_floats >> 2;
    for (std::uint32_t r = 0; r < args.n_rows; ++r) {
      const std::size_t slot = (cw.start + cw.rows + r) % kGdnChainSlots;
      const auto* sr = reinterpret_cast<const float4*>(
          args.src_ring[m] + slot * args.ring_row_floats);
      auto* dr = reinterpret_cast<float4*>(
          args.dst_ring[m] + slot * args.ring_row_floats);
      for (std::uint32_t i = tid; i < ring_v4; i += stride) {
        dr[i] = sr[i];
      }
    }
  }

  // 3. On chain flush, also sync rebuilt recurrent state so Pass 2 state stays aligned
  if (cw.flush != 0 && args.src_state[m] != nullptr && args.dst_state[m] != nullptr) {
    const std::uint32_t st_v4 = args.state_floats >> 2;
    const auto* sst = reinterpret_cast<const float4*>(args.src_state[m]);
    auto* dst = reinterpret_cast<float4*>(args.dst_state[m]);
    for (std::uint32_t i = tid; i < st_v4; i += stride) {
      dst[i] = sst[i];
    }
  }

  // 4. Copy speculative conv_snapshots.rows[0 .. min(n_rows - 1, 7) - 1]
  if (args.speculative != 0 && args.n_rows > 1 && args.d_conv_table != nullptr) {
    const std::uint32_t src_il = 28u + (m / 3u) * 4u + (m % 3u);
    const std::uint32_t dst_il = src_il + 16u;
    const std::uint32_t snap_cnt = args.n_rows - 1 < 7u ? args.n_rows - 1 : 7u;
    for (std::uint32_t r = 0; r < snap_cnt; ++r) {
      const float* sp = args.d_conv_table[src_il].rows[r];
      float* dp = args.d_conv_table[dst_il].rows[r];
      if (sp != nullptr && dp != nullptr) {
        const auto* sp4 = reinterpret_cast<const float4*>(sp);
        auto* dp4 = reinterpret_cast<float4*>(dp);
        for (std::uint32_t i = tid; i < conv_v4; i += stride) {
          dp4[i] = sp4[i];
        }
      }
    }
  }
}

__launch_bounds__(256, 4) __global__ void CompactTreeStateKernel(
    const TreeCompactArgs* __restrict__ d_args) {
  const TreeCompactArgs& a = *d_args;
  const std::uint32_t bid = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (bid < a.num_qsa) {
    __half* kc = a.qsa_k[bid];
    __half* vc = a.qsa_v[bid];
    float* ik = a.qsa_ik[bid];
    for (std::uint32_t r = 1; r < a.keep; ++r) {
      const std::uint32_t wr = a.win_rows[r];
      if (wr != r) {
        const std::size_t s_off = static_cast<std::size_t>(a.base_pos + wr) * a.kv_dim;
        const std::size_t d_off = static_cast<std::size_t>(a.base_pos + r) * a.kv_dim;
        for (std::uint32_t i = tid * 8u; i < a.kv_dim; i += 2048u) {
          *reinterpret_cast<uint4*>(kc + d_off + i) =
              *reinterpret_cast<const uint4*>(kc + s_off + i);
          *reinterpret_cast<uint4*>(vc + d_off + i) =
              *reinterpret_cast<const uint4*>(vc + s_off + i);
        }
        if (ik != nullptr && a.idx_cap > 0) {
          const std::size_t si = static_cast<std::size_t>((a.base_pos + wr) % a.idx_cap) * a.idx_dim;
          const std::size_t di = static_cast<std::size_t>((a.base_pos + r) % a.idx_cap) * a.idx_dim;
          for (std::uint32_t i = tid * 4u; i < a.idx_dim; i += 1024u) {
            *reinterpret_cast<float4*>(ik + di + i) =
                *reinterpret_cast<const float4*>(ik + si + i);
          }
        }
      }
      __syncthreads();
    }
    return;
  }
  if (bid < a.num_qsa + a.num_gdn) {
    const std::uint32_t g = bid - a.num_qsa;
    const float* csrc = a.gdn_conv_src[g];
    float* cdst = a.gdn_conv_dst[g];
    if (csrc != nullptr && cdst != nullptr && csrc != cdst) {
      const std::uint32_t cv4 = a.conv_floats >> 2;
      const auto* s4 = reinterpret_cast<const float4*>(csrc);
      auto* d4 = reinterpret_cast<float4*>(cdst);
      for (std::uint32_t i = tid; i < cv4; i += 256u) {
        d4[i] = s4[i];
      }
    }
    float* ring = a.gdn_ring[g];
    if (ring != nullptr) {
      const std::uint32_t rv4 = a.ring_row_floats >> 2;
      for (std::uint32_t r = 1; r < a.keep; ++r) {
        const std::uint32_t wr = a.win_rows[r];
        if (wr != r) {
          const std::size_t ss = ((a.pass_chain_slot + wr) % kGdnChainSlots) * a.ring_row_floats;
          const std::size_t ds = ((a.pass_chain_slot + r) % kGdnChainSlots) * a.ring_row_floats;
          const auto* sr = reinterpret_cast<const float4*>(ring + ss);
          auto* dr = reinterpret_cast<float4*>(ring + ds);
          for (std::uint32_t i = tid; i < rv4; i += 256u) {
            dr[i] = sr[i];
          }
        }
        __syncthreads();
      }
    }
    return;
  }
  const std::uint32_t extra = bid - (a.num_qsa + a.num_gdn);
  if (extra == 0) {
    if (a.ple_dst != nullptr && a.hc_dim > 0) {
      const std::uint32_t hc4 = a.hc_dim >> 2;
      for (std::uint32_t j = 0; j < a.ple_hist && j < 16u; ++j) {
        const float* ps = a.ple_src[j];
        if (ps != nullptr) {
          float* pd = a.ple_dst + static_cast<std::size_t>(j) * a.hc_dim;
          const auto* s4 = reinterpret_cast<const float4*>(ps);
          auto* d4 = reinterpret_cast<float4*>(pd);
          for (std::uint32_t i = tid; i < hc4; i += 256u) d4[i] = s4[i];
        }
      }
    }
    if (a.dflash_buf != nullptr && a.dflash_row_u16 > 0) {
      const std::uint32_t df8 = a.dflash_row_u16 >> 3;
      for (std::uint32_t r = 1; r < a.keep; ++r) {
        const std::uint32_t wr = a.win_rows[r];
        if (wr != r) {
          const auto* s8 = reinterpret_cast<const uint4*>(a.dflash_buf + static_cast<std::size_t>(wr) * a.dflash_row_u16);
          auto* d8 = reinterpret_cast<uint4*>(a.dflash_buf + static_cast<std::size_t>(r) * a.dflash_row_u16);
          for (std::uint32_t i = tid; i < df8; i += 256u) d8[i] = s8[i];
        }
        __syncthreads();
      }
    }
    return;
  }
  const std::uint32_t vb = extra - 1u;
  if (vb < 16u && a.vlog_buf != nullptr && a.vocab_size > 0) {
    const std::uint32_t v4 = a.vocab_size >> 2;
    const std::uint32_t per_b = (v4 + 15u) / 16u;
    const std::uint32_t lo = vb * per_b;
    const std::uint32_t hi = min(v4, lo + per_b);
    for (std::uint32_t r = 1; r < a.keep; ++r) {
      const std::uint32_t wr = a.win_rows[r];
      if (wr != r && lo < hi) {
        const auto* sv = reinterpret_cast<const float4*>(a.vlog_buf + static_cast<std::size_t>(wr) * a.vocab_size);
        auto* dv = reinterpret_cast<float4*>(a.vlog_buf + static_cast<std::size_t>(r) * a.vocab_size);
        for (std::uint32_t i = lo + tid; i < hi; i += 256u) dv[i] = sv[i];
      }
      __syncthreads();
    }
  }
}

}  // namespace

LoopAdapter::~LoopAdapter() {
  if (dev_buffer != nullptr) {
    (void)hipFree(dev_buffer);
    dev_buffer = nullptr;
  }
  if (h_echolock_stats != nullptr) {
    (void)hipHostFree(h_echolock_stats);
    h_echolock_stats = nullptr;
    d_echolock_stats = nullptr;
  }
}

std::unique_ptr<LoopAdapter> LoopAdapter::Load(
    const std::string& path, std::uint32_t num_passes, float loop_cd_omega,
    float loop_cd_outlier_thresh, int echolock_mode, float echolock_tau_sr,
    float echolock_tau_cos, int echolock_burst_lock, std::string* error_msg) {
  auto fail = [&](const std::string& msg) -> std::unique_ptr<LoopAdapter> {
    if (error_msg != nullptr) *error_msg = msg;
    return nullptr;
  };
  if (num_passes < 2 || num_passes > 3) {
    return fail("LoopAdapter num_passes must be 2 or 3");
  }
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    return fail("Cannot open loop adapter sidecar: " + path);
  }
  const std::size_t file_size = static_cast<std::size_t>(f.tellg());
  if (file_size != kDataBase + kExpectedPayloadBytes) {
    return fail("Unexpected loop adapter sidecar size in " + path);
  }
  f.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> host_bytes(file_size);
  if (!f.read(reinterpret_cast<char*>(host_bytes.data()),
              static_cast<std::streamsize>(file_size))) {
    return fail("Failed reading loop adapter sidecar: " + path);
  }

  FileHeader hdr{};
  std::memcpy(&hdr, host_bytes.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, "GUFOLQ4\0", 8) != 0 || hdr.version != 1 ||
      hdr.core_start != kCoreStart || hdr.core_end != kCoreEnd ||
      hdr.hc_count != kHcCount || hdr.hidden_size != kHidden ||
      hdr.rank != kRank || hdr.num_mixers != kNumMixers) {
    return fail("Invalid GUFOLQ4 header in " + path);
  }

  std::unique_ptr<LoopAdapter> ad(new LoopAdapter());
  ad->num_passes = num_passes;
  ad->eps = hdr.eps;
  ad->loop_cd_omega = loop_cd_omega;
  ad->loop_cd_outlier_thresh = loop_cd_outlier_thresh;
  ad->echolock_mode = (num_passes == 3) ? echolock_mode : 0;
  ad->echolock_tau_sr = echolock_tau_sr;
  ad->echolock_tau_cos = echolock_tau_cos;
  ad->echolock_burst_lock = std::max(1, echolock_burst_lock);
  ad->sha256_hex = crypto::Sha256Hex(host_bytes);
  ad->dev_bytes = kExpectedPayloadBytes;

  if (hipMalloc(&ad->dev_buffer, ad->dev_bytes) != hipSuccess) {
    return fail("hipMalloc failed for LoopAdapter (23.13 MiB)");
  }
  if (hipMemcpy(ad->dev_buffer, host_bytes.data() + kDataBase, ad->dev_bytes,
                hipMemcpyHostToDevice) != hipSuccess) {
    return fail("hipMemcpy failed for LoopAdapter");
  }
  if (hipHostMalloc(reinterpret_cast<void**>(&ad->h_echolock_stats),
                    4 * sizeof(float)) != hipSuccess ||
      hipHostGetDevicePointer(reinterpret_cast<void**>(&ad->d_echolock_stats),
                              ad->h_echolock_stats, 0) != hipSuccess) {
    return fail("hipHostMalloc failed for EchoLock telemetry");
  }
  ad->h_echolock_stats[0] = 1.0f;
  ad->h_echolock_stats[1] = 0.0f;
  ad->h_echolock_stats[2] = 0.0f;
  ad->h_echolock_stats[3] = 0.0f;

  if (const char* ps_env = std::getenv("GUFO_QWEN4_PROMPT_SPLIT");
      ps_env != nullptr && *ps_env != '\0') {
    ad->prompt_split_mode = std::atoi(ps_env);
  }
  if (const char* min_env = std::getenv("GUFO_QWEN4_PROMPT_SPLIT_MIN_TOKENS");
      min_env != nullptr && *min_env != '\0') {
    const long v = std::atol(min_env);
    ad->prompt_split_min_tokens = v > 0 ? static_cast<std::uint32_t>(v) : 0u;
  }
  if (ad->prompt_split_mode > 0) {
    std::fprintf(stderr,
                 "[gufo-k9.6] prompt_split_mode=%d min_tokens=%u (T_prompt=1 -> T_gen=%u)\n",
                 ad->prompt_split_mode, ad->prompt_split_min_tokens, ad->num_passes);
  }

  const auto* base = static_cast<const std::uint8_t*>(ad->dev_buffer);
  ad->norm_s_w = reinterpret_cast<const float*>(base + kOffNormS);
  ad->norm_a_w = reinterpret_cast<const float*>(base + kOffNormA);
  ad->mixer_norm_w = reinterpret_cast<const float*>(base + kOffMixerNorm);
  ad->entry_gs_tanh = reinterpret_cast<const float*>(base + kOffEntryGs);
  ad->entry_gm_tanh = reinterpret_cast<const float*>(base + kOffEntryGm);
  ad->mixer_one_plus_dk_tanh = reinterpret_cast<const float*>(base + kOffMixerDk);
  ad->mixer_gamma_tanh = reinterpret_cast<const float*>(base + kOffMixerGamma);
  ad->entry_a = reinterpret_cast<const std::uint16_t*>(base + kOffEntryA);
  ad->entry_b = reinterpret_cast<const std::uint16_t*>(base + kOffEntryB);
  ad->mix_a = reinterpret_cast<const std::uint16_t*>(base + kOffMixA);
  ad->mix_b = reinterpret_cast<const std::uint16_t*>(base + kOffMixB);
  return ad;
}

void LaunchLoopWorkspaceEntry(const LoopAdapter& ad, int gate_slot,
                              const float* anchor, const float* s_prev,
                              float* out_res, std::uint16_t* temp_bf16,
                              float* temp_mid, std::uint32_t rows,
                              hipStream_t stream) {
  if (rows == 0) return;
  float* mid = temp_mid;
  float* stats_rms_a = temp_mid + static_cast<std::size_t>(rows) * 512;
  const float* gs = ad.entry_gs_tanh + static_cast<std::size_t>(gate_slot) * LoopAdapter::kHcDim;
  const float* gm = ad.entry_gm_tanh + static_cast<std::size_t>(gate_slot) * LoopAdapter::kHcDim;

  LoopEntryPrepKernel<<<dim3(4, rows), 256, 0, stream>>>(
      anchor, s_prev, ad.norm_s_w, ad.norm_a_w, gs, out_res, temp_bf16,
      stats_rms_a, ad.eps);
  LoopProjAKernel<16384><<<dim3(32, (rows + 3) / 4), 128, 0, stream>>>(
      temp_bf16, ad.entry_a, mid, rows);
  LoopProjBEpilogueKernel<false><<<dim3(4, rows), 256, 0, stream>>>(
      mid, ad.entry_b, stats_rms_a, nullptr, gm, out_res, ad.eps);
}

void LaunchLoopPreprojectMixers(const LoopAdapter& ad, const float* s_prev,
                                std::uint16_t* temp_bf16, float* out_mid4,
                                std::uint32_t rows, hipStream_t stream) {
  if (rows == 0) return;
  for (std::uint32_t m0 = 0; m0 < 4; m0 += 2) {
    const float* nw = ad.mixer_norm_w + static_cast<std::size_t>(m0) * LoopAdapter::kHcDim;
    const std::uint16_t* ma = ad.mix_a + static_cast<std::size_t>(m0) * (128 * 8192);
    float* mid_m = out_mid4 + static_cast<std::size_t>(m0) * rows * 128;
    LoopMixerNorm2Kernel<<<dim3(4, rows, 2), 256, 0, stream>>>(
        s_prev, nw, temp_bf16, rows, ad.eps);
    LoopProjA2Kernel<<<dim3(32, (rows + 3) / 4, 2), 128, 0, stream>>>(
        temp_bf16, ma, mid_m, rows);
  }
}

void LaunchLoopApplyMixer(const LoopAdapter& ad, int gate_slot, int mixer_idx,
                          const float* mid_slice, float* inout_res,
                          std::uint32_t rows, hipStream_t stream) {
  if (rows == 0) return;
  const std::size_t g_idx =
      (static_cast<std::size_t>(gate_slot) * 4 + static_cast<std::size_t>(mixer_idx)) *
      LoopAdapter::kHcDim;
  const float* dk = ad.mixer_one_plus_dk_tanh + g_idx;
  const float* gam = ad.mixer_gamma_tanh + g_idx;
  const std::uint16_t* mb =
      ad.mix_b + static_cast<std::size_t>(mixer_idx) * (4 * 128 * 2048);
  LoopProjBEpilogueKernel<true><<<dim3(4, rows), 256, 0, stream>>>(
      mid_slice, mb, nullptr, dk, gam, inout_res, ad.eps);
}

void LaunchLoopCdHidden(const float* s_ref, float* inout_res, float omega,
                        float outlier_thresh, float eps, std::uint32_t rows,
                        hipStream_t stream) {
  if (rows == 0 || omega == 0.0f) return;
  LoopCdHiddenKernel<<<dim3(4, rows), 256, 0, stream>>>(
      s_ref, inout_res, omega, outlier_thresh, eps);
}

void LaunchLoopEchoLockMetric(const float* s_prev, const float* s_cur,
                              float* d_out_stats, float eps,
                              std::uint32_t rows, hipStream_t stream) {
  if (d_out_stats == nullptr) return;
  LoopEchoLockMetricKernel<<<dim3(1, 1), 256, 0, stream>>>(
      s_prev, s_cur, d_out_stats, rows, eps);
}

void LaunchLoopEchoLockKvForward(const EchoLockKvCopyArgs& args,
                                 std::uint32_t rows, hipStream_t stream) {
  if (rows == 0) return;
  LoopEchoLockKvForwardKernel<<<dim3(4, rows), 128, 0, stream>>>(args);
}

void LaunchLoopPromptSplitKvFork(const PromptSplitKvForkArgs& args,
                                 hipStream_t stream) {
  const std::uint32_t work =
      args.n_tokens > args.n_blocks ? args.n_tokens : args.n_blocks;
  if (work == 0u) return;
  const std::uint32_t gy = work > 4096u ? 4096u : work;
  LoopPromptSplitKvForkKernel<<<dim3(4, gy), 128, 0, stream>>>(args);
}

void LaunchLoopEchoLockGdnForward(const EchoLockGdnCopyArgs& args,
                                  hipStream_t stream) {
  if (args.n_rows == 0) return;
  LoopEchoLockGdnForwardKernel<<<dim3(12, 32), 256, 0, stream>>>(args);
}

void LaunchCompactTreeState(const TreeCompactArgs* d_args,
                            std::uint32_t total_blocks,
                            hipStream_t stream) {
  if (d_args == nullptr || total_blocks == 0) return;
  CompactTreeStateKernel<<<dim3(total_blocks, 1), 256, 0, stream>>>(d_args);
}

__launch_bounds__(256, 4) __global__ void LoopCopyU32x4Kernel(
    uint4* __restrict__ dst4, const uint4* __restrict__ src4,
    std::size_t n_vec4, std::uint32_t* __restrict__ dst_tail,
    const std::uint32_t* __restrict__ src_tail, std::size_t tail_u32) {
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * 256u + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * 256u;
  for (std::size_t i = tid; i < n_vec4; i += stride) {
    dst4[i] = src4[i];
  }
  if (tid < tail_u32) {
    dst_tail[tid] = src_tail[tid];
  }
}

void LaunchLoopCopyBytes(void* dst, const void* src, std::size_t bytes,
                         hipStream_t stream) {
  if (bytes == 0 || dst == nullptr || src == nullptr || dst == src) return;
  const std::size_t n_vec4 = bytes >> 4;
  const std::size_t rem_bytes = bytes & 15u;
  const std::size_t tail_u32 = rem_bytes >> 2;
  const std::size_t blocks_raw = (n_vec4 + 255u) / 256u;
  const std::uint32_t grid = static_cast<std::uint32_t>(
      blocks_raw == 0 ? 1u : (blocks_raw > 2048u ? 2048u : blocks_raw));
  auto* d_u8 = static_cast<std::uint8_t*>(dst);
  const auto* s_u8 = static_cast<const std::uint8_t*>(src);
  LoopCopyU32x4Kernel<<<grid, 256, 0, stream>>>(
      reinterpret_cast<uint4*>(d_u8),
      reinterpret_cast<const uint4*>(s_u8),
      n_vec4,
      reinterpret_cast<std::uint32_t*>(d_u8 + (n_vec4 << 4)),
      reinterpret_cast<const std::uint32_t*>(s_u8 + (n_vec4 << 4)),
      tail_u32);
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
