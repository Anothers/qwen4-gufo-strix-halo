#ifndef GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LORA_ADAPTER_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LORA_ADAPTER_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/models/qwen4_35b_a3b/config.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

struct DeviceLayer;

enum class LoraFmt : std::uint8_t {
  kF32 = 0,
  kF16 = 1,
  kBF16 = 2,
};

struct LoraSlice {
  const __half* a{nullptr};    ///< [rank, cols] row-major F16 on GPU
  const __half* b_t{nullptr};  ///< [rank, out_rows] row-major F16 (B transposed)
  std::uint32_t rank{0};
  std::uint32_t cols{0};
  std::uint32_t out_rows{0};
  std::uint32_t row_offset{0};
  float scale{1.0f};  ///< (alpha / rank) * user_scale
};

struct LoraBinding {
  static constexpr std::uint32_t kMaxSlices = 3;
  std::uint32_t num_slices{0};
  LoraSlice slices[kMaxSlices]{};

  [[nodiscard]] bool empty() const noexcept { return num_slices == 0; }
};

struct LoraAdapter {
  static constexpr std::uint32_t kScratchRankCap = 64;

  std::string path;
  std::string sha256_hex;  ///< 16-char SHA-256 prefix of the GGUF file
  float alpha{0.0f};
  float user_scale{1.0f};
  std::uint32_t max_rank{0};
  std::uint32_t bound_pairs{0};
  std::uint32_t split_block_diag{0};
  std::size_t device_bytes{0};
  void* device_slab{nullptr};
  std::size_t f16_cache_bytes{0};
  void* f16_cache_slab{nullptr};
  std::uint32_t f16_cached_tensors{0};
  std::vector<LoraBinding> bindings;

  LoraAdapter() = default;
  ~LoraAdapter();
  LoraAdapter(const LoraAdapter&) = delete;
  LoraAdapter& operator=(const LoraAdapter&) = delete;

  [[nodiscard]] static std::unique_ptr<LoraAdapter> LoadGguf(
      const std::string& path, float user_scale, const Config& config,
      std::vector<DeviceLayer>& layers, std::string* error_msg);
};

/// Applies all slices in `binding` in place:
///   out[t, row_offset + j] += scale * (B @ (A @ x[t]))[j]
/// When `out2 != nullptr && split_row > 0`, rows with `row_offset + j >= split_row`
/// accumulate into `out2[t, (row_offset + j) - split_row]` with stride `out2_stride`.
/// When `blas != nullptr && n_tokens >= 32` (not capturing, main stream), uses
/// hipBLAS Tensor-Core GEMM for wide prefill.
void ApplyLoraBinding(const LoraBinding& binding, const void* x, LoraFmt x_fmt,
                      std::uint32_t x_stride, void* out, LoraFmt out_fmt,
                      std::uint32_t out_stride, std::uint32_t n_tokens,
                      float* mid_scratch, std::uint32_t mid_cap_floats,
                      hipStream_t stream, void* out2 = nullptr,
                      std::uint32_t out2_stride = 0,
                      std::uint32_t split_row = 0,
                      hipblasHandle_t blas = nullptr);

/// Merges LoRA slices overlapping rows [w_row_begin, w_row_begin + w_rows)
/// directly into a dequantized F16 weight matrix W [w_rows, cols] (row-major):
///   W[j - w_row_begin, k] += scale * sum_r B_T[r, j - slice.row_offset] * A[r, k]
/// Returns true if handled via hipBLAS Tensor-Core GEMM.
bool MergeLoraIntoF16Weight(const LoraBinding& binding, __half* w_f16,
                            std::uint32_t w_row_begin, std::uint32_t w_rows,
                            std::uint32_t cols, hipblasHandle_t blas);

/// Fused Gated Shared-Expert LoRA + SwiGLU for F32 decode/verify:
///   g = gate_out[t, j] + lora(gate_binding, x[t])[j]
///   u = up_out[t, j]   + lora(up_binding,   x[t])[j]
///   gate_out[t, j] = (g / (1 + expf(-g))) * u
/// Reads x ONCE across both bindings and writes gate_out once.
void ApplyLoraGatedSwigluF32(const LoraBinding& gate_binding,
                             const LoraBinding& up_binding,
                             const float* x, std::uint32_t cols,
                             float* gate_out, const float* up_out,
                             std::uint32_t out_rows, std::uint32_t n_tokens,
                             float* mid_scratch, std::uint32_t mid_cap_floats,
                             hipStream_t stream);

}  // namespace gufo::models::qwen4_35b_a3b::rocm

#endif  // GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LORA_ADAPTER_HPP_
