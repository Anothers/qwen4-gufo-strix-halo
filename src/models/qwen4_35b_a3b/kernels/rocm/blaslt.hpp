#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "src/models/qwen4_35b_a3b/kernels/rocm/pp_tiles.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

/// Dense 16-bit projections with F32 accumulation and output. Plans depend
/// only on tensor geometry and the pinned HIP library, never runtime timing.
class BlasLt {
public:
  ~BlasLt();
  BlasLt(const BlasLt&) = delete;
  BlasLt& operator=(const BlasLt&) = delete;

  [[nodiscard]] static std::unique_ptr<BlasLt> Create(hipStream_t stream,
                                                      std::string* error_msg);

  /// Prepare descriptors and load the solution library without launching a
  /// GEMM or reading model data. Gemm uses the same exact-shape plan.
  [[nodiscard]] bool Prepare(hipDataType type, int m, int n, int k,
                             std::string* error_msg);
  /// Row-major out[n][m] = input[n][k] * weights[m][k]^T.
  [[nodiscard]] bool Gemm(const void* weights, const void* input, float* out,
                          hipDataType type, int m, int n, int k,
                          std::string* error_msg);
  /// Gemm through the library kernel even where Gemm runs its own kernel
  /// (benchmarks compare the two).
  [[nodiscard]] bool LibraryGemm(const void* weights, const void* input,
                                 float* out, hipDataType type, int m, int n,
                                 int k, std::string* error_msg);
  /// Whether Gemm runs its own position-invariant kernel for this shape.
  [[nodiscard]] static bool UsesOwnKernel(hipDataType type, int m, int k);

  /// Pre-tune zero-workspace F16->F16 algorithms for a list of (m, n, k)
  /// shapes using private temporary buffers (safe outside stream capture).
  void TuneF16Shape(int m, int n, int k);
  static int BucketF16N(int n);

  /// Pre-tune zero-workspace F16/BF16 -> F32 algorithms for wide prefill.
  void TuneF32Shape(hipDataType type, int m, int n, int k);
  static int BucketF32N(int n);

  /// Row-major out[n][m] (F16) = input[n][k] (F16) * weights[m][k]^T (F16)
  /// with F32 accumulation, using bucket-tuned zero-workspace hipBLASLt algos.
  [[nodiscard]] bool GemmF16(const __half* weights, const __half* input,
                             __half* out, int m, int n, int k,
                             std::string* error_msg, bool panel_input = false);

  [[nodiscard]] bool GemmF16Pair(const __half* w1, const __half* w2,
                                 const __half* input, __half* out1,
                                 __half* out2, int m1, int m2, int n, int k,
                                 std::string* error_msg);

  pp::Workspace panels_;
  bool CanBlockOutput(const void* weight, int n);

private:
  BlasLt() = default;

  struct Plan;
  struct F16IoPlan;
  std::unique_ptr<Plan> MakePlan(hipDataType type, int m, int n, int k,
                                 std::string* error_msg) const;
  Plan* FindPlan(hipDataType type, int m, int n, int k, std::string* error_msg);
  bool Run(Plan& plan, const void* weights, const void* input, float* out,
           std::string* error_msg);
  bool EnsureF16Op(std::string* error_msg);
  hipblasLtMatrixLayout_t GetF16WeightLayout(int m, int k,
                                             std::string* error_msg);
  F16IoPlan* GetF16IoPlan(int m, int n, int k, std::string* error_msg);

  hipblasLtHandle_t handle_{nullptr};
  hipStream_t stream_{nullptr};
  std::map<std::array<int, 4>, std::unique_ptr<Plan>> plans_;

  hipblasLtMatmulDesc_t f16_op_{nullptr};
  std::map<std::array<int, 2>, hipblasLtMatrixLayout_t> f16_w_layouts_;
  std::map<std::array<int, 3>, hipblasLtMatmulAlgo_t> f16_tuned_algos_;
  std::map<std::array<int, 4>, hipblasLtMatmulAlgo_t> f32_tuned_algos_;
  std::map<std::array<int, 3>, std::unique_ptr<F16IoPlan>> f16_io_plans_;
};

}  // namespace gufo::models::qwen4_35b_a3b::rocm

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_KERNELS_ROCM_BLASLT_HPP_
