#include "src/models/qwen4_35b_a3b/kernels/rocm/blaslt.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <hipblaslt/hipblaslt-ext.hpp>

#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

void AssignError(std::string* error, const char* message) {
  if (error != nullptr) {
    *error = message;
  }
}

/// The hidden widths of the supported qwen4exp models (Flash-Next 2560,
/// Qwen4-35B-A3B 2048).
bool IsHiddenWidth(int k) {
  return k == 2560 || k == 2048;
}

bool OwnF16(hipDataType type, int k) {
  return type == HIP_R_16F && IsHiddenWidth(k);
}

bool OwnBf16(hipDataType type, int m, int k) {
  return type == HIP_R_16BF && IsHiddenWidth(k) &&
         (m == 512 || m == 256 || m == 128 || m == 64);
}



}  // namespace

int BlasLt::BucketF16N(int n) {
  if (n <= 32) return 32;
  if (n <= 64) return 64;
  if (n <= 128) return 128;
  if (n <= 256) return 256;
  if (n <= 512) return 448;
  if (n <= 1024) return 768;
  if (n <= 2048) return 1536;
  return 4096;
}

int BlasLt::BucketF32N(int n) {
  if (n <= 2048) return 1024;
  if (n <= 6144) return 4096;
  return 16384;
}

static bool BlasLtTunedF32Enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_BLASLT_TUNED_F32");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
  }();
  return enabled;
}

struct BlasLt::Plan {
  hipblasLtMatmulDesc_t operation{nullptr};
  hipblasLtMatrixLayout_t weights{nullptr};
  hipblasLtMatrixLayout_t input{nullptr};
  hipblasLtMatrixLayout_t output{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};

  ~Plan() {
    if (output != nullptr) (void)hipblasLtMatrixLayoutDestroy(output);
    if (input != nullptr) (void)hipblasLtMatrixLayoutDestroy(input);
    if (weights != nullptr) (void)hipblasLtMatrixLayoutDestroy(weights);
    if (operation != nullptr) (void)hipblasLtMatmulDescDestroy(operation);
  }
};

struct BlasLt::F16IoPlan {
  hipblasLtMatrixLayout_t input{nullptr};
  hipblasLtMatrixLayout_t output{nullptr};
  hipblasLtMatmulAlgo_t algorithm{};

  ~F16IoPlan() {
    if (output != nullptr) (void)hipblasLtMatrixLayoutDestroy(output);
    if (input != nullptr) (void)hipblasLtMatrixLayoutDestroy(input);
  }
};

BlasLt::~BlasLt() {
  f16_io_plans_.clear();
  for (auto& kv : f16_w_layouts_) {
    if (kv.second != nullptr) {
      (void)hipblasLtMatrixLayoutDestroy(kv.second);
    }
  }
  f16_w_layouts_.clear();
  if (f16_op_ != nullptr) {
    (void)hipblasLtMatmulDescDestroy(f16_op_);
  }
  plans_.clear();
  if (handle_ != nullptr) {
    (void)hipblasLtDestroy(handle_);
  }
}

std::unique_ptr<BlasLt> BlasLt::Create(hipStream_t stream, std::string* error) {
  std::unique_ptr<BlasLt> blas(new BlasLt());
  blas->stream_ = stream;
  if (hipblasLtCreate(&blas->handle_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipblasLtCreate failed");
    return nullptr;
  }
  return blas;
}

std::unique_ptr<BlasLt::Plan> BlasLt::MakePlan(hipDataType type, int m, int n,
                                               int k,
                                               std::string* error) const {
  auto p = std::make_unique<Plan>();
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  const hipblasOperation_t normal = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescCreate(&p->operation, HIPBLAS_COMPUTE_32F,
                                HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
          sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(
          p->operation, HIPBLASLT_MATMUL_DESC_TRANSB, &normal,
          sizeof(normal)) != HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->weights, type, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->input, type, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&p->output, HIP_R_32F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt descriptor creation failed");
    return nullptr;
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  const auto usable = [&](hipblasLtMatmulAlgo_t& algorithm) {
    std::size_t workspace = 0;
    return hipblaslt_ext::matmulIsAlgoSupported(
               handle_, p->operation, &one, p->weights, p->input, &zero,
               p->output, p->output, algorithm,
               workspace) == HIPBLAS_STATUS_SUCCESS &&
           workspace == 0;
  };

  if (n >= 256 && BlasLtTunedF32Enabled()) {
    const std::array<int, 4> tkey{static_cast<int>(type), m, BucketF32N(n), k};
    auto tit = f32_tuned_algos_.find(tkey);
    if (tit != f32_tuned_algos_.end()) {
      hipblasLtMatmulAlgo_t algo = tit->second;
      if (usable(algo)) {
        p->algorithm = algo;
        return p;
      }
    }
  }

  hipblasLtMatmulPreference_t preference = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&preference) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt preference creation failed");
    return nullptr;
  }
  constexpr std::size_t workspace = 0;
  (void)hipblasLtMatmulPreferenceSetAttribute(
      preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
      sizeof(workspace));
  std::array<hipblasLtMatmulHeuristicResult_t, 16> candidates{};
  int count = 0;
  const auto status = hipblasLtMatmulAlgoGetHeuristic(
      handle_, p->operation, p->weights, p->input, p->output, p->output,
      preference, candidates.size(), candidates.data(), &count);
  (void)hipblasLtMatmulPreferenceDestroy(preference);

  if (status == HIPBLAS_STATUS_SUCCESS) {
    for (int i = 0; i < count; ++i) {
      if (candidates[i].state == HIPBLAS_STATUS_SUCCESS &&
          candidates[i].workspaceSize == 0 && usable(candidates[i].algo)) {
        p->algorithm = candidates[i].algo;
        return p;
      }
    }
  }
  AssignError(error, "no workspace-free hipBLASLt kernel for the GEMM shape");
  return nullptr;
}

bool BlasLt::Gemm(const void* weights, const void* input, float* out,
                  hipDataType type, int m, int n, int k, std::string* error) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  const bool use_tuned =
      n >= 256 && BlasLtTunedF32Enabled() &&
      f32_tuned_algos_.find({static_cast<int>(type), m, BucketF32N(n), k}) !=
          f32_tuned_algos_.end();
  if (!use_tuned && OwnF16(type, k)) {
    return UnquantizedF16Gemm(weights, static_cast<const __half*>(input), out,
                              n, m, k, stream_);
  }
  if (!use_tuned && OwnBf16(type, m, k)) {
    return DenseBf16Gemm(weights, input, out, n, m, k, stream_);
  }
  Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && Run(*p, weights, input, out, error);
}

bool BlasLt::Prepare(hipDataType type, int m, int n, int k,
                     std::string* error) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt dimensions must be positive");
    return false;
  }
  return OwnF16(type, k) || OwnBf16(type, m, k) ||
         FindPlan(type, m, n, k, error) != nullptr;
}

BlasLt::Plan* BlasLt::FindPlan(hipDataType type, int m, int n, int k,
                               std::string* error) {
  const std::array<int, 4> key{static_cast<int>(type), m, n, k};
  auto& p = plans_[key];
  if (!p)
    p = MakePlan(type, m, n, k, error);
  return p.get();
}

bool BlasLt::UsesOwnKernel(hipDataType type, int m, int k) {
  return OwnF16(type, k) || OwnBf16(type, m, k);
}

bool BlasLt::LibraryGemm(const void* weights, const void* input, float* out,
                         hipDataType type, int m, int n, int k,
                         std::string* error) {
  Plan* p = FindPlan(type, m, n, k, error);
  return p != nullptr && Run(*p, weights, input, out, error);
}

bool BlasLt::Run(Plan& p, const void* weights, const void* input, float* out,
                 std::string* error) {
  const float one = 1.0F;
  const float zero = 0.0F;
  if (hipblasLtMatmul(handle_, p.operation, &one, weights, p.weights, input,
                      p.input, &zero, out, p.output, out, p.output,
                      &p.algorithm, nullptr, 0,
                      stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt GEMM failed");
    return false;
  }
  return true;
}

bool BlasLt::EnsureF16Op(std::string* error) {
  if (f16_op_ != nullptr) return true;
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  const hipblasOperation_t normal = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescCreate(&f16_op_, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(f16_op_, HIPBLASLT_MATMUL_DESC_TRANSA,
                                      &transpose, sizeof(transpose)) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(f16_op_, HIPBLASLT_MATMUL_DESC_TRANSB,
                                      &normal, sizeof(normal)) !=
          HIPBLAS_STATUS_SUCCESS) {
    if (f16_op_ != nullptr) {
      (void)hipblasLtMatmulDescDestroy(f16_op_);
      f16_op_ = nullptr;
    }
    AssignError(error, "hipBLASLt F16 matmul desc creation failed");
    return false;
  }
  return true;
}

hipblasLtMatrixLayout_t BlasLt::GetF16WeightLayout(int m, int k,
                                                   std::string* error) {
  const std::array<int, 2> key{m, k};
  auto it = f16_w_layouts_.find(key);
  if (it != f16_w_layouts_.end()) return it->second;
  hipblasLtMatrixLayout_t w = nullptr;
  if (hipblasLtMatrixLayoutCreate(&w, HIP_R_16F, k, m, k) !=
      HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt F16 weight layout creation failed");
    return nullptr;
  }
  f16_w_layouts_[key] = w;
  return w;
}

void BlasLt::TuneF32Shape(hipDataType type, int m, int n, int k) {
  if (!BlasLtTunedF32Enabled()) return;
  const std::array<int, 4> key{static_cast<int>(type), m, n, k};
  if (f32_tuned_algos_.find(key) != f32_tuned_algos_.end()) return;

  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t lw = nullptr;
  hipblasLtMatrixLayout_t li = nullptr;
  hipblasLtMatrixLayout_t lo = nullptr;
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  const hipblasOperation_t normal = HIPBLAS_OP_N;
  if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                      &transpose, sizeof(transpose)) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB,
                                      &normal, sizeof(normal)) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&lw, type, k, m, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&li, type, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&lo, HIP_R_32F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    if (lo != nullptr) (void)hipblasLtMatrixLayoutDestroy(lo);
    if (li != nullptr) (void)hipblasLtMatrixLayoutDestroy(li);
    if (lw != nullptr) (void)hipblasLtMatrixLayoutDestroy(lw);
    if (op != nullptr) (void)hipblasLtMatmulDescDestroy(op);
    return;
  }

  hipblasLtMatmulPreference_t pref = nullptr;
  constexpr std::size_t ws = 0;
  std::array<hipblasLtMatmulHeuristicResult_t, 32> cands{};
  int count = 0;
  if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    (void)hipblasLtMatmulAlgoGetHeuristic(handle_, op, lw, li, lo, lo, pref,
                                          cands.size(), cands.data(), &count);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
  }

  const std::size_t sz_a = static_cast<std::size_t>(m) * k * 2;
  const std::size_t sz_b = static_cast<std::size_t>(k) * n * 2;
  const std::size_t sz_c = static_cast<std::size_t>(m) * n * sizeof(float);
  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  hipEvent_t t0 = nullptr;
  hipEvent_t t1 = nullptr;
  bool can_time = (sz_a + sz_b + sz_c <= 512ULL * 1024 * 1024) &&
                  hipMalloc(&dA, sz_a) == hipSuccess &&
                  hipMalloc(&dB, sz_b) == hipSuccess &&
                  hipMalloc(&dC, sz_c) == hipSuccess &&
                  hipEventCreate(&t0) == hipSuccess &&
                  hipEventCreate(&t1) == hipSuccess;
  if (can_time) {
    (void)hipMemset(dA, 0, sz_a);
    (void)hipMemset(dB, 0, sz_b);
    (void)hipMemset(dC, 0, sz_c);
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  bool found = false;
  hipblasLtMatmulAlgo_t best{};
  float best_ms = 1e30F;
  int best_idx = -1;
  const int reps =
      (static_cast<std::size_t>(m) * n * k > 2000000000ULL) ? 3 : 6;

  bool clock_warmed = false;
  for (int i = 0; i < count; ++i) {
    if (cands[i].state != HIPBLAS_STATUS_SUCCESS || cands[i].workspaceSize != 0)
      continue;
    std::size_t req_ws = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(handle_, op, &one, lw, li, &zero,
                                             lo, lo, cands[i].algo, req_ws) !=
            HIPBLAS_STATUS_SUCCESS ||
        req_ws != 0) {
      continue;
    }
    if (!can_time) {
      best = cands[i].algo;
      best_idx = i;
      found = true;
      break;
    }
    if (!clock_warmed) {
      clock_warmed = true;
      for (int w = 0; w < 6; ++w) {
        (void)hipblasLtMatmul(handle_, op, &one, dA, lw, dB, li, &zero, dC, lo,
                              dC, lo, &cands[i].algo, nullptr, 0, stream_);
      }
      (void)hipStreamSynchronize(stream_);
    }
    if (hipblasLtMatmul(handle_, op, &one, dA, lw, dB, li, &zero, dC, lo, dC,
                        lo, &cands[i].algo, nullptr, 0, stream_) !=
        HIPBLAS_STATUS_SUCCESS) {
      continue;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) continue;
    (void)hipEventRecord(t0, stream_);
    bool ok = true;
    for (int r = 0; r < reps; ++r) {
      if (hipblasLtMatmul(handle_, op, &one, dA, lw, dB, li, &zero, dC, lo, dC,
                          lo, &cands[i].algo, nullptr, 0, stream_) !=
          HIPBLAS_STATUS_SUCCESS) {
        ok = false;
        break;
      }
    }
    (void)hipEventRecord(t1, stream_);
    if (!ok || hipEventSynchronize(t1) != hipSuccess) continue;
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, t0, t1);
    if (ms < best_ms) {
      best_ms = ms;
      best = cands[i].algo;
      best_idx = i;
      found = true;
    }
  }

  if (found) {
    f32_tuned_algos_[key] = best;
    if (std::getenv("GUFO_PROF") != nullptr ||
        std::getenv("GUFO_BLASLT_LOG") != nullptr) {
      std::fprintf(stderr,
                   "[BLASLT_TUNE_F32] %s (%d,%d,%d) algo=%d/%d %.3fms\n",
                   type == HIP_R_16BF ? "BF16" : "F16", m, n, k, best_idx,
                   count, can_time ? best_ms / reps : 0.0F);
    }
  }

  if (t0 != nullptr) (void)hipEventDestroy(t0);
  if (t1 != nullptr) (void)hipEventDestroy(t1);
  if (dC != nullptr) (void)hipFree(dC);
  if (dB != nullptr) (void)hipFree(dB);
  if (dA != nullptr) (void)hipFree(dA);
  (void)hipblasLtMatrixLayoutDestroy(lo);
  (void)hipblasLtMatrixLayoutDestroy(li);
  (void)hipblasLtMatrixLayoutDestroy(lw);
  (void)hipblasLtMatmulDescDestroy(op);
}

void BlasLt::TuneF16Shape(int m, int n, int k) {
  const std::array<int, 3> key{m, n, k};
  if (f16_tuned_algos_.find(key) != f16_tuned_algos_.end()) return;
  std::string err;
  if (!EnsureF16Op(&err)) return;
  hipblasLtMatrixLayout_t lw = GetF16WeightLayout(m, k, &err);
  if (lw == nullptr) return;
  hipblasLtMatrixLayout_t li = nullptr;
  hipblasLtMatrixLayout_t lo = nullptr;
  if (hipblasLtMatrixLayoutCreate(&li, HIP_R_16F, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&lo, HIP_R_16F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    if (li != nullptr) (void)hipblasLtMatrixLayoutDestroy(li);
    if (lo != nullptr) (void)hipblasLtMatrixLayoutDestroy(lo);
    return;
  }

  hipblasLtMatmulPreference_t pref = nullptr;
  constexpr std::size_t ws = 0;
  std::array<hipblasLtMatmulHeuristicResult_t, 32> cands{};
  int count = 0;
  if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    (void)hipblasLtMatmulAlgoGetHeuristic(handle_, f16_op_, lw, li, lo, lo,
                                          pref, cands.size(), cands.data(),
                                          &count);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
  }

  // Optional host-specific replay of a validated algorithm selection.
  // Each entry is m,n,k,index,count. Check support and workspace before
  // use; new shapes and incompatible candidates follow the normal tuner.
  if (const char* replay = std::getenv("GUFO_QWEN4_F16_ALGOS")) {
    for (const char* at = replay; *at != '\0';) {
      int rm, rn, rk, chosen, expected_count, bytes = 0;
      if (std::sscanf(at, "%d,%d,%d,%d,%d%n", &rm, &rn, &rk, &chosen,
                      &expected_count, &bytes) != 5 || bytes <= 0)
        break;
      if (m == rm && n == rn && k == rk && expected_count == count &&
          chosen >= 0 && chosen < count && cands[chosen].state == HIPBLAS_STATUS_SUCCESS &&
          cands[chosen].workspaceSize == 0) {
        std::size_t required = 0;
        const float one = 1.0F, zero = 0.0F;
        if (hipblaslt_ext::matmulIsAlgoSupported(
                handle_, f16_op_, &one, lw, li, &zero, lo, lo,
                cands[chosen].algo, required) == HIPBLAS_STATUS_SUCCESS && required == 0) {
          f16_tuned_algos_[key] = cands[chosen].algo;
          std::fprintf(stderr, "[F16_REPLAY] (%d,%d,%d) algo=%d/%d\n",
                       m, n, k, chosen, count);
          (void)hipblasLtMatrixLayoutDestroy(lo);
          (void)hipblasLtMatrixLayoutDestroy(li);
          return;
        }
      }
      at += bytes;
      if (*at != ':') break;
      ++at;
    }
  }

  const std::size_t sz_a = static_cast<std::size_t>(m) * k * sizeof(__half);
  const std::size_t sz_b = static_cast<std::size_t>(k) * n * sizeof(__half);
  const std::size_t sz_c = static_cast<std::size_t>(m) * n * sizeof(__half);
  void* dA = nullptr;
  void* dB = nullptr;
  void* dC = nullptr;
  hipEvent_t t0 = nullptr;
  hipEvent_t t1 = nullptr;
  bool can_time = (sz_a + sz_b + sz_c <= 512ULL * 1024 * 1024) &&
                  hipMalloc(&dA, sz_a) == hipSuccess &&
                  hipMalloc(&dB, sz_b) == hipSuccess &&
                  hipMalloc(&dC, sz_c) == hipSuccess &&
                  hipEventCreate(&t0) == hipSuccess &&
                  hipEventCreate(&t1) == hipSuccess;
  if (can_time) {
    (void)hipMemset(dA, 0, sz_a);
    (void)hipMemset(dB, 0, sz_b);
    (void)hipMemset(dC, 0, sz_c);
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  bool found = false;
  hipblasLtMatmulAlgo_t best{};
  float best_ms = 1e30F;
  int best_idx = -1;
  const int reps = (static_cast<std::size_t>(m) * n * k > 2000000000ULL) ? 2 : 5;

  bool clock_warmed = false;
  for (int i = 0; i < count; ++i) {
    if (cands[i].state != HIPBLAS_STATUS_SUCCESS || cands[i].workspaceSize != 0)
      continue;
    std::size_t req_ws = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(handle_, f16_op_, &one, lw, li,
                                             &zero, lo, lo, cands[i].algo,
                                             req_ws) !=
            HIPBLAS_STATUS_SUCCESS ||
        req_ws != 0) {
      continue;
    }
    if (!can_time) {
      best = cands[i].algo;
      best_idx = i;
      found = true;
      break;
    }
    if (!clock_warmed) {
      clock_warmed = true;
      for (int w = 0; w < 10; ++w) {
        (void)hipblasLtMatmul(handle_, f16_op_, &one, dA, lw, dB, li, &zero,
                              dC, lo, dC, lo, &cands[i].algo, nullptr, 0,
                              stream_);
      }
      (void)hipStreamSynchronize(stream_);
    }
    if (hipblasLtMatmul(handle_, f16_op_, &one, dA, lw, dB, li, &zero, dC, lo,
                        dC, lo, &cands[i].algo, nullptr, 0,
                        stream_) != HIPBLAS_STATUS_SUCCESS) {
      continue;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) continue;
    (void)hipEventRecord(t0, stream_);
    bool ok = true;
    for (int r = 0; r < reps; ++r) {
      if (hipblasLtMatmul(handle_, f16_op_, &one, dA, lw, dB, li, &zero, dC,
                          lo, dC, lo, &cands[i].algo, nullptr, 0,
                          stream_) != HIPBLAS_STATUS_SUCCESS) {
        ok = false;
        break;
      }
    }
    (void)hipEventRecord(t1, stream_);
    if (!ok || hipEventSynchronize(t1) != hipSuccess) continue;
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, t0, t1);
    if (ms < best_ms) {
      best_ms = ms;
      best = cands[i].algo;
      best_idx = i;
      found = true;
    }
  }

  if (found) {
    f16_tuned_algos_[key] = best;
    const double tf =
        can_time && best_ms > 0.0F
            ? (2.0 * m * n * k * reps) / (static_cast<double>(best_ms) * 1e9)
            : 0.0;
    std::fprintf(stderr,
                 "[BLASLT_TUNE] F16 (%d,%d,%d) algo=%d/%d %.3fms (%.1f TF)\n",
                 m, n, k, best_idx, count,
                 can_time ? best_ms / reps : 0.0F, tf);
  }

  if (t0 != nullptr) (void)hipEventDestroy(t0);
  if (t1 != nullptr) (void)hipEventDestroy(t1);
  if (dC != nullptr) (void)hipFree(dC);
  if (dB != nullptr) (void)hipFree(dB);
  if (dA != nullptr) (void)hipFree(dA);
  (void)hipblasLtMatrixLayoutDestroy(lo);
  (void)hipblasLtMatrixLayoutDestroy(li);
}

BlasLt::F16IoPlan* BlasLt::GetF16IoPlan(int m, int n, int k,
                                        std::string* error) {
  const std::array<int, 3> key{m, n, k};
  auto it = f16_io_plans_.find(key);
  if (it != f16_io_plans_.end()) return it->second.get();

  if (!EnsureF16Op(error)) return nullptr;
  hipblasLtMatrixLayout_t lw = GetF16WeightLayout(m, k, error);
  if (lw == nullptr) return nullptr;

  auto plan = std::make_unique<F16IoPlan>();
  if (hipblasLtMatrixLayoutCreate(&plan->input, HIP_R_16F, k, n, k) !=
          HIPBLAS_STATUS_SUCCESS ||
      hipblasLtMatrixLayoutCreate(&plan->output, HIP_R_16F, m, n, m) !=
          HIPBLAS_STATUS_SUCCESS) {
    AssignError(error, "hipBLASLt F16 io layout creation failed");
    return nullptr;
  }

  const float one = 1.0F;
  const float zero = 0.0F;
  const auto usable = [&](hipblasLtMatmulAlgo_t& algo) {
    std::size_t ws = 0;
    return hipblaslt_ext::matmulIsAlgoSupported(
               handle_, f16_op_, &one, lw, plan->input, &zero, plan->output,
               plan->output, algo, ws) == HIPBLAS_STATUS_SUCCESS &&
           ws == 0;
  };

  bool ok = false;
  const int bn = BucketF16N(n);
  auto tit = f16_tuned_algos_.find({m, bn, k});
  if (tit != f16_tuned_algos_.end()) {
    // Trust bucket-tuned zero-workspace algo directly to avoid expensive CPU
    // matmulIsAlgoSupported() calls for every unique expert row count.
    // GemmF16 lazily validates/falls back if hipblasLtMatmul ever rejects it.
    plan->algorithm = tit->second;
    ok = true;
  }
  if (!ok) {
    hipblasLtMatmulPreference_t pref = nullptr;
    constexpr std::size_t ws = 0;
    std::array<hipblasLtMatmulHeuristicResult_t, 16> cands{};
    int count = 0;
    if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
      (void)hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
      (void)hipblasLtMatmulAlgoGetHeuristic(
          handle_, f16_op_, lw, plan->input, plan->output, plan->output, pref,
          cands.size(), cands.data(), &count);
      (void)hipblasLtMatmulPreferenceDestroy(pref);
    }
    for (int i = 0; i < count; ++i) {
      if (cands[i].state == HIPBLAS_STATUS_SUCCESS &&
          cands[i].workspaceSize == 0 && usable(cands[i].algo)) {
        plan->algorithm = cands[i].algo;
        ok = true;
        break;
      }
    }
  }
  if (!ok) {
    AssignError(error, "no workspace-free hipBLASLt F16 kernel for shape");
    return nullptr;
  }
  auto* raw = plan.get();
  f16_io_plans_[key] = std::move(plan);
  return raw;
}

bool BlasLt::CanBlockOutput(const void* w, int n) {
  if (!panels_.index || !w || n < 4096)
    return false;
  auto* p = GetF16IoPlan(2048, 4096, 4096, nullptr);
  return p && pp::PanelOutput(panels_, w, n,
                              hipblaslt_ext::getIndexFromAlgo(p->algorithm));
}

bool BlasLt::GemmF16(const __half* weights, const __half* input, __half* out,
                     int m, int n, int k, std::string* error,
                     bool panel_input) {
  if (m <= 0 || n <= 0 || k <= 0) {
    AssignError(error, "hipBLASLt F16 dimensions must be positive");
    return false;
  }
  if (panels_.index && n > 4096 && m >= 2048 && k >= 2048 &&
      panels_.index->find(weights) != panels_.index->end()) {
    auto result = pp::Project(panels_, weights, input, out, m, n, k, 0, stream_,
                              panel_input);
    if (result == pp::Outcome::Complete)
      return true;
    AssignError(error, "wide panel projection dispatch failure");
    return false;
  }
  hipblasLtMatrixLayout_t lw = GetF16WeightLayout(m, k, error);
  if (lw == nullptr) return false;
  F16IoPlan* p = GetF16IoPlan(m, n, k, error);
  if (p == nullptr) return false;
  if (panels_.index && m >= 2048 && k >= 2048) {
    auto result = pp::Project(panels_, weights, input, out, m, n, k,
                              hipblaslt_ext::getIndexFromAlgo(p->algorithm),
                              stream_, panel_input);
    if (result == pp::Outcome::Complete)
      return true;
    if (result == pp::Outcome::Error) {
      AssignError(error,
                  "invalid panel geometry or projection dispatch failure");
      return false;
    }
  }
  const float one = 1.0F;
  const float zero = 0.0F;
  if (hipblasLtMatmul(handle_, f16_op_, &one, weights, lw, input, p->input,
                      &zero, out, p->output, out, p->output, &p->algorithm,
                      nullptr, 0, stream_) != HIPBLAS_STATUS_SUCCESS) {
    // Fallback: query exact heuristic for this (m, n, k) and update cached plan.
    static int fb_cnt = 0;
    if (++fb_cnt <= 8) {
      std::fprintf(stderr, "[BLASLT_FB] fallback #%d for (%d,%d,%d)\n", fb_cnt, m, n, k);
    }
    hipblasLtMatmulPreference_t pref = nullptr;
    constexpr std::size_t ws = 0;
    std::array<hipblasLtMatmulHeuristicResult_t, 16> cands{};
    int count = 0;
    if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
      (void)hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
      (void)hipblasLtMatmulAlgoGetHeuristic(
          handle_, f16_op_, lw, p->input, p->output, p->output, pref,
          cands.size(), cands.data(), &count);
      (void)hipblasLtMatmulPreferenceDestroy(pref);
    }
    bool recovered = false;
    for (int i = 0; i < count; ++i) {
      if (cands[i].state != HIPBLAS_STATUS_SUCCESS ||
          cands[i].workspaceSize != 0)
        continue;
      if (hipblasLtMatmul(handle_, f16_op_, &one, weights, lw, input, p->input,
                          &zero, out, p->output, out, p->output, &cands[i].algo,
                          nullptr, 0, stream_) == HIPBLAS_STATUS_SUCCESS) {
        p->algorithm = cands[i].algo;
        recovered = true;
        break;
      }
    }
    if (!recovered) {
      AssignError(error, "hipBLASLt F16 GEMM failed");
      return false;
    }
  }
  return true;
}

bool BlasLt::GemmF16Pair(const __half* w1, const __half* w2,
                         const __half* input, __half* out1, __half* out2,
                         int m1, int m2, int n, int k, std::string* error) {
  if (panels_.index && n > 4096 && k == 2048) {
    auto r = pp::ProjectWidePair(panels_, w1, w2, input, out1, out2, m1, m2, n,
                                 k, stream_);
    if (r == pp::Outcome::Complete)
      return true;
    if (r == pp::Outcome::Error) {
      AssignError(error, "wide panel pair projection dispatch failure");
      return false;
    }
  }
  return GemmF16(w1, input, out1, m1, n, k, error) &&
         GemmF16(w2, input, out2, m2, n, k, error);
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
