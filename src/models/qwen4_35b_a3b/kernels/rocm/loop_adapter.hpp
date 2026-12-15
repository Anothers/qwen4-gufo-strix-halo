#ifndef GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LOOP_ADAPTER_HPP_
#define GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LOOP_ADAPTER_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4_35b_a3b::rocm {

struct PromptSplitKvForkArgs {
  const __half* src_k[4];
  const __half* src_v[4];
  const float* src_ik[4];
  const __half* src_bk[4];
  __half* dst1_k[4];
  __half* dst1_v[4];
  float* dst1_ik[4];
  __half* dst1_bk[4];
  __half* dst2_k[4];
  __half* dst2_v[4];
  float* dst2_ik[4];
  __half* dst2_bk[4];
  std::uint32_t start_pos;
  std::uint32_t n_tokens;
  std::uint32_t kv_dim;
  std::uint32_t idx_dim;
  std::uint32_t idx_cap;
  std::uint32_t first_block;
  std::uint32_t n_blocks;
};

struct EchoLockKvCopyArgs {
  const __half* src_k[4];
  const __half* src_v[4];
  const float* src_ik[4];
  const __half* src_bk[4];
  __half* dst_k[4];
  __half* dst_v[4];
  float* dst_ik[4];
  __half* dst_bk[4];
  const std::uint32_t* d_pos;
  std::uint32_t kv_dim;
  std::uint32_t idx_dim;
  std::uint32_t idx_cap;
  std::uint32_t compress_ratio;
};

struct EchoLockGdnCopyArgs {
  const float* src_state[12];
  float* dst_state[12];
  const float* src_ring[12];
  float* dst_ring[12];
  const float* src_conv[12];
  float* dst_conv[12];
  const RollbackRows* d_conv_table;  // session.rollback_table_ + num_layers
  const GdnChainWords* d_chain;      // &session.control_->gdn_chain
  std::uint32_t state_floats;
  std::uint32_t ring_row_floats;
  std::uint32_t conv_floats;
  std::uint32_t n_rows;
  std::uint32_t speculative;
};

struct LoopAdapter {
  static constexpr std::uint32_t kHcCount = 4;
  static constexpr std::uint32_t kHidden = 2048;
  static constexpr std::uint32_t kHcDim = kHcCount * kHidden;  // 8192
  static constexpr std::uint32_t kRank = 128;
  static constexpr std::uint32_t kNumMixers = 4;
  static constexpr std::uint32_t kCoreStart = 12;
  static constexpr std::uint32_t kCoreEnd = 28;
  static constexpr std::uint32_t kCoreLen = kCoreEnd - kCoreStart;  // 16
  static constexpr std::size_t kMidFloatsPerRow = 528;

  std::uint32_t num_passes{3};  // 2 or 3
  float eps{1e-6f};
  float loop_cd_omega{0.0f};
  float loop_cd_outlier_thresh{0.0f};

  // K8.2 EchoLock adaptive early-exit config & zero-copy UMA telemetry:
  // mode 0 = off (fixed T)
  // mode 1 = Pure AR Pass-2 layer skip + lossless DFlash2 innovation width gate
  // mode 2 = also skip all 16 Pass-2 256-expert MoE FFNs on converged speculative steps
  int echolock_mode{0};
  float echolock_tau_sr{0.130f};
  float echolock_tau_cos{0.986f};
  int echolock_burst_lock{1};
  // K9.6 Prompt-Split: run T_prompt=1 (40L) with Pass 0 -> Pass 1 & Pass 2
  // State-Fork during prefill chunks of size >= prompt_split_min_tokens,
  // while decode stays full 72L T=3.
  int prompt_split_mode{0};
  std::uint32_t prompt_split_min_tokens{0};
  float* h_echolock_stats{nullptr};  // pinned [4]: sr_clean, exit_cos, reserved
  float* d_echolock_stats{nullptr};

  std::string sha256_hex;

  void* dev_buffer{nullptr};
  std::size_t dev_bytes{0};

  // Device pointers inside dev_buffer:
  const float* norm_s_w{nullptr};                 // [8192]
  const float* norm_a_w{nullptr};                 // [8192]
  const float* mixer_norm_w{nullptr};             // [4][8192]
  const float* entry_gs_tanh{nullptr};            // [3][8192]
  const float* entry_gm_tanh{nullptr};            // [3][8192]
  const float* mixer_one_plus_dk_tanh{nullptr};   // [3][4][8192]
  const float* mixer_gamma_tanh{nullptr};         // [3][4][8192]
  const std::uint16_t* entry_a{nullptr};          // [128][16384] BF16
  const std::uint16_t* entry_b{nullptr};          // [4][128][2048] BF16
  const std::uint16_t* mix_a{nullptr};            // [4][128][8192] BF16
  const std::uint16_t* mix_b{nullptr};            // [4][4][128][2048] BF16

  LoopAdapter() = default;
  ~LoopAdapter();
  LoopAdapter(const LoopAdapter&) = delete;
  LoopAdapter& operator=(const LoopAdapter&) = delete;

  [[nodiscard]] static std::unique_ptr<LoopAdapter> Load(
      const std::string& path, std::uint32_t num_passes, float loop_cd_omega,
      float loop_cd_outlier_thresh, int echolock_mode, float echolock_tau_sr,
      float echolock_tau_cos, int echolock_burst_lock, std::string* error_msg);

  [[nodiscard]] std::uint32_t CodaStart() const noexcept {
    return kCoreStart + kCoreLen * num_passes;
  }

  [[nodiscard]] int GateSlot(std::uint32_t pass_idx,
                             bool halt_t2 = false) const noexcept {
    // slot 0: T=3 pass 1 (p=0, rem=1)
    // slot 1: T=3 pass 2 (p=1, rem=0)
    // slot 2: T=2 pass 1 (p=0, rem=0) -- also used when EchoLock halts at T=2!
    if (num_passes == 2 || halt_t2) {
      return 2;
    }
    return pass_idx <= 1 ? 0 : 1;
  }

  /// True when layer `il` must settle `res` (next_norm == nullptr) so the
  /// loop hook before `il + 1` sees a clean non-deferred 4-stream residual.
  [[nodiscard]] bool SettlesAfter(std::uint32_t il) const noexcept {
    if (il == kCoreStart - 1 || il == kCoreEnd - 1) {
      return true;
    }
    for (std::uint32_t p = 1; p < num_passes; ++p) {
      const std::uint32_t base = kCoreStart + kCoreLen * p;
      if (il == base + 2 || il == base + 6 || il == base + 10 ||
          il == base + 14 || il == base + 15) {
        return true;
      }
    }
    return false;
  }
};

void LaunchLoopWorkspaceEntry(const LoopAdapter& ad, int gate_slot,
                              const float* anchor, const float* s_prev,
                              float* out_res, std::uint16_t* temp_bf16,
                              float* temp_mid, std::uint32_t rows,
                              hipStream_t stream);

void LaunchLoopPreprojectMixers(const LoopAdapter& ad, const float* s_prev,
                                std::uint16_t* temp_bf16, float* out_mid4,
                                std::uint32_t rows, hipStream_t stream);

void LaunchLoopApplyMixer(const LoopAdapter& ad, int gate_slot, int mixer_idx,
                          const float* mid_slice, float* inout_res,
                          std::uint32_t rows, hipStream_t stream);

void LaunchLoopCdHidden(const float* s_ref, float* inout_res, float omega,
                        float outlier_thresh, float eps, std::uint32_t rows,
                        hipStream_t stream);

void LaunchLoopEchoLockMetric(const float* s_prev, const float* s_cur,
                              float* d_out_stats, float eps,
                              std::uint32_t rows, hipStream_t stream);

void LaunchLoopEchoLockKvForward(const EchoLockKvCopyArgs& args,
                                 std::uint32_t rows, hipStream_t stream);

void LaunchLoopPromptSplitKvFork(const PromptSplitKvForkArgs& args,
                                 hipStream_t stream);

struct TreeCompactArgs {
  __half* qsa_k[24];
  __half* qsa_v[24];
  float* qsa_ik[24];
  float* gdn_ring[56];
  float* gdn_conv_dst[56];
  const float* gdn_conv_src[56];
  float* ple_dst;
  const float* ple_src[16];
  std::uint16_t* dflash_buf;
  float* vlog_buf;
  std::uint32_t win_rows[8];
  std::uint32_t num_qsa;
  std::uint32_t num_gdn;
  std::uint32_t keep;
  std::uint32_t base_pos;
  std::uint32_t kv_dim;
  std::uint32_t idx_dim;
  std::uint32_t idx_cap;
  std::uint32_t pass_chain_slot;
  std::uint32_t ring_row_floats;
  std::uint32_t conv_floats;
  std::uint32_t ple_hist;
  std::uint32_t hc_dim;
  std::uint32_t dflash_row_u16;
  std::uint32_t vocab_size;
};

void LaunchLoopEchoLockGdnForward(const EchoLockGdnCopyArgs& args,
                                  hipStream_t stream);

void LaunchLoopCopyBytes(void* dst, const void* src, std::size_t bytes,
                         hipStream_t stream);

void LaunchCompactTreeState(const TreeCompactArgs* d_args, std::uint32_t total_blocks, hipStream_t stream);

}  // namespace gufo::models::qwen4_35b_a3b::rocm

#endif  // GUFO_MODELS_QWEN4_35B_A3B_KERNELS_ROCM_LOOP_ADAPTER_HPP_
