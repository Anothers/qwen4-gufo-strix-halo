#include "src/models/qwen4_35b_a3b/kernels/rocm/executor.hpp"
#include <chrono>
#include <cstdio>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
namespace {
inline bool WinSpinEnabled() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("GUFO_WIN_SPIN");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}
inline void ApplyWinSpinOnce() noexcept {
  static const bool done = [] {
    if (!WinSpinEnabled()) return false;
#if defined(_WIN32)
    if (HMODULE mm = ::LoadLibraryA("winmm.dll")) {
      using Fn = unsigned int (__stdcall *)(unsigned int);
      if (auto fn = reinterpret_cast<Fn>(::GetProcAddress(mm, "timeBeginPeriod"))) {
        fn(1);
      }
    }
#endif
    hipError_t st = hipSetDeviceFlags(hipDeviceScheduleSpin);
    std::fprintf(stderr, "[WIN_SPIN] timeBeginPeriod(1) + hipSetDeviceFlags(Spin) rc=%d\n", static_cast<int>(st));
    return true;
  }();
  (void)done;
}
inline bool PhaseProfileEnabled() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("GUFO_PHASE_PROFILE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}
struct FwdProfileStats {
  std::uint64_t calls{0};
  std::uint64_t graph_hits{0};
  std::uint64_t total_n{0};
  double prefix_us{0}, ple_us{0}, body_us{0}, copy_us{0}, rb_us{0};
  std::uint64_t rb_calls{0};
  void DumpIfReady() {
    if (calls > 0 && calls % 100 == 0) {
      std::fprintf(stderr,
          "[PHASE_EXEC] calls=%llu avg_n=%.2f graph_hit=%.1f%% | prefix=%.2fms wait_ple=%.2fms body=%.2fms logits_copy=%.2fms | fwd_sum=%.2fms | rb=%.2fms (n=%llu)\n",
          (unsigned long long)calls, (double)total_n / calls,
          100.0 * graph_hits / calls,
          prefix_us / calls / 1000.0, ple_us / calls / 1000.0,
          body_us / calls / 1000.0, copy_us / calls / 1000.0,
          (prefix_us + ple_us + body_us + copy_us) / calls / 1000.0,
          rb_calls ? (rb_us / rb_calls / 1000.0) : 0.0,
          (unsigned long long)rb_calls);
      std::fflush(stderr);
    }
  }
};
inline FwdProfileStats& GetFwdProf() { static FwdProfileStats s; return s; }
inline bool OpProfEnabled() {
  static const bool on = [] {
    const char* e = std::getenv("GUFO_OP_PROFILE");
    return e != nullptr && std::string_view(e) != "0";
  }();
  return on;
}
struct OpProfStats {
  enum Bucket { kPle = 0, kHcAttn, kGdn, kQsa, kHcFfn, kMoe, kCombine, kHcHead, kLmHead, kVerify, kCount };
  double ms[kCount]{};
  std::uint64_t calls = 0;
  std::uint64_t total_n = 0;
  std::uint64_t total_logits = 0;
  hipEvent_t ev[2]{nullptr, nullptr};
  void Init() {
    if (!ev[0]) { (void)hipEventCreate(&ev[0]); (void)hipEventCreate(&ev[1]); }
  }
  void MarkStart(hipStream_t s) { Init(); (void)hipEventRecord(ev[0], s); }
  void MarkEnd(Bucket b, hipStream_t s) {
    (void)hipEventRecord(ev[1], s);
    (void)hipEventSynchronize(ev[1]);
    float dt = 0.0f;
    (void)hipEventElapsedTime(&dt, ev[0], ev[1]);
    ms[b] += dt;
  }
  double last_ms[kCount]{};
  void Dump(std::uint32_t n, std::uint32_t n_logits) {
    if (n >= 256) {
      double dt[kCount]{}, tot = 0;
      for (int i = 0; i < kCount; ++i) { dt[i] = ms[i] - last_ms[i]; tot += dt[i]; }
      std::fprintf(stderr,
          "[PP_OP_PROF] n=%u n_logits=%u | ple=%.1f hc_attn=%.1f gdn=%.1f qsa=%.1f hc_ffn=%.1f moe=%.1f comb=%.1f hc_head=%.1f lm_head=%.1f verify=%.1f | sum=%.1fms (%.0f tok/s)\n",
          n, n_logits, dt[kPle], dt[kHcAttn], dt[kGdn], dt[kQsa], dt[kHcFfn],
          dt[kMoe], dt[kCombine], dt[kHcHead], dt[kLmHead], dt[kVerify], tot, tot > 0 ? n / (tot / 1000.0) : 0.0);
      std::fflush(stderr);
    }
    for (int i = 0; i < kCount; ++i) last_ms[i] = ms[i];
    calls++; total_n += n; total_logits += n_logits;
    if (calls == 20 || calls == 60 || calls % 100 == 0) {
      double tot = 0;
      for (int i = 0; i < kCount; ++i) tot += ms[i];
      std::fprintf(stderr,
          "[OP_PROF] calls=%llu avg_n=%.2f avg_logits=%.2f | ple=%.2f hc_attn=%.2f gdn=%.2f qsa=%.2f hc_ffn=%.2f moe=%.2f hc_head=%.2f lm_head=%.2f verify=%.2f | sum=%.2fms\n",
          (unsigned long long)calls, (double)total_n / calls, (double)total_logits / calls,
          ms[kPle]/calls, ms[kHcAttn]/calls, ms[kGdn]/calls, ms[kQsa]/calls,
          ms[kHcFfn]/calls, ms[kMoe]/calls, ms[kHcHead]/calls, ms[kLmHead]/calls,
          ms[kVerify]/calls, tot/calls);
      std::fflush(stderr);
    }
  }
};
inline OpProfStats& GetOpProf() { static OpProfStats s; return s; }
}  // namespace

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/snapshot_transfer.hpp>
#include <gufo/ext/experimental/state_memory.hpp>
#include <gufo/ext/families/qwen/draft_vocab/draft_vocab.hpp>
#include <gufo/ext/platform/pages.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <vector>

#include "q4n_mmq.h"
#include "src/models/qwen4_35b_a3b/kernels/rocm/dflash2.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"

extern "C" int q4_shared_native_pair(const void* gate, const void* up,
                                      const void* q, float* gate_out,
                                      float* up_out, int tokens, hipStream_t st);

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

using core::GgmlType;

// Rows past the frontier that must be backed now: tile-rounded attention
// reads and the next steps' writes.
constexpr std::size_t kKvTileRows = 2048;
// Rows the pool thread maps further ahead, off the scheduler thread: a
// prefill pass and more, so a writer normally finds its pages mapped.
constexpr std::size_t kKvAheadRows = 8192;

void AssignError(std::string* error_msg, const std::string& message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

bool Check(hipError_t err, const char* what, std::string* error_msg) {
  if (err == hipSuccess) {
    return true;
  }
  if (error_msg != nullptr)
    AssignError(error_msg, std::string(what) + ": " + hipGetErrorString(err));
  return false;
}

/// Allocates `count` elements of T and records the allocation.
template<typename T>
T* Alloc(std::vector<void*>& allocations, std::size_t count,
         std::string* error_msg, std::size_t* allocated_bytes = nullptr) {
  void* p = nullptr;
  const std::size_t bytes = std::max<std::size_t>(1, count) * sizeof(T);
  if (hip::AllocateDevice(&p, bytes) != hipSuccess) {
    AssignError(error_msg,
                "allocation of " + std::to_string(bytes) + " bytes failed");
    allocations.push_back(nullptr);
    return nullptr;
  }
  (void)hipMemset(p, 0, bytes);
  allocations.push_back(p);
  if (allocated_bytes)
    *allocated_bytes += bytes;
  return static_cast<T*>(p);
}

WeightType SmallType(GgmlType type) {
  if (type == GgmlType::kIQ4_NL)
    return WeightType::kIQ4_NL;
  switch (type) {
    case GgmlType::kBF16:
      return WeightType::kBF16;
    case GgmlType::kF16:
      return WeightType::kF16;
    case GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next matrix format");
  }
}

// The tier's tiled kernels compute whole column tiles; below this width the
// matrix-vector kernels read each weight once per row and win outright.
constexpr std::uint32_t kVecBatch = 8;
constexpr std::uint32_t kFusedMixerRows = 12;
/// Rows of one draft head projection: a batch drafts at most eight sessions.
constexpr std::uint32_t kDraftHeadRows = 8;
// Keep prompt arithmetic independent of chunk width. A scoped, per-thread
// policy also lets the output head retain its existing logits-row arithmetic.
thread_local bool prefill_phase = false;
struct PrefillPhase {
  bool previous;
  explicit PrefillPhase(bool enabled) : previous(prefill_phase) {
    prefill_phase = enabled;
  }
  ~PrefillPhase() { prefill_phase = previous; }
};
bool MatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > kVecBatch;
}
bool ExpertMatrixRows(std::uint32_t rows) {
  return prefill_phase || rows > 4 * kVecBatch;
}
/// Prefill passes wider than a vector batch take the fused projections and
/// the paired routed expert tiles: they win from 9 rows up to the full chunk.
/// Decode and verification batches keep their single-token arithmetic.
bool WidePrefill(std::uint32_t rows) {
  return prefill_phase && rows > kVecBatch;
}

/// Whether mmq's Q8_1 rows of width k carry no padding, so a producer's
/// contiguous element order is the layout.
bool UnpaddedQ8(std::uint32_t k) {
  return k % 32 == 0 &&
         q4n_mmq_q8_1_bytes(1, static_cast<int>(k)) == k / 32 * 36;
}

/// Key-tile splits per row of a narrow attention batch (decode at depth).
constexpr std::uint32_t kAttnSplits = 8;
/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation
/// rows, weights dequantized as they are staged, no per-block scaling) when
/// its 256-row tiles fill the device and the K sweep is short enough that
/// the F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
constexpr std::uint32_t kDenseF16MinRows = 2048;
constexpr std::uint32_t kDenseF16MaxCols = 2560;

/// Token rows per routed F16 expert GEMM tile: the narrow tile for batches
/// whose buckets pad to one or two 16-row tiles, the wide one when the
/// mean bucket fills most of it (the weight dequantization is per tile).
constexpr std::uint32_t kRoutedTileRowsNarrow = 16;
constexpr std::uint32_t kRoutedTileRowsWide = 48;

std::uint32_t RoutedTileRows(std::size_t slots, const Config& c) {
  return slots >= static_cast<std::size_t>(16) * c.num_experts
             ? kRoutedTileRowsWide
             : kRoutedTileRowsNarrow;
}

/// Upper bound on launched routed tiles: every 16-padded bucket contributes
/// at most one partial tile beyond its rows.
std::size_t RoutedTileCapacity(std::size_t slots, const Config& c) {
  return (slots + static_cast<std::size_t>(c.num_experts) * 15) /
             kRoutedTileRowsNarrow +
         c.num_experts + 1;
}

/// Address space reserved per row of the widest pass for its scratch set
/// (about 0.35 MiB per row today, plus 2 MiB alignment per buffer).
constexpr std::size_t kArenaRowBytesBound = std::size_t{1} << 20;

// Decode weight prefetch (Executor::Prefetch), ROCm 10.1, Flash-Next UD-Q4:
// 12 MiB of each attention output projection (16.5 MiB) during the
// recurrence or attention, with the FFN mixer's down projection (3.5 MiB),
// and the next attention mixer's down projection after the MoE (tg128
// 30.5 -> 31.2 tok/s). 24 or 60 blocks, the input projections, and the
// mixers' up projections with the router measured no better.
constexpr std::size_t kPrefetchOutputBytes = std::size_t{12} << 20;
constexpr std::size_t kPrefetchMixerBytes = std::size_t{4} << 20;
constexpr std::uint32_t kPrefetchBlocks = 16;
/// Head of the next projection that a fused decode mixer's idle blocks load
/// into the cache once its down tiles are done (HcFusedMix::next).
/// 512 KiB and 2 MiB measured the same, 3 MiB slower.
constexpr std::size_t kMixNextBytes = std::size_t{1} << 20;
/// Draft head rows whose sketch logit lies within this margin of the
/// largest get their exact logit (DraftLogits). Over 3,500 real greedy
/// drafts (code, prose, Italian, JSON, reasoning, depth 4,096) the exact
/// argmax lay at most 5.9 below the largest sketch logit; a row outside the
/// margin only changes a draft, never verified text.
constexpr float kDraftSketchMargin = 10.0F;
constexpr float kDraftSketchSampledMargin = 12.0F;
/// Most routed slots HcMixQ8Fused sums as the MoE epilogue (kFusedMoeSlots).
constexpr std::uint32_t kFusedMoeEpilogueSlots = 16;
std::size_t WeightBytes(const DeviceTensor& w);

/// Memory a wide pass needs beyond its scratch set: its own K/V, indexer
/// and checkpoint pages.
constexpr std::size_t kWidePassSpare = std::size_t{1} << 30;

std::uint32_t IndexerCapacity(const Config& c, std::uint32_t batch,
                              std::uint32_t context) {
  return static_cast<std::uint32_t>(std::bit_ceil(std::min<std::uint64_t>(
      context, std::uint64_t{c.indexer_top_k} + batch)));
}

void PopulateSnapshotPrefix(std::uint8_t* data, std::uint64_t bytes,
                            std::uint64_t worker_limit = 4) {
  platform::PopulateWritablePages(data, static_cast<std::size_t>(bytes),
                                  static_cast<std::size_t>(worker_limit));
}

}  // namespace

namespace {
constexpr std::uint64_t kSnapshotReuseBytes = 8ULL << 20;
// Device memory kept free beyond the executor's own lazy scratch, for the
// runtime and driver. Snapshot storage never grows into it.
constexpr std::uint64_t kSnapshotDeviceSlackBytes = 512ULL << 20;

/// Snapshot storage would leave too little device memory. Callers keep the
/// checkpoint in its host payload instead; the request continues.
class SnapshotDeviceExhausted : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
}  // namespace
// Legacy hipFree synchronizes unrelated inference streams. Pool allocations
// have stream-ordered release, so evicting a checkpoint cannot stall a peer.
// Every transfer finishes before dropping its last storage reference.
class SnapshotAllocator
    : public std::enable_shared_from_this<SnapshotAllocator> {
public:
  // Every capture freezes the same mutable state size. Keep this many released
  // blocks of it committed for the next captures: ROCm commits pool pages on
  // each allocation (about 25 GB/s here), and an allocation also stalls other
  // HIP calls, so a background refill would land in a peer's decode instead.
  static constexpr std::size_t kSpareBlocks = 2;

  /// `reserve` is the device memory every commit leaves free.
  explicit SnapshotAllocator(std::uint64_t reserve) : reserve_(reserve) {
    hipMemPoolProps properties{};
    properties.allocType = hipMemAllocationTypePinned;
    properties.handleTypes = hipMemHandleTypeNone;
    properties.location.type = hipMemLocationTypeDevice;
    CheckStatus(hipGetDevice(&properties.location.id), "snapshot pool device");
    CheckStatus(hipMemPoolCreate(&pool_, &properties), "snapshot pool");
    const auto created =
        hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
    if (created != hipSuccess) {
      (void)hipMemPoolDestroy(pool_);
      CheckStatus(created, "snapshot allocator stream");
    }
  }
  ~SnapshotAllocator() {
    for (void* spare : spares_)
      (void)hipFree(spare);
    (void)hipStreamSynchronize(stream_);
    (void)hipStreamDestroy(stream_);
    for (hipStream_t stream : free_streams_)
      (void)hipStreamDestroy(stream);
    (void)hipMemPoolDestroy(pool_);
  }
  std::shared_ptr<void> Allocate(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes), bytes);
  }
  /// Allocates storage the reserve already counts (the checkpoint arena): it
  /// needs the reserve free only beyond its own bytes.
  std::shared_ptr<void> AllocateReserved(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    return Own(Commit(bytes, bytes), bytes);
  }
  /// Allocates the recurring mutable-state size, from a released block when
  /// one is kept.
  std::shared_ptr<void> AllocateSpare(std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (spare_bytes_ != bytes) {
      for (void* spare : spares_)
        (void)hipFree(spare);
      spares_.clear();
      spare_bytes_ = bytes;
    }
    if (spares_.empty())
      return Own(Commit(bytes), bytes);
    void* data = spares_.back();
    spares_.pop_back();
    return Own(data, bytes);
  }
  /// Bytes the spare blocks may hold, for scratch accounting.
  [[nodiscard]] static std::uint64_t SpareBytes(std::uint64_t block) {
    return kSpareBlocks * block;
  }
  /// Whether committing `bytes` keeps the reserve free. The snapshot budget
  /// counts host payloads, but on an APU the device limit can be lower than
  /// host RAM. ROCm 7.2's VM pool corrupts its heap when a page commit
  /// fails, so storage is never requested beyond the device headroom.
  [[nodiscard]] bool Fits(std::uint64_t bytes,
                          std::uint64_t reserved = 0) const {
    std::size_t free = 0;
    std::size_t total = 0;
    if (mem::MemGetInfo(&free, &total) != hipSuccess)
      return false;
    return free >= bytes && free - bytes + reserved >= reserve_;
  }
  /// A transfer on a stream of its own, reused across transfers: creating a
  /// stream can stall for milliseconds, and a shared stream would make a
  /// capture wait for a peer's bulk materialization.
  [[nodiscard]] std::unique_ptr<gufo::hip::SnapshotTransfer> Transfer() {
    hipStream_t stream = nullptr;
    {
      std::lock_guard lock(streams_mutex_);
      if (!free_streams_.empty()) {
        stream = free_streams_.back();
        free_streams_.pop_back();
      }
    }
    if (stream == nullptr)
      CheckStatus(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
                  "snapshot transfer stream");
    return std::make_unique<gufo::hip::SnapshotTransfer>(
        stream, [owner = shared_from_this()](hipStream_t done) {
          std::lock_guard lock(owner->streams_mutex_);
          owner->free_streams_.push_back(done);
        });
  }

private:
  static void CheckStatus(hipError_t error, const char* operation) {
    if (error != hipSuccess)
      throw std::runtime_error(std::string(operation) + ": " +
                               hipGetErrorString(error));
  }
  void* Commit(std::uint64_t bytes, std::uint64_t reserved = 0) {
    if (!Fits(bytes, reserved))
      throw SnapshotDeviceExhausted("snapshot storage exceeds device headroom");
    void* data = nullptr;
    CheckStatus(hipMallocFromPoolAsync(&data, bytes, pool_, stream_),
                "snapshot allocate");
    const auto ready = hipStreamSynchronize(stream_);
    if (ready != hipSuccess) {
      (void)hipFree(data);
      (void)hipStreamSynchronize(stream_);
      CheckStatus(ready, "snapshot allocation ready");
    }
    return data;
  }
  std::shared_ptr<void> Own(void* data, std::uint64_t bytes) {
    return {data, [owner = shared_from_this(), bytes](void* pointer) {
              owner->Release(pointer, bytes);
            }};
  }
  void Release(void* pointer, std::uint64_t bytes) {
    std::lock_guard lock(mutex_);
    if (bytes == spare_bytes_ && spares_.size() < kSpareBlocks) {
      spares_.push_back(pointer);
      return;
    }
    // In ROCm, hipFree recognizes pool allocations and bypasses SyncAllStreams.
    // Unlike hipFreeAsync, it also permits a peer blocking-stream capture.
    (void)hipFree(pointer);
    // Keep physical memory bounded by retained checkpoints and the spares,
    // including when their source session has already been destroyed.
    (void)hipStreamSynchronize(stream_);
  }
  std::uint64_t reserve_;
  std::mutex mutex_;
  std::vector<void*> spares_;
  std::uint64_t spare_bytes_{0};
  hipStream_t stream_{nullptr};
  std::mutex streams_mutex_;
  std::vector<hipStream_t> free_streams_;
  hipMemPool_t pool_{nullptr};
};

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

// Provenance describes rows actually copied by a restore, rather than token
// equality: different prefill shapes can produce different KV for the same
// tokens. A branch shares its parent's rows only below its restored frontier.
// These nodes retain metadata alone, never snapshot payloads or device storage.
struct SnapshotLineage {
  using Rows = std::array<std::uint32_t, 4>;
  std::shared_ptr<const SnapshotLineage> parent;
  Rows prefix{};
  std::size_t depth = 0;
  explicit SnapshotLineage(
      std::shared_ptr<const SnapshotLineage> source = nullptr, Rows rows = {})
      : parent(std::move(source)),
        prefix(rows),
        depth(parent ? parent->depth + 1 : 0) {}

  static Rows Common(std::shared_ptr<const SnapshotLineage> left,
                     std::shared_ptr<const SnapshotLineage> right,
                     Rows bounds) {
    const auto ascend = [&](auto& node) {
      for (std::size_t i = 0; i < bounds.size(); ++i)
        bounds[i] = std::min(bounds[i], node->prefix[i]);
      node = node->parent;
    };
    if (!left || !right)
      return {};
    while (left->depth > right->depth)
      ascend(left);
    while (right->depth > left->depth)
      ascend(right);
    while (left != right) {
      if (!left->parent || !right->parent)
        return {};
      ascend(left);
      ascend(right);
    }
    return bounds;
  }
};

struct SnapshotBlock {
  SnapshotBlock(const std::shared_ptr<SnapshotAllocator>& allocator,
                std::uint64_t bytes)
      : storage(allocator->Allocate(bytes)), capacity(bytes) {}
  std::shared_ptr<void> storage;
  std::uint64_t capacity;
  std::atomic<std::uint32_t> chunks{0};
  std::uint64_t used = 0;
};
struct SnapshotChunk {
  std::shared_ptr<SnapshotBlock> block;
  std::uint8_t* device;
  ~SnapshotChunk() { --block->chunks; }
};
struct SnapshotRegistry {
  explicit SnapshotRegistry(std::shared_ptr<SnapshotAllocator> allocator)
      : allocator(std::move(allocator)) {}
  std::shared_ptr<SnapshotAllocator> allocator;
  std::mutex mutex;
  std::vector<std::weak_ptr<SnapshotState>> pending;
  std::vector<std::weak_ptr<SnapshotBlock>> reserve;
  std::exception_ptr failure;
  void Preserve(std::uint32_t position, std::uint32_t mtp_position,
                std::uint32_t blocks, std::uint32_t mtp_blocks);
};

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  (void)hipFree(rollback_table_);
  (void)hipFree(ring_allocation_);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  state_.reset();
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats +=
          std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels() +
          std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (dflash2())  // the drafter's window (PrefillCheckpoint::dflash_window)
    floats += std::size_t{kDflashPrefillRows} * c.hidden_size / 2;
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  if (!MaterializeGdn(source, error_msg))
    return nullptr;
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ =
      c.compress_ratio > 0 ? view.position_ / c.compress_ratio : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = c.compress_ratio > 0
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto recurrent =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_) {
    view.mtp_.target_hidden = storage;
    storage += std::size_t{options_.max_speculative} * c.HcDim();
  }
  if (dflash2())
    checkpoint->dflash_window = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  // Every caller discards or overwrites the recurrent state.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = owner_->RollbackBytes(depth);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_mtp) {
  ResetTransientDecodeState(owner_ ? owner_->EchoLockBurstLock() : 1);
  if (!reuse_mtp || !mtp_enabled_)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             c.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(c.ssm_num_v_heads) *
                        c.ssm_head_dim * c.ssm_head_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

bool Executor::DrainPendingVerify(std::string* error_msg) const {
  if (!verify_stream_pending_) return true;
  verify_stream_pending_ = false;
  return Check(hipStreamSynchronize(stream_), "pending verify drain", error_msg);
}

Executor::~Executor() {
  if (verify_stream_pending_) {
    verify_stream_pending_ = false;
    (void)hipStreamSynchronize(stream_);
  }
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(attn_batch_table_);
  (void)hipFree(attn_batch_partials_);
  (void)hipFree(attn_batch_lists_);
  (void)hipFree(attn_batch_counts_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (int i = 0; i < 2; ++i) {
    if (moe_deq_done_[i] != nullptr) (void)hipEventDestroy(moe_deq_done_[i]);
    if (moe_gemm_done_[i] != nullptr) (void)hipEventDestroy(moe_gemm_done_[i]);
    if (moe_w_buf_[i] != nullptr) (void)hipFree(moe_w_buf_[i]);
  }
  if (dense_w_buf_ != nullptr) (void)hipFree(dense_w_buf_);
  if (dense_out_buf_ != nullptr) (void)hipFree(dense_out_buf_);
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_, step_fork_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(prefetch_stream_);
  if (step_stream_ != nullptr)
    (void)hipStreamDestroy(step_stream_);
  if (stream_ != nullptr) {
    q4n_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  ApplyWinSpinOnce();

  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->narrow_batch_ =
      options.narrow_batch == 0
          ? e->options_.max_batch
          : std::min(options.narrow_batch, e->options_.max_batch);
  if (e->narrow_batch_ < e->options_.max_batch) {
    // Wide passes run on their own scratch, mapped only while they run
    // (#952). Without demand mapping, every pass is narrow.
    e->scratch_arena_ = gufo::mem::ScratchArena::Reserve(
        std::size_t{e->options_.max_batch} * kArenaRowBytesBound, error_msg);
    if (!e->scratch_arena_)
      e->options_.max_batch = e->narrow_batch_;
  }
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1, e->options_.max_logit_rows);
  if (q4n_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->speculative() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                 "MTP argmax preparation", error_msg))
    return nullptr;
  if (e->dflash2()) {
    const std::size_t row = std::size_t{d2::kFeat} * sizeof(_Float16);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_small_),
                         kWideRows * row),
               "DFlash2 features", error_msg) ||
        !Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_wide_),
                         (kMaxPassCheckpoints + 1) * kDflashPrefillRows * row),
               "DFlash2 features", error_msg))
      return nullptr;
  }
  if (!Check(hipStreamCreate(&e->stream_), "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreate(&e->side_stream_), "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreate(&e->prefetch_stream_), "prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg) ||
      !Check(hipStreamCreate(&e->step_stream_), "step prefetch stream",
             error_msg) ||
      !Check(hipEventCreateWithFlags(&e->step_fork_, hipEventDisableTiming),
             "step prefetch event", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  // Pinned host staging serves both scratch sets: T is the widest pass.
  const std::size_t T = e->options_.max_batch;
  const std::size_t Tn = e->narrow_batch_;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (!model.panels().empty()) {
    auto* workspace = Alloc<__half>(
        e->allocations_, pp::kScratchBytes / sizeof(__half), error_msg);
    if (!workspace || !e->blaslt_->panels_.Bind(model.panels(), workspace)) {
      AssignError(error_msg, "prefill panel workspace allocation failed");
      return nullptr;
    }
  }
  if (MatrixRows(Tn)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, Tn, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
    // Pre-tune zero-workspace hipBLASLt F32-output plans for wide prefill
    // (router, ssm_alpha_beta, indexer_k, indexer_q) so requests incur zero
    // runtime tuning stall and avoid slow default heuristic algo0 / OwnF16.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.router, &layer.ssm_alpha_beta,
                                 &layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16)) {
          const hipDataType dt =
              tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F;
          for (int bn : {1024, 4096, 16384}) {
            e->blaslt_->TuneF32Shape(dt, static_cast<int>(tensor->rows), bn,
                                     static_cast<int>(tensor->cols));
          }
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        q4n_mmq_q8_1_bytes(static_cast<int>(kVecBatch),
                           static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, q4n_mmq_q8_1_bytes(static_cast<int>(kVecBatch), static_cast<int>(k)),
        error_msg);
  };
  const auto mixer_q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, q4n_mmq_q8_1_bytes(static_cast<int>(kFusedMixerRows), static_cast<int>(k)),
        error_msg);
  };
  s.xn_q8_1 = mixer_q8_1(hc_dim);
  s.lo_q8_1 = mixer_q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  e->hc_fused_state_ =
      Alloc<std::uint8_t>(a, HcMixQ8FusedStateBytes(), error_msg);
  e->gdn_fused_state_ = Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg);
  e->gdn_batch_fused_state_ =
      Alloc<std::uint8_t>(a, 8 * GdnFusedStateBytes(), error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  e->indexer_fused_state_ =
      Alloc<std::uint8_t>(a, IndexerFusedStateBytes(), error_msg);
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    e->host_rows_.resize(T * c.ple_heads);
    const char* ple_vram_env = std::getenv("GUFO_QWEN4_PLE_VRAM");
    const bool want_ple_vram =
        ple_vram_env != nullptr && std::string_view(ple_vram_env) != "0";
    bool loaded_vram = false;
    if (want_ple_vram && ngram != nullptr && !ngram->HasCustomDecoder() &&
        (ngram->Type() == core::GgmlType::kIQ4_NL ||
         ngram->Type() == core::GgmlType::kQ8_0 ||
         ngram->Type() == core::GgmlType::kBF16)) {
      const std::uint64_t total_bytes =
          ngram->Rows() * static_cast<std::uint64_t>(ngram->RowBytes());
      std::size_t free_mem = 0, total_mem = 0;
      const bool mem_ok =
          (hipMemGetInfo(&free_mem, &total_mem) == hipSuccess) &&
          (free_mem > total_bytes + (4ULL << 30));
      if (mem_ok) {
        std::uint8_t* dev_tbl = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&dev_tbl), total_bytes) == hipSuccess) {
          const auto t0 = std::chrono::steady_clock::now();
          constexpr std::size_t kChunk = 64ULL << 20;
          void* stage = nullptr;
          bool copy_ok = (hipHostMalloc(&stage, kChunk, hipHostMallocDefault) == hipSuccess);
          std::uint64_t off = 0;
          while (copy_ok && off < total_bytes) {
            const std::size_t sz =
                static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, total_bytes - off));
            if (!ngram->ReadRawRange(off, stage, sz) ||
                hipMemcpy(dev_tbl + off, stage, sz, hipMemcpyHostToDevice) != hipSuccess) {
              copy_ok = false;
              break;
            }
            off += sz;
          }
          if (stage != nullptr) (void)hipHostFree(stage);
          if (copy_ok) {
            void* rows_pin = nullptr;
            if (Check(e->host_allocations_.Allocate(
                          &rows_pin, T * c.ple_heads * sizeof(std::uint32_t),
                          hipHostMallocMapped | hipHostMallocCoherent),
                      "pinned ple rows", error_msg) &&
                Check(hipHostGetDevicePointer(
                          reinterpret_cast<void**>(&e->ple_rows_dev_), rows_pin, 0),
                      "mapped ple rows", error_msg)) {
              a.push_back(dev_tbl);
              e->ple_table_dev_ = dev_tbl;
              e->ple_table_kind_ =
                  ngram->Type() == core::GgmlType::kIQ4_NL ? 0
                  : ngram->Type() == core::GgmlType::kQ8_0 ? 1
                                                           : 2;
              e->ple_rows_host_ = static_cast<std::uint32_t*>(rows_pin);
              s.ple_emb = f32(T * c.PleEmbeddingDim());
              e->ple_vram_ = true;
              loaded_vram = true;
              ngram->ReleaseHostResources();
              const double ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - t0)
                                    .count();
              std::fprintf(stderr,
                           "[PLE_VRAM] Loaded %.2f GiB (%llu rows) into GPU VRAM in %.0f ms\n",
                           static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                           static_cast<unsigned long long>(ngram->Rows()), ms);
            } else {
              (void)hipFree(dev_tbl);
            }
          } else {
            (void)hipFree(dev_tbl);
          }
        }
      } else {
        std::fprintf(stderr,
                     "[PLE_VRAM] Skipped: need %.2f GiB + 4 GiB margin, free=%.2f GiB\n",
                     static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0),
                     static_cast<double>(free_mem) / (1024.0 * 1024.0 * 1024.0));
      }
    }
    if (!loaded_vram) {
      void* pinned = nullptr;
      if (!Check(e->host_allocations_.Allocate(
                     &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                     hipHostMallocMapped | hipHostMallocCoherent),
                 "pinned n-gram buffer", error_msg)) {
        return nullptr;
      }
      e->host_emb_ = static_cast<float*>(pinned);
      if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                         pinned, 0),
                 "mapped n-gram buffer", error_msg)) {
        return nullptr;
      }
      if (ngram)
        ngram->ReserveGather(T * c.ple_heads);
    }
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  {
    void* tc_pin = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tc_pin, sizeof(TreeCompactArgs),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned tree compact args", error_msg)) {
      return nullptr;
    }
    e->tree_compact_host_ = static_cast<TreeCompactArgs*>(tc_pin);
    if (!Check(hipHostGetDevicePointer(
                   reinterpret_cast<void**>(&e->tree_compact_dev_), tc_pin, 0),
               "mapped tree compact args", error_msg)) {
      return nullptr;
    }
  }
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!e->CarveRowScratch(s, Tn, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg);
      }))
    return nullptr;
  s.logits =
      f32(static_cast<std::size_t>(e->options_.max_logit_rows) * c.vocab_size);
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            e->host_allocations_.Allocate(&control, sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles,
                   3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->tiles_host_capacity_ = 3 * RoutedTileCapacity(slots, c);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  // Native Q4_K output and dense projections also run on the target-only
  // path. The one-expert indices are zeros, even when there is no drafter.
  {
    const auto ids = std::max<std::size_t>(kDraftHeadRows, T);
    s.draft_head_ids = Alloc<std::int32_t>(a, ids, error_msg);
    s.dense_q4k_iota = Alloc<std::int32_t>(a, T, error_msg);
    const std::size_t tiles = (T + 15) / 16 + 1;
    s.dense_q4k_tiles = Alloc<std::int32_t>(a, tiles, error_msg);
    s.dense_q4k_bounds = Alloc<std::int32_t>(a, 2, error_msg);
    if (!s.draft_head_ids || !s.dense_q4k_iota || !s.dense_q4k_tiles ||
        !s.dense_q4k_bounds)
      return nullptr;
    std::vector<std::int32_t> row(T), offsets(tiles);
    for (std::size_t j = 0; j < T; ++j)
      row[j] = static_cast<std::int32_t>(j);
    for (std::size_t j = 0; j < tiles; ++j)
      offsets[j] = static_cast<std::int32_t>(j << 16);
    if (!Check(hipMemcpy(s.dense_q4k_iota, row.data(), T * sizeof(std::int32_t),
                         hipMemcpyHostToDevice),
               "dense Q4_K row map", error_msg) ||
        !Check(hipMemcpy(s.dense_q4k_tiles, offsets.data(),
                         tiles * sizeof(std::int32_t), hipMemcpyHostToDevice),
               "dense Q4_K tile map", error_msg))
      return nullptr;
  }
  if (model.has_mtp() || e->dflash2()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(
        a, std::max<std::size_t>(kArgmaxParts, 8 * 16), error_msg);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             2 * sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    const auto rows = std::min<std::size_t>(8, e->options_.max_speculative);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto mask_words = (c.vocab_size + 31U) / 32U;
      e->verification_allowed_masks_ =
          Alloc<std::uint32_t>(a, rows * mask_words, error_msg);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ =
          Alloc<sampling::LogitCandidate>(a, candidates, error_msg);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_allowed_masks_host_,
                     rows * mask_words * sizeof(std::uint32_t)),
                 "pinned verification constraint masks", error_msg) ||
          !Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
      void* argmax_pin = nullptr;
      void* pen_pin = nullptr;
      if (Check(e->host_allocations_.Allocate(
                    &argmax_pin, 8 * sizeof(ArgmaxCandidate)),
                "pinned mtp argmax", error_msg) &&
          Check(e->host_allocations_.Allocate(
                    &pen_pin, e->verification_penalty_capacity_ *
                                  sizeof(sampling::TokenPenalty)),
                "pinned verify penalties", error_msg)) {
        e->mtp_argmax_host_ = static_cast<ArgmaxCandidate*>(argmax_pin);
        e->verify_penalties_host_ =
            static_cast<sampling::TokenPenalty*>(pen_pin);
        e->verify_penalties_host_cap_ = e->verification_penalty_capacity_;
      }
      void* ig_argmax_pin = nullptr;
      void* ig_cand_pin = nullptr;
      if (Check(e->host_allocations_.Allocate(
                    &ig_argmax_pin, 8 * sizeof(ArgmaxCandidate),
                    hipHostMallocMapped | hipHostMallocCoherent),
                "mapped ingraph argmax", error_msg) &&
          Check(hipHostGetDevicePointer(
                    reinterpret_cast<void**>(&e->ingraph_argmax_dev_),
                    ig_argmax_pin, 0),
                "mapped ingraph argmax dev", error_msg) &&
          Check(e->host_allocations_.Allocate(
                    &ig_cand_pin,
                    8 * kMtpCandidates * sizeof(sampling::LogitCandidate),
                    hipHostMallocMapped | hipHostMallocCoherent),
                "mapped ingraph candidates", error_msg) &&
          Check(hipHostGetDevicePointer(
                    reinterpret_cast<void**>(&e->ingraph_candidates_dev_),
                    ig_cand_pin, 0),
                "mapped ingraph candidates dev", error_msg)) {
        e->ingraph_argmax_host_ = static_cast<ArgmaxCandidate*>(ig_argmax_pin);
        e->ingraph_candidates_host_ =
            static_cast<sampling::LogitCandidate*>(ig_cand_pin);
      }
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  e->narrow_s_ = s;
  e->scratch_rows_ = e->narrow_batch_;
  if (e->scratch_arena_) {
    // Wide passes run on a second set of the row buffers, whose pages are
    // mapped only while such passes run; every other buffer is shared.
    e->wide_s_ = s;
    if (!e->CarveRowScratch(e->wide_s_, T, [&](std::size_t bytes) {
          return e->scratch_arena_->Take(bytes, 0, error_msg);
        }))
      return nullptr;
  }
  // Stages attach once the executor's scratch exists, before the first
  // pass (CalibrateDecodeOverlap runs MoE layers).
  {
    namespace fn = ext::qwen::qwen4;
    static fn::Stages gguf_stages;
    e->stages_ = options.stages != nullptr ? options.stages : &gguf_stages;
    // An extension's stages may read the recurrent state themselves.
    e->lazy_rollback_ = options.stages == nullptr ||
                        typeid(*options.stages) == typeid(fn::Stages);
    e->stage_impl_.executor = e.get();
    const auto& layers = model.layers();
    e->stage_layers_.reserve(layers.size());
    for (std::size_t il = 0; il < layers.size(); ++il)
      e->stage_layers_.push_back(
          fn::LayerAccess::Make(&layers[il], static_cast<std::uint32_t>(il)));
    const fn::Limits limits{
        e->options_.max_batch,
        e->narrow_batch_,
        e->options_.max_context,
        e->stage_layers_,
        ToTensor(model.output()),
        model.has_mtp() ? fn::LayerAccess::Make(&model.mtp(), fn::Layer::kMtp)
                        : fn::Layer{}};
    const std::size_t bytes = e->stages_->ScratchBytes(limits);
    if (bytes != 0) {
      if (!Check(hipMalloc(&e->stage_scratch_, bytes), "stage scratch",
                 error_msg))
        return nullptr;
      e->allocations_.push_back(e->stage_scratch_);
    }
    if (!e->stages_->Attach({e->stage_scratch_, bytes, e->stream_, limits},
                            error_msg))
      return nullptr;
    e->prompt_layer_hook_ = (e->stages_->Hooks() & fn::kPromptLayers) != 0;
    if (e->prompt_layer_hook_)
      e->prompt_layers_ = layers;
  }
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (issue #1107), the prefetch would too.
  e->decode_prefetch_ = e->decode_overlap_;
  if (e->scratch_arena_ != nullptr && e->options_.max_batch > e->narrow_batch_) {
    (void)e->AcquireWidePasses();
  }
  return e;
}

ext::qwen::qwen4::Layer Executor::LayerHandle(
    const DeviceLayer& l) const noexcept {
  namespace fn = ext::qwen::qwen4;
  const auto& layers = model_->layers();
  if (&l >= layers.data() && &l < layers.data() + layers.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - layers.data()));
  if (!prompt_layers_.empty() && &l >= prompt_layers_.data() &&
      &l < prompt_layers_.data() + prompt_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - prompt_layers_.data()));
  return fn::LayerAccess::Make(&l, fn::Layer::kMtp);
}

ext::qwen::qwen4::StageContext Executor::StageCtx(
    const DeviceLayer* l, std::uint32_t n_tokens,
    std::string* error_msg) const noexcept {
  namespace fn = ext::qwen::qwen4;
  return {
      stream_,         prefill_phase ? fn::Phase::kPrompt : fn::Phase::kDecode,
      n_tokens,        l != nullptr ? LayerHandle(*l) : fn::Layer{},
      stage_defaults_, stage_scratch_,
      error_msg};
}

bool Executor::StageLinear(const DeviceTensor& w,
                           const ext::qwen::qwen4::LinearInput& in, float* out,
                           std::uint32_t n_tokens,
                           std::string* error_msg) const {
  return stages_->Linear(StageCtx(nullptr, n_tokens, error_msg), ToTensor(w),
                         in, out);
}

bool Executor::StageGroup(std::span<const ext::qwen::qwen4::LinearJob> jobs,
                          const ext::qwen::qwen4::LinearInput& in,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return stages_->LinearGroup(StageCtx(nullptr, n_tokens, error_msg), jobs, in);
}

bool Executor::PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                           const DeviceLayer** layer,
                           std::string* error_msg) const {
  namespace fn = ext::qwen::qwen4;
  fn::LayerEdit edit = fn::LayerAccess::MakeEdit(&prompt_layers_[il], il);
  fn::StageContext ctx = StageCtx(&prompt_layers_[il], n_tokens, error_msg);
  bool use = false;
  if (!stages_->PromptLayer(ctx, edit, &use))
    return false;
  if (use)
    *layer = &prompt_layers_[il];
  return true;
}

bool Executor::CarveRowScratch(
    Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) const {
  const Config& c = config();
  const DeviceModel& model = *model_;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(count);
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  s.tokens = i32(T);
  s.x_half = bytes(T * model.max_half_cols() * sizeof(std::uint16_t));
  s.x_q8t = bytes(Q8TiledBytes(T, model.max_q8_cols()));
  s.res = f32(T * hc_dim);
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * hc_dim * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return false;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (model.loop_adapter() != nullptr) {
    s.loop_anchor = f32(T * hc_dim);
    s.loop_s_prev = f32(T * hc_dim);
    s.loop_s0 = f32(T * hc_dim);
    s.loop_mid = f32(T * LoopAdapter::kMidFloatsPerRow);
  }
  if (model.lora_adapter() != nullptr) {
    s.lora_mid = f32(T * LoraAdapter::kScratchRankCap);
    s.lora_mid_side = f32(T * LoraAdapter::kScratchRankCap);
  }
  if (c.ple_layer >= 0) {
    s.tree_ple_hist_before = f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    s.tree_ple_in = f32(kVecBatch * hc_dim);
  }
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

bool Executor::AcquireWidePasses() const {
  if (!scratch_arena_)
    return false;
  if (scratch_arena_->transient_mapped())
    return true;
  // The wide set plus room for what the pass maps itself (its K/V and
  // checkpoint pages) must fit the device heap after the state promised to
  // sessions, and leave the host its free floor. Mapping may reclaim clean
  // page cache: 55-91 ms for the 4.6 GiB set with no compaction stalls,
  // while only prefills run. The RAM cache's pages are pinned and stay.
  const std::size_t bytes = scratch_arena_->transient_bytes() + kWidePassSpare;
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (gufo::mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (free_bytes < bytes ||
      gufo::mem::HostAvailableBytes() < gufo::mem::HostFreeFloorBytes() + bytes)
    return false;
  return scratch_arena_->MapTransient(nullptr);
}

void Executor::ReleaseWidePasses() const {
  // Nothing reads the wide set once the pass that used it returned: only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work (10-15 ms measured).
  static const bool keep_wide = [] {
    const char* v = std::getenv("GUFO_KEEP_WIDE_SCRATCH");
    return v == nullptr || v[0] != '0';
  }();
  if (keep_wide || !scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return;
  scratch_arena_->ReleaseTransient();
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  const auto& layers = model_->layers();
  // Only Q8_0 shared experts overlap (see Moe).
  if (std::none_of(layers.begin(), layers.end(), [](const DeviceLayer& l) {
        return l.shexp_gate.type == GgmlType::kQ8_0 &&
               l.shexp_up.type == GgmlType::kQ8_0 &&
               l.shexp_down.type == GgmlType::kQ8_0;
      }))
    return true;
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays. The fork/join cost shows up in eager
  // passes too, so they rank the layouts the same way (Windows/TheRock 10.0:
  // eager 9.8 ms serial vs 12.7 ms overlapped, replays 8.9 vs 12.9 ms).
  // Capturing a graph this early instead left that process's decode about
  // 0.7% slower. Alternate the layouts and keep each one's fastest pass; the
  // first round grows the GEMM tier's arena and is not timed.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg))
          return false;
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg))
        return false;
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Before sparse attention starts, pooling can lag by indexer_top_k
  // rows. Afterwards only an incomplete block precedes the current batch.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  // K/V keeps a fixed address for the whole context, backed by pages as
  // positions are written (EnsureKv); the account charges them to the
  // shared state budget (#715), and its margin covers the tile EnsureKv
  // backs past the frontier. Pooled keys are regions backed whole, so
  // checkpoints share their pages like the K/V's.
  const SessionStateLayout layout = DeclareSessionState(mode, max_context);
  s->state_ = gufo::mem::SessionState::Create(layout.state, error_msg);
  if (!s->state_)
    return nullptr;
  const auto& state = *s->state_;
  s->account_ = state.account();
  s->allocated_bytes_ = state.allocated_bytes();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state = state.data<float>(ids.conv);
      l.state = state.data<float>(ids.state);
    } else {
      auto& at = s->attention_[il];
      at.k_cache = state.data<__half>(ids.k);
      at.v_cache = state.data<__half>(ids.v);
      at.index_k = state.data<float>(ids.index_k);
      at.block_k = state.data<__half>(ids.block_k);
      s->kv_regions_.push_back(state.region(ids.k));
      s->kv_regions_.push_back(state.region(ids.v));
      s->pooled_regions_.push_back(state.region(ids.block_k));
    }
  }
  if (layout.ple_history)
    s->ple_history_ = state.data<float>(*layout.ple_history);
  s->control_ = state.data<Session::Control>(layout.control);
  if (layout.mtp) {
    const auto& ids = *layout.mtp;
    s->mtp_.target_hidden = state.data<float>(layout.mtp_target_hidden);
    s->mtp_.k_cache = state.data<__half>(ids.k);
    s->mtp_.v_cache = state.data<__half>(ids.v);
    s->mtp_.index_k = state.data<float>(ids.index_k);
    s->mtp_.block_k = state.data<__half>(ids.block_k);
    s->mtp_.h = state.data<float>(layout.mtp_h);
    s->mtp_.t1_hidden = state.data<float>(layout.mtp_t1_hidden);
    s->mtp_kv_regions_.push_back(state.region(ids.k));
    s->mtp_kv_regions_.push_back(state.region(ids.v));
    s->mtp_pooled_regions_.push_back(state.region(ids.block_k));
    if (layout.mtp_draft_rows) {
      s->mtp_.draft_rows = state.data<std::uint8_t>(*layout.mtp_draft_rows);
      s->mtp_.draft_ids = state.data<std::int32_t>(layout.mtp_draft_ids);
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > speculative::kDraftVocabExtraRows ||
      ids.size() > speculative::kDraftVocabExtraRows - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->draft_source();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > speculative::kDraftVocabExtraRows) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  return first == speculative::kDraftVocabExtraRows ||
         Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (speculative::kDraftVocabExtraRows - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->draft_source();
  table.data = session.mtp_.draft_rows;
  table.rows = speculative::kDraftVocabExtraRows;
  return table;
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, bool use_sketch,
                           std::string* error_msg, float margin) const {
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (use_sketch && sketch.codes != nullptr && sketch.rows >= prefix.rows &&
      prefix.type == GgmlType::kQ4_K && prefix.format_state == nullptr) {
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg))
      return false;
    if (q4n_mmq_q4_K_sketch_vec_preq(
            sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
            logits, sketch.counters, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), margin, stream_) != 0) {
      AssignError(error_msg, "Q4_K draft head sketch failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  if (!Dense(DraftTable(session), x, logits + prefix.rows, 1, error_msg))
    return false;
  MaskDraftLogits(logits + prefix.rows, session.mtp_.draft_ids,
                  speculative::kDraftVocabExtraRows, stream_);
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (depth >= options_.max_speculative ||
      depth > std::size(session.ple_snapshots_.rows) ||
      session.spec_tokens_ != 0) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state = GdnRollbackRowFloats(row, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return UploadRollbackTable(session, error_msg);
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const auto& c = config();
  const std::size_t ring =
      kGdnChainSlots * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                            c.ssm_num_v_heads, c.ssm_head_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, layers * ring * sizeof(float)),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  // The rows' addresses for GdnPending, which captured graphs read at run
  // time: a graph recorded before these rows existed still finds them.
  const auto& c = config();
  if (session.rollback_table_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.rollback_table_,
                 2 * std::size_t{c.num_layers} * sizeof(RollbackRows)),
             "rollback table", error_msg))
    return false;
  std::vector<RollbackRows> table(2 * std::size_t{c.num_layers});
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[c.num_layers + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(hipStreamSynchronize(stream_), "rollback table", error_msg);
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t full = GdnRollbackRowFloats(
      0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next += GdnRollbackRowFloats(row, c.ssm_num_k_heads, c.ssm_num_v_heads,
                                     c.ssm_head_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::EnsureKv(Session& session, std::uint32_t trunk_end,
                        std::uint32_t mtp_end, std::string* error) const {
  const auto ensure = [&](const auto& regions, std::size_t end) {
    for (const auto& region : regions) {
      if (!region->Ensure(end + kKvTileRows, error))
        return false;
      region->MapAhead(end + kKvAheadRows);
    }
    return true;
  };
  // Pooled keys stay backed whole; a restore can leave pages to map again.
  const auto whole = [&](const auto& regions) {
    return std::ranges::all_of(regions, [&](const auto& region) {
      return region->Ensure(region->shape().rows, error);
    });
  };
  return ensure(session.kv_regions_, trunk_end) &&
         ensure(session.mtp_kv_regions_, mtp_end) &&
         whole(session.pooled_regions_) && whole(session.mtp_pooled_regions_);
}

void Executor::MapKvAhead(Session& session, std::uint32_t trunk_end,
                          std::uint32_t mtp_end) const {
  for (const auto& region : session.kv_regions_)
    region->MapAhead(trunk_end + kKvAheadRows);
  for (const auto& region : session.mtp_kv_regions_)
    region->MapAhead(mtp_end + kKvAheadRows);
}

bool Executor::UnshareKv(Session& session, bool draft, std::uint32_t first,
                         std::uint32_t end, std::uint32_t kept,
                         std::uint32_t first_block, std::uint32_t end_block,
                         std::uint32_t kept_block, std::string* error) const {
  for (const auto& region :
       draft ? session.mtp_kv_regions_ : session.kv_regions_)
    if (!region->PrepareWrite(first, end, kept, error))
      return false;
  for (const auto& region :
       draft ? session.mtp_pooled_regions_ : session.pooled_regions_)
    if (!region->PrepareWrite(first_block, end_block, kept_block, error))
      return false;
  // Replaced pages reach the device, and get their copies, only now: one
  // barrier for every buffer. Two atomic reads when nothing was replaced.
  const auto& regions = draft ? session.mtp_kv_regions_ : session.kv_regions_;
  return regions.empty() || regions.front()->SettleRemaps(error);
}

Executor::SessionStateLayout Executor::DeclareSessionState(
    core::SessionMode mode, std::uint32_t max_context) const {
  const Config& c = config();
  SessionStateLayout layout(kKvTileRows);
  auto& state = layout.state;
  const std::size_t kv_row = c.AttentionKvDim() * sizeof(__half);
  const std::size_t index_bytes =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
      c.indexer_head_dim * sizeof(float);
  // Before sparse attention starts, pooling can lag by indexer_top_k rows
  // (the raw ring, index_k). Afterwards only an incomplete block precedes
  // the current batch; completed block keys stay in block_k, one row per
  // compressed block.
  const gufo::mem::RegionShape pooled{
      .row_bytes = c.indexer_head_dim * sizeof(__half),
      .rows = std::size_t{max_context} / c.compress_ratio + 1};
  const auto attention = [&] {
    SessionStateLayout::Layer ids;
    ids.k = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.v = state.Context({.row_bytes = kv_row, .rows = max_context});
    ids.index_k = state.Fixed(index_bytes);
    ids.block_k = state.Whole(pooled);
    return ids;
  };
  layout.layers.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      ids.conv = state.Fixed(std::size_t{c.ssm_conv_kernel - 1} *
                             c.SsmConvChannels() * sizeof(float));
      ids.state = state.Fixed(std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim *
                              c.ssm_head_dim * sizeof(float));
    } else {
      ids = attention();
    }
  }
  if (c.ple_layer >= 0)
    layout.ple_history = state.Fixed(std::size_t{c.PleConvHistory()} *
                                     c.HcDim() * sizeof(float));
  layout.control = state.Fixed(sizeof(Session::Control));
  if (mode == core::SessionMode::kSpeculative && has_mtp()) {
    // Wide copy verification keeps every verified trunk hidden row for the
    // draft catch-up (target_hidden); h is the draft block's own row.
    layout.mtp_target_hidden = state.Fixed(
        std::size_t{std::max(options_.max_speculative, max_copy_rows())} *
        c.HcDim() * sizeof(float));
    layout.mtp = attention();
    layout.mtp_h = state.Fixed(std::size_t{c.HcDim()} * sizeof(float));
    layout.mtp_t1_hidden =
        state.Fixed(std::size_t{c.hidden_size} * sizeof(float));
    if (!model_->draft_output().empty()) {
      layout.mtp_draft_rows =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                          model_->output_row_bytes() +
                      4096);
      layout.mtp_draft_ids =
          state.Fixed(std::size_t{speculative::kDraftVocabExtraRows} *
                      sizeof(std::int32_t));
    }
  }
  return layout;
}

std::size_t Executor::RollbackBytes(std::uint32_t depth) const noexcept {
  if (depth == 0)
    return 0;
  const auto& c = config();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const std::size_t state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t rollback_state =
      state + (depth - 1) * GdnRollbackRowFloats(1, c.ssm_num_k_heads,
                                                 c.ssm_num_v_heads,
                                                 c.ssm_head_dim);
  return ((linear * conv + ple) * depth + linear * rollback_state) *
         sizeof(float);
}

std::size_t Executor::DemandMappedBytes(core::SessionMode mode,
                                        std::uint32_t max_context) const {
  if (!gufo::mem::DemandMapped())
    return 0;
  return DeclareSessionState(mode, max_context)
      .state.ContextBytes(gufo::mem::StateBytes::kSize);
}

std::size_t Executor::SessionBytes(core::SessionMode mode,
                                   std::uint32_t max_context,
                                   std::uint32_t rollback_depth) const {
  return DeclareSessionState(mode, max_context)
             .state.Bytes(gufo::mem::StateBytes::kSize) +
         RollbackBytes(rollback_depth);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_logit_rows) *
                                c.vocab_size * sizeof(float)
                          : 0;
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto conv = std::size_t{c.ssm_conv_kernel - 1} * c.SsmConvChannels();
  const auto state =
      std::size_t{c.ssm_num_v_heads} * c.ssm_head_dim * c.ssm_head_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

/// Column-tile width for the routed expert GEMMs: the tile at or above twice
/// the mean bucket, so most experts fit one tile with little padding.
int RoutedTileCols(std::uint32_t n_tokens, std::uint32_t n_used,
                   std::uint32_t n_experts) {
  const std::uint32_t mean =
      std::max<std::uint32_t>(1, n_tokens * n_used / std::max(n_experts, 1u));
  for (int cols = 16; cols < 80; cols += 16) {
    if (static_cast<std::uint32_t>(cols) >= 2 * mean) {
      return cols;
    }
  }
  return 80;
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (q4n_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                            static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  if (!dynamic_yarn_ || yarn_max_.original_context == 0) {
    return 1.0F;
  }
  if (end_position <= yarn_max_.original_context) {
    return 1.0F;
  }
  const std::size_t native = yarn_max_.original_context;
  const float level = static_cast<float>((end_position + native - 1) / native);
  return std::min(level, yarn_max_.factor);
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeRewrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeRewrite(true, 0, s.mtp_.position, 0,
                                         s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_, c.num_kv_heads,
                   c.head_dim, c.rotary_dim, 1, c.rope_theta, a.rope, from, to,
                   stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 c.num_kv_heads, c.head_dim, c.rotary_dim, 1, c.rope_theta,
                 mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (hipStreamSynchronize(stream_) != hipSuccess ||
      hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream) const {
  const Config& c = config();
  const auto heads = pooled ? 1U : c.num_kv_heads;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

void Executor::ApplyLora(const DeviceTensor& w, const void* x, LoraFmt x_fmt,
                         std::uint32_t x_stride, void* out, LoraFmt out_fmt,
                         std::uint32_t out_stride, std::uint32_t n_tokens,
                         void* out2, std::uint32_t out2_stride,
                         std::uint32_t split_row) const {
  if (w.lora == nullptr || w.lora->empty() || n_tokens == 0) return;
  float* mid = (stream_ == side_stream_) ? s_.lora_mid_side : s_.lora_mid;
  hipblasHandle_t blas = (!capturing_ && stream_ != side_stream_) ? blas_ : nullptr;
  ApplyLoraBinding(*w.lora, x, x_fmt, x_stride, out, out_fmt, out_stride,
                   n_tokens, mid, scratch_rows_ * LoraAdapter::kScratchRankCap,
                   stream_, out2, out2_stride, split_row, blas);
}

void Executor::ApplyLoraGatedSwiglu(const DeviceTensor& gate,
                                    const DeviceTensor& up, const float* x,
                                    float* gate_out, const float* up_out,
                                    std::uint32_t n_tokens) const {
  if (n_tokens == 0) return;
  if (gate.lora != nullptr && !gate.lora->empty() && up.lora != nullptr &&
      !up.lora->empty() && gate.rows == up.rows && gate.cols == up.cols) {
    float* mid = (stream_ == side_stream_) ? s_.lora_mid_side : s_.lora_mid;
    ApplyLoraGatedSwigluF32(*gate.lora, *up.lora, x, gate.cols, gate_out,
                            up_out, gate.rows, n_tokens, mid,
                            scratch_rows_ * LoraAdapter::kScratchRankCap,
                            stream_);
    return;
  }
  ApplyLoraF32(gate, x, gate_out, n_tokens);
  ApplyLoraF32(up, x, const_cast<float*>(up_out), n_tokens);
  Swiglu(gate_out, up_out, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
}

bool Executor::Dense(const DeviceTensor& w, const Q8Input& q, float* out,
                     std::string* error_msg) const {
  if (!MatrixRows(q.n) && w.q4k_data != nullptr && q.data != nullptr &&
      w.cols == q.k && w.cols % 256 == 0) {
    if (q4n_mmq_q4_K_dense_vec_preq(
            w.q4k_data, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q4_K shadow GEMV failed");
      return false;
    }
    ApplyLoraF32(w, q.x, out, q.n);
    return true;
  }
  if (w.type == GgmlType::kQ8_0 && q.data != nullptr) {
    if (w.cols != q.k) {
      AssignError(error_msg, "quantized input width mismatch");
      return false;
    }
    if (q4n_mmq_q8_0_dense_vec_preq(
            w.data, nullptr, q.data, out, static_cast<int>(w.rows),
            static_cast<int>(q.n), static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q8_0 GEMV failed");
      return false;
    }
    ApplyLoraF32(w, q.x, out, q.n);
    return true;
  }
  return Dense(w, q.x, out, q.n, error_msg);
}

bool Executor::GatedDense(const DeviceTensor& up, const DeviceTensor& gate,
                          const float* x, float* out, std::uint32_t n_tokens,
                          const DeviceTensor* down,
                          std::string* error_msg) const {
  // Decode and verification use the same fused projections and activation.
  // A different SwiGLU rounding can change later activation quantization.
  if (!MatrixRows(n_tokens) && up.q4k_data != nullptr &&
      gate.q4k_data != nullptr && up.rows == gate.rows &&
      up.cols == gate.cols && up.cols % 256 == 0) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    // Gate and up share the same activation and have distinct destinations.
    // Keep ApplyLoraGatedSwiglu after both projections in the original order.
    const bool paired = up.rows == 512 && up.cols == 2048 &&
                        n_tokens >= 1 && n_tokens <= 8 && xq.data != nullptr;
    const bool failed = paired
        ? q4_shared_native_pair(gate.q4k_data, up.q4k_data, xq.data, out,
                                s_.shexp_gate, n_tokens, stream_) != 0
        : (q4n_mmq_q4_K_dense_vec_preq(gate.q4k_data, xq.data, out, gate.rows,
                                       n_tokens, gate.cols, stream_) != 0 ||
           q4n_mmq_q4_K_dense_vec_preq(up.q4k_data, xq.data, s_.shexp_gate,
                                       up.rows, n_tokens, up.cols, stream_) != 0);
    if (failed) {
      AssignError(error_msg, "gated Q4_K shadow GEMV failed");
      return false;
    }
    ApplyLoraGatedSwiglu(gate, up, x, out, s_.shexp_gate, n_tokens);
    return true;
  }
  if (!MatrixRows(n_tokens) && up.lora == nullptr && gate.lora == nullptr &&
      up.type == GgmlType::kQ8_0 && gate.type == GgmlType::kQ8_0 &&
      up.rows == gate.rows && up.cols == gate.cols) {
    Q8Input xq;
    if (!Quantize(x, n_tokens, up.cols, &xq, error_msg)) {
      return false;
    }
    if (q4n_mmq_q8_0_dense_vec_preq(up.data, gate.data, xq.data, out,
                                    static_cast<int>(up.rows),
                                    static_cast<int>(n_tokens),
                                    static_cast<int>(up.cols), stream_) != 0) {
      AssignError(error_msg, "gated Q8_0 GEMV failed");
      return false;
    }
    return true;
  }
  // Swiglu is in place over its first operand.
  if (!Dense(gate, x, out, n_tokens, error_msg) ||
      !Dense(up, x, s_.shexp_gate, n_tokens, error_msg)) {
    return false;
  }
  // A wide batch writes the down projection's staged input directly (the
  // F32 rows are read by nothing else): F16 rows for the F16 route, else
  // the tiled Q8 layout; the cache lets Dense skip its activation pass.
  if (down != nullptr && down->cols == up.rows && MatrixRows(n_tokens) &&
      n_tokens <= options_.max_batch) {
    if (DenseF16Route(*down, n_tokens)) {
      // A private F16 buffer: s_.x_half keeps the narrowed token rows the
      // router left there, which the routed experts read next.
      SwigluHalf(out, s_.shexp_gate, s_.shexp_half,
                 static_cast<std::size_t>(n_tokens) * up.rows, stream_);
      shexp_half_ready_ = true;
      return true;
    }
    if (down->type == GgmlType::kQ8_0 &&
        SwigluQ8Tiled(out, s_.shexp_gate, s_.x_q8t, n_tokens, up.rows,
                      stream_)) {
      q8t_src_ = out;
      q8t_rows_ = n_tokens;
      q8t_cols_ = up.rows;
      return true;
    }
  }
  Swiglu(out, s_.shexp_gate, static_cast<std::size_t>(n_tokens) * up.rows,
         stream_);
  return true;
}

void Executor::PrepareHalfInput(const float* x, std::uint32_t rows,
                                std::uint32_t cols) const {
  if (half_src_ == x && half_rows_ == rows && half_cols_ == cols &&
      !half_bf16_) {
    return;
  }
  NarrowActivations(x, s_.x_half, false, static_cast<std::size_t>(rows) * cols,
                    stream_);
  half_src_ = x;
  half_rows_ = rows;
  half_cols_ = cols;
  half_bf16_ = false;
}

bool Executor::DenseF16Route(const DeviceTensor& w,
                             std::uint32_t n_tokens) const {
  return w.type == GgmlType::kQ8_0 && MatrixRows(n_tokens) &&
         w.rows >= kDenseF16MinRows && w.cols <= kDenseF16MaxCols &&
         w.cols <= model_->max_half_cols();
}

bool Executor::HeadQ6K(const float* x, float* out, std::uint32_t n_tokens,
                       std::string* error_msg) const {
  const DeviceTensor& w = model_->output_q6k();
  constexpr std::uint32_t kRows = 8;
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kRows) {
    const std::uint32_t rows = std::min(kRows, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    Q8Input q;
    if (!Quantize(src, rows, w.cols, &q, error_msg))
      return false;
    const void* input = q.data;
    if (input == nullptr) {
      // A prefill pass defers quantization to its tiled kernels; these rows
      // take the decode layout in one of the alternating slots.
      void* slot = s_.x_q8[q8_slot_];
      q8_slot_ ^= 1u;
      if (q4n_mmq_quantize_q8_1(src, slot, static_cast<int>(rows),
                                static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "activation quantization failed");
        return false;
      }
      input = slot;
    }
    if (q4n_mmq_q6_K_dense_vec_preq(
            w.data, input, out + static_cast<std::size_t>(r0) * w.rows,
            static_cast<int>(w.rows), static_cast<int>(rows),
            static_cast<int>(w.cols), stream_) != 0) {
      AssignError(error_msg, "Q6_K output head projection failed");
      return false;
    }
  }
  return true;
}

namespace {

bool HipBlasLtDenseEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_DENSE");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

bool Bf16ResEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_BF16_RES");
    return v == nullptr || v[0] != '0';
  }();
  return enabled;
}

bool HipBlasLtDenseQ8Enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_DENSE_Q8");
    return v == nullptr || v[0] != '0';
  }();
  return enabled;
}

bool HipBlasLtSelectEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_SELECT");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

}  // namespace

namespace {
std::size_t QuantRowBytes(GgmlType t, std::size_t cols) {
  if (t == GgmlType::kQ4_K) return (cols / 256) * 144;
  if (t == GgmlType::kQ5_K) return (cols / 256) * 176;
  if (t == GgmlType::kQ6_K) return (cols / 256) * 210;
  if (t == GgmlType::kQ8_0) return (cols / 32) * 34;
  return 0;
}
}  // namespace

bool Executor::EnsureDenseBlasLtScratch(std::size_t w_elems,
                                        std::size_t out_elems,
                                        std::string* error_msg) const {
  if (w_elems > dense_w_buf_elems_) {
    if (dense_w_buf_ != nullptr) {
      (void)hipFree(dense_w_buf_);
      dense_w_buf_ = nullptr;
      dense_w_buf_elems_ = 0;
    }
    const std::size_t alloc_w = std::max<std::size_t>(w_elems, 12288ULL * 2048ULL);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&dense_w_buf_),
                         alloc_w * sizeof(__half)),
               "Dense BlasLt weight scratch", error_msg)) {
      return false;
    }
    dense_w_buf_elems_ = alloc_w;
  }
  if (out_elems > 0 && out_elems > dense_out_buf_elems_) {
    if (dense_out_buf_ != nullptr) {
      (void)hipFree(dense_out_buf_);
      dense_out_buf_ = nullptr;
      dense_out_buf_elems_ = 0;
    }
    const std::size_t alloc_o = std::max<std::size_t>(out_elems, 4096ULL * 12288ULL);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&dense_out_buf_),
                         alloc_o * sizeof(__half)),
               "Dense BlasLt output scratch", error_msg)) {
      return false;
    }
    dense_out_buf_elems_ = alloc_o;
  }
  return true;
}

bool Executor::DenseBlasLtF16(const DeviceTensor& w, const float* x, float* out,
                              std::uint32_t n_tokens,
                              std::string* error_msg) const {
  constexpr std::uint32_t kChunkRows = 4096;
  const std::uint32_t chunk = std::min(kChunkRows, n_tokens);
  const bool has_f16_cache = (w.f16_merged_data != nullptr);
  const std::size_t w_elems =
      has_f16_cache ? 0U : static_cast<std::size_t>(w.rows) * w.cols;
  const std::size_t out_elems = static_cast<std::size_t>(chunk) * w.rows;
  if (!EnsureDenseBlasLtScratch(w_elems, out_elems, error_msg)) return false;

  const __half* w_f16 = static_cast<const __half*>(w.f16_merged_data);
  bool lora_merged = true;
  if (!has_f16_cache) {
    if (!DequantRowsToF16(w.data, static_cast<int>(w.type), dense_w_buf_,
                          w.rows, w.cols, stream_)) {
      AssignError(error_msg, "Dense F16 dequant failed");
      return false;
    }
    lora_merged =
        (w.lora == nullptr) ||
        MergeLoraIntoF16Weight(*w.lora, dense_w_buf_, 0, w.rows, w.cols, blas_);
    w_f16 = dense_w_buf_;
  }

  const bool whole_cached =
      (half_src_ == x && half_rows_ == n_tokens && half_cols_ == w.cols &&
       !half_bf16_);

  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kChunkRows) {
    const std::uint32_t rows = std::min(kChunkRows, n_tokens - r0);
    const int bn = BlasLt::BucketF16N(static_cast<int>(rows));
    blaslt_->TuneF16Shape(static_cast<int>(w.rows), bn, static_cast<int>(w.cols));
    const __half* x_h = nullptr;
    if (whole_cached) {
      x_h = static_cast<const __half*>(s_.x_half) +
            static_cast<std::size_t>(r0) * w.cols;
    } else {
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      PrepareHalfInput(src, rows, w.cols);
      x_h = static_cast<const __half*>(s_.x_half);
    }
    if (!blaslt_->GemmF16(w_f16, x_h, dense_out_buf_,
                          static_cast<int>(w.rows), static_cast<int>(rows),
                          static_cast<int>(w.cols), error_msg)) {
      return false;
    }
    WidenF16ToF32(dense_out_buf_, out + static_cast<std::size_t>(r0) * w.rows,
                  static_cast<std::size_t>(rows) * w.rows, stream_);
    if (!lora_merged) {
      ApplyLora(w, x_h, LoraFmt::kF16, w.cols,
                out + static_cast<std::size_t>(r0) * w.rows, LoraFmt::kF32,
                w.rows, rows);
    }
  }
  return true;
}

bool Executor::Dense(const DeviceTensor& w, const float* x, float* out,
                     std::uint32_t n_tokens, std::string* error_msg) const {
  if (w.format_state != nullptr) [[unlikely]] {
    return StageLinear(w, {x, n_tokens, 1, nullptr}, out, n_tokens, error_msg);
  }
  if (&w == &model_->output() && !model_->output_q6k().empty())
    return HeadQ6K(x, out, n_tokens, error_msg);
  if (&w == &model_->output() && !model_->output_q4k().empty())
    return Dense(model_->output_q4k(), x, out, n_tokens, error_msg);
  if (!MatrixRows(n_tokens) && w.q4k_data != nullptr && w.cols % 256 == 0)
    return Dense(w.AsQ4K(), x, out, n_tokens, error_msg);
  if (!capturing_ && stream_ != side_stream_ && blaslt_ != nullptr &&
      w.rows >= 512 && w.rows <= 16384 && w.cols >= 512 &&
      ((w.f16_merged_data != nullptr && prefill_phase && n_tokens >= 512) ||
       (HipBlasLtDenseEnabled() && n_tokens >= 512 &&
        w.cols <= model_->max_half_cols() &&
        ((w.type == GgmlType::kQ4_K && w.cols % 256 == 0) ||
         (HipBlasLtDenseQ8Enabled() && w.type == GgmlType::kQ8_0 &&
          w.cols % 32 == 0))))) {
    return DenseBlasLtF16(w, x, out, n_tokens, error_msg);
  }
  if (w.type == GgmlType::kQ4_K) {
    // Use the pre-quantized dense Q4_K decode kernel across all decode widths
    // (mul_mat_vec_q4k_dense_dispatch supports N=1..8). Only enter outside
    // MatrixRows (decode/verify) so Quantize() populates q.data.
    if (!MatrixRows(n_tokens) && n_tokens <= kVecBatch && w.cols % 256 == 0) {
      Q8Input q;
      if (!Quantize(x, n_tokens, w.cols, &q, error_msg))
        return false;
      if (q.data != nullptr) {
        if (q4n_mmq_q4_K_dense_vec_preq(w.data, q.data, out,
                                        static_cast<int>(w.rows),
                                        static_cast<int>(n_tokens),
                                        static_cast<int>(w.cols), stream_) != 0) {
          AssignError(error_msg, "Q4_K draft head projection failed");
          return false;
        }
        ApplyLoraF32(w, x, out, n_tokens);
        return true;
      }
    }
    if (s_.draft_head_ids == nullptr) {
      AssignError(error_msg, "Q4_K dense projection missing zero ids");
      return false;
    }
    const std::uint32_t piece = std::max<std::uint32_t>(kDraftHeadRows, scratch_rows_);
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      float* dst = out + static_cast<std::size_t>(r0) * w.rows;
      bool used_half = false;
      if (rows > kVecBatch && w.cols % 256 == 0 && s_.dense_q4k_iota != nullptr &&
          w.cols <= model_->max_half_cols()) {
        PrepareHalfInput(src, rows, w.cols);
        if (!DenseQ4KF16Gemm(w.data, static_cast<const __half*>(s_.x_half), dst,
                             rows, w.rows, w.cols, s_.dense_q4k_tiles,
                             s_.dense_q4k_bounds, s_.dense_q4k_iota, stream_)) {
          AssignError(error_msg, "Q4_K F16 WMMA dense projection failed");
          return false;
        }
        used_half = true;
      } else {
        const int rc = rows <= kVecBatch && w.cols % 256 == 0
            ? q4n_mmq_moe_vec(static_cast<int>(GgmlType::kQ4_K), w.data, src,
                              s_.draft_head_ids, dst, static_cast<int>(w.rows),
                              static_cast<int>(w.cols), static_cast<int>(rows), 1,
                              1, stream_)
            : q4n_mmq_q4_K_moe_raw(w.data, src, s_.draft_head_ids, dst,
                                   static_cast<int>(w.rows), static_cast<int>(w.cols),
                                   static_cast<int>(rows), 1, 1, stream_);
        if (rc != 0) {
          AssignError(error_msg, "Q4_K dense projection failed");
          return false;
        }
      }
      if (w.lora != nullptr) {
        if (used_half) {
          ApplyLora(w, s_.x_half, LoraFmt::kF16, w.cols, dst, LoraFmt::kF32,
                    w.rows, rows);
        } else {
          ApplyLoraF32(w, src, dst, rows);
        }
      }
    }
    return true;
  }
  if (w.type == GgmlType::kQ8_0) {
    if (!MatrixRows(n_tokens)) {
      Q8Input q;
      return Quantize(x, n_tokens, w.cols, &q, error_msg) &&
             Dense(w, q, out, error_msg);
    }
    // Wide batches: the F16 route for the shapes it wins (F16 rows in
    // s_.x_half, often left there by a producer), else activations
    // quantized per 32-wide block into the tiled layout and the int8 WMMA
    // GEMM. Both staging buffers hold max_batch rows; a wider call (the
    // draft block folds its streams into rows) runs in pieces.
    const bool f16 = DenseF16Route(w, n_tokens);
    const std::uint32_t piece = scratch_rows_;
    for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += piece) {
      const std::uint32_t rows = std::min(piece, n_tokens - r0);
      // The staging buffer may already hold this input (a producer wrote
      // it, or the previous projection read the same rows).
      const float* src = x + static_cast<std::size_t>(r0) * w.cols;
      if (f16) {
        PrepareHalfInput(src, rows, w.cols);
        if (!DenseF16Gemm(w.data, static_cast<const __half*>(s_.x_half),
                          out + static_cast<std::size_t>(r0) * w.rows, rows,
                          w.rows, w.cols, stream_)) {
          AssignError(error_msg, "dense F16 GEMM failed");
          return false;
        }
        if (w.lora != nullptr) {
          ApplyLora(w, s_.x_half, LoraFmt::kF16, w.cols,
                    out + static_cast<std::size_t>(r0) * w.rows, LoraFmt::kF32,
                    w.rows, rows);
        }
        continue;
      }
      if (!(q8t_src_ == src && q8t_rows_ == rows && q8t_cols_ == w.cols)) {
        QuantizeQ8Tiled(src, s_.x_q8t, rows, w.cols, stream_);
        q8t_src_ = src;
        q8t_rows_ = rows;
        q8t_cols_ = w.cols;
      }
      if (!W8A8Gemm(w.data, s_.x_q8t,
                    out + static_cast<std::size_t>(r0) * w.rows, rows, w.rows,
                    w.cols, stream_)) {
        AssignError(error_msg, "W8A8 GEMM failed");
        return false;
      }
      ApplyLoraF32(w, src, out + static_cast<std::size_t>(r0) * w.rows, rows);
    }
    return true;
  }
  if (!MatrixRows(n_tokens)) {
    SmallGemm(w.data, SmallType(w.type), x, out, n_tokens, w.rows, w.cols,
              stream_);
    ApplyLoraF32(w, x, out, n_tokens);
    return true;
  }
  // Wide batches of the unquantized projections (router, alpha/beta,
  // indexer): out[t][m] = sum_k w[m][k] x[t][k].
  const int m = static_cast<int>(w.rows);
  const int k = static_cast<int>(w.cols);
  const int n = static_cast<int>(n_tokens);
  if (w.type == GgmlType::kF32) {
    if (CanUseHipBlasLtSmallF32(w, n_tokens) &&
        EnsureMoeBlasLtScratch(error_msg)) {
      NarrowActivations(w.f32(), moe_w_buf_[0], false,
                        static_cast<std::size_t>(m) * k, stream_);
      PrepareHalfInput(x, n_tokens, w.cols);
      if (!blaslt_->Gemm(moe_w_buf_[0], s_.x_half, out, HIP_R_16F, m, n, k,
                         error_msg)) {
        return false;
      }
      if (w.lora != nullptr) {
        ApplyLora(w, s_.x_half, LoraFmt::kF16, w.cols, out, LoraFmt::kF32,
                  w.rows, n_tokens);
      }
      return true;
    }
    const float alpha = 1.0F;
    const float beta = 0.0F;
    if (hipblasSgemm(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, m, n, k, &alpha,
                     static_cast<const float*>(w.data), k, x, k, &beta, out,
                     m) != HIPBLAS_STATUS_SUCCESS) {
      AssignError(error_msg, "hipBLAS GEMM failed");
      return false;
    }
    ApplyLoraF32(w, x, out, n_tokens);
    return true;
  }
  const bool bf16 = w.type == GgmlType::kBF16;
  const hipDataType type = bf16 ? HIP_R_16BF : HIP_R_16F;
  if (!(half_src_ == x && half_rows_ == n_tokens && half_cols_ == w.cols &&
        half_bf16_ == bf16)) {
    NarrowActivations(x, s_.x_half, bf16, static_cast<std::size_t>(n) * k,
                      stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = w.cols;
    half_bf16_ = bf16;
  }
  if (!blaslt_->Gemm(w.data, s_.x_half, out, type, m, n, k, error_msg)) {
    return false;
  }
  if (w.lora != nullptr) {
    ApplyLora(w, s_.x_half, bf16 ? LoraFmt::kBF16 : LoraFmt::kF16, w.cols, out,
              LoraFmt::kF32, w.rows, n_tokens);
  }
  return true;
}

void Executor::RoutedHints(const DeviceTensor& w,
                           std::uint32_t n_tokens) const {
  // The column grid is bounded by the largest expert bucket and the tile
  // width fitted to the whole distribution (see RouteHints); the fallback
  // bound is the token count with a tile near twice the mean bucket.
  if (routed_max_rows_ > 0) {
    q4n_mmq_set_routed_max_expert_rows(static_cast<int>(routed_max_rows_));
    q4n_mmq_set_routed_tile_cols(routed_tile_cols_);
    return;
  }
  q4n_mmq_set_routed_max_expert_rows(static_cast<int>(n_tokens));
  q4n_mmq_set_routed_tile_cols(
      RoutedTileCols(n_tokens, config().num_experts_used, w.experts));
}

bool Executor::WaitCounts(std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return !ExpertMatrixRows(n_tokens) ||
         Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg);
}

bool Executor::RouteHints(std::uint32_t n_tokens,
                          std::string* error_msg) const {
  // Every column tile past an expert's bucket still costs a dispatch and a
  // full shared-memory reservation, so the grid is cut to the real largest
  // bucket. Counts are downloaded before the shared expert; wait only for
  // that download while the shared expert continues (on the side stream in
  // overlapped passes, joined by JoinSide).
  const Config& c = config();
  routed_max_rows_ = 0;
  routed_n_tiles_ = 0;
  routed_wide_tiles_ = 0;
  if (!ExpertMatrixRows(n_tokens)) {
    return true;
  }
  if (!Check(hipEventSynchronize(counts_ready_), "expert counts", error_msg)) {
    return false;
  }
  // The F16 expert GEMM launches one block per (expert, row tile of its
  // 16-padded bucket): the map is built here and uploaded ahead of the
  // launches on the same stream. Tile heights are multiples of 16, so a
  // bucket's tile count follows from its unpadded rows.
  std::uint32_t max_rows = 0;
  std::uint32_t n_tiles = 0;
  routed_tile_rows_ = RoutedTileRows(
      static_cast<std::size_t>(n_tokens) * c.num_experts_used, c);
  std::uint64_t routed = 0;
  for (std::uint32_t e = 0; e < c.num_experts; ++e) {
    max_rows = std::max(max_rows, counts_host_[e]);
    routed += counts_host_[e];
  }
  // Top-k over softmax probabilities picks an expert for every slot unless
  // a token's router logits are not finite: then it picks none, and the
  // expert GEMMs would run without that token (or, for a whole pass, with
  // no tiles at all). Name the cause rather than a GEMM failure. A last-row
  // catch-up reads the counts of the whole batch it follows.
  const std::uint64_t slots =
      static_cast<std::uint64_t>(n_tokens) * c.num_experts_used;
  if (counts_tokens_ == n_tokens && routed != slots) {
    AssignError(error_msg, "router selected no expert for " +
                               std::to_string(slots - routed) + " of " +
                               std::to_string(slots) +
                               " token slots: non-finite router logits");
    return false;
  }
  routed_max_rows_ = std::max<std::uint32_t>(1, max_rows);
  const auto append = [&](std::uint32_t tile_rows) {
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
      for (std::uint32_t j = 0;
           j < (counts_host_[e] + tile_rows - 1) / tile_rows; ++j) {
        tiles_host_[n_tiles++] = static_cast<std::int32_t>(e | (j << 16));
      }
    }
  };
  if (WidePrefill(n_tokens)) {
    // Prefill batches: one map of 128-token tiles serves the paired gate/up
    // and the down projections.
    append(128);
    routed_wide_tiles_ = n_tiles;
  } else {
    append(routed_tile_rows_);
    routed_n_tiles_ = n_tiles;
  }
  routed_tile_cols_ = q4n_mmq_routed_tile_cols_for_counts(
      counts_host_, static_cast<int>(c.num_experts));
  return n_tiles == 0 || Check(hipMemcpyAsync(s_.routed_tiles, tiles_host_,
                                              n_tiles * sizeof(std::int32_t),
                                              hipMemcpyHostToDevice, stream_),
                               "routed tile map upload", error_msg);
}

bool Executor::Experts(const DeviceTensor& w, const float* x,
                       const std::int32_t* ids, float* out,
                       std::uint32_t n_rows, std::uint32_t n_used,
                       std::uint32_t n_tokens, std::string* error_msg) const {
  if (w.format_state != nullptr) [[unlikely]] {
    return StageLinear(w, {x, n_rows, n_used, ids}, out, n_tokens, error_msg);
  }
  const int M = static_cast<int>(w.rows);
  const int K = static_cast<int>(w.cols);
  const int E = static_cast<int>(w.experts);
  const int T = static_cast<int>(n_rows);
  const int U = static_cast<int>(n_used);
  // The vector entries loop over column chunks, so the decode-time down
  // projection (top-k rows, one expert each) stays on them as well.
  // Verification keeps the same quantization and reduction as single-token
  // decoding even when top-k expansion produces more than 32 slot rows.
  const bool tiled =
      (prefill_phase || n_rows > 4 * kVecBatch) && MatrixRows(n_tokens);
  if (tiled) {
    RoutedHints(w, n_tokens);
  }
  int rc = -1;
  if (!tiled) {
    rc = q4n_mmq_moe_vec(static_cast<int>(w.type), w.data, x, ids, out, M, K, T,
                         E, U, stream_);
  } else {
    switch (w.type) {
      case GgmlType::kQ4_K:
        rc = q4n_mmq_q4_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_K:
        rc = q4n_mmq_q5_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ6_K:
        rc = q4n_mmq_q6_K_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ5_1:
        rc = q4n_mmq_q5_1_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      case GgmlType::kQ8_0:
        rc = q4n_mmq_q8_0_moe_raw(w.data, x, ids, out, M, K, T, E, U, stream_);
        break;
      default:
        break;
    }
  }
  if (rc != 0) {
    AssignError(error_msg, "expert GEMM failed");
    return false;
  }
  return true;
}

bool Executor::GatedExperts(const DeviceTensor& a, const DeviceTensor& b,
                            const float* x, const std::int32_t* ids, float* out,
                            std::uint32_t n_tokens, std::uint32_t n_used,
                            std::string* error_msg) const {
  if (a.format_state != nullptr || b.format_state != nullptr) [[unlikely]] {
    const ext::qwen::qwen4::LinearJob jobs[] = {{ToTensor(a), out},
                                                {ToTensor(b), s_.up_e}};
    if (!StageGroup(jobs, {x, n_tokens, n_used, ids}, n_tokens, error_msg))
      return false;
    Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
           stream_);
    return true;
  }
  const bool same_shape = a.type == b.type && a.rows == b.rows &&
                          a.cols == b.cols && a.experts == b.experts;
  if (!MatrixRows(n_tokens) && n_used <= 32 && same_shape &&
      (a.type == GgmlType::kQ4_K || a.type == GgmlType::kQ5_K ||
       a.type == GgmlType::kQ6_K || a.type == GgmlType::kQ8_0)) {
    // The shared expert quantized the same rows (or their producer did).
    const void* ready = ReadyQ8(x, n_tokens, a.cols);
    if ((ready != nullptr
             ? q4n_mmq_moe_gated_vec_preq(
                   static_cast<int>(a.type), a.data, b.data, ready, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)
             : q4n_mmq_moe_gated_vec(
                   static_cast<int>(a.type), a.data, b.data, x, ids, out,
                   static_cast<int>(a.rows), static_cast<int>(a.cols),
                   static_cast<int>(n_tokens), static_cast<int>(a.experts),
                   static_cast<int>(n_used), stream_)) != 0) {
      AssignError(error_msg, "gated expert vector projection failed");
      return false;
    }
    return true;
  }
  if (!ExpertMatrixRows(n_tokens) && same_shape) {
    if (q4n_mmq_moe_vec(static_cast<int>(a.type), a.data, x, ids, out,
                        static_cast<int>(a.rows), static_cast<int>(a.cols),
                        static_cast<int>(n_tokens), static_cast<int>(a.experts),
                        static_cast<int>(n_used), stream_, b.data,
                        s_.up_e) != 0) {
      AssignError(error_msg, "expert vector pair GEMM failed");
      return false;
    }
  } else if (same_shape && a.type == GgmlType::kQ4_K) {
    // The wide Q4_K path shares its gather and tiled quantization as well.
    RoutedHints(a, n_tokens);
    if (q4n_mmq_q4_K_moe_pair_unique(
            a.data, b.data, x, ids, out, s_.up_e, static_cast<int>(a.rows),
            static_cast<int>(a.cols), static_cast<int>(n_tokens),
            static_cast<int>(a.experts), static_cast<int>(n_used),
            stream_) != 0) {
      AssignError(error_msg, "expert pair GEMM failed");
      return false;
    }
  } else if (!Experts(a, x, ids, out, n_tokens, n_used, n_tokens, error_msg) ||
             !Experts(b, x, ids, s_.up_e, n_tokens, n_used, n_tokens,
                      error_msg)) {
    return false;
  }
  Swiglu(out, s_.up_e, static_cast<std::size_t>(n_tokens) * n_used * a.rows,
         stream_);
  return true;
}

namespace {

/// A mixer's F32 inject weights, which its combine can apply (see Combine).
const float* InjectWeights(const DeviceMixer& m) {
  return !m.inject.empty() && m.inject.type == GgmlType::kF32 ? m.inject.f32()
                                                              : nullptr;
}

}  // namespace

bool Executor::FusedMixer(const DeviceMixer& m, std::uint32_t n_tokens) const {
  // Model geometry and Q8_0 projections only: a mixer in another format
  // keeps the separate kernels.
  const Config& c = config();
  static const bool allow_hc12 = [] {
    const char* v = std::getenv("GUFO_BATCH_HC12");
    return v == nullptr || v[0] != '0';
  }();
  const std::uint32_t limit =
      allow_hc12 && batch_mixer_rows_ && c.hc_low_rank <= 256 ? kFusedMixerRows
                                                              : kVecBatch;
  return hc_fused_state_ != nullptr && !prefill_phase &&
         n_tokens <= limit && c.hc_count == 4 &&
         ((c.hidden_size == 2560 && c.hc_low_rank == 320) ||
          (c.hidden_size == 2048 && c.hc_low_rank == 256)) &&
         m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
         m.down.cols == c.HcDim() && m.up.type == GgmlType::kQ8_0 &&
         m.up.rows == c.HcDim() && m.up.cols == c.hc_low_rank;
}

static bool HcF16DownEnabled();
static bool NtResStoreEnabled();

void Executor::Combine(float* res, const float* gamma, std::uint32_t n_tokens,
                       const float* inject_w, const DeviceMixer* next) const {
  const Config& c = config();
  inject_fused_ = nullptr;
  const bool moe_vec = std::exchange(moe_vec_pending_, false);
  const bool fuse_next =
      next != nullptr && gamma != nullptr && FusedMixer(*next, n_tokens);
  if (moe_vec && !fuse_next)
    PendingMoeEpilogue(n_tokens);
  // Wide batches hand the next mixer an F16 norm for its epilogue and the
  // same norm quantized into the tiled Q8 layout for its W8A8 down
  // projection: half the bytes for the combine and the epilogue, and no
  // separate activation pass for the projection.
  xn_half_ = !fuse_next && wide_mixer_ && MatrixRows(n_tokens) && gamma != nullptr;
  xn_q8_ready_ = {};  // s_.xn is rewritten (or left stale) below
  const bool skip_xn_q8 =
      xn_half_ && HcF16DownEnabled() && !capturing_ && n_tokens >= 512 &&
      n_tokens <= options_.max_batch && blaslt_ != nullptr &&
      c.hc_count == 4 && c.hidden_size % 64 == 0 && c.hc_low_rank % 64 == 0 &&
      c.hidden_size <= model_->max_half_cols() && next != nullptr &&
      next->down.type == GgmlType::kQ8_0 && next->down.rows == c.hc_low_rank &&
      next->up.type == GgmlType::kQ8_0 && next->up.rows == c.HcDim() &&
      next->up.cols == c.hc_low_rank;
  xn_q8_skipped_ = false;
  // The next mixer's inject pass reads only the F16 norm written here.
  const float* fused_inject = xn_half_ && n_tokens >= 96 ? inject_w : nullptr;
  const bool defer = defer_residual_;
  defer_residual_ = false;
  const bool deferred = res_deferred_;
  res_deferred_ = false;
  const auto block_half = std::exchange(block_out_half_, HcRow::F32);
  if (moe_pending_) {
    // The MoE epilogue was deferred to this combine (see Moe), and with it
    // the previous combine's residual update when that was deferred too.
    moe_pending_ = false;
    const bool moe_indexed = std::exchange(moe_indexed_, false);
    const auto shexp_half = std::exchange(shexp_out_half_, HcRow::F32);
    const auto* down = reinterpret_cast<const __half*>(s_.down_e);
    const float* fused_w = deferred ? fused_inject : nullptr;
    if (wide_mixer_ && MatrixRows(n_tokens) &&
        HcCombineMoeF16(
            res, down, s_.weights, s_.shexp_out, s_.router + c.num_experts,
            c.num_experts + 1, c.num_experts_used, s_.inject, inject_parts_,
            gamma, s_.xn_half, skip_xn_q8 ? nullptr : s_.xn_q8t, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_,
            deferred ? s_.block_out : nullptr,
            deferred ? s_.hc_defer_w : nullptr, s_.inject, fused_w,
            moe_indexed ? s_.rows_slot : nullptr, shexp_half, res_bf16_,
            deferred ? block_half : HcRow::F32, NtResStoreEnabled())) {
      inject_fused_ = fused_w;
      xn_q8_skipped_ = skip_xn_q8;
      return;
    }
    if (shexp_half != HcRow::F32) {
      const std::size_t elems = static_cast<std::size_t>(n_tokens) * c.hidden_size;
      auto* tmp = reinterpret_cast<std::uint16_t*>(s_.gate_e);
      (void)hipMemcpyAsync(tmp, s_.shexp_out, elems * sizeof(std::uint16_t),
                           hipMemcpyDeviceToDevice, stream_);
      if (shexp_half == HcRow::F16)
        WidenF16ToF32(reinterpret_cast<const __half*>(tmp), s_.shexp_out, elems, stream_);
      else
        WidenBf16ToF32(tmp, s_.shexp_out, elems, stream_);
    }
    if (deferred) {
      HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                      stream_, res_bf16_, block_half);
    }
    if (moe_indexed) {
      MoeEpilogueIndexedVec4F16(down, s_.rows_slot, s_.weights, s_.shexp_out,
                                s_.router + c.num_experts, c.num_experts + 1,
                                s_.block_out, n_tokens, c.num_experts_used,
                                c.hidden_size, stream_);
    } else {
      MoeEpilogueVec4F16(down, s_.weights, s_.shexp_out,
                         s_.router + c.num_experts, c.num_experts + 1,
                         s_.block_out, n_tokens, c.num_experts_used,
                         c.hidden_size, stream_);
    }
  } else if (deferred) {
    // Only a fused MoE combine follows a deferring one; settle the update
    // before anything else reads the residual.
    HcApplyDeferred(res, s_.block_out, s_.hc_defer_w, n_tokens, c.hidden_size,
                    stream_, res_bf16_, block_half);
  }
  if (xn_half_) {
    // The FFN combine that follows rereads this block output (42 MB at
    // 4,096 tokens) instead of this combine writing the residual and the
    // next reading it back (168 MB each).
    const bool defer_now = defer && c.hc_count == 4;
    const auto cur_block_half = deferred ? HcRow::F32 : block_half;
    res_deferred_ = HcCombineF16(
        res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn_half,
        skip_xn_q8 ? nullptr : s_.xn_q8t, n_tokens, c.hidden_size, c.hc_count,
        c.rms_eps, stream_, defer_now ? s_.hc_defer_w : nullptr, s_.inject,
        defer_now ? fused_inject : nullptr, res_bf16_, cur_block_half);
    if (res_deferred_) {
      inject_fused_ = fused_inject;
      block_out_half_ = cur_block_half;
    }
    xn_q8_skipped_ = skip_xn_q8;
    return;
  }
  if (!deferred && block_half != HcRow::F32) {
    const std::size_t elems = static_cast<std::size_t>(n_tokens) * c.hidden_size;
    auto* tmp = reinterpret_cast<std::uint16_t*>(s_.xn);
    (void)hipMemcpyAsync(tmp, s_.block_out, elems * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream_);
    if (block_half == HcRow::F16)
      WidenF16ToF32(reinterpret_cast<const __half*>(tmp), s_.block_out, elems, stream_);
    else
      WidenBf16ToF32(tmp, s_.block_out, elems, stream_);
  }
  if (res_bf16_) {
    const std::size_t elems = static_cast<std::size_t>(n_tokens) * c.HcDim();
    (void)hipMemcpyAsync(s_.xn, res, elems * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream_);
    WidenBf16ToF32(reinterpret_cast<const std::uint16_t*>(s_.xn), res, elems,
                   stream_);
    res_bf16_ = false;
  }
  // A decode batch's next mixer quantizes xn for its down projection: the
  // combine writes those rows as well, or joins that mixer's single launch.
  if (fuse_next) {
    pending_combine_ = {next,      res,           gamma, s_.block_out,
                        s_.inject, inject_parts_, s_.xn, s_.xn_q8_1,
                        n_tokens,  moe_vec};
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  if (!MatrixRows(n_tokens) && UnpaddedQ8(c.HcDim()) &&
      HcCombineQ8_1(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn,
                    s_.xn_q8_1, n_tokens, c.hidden_size, c.hc_count, c.rms_eps,
                    stream_)) {
    xn_q8_ready_ = {s_.xn, s_.xn_q8_1, n_tokens, c.HcDim()};
    return;
  }
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, n_tokens,
            c.hidden_size, c.hc_count, c.rms_eps, stream_);
}

bool Executor::HcMix(const DeviceMixer& m, const float* res, bool normed,
                     float* mixed, float* inject, std::uint32_t n_tokens,
                     std::string* error_msg, bool half_only, bool no_f32,
                     bool no_q8) const {
  const Config& c = config();
  mixed_q8_ready_ = {};  // `mixed` is rewritten below
  if (pending_combine_.mixer != nullptr) {
    const PendingCombine p = pending_combine_;
    pending_combine_ = {};
    const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                              m.inject.type == GgmlType::kF32;
    if (normed && p.mixer == &m && p.res == res && p.n == n_tokens &&
        !half_only && !no_f32) {
      // The combine, both projections, SiLU and the epilogue in one launch,
      // with the outputs and producer-written Q8_1 rows of the kernels below.
      HcFusedMix mix{
          m.down.data,
          m.up.data,
          p.res,
          p.block_out,
          p.inject,
          p.inject_parts,
          p.gamma,
          p.xn,
          p.xn_q8,
          s_.lo,
          s_.lo_q8_1,
          static_cast<std::uint32_t>(
              q4n_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32),
          fused_inject ? m.inject.f32() : nullptr,
          mixed,
          s_.mixed_q8_1,
          fused_inject ? inject : nullptr,
          c.hidden_size,
          c.hc_count,
          c.hc_low_rank,
          c.rms_eps,
          1.0F / static_cast<float>(c.hc_count)};
      if (mix_next_ != nullptr && !mix_next_->empty()) {
        // Decode reads the native Q4_K projection in Dense(), while
        // the wide pass may use another representation of this matrix.
        // Keep the producer and consumer on the same read-only weights.
        const auto& next = *mix_next_;
        if (!MatrixRows(n_tokens) && next.q4k_data != nullptr &&
            next.format_state == nullptr && next.cols == 2048 &&
            (next.rows == 12288 || next.rows == 9216)) {
          constexpr std::size_t kBytes = std::size_t{512} << 10;
          const auto total = std::size_t{next.rows} * (next.cols / 256) * 144;
          mix.next = next.q4k_data;
          mix.next_bytes = std::min(kBytes, total) / 16 * 16;
        } else {
          mix.next = next.data;
          mix.next_bytes = std::min(kMixNextBytes, WeightBytes(next)) / 16 * 16;
        }
      }
      if (p.moe) {
        mix.moe_out = s_.down_e;
        mix.moe_weights = s_.weights;
        mix.moe_shared = s_.shexp_out;
        mix.moe_gate = s_.router + c.num_experts;
        mix.moe_gate_stride = c.num_experts + 1;
        mix.moe_k = c.num_experts_used;
        mix.moe_block_out = s_.block_out;
      }
      const bool vec_rows = n_tokens <= kVecBatch;
      if (!vec_rows)
        mix.mixed_q8 = nullptr;
      if (!HcMixQ8Fused(hc_fused_state_, mix, n_tokens, stream_)) {
        AssignError(error_msg, "fused HC mixer failed");
        return false;
      }
      inject_fused_ = nullptr;
      q8t_src_ = nullptr;
      half_src_ = nullptr;
      if (vec_rows)
        mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
      inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
      return inject == nullptr || m.inject.empty() || fused_inject ||
             Dense(m.inject, s_.xn, inject, n_tokens, error_msg);
    }
    // Another mixer follows after all: run the combine Combine left.
    if (p.moe)
      PendingMoeEpilogue(p.n);
    HcCombineQ8_1(p.res, p.block_out, p.inject, p.inject_parts, p.gamma, p.xn,
                  p.xn_q8, p.n, c.hidden_size, c.hc_count, c.rms_eps, stream_);
  }
  // Without `normed` this mixer's grouped norm of res is computed here (F32);
  // otherwise the previous combine produced it, as F16 plus tiled Q8 on the
  // wide route or as F32 in s_.xn (with its Q8_1 rows on a decode batch).
  if (!normed) {
    xn_half_ = false;
    xn_q8_ready_ = {};
    xn_q8_skipped_ = false;
    RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  }
  const bool extras = n_tokens <= options_.max_batch &&
                      c.hidden_size <= model_->max_half_cols();
  const bool fused_projection =
      xn_half_ && n_tokens >= 96 && extras && c.hc_count == 4 &&
      c.hidden_size % 64 == 0 && c.hc_low_rank % 64 == 0 &&
      m.down.type == GgmlType::kQ8_0 && m.down.rows == c.hc_low_rank &&
      m.up.type == GgmlType::kQ8_0 && m.up.rows == c.HcDim() &&
      m.up.cols == c.hc_low_rank;
  const bool use_f16_hc_down = std::exchange(xn_q8_skipped_, false);
  if (fused_projection) {
    // The up projection writes x_half; keep its input in the gate buffer.
    if (use_f16_hc_down) {
      if (!EnsureMoeBlasLtScratch(error_msg)) return false;
      if (!DequantRowsToF16(m.down.data, static_cast<int>(m.down.type),
                            moe_w_buf_[0], c.hc_low_rank, c.HcDim(), stream_)) {
        AssignError(error_msg, "HC down F16 dequant failed");
        return false;
      }
      auto* hc_gate_h = reinterpret_cast<__half*>(s_.hc_gate);
      if (!blaslt_->GemmF16(moe_w_buf_[0], s_.xn_half, hc_gate_h,
                            static_cast<int>(c.hc_low_rank),
                            static_cast<int>(n_tokens),
                            static_cast<int>(c.HcDim()), error_msg)) {
        return false;
      }
      HcScaledSiluF16(hc_gate_h,
                      static_cast<std::size_t>(n_tokens) * c.hc_low_rank,
                      stream_);
    } else if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                              reinterpret_cast<__half*>(s_.hc_gate), n_tokens,
                              c.hc_low_rank, c.HcDim(), stream_)) {
      AssignError(error_msg, "fused HC down projection failed");
      return false;
    }
  } else {
    if (xn_half_) {
      if (!W8A8Gemm(m.down.data, s_.xn_q8t, s_.lo, n_tokens, m.down.rows,
                    m.down.cols, stream_)) {
        AssignError(error_msg, "W8A8 mixer down projection failed");
        return false;
      }
    } else if (!Dense(m.down, s_.xn, s_.lo, n_tokens, error_msg)) {
      return false;
    }
    const float scale = 1.0F / static_cast<float>(c.hc_count);
    const std::uint32_t lo_q8_cols = static_cast<std::uint32_t>(
        q4n_mmq_q8_1_bytes(1, static_cast<int>(c.hc_low_rank)) / 36 * 32);
    if (!MatrixRows(n_tokens) && m.up.type == GgmlType::kQ8_0 &&
        m.up.cols == c.hc_low_rank &&
        SiluScaleQ8_1(s_.lo, scale, n_tokens, c.hc_low_rank, lo_q8_cols,
                      s_.lo_q8_1, stream_)) {
      const Q8Input lo{s_.lo, s_.lo_q8_1, n_tokens, c.hc_low_rank};
      if (!Dense(m.up, lo, s_.hc_gate, error_msg)) {
        return false;
      }
    } else {
      SiluScale(s_.lo, scale,
                static_cast<std::size_t>(n_tokens) * c.hc_low_rank, stream_);
      if (!Dense(m.up, s_.lo, s_.hc_gate, n_tokens, error_msg)) {
        return false;
      }
    }
  }
  const bool fused_inject =
      inject != nullptr && !m.inject.empty() && m.inject.type == GgmlType::kF32;
  // The previous combine already wrote these partials from the same norm.
  const bool inject_done = fused_inject && inject == s_.inject &&
                           inject_fused_ != nullptr &&
                           inject_fused_ == m.inject.f32();
  inject_fused_ = nullptr;
  // A separate inject projection (BF16 or F16 rows) narrows its own input
  // into the cached half buffer. Keep the full mixed row available for the
  // projections that follow in that case: they narrow it again.
  const bool separate_inject =
      inject != nullptr && !m.inject.empty() && !fused_inject;
  half_only = half_only && !separate_inject;
  no_f32 = no_f32 && !separate_inject;
  const float* xn = s_.xn;
  const bool vectorized =
      xn_half_ ||
      (MatrixRows(n_tokens) && c.hc_count == 4 && c.hidden_size % 4 == 0);
  // `mixed` is being rewritten: whatever the input caches held of it is
  // stale. The wide F16 route also emits the F16 and tiled Q8 copies the
  // projections that follow read.
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  if (xn_half_) {
    if (fused_projection) {
      __half* extra = n_tokens == 4096 && mix_next_ &&
                              mix_next_->f16_merged_data && blaslt_ != nullptr
                          ? blaslt_->panels_.PrepareMix(
                                mix_next_->f16_merged_data,
                                static_cast<const __half*>(s_.x_half), n_tokens)
                          : nullptr;
      const bool skip_q8 = half_only || no_q8;
      if (!HcMixF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                        s_.xn_half,
                        fused_inject && !inject_done ? m.inject.f32() : nullptr,
                        half_only || no_f32 ? nullptr : mixed,
                        static_cast<__half*>(s_.x_half),
                        skip_q8 ? nullptr : s_.x_q8t, inject, n_tokens,
                        c.hidden_size, c.hc_low_rank, stream_, extra)) {
        AssignError(error_msg, "fused HC projection failed");
        return false;
      }
    } else {
      HcMixEpilogueVec4F16(s_.xn_half, s_.hc_gate,
                           fused_inject ? m.inject.f32() : nullptr, mixed,
                           extras ? static_cast<__half*>(s_.x_half) : nullptr,
                           extras ? s_.x_q8t : nullptr, inject, n_tokens,
                           c.hidden_size, stream_);
    }
    if (extras) {
      half_src_ = mixed;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
      if (!(half_only || no_q8) || !fused_projection) {
        q8t_src_ = mixed;
        q8t_rows_ = n_tokens;
        q8t_cols_ = c.hidden_size;
      }
    }
  } else if (vectorized) {
    HcMixEpilogueVec4(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                      mixed, inject, n_tokens, c.hidden_size, c.hc_count,
                      stream_);
  } else {
    // A decode batch's projections of `mixed` share its Q8_1 rows, which
    // the epilogue writes as it stores them.
    const bool q8 = !MatrixRows(n_tokens) && UnpaddedQ8(c.hidden_size);
    HcMixEpilogue(xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                  mixed, inject, n_tokens, c.hidden_size, c.hc_count, stream_,
                  q8 ? s_.mixed_q8_1 : nullptr);
    if (q8) {
      mixed_q8_ready_ = {mixed, s_.mixed_q8_1, n_tokens, c.hidden_size};
    }
  }
  inject_parts_ = fused_inject ? (vectorized ? HcInjectPartsVec4(c.hidden_size)
                                             : HcInjectParts(c.hidden_size))
                               : 1;
  if (separate_inject) {
    // A quantized inject projection (the draft block's) reads an F32 norm;
    // on the wide route the combine only produced F16, so norm again.
    if (xn_half_) {
      xn_q8_ready_ = {};
      RmsNormRows(res, m.norm.f32(), s_.xn, n_tokens, c.HcDim(), c.hc_count,
                  c.rms_eps, stream_);
    }
    if (!Dense(m.inject, xn, inject, n_tokens, error_msg)) {
      return false;
    }
  }
  return true;
}

static std::uint32_t HcStripTokens() {
  static const std::uint32_t strip = [] {
    const char* v = std::getenv("GUFO_HC_STRIP");
    if (v != nullptr && v[0] != '\0') {
      const long parsed = std::strtol(v, nullptr, 10);
      if (parsed <= 0) return 0U;
      return static_cast<std::uint32_t>(parsed);
    }
    return 0U;
  }();
  return strip;
}

static bool NtResStoreEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_NT_RES");
    return v == nullptr || v[0] != '0';
  }();
  return enabled;
}

bool Executor::CanStripCombineHcMix(const DeviceMixer& m,
                                    std::uint32_t n_tokens) const {
  const std::uint32_t strip = HcStripTokens();
  if (strip < 128 || strip % 128 != 0) return false;
  const Config& c = config();
  if (!prefill_phase || !wide_mixer_ || !MatrixRows(n_tokens) ||
      n_tokens < strip + 96 || n_tokens > options_.max_batch || capturing_ ||
      moe_vec_pending_ || HcF16DownEnabled() || c.hc_count != 4 ||
      c.hidden_size % 64 != 0 || c.hc_low_rank % 64 != 0 ||
      c.hidden_size > model_->max_half_cols()) {
    return false;
  }
  if (m.norm.empty() || m.down.type != GgmlType::kQ8_0 ||
      m.down.rows != c.hc_low_rank || m.down.cols != c.HcDim() ||
      m.up.type != GgmlType::kQ8_0 || m.up.rows != c.HcDim() ||
      m.up.cols != c.hc_low_rank) {
    return false;
  }
  if (!m.inject.empty() && m.inject.type != GgmlType::kF32) return false;
  if (inject_parts_ != HcInjectPartsVec4(c.hidden_size)) return false;
  return true;
}

bool Executor::CombineAndHcMixStripped(float* res, const DeviceMixer& m,
                                       const float* inject_w, float* mixed,
                                       float* inject, std::uint32_t n_tokens,
                                       std::string* error_msg, bool half_only,
                                       bool no_f32, bool no_q8) const {
  const Config& c = config();
  const std::uint32_t H = c.hidden_size;
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t strip = HcStripTokens();
  const float* gamma = m.norm.f32();
  const bool fused_inject = !m.inject.empty() && m.inject.type == GgmlType::kF32;
  const float* fused_w_cand = (inject == s_.inject && fused_inject) ? inject_w : nullptr;
  const bool defer = std::exchange(defer_residual_, false);
  const bool deferred = std::exchange(res_deferred_, false);
  const auto block_half = std::exchange(block_out_half_, HcRow::F32);
  const bool moe_now = std::exchange(moe_pending_, false);
  const bool moe_indexed = moe_now ? std::exchange(moe_indexed_, false) : false;
  const auto shexp_half = moe_now ? std::exchange(shexp_out_half_, HcRow::F32) : HcRow::F32;
  const std::uint32_t in_inject_parts = inject_parts_;
  const bool nt_res = NtResStoreEnabled();

  auto advance_row = [](const float* p, HcRow fmt, std::size_t row_off,
                        std::size_t dim) -> const float* {
    if (p == nullptr) return nullptr;
    if (fmt != HcRow::F32) {
      return reinterpret_cast<const float*>(
          reinterpret_cast<const std::uint16_t*>(p) + row_off * dim);
    }
    return p + row_off * dim;
  };
  auto advance_res = [&](std::size_t row_off) -> float* {
    if (res_bf16_) {
      return reinterpret_cast<float*>(
          reinterpret_cast<std::uint16_t*>(res) + row_off * hc_dim);
    }
    return res + row_off * hc_dim;
  };

  __half* extra =
      n_tokens == 4096 && mix_next_ && mix_next_->f16_merged_data &&
              blaslt_ != nullptr
          ? blaslt_->panels_.PrepareMix(
                mix_next_->f16_merged_data,
                static_cast<const __half*>(s_.x_half), n_tokens)
          : nullptr;
  const bool skip_q8 = half_only || no_q8;

  inject_fused_ = nullptr;
  xn_half_ = true;
  xn_q8_ready_ = {};
  xn_q8_skipped_ = false;
  q8t_src_ = nullptr;
  half_src_ = nullptr;

  bool all_deferred = false;

  for (std::uint32_t t0 = 0; t0 < n_tokens;) {
    std::uint32_t len = std::min(strip, n_tokens - t0);
    if (n_tokens - t0 > strip && n_tokens - (t0 + strip) < 96) {
      len = n_tokens - t0;
    }
    float* res_t = advance_res(t0);
    float* inj_t = s_.inject + static_cast<std::size_t>(t0) * 4 * in_inject_parts;
    bool strip_inject_done = false;

    if (moe_now) {
      const auto* down_base = reinterpret_cast<const __half*>(s_.down_e);
      const auto* down_t =
          moe_indexed ? down_base
                      : down_base + static_cast<std::size_t>(t0) * used * H;
      const auto* slot_t =
          moe_indexed ? s_.rows_slot + static_cast<std::size_t>(t0) * used
                      : nullptr;
      const float* weights_t = s_.weights + static_cast<std::size_t>(t0) * used;
      const float* shexp_t = advance_row(s_.shexp_out, shexp_half, t0, H);
      const float* gate_t =
          s_.router + c.num_experts +
          static_cast<std::size_t>(t0) * (c.num_experts + 1);
      const float* prior_out_t =
          deferred ? advance_row(s_.block_out, block_half, t0, H) : nullptr;
      const float* prior_w_t =
          deferred ? s_.hc_defer_w + static_cast<std::size_t>(t0) * 4 : nullptr;
      const float* fused_w = deferred ? fused_w_cand : nullptr;
      if (!HcCombineMoeF16(res_t, down_t, weights_t, shexp_t, gate_t,
                           c.num_experts + 1, used, inj_t, in_inject_parts,
                           gamma, s_.xn_half, s_.xn_q8t, len, H, c.hc_count,
                           c.rms_eps, stream_, prior_out_t, prior_w_t, inj_t,
                           fused_w, slot_t, shexp_half, res_bf16_,
                           deferred ? block_half : HcRow::F32, nt_res)) {
        AssignError(error_msg, "stripped HcCombineMoeF16 failed");
        return false;
      }
      strip_inject_done = (fused_w != nullptr);
    } else {
      const auto cur_block_half = deferred ? HcRow::F32 : block_half;
      if (deferred) {
        HcApplyDeferred(res_t, advance_row(s_.block_out, block_half, t0, H),
                        s_.hc_defer_w + static_cast<std::size_t>(t0) * 4, len,
                        H, stream_, res_bf16_, block_half);
      }
      const bool defer_now = defer && c.hc_count == 4;
      const float* block_t = advance_row(s_.block_out, cur_block_half, t0, H);
      float* defer_w_t =
          defer_now ? s_.hc_defer_w + static_cast<std::size_t>(t0) * 4
                    : nullptr;
      const bool ok_def = HcCombineF16(
          res_t, block_t, inj_t, in_inject_parts, gamma, s_.xn_half, s_.xn_q8t,
          len, H, c.hc_count, c.rms_eps, stream_, defer_w_t, inj_t,
          defer_now ? fused_w_cand : nullptr, res_bf16_, cur_block_half);
      all_deferred = ok_def;
      strip_inject_done = ok_def && (fused_w_cand != nullptr);
    }

    if (!HcDownF16Gemm(m.down.data, s_.xn_q8t,
                       reinterpret_cast<__half*>(s_.hc_gate), len,
                       c.hc_low_rank, hc_dim, stream_)) {
      AssignError(error_msg, "stripped HC down projection failed");
      return false;
    }
    float* mixed_t =
        (half_only || no_f32) ? nullptr : mixed + static_cast<std::size_t>(t0) * H;
    auto* x_half_t =
        static_cast<__half*>(s_.x_half) + static_cast<std::size_t>(t0) * H;
    void* x_q8t_t = skip_q8 ? nullptr
                            : static_cast<std::uint8_t*>(s_.x_q8t) +
                                  Q8TiledBytes(t0, H);
    float* inj_out_t =
        inject != nullptr
            ? inject + static_cast<std::size_t>(t0) * 4 * HcInjectPartsVec4(H)
            : nullptr;
    if (!HcMixF16Gemm(m.up.data, reinterpret_cast<const __half*>(s_.hc_gate),
                      s_.xn_half,
                      fused_inject && !strip_inject_done ? m.inject.f32() : nullptr,
                      mixed_t, x_half_t, x_q8t_t, inj_out_t, len, H,
                      c.hc_low_rank, stream_, extra, t0)) {
      AssignError(error_msg, "stripped HC mix projection failed");
      return false;
    }
    t0 += len;
  }

  if (!moe_now && all_deferred) {
    res_deferred_ = true;
    block_out_half_ = deferred ? HcRow::F32 : block_half;
  }
  if (!skip_q8) {
    q8t_src_ = mixed;
    q8t_rows_ = n_tokens;
    q8t_cols_ = H;
  }
  half_src_ = mixed;
  half_rows_ = n_tokens;
  half_cols_ = H;
  half_bf16_ = false;
  inject_parts_ = fused_inject ? HcInjectPartsVec4(H) : 1;
  return true;
}


bool Executor::PleFetch(Session& session, std::span<const std::int32_t> tokens,
                        bool speculative, std::string* error_msg) const {
  if (ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  // Rows a previous pass prefetched are ready by the PLE layer; any others
  // are read now, and that layer waits for them.
  ple_cold_ = true;
  if ((prefetch_.pending || prefetch_.ready) && !speculative &&
      session.ngram_ == prefetch_.before) {
    // A cache checkpoint or another step budget can end this chunk before
    // or after the hinted one. Rows are per token, so a common prefix still
    // serves every token both cover.
    const auto shared = static_cast<std::size_t>(
        std::ranges::mismatch(tokens, prefetch_.tokens).in1 - tokens.begin());
    if (shared == tokens.size() || shared == prefetch_.tokens.size()) {
      prefetch_.claimed = shared;
      ple_pending_ = true;
      if (shared == prefetch_.tokens.size()) {
        session.ngram_ = prefetch_.after;
      } else {
        HashNgramRows(
            c, session.ngram_, tokens,
            std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
      }
      if (shared == tokens.size()) {
        ple_cold_ = false;
        return true;
      }
      // Only one table read runs at a time: finish the prefetch, which had a
      // whole chunk to complete, then read the rows past it.
      FinishPrefetch();
      const auto rest = tokens.subspan(shared);
      const auto rows = rest.size() * c.ple_heads;
      HashNgramRows(c, session.ngram_, rest,
                    std::span<std::uint32_t>(host_rows_.data(), rows));
      const NgramGatherOwner owner{rows, &session.ngram_counters_};
      prefetch_.tail = ngram_->StartRead(
          std::span<const std::uint32_t>(host_rows_.data(), rows),
          std::span<float>(host_emb_ + shared * c.PleEmbeddingDim(),
                           rest.size() * c.PleEmbeddingDim()),
          std::span(&owner, 1));
      if (!prefetch_.tail) {
        prefetch_.claimed = 0;
        prefetch_.ready = false;
        ple_pending_ = false;
        AssignError(error_msg, "n-gram table read could not start");
      }
      return prefetch_.tail;
    }
  }
  FinishPrefetch();
  // Only proper prefixes need snapshots; the full batch keeps its live state.
  if (speculative && session.tree_active_ && n <= kVecBatch) {
    const NgramHistory base_ng = session.ngram_;
    for (std::uint32_t i = 0; i < n; ++i) {
      NgramHistory cur = (i == 0) ? base_ng : session.tree_ngrams_[session.tree_parents_[i]];
      HashNgramRows(c, cur, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      session.tree_ngrams_[i] = cur;
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = cur;
      }
    }
    session.ngram_ = session.tree_ngrams_[n - 1];
  } else if (speculative) {
    for (std::uint32_t i = 0; i < n; ++i) {
      HashNgramRows(c, session.ngram_, tokens.subspan(i, 1),
                    std::span<std::uint32_t>(
                        host_rows_.data() + i * c.ple_heads, c.ple_heads));
      if (i + 1 < n) {
        session.ngram_snapshots_[i] = session.ngram_;
      }
    }
  } else {
    HashNgramRows(c, session.ngram_, tokens,
                  std::span<std::uint32_t>(host_rows_.data(), n * c.ple_heads));
  }
  if (ple_vram_) {
    std::copy_n(host_rows_.data(), static_cast<std::size_t>(n) * c.ple_heads,
                ple_rows_host_);
    session.ngram_counters_.RecordVramHits(
        static_cast<std::uint64_t>(n) * c.ple_heads);
    ple_pending_ = false;
    return true;
  }
  const NgramGatherOwner owner{n * c.ple_heads, &session.ngram_counters_};
  ple_pending_ = ngram_->StartRead(
      std::span<const std::uint32_t>(host_rows_.data(), n * c.ple_heads),
      std::span<float>(host_emb_,
                       static_cast<std::size_t>(n) * c.PleEmbeddingDim()),
      std::span(&owner, 1));
  if (!ple_pending_) {
    AssignError(error_msg, "n-gram table read could not start");
  }
  return ple_pending_;
}

bool Executor::WaitPle(std::string* error_msg) const {
  bool ok = ple_pending_;
  if (ok && prefetch_.claimed != 0) {
    FinishPrefetch();
    ok = prefetch_.ready;
    if (ok) {
      std::copy_n(prefetch_.rows.data(),
                  prefetch_.claimed * config().PleEmbeddingDim(), host_emb_);
    }
    if (prefetch_.tail)
      ok = ngram_->WaitRead() && ok;
    prefetch_.ready = false;
    prefetch_.claimed = 0;
    prefetch_.tail = false;
  } else if (ok) {
    ok = ngram_->WaitRead();
  }
  ple_pending_ = false;
  if (!ok) {
    AssignError(error_msg, "n-gram table read failed");
  }
  return ok;
}

void Executor::PrefetchPle(const Session& session,
                           std::span<const std::int32_t> next) const {
  if (ple_vram_) return;
  const Config& c = config();
  if (ple_pending_ || prefetch_.pending || next.empty() ||
      next.size() > options_.max_batch) {
    return;
  }
  // Hashed from the history after this batch, which PleFetch already
  // advanced; the session keeps it until the next batch claims the rows.
  prefetch_.ready = false;
  prefetch_.before = session.ngram_;
  prefetch_.after = session.ngram_;
  const std::span<std::uint32_t> rows(host_rows_.data(),
                                      next.size() * c.ple_heads);
  HashNgramRows(c, prefetch_.after, next, rows);
  prefetch_.tokens.assign(next.begin(), next.end());
  const std::size_t count = next.size() * c.PleEmbeddingDim();
  if (prefetch_.rows.size() < count) {
    prefetch_.rows.resize(count);
  }
  const NgramGatherOwner owner{rows.size(), &session.ngram_counters_};
  prefetch_.pending =
      ngram_->StartRead(rows, std::span<float>(prefetch_.rows.data(), count),
                        std::span(&owner, 1));
}

void Executor::FinishPrefetch() const {
  if (prefetch_.pending) {
    prefetch_.ready = ngram_->WaitRead();
    prefetch_.pending = false;
  }
}

bool Executor::Ple(const DeviceLayer& l, Session& session, std::uint32_t n,
                   float* res, bool speculative, std::string* error_msg,
                   bool embeddings_ready,
                   std::span<PrefillCheckpoint* const> checkpoints) const {
  const Config& c = config();
  if (ple_vram_) {
    if (!embeddings_ready) {
      PleGather(ple_table_dev_, ple_rows_dev_, s_.ple_emb, n * c.ple_heads,
                c.ple_head_dim, ple_table_kind_, stream_);
    }
  } else {
    if (!embeddings_ready && !WaitPle(error_msg)) {
      return false;
    }
    if (!embeddings_ready && !prefetch_next_.empty()) {
      // A decode between layer groups first finishes the table read in
      // flight, so a pass that yields starts this one after its first decode
      // round (RunLayerHook); it still has most of the pass to complete.
      if (hook_ && prefill_phase) {
        prefetch_deferred_ = true;
      } else {
        PrefetchPle(session, prefetch_next_);
        prefetch_next_ = {};
      }
    }
  }
  const std::uint32_t hc_dim = c.HcDim();
  Q8Input emb;
  if (!Quantize(s_.ple_emb, n, c.PleEmbeddingDim(), &emb, error_msg) ||
      !Dense(l.ple_key, emb, s_.ple_key, error_msg) ||
      !Dense(l.ple_value, emb, s_.ple_value, error_msg)) {
    return false;
  }
  RmsNormRows(s_.ple_key, l.ple_norm_key.f32(), s_.ple_key, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  RmsNormRows(res, l.ple_norm_query.f32(), s_.ple_query, n, hc_dim, c.hc_count,
              c.rms_eps, stream_);
  PleGate(s_.ple_key, s_.ple_query, s_.ple_value, s_.ple_gated, n,
          c.hidden_size, c.hc_count, stream_);
  RmsNormRows(s_.ple_gated, l.ple_norm_conv.f32(), s_.ple_norm, n, hc_dim,
              c.hc_count, c.rms_eps, stream_);
  for (const auto* checkpoint : checkpoints)
    HistoryPrefix(s_.ple_norm, hc_dim, session.ple_history_,
                  checkpoint->state->ple_history_, checkpoint->tokens, hc_dim,
                  c.PleConvHistory(), stream_);
  const bool save_tree_ple = (tree_words_ != nullptr && s_.tree_ple_hist_before != nullptr &&
                              s_.tree_ple_in != nullptr && n <= kVecBatch);
  PleConv(s_.ple_norm, l.ple_conv1d.f32(), session.ple_history_,
          s_.ple_history_scratch, s_.ple_conv,
          speculative ? session.ple_snapshots_ : RollbackRows{}, n, hc_dim,
          c.ple_conv_kernel, c.ple_ngram_size, stream_, tree_words_,
          save_tree_ple ? s_.tree_ple_hist_before : nullptr,
          save_tree_ple ? s_.tree_ple_in : nullptr);
  PleInject(res, s_.ple_gated, s_.ple_conv,
            static_cast<std::size_t>(n) * hc_dim, stream_);
  return true;
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output,
                               GdnCheckpoint checkpoint) const {
  const ext::qwen::qwen4::LinearAttentionArgs args{
      s, n_tokens, speculative, projections_ready, project_output, checkpoint};
  return stages_->LinearAttention(StageCtx(&l, n_tokens, error_msg), args, x,
                                  out);
}

bool Executor::DefaultLinearAttention(const DeviceLayer& l,
                                      Session::LinearState& s, const float* x,
                                      float* out, std::uint32_t n_tokens,
                                      bool speculative, std::string* error_msg,
                                      bool projections_ready,
                                      bool project_output,
                                      GdnCheckpoint checkpoint) const {
  const Config& c = config();
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  bool convolved = false;
  hipEvent_t z_ready = nullptr;
  // Until GatedDeltaNet queues its wait for the Z rows, every exit orders
  // the main stream after them: the side stream still writes s_.qkvz.
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event = nullptr;
    ~ZJoin() {
      if (event != nullptr)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};
  static const bool gdn_sp_env = [] {
    const char* v = std::getenv("GUFO_SUBPROF");
    return v != nullptr && v[0] == '1';
  }();
  static int gdn_sp_cnt = 0;
  const bool gdn_sp = gdn_sp_env && n_tokens >= 4096 && (gdn_sp_cnt++ % 30 == 0);
  hipEvent_t ge[5]{};
  if (gdn_sp) { for (auto& e : ge) (void)hipEventCreate(&e); (void)hipEventRecord(ge[0], stream_); }
  const __half* qkv_half = nullptr;
  const __half* z_half = nullptr;
  bool conv_half = false;
  if (!l.ssm_in.empty()) {
    const std::uint32_t value_dim = c.SsmValueDim();
    if (!projections_ready && !speculative &&
        CanUseHipBlasLtGdnIn(l, n_tokens)) {
      const std::uint32_t H = c.hidden_size;
      const bool has_f16_cache = (l.ssm_in.f16_merged_data != nullptr);
      if (!EnsureMoeBlasLtScratch(error_msg) ||
          (!has_f16_cache &&
           !EnsureDenseBlasLtScratch(static_cast<std::size_t>(channels) * H, 0,
                                     error_msg))) {
        return false;
      }
      PrepareHalfInput(x, n_tokens, H);
      const auto* x_half = static_cast<const __half*>(s_.x_half);
      auto* qkv_h = reinterpret_cast<__half*>(s_.qkvz);
      auto* z_h = qkv_h + static_cast<std::size_t>(n_tokens) * channels;
      if (has_f16_cache) {
        const auto* w_qkv = static_cast<const __half*>(l.ssm_in.f16_merged_data);
        const auto* w_z = w_qkv + static_cast<std::size_t>(channels) * H;
        if (!blaslt_->GemmF16Pair(w_qkv, w_z, x_half, qkv_h, z_h,
                                  static_cast<int>(channels),
                                  static_cast<int>(value_dim),
                                  static_cast<int>(n_tokens),
                                  static_cast<int>(H), error_msg)) {
          return false;
        }
      } else {
        const int gt = static_cast<int>(l.ssm_in.type);
        if (!DequantRowsToF16(l.ssm_in.data, gt, dense_w_buf_, channels, H,
                              stream_)) {
          AssignError(error_msg, "SSM in QKV F16 dequant failed");
          return false;
        }
        const bool qkv_lora_merged =
            (l.ssm_in.lora == nullptr) ||
            MergeLoraIntoF16Weight(*l.ssm_in.lora, dense_w_buf_, 0, channels, H,
                                   blas_);
        if (!blaslt_->GemmF16(dense_w_buf_, x_half, qkv_h,
                              static_cast<int>(channels),
                              static_cast<int>(n_tokens), static_cast<int>(H),
                              error_msg)) {
          return false;
        }
        const auto* z_src =
            static_cast<const std::uint8_t*>(l.ssm_in.data) +
            static_cast<std::size_t>(channels) * QuantRowBytes(l.ssm_in.type, H);
        if (!DequantRowsToF16(z_src, gt, dense_w_buf_, value_dim, H, stream_)) {
          AssignError(error_msg, "SSM in Z F16 dequant failed");
          return false;
        }
        const bool z_lora_merged =
            (l.ssm_in.lora == nullptr) ||
            MergeLoraIntoF16Weight(*l.ssm_in.lora, dense_w_buf_, channels,
                                   value_dim, H, blas_);
        if (!blaslt_->GemmF16(dense_w_buf_, x_half, z_h,
                              static_cast<int>(value_dim),
                              static_cast<int>(n_tokens), static_cast<int>(H),
                              error_msg)) {
          return false;
        }
        if (!(qkv_lora_merged && z_lora_merged)) {
          ApplyLora(l.ssm_in, x_half, LoraFmt::kF16, H, qkv_h, LoraFmt::kF16,
                    channels, n_tokens, z_h, value_dim, channels);
        }
      }
      qkv_half = qkv_h;
      z_half = z_h;
      qkv = s_.qkvz;
      z = s_.qkvz;
      qkv_stride = channels;
      z_stride = value_dim;
    } else if (!projections_ready && !speculative && l.ssm_in.lora == nullptr &&
        WidePrefill(n_tokens) && n_tokens <= options_.max_batch &&
        DenseF16Route(l.ssm_in, n_tokens)) {
      PrepareHalfInput(x, n_tokens, l.ssm_in.cols);
      static const bool conv_f16_env = [] {
        const char* v = std::getenv("GUFO_SSM_CONV_F16");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
      }();
      static const bool split_z_env = [] {
        const char* v = std::getenv("GUFO_SSM_SPLIT_Z");
        return v != nullptr && v[0] == '1';
      }();
      const bool use_conv_half =
          conv_f16_env && MatrixRows(n_tokens) && c.ssm_head_dim == 128 &&
          value_dim <= channels;
      const bool use_split_z = !use_conv_half || split_z_env;
      convolved = DenseF16SsmGemm(
          l.ssm_in.data, static_cast<const __half*>(s_.x_half),
          l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch, n_tokens,
          l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel, stream_,
          [&] {
            PassCheckpoints rows;
            rows.count = checkpoint.count;
            for (std::uint32_t i = 0; i < checkpoint.count; ++i)
              rows.tokens[i] = checkpoint.tokens[i];
            return rows;
          }(),
          use_split_z ? side_stream_ : nullptr,
          use_split_z ? side_start_ : nullptr, use_conv_half);
      if (convolved && use_conv_half) {
        conv_half = true;
        z_half = reinterpret_cast<const __half*>(s_.conv_scratch) +
                 static_cast<std::size_t>(n_tokens) * channels;
      }
      if (convolved && use_split_z) {
        if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
                   error_msg)) {
          (void)hipStreamSynchronize(side_stream_);
          return false;
        }
        z_ready = side_done_;
        z_join.event = side_done_;
      }
    }
    if (qkv_half == nullptr) {
      if (!projections_ready && !convolved &&
          !Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg)) {
        return false;
      }
      qkv = s_.qkvz;
      z = s_.qkvz + channels;
      qkv_stride = l.ssm_in.rows;
      z_stride = conv_half ? value_dim : l.ssm_in.rows;
    }
  } else if (!projections_ready) {
    if (l.ssm_qkv.format_state != nullptr || l.ssm_gate.format_state != nullptr)
        [[unlikely]] {
      const ext::qwen::qwen4::LinearJob jobs[] = {{ToTensor(l.ssm_qkv), s_.qkv},
                                                  {ToTensor(l.ssm_gate), s_.z}};
      if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
        return false;
    } else {
      Q8Input xq;
      if (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
          !Dense(l.ssm_qkv, xq, s_.qkv, error_msg) ||
          !Dense(l.ssm_gate, xq, s_.z, error_msg)) {
        return false;
      }
    }
  }
  if (project_output)
    Prefetch(n_tokens, &l.hc_ffn.down, kPrefetchMixerBytes, &l.ssm_out,
             kPrefetchOutputBytes);
  // GatedDeltaNet runs a decode pass's alpha/beta projection itself, inside
  // its fused launch where it has one.
  if (gdn_sp) (void)hipEventRecord(ge[1], stream_);
  GdnAlphaBeta alpha_beta;
  if (!projections_ready) {
    const auto& w = l.ssm_alpha_beta;
    if (w.format_state == nullptr && !MatrixRows(n_tokens) &&
        w.rows == 2 * c.ssm_num_v_heads &&
        (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
         w.type == GgmlType::kBF16)) {
      alpha_beta = {w.data, SmallType(w.type), x, s_.alpha_beta, w.cols};
    } else if (!Dense(w, x, s_.alpha_beta, n_tokens, error_msg)) {
      return false;
    }
  }
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  const bool tiled = MatrixRows(n_tokens) &&
                     l.ssm_out.type == GgmlType::kQ8_0 &&
                     n_tokens <= options_.max_batch;
  const bool blaslt_ssm_out =
      project_output && CanUseHipBlasLtSsmOut(l, n_tokens);
  const bool half_output =
      blaslt_ssm_out ||
      (tiled && ((l.ssm_out.rows == 2560 && l.ssm_out.cols == 6144) ||
                 (l.ssm_out.rows == 2048 && l.ssm_out.cols == 4096)));
  const bool tiled_q8 = tiled && !half_output && l.ssm_out.lora == nullptr;
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  const std::uint32_t half_stride =
      half_output && !blaslt_ssm_out && n_tokens >= 1024 ? l.ssm_out.cols + 32
                                                         : 0;
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const std::uint32_t value_dim = c.SsmValueDim();
  const bool out_q8_1 = project_output && !tiled && !MatrixRows(n_tokens) &&
                        c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  if (gdn_sp) (void)hipEventRecord(ge[2], stream_);
  bool gdn_panel = false;
  const bool gdn_can_panel =
      blaslt_ssm_out && n_tokens >= 4096 && n_tokens <= options_.max_batch &&
      blaslt_->CanBlockOutput(l.ssm_out.f16_merged_data, n_tokens);
  if (!GatedDeltaNet(qkv, qkv_stride, z, z_stride, s_.alpha_beta,
                     l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                     l.ssm_norm.f32(), s.conv_state, s_.conv_scratch, s_.qn,
                     s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
                     tiled_q8 ? s_.x_q8t : nullptr,
                     speculative ? s.state_snapshots : RollbackRows{},
                     speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
                     c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
                     c.ssm_conv_kernel, MatrixRows(n_tokens) && !speculative,
                     convolved, c.rms_eps, stream_, out_half, checkpoint,
                     half_stride, out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready,
                     n_tokens <= kVecBatch ? gdn_fused_state_ : nullptr,
                     alpha_beta, PendingFor(s), qkv_half, z_half, conv_half,
                     gdn_can_panel ? &gdn_panel : nullptr)) {
    AssignError(error_msg, "DeltaNet launch failed");
    return false;
  }
  z_join.event = nullptr;  // GatedDeltaNet waited for the Z rows
  if (gdn_sp) (void)hipEventRecord(ge[3], stream_);
  struct GdnSpReport {
    bool active; hipStream_t s; hipEvent_t* e; std::uint32_t n; bool bl;
    ~GdnSpReport() {
      if (!active) return;
      (void)hipEventRecord(e[4], s); (void)hipEventSynchronize(e[4]);
      float a=0,b=0,c=0,d=0;
      (void)hipEventElapsedTime(&a, e[0], e[1]);
      (void)hipEventElapsedTime(&b, e[1], e[2]);
      (void)hipEventElapsedTime(&c, e[2], e[3]);
      (void)hipEventElapsedTime(&d, e[3], e[4]);
      std::fprintf(stderr, "[GDN_SUBPROF] n=%u blaslt=%d | ssm_in=%.2f ab=%.2f scan=%.2f ssm_out=%.2f | sum=%.2fms (30x=%.0fms)\n",
                   n, bl ? 1 : 0, a, b, c, d, a+b+c+d, 30.0f*(a+b+c+d));
      for (int i=0;i<5;++i) (void)hipEventDestroy(e[i]);
    }
  } gdn_sp_rep{gdn_sp, stream_, ge, n_tokens, qkv_half != nullptr};
  if (!project_output) {
    return true;
  }
  if (blaslt_ssm_out) {
    if (!EnsureMoeBlasLtScratch(error_msg)) return false;
    const __half* w_f16 = static_cast<const __half*>(l.ssm_out.f16_merged_data);
    bool ssm_out_merged = true;
    if (w_f16 == nullptr) {
      if (!DequantRowsToF16(l.ssm_out.data, static_cast<int>(l.ssm_out.type),
                            moe_w_buf_[0], l.ssm_out.rows, l.ssm_out.cols,
                            stream_)) {
        AssignError(error_msg, "SSM out F16 dequant failed");
        return false;
      }
      ssm_out_merged =
          (l.ssm_out.lora == nullptr) ||
          MergeLoraIntoF16Weight(*l.ssm_out.lora, moe_w_buf_[0], 0,
                                 l.ssm_out.rows, l.ssm_out.cols, blas_);
      w_f16 = moe_w_buf_[0];
    }
    const bool carry_output = ssm_out_merged && out == s_.block_out && prefill_phase && !capturing_ && wide_mixer_ &&
        !prompt_split_active_ && !hook_ && n_tokens >= 512 &&
        n_tokens <= options_.max_batch && config().hc_count == 4 &&
        config().hidden_size == 2048;
    auto* tmp_f16 = reinterpret_cast<__half*>(carry_output ? out : s_.down_e);
    if (!blaslt_->GemmF16(
            w_f16, out_half, tmp_f16, static_cast<int>(l.ssm_out.rows),
            static_cast<int>(n_tokens), static_cast<int>(l.ssm_out.cols),
            error_msg, gdn_panel)) {
      return false;
    }
    if (carry_output) {
      block_out_half_ = HcRow::F16;
      return true;
    }
    WidenF16ToF32(tmp_f16, out,
                  static_cast<std::size_t>(n_tokens) * l.ssm_out.rows, stream_);
    if (!ssm_out_merged) {
      ApplyLora(l.ssm_out, out_half, LoraFmt::kF16, l.ssm_out.cols, out,
                LoraFmt::kF32, l.ssm_out.rows, n_tokens);
    }
    return true;
  }
  if (half_output) {
    const bool write_half =
        prefill_phase && !speculative && !capturing_ && wide_mixer_ &&
        n_tokens >= 96 && out == s_.block_out && c.hc_count == 4 &&
        l.ssm_out.rows == 2048 && l.ssm_out.cols == 4096;
    if (!DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                      l.ssm_out.cols, stream_, half_stride, write_half)) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    if (l.ssm_out.lora != nullptr) {
      ApplyLora(l.ssm_out, out_half, LoraFmt::kF16,
                half_stride != 0 ? half_stride : l.ssm_out.cols, out,
                write_half ? LoraFmt::kBF16 : LoraFmt::kF32, l.ssm_out.rows,
                n_tokens);
    }
    if (write_half) block_out_half_ = HcRow::BF16;
    return true;
  }
  if (tiled_q8) {
    q8t_src_ = nullptr;
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  if (out_q8_1) {
    return Dense(l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  }
  return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output,
                         PassCheckpoints checkpoints) const {
  const ext::qwen::qwen4::AttentionArgs args{s,
                                             n_tokens,
                                             pos,
                                             first_block,
                                             start_pos,
                                             pool_grid,
                                             max_context,
                                             sparse,
                                             last_only,
                                             projections_ready,
                                             project_output,
                                             checkpoints};
  return stages_->Attention(StageCtx(&l, n_tokens, error_msg), args, x, out);
}

bool Executor::DefaultAttention(
    const DeviceLayer& l, Session::AttentionState& s, const float* x,
    float* out, std::uint32_t n_tokens, const std::uint32_t* pos,
    const std::uint32_t* first_block, std::uint32_t start_pos,
    std::uint32_t pool_grid, std::uint32_t max_context, bool sparse,
    std::string* error_msg, bool last_only, bool projections_ready,
    bool project_output, PassCheckpoints checkpoints) const {
  const Config& c = config();
  const std::uint32_t kv_row = c.AttentionKvDim();
  const std::uint32_t index_capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  static const bool qsa_sp_env = [] {
    const char* v = std::getenv("GUFO_SUBPROF");
    return v != nullptr && v[0] == '1';
  }();
  static int qsa_sp_cnt = 0;
  const bool qsa_sp = qsa_sp_env && n_tokens >= 4096 && (qsa_sp_cnt++ % 10 == 0);
  hipEvent_t qe[5]{};
  if (qsa_sp) { for (auto& e : qe) (void)hipEventCreate(&e); (void)hipEventRecord(qe[0], stream_); }
  // PR #2088: launch fused decode indexer on side_stream_ beside Q/K/V
  // projections when decode_overlap_ is active (and allow pre-projected rows
  // up to kVecBatch to use fused indexer too).
  const auto small = [](const DeviceTensor& w) {
    return w.format_state == nullptr &&
           (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
            w.type == GgmlType::kBF16);
  };
  const bool fused_indexer =
      sparse && s.index_k != nullptr && n_tokens <= kVecBatch &&
      !MatrixRows(n_tokens) && small(l.indexer_k) && small(l.indexer_q) &&
      l.indexer_k.type == l.indexer_q.type &&
      l.indexer_k.rows == c.indexer_head_dim &&
      l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim &&
      l.indexer_k.cols == l.indexer_q.cols;
  const auto launch_indexer = [&](hipStream_t stream) {
    return IndexerDecodeFused({.wk = l.indexer_k.data,
                               .wq = l.indexer_q.data,
                               .type = SmallType(l.indexer_k.type),
                               .x = x,
                               .k = l.indexer_k.cols,
                               .ik = s_.ik,
                               .iq = s_.iq,
                               .ring = s.index_k,
                               .q_gamma = l.indexer_q_norm.f32(),
                               .k_gamma = l.indexer_k_norm.f32(),
                               .blocks = s.block_k,
                               .first_block = first_block,
                               .start_pos = pos,
                               .n_tokens = n_tokens,
                               .heads = c.indexer_heads,
                               .dim = c.indexer_head_dim,
                               .ratio = c.compress_ratio,
                               .rotary_dim = c.rotary_dim,
                               .theta = c.rope_theta,
                               .eps = c.rms_eps,
                               .capacity = index_capacity,
                               .pool_blocks = pool_grid,
                               .rope = s.rope,
                               .yarn = yarn_,
                               .state = indexer_fused_state_,
                               .tree = tree_words_},
                              stream);
  };
  bool indexed = false;
  bool indexer_side = false;
  if (fused_indexer && decode_overlap_ && !projections_ready &&
      stream_ != side_stream_) {
    if (!Check(hipEventRecord(side_start_, stream_), "indexer fork",
               error_msg) ||
        !Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
               "indexer fork wait", error_msg))
      return false;
    indexed = launch_indexer(side_stream_);
    if (!Check(hipEventRecord(side_done_, side_stream_), "indexer join",
               error_msg)) {
      (void)hipStreamSynchronize(side_stream_);
      return false;
    }
    indexer_side = true;
  }
  bool prepared = false;
  if (!l.attn_qkv.empty()) {
    const bool fused_projection =
        !projections_ready && l.attn_qkv.lora == nullptr &&
        !CanUseHipBlasLtAttnQkv(l, n_tokens) && WidePrefill(n_tokens) &&
        n_tokens <= options_.max_batch && DenseF16Route(l.attn_qkv, n_tokens) &&
        l.attn_qkv.rows == (2 * c.num_heads + 4) * 256 &&
        l.attn_qkv.cols == c.hidden_size &&
        (c.num_heads == 24 || c.num_heads == 16) && c.num_kv_heads == 2 &&
        c.head_dim == 256 && c.rotary_dim == 64;
    if (fused_projection) {
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
      prepared = AttentionF16Gemm(
          l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
          l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
          s.k_cache, s.v_cache, n_tokens, pos, c.rope_theta, c.rms_eps,
          c.num_heads, c.hidden_size, stream_, s.rope, yarn_);
      if (!prepared) {
        AssignError(error_msg, "fused attention projection failed");
        return false;
      }
    } else if (!projections_ready && CanUseHipBlasLtAttnQkv(l, n_tokens)) {
      const __half* w_f16 = static_cast<const __half*>(l.attn_qkv.f16_merged_data);
      if (!EnsureMoeBlasLtScratch(error_msg) ||
          (w_f16 == nullptr &&
           !EnsureDenseBlasLtScratch(
               static_cast<std::size_t>(l.attn_qkv.rows) * l.attn_qkv.cols, 0,
               error_msg))) {
        return false;
      }
      PrepareHalfInput(x, n_tokens, l.attn_qkv.cols);
      bool qkv_merged = true;
      if (w_f16 == nullptr) {
        if (!DequantRowsToF16(l.attn_qkv.data, static_cast<int>(l.attn_qkv.type),
                              dense_w_buf_, l.attn_qkv.rows, l.attn_qkv.cols,
                              stream_)) {
          AssignError(error_msg, "Attn QKV F16 dequant failed");
          return false;
        }
        qkv_merged =
            (l.attn_qkv.lora == nullptr) ||
            MergeLoraIntoF16Weight(*l.attn_qkv.lora, dense_w_buf_, 0,
                                   l.attn_qkv.rows, l.attn_qkv.cols, blas_);
        w_f16 = dense_w_buf_;
      }
      auto* qg_half = reinterpret_cast<__half*>(s_.qg);
      if (!blaslt_->GemmF16(w_f16, static_cast<const __half*>(s_.x_half),
                            qg_half, static_cast<int>(l.attn_qkv.rows),
                            static_cast<int>(n_tokens),
                            static_cast<int>(l.attn_qkv.cols), error_msg)) {
        return false;
      }
      if (!qkv_merged) {
        ApplyLora(l.attn_qkv, s_.x_half, LoraFmt::kF16, l.attn_qkv.cols,
                  qg_half, LoraFmt::kF16, l.attn_qkv.rows, n_tokens);
      }
      prepared = PrepareAttentionF16(
          qg_half, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase, yarn_, tree_words_);
      if (!prepared) {
        AssignError(error_msg, "PrepareAttentionF16 failed");
        return false;
      }
    } else {
      if (!projections_ready &&
          !Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg)) {
        return false;
      }
      prepared = PrepareAttention(
          s_.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
          s_.q, s_.attn_gate, s.k_cache, s.v_cache, n_tokens, c.num_heads,
          c.num_kv_heads, c.head_dim, c.rotary_dim, pos, c.rope_theta,
          c.rms_eps, stream_, s.rope, prefill_phase, yarn_, tree_words_);
      if (!prepared) {
        UnpackQGate(s_.qg, l.attn_qkv.rows, s_.q, s_.attn_gate, s_.k, s_.v,
                    n_tokens, c.num_heads, c.head_dim, kv_row, stream_);
      }
    }
  } else if (!projections_ready && (l.attn_q.format_state != nullptr ||
                                    l.attn_k.format_state != nullptr ||
                                    l.attn_v.format_state != nullptr))
      [[unlikely]] {
    const ext::qwen::qwen4::LinearJob jobs[] = {{ToTensor(l.attn_q), s_.qg},
                                                {ToTensor(l.attn_k), s_.k},
                                                {ToTensor(l.attn_v), s_.v}};
    if (!StageGroup(jobs, {x, n_tokens, 1, nullptr}, n_tokens, error_msg))
      return false;
    UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
  } else {
    Q8Input xq;
    if (!projections_ready &&
        (!Quantize(x, n_tokens, c.hidden_size, &xq, error_msg) ||
         !Dense(l.attn_q, xq, s_.qg, error_msg) ||
         !Dense(l.attn_k, xq, s_.k, error_msg) ||
         !Dense(l.attn_v, xq, s_.v, error_msg))) {
      return false;
    }
    UnpackQGate(s_.qg, 2 * c.AttentionQDim(), s_.q, s_.attn_gate, nullptr,
                nullptr, n_tokens, c.num_heads, c.head_dim, 0, stream_);
  }
  if (project_output && !sparse)
    Prefetch(n_tokens, &l.hc_ffn.down, kPrefetchMixerBytes, &l.attn_out,
             kPrefetchOutputBytes);
  if (!prepared) {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_, tree_words_);
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_, tree_words_);
    StoreKv(s_.k, s.k_cache, n_tokens, kv_row, pos, stream_);
    StoreKv(s_.v, s.v_cache, n_tokens, kv_row, pos, stream_);
  }

  if (qsa_sp) (void)hipEventRecord(qe[1], stream_);
  if (fused_indexer && !indexer_side)
    indexed = launch_indexer(stream_);
  if (indexer_side && !Check(hipStreamWaitEvent(stream_, side_done_, 0),
                             "indexer join wait", error_msg)) {
    if (!capturing_)
      (void)hipStreamSynchronize(side_stream_);
    return false;
  }
  // Raw keys survive only until pooling. The ring holds the initial
  // pre-budget backlog and a batch, independently for trunk and predictor.
  if (s.index_k != nullptr && !indexed) {
    if (!(projections_ready
              ? DenseBatch(l.indexer_k, x, s_.ik, n_tokens, error_msg)
              : Dense(l.indexer_k, x, s_.ik, n_tokens, error_msg))) {
      return false;
    }
    StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, stream_);
    // Before the budget nothing reads the pooled keys yet; pooling them now
    // gives the arithmetic of the deferred pool (same rows, same kernel).
    if (!sparse)
      PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k,
                        first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                        c.indexer_head_dim, c.rotary_dim, c.rope_theta,
                        c.rms_eps, index_capacity, stream_, s.rope, yarn_);
  }
  const std::uint32_t* mask = nullptr;
  if (sparse) {
    if (!indexed) {
      if (!Dense(l.indexer_q, x, s_.iq, n_tokens, error_msg)) {
        return false;
      }
      RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                  n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                  stream_);
      Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
           pos, c.rope_theta, stream_, s.rope, yarn_, tree_words_);
      PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k,
                        first_block, pos, n_tokens, pool_grid, c.compress_ratio,
                        c.indexer_head_dim, c.rotary_dim, c.rope_theta,
                        c.rms_eps, index_capacity, stream_, s.rope, yarn_);
    }
    // Align score rows to full cache lines. The selector still considers
    // only complete causal blocks, so padding cannot change the ranking.
    // Wide prefill is never captured: compact score rows to the populated
    // context. Graphs retain the maximum stride for replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; rounding down to a power of two wasted
    // up to half the bounded scratch and doubled launches above 160K.
    const auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
    // Catch-up consumes only the final attention tile. Cover its masks even
    // when the dense/sparse boundary shifts the four-query sparse groups.
    const auto first_query = last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    for (std::uint32_t t0 = first_query; t0 < n_tokens; t0 += select_chunk) {
      const std::uint32_t n = std::min(select_chunk, n_tokens - t0);
      // Batches wider than kVecBatch are never captured, so the host
      // position bounds the scored range (a replayed graph must cover
      // max_blocks).
      const std::uint32_t live =
          n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
      const bool use_blaslt_sel =
          HipBlasLtSelectEnabled() && !capturing_ && blaslt_ != nullptr &&
          n_tokens >= 256 && live > c.indexer_top_k / c.compress_ratio &&
          c.indexer_heads == 4 && c.indexer_head_dim == 128;
      if (use_blaslt_sel) {
        const std::size_t q_elems =
            static_cast<std::size_t>(n) * c.indexer_heads * c.indexer_head_dim;
        const std::size_t out_elems =
            static_cast<std::size_t>(n) * c.indexer_heads * live;
        if (!EnsureDenseBlasLtScratch(q_elems, out_elems, error_msg))
          return false;
        NarrowActivations(s_.iq + static_cast<std::size_t>(t0) *
                                      c.indexer_heads * c.indexer_head_dim,
                          dense_w_buf_, false, q_elems, stream_);
        if (!blaslt_->GemmF16(s.block_k, dense_w_buf_, dense_out_buf_,
                              static_cast<int>(live),
                              static_cast<int>(n * c.indexer_heads),
                              static_cast<int>(c.indexer_head_dim), error_msg)) {
          return false;
        }
        SelectReduceRelu4AndMark(
            dense_out_buf_,
            s_.mask + static_cast<std::size_t>(t0) * mask_words_, s_.scores, n,
            pos, t0, c.compress_ratio, c.indexer_top_k / c.compress_ratio,
            mask_words_, max_blocks, live, stream_);
      } else {
        SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                                 c.indexer_head_dim,
                     s.block_k,
                     s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                     s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                     c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                     mask_words_, max_blocks, stream_, live);
      }
    }
    mask = s_.mask;
  }
  // Wide batches run the fused WMMA kernel (never inside a graph: the kv
  // extent is a host value), output gate included, skipping the key tiles
  // no query of a block selected; the per-token kernel covers the rest.
  if (qsa_sp) (void)hipEventRecord(qe[2], stream_);
  if (last_only &&
      !Check(hipMemsetAsync(s_.ctx, 0,
                            static_cast<std::size_t>(n_tokens) *
                                c.AttentionQDim() * sizeof(float),
                            stream_),
             "partial attention output initialization", error_msg)) {
    return false;
  }
  // Queries before the token budget always take the dense tiles, also in a
  // batch that crosses it, so each position's key sweep (and its rounding)
  // does not depend on where the prefill chunks fall. The sparse part goes
  // first: it is the launch that can be refused.
  const bool ctx_lt_direct =
      prefill_phase && project_output && !last_only && n_tokens >= 2048 &&
      n_tokens <= options_.max_batch && l.attn_out.cols == 4096 &&
      c.AttentionQDim() == 4096 && l.attn_out.f16_merged_data &&
      !prompt_split_active_ && !hook_ && CanUseHipBlasLtAttnOut(l, n_tokens) &&
      pp::Enabled();
  const bool ctx_out_half =
      ctx_lt_direct ||
      (project_output && MatrixRows(n_tokens) && !last_only &&
       !CanUseHipBlasLtAttnOut(l, n_tokens) &&
       l.attn_out.type == GgmlType::kQ8_0 &&
       l.attn_out.cols == c.AttentionQDim() && l.attn_out.cols % 32 == 0);
  const bool use_blocked_attention =
      ctx_lt_direct && n_tokens >= 4096 && n_tokens <= options_.max_batch &&
      pp::Enabled() &&
      blaslt_->CanBlockOutput(l.attn_out.f16_merged_data, n_tokens);
  const auto attend = [&](std::uint32_t first, std::uint32_t rows, bool last) {
    const std::uint32_t pos = start_pos + first;
    const std::uint32_t dense_rows = mask != nullptr && pos < c.indexer_top_k
                                         ? std::min(rows, c.indexer_top_k - pos)
                                         : 0;
    const auto at = [&](std::uint32_t row) {
      return std::size_t{first + row} * c.AttentionQDim();
    };
    __half* ctx_h = ctx_out_half ? reinterpret_cast<__half*>(s_.ctx) : nullptr;
    return (dense_rows == rows ||
            WmmaCausalAttention(
                s_.q + at(dense_rows), s_.attn_gate + at(dense_rows), s.k_cache,
                s.v_cache,
                mask ? mask + std::size_t{first + dense_rows} * mask_words_
                     : nullptr,
                mask_words_, s_.ctx + at(dense_rows), rows - dense_rows,
                pos + dense_rows, c.num_heads, c.num_kv_heads, c.head_dim,
                c.compress_ratio, stream_, last,
                ctx_h
                    ? (use_blocked_attention ? ctx_h : ctx_h + at(dense_rows))
                    : nullptr,
                use_blocked_attention, first + dense_rows)) &&
           (dense_rows == 0 || (last && dense_rows != rows) ||
            WmmaCausalAttention(
                s_.q + at(0), s_.attn_gate + at(0), s.k_cache, s.v_cache,
                nullptr, mask_words_, s_.ctx + at(0), dense_rows, pos,
                c.num_heads, c.num_kv_heads, c.head_dim, c.compress_ratio,
                stream_, last,
                ctx_h ? (use_blocked_attention ? ctx_h : ctx_h + at(0))
                      : nullptr,
                use_blocked_attention, first));
  };
  const auto project_attn_out = [&]() -> bool {
    if (qsa_sp) (void)hipEventRecord(qe[3], stream_);
    struct QsaSpReport {
      bool active; hipStream_t s; hipEvent_t* e; std::uint32_t n; bool bl;
      ~QsaSpReport() {
        if (!active) return;
        (void)hipEventRecord(e[4], s); (void)hipEventSynchronize(e[4]);
        float a=0,b=0,c=0,d=0;
        (void)hipEventElapsedTime(&a, e[0], e[1]);
        (void)hipEventElapsedTime(&b, e[1], e[2]);
        (void)hipEventElapsedTime(&c, e[2], e[3]);
        (void)hipEventElapsedTime(&d, e[3], e[4]);
        std::fprintf(stderr, "[QSA_SUBPROF] n=%u blaslt=%d | qkv+prep=%.2f idx+sel=%.2f attn=%.2f out=%.2f | sum=%.2fms (10x=%.0fms)\n",
                     n, bl ? 1 : 0, a, b, c, d, a+b+c+d, 10.0f*(a+b+c+d));
        for (int i=0;i<5;++i) (void)hipEventDestroy(e[i]);
      }
    } qsa_sp_rep{qsa_sp, stream_, qe, n_tokens, CanUseHipBlasLtAttnQkv(l, n_tokens)};
    if (!project_output) return true;
    if (CanUseHipBlasLtAttnOut(l, n_tokens)) {
      if (!EnsureMoeBlasLtScratch(error_msg)) return false;
      const std::size_t ctx_elems =
          static_cast<std::size_t>(n_tokens) * l.attn_out.cols;
      auto* ctx_half = reinterpret_cast<__half*>(s_.down_e);
      auto* out_half = ctx_half + ctx_elems;
      if (ctx_lt_direct)
        ctx_half = reinterpret_cast<__half*>(s_.ctx);
      else
        NarrowActivations(s_.ctx, ctx_half, false, ctx_elems, stream_);
      const __half* w_f16 = static_cast<const __half*>(l.attn_out.f16_merged_data);
      bool attn_out_merged = true;
      if (w_f16 == nullptr) {
        if (!DequantRowsToF16(l.attn_out.data, static_cast<int>(l.attn_out.type),
                              moe_w_buf_[0], l.attn_out.rows, l.attn_out.cols,
                              stream_)) {
          AssignError(error_msg, "Attn out F16 dequant failed");
          return false;
        }
        attn_out_merged =
            (l.attn_out.lora == nullptr) ||
            MergeLoraIntoF16Weight(*l.attn_out.lora, moe_w_buf_[0], 0,
                                   l.attn_out.rows, l.attn_out.cols, blas_);
        w_f16 = moe_w_buf_[0];
      }
      const bool carry_output = attn_out_merged && out == s_.block_out && prefill_phase && !capturing_ && wide_mixer_ &&
        !prompt_split_active_ && !hook_ && n_tokens >= 512 &&
        n_tokens <= options_.max_batch && config().hc_count == 4 &&
        config().hidden_size == 2048;
      if (carry_output) out_half = reinterpret_cast<__half*>(out);
      if (!blaslt_->GemmF16(
              w_f16, ctx_half, out_half, static_cast<int>(l.attn_out.rows),
              static_cast<int>(n_tokens), static_cast<int>(l.attn_out.cols),
              error_msg, use_blocked_attention)) {
        return false;
      }
      if (carry_output) {
        block_out_half_ = HcRow::F16;
        return true;
      }
      WidenF16ToF32(out_half, out,
                    static_cast<std::size_t>(n_tokens) * l.attn_out.rows,
                    stream_);
      if (!attn_out_merged) {
        ApplyLora(l.attn_out, ctx_half, LoraFmt::kF16, l.attn_out.cols, out,
                  LoraFmt::kF32, l.attn_out.rows, n_tokens);
      }
      return true;
    }
    if (ctx_out_half) {
      const bool write_half =
          prefill_phase && !capturing_ && wide_mixer_ &&
          n_tokens >= 96 && out == s_.block_out && c.hc_count == 4 &&
          l.attn_out.rows == 2048 && l.attn_out.cols == 4096;
      if (!DenseF16Gemm(l.attn_out.data,
                        reinterpret_cast<const __half*>(s_.ctx), out, n_tokens,
                        l.attn_out.rows, l.attn_out.cols, stream_, 0,
                        write_half)) {
        AssignError(error_msg, "Attn out F16 GEMM failed");
        return false;
      }
      if (l.attn_out.lora != nullptr) {
        ApplyLora(l.attn_out, s_.ctx, LoraFmt::kF16, l.attn_out.cols, out,
                  write_half ? LoraFmt::kBF16 : LoraFmt::kF32, l.attn_out.rows,
                  n_tokens);
      }
      if (write_half) block_out_half_ = HcRow::BF16;
      return true;
    }
    return Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
  };
  if (checkpoints.count != 0 && checkpoints.tokens[0] < n_tokens) {
    // Sparse tiles compact the union of their queries' selected keys.
    // Keep each checkpoint's query grouping identical to a pass ending
    // there.
    std::uint32_t first = 0;
    for (std::uint32_t i = 0; i <= checkpoints.count; ++i) {
      const auto end = i < checkpoints.count
                           ? std::min(checkpoints.tokens[i], n_tokens)
                           : n_tokens;
      if (end > first && !attend(first, end - first, false)) {
        AssignError(error_msg, "checkpoint attention geometry is unsupported");
        return false;
      }
      first = std::max(first, end);
    }
    return project_attn_out();
  }
  if (MatrixRows(n_tokens) && attend(0, n_tokens, last_only)) {
    return project_attn_out();
  }
  // Narrow batches split each row's key tiles over kAttnSplits blocks so a
  // decode step at depth fills the device.
  const bool split = !MatrixRows(n_tokens);
  rocm::Attention(s_.q, s.k_cache, s.v_cache, mask, mask_words_, s_.ctx,
                  split ? s_.attn_partials : nullptr, kAttnSplits, n_tokens,
                  pos, c.num_heads, c.num_kv_heads, c.head_dim,
                  c.compress_ratio, stream_, split ? s_.attn_lists : nullptr,
                  split ? s_.attn_counts : nullptr,
                  c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
                  c.indexer_top_k, tree_words_);
  const std::uint32_t q_dim = c.AttentionQDim();
  const std::size_t ctx_count = static_cast<std::size_t>(n_tokens) * q_dim;
  // A decode batch's output projection reads the gate's Q8_1 rows.
  if (project_output && split && l.attn_out.type == GgmlType::kQ8_0 &&
      l.attn_out.cols == q_dim && UnpaddedQ8(q_dim) &&
      SigmoidMulQ8_1(s_.ctx, s_.attn_gate, ctx_count, s_.ctx_q8_1, stream_)) {
    return Dense(l.attn_out, Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out,
                 error_msg);
  }
  SigmoidMul(s_.ctx, s_.attn_gate, ctx_count, stream_);
  return !project_output || Dense(l.attn_out, s_.ctx, out, n_tokens, error_msg);
}

bool Executor::AllocateBatchAttention(std::string* error) const {
  if (attn_batch_table_ != nullptr)
    return true;
  const Config& c = config();
  const std::size_t table_bytes =
      kAttentionBatchRows * sizeof(AttentionBatchRow) +
      std::size_t{c.num_layers} * kAttentionBatchSessions *
          sizeof(AttentionBatchSession);
  const std::size_t partial_floats = std::size_t{kAttentionBatchRows} *
                                     c.num_heads * kAttnSplits *
                                     (c.head_dim + 2);
  const std::size_t list_words =
      std::size_t{kAttentionBatchRows} * (c.indexer_top_k / c.compress_ratio);
  void* host = nullptr;
  void* table = nullptr;
  void* partials = nullptr;
  void* lists = nullptr;
  void* counts = nullptr;
  if (!Check(host_allocations_.Allocate(&host, table_bytes),
             "batched attention table staging", error) ||
      !Check(hip::AllocateDevice(&table, table_bytes),
             "batched attention table", error) ||
      !Check(hip::AllocateDevice(&partials, partial_floats * sizeof(float)),
             "batched attention partials", error) ||
      !Check(hip::AllocateDevice(&lists, list_words * sizeof(std::uint32_t)),
             "batched attention lists", error) ||
      !Check(hip::AllocateDevice(&counts,
                                 kAttentionBatchRows * sizeof(std::uint32_t)),
             "batched attention counts", error)) {
    (void)hipFree(table);
    (void)hipFree(partials);
    (void)hipFree(lists);
    (void)hipFree(counts);
    return false;
  }
  attn_batch_host_ = host;
  attn_batch_partials_ = static_cast<float*>(partials);
  attn_batch_lists_ = static_cast<std::uint32_t*>(lists);
  attn_batch_counts_ = static_cast<std::uint32_t*>(counts);
  attn_batch_table_ = table;
  return true;
}

bool Executor::BatchAttentionLayer(const DeviceLayer& l) const {
  const Config& c = config();
  const auto whole = [&](const DeviceTensor& w) {
    return w.format_state == nullptr && w.lora == nullptr &&
           (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
            w.type == GgmlType::kBF16) &&
           reinterpret_cast<std::uintptr_t>(w.data) % 16 == 0 &&
           w.cols % (32 * 4 * 4) == 0 && w.cols == c.hidden_size;
  };
  return !l.linear && !l.attn_qkv.empty() && c.head_dim == 256 &&
         c.rotary_dim != 0 && c.rotary_dim <= c.head_dim &&
         c.rotary_dim % 2 == 0 && c.num_kv_heads != 0 &&
         c.num_heads % c.num_kv_heads == 0 &&
         (c.num_heads / c.num_kv_heads) % 4 == 0 &&
         l.attn_qkv.rows >= 2 * (c.num_heads + c.num_kv_heads) * c.head_dim &&
         c.compress_ratio == 4 && c.indexer_heads == 4 &&
         c.indexer_head_dim == 128 && whole(l.indexer_k) &&
         whole(l.indexer_q) && l.indexer_k.rows == c.indexer_head_dim &&
         l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim;
}

void Executor::BatchAttention(const DeviceLayer& l, std::uint32_t il,
                              const Scratch& base, std::uint32_t rows,
                              std::uint32_t sessions, std::uint32_t pool_grid,
                              std::uint32_t max_context, bool sparse) const {
  const Config& c = config();
  if (++attention_batches_ == 1)
    std::fprintf(stderr,
                 "[BATCH_ATTN] active (%u sessions, %u rows, sparse=%d)\n",
                 sessions, rows, sparse ? 1 : 0);
  const auto* rows_table =
      static_cast<const AttentionBatchRow*>(attn_batch_table_);
  const AttentionBatchTable table{
      rows_table, reinterpret_cast<const AttentionBatchSession*>(
                      rows_table + kAttentionBatchRows) +
                      std::size_t{il} * kAttentionBatchSessions};
  const std::uint32_t capacity =
      IndexerCapacity(c, options_.max_batch, max_context);
  (void)PrepareAttentionBatch(
      base.qg, l.attn_qkv.rows, l.attn_q_norm.f32(), l.attn_k_norm.f32(),
      base.q, base.attn_gate, rows, c.num_heads, c.num_kv_heads, c.head_dim,
      c.rotary_dim, c.rope_theta, c.rms_eps, table, stream_);
  SmallGemm(l.indexer_k.data, SmallType(l.indexer_k.type), base.mixed, base.ik,
            rows, l.indexer_k.rows, l.indexer_k.cols, stream_);
  StoreRowsBatch(base.ik, rows, c.indexer_head_dim, capacity, table, stream_);
  if (!sparse) {
    PoolIndexerBlocksBatch(l.indexer_k_norm.f32(), sessions, pool_grid,
                           c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                           c.rope_theta, c.rms_eps, capacity, table, stream_);
    AttentionBatch(base.q, nullptr, mask_words_, base.ctx, attn_batch_partials_,
                   kAttnSplits, rows, c.num_heads, c.num_kv_heads, c.head_dim,
                   c.compress_ratio, nullptr, nullptr, 0, c.indexer_top_k,
                   table, stream_);
    SigmoidMul(base.ctx, base.attn_gate,
               std::size_t{rows} * c.AttentionQDim(), stream_);
    return;
  }
  SmallGemm(l.indexer_q.data, SmallType(l.indexer_q.type), base.mixed, base.iq,
            rows, l.indexer_q.rows, l.indexer_q.cols, stream_);
  RmsNormRows(base.iq, l.indexer_q_norm.f32(), base.iq, rows * c.indexer_heads,
              c.indexer_head_dim, 1, c.rms_eps, stream_);
  RopeBatch(base.iq, rows, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
            c.rope_theta, table, stream_);
  PoolIndexerBlocksBatch(l.indexer_k_norm.f32(), sessions, pool_grid,
                         c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                         c.rope_theta, c.rms_eps, capacity, table, stream_);
  const std::uint32_t blocks =
      (max_context + c.compress_ratio - 1) / c.compress_ratio;
  const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
  const std::uint32_t budget = c.indexer_top_k / c.compress_ratio;
  SelectBlocksBatch(base.iq, base.mask, s_.scores, rows, c.indexer_heads,
                    c.indexer_head_dim, c.compress_ratio, budget, mask_words_,
                    max_blocks, table, stream_);
  AttentionBatch(base.q, base.mask, mask_words_, base.ctx, attn_batch_partials_,
                 kAttnSplits, rows, c.num_heads, c.num_kv_heads, c.head_dim,
                 c.compress_ratio, attn_batch_lists_, attn_batch_counts_,
                 budget, c.indexer_top_k, table, stream_);
  SigmoidMul(base.ctx, base.attn_gate,
             std::size_t{rows} * c.AttentionQDim(), stream_);
}

bool Executor::Moe(const DeviceLayer& l, const float* x, float* out,
                   std::uint32_t n_tokens, std::string* error_msg,
                   bool last_only) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  // Router logits and the shared-expert gate come out of one GEMM.
  // A decode pass projects and selects in one launch (see RouterFusedKernel).
  const bool fused =
      l.router.format_state == nullptr && !MatrixRows(n_tokens) &&
      l.router.rows == c.num_experts + 1 &&
      (l.router.type == GgmlType::kF32 || l.router.type == GgmlType::kF16 ||
       l.router.type == GgmlType::kBF16) &&
      RouterFused(l.router.data, SmallType(l.router.type), x, s_.router, s_.ids,
                  s_.weights, n_tokens, l.router.rows, l.router.cols,
                  c.num_experts, used, router_fused_state_, stream_);
  static const bool rsp_env = [] {
    const char* v = std::getenv("GUFO_SUBPROF");
    return v != nullptr && v[0] == '1';
  }();
  static int rsp_cnt = 0;
  const bool rsp = rsp_env && n_tokens >= 4096 && (rsp_cnt++ % 40 == 1);
  hipEvent_t re[4]{};
  if (rsp) { for (auto& e : re) (void)hipEventCreate(&e); (void)hipEventRecord(re[0], stream_); }
  if (!fused) {
    if (!Dense(l.router, x, s_.router, n_tokens, error_msg)) {
      return false;
    }
    if (rsp) (void)hipEventRecord(re[1], stream_);
    RouterTopK(s_.router, c.num_experts + 1, s_.ids, s_.weights, n_tokens,
               c.num_experts, used, stream_);
    if (rsp) (void)hipEventRecord(re[2], stream_);
  }
  if (ExpertMatrixRows(n_tokens)) {
    ExpertCounts(s_.ids, s_.expert_counts, n_tokens, c.num_experts, used,
                 stream_);
    if (rsp) {
      (void)hipEventRecord(re[3], stream_);
      (void)hipEventSynchronize(re[3]);
      float a=0, b=0, d=0;
      (void)hipEventElapsedTime(&a, re[0], re[1]);
      (void)hipEventElapsedTime(&b, re[1], re[2]);
      (void)hipEventElapsedTime(&d, re[2], re[3]);
      std::fprintf(stderr, "[ROUTER_SUBPROF] n=%u | gemm=%.2f topk=%.2f counts=%.2f | sum=%.2fms (40x=%.0fms)\n",
                   n_tokens, a, b, d, a+b+d, 40.0f*(a+b+d));
      for (auto& e : re) (void)hipEventDestroy(e);
    }
    counts_tokens_ = n_tokens;
    if (!Check(hipMemcpyAsync(counts_host_, s_.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               "expert counts download", error_msg) ||
        !Check(hipEventRecord(counts_ready_, stream_), "expert counts event",
               error_msg)) {
      return false;
    }
  }
  // Only the Q8_0 shared expert overlaps (see DefaultMoeFfn).
  const bool overlap = (ExpertMatrixRows(n_tokens) ||
                        (decode_overlap_ && n_tokens <= kVecBatch)) &&
                       !last_only && !CanUseHipBlasLtSharedExpert(l, n_tokens) &&
                       l.shexp_gate.type == GgmlType::kQ8_0 &&
                       l.shexp_up.type == GgmlType::kQ8_0 &&
                       l.shexp_down.type == GgmlType::kQ8_0;
  const ext::qwen::qwen4::MoeRouting routing{
      s_.ids,
      s_.weights,
      s_.router,
      c.num_experts + 1,
      c.num_experts,
      used,
      counts_host_,
      tiles_host_,
      tiles_host_capacity_,
      last_only,
      overlap,
      {s_.gate_e, s_.up_e, s_.down_e, s_.shexp_up, s_.shexp_gate, s_.shexp_out,
       s_.expert_counts, s_.routed_bounds, s_.routed_cursors, s_.rows_token,
       s_.rows_slot, s_.routed_tiles}};
  // An override that forked the shared expert and failed still leaves the
  // main stream joined (the default joins before it returns).
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  return stages_->MoeFfn(StageCtx(&l, n_tokens, error_msg), routing, x, out);
}

bool Executor::SharedExpertRows(const DeviceLayer& l, const float* x,
                                std::uint32_t n_tokens,
                                std::string* error_msg) const {
  shexp_half_ready_ = false;
  shexp_out_half_ = HcRow::F32;
  if (stream_ != side_stream_ && CanUseHipBlasLtSharedExpert(l, n_tokens)) {
    if (!EnsureMoeBlasLtScratch(error_msg)) return false;
    const Config& c = config();
    const std::uint32_t H = c.hidden_size;
    const std::uint32_t SF = c.shared_expert_ff;
    PrepareHalfInput(x, n_tokens, H);
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    const auto* gate_f16 = static_cast<const __half*>(l.shexp_gate.f16_merged_data);
    const auto* up_f16 = static_cast<const __half*>(l.shexp_up.f16_merged_data);
    const bool gu_cached =
        gate_f16 != nullptr &&
        up_f16 == gate_f16 + static_cast<std::size_t>(SF) * H;
    const __half* gu_w = gate_f16;
    bool gate_merged = true;
    bool up_merged = true;
    if (!gu_cached) {
      if (!DequantGateUpChunkToF16(l.shexp_gate.data, l.shexp_up.data,
                                   static_cast<int>(l.shexp_gate.type),
                                   moe_w_buf_[0], 0, 1, SF, H, stream_)) {
        AssignError(error_msg, "SharedExpert GateUp F16 dequant failed");
        return false;
      }
      gate_merged =
          (l.shexp_gate.lora == nullptr) ||
          MergeLoraIntoF16Weight(*l.shexp_gate.lora, moe_w_buf_[0], 0, SF, H,
                                 blas_);
      up_merged =
          (l.shexp_up.lora == nullptr) ||
          MergeLoraIntoF16Weight(*l.shexp_up.lora,
                                 moe_w_buf_[0] + static_cast<std::size_t>(SF) * H,
                                 0, SF, H, blas_);
      gu_w = moe_w_buf_[0];
    }
    auto* gu_out = reinterpret_cast<__half*>(s_.shexp_up);
    if (!blaslt_->GemmF16(gu_w, x_half, gu_out,
                          static_cast<int>(2 * SF), static_cast<int>(n_tokens),
                          static_cast<int>(H), error_msg)) {
      return false;
    }
    if (!gate_merged) {
      ApplyLora(l.shexp_gate, x_half, LoraFmt::kF16, H, gu_out, LoraFmt::kF16,
                2U * SF, n_tokens);
    }
    if (!up_merged) {
      ApplyLora(l.shexp_up, x_half, LoraFmt::kF16, H, gu_out + SF,
                LoraFmt::kF16, 2U * SF, n_tokens);
    }
    SwigluInterleavedF16(gu_out, s_.shexp_half, n_tokens, SF, stream_);
    const __half* dn_w = static_cast<const __half*>(l.shexp_down.f16_merged_data);
    bool down_merged = true;
    if (dn_w == nullptr) {
      if (!DequantRowsToF16(l.shexp_down.data, static_cast<int>(l.shexp_down.type),
                            moe_w_buf_[0], H, SF, stream_)) {
        AssignError(error_msg, "SharedExpert Down F16 dequant failed");
        return false;
      }
      down_merged =
          (l.shexp_down.lora == nullptr) ||
          MergeLoraIntoF16Weight(*l.shexp_down.lora, moe_w_buf_[0], 0, H, SF,
                                 blas_);
      dn_w = moe_w_buf_[0];
    }
    // An outstanding additive adapter still requires its original F32 buffer.
    const bool keep_half = down_merged && prefill_phase && !capturing_ && wide_mixer_ &&
        !prompt_split_active_ && !hook_ && n_tokens >= 512 &&
        n_tokens <= options_.max_batch && config().hc_count == 4 &&
        config().hidden_size == 2048;
    auto* dn_out = keep_half ? reinterpret_cast<__half*>(s_.shexp_out)
                             : reinterpret_cast<__half*>(s_.down_e);
    if (!blaslt_->GemmF16(dn_w, s_.shexp_half, dn_out,
                          static_cast<int>(H), static_cast<int>(n_tokens),
                          static_cast<int>(SF), error_msg)) {
      return false;
    }
    if (keep_half) {
      shexp_out_half_ = HcRow::F16;
    } else {
      WidenF16ToF32(dn_out, s_.shexp_out, static_cast<std::size_t>(n_tokens) * H,
                    stream_);
      if (!down_merged) {
        ApplyLora(l.shexp_down, s_.shexp_half, LoraFmt::kF16, SF, s_.shexp_out,
                  LoraFmt::kF32, H, n_tokens);
      }
    }
    return true;
  }
  if (!GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up, n_tokens,
                  &l.shexp_down, error_msg)) {
    return false;
  }
  if (shexp_half_ready_) {
    shexp_half_ready_ = false;
    const bool write_half =
        prefill_phase && !capturing_ && wide_mixer_ && n_tokens >= 96 &&
        config().hc_count == 4 && l.shexp_down.rows == 2048;
    if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out, n_tokens,
                      l.shexp_down.rows, l.shexp_down.cols, stream_, 0,
                      write_half)) {
      AssignError(error_msg, "shared expert F16 GEMM failed");
      return false;
    }
    if (l.shexp_down.lora != nullptr) {
      ApplyLora(l.shexp_down, s_.shexp_half, LoraFmt::kF16, l.shexp_down.cols,
                s_.shexp_out, write_half ? LoraFmt::kBF16 : LoraFmt::kF32,
                l.shexp_down.rows, n_tokens);
    }
    shexp_out_half_ = write_half ? HcRow::BF16 : HcRow::F32;
    return true;
  }
  return Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n_tokens, error_msg);
}

bool Executor::DefaultMoeFfn(const DeviceLayer& l,
                             const ext::qwen::qwen4::MoeRouting& routing,
                             const float* x, float* out, std::uint32_t n_tokens,
                             std::string* error_msg) const {
  const Config& c = config();
  const bool last_only = routing.last_only;
  // The shared expert (gated by the last router row) does not depend on
  // routing. Queue its GEMMs after the count download, then prepare the
  // routed dispatch on the CPU without waiting for these GEMMs to finish.
  // The side stream runs them beside the routed experts. Any gain depends on
  // the workload: both paths read weights and can contend for DRAM. The shared
  // expert writes its own scratch and may quantize x into s_.x_q8t, so no
  // main-stream work may use s_.x_q8t before JoinSide.
  // Only the Q8_0 shared expert overlaps: its kernels take stream_, while
  // the BF16, F16 and F32 routes go through BLAS handles bound to the main
  // stream.
  // A decode pass replays from a captured graph, so the fork and join below
  // must stay inside the capture region: side_stream_ joins the capture
  // through side_start_, and the main stream joins back through side_done_.
  // Extend the existing wide/prefill overlap to 1-8 decode rows only where
  // Create measured it to pay for its joins (decode_overlap_). The
  // intermediate 9-32-row route keeps its previous serial dispatch until it
  // is separately qualified. Rows are the total token rows, not sessions.
  const bool overlap = routing.overlap;
  const hipStream_t main = stream_;
  if (overlap && MatrixRows(n_tokens) && n_tokens <= scratch_rows_) {
    PrepareHalfInput(x, n_tokens, c.hidden_size);
  }
  if (overlap) {
    if (!Check(hipEventRecord(side_start_, main), "side stream fork",
               error_msg) ||
        !Check(hipStreamWaitEvent(side_stream_, side_start_, 0),
               "side stream wait", error_msg)) {
      return false;
    }
    // Waiting on an event recorded inside the capture is what makes the side
    // stream part of it. This checks the fork, not the replayed arithmetic:
    // exact eager/replay comparisons must also cover the side-stream writes.
    if (capturing_) {
      hipStreamCaptureStatus side_status = hipStreamCaptureStatusNone;
      if (!Check(hipStreamIsCapturing(side_stream_, &side_status),
                 "side stream capture query", error_msg) ||
          side_status != hipStreamCaptureStatusActive) {
        AssignError(error_msg,
                    "shared-expert overlap did not join the graph capture");
        return false;
      }
    }
  }
  // Restore the launch stream and publish any queued side work even when a
  // shared-expert launch throws. The join guard runs after this scope unwinds.
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  struct SharedScope {
    const Executor* executor;
    hipStream_t main;
    bool overlap;
    bool finished{false};
    hipError_t Finish() noexcept {
      executor->stream_ = main;
      if (finished)
        return hipSuccess;
      finished = true;
      if (!overlap)
        return hipSuccess;
      const auto status =
          hipEventRecord(executor->side_done_, executor->side_stream_);
      if (status == hipSuccess) {
        executor->side_pending_ = true;
      } else if (!executor->capturing_) {
        // Capture cleanup discards recorded work; only eager work needs a
        // host wait when no completion event could be recorded.
        (void)hipStreamSynchronize(executor->side_stream_);
      }
      return status;
    }
    ~SharedScope() { (void)Finish(); }
  } shared_scope{this, main, overlap};
  if (overlap)
    stream_ = side_stream_;
  const bool shared_ok = SharedExpertRows(l, x, n_tokens, error_msg);
  if (!Check(shared_scope.Finish(), "side stream join", error_msg))
    return false;
  if (!shared_ok) {
    return false;
  }
  if (last_only && l.ffn_gate_exps.type == GgmlType::kQ8_0 &&
      l.ffn_up_exps.type == GgmlType::kQ8_0 &&
      l.ffn_down_exps.type == GgmlType::kQ8_0) {
    // Catch-up retains only the final predictor residual. Keep the router
    // and shared-expert shapes, then run its routed experts with the same
    // tiled quantization and accumulation as the complete prompt batch.
    const auto base = s_;
    UseScratch(RowScratch(base, n_tokens - 1));
    PrefillPhase phase(true);
    try {
      const std::size_t offset =
          static_cast<std::size_t>(n_tokens - 1) * c.hidden_size;
      const bool ok = MoeExperts(l, x + offset, out + offset, 1, error_msg);
      UseScratch(base);
      return ok;
    } catch (...) {
      UseScratch(base);
      throw;
    }
  }
  static const bool msp_env = [] {
    const char* v = std::getenv("GUFO_SUBPROF");
    return v != nullptr && v[0] == '1';
  }();
  static int msp_cnt = 0;
  const bool msp = msp_env && n_tokens >= 4096 && (msp_cnt++ % 40 == 1);
  if (msp) {
    hipEvent_t me[3]{};
    for (auto& e : me) (void)hipEventCreate(&e);
    (void)hipEventRecord(me[0], stream_);
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok1 = MoeExperts(l, x, out, n_tokens, error_msg);
    const auto t1 = std::chrono::steady_clock::now();
    (void)hipEventRecord(me[1], stream_);
    const bool ok2 = ok1 && JoinSide(error_msg);
    (void)hipEventRecord(me[2], stream_);
    (void)hipEventSynchronize(me[2]);
    float exp_ms = 0, join_ms = 0;
    (void)hipEventElapsedTime(&exp_ms, me[0], me[1]);
    (void)hipEventElapsedTime(&join_ms, me[1], me[2]);
    const double host_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::fprintf(stderr,
                 "[MOE_SPLIT] n=%u overlap=%d | experts_gpu=%.2f join_side=%.2f "
                 "experts_host=%.2fms\n",
                 n_tokens, overlap ? 1 : 0, exp_ms, join_ms, host_ms);
    for (auto& e : me) (void)hipEventDestroy(e);
    return ok2;
  }
  return MoeExperts(l, x, out, n_tokens, error_msg) && JoinSide(error_msg);
}

namespace {

/// Bytes of a weight in its stored layout (0 for an unhandled type).
std::size_t WeightBytes(const DeviceTensor& w) {
  const std::size_t n = std::size_t{w.rows} * w.cols * w.experts;
  switch (w.type) {
    case GgmlType::kQ8_0:
      return n / 32 * 34;
    case GgmlType::kF16:
    case GgmlType::kBF16:
      return n * 2;
    case GgmlType::kF32:
      return n * 4;
    default:
      return 0;
  }
}

}  // namespace

void Executor::Prefetch(std::uint32_t n_tokens, const DeviceTensor* a,
                        std::size_t a_bytes, const DeviceTensor* b,
                        std::size_t b_bytes) const {
  if (!decode_prefetch_ || prefill_phase || n_tokens > kVecBatch)
    return;
  PrefetchRanges ranges;
  for (auto [w, bytes] : {std::pair{a, a_bytes}, std::pair{b, b_bytes}}) {
    if (w == nullptr || w->empty() || bytes == 0)
      continue;
    const std::size_t total = WeightBytes(*w);
    bytes = std::min(bytes, total) / 16 * 16;
    if (bytes == 0)
      continue;
    ranges.data[ranges.count] = w->data;
    ranges.bytes[ranges.count++] = bytes;
  }
  if (ranges.count == 0)
    return;
  if (hipEventRecord(prefetch_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(prefetch_stream_, prefetch_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, kPrefetchBlocks, prefetch_stream_);
  prefetch_pending_ = true;
}

void Executor::PrefetchStep() const {
  if (!decode_prefetch_ || step_stream_ == nullptr || step_fork_ == nullptr)
    return;
  const auto& layers = model_->layers();
  if (layers.empty())
    return;
  const DeviceLayer& l = layers.front();
  PrefetchRanges ranges;
  const auto add = [&](const DeviceTensor* w, std::size_t bytes) {
    if (w == nullptr || w->empty() || ranges.count == PrefetchRanges::kMax)
      return;
    const std::size_t total = WeightBytes(*w);
    bytes = std::min(bytes, total) / 16 * 16;
    if (bytes == 0)
      return;
    ranges.data[ranges.count] = w->data;
    ranges.bytes[ranges.count++] = bytes;
  };
  constexpr std::size_t kStepPrefetchMixerBytes = std::size_t{8} << 20;
  constexpr std::size_t kStepPrefetchInputBytes = std::size_t{16} << 20;
  constexpr std::uint32_t kStepPrefetchBlocks = 80;
  add(&l.hc_attn.down, kStepPrefetchMixerBytes);
  add(&l.hc_attn.up, kStepPrefetchMixerBytes);
  add(l.linear ? &l.ssm_in : &l.attn_qkv, kStepPrefetchInputBytes);
  if (ranges.count == 0 || hipEventRecord(step_fork_, stream_) != hipSuccess ||
      hipStreamWaitEvent(step_stream_, step_fork_, 0) != hipSuccess)
    return;
  PrefetchRangesKernelLaunch(ranges, kStepPrefetchBlocks, step_stream_);
}

void Executor::JoinPrefetch() const {
  if (!prefetch_pending_)
    return;
  prefetch_pending_ = false;
  if (hipEventRecord(prefetch_done_, prefetch_stream_) != hipSuccess ||
      hipStreamWaitEvent(stream_, prefetch_done_, 0) != hipSuccess)
    (void)hipStreamSynchronize(prefetch_stream_);
}

bool Executor::JoinSide(std::string* error_msg) const {
  if (!side_pending_)
    return true;
  side_pending_ = false;
  const auto status = hipStreamWaitEvent(stream_, side_done_, 0);
  if (status != hipSuccess && !capturing_)
    (void)hipStreamSynchronize(side_stream_);
  return Check(status, "side stream join wait", error_msg);
}

bool Executor::WmmaExperts(const DeviceLayer& l, std::uint32_t n_tokens) const {
  const Config& c = config();
  return ExpertMatrixRows(n_tokens) &&
         (l.ffn_gate_exps.type == GgmlType::kQ4_K ||
          l.ffn_gate_exps.type == GgmlType::kQ5_K) &&
         l.ffn_up_exps.type == l.ffn_gate_exps.type &&
         (l.ffn_down_exps.type == GgmlType::kQ4_K ||
          l.ffn_down_exps.type == GgmlType::kQ5_1 ||
          l.ffn_down_exps.type == GgmlType::kQ5_K ||
          l.ffn_down_exps.type == GgmlType::kQ8_0) &&
         c.hidden_size % 256 == 0 && c.expert_ff % 64 == 0;
}

namespace {

int HipBlasLtMoeMode() {
  static const int mode = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_MOE");
    if (v == nullptr) return 1;
    if (v[0] == '0') return 0;
    if (v[0] == '2' || v[0] == 'f') return 2;
    return 1;
  }();
  return mode;
}

bool HipBlasLtMoeEnabled() { return HipBlasLtMoeMode() != 0; }

std::uint32_t HipBlasLtMoeMinTokens() {
  static const std::uint32_t min_tok = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_MOE_MIN_TOKENS");
    if (v != nullptr && v[0] != '\0') {
      const long parsed = std::strtol(v, nullptr, 10);
      if (parsed > 0) return static_cast<std::uint32_t>(parsed);
    }
    return 512U;
  }();
  return min_tok;
}

bool MoeDeqOverlapEnabled() {
  static const bool overlap = [] {
    const char* v = std::getenv("GUFO_MOE_DEQ_OVERLAP");
    return v == nullptr || v[0] != '0';
  }();
  return overlap;
}

bool IsHipBlasLtMoeWeight(GgmlType t) {
  return t == GgmlType::kQ4_K || t == GgmlType::kQ5_K ||
         t == GgmlType::kQ6_K || t == GgmlType::kQ8_0;
}



constexpr std::uint32_t kMoeBlasLtChunkExperts = 4;

}  // namespace

bool HipBlasLtDenseF16Enabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_F16_DENSE");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

bool HipBlasLtDenseF16ForLora(const DeviceTensor& w) {
  static const bool force_off = [] {
    const char* v = std::getenv("GUFO_HIPBLASLT_F16_DENSE");
    return v != nullptr && v[0] == '0';
  }();
  if (HipBlasLtDenseF16Enabled()) return true;
  return !force_off && w.lora != nullptr;
}

static bool HcF16DownEnabled() {
  static const bool enabled = [] {
    const char* v = std::getenv("GUFO_HC_F16_DOWN");
    return v != nullptr && v[0] == '1';
  }();
  return enabled;
}

bool Executor::CanUseHipBlasLtMoe(const DeviceLayer& l,
                                  std::uint32_t n_tokens) const {
  const Config& c = config();
  const int mode = HipBlasLtMoeMode();
  if (mode == 0) return false;
  if (mode == 1 && WmmaExperts(l, n_tokens)) return false;
  return !capturing_ &&
         n_tokens >= HipBlasLtMoeMinTokens() && n_tokens <= scratch_rows_ &&
         blaslt_ != nullptr && c.hidden_size % 256 == 0 &&
         c.expert_ff % 256 == 0 && l.ffn_gate_exps.type == l.ffn_up_exps.type &&
         IsHipBlasLtMoeWeight(l.ffn_gate_exps.type) &&
         IsHipBlasLtMoeWeight(l.ffn_down_exps.type);
}

static std::uint32_t LoraF16CacheMinTokens() {
  static const std::uint32_t min_tok = [] {
    const char* v = std::getenv("GUFO_QWEN4_LORA_F16_MIN_TOKENS");
    if (v != nullptr && v[0] != '\0') {
      const long parsed = std::strtol(v, nullptr, 10);
      if (parsed > 0) return static_cast<std::uint32_t>(parsed);
    }
    return 512U;
  }();
  return min_tok;
}

bool Executor::CanUseHipBlasLtSharedExpert(const DeviceLayer& l,
                                           std::uint32_t n_tokens) const {
  const Config& c = config();
  const auto* g_f16 = static_cast<const __half*>(l.shexp_gate.f16_merged_data);
  const auto* u_f16 = static_cast<const __half*>(l.shexp_up.f16_merged_data);
  const bool all_cached =
      g_f16 != nullptr &&
      u_f16 == g_f16 + static_cast<std::size_t>(c.shared_expert_ff) * c.hidden_size &&
      l.shexp_down.f16_merged_data != nullptr;
  const std::uint32_t min_tok =
      all_cached ? std::min(HipBlasLtMoeMinTokens(), LoraF16CacheMinTokens())
                 : HipBlasLtMoeMinTokens();
  return (HipBlasLtDenseF16Enabled() || HipBlasLtDenseF16ForLora(l.shexp_gate) || HipBlasLtDenseF16ForLora(l.shexp_up) || HipBlasLtDenseF16ForLora(l.shexp_down)) && HipBlasLtMoeEnabled() && !capturing_ &&
         n_tokens >= min_tok && n_tokens <= scratch_rows_ &&
         blaslt_ != nullptr && c.hidden_size % 256 == 0 &&
         c.shared_expert_ff % 256 == 0 &&
         l.shexp_gate.rows == c.shared_expert_ff &&
         l.shexp_up.rows == c.shared_expert_ff &&
         l.shexp_down.rows == c.hidden_size &&
         l.shexp_down.cols == c.shared_expert_ff &&
         l.shexp_gate.type == l.shexp_up.type &&
         (all_cached || l.shexp_gate.type != GgmlType::kQ8_0) &&
         IsHipBlasLtMoeWeight(l.shexp_gate.type) &&
         IsHipBlasLtMoeWeight(l.shexp_down.type);
}

bool Executor::CanUseHipBlasLtGdnIn(const DeviceLayer& l,
                                    std::uint32_t n_tokens) const {
  const Config& c = config();
  const std::uint32_t ch = c.SsmConvChannels();
  const std::uint32_t vd = c.SsmValueDim();
  const std::uint32_t min_tok =
      (l.ssm_in.f16_merged_data != nullptr)
          ? std::min(HipBlasLtMoeMinTokens(), LoraF16CacheMinTokens())
          : HipBlasLtMoeMinTokens();
  return HipBlasLtDenseF16ForLora(l.ssm_in) && !capturing_ &&
         n_tokens >= min_tok &&
         n_tokens <= options_.max_batch && blaslt_ != nullptr &&
         !l.ssm_in.empty() &&
         IsHipBlasLtMoeWeight(l.ssm_in.type) &&
         l.ssm_in.rows == ch + vd && l.ssm_in.cols == c.hidden_size &&
         ch % 256 == 0 && vd % 256 == 0 && c.hidden_size % 256 == 0 &&
         c.ssm_conv_kernel == 4 && c.ssm_head_dim == 128;
}

bool Executor::CanUseHipBlasLtSsmOut(const DeviceLayer& l,
                                     std::uint32_t n_tokens) const {
  const Config& c = config();
  const std::uint32_t min_tok =
      (l.ssm_out.f16_merged_data != nullptr)
          ? std::min(HipBlasLtMoeMinTokens(), LoraF16CacheMinTokens())
          : HipBlasLtMoeMinTokens();
  return HipBlasLtDenseF16ForLora(l.ssm_out) && !capturing_ &&
         n_tokens >= min_tok &&
         n_tokens <= options_.max_batch && blaslt_ != nullptr &&
         IsHipBlasLtMoeWeight(l.ssm_out.type) &&
         l.ssm_out.rows == c.hidden_size && l.ssm_out.cols == c.SsmValueDim() &&
         ((l.ssm_out.rows == 2048 && l.ssm_out.cols == 4096) ||
          (l.ssm_out.rows == 2560 && l.ssm_out.cols == 6144)) &&
         static_cast<std::size_t>(l.ssm_out.rows) * l.ssm_out.cols <=
             std::size_t{kMoeBlasLtChunkExperts} * 2U * c.expert_ff *
                 c.hidden_size;
}

bool Executor::CanUseHipBlasLtAttnQkv(const DeviceLayer& l,
                                      std::uint32_t n_tokens) const {
  const Config& c = config();
  const std::uint32_t min_tok =
      (l.attn_qkv.f16_merged_data != nullptr)
          ? std::min(HipBlasLtMoeMinTokens(), LoraF16CacheMinTokens())
          : HipBlasLtMoeMinTokens();
  return HipBlasLtDenseF16ForLora(l.attn_qkv) && !capturing_ &&
         n_tokens >= min_tok &&
         n_tokens <= options_.max_batch && blaslt_ != nullptr &&
         !l.attn_qkv.empty() &&
         IsHipBlasLtMoeWeight(l.attn_qkv.type) &&
         l.attn_qkv.cols == c.hidden_size && c.hidden_size % 256 == 0 &&
         l.attn_qkv.rows >= 2 * (c.num_heads + c.num_kv_heads) * c.head_dim;
}

bool Executor::CanUseHipBlasLtAttnOut(const DeviceLayer& l,
                                      std::uint32_t n_tokens) const {
  const Config& c = config();
  const std::uint32_t min_tok =
      (l.attn_out.f16_merged_data != nullptr)
          ? std::min(HipBlasLtMoeMinTokens(), LoraF16CacheMinTokens())
          : HipBlasLtMoeMinTokens();
  return HipBlasLtDenseF16ForLora(l.attn_out) && !capturing_ &&
         n_tokens >= min_tok &&
         n_tokens <= options_.max_batch && blaslt_ != nullptr &&
         IsHipBlasLtMoeWeight(l.attn_out.type) &&
         l.attn_out.rows == c.hidden_size &&
         l.attn_out.cols == c.AttentionQDim() && l.attn_out.cols % 256 == 0 &&
         static_cast<std::size_t>(l.attn_out.rows) * l.attn_out.cols <=
             std::size_t{kMoeBlasLtChunkExperts} * 2U * c.expert_ff *
                 c.hidden_size;
}

bool Executor::CanUseHipBlasLtSmallF32(const DeviceTensor& w,
                                       std::uint32_t n_tokens) const {
  const Config& c = config();
  return HipBlasLtDenseF16Enabled() && !capturing_ &&
         n_tokens >= HipBlasLtMoeMinTokens() && n_tokens <= scratch_rows_ &&
         blaslt_ != nullptr && w.type == GgmlType::kF32 && w.rows > 0 &&
         w.rows <= 512 && w.cols == c.hidden_size;
}

bool Executor::EnsureMoeBlasLtScratch(std::string* error_msg) const {
  const Config& c = config();
  // MALL-hot 4-expert chunk: GU = 4*1024*2048*2B = 16 MiB (< 32 MiB MALL),
  // DN = 4*2048*512*2B = 8 MiB reuses the same 16 MiB buffer!
  const std::size_t need =
      std::size_t{kMoeBlasLtChunkExperts} * 2U * c.expert_ff * c.hidden_size;
  if (moe_w_buf_[0] == nullptr || moe_w_buf_elems_ < need) {
    if (moe_w_buf_[0] != nullptr) {
      (void)hipFree(moe_w_buf_[0]);
      moe_w_buf_[0] = nullptr;
    }
    if (!Check(hipMalloc(reinterpret_cast<void**>(&moe_w_buf_[0]),
                         need * sizeof(__half)),
               "MoE BlasLt weight scratch", error_msg)) {
      return false;
    }
    moe_w_buf_elems_ = need;
  }
  if (!moe_blaslt_tuned_ && blaslt_ != nullptr) {
    moe_blaslt_tuned_ = true;
    const int ff = static_cast<int>(c.expert_ff);
    const int h = static_cast<int>(c.hidden_size);
    for (int bn : {32, 64, 128, 256, 448, 768, 1536, 4096}) {
      blaslt_->TuneF16Shape(2 * ff, bn, h);
      blaslt_->TuneF16Shape(h, bn, ff);
    }
    if (HcF16DownEnabled() && c.hc_low_rank > 0 && c.HcDim() > 0) {
      for (int bn : {768, 1536, 4096}) {
        blaslt_->TuneF16Shape(static_cast<int>(c.hc_low_rank), bn,
                              static_cast<int>(c.HcDim()));
      }
    }
    if (HipBlasLtDenseF16Enabled()) {
      const int ch = static_cast<int>(c.SsmConvChannels());
      const int vd = static_cast<int>(c.SsmValueDim());
      const int qkv_m =
          static_cast<int>(2 * (c.num_heads + c.num_kv_heads) * c.head_dim);
      for (int bn : {768, 1536, 4096}) {
        blaslt_->TuneF16Shape(ch, bn, h);
        blaslt_->TuneF16Shape(vd, bn, h);
        blaslt_->TuneF16Shape(h, bn, vd);
        blaslt_->TuneF16Shape(qkv_m, bn, h);
      }
    }
  }
  return true;
}

bool Executor::MoeExpertsBlasLt(const DeviceLayer& l, const float* x,
                                float* out, std::uint32_t n_tokens,
                                std::string* error_msg) const {
  if (!EnsureMoeBlasLtScratch(error_msg)) return false;
  const Config& c = config();
  const std::uint32_t E = c.num_experts;
  const std::uint32_t H = c.hidden_size;
  const std::uint32_t F = c.expert_ff;
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;

  if (!(half_src_ == x && half_rows_ == n_tokens && half_cols_ == H &&
        !half_bf16_)) {
    NarrowActivations(x, s_.x_half, false,
                      static_cast<std::size_t>(n_tokens) * H, stream_);
    half_src_ = x;
    half_rows_ = n_tokens;
    half_cols_ = H;
    half_bf16_ = false;
  }
  const auto* x_half = static_cast<const __half*>(s_.x_half);

  std::int32_t* off_host = tiles_host_;
  off_host[0] = 0;
  for (std::uint32_t e = 0; e < E; ++e) {
    off_host[e + 1] = off_host[e] + static_cast<std::int32_t>(counts_host_[e]);
  }
  if (!Check(hipMemcpyAsync(s_.routed_bounds, off_host,
                            static_cast<std::size_t>(E + 1) *
                                sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "MoE BlasLt offsets upload", error_msg)) {
    return false;
  }

  auto* down_sorted = reinterpret_cast<__half*>(s_.down_e);
  auto* x_sorted = down_sorted + static_cast<std::size_t>(slots) * H;
  auto* gu_chunk = reinterpret_cast<__half*>(s_.gate_e);
  auto* up_chunk = reinterpret_cast<__half*>(s_.up_e);

  static const bool subprof = [] {
    const char* v = std::getenv("GUFO_MOE_SUBPROF");
    return v != nullptr && v[0] == '1';
  }();
  static int subprof_layer_cnt = 0;
  const bool do_sp = subprof && (subprof_layer_cnt++ % 40 == 1);
  hipEvent_t sp_a = nullptr, sp_b = nullptr;
  float sp_gather = 0, sp_deq_gu = 0, sp_gu = 0, sp_swi = 0, sp_deq_dn = 0,
        sp_dn = 0, sp_epi = 0;
  auto sp_tic = [&]() { if (do_sp) (void)hipEventRecord(sp_a, stream_); };
  auto sp_toc = [&](float& acc) {
    if (!do_sp) return;
    (void)hipEventRecord(sp_b, stream_);
    (void)hipEventSynchronize(sp_b);
    float ms = 0;
    (void)hipEventElapsedTime(&ms, sp_a, sp_b);
    acc += ms;
  };
  if (do_sp) { (void)hipEventCreate(&sp_a); (void)hipEventCreate(&sp_b); }

  sp_tic();
  MoeCompactExactAndGatherF16(s_.ids, s_.routed_bounds, s_.routed_cursors,
                              s_.rows_token, s_.rows_slot, x_half, x_sorted,
                              n_tokens, used, E, H, stream_);
  sp_toc(sp_gather);

  const int gate_gt = static_cast<int>(l.ffn_gate_exps.type);
  const int down_gt = static_cast<int>(l.ffn_down_exps.type);
  const std::size_t down_exp_bytes =
      static_cast<std::size_t>(H) * QuantRowBytes(l.ffn_down_exps.type, F);
  __half* w_buf = moe_w_buf_[0];

  for (std::uint32_t e0 = 0; e0 < E; e0 += kMoeBlasLtChunkExperts) {
    const std::uint32_t e_cnt = std::min(kMoeBlasLtChunkExperts, E - e0);
    const std::uint32_t chunk_off = static_cast<std::uint32_t>(off_host[e0]);
    const std::uint32_t chunk_rows =
        static_cast<std::uint32_t>(off_host[e0 + e_cnt] - off_host[e0]);
    if (chunk_rows == 0) continue;

    // Phase 1: Dequant 4 experts Gate+Up (16 MiB, stays in 32 MiB MALL!) -> GEMM
    sp_tic();
    if (!DequantGateUpChunkToF16(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                 gate_gt, w_buf, e0, e_cnt, F, H, stream_)) {
      AssignError(error_msg, "MoE Gate+Up F16 dequant failed");
      return false;
    }
    sp_toc(sp_deq_gu);

    sp_tic();
    for (std::uint32_t i = 0; i < e_cnt; ++i) {
      const std::uint32_t cnt = counts_host_[e0 + i];
      if (cnt == 0) continue;
      const std::size_t abs_off = static_cast<std::size_t>(off_host[e0 + i]);
      const std::size_t rel_off = abs_off - chunk_off;
      if (!blaslt_->GemmF16(w_buf + static_cast<std::size_t>(i) * 2U * F * H,
                            x_sorted + abs_off * H, gu_chunk + rel_off * 2U * F,
                            static_cast<int>(2U * F), static_cast<int>(cnt),
                            static_cast<int>(H), error_msg)) {
        return false;
      }
    }
    sp_toc(sp_gu);

    // Phase 2: SwiGLU in MALL (gu_chunk -> up_chunk)
    sp_tic();
    SwigluInterleavedF16(gu_chunk, up_chunk, chunk_rows, F, stream_);
    sp_toc(sp_swi);

    // Phase 3: Dequant 4 experts Down (8 MiB, stays in 32 MiB MALL!) -> GEMM
    sp_tic();
    const auto* dn_src =
        static_cast<const std::uint8_t*>(l.ffn_down_exps.data) +
        static_cast<std::size_t>(e0) * down_exp_bytes;
    if (!DequantRowsToF16(dn_src, down_gt, w_buf,
                          static_cast<std::size_t>(e_cnt) * H, F, stream_)) {
      AssignError(error_msg, "MoE Down F16 dequant failed");
      return false;
    }
    sp_toc(sp_deq_dn);

    sp_tic();
    for (std::uint32_t i = 0; i < e_cnt; ++i) {
      const std::uint32_t cnt = counts_host_[e0 + i];
      if (cnt == 0) continue;
      const std::size_t abs_off = static_cast<std::size_t>(off_host[e0 + i]);
      const std::size_t rel_off = abs_off - chunk_off;
      if (!blaslt_->GemmF16(w_buf + static_cast<std::size_t>(i) * H * F,
                            up_chunk + rel_off * F, down_sorted + abs_off * H,
                            static_cast<int>(H), static_cast<int>(cnt),
                            static_cast<int>(F), error_msg)) {
        return false;
      }
    }
    sp_toc(sp_dn);
  }

  if (!JoinSide(error_msg)) return false;
  moe_pending_ = (out == s_.block_out);
  moe_indexed_ = moe_pending_;
  if (!moe_pending_) {
    if (const auto shexp_half = std::exchange(shexp_out_half_, HcRow::F32);
        shexp_half != HcRow::F32) {
      const std::size_t elems = static_cast<std::size_t>(n_tokens) * H;
      auto* tmp = reinterpret_cast<std::uint16_t*>(s_.gate_e);
      (void)hipMemcpyAsync(tmp, s_.shexp_out, elems * sizeof(std::uint16_t),
                           hipMemcpyDeviceToDevice, stream_);
      if (shexp_half == HcRow::F16)
        WidenF16ToF32(reinterpret_cast<const __half*>(tmp), s_.shexp_out, elems, stream_);
      else
        WidenBf16ToF32(tmp, s_.shexp_out, elems, stream_);
    }
    sp_tic();
    MoeEpilogueIndexedVec4F16(down_sorted, s_.rows_slot, s_.weights, s_.shexp_out,
                              s_.router + E, E + 1, out, n_tokens, used, H,
                              stream_);
    sp_toc(sp_epi);
  }
  if (do_sp) {
    const float tot = sp_gather + sp_deq_gu + sp_gu + sp_swi + sp_deq_dn + sp_dn + sp_epi;
    std::fprintf(stderr,
      "[MOE_SUBPROF] n=%u | gather=%.2f deq_gu=%.2f gu=%.2f swi=%.2f deq_dn=%.2f dn=%.2f epi=%.2f | sum=%.2fms (40x=%.0fms)\n",
      n_tokens, sp_gather, sp_deq_gu, sp_gu, sp_swi, sp_deq_dn, sp_dn, sp_epi, tot, 40.0f * tot);
    (void)hipEventDestroy(sp_a);
    (void)hipEventDestroy(sp_b);
  }
  return true;
}

bool Executor::MoeExperts(const DeviceLayer& l, const float* x, float* out,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  const std::uint32_t slots = n_tokens * used;
  const auto rh_t0 = std::chrono::steady_clock::now();
  if (!RouteHints(n_tokens, error_msg)) {
    const auto index = LayerHandle(l).index();
    if (error_msg)
      *error_msg += index == ext::qwen::qwen4::Layer::kMtp
                        ? " (MTP layer)"
                        : " (layer " + std::to_string(index) + ")";
    return false;
  }
  if (CanUseHipBlasLtMoe(l, n_tokens) && counts_tokens_ == n_tokens) {
    return MoeExpertsBlasLt(l, x, out, n_tokens, error_msg);
  }
  // Tiled batches take the WMMA route: assignments compacted by expert
  // into 16-row padded buckets, token rows narrowed to F16 once, then the
  // F16 matrix-core GEMM per (expert, row tile).
  const auto rh_t1 = std::chrono::steady_clock::now();
  const bool wmma_experts = WmmaExperts(l, n_tokens);
  if (wmma_experts) {
    static const bool wsp_env = [] {
      const char* v = std::getenv("GUFO_SUBPROF");
      return v != nullptr && v[0] == '1';
    }();
    static int wsp_cnt = 0;
    const bool wsp = wsp_env && n_tokens >= 4096 && (wsp_cnt++ % 40 == 1);
    if (wsp) {
      const double rh_ms =
          std::chrono::duration<double, std::milli>(rh_t1 - rh_t0).count();
      std::fprintf(stderr, "[MOE_RH] n=%u route_hints_host=%.2fms\n", n_tokens,
                   rh_ms);
    }
    hipEvent_t we[4]{};
    if (wsp) { for (auto& e : we) (void)hipEventCreate(&e); (void)hipEventRecord(we[0], stream_); }
    RoutedCompact(s_.ids, s_.expert_counts, s_.routed_bounds, s_.routed_cursors,
                  s_.rows_token, s_.rows_slot, n_tokens, used, c.num_experts,
                  stream_);
    // The GEMMs read F16 token rows: the router's F16 GEMM (or the mix)
    // usually left them in s_.x_half already.
    if (!(half_src_ == x && half_rows_ == n_tokens &&
          half_cols_ == c.hidden_size && !half_bf16_)) {
      NarrowActivations(x, s_.x_half, false,
                        static_cast<std::size_t>(n_tokens) * c.hidden_size,
                        stream_);
      half_src_ = x;
      half_rows_ = n_tokens;
      half_cols_ = c.hidden_size;
      half_bf16_ = false;
    }
    const auto* x_half = static_cast<const __half*>(s_.x_half);
    // Prefill pairs the gate/up projections and applies SwiGLU without
    // materializing the gate; decode-time batches keep separate projections.
    auto* up_half = reinterpret_cast<__half*>(s_.up_e);
    if (wsp) (void)hipEventRecord(we[1], stream_);
    const WeightType gate_type = l.ffn_gate_exps.type == GgmlType::kQ5_K
                                     ? WeightType::kQ5_K
                                     : WeightType::kQ4_K;
    // At most 15 padding rows per expert. The existing FP32 workspace
    // holds twice the unpadded slot count when used as FP16.
    if (routed_wide_tiles_ && n_tokens >= 2048 &&
        n_tokens <= options_.max_batch &&
        c.hidden_size == 2048 && c.expert_ff == 512 && c.num_experts == 256 &&
        used == 8 && gate_type == WeightType::kQ4_K &&
        l.ffn_down_exps.type == GgmlType::kQ4_K && pp::Enabled()) {
      RoutedCompactQ4K(
          l.ffn_gate_exps.data, l.ffn_up_exps.data, l.ffn_down_exps.data,
          x_half, s_.routed_tiles, routed_wide_tiles_, s_.routed_bounds,
          s_.rows_token, s_.rows_slot, up_half,
          reinterpret_cast<__half*>(s_.down_e), stream_, wsp ? we[2] : nullptr);
    } else {
      const bool gated_ok =
          routed_wide_tiles_ != 0
              ? RoutedGatedF16Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data,
                                   gate_type, x_half, s_.routed_tiles,
                                   routed_wide_tiles_, s_.routed_bounds,
                                   s_.rows_token, s_.rows_slot, up_half,
                                   c.expert_ff, c.hidden_size, stream_)
              : (RoutedF16Gemm(l.ffn_gate_exps.data, gate_type, x_half,
                               s_.routed_tiles, routed_n_tiles_,
                               routed_tile_rows_, s_.routed_bounds,
                               s_.rows_token, s_.rows_slot, nullptr, s_.gate_e,
                               nullptr, c.expert_ff, c.hidden_size, stream_) &&
                 RoutedF16Gemm(l.ffn_up_exps.data, gate_type, x_half,
                               s_.routed_tiles, routed_n_tiles_,
                               routed_tile_rows_, s_.routed_bounds,
                               s_.rows_token, s_.rows_slot, s_.gate_e, nullptr,
                               up_half, c.expert_ff, c.hidden_size, stream_));
      if (!gated_ok) {
        AssignError(error_msg, "routed F16 gate/up GEMM failed");
        return false;
      }
      if (wsp)
        (void)hipEventRecord(we[2], stream_);
      const WeightType down_type =
          l.ffn_down_exps.type == GgmlType::kQ4_K   ? WeightType::kQ4_K
          : l.ffn_down_exps.type == GgmlType::kQ8_0 ? WeightType::kQ8_0
          : l.ffn_down_exps.type == GgmlType::kQ5_K ? WeightType::kQ5_K
                                                    : WeightType::kQ5_1;
      // Prefill takes the gate/up map's 128-token tiles: each wave decodes its
      // rows' weights once for up to 128 tokens.
      const bool wide_down = routed_wide_tiles_ != 0;
      // The down projection's rows are F16 too: the epilogue reads half the
      // bytes of the largest routed intermediate.
      if (!RoutedF16Gemm(l.ffn_down_exps.data, down_type, up_half,
                         s_.routed_tiles,
                         wide_down ? routed_wide_tiles_ : routed_n_tiles_,
                         wide_down ? 128 : routed_tile_rows_, s_.routed_bounds,
                         s_.rows_slot, s_.rows_slot, nullptr, nullptr,
                         reinterpret_cast<__half*>(s_.down_e), c.hidden_size,
                         c.expert_ff, stream_)) {
        AssignError(error_msg, "routed F16 down GEMM failed");
        return false;
      }
    }
    if (wsp) {
      (void)hipEventRecord(we[3], stream_);
      (void)hipEventSynchronize(we[3]);
      float a=0, b=0, c0=0;
      (void)hipEventElapsedTime(&a, we[0], we[1]);
      (void)hipEventElapsedTime(&b, we[1], we[2]);
      (void)hipEventElapsedTime(&c0, we[2], we[3]);
      std::fprintf(stderr, "[WMMA_MOE_SUBPROF] n=%u wide_tiles=%u | compact=%.2f pair_gu=%.2f down=%.2f | sum=%.2fms (40x=%.0fms)\n",
                   n_tokens, routed_wide_tiles_, a, b, c0, a+b+c0, 40.0f*(a+b+c0));
      for (auto& e : we) (void)hipEventDestroy(e);
    }
  } else {
    if (!GatedExperts(l.ffn_gate_exps, l.ffn_up_exps, x, s_.ids, s_.gate_e,
                      n_tokens, used, error_msg)) {
      return false;
    }
    // The down projection sees one (token, slot) row per expert id.
    if (!Experts(l.ffn_down_exps, s_.gate_e, s_.ids, s_.down_e, slots, 1,
                 n_tokens, error_msg)) {
      return false;
    }
  }
  // The epilogue reads the shared expert's output.
  if (!JoinSide(error_msg))
    return false;
  MoeEpilogueRows(out, n_tokens, wmma_experts);
  return true;
}

void Executor::MoeEpilogueRows(float* out, std::uint32_t n_tokens,
                               bool half_down) const {
  const Config& c = config();
  const std::uint32_t used = c.num_experts_used;
  if (!(half_down && out == s_.block_out) &&
      shexp_out_half_ != HcRow::F32) {
    const auto shexp_half = std::exchange(shexp_out_half_, HcRow::F32);
    const std::size_t elems = static_cast<std::size_t>(n_tokens) * c.hidden_size;
    auto* tmp = reinterpret_cast<std::uint16_t*>(s_.gate_e);
    (void)hipMemcpyAsync(tmp, s_.shexp_out, elems * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream_);
    if (shexp_half == HcRow::F16)
      WidenF16ToF32(reinterpret_cast<const __half*>(tmp), s_.shexp_out, elems, stream_);
    else
      WidenBf16ToF32(tmp, s_.shexp_out, elems, stream_);
  }
  if (half_down) {
    // The combine that follows folds this epilogue into its own pass when
    // it takes the F16 route (Combine); otherwise it runs here.
    moe_pending_ = out == s_.block_out;
    moe_indexed_ = false;
    if (!moe_pending_) {
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, n_tokens, used, c.hidden_size,
                         stream_);
    }
  } else if (MatrixRows(n_tokens)) {
    MoeEpilogueVec4(s_.down_e, s_.weights, s_.shexp_out,
                    s_.router + c.num_experts, c.num_experts + 1, out, n_tokens,
                    used, c.hidden_size, stream_);
  } else if (moe_defer_ok_ && out == s_.block_out &&
             used <= kFusedMoeEpilogueSlots) {
    // The combine that follows computes it inside the next fused mixer
    // (Combine), or launches it there.
    moe_vec_pending_ = true;
  } else {
    MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
                c.num_experts + 1, out, n_tokens, used, c.hidden_size, stream_);
  }
}

void Executor::PendingMoeEpilogue(std::uint32_t n_tokens) const {
  const Config& c = config();
  MoeEpilogue(s_.down_e, s_.weights, s_.shexp_out, s_.router + c.num_experts,
              c.num_experts + 1, s_.block_out, n_tokens, c.num_experts_used,
              c.hidden_size, stream_);
}

bool Executor::KeepHiddenRow(Session& session, std::uint32_t row,
                             std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      row >= std::max(options_.max_speculative, max_copy_rows())) {
    AssignError(error_msg, "invalid kept trunk hidden row");
    return false;
  }
  if (row == 0)
    return true;
  const auto dim = std::size_t{config().HcDim()};
  return Check(
      hipMemcpyAsync(session.mtp_.target_hidden,
                     session.mtp_.target_hidden + row * dim,
                     dim * sizeof(float), hipMemcpyDeviceToDevice, stream_),
      "kept hidden row", error_msg);
}

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_, options_.max_speculative)) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(hipMemcpyAsync(hidden.data(), session.mtp_.target_hidden,
                              hidden.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::MtpHead(const DeviceMixer& head, const float* res, bool token,
                       bool candidates, const Session* draft,
                       std::string* error_msg) const {
  const ext::qwen::qwen4::MtpHeadArgs args{head, res, token, candidates, draft};
  return stages_->MtpHead(StageCtx(nullptr, 1, error_msg), args);
}

bool Executor::DefaultMtpHead(const DeviceMixer& head, const float* res,
                              bool token, bool candidates, const Session* draft,
                              std::string* error_msg) const {
  const std::uint32_t prefix = model_->draft_output().rows;
  const std::uint32_t rows = draft != nullptr
                                 ? prefix + speculative::kDraftVocabExtraRows
                                 : model_->output().rows;
  if (!HcMix(head, res, false, s_.mixed, nullptr, 1, error_msg)) {
    return false;
  }
  const float sketch_margin =
      candidates ? kDraftSketchSampledMargin : kDraftSketchMargin;
  if (draft != nullptr) {
    if (!DraftLogits(*draft, s_.mixed, s_.logits, true, error_msg,
                     sketch_margin)) {
      return false;
    }
  } else {
    const auto& out_w = !model_->output_q4k().empty() ? model_->output_q4k()
                                                      : model_->output();
    const auto& sketch = model_->draft_sketch();
    if (sketch.codes != nullptr && sketch.rows >= out_w.rows &&
        out_w.type == GgmlType::kQ4_K && out_w.format_state == nullptr &&
        out_w.cols <= 3072) {
      Q8Input q;
      if (!Quantize(s_.mixed, 1, out_w.cols, &q, error_msg))
        return false;
      if (q4n_mmq_q4_K_sketch_vec_preq(
              sketch.codes, sketch.scales, sketch.row_scales, out_w.data,
              q.data, s_.logits, sketch.counters, static_cast<int>(out_w.rows),
              static_cast<int>(out_w.cols), sketch_margin, stream_) != 0) {
        AssignError(error_msg, "Q4_K full draft head sketch failed");
        return false;
      }
    } else if (!Dense(out_w, s_.mixed, s_.logits, 1, error_msg)) {
      return false;
    }
  }
  const auto count = std::min<std::uint32_t>(rows, kMtpCandidates);
  if (candidates) {
    MtpTopCandidates(s_.logits, s_.mtp_ids, s_.mtp_scratch_ids, s_.mtp_scores,
                     rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(s_.mtp_ids, count, prefix, draft->mtp_.draft_ids,
                    speculative::kDraftVocabExtraRows, stream_);
  }
  if (token) {
    Argmax(s_.logits, s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
    ArgmaxConfidence(s_.logits, s_.mtp_token, rows, stream_);
    if (draft != nullptr)
      RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1, prefix,
                    draft->mtp_.draft_ids, speculative::kDraftVocabExtraRows,
                    stream_);
    if (!Check(hipMemcpyAsync(mtp_token_host_, s_.mtp_token,
                              2 * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                              stream_),
               "draft token download", error_msg)) {
      return false;
    }
  }
  if (candidates) {
    static_assert(offsetof(MtpCandidateLogits, logits) ==
                  kMtpCandidates * sizeof(std::uint32_t));
    const auto bytes =
        offsetof(MtpCandidateLogits, logits) + count * sizeof(float);
    if (!Check(hipMemcpyAsync(mtp_candidates_host_, s_.mtp_ids, bytes,
                              hipMemcpyDeviceToHost, stream_),
               "draft candidates download", error_msg)) {
      return false;
    }
  }
  return true;
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& pass, std::string* error_msg,
                   bool synchronize) const {
  // Every pass (and so every capture) ends with its weight prefetches joined.
  const auto body = [&] {
    struct Join {
      const Executor* executor;
      ~Join() { executor->JoinPrefetch(); }
    } join{this};
    return pass();
  };
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if (synchronize && (key & (std::uint64_t{1} << 40)) == 0) {
        auto dispatch = DispatchState();
        const auto before = SavedDispatch();
        if (!body())
          return false;
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      // Overlapped launches verify that their side stream joined this
      // capture (see Moe). An exception must end the HIP capture too, not
      // merely clear our flag, or subsequent requests inherit a live capture.
      struct CaptureScope {
        const Executor* executor;
        hipStream_t origin;
        bool active{true};
        ~CaptureScope() {
          executor->capturing_ = false;
          if (active) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(origin, &abandoned);
            if (abandoned != nullptr)
              (void)hipGraphDestroy(abandoned);
          }
        }
      } capture_scope{this, stream_};
      capturing_ = true;
      const bool ok = body();
      capturing_ = false;
      const auto capture_status =
          hipStreamEndCapture(capture_scope.origin, &captured);
      capture_scope.active = false;
      if (!Check(capture_status, "graph capture end", error_msg) || !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        return false;
      }
      const bool instantiated =
          Check(hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0),
                "graph instantiate", error_msg);
      // ROCm 10.1/10.2 bug workaround (gufo PR #1935 / ROCm/rocm-systems#15758):
      // hipGraphInstantiate leaves the null stream fence dirty, forcing a
      // system-scope barrier on later eager launches until queried.
      (void)hipStreamQuery(nullptr);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!enqueued &&
        !Check(hipGraphLaunch(exec, stream_), "graph launch", error_msg)) {
      return false;
    }
  } else {
    if (!body()) {
      return false;
    }
    session.warmed_.insert(key);
  }
  if (synchronize && std::exchange(step_prefetch_, false))
    PrefetchStep();
  return !synchronize ||
         Check(hipStreamSynchronize(stream_), "forward", error_msg);
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg,
                       std::span<PrefillCheckpoint* const> checkpoints,
                       std::span<const std::int32_t> next,
                       InGraphVerify in_graph_verify) const {
  // Only this call's PLE layer, or its first layer hook, may start the
  // prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    bool& deferred;
    ~NextHint() {
      hint = {};
      deferred = false;
    }
  } next_hint{prefetch_next_, prefetch_deferred_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  if (!DrainPendingVerify(error_msg)) {
    return false;
  }
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  ++logits_gen_;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  for (std::size_t i = 0; i < checkpoints.size(); ++i) {
    const auto* checkpoint = checkpoints[i];
    if (checkpoints.size() > kMaxPassCheckpoints || checkpoint == nullptr ||
        mode != ForwardMode::kPrefill || checkpoint->source != &session ||
        checkpoint->tokens > n ||
        (i != 0 && checkpoint->tokens <= checkpoints[i - 1]->tokens) ||
        checkpoint->state->position_ !=
            session.position_ + checkpoint->tokens) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
  }
  if (n == 0 || n > pass_rows() ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  // A wide pass runs on the wide scratch set; ReleaseWidePasses() leaves it
  // mapped until the pass is done.
  struct WidePassScope {
    const Executor* executor;
    bool wide;
    ~WidePassScope() {
      if (wide) {
        executor->UseScratch(executor->narrow_s_);
        executor->scratch_rows_ = executor->narrow_batch_;
        executor->wide_pass_running_ = false;
      }
    }
  } wide_scope{this, n > narrow_batch_};
  if (wide_scope.wide) {
    wide_pass_running_ = true;
    scratch_rows_ = options_.max_batch;
    UseScratch(wide_s_);
  }
  if (n_logits > n || n_logits > options_.max_logit_rows) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_ + n,
                session.mtp_enabled_ ? session.mtp_.position + n : 0,
                error_msg))
    return false;
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != start_pos) {
    AssignError(error_msg,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs, and the
  // n-gram reader can still be writing pinned rows. Drain both before another
  // request reuses those buffers, and drop the pass's deferred residual, MoE
  // and Q8 state so the next pass does not consume it. Successful forwards
  // already synchronize below and need no additional wait.
  struct PinnedInputGuard {
    const Executor* executor;
    hipStream_t stream;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed) {
        if (executor->ple_pending_)
          (void)executor->WaitPle(nullptr);
        (void)hipStreamSynchronize(stream);
        // The next forward must not reuse this pass's deferred scratch.
        executor->defer_residual_ = false;
        executor->res_deferred_ = false;
        executor->block_out_half_ = HcRow::F32;
        executor->shexp_out_half_ = HcRow::F32;
        executor->moe_pending_ = false;
        executor->moe_indexed_ = false;
        executor->xn_q8_skipped_ = false;
        executor->res_bf16_ = false;
        executor->half_bf16_ = false;
        executor->DropReadyQ8();
      }
    }
  } pinned_inputs{this, stream_};
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        c.compress_ratio > 0 ? end / c.compress_ratio : session.blocks_);
  }
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  // A decode pass rebuilds a pending rollback's recurrent state itself;
  // every decode-sized pass passes the word, so captured graphs read it.
  const bool lazy_gdn = lazy_rollback_ && n <= kVecBatch;
  if ((!lazy_gdn || prefill_phase || !checkpoints.empty()) &&
      !MaterializeGdn(session, error_msg))
    return false;
  if (lazy_gdn && session.rollback_table_ == nullptr &&
      !UploadRollbackTable(session, error_msg))
    return false;
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  control_host_->gdn_keep = session.gdn_pending_.exchange(0);
  // A decode pass leaves its recurrent state as update rows for the next one
  // (GdnChainWords) and stores it only when the chain is full, or when it
  // rebuilt a wide verification's rollback.
  const bool chain = lazy_gdn && !prefill_phase && checkpoints.empty();
  if (chain && session.ring_allocation_ == nullptr &&
      !AllocateGdnRing(session, error_msg))
    return false;
  const bool flush = chain && (session.chain_rows_ + n > kGdnChainRows ||
                               control_host_->gdn_keep != 0);
  const bool use_tree = !prefill_phase && speculative && chain &&
                        session.tree_active_ && n >= 2 && n <= kVecBatch;
  control_host_->tree = use_tree ? session.tree_words_host_ : TreeTopologyWords{};
  control_host_->gdn_chain = {chain ? session.gdn_conv_pending_ : 0,
                              session.chain_start_,
                              chain ? session.chain_rows_ : 0, flush};
  if (chain)
    session.gdn_conv_pending_ = 0;
  struct GdnKeepScope {
    const std::uint32_t*& word;
    const GdnChainWords*& chain;
    const TreeTopologyWords*& tree;
    ~GdnKeepScope() {
      word = nullptr;
      chain = nullptr;
      tree = nullptr;
    }
  } gdn_keep_scope{gdn_keep_, gdn_chain_, tree_words_};
  gdn_keep_ = lazy_gdn ? &session.control_->gdn_keep : nullptr;
  gdn_chain_ = chain ? &session.control_->gdn_chain : nullptr;
  tree_words_ = use_tree ? &session.control_->tree : nullptr;
  gdn_table_ = session.rollback_table_;
  gdn_layers_ = session.linear_.data();
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;
  const std::uint32_t complete =
      c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : 0;
  // Every pass pools the blocks it completes, before the budget too, so the
  // raw ring never holds more than one incomplete block between passes.
  const std::uint32_t pool_grid =
      complete > session.blocks_ ? complete - session.blocks_ : 0;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = !prefill_phase && n <= kVecBatch &&
                     pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  const LoopAdapter* loop_ad_fwd = model_->loop_adapter();
  bool want_el_skip = false;
  if (prefill_phase) {
    session.echolock_burst_ =
        loop_ad_fwd ? loop_ad_fwd->echolock_burst_lock : 1;
    session.echolock_halted_ = false;
    session.echolock_p2_synced_ = false;
  } else if (loop_ad_fwd != nullptr && loop_ad_fwd->num_passes == 3 &&
             loop_ad_fwd->echolock_mode >= 1) {
    const bool allow_skip =
        (!speculative || (loop_ad_fwd->echolock_mode >= 2 && chain));
    if (session.echolock_burst_ > 0) {
      --session.echolock_burst_;
      session.echolock_halted_ = false;
    } else if (session.echolock_sr_clean_ < loop_ad_fwd->echolock_tau_sr &&
               session.echolock_exit_cos_ >= loop_ad_fwd->echolock_tau_cos) {
      session.echolock_halted_ = allow_skip;
      want_el_skip = allow_skip;
    } else {
      session.echolock_halted_ = false;
      session.echolock_burst_ =
          std::max(0, loop_ad_fwd->echolock_burst_lock - 1);
    }
  }
  if (want_el_skip && !session.echolock_p2_synced_ && chain) {
    // One-time Pass 1 -> Pass 2 GDN state & ring sync when entering halted regime
    const std::size_t st_bytes =
        GdnRollbackRowFloats(0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim) * sizeof(float);
    const std::size_t cv_bytes =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels() * sizeof(float);
    const std::size_t rg_bytes =
        kGdnChainSlots * GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim) * sizeof(float);
    for (std::uint32_t m = 0; m < 12; ++m) {
      const std::uint32_t sil = 28u + (m / 3u) * 4u + (m % 3u);
      const std::uint32_t dil = sil + 16u;
      const auto& sl = session.linear_[sil];
      auto& dl = session.linear_[dil];
      LaunchLoopCopyBytes(dl.state, sl.state, st_bytes, stream_);
      LaunchLoopCopyBytes(dl.conv_state, sl.conv_state, cv_bytes, stream_);
      if (sl.ring && dl.ring) {
        LaunchLoopCopyBytes(dl.ring, sl.ring, rg_bytes, stream_);
      }
      for (std::uint32_t r = 0; r < 7; ++r) {
        if (sl.conv_snapshots.rows[r] && dl.conv_snapshots.rows[r]) {
          LaunchLoopCopyBytes(dl.conv_snapshots.rows[r], sl.conv_snapshots.rows[r], cv_bytes, stream_);
        }
      }
    }
    session.echolock_p2_synced_ = true;
  } else if (!want_el_skip && !prefill_phase) {
    session.echolock_p2_synced_ = false;
  }
  struct EchoLockPassScope {
    bool& flag;
    bool prev;
    ~EchoLockPassScope() { flag = prev; }
  } el_scope{echolock_skip_pass2_, echolock_skip_pass2_};
  echolock_skip_pass2_ = want_el_skip;
  const InGraphVerify active_igv =
      (speculative && n_logits > 0 && n_logits <= 8 && logits == nullptr &&
       InGraphVerifyReady(in_graph_verify))
          ? in_graph_verify
          : InGraphVerify::kNone;
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{chain} << 36) |
                            (std::uint64_t{want_el_skip} << 38) |
                            (std::uint64_t{use_tree} << 39) |
                            (static_cast<std::uint64_t>(active_igv) << 41);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      (!ple_vram_ && graph && c.ple_layer > 0)
          ? static_cast<std::uint32_t>(c.ple_layer)
          : 0;
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
  }
  const bool prof = PhaseProfileEnabled() && !prefill_phase;
  const auto t_ple0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, error_msg, checkpoints,
                       graph && !ple_vram_, active_igv);
  };
  // The prefix is already queued. Wait once before the suffix so recording
  // its graph can reuse these pinned rows while the eager pass executes.
  if (graph && ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  static const bool async_verify_enabled = [] {
    const char* e = std::getenv("GUFO_ASYNC_VERIFY");
    return e != nullptr && std::string_view(e) != "0";
  }();
  const bool defer_verify_sync = async_verify_enabled && !prefill_phase &&
                                 speculative && n_logits > 0 &&
                                 logits == nullptr && loop_ad_fwd == nullptr &&
                                 active_igv == InGraphVerify::kNone;
  const auto t_body0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  const bool was_graph_hit = graph && session.graphs_.contains(key);
  step_prefetch_ = graph && decode_prefetch_ && !speculative && n == 1;
  if (!Run(session, key, graph && !OpProfEnabled(), body, error_msg, !defer_verify_sync)) {
    return false;
  }
  if (defer_verify_sync) {
    verify_stream_pending_ = true;
  }
  const auto t_body1 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  if (prof) {
    auto& st = GetFwdProf();
    st.calls += 1;
    st.total_n += n;
    if (was_graph_hit) st.graph_hits += 1;
    st.ple_us += std::chrono::duration<double, std::micro>(t_body0 - t_ple0).count();
    st.body_us += std::chrono::duration<double, std::micro>(t_body1 - t_body0).count();
  }
  if (chain) {
    if (flush) {
      session.chain_start_ =
          (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
      session.chain_rows_ = 0;
    }
    session.chain_rows_ += n;
  }
  session.chain_spec_ = chain && speculative;
  if (!prefill_phase && loop_ad_fwd != nullptr &&
      loop_ad_fwd->num_passes == 3 && loop_ad_fwd->echolock_mode >= 1 &&
      loop_ad_fwd->h_echolock_stats != nullptr) {
    session.echolock_sr_clean_ = loop_ad_fwd->h_echolock_stats[0];
    session.echolock_exit_cos_ = loop_ad_fwd->h_echolock_stats[1];
  }
  if (n_logits > 0 && logits != nullptr) {
    const auto t_cp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
    if (prof) {
      const auto t_cp1 = std::chrono::steady_clock::now();
      GetFwdProf().copy_us += std::chrono::duration<double, std::micro>(t_cp1 - t_cp0).count();
    }
  }
  if (prof) GetFwdProf().DumpIfReady();

  session.position_ += n;
  if (c.compress_ratio > 0) {
    session.blocks_ = complete;
  }
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    static const bool fast_mtp_pf = [] {
      const char* e = std::getenv("GUFO_MTP_PREFILL_FAST");
      return e == nullptr || std::string_view(e) != "0";
    }();
    PrefillPhase draft_phase(fast_mtp_pf);
    const auto t_mtp0 = OpProfEnabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
    if (OpProfEnabled() && n >= 256) {
      (void)hipStreamSynchronize(stream_);
      const double mtp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_mtp0).count();
      std::fprintf(stderr, "[PP_MTP_KV] n=%u mtp_kv=%.1fms\n", n, mtp_ms);
      std::fflush(stderr);
    }
  }
  pinned_inputs.completed = true;
  return true;
}

std::vector<std::uint32_t> Executor::LayerHookBoundaries(
    std::size_t groups) const {
  const Config& c = config();
  // The pass reads its PLE rows at that layer; until then the table read's
  // pinned buffers belong to it.
  const std::uint32_t first =
      c.ple_layer >= 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  std::vector<std::uint32_t> after;
  for (std::size_t k = 1; k < groups; ++k) {
    const auto layer =
        static_cast<std::uint32_t>(k * c.num_layers / groups) - 1;
    if (layer >= first && layer + 1 < c.num_layers &&
        (after.empty() || after.back() != layer))
      after.push_back(layer);
  }
  return after;
}

bool Executor::RunLayerHook(Session& session, std::string* error_msg) const {
  // The host may read pinned buffers this pass still copies from (the PLE
  // rows), and `between` rewrites them: finish the queued layers first.
  if (!Check(hipStreamSynchronize(stream_), "layer hook sync", error_msg))
    return false;
  // Everything that carries one layer's output into the next: the scratch
  // views and the producer bookkeeping.
  const Scratch base = s_;
  const auto xn_half = xn_half_;
  const auto inject_parts = inject_parts_;
  const auto inject_fused = inject_fused_;
  const auto q8_slot = q8_slot_;
  const auto xn_ready = xn_q8_ready_;
  const auto mixed_ready = mixed_q8_ready_;
  const auto pending = pending_combine_;
  const auto moe_pending = moe_pending_;
  const auto moe_indexed = moe_indexed_;
  const auto shexp_out_half = shexp_out_half_;
  const auto block_out_half = block_out_half_;
  const auto xn_q8_skipped = xn_q8_skipped_;
  const auto res_bf16 = res_bf16_;
  const auto half_bf16 = half_bf16_;
  const auto moe_defer_ok = moe_defer_ok_;
  const auto moe_vec_pending = moe_vec_pending_;
  const auto counts_tokens = counts_tokens_;
  const auto defer = defer_residual_;
  const auto deferred = res_deferred_;
  const auto shexp_half = shexp_half_ready_;
  const auto selected = selected_logits_;
  const auto wide_rows = wide_rows_;
  const auto prefetch_next = prefetch_next_;
  // A decode's Forward clears both on return.
  const bool prefetch_deferred = prefetch_deferred_;
  const auto routed_max_rows = routed_max_rows_;
  const auto routed_n_tiles = routed_n_tiles_;
  const auto routed_wide_tiles = routed_wide_tiles_;
  const auto routed_tile_rows = routed_tile_rows_;
  const auto routed_tile_cols = routed_tile_cols_;
  const bool phase = prefill_phase;
  // Decode rows, MTP verification and batched chains included, stay below
  // kHookParkedRows of the shared scratch. Park those rows of the buffers
  // this pass still reads: the residual stream, the inject parts, the wide
  // combine's norm in xn_half/xn_q8t (otherwise xn), and a deferred residual
  // update in block_out/hc_defer_w.
  const Config& c = config();
  constexpr std::size_t kParked = kHookParkedRows;
  struct Parked {
    void* buffer;
    std::size_t bytes;
  };
  std::vector<Parked> parked{
      {s_.res, kParked * c.HcDim() * sizeof(float)},
      {s_.inject,
       kParked * c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float)}};
  if (xn_half) {
    parked.push_back({s_.xn_half, kParked * c.HcDim() * sizeof(__half)});
    parked.push_back({s_.xn_q8t, Q8TiledBytes(kParked, c.HcDim())});
  } else {
    parked.push_back({s_.xn, kParked * c.HcDim() * sizeof(float)});
  }
  if (deferred) {
    parked.push_back({s_.block_out, kParked * c.hidden_size * sizeof(float)});
    parked.push_back({s_.hc_defer_w, kParked * c.hc_count * sizeof(float)});
  }
  if (model_->loop_adapter() != nullptr) {
    parked.push_back({s_.loop_anchor, kParked * c.HcDim() * sizeof(float)});
    parked.push_back({s_.loop_s_prev, kParked * c.HcDim() * sizeof(float)});
    parked.push_back({s_.loop_s0, kParked * c.HcDim() * sizeof(float)});
    parked.push_back({s_.loop_mid, kParked * LoopAdapter::kMidFloatsPerRow * sizeof(float)});
  }
  if (hook_park_ == nullptr) {
    const std::size_t loop_extra =
        model_->loop_adapter() != nullptr
            ? kParked * (3 * c.HcDim() + LoopAdapter::kMidFloatsPerRow) * sizeof(float)
            : 0;
    const std::size_t most =
        loop_extra +
        kParked * (c.HcDim() * (sizeof(float) + sizeof(__half)) +
                   c.hc_count * HcInjectParts(c.hidden_size) * sizeof(float) +
                   c.hidden_size * sizeof(float) + c.hc_count * sizeof(float)) +
        Q8TiledBytes(kParked, c.HcDim());
    if (!Check(hipMalloc(&hook_park_, most), "layer hook park", error_msg))
      return false;
  }
  auto* at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    LaunchLoopCopyBytes(at, p.buffer, p.bytes, stream_);
    at += p.bytes;
  }
  if (!Check(hipStreamSynchronize(stream_), "layer hook park sync", error_msg))
    return false;
  // A pass ends with no deferred work; hand `between` that state. Moving the
  // hook out also keeps a decode inside it from yielding again.
  inject_fused_ = nullptr;
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};
  defer_residual_ = false;
  res_deferred_ = false;
  shexp_half_ready_ = false;
  moe_pending_ = false;
  moe_indexed_ = false;
  shexp_out_half_ = HcRow::F32;
  block_out_half_ = HcRow::F32;
  xn_q8_skipped_ = false;
  res_bf16_ = false;
  half_bf16_ = false;
  moe_defer_ok_ = false;
  moe_vec_pending_ = false;
  counts_tokens_ = 0;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  std::vector<std::uint32_t> saved_ple_rows;
  if (ple_vram_ && c.ple_layer >= 0 && ple_rows_host_ != nullptr) {
    const std::size_t total_ple =
        static_cast<std::size_t>(options_.max_batch) * c.ple_heads;
    saved_ple_rows.assign(ple_rows_host_, ple_rows_host_ + total_ple);
  }
  auto hook = std::move(hook_);
  hook_ = {};
  {
    // Decode entry points other than Forward rely on the decode phase
    // outside any pass; prefill routes would also grow arenas a graph
    // capture forbids.
    PrefillPhase decode_phase(false);
    hook();
  }
  hook_ = std::move(hook);
  if (!saved_ple_rows.empty()) {
    std::copy_n(saved_ple_rows.data(), saved_ple_rows.size(), ple_rows_host_);
  }
  prefill_phase = phase;
  UseScratch(base);
  if (!Check(hipStreamSynchronize(stream_), "layer hook pre-unpark sync", error_msg))
    return false;
  at = static_cast<std::uint8_t*>(hook_park_);
  for (const auto& p : parked) {
    LaunchLoopCopyBytes(p.buffer, at, p.bytes, stream_);
    at += p.bytes;
  }
  if (!Check(hipGetLastError(), "layer hook unpark", error_msg))
    return false;
  xn_half_ = xn_half;
  inject_parts_ = inject_parts;
  inject_fused_ = inject_fused;
  q8_slot_ = q8_slot;
  xn_q8_ready_ = xn_ready;
  mixed_q8_ready_ = mixed_ready;
  pending_combine_ = pending;
  moe_pending_ = moe_pending;
  moe_indexed_ = moe_indexed;
  shexp_out_half_ = shexp_out_half;
  block_out_half_ = block_out_half;
  xn_q8_skipped_ = xn_q8_skipped;
  res_bf16_ = res_bf16;
  half_bf16_ = half_bf16;
  moe_defer_ok_ = moe_defer_ok;
  moe_vec_pending_ = moe_vec_pending;
  counts_tokens_ = counts_tokens;
  defer_residual_ = defer;
  res_deferred_ = deferred;
  shexp_half_ready_ = shexp_half;
  selected_logits_ = selected;
  wide_rows_ = wide_rows;
  prefetch_next_ = prefetch_next;
  routed_max_rows_ = routed_max_rows;
  routed_n_tiles_ = routed_n_tiles;
  routed_wide_tiles_ = routed_wide_tiles;
  routed_tile_rows_ = routed_tile_rows;
  routed_tile_cols_ = routed_tile_cols;
  UseYarn(session);
  prefetch_deferred_ = false;
  if (prefetch_deferred) {
    PrefetchPle(session, prefetch_next_);
    prefetch_next_ = {};
  }
  return true;
}

void Executor::CaptureDflash(
    std::uint32_t il, const float* res, std::uint32_t n, bool wide,
    std::span<PrefillCheckpoint* const> checkpoints, bool from_mixed) const {
  const auto& layers = options_.dflash2_layers;
  int slot = -1;
  if (const auto it = std::find(layers.begin(), layers.end(), il);
      it != layers.end()) {
    slot = static_cast<int>(it - layers.begin());
  } else if (!wide && echolock_skip_pass2_ && model_->loop_adapter() != nullptr &&
             model_->loop_adapter()->num_passes == 3 &&
             model_->loop_adapter()->echolock_mode >= 2) {
    if (il == 36) slot = 0;
    else if (il == 40) slot = 1;
  } else if (wide && prompt_split_active_ && model_->loop_adapter() != nullptr &&
             model_->loop_adapter()->num_passes == 3) {
    // K9.6 prompt_split_active_ dflash remap (Pass 0 -> slots 0, 1; Coda -> slots 2, 3, 4)
    if (il == 20) slot = 0;
    else if (il == 24) slot = 1;
  }
  if (slot < 0 || n == 0)
    return;
  DflashFeatures f;
  if (!wide) {
    f = LastDflashFeatures(false);
    f.ranges[0].rows = std::min(n, kWideRows);
  } else {
    // windows ending at each checkpoint and at the pass end, merged
    f.data = dflash_wide_;
    std::array<std::pair<std::uint32_t, std::uint32_t>, kMaxPassCheckpoints + 1>
        w{};
    std::size_t nw = 0;
    for (const auto* c : checkpoints)
      if (nw < kMaxPassCheckpoints && c->tokens <= n)
        w[nw++] = {c->tokens > kDflashPrefillRows
                       ? c->tokens - kDflashPrefillRows
                       : 0U,
                   c->tokens};
    w[nw++] = {n > kDflashPrefillRows ? n - kDflashPrefillRows : 0U, n};
    std::sort(w.begin(), w.begin() + nw);
    std::uint32_t row = 0;
    for (std::size_t i = 0; i < nw; ++i) {
      auto [lo, hi] = w[i];
      if (f.count &&
          lo < f.ranges[f.count - 1].first + f.ranges[f.count - 1].rows) {
        auto& last = f.ranges[f.count - 1];
        const auto end = std::max(last.first + last.rows, hi);
        row += end - (last.first + last.rows);
        last.rows = end - last.first;
        continue;
      }
      f.ranges[f.count++] = {lo, hi - lo, row};
      row += hi - lo;
    }
  }
  for (std::uint32_t i = 0; i < f.count; ++i) {
    _Float16* dst = (wide ? dflash_wide_ : dflash_small_) +
                    std::size_t{f.ranges[i].row} * d2::kFeat;
    if (from_mixed)
      d2::CopyF32ToF16Slot(stream_, res, static_cast<int>(f.ranges[i].first),
                           static_cast<int>(f.ranges[i].rows), dst,
                           d2::kFeat, slot);
    else
      d2::HcMean(stream_, res, static_cast<int>(f.ranges[i].first),
                 static_cast<int>(f.ranges[i].rows), dst, d2::kFeat, slot);
  }
  dflash_last_[wide ? 1 : 0] = f;
}

bool Executor::ApplyLoopBeforeLayer(std::uint32_t il, const Scratch& sc,
                                    std::uint32_t rows, bool halt_t2,
                                    bool record_echolock,
                                    std::string* error_msg) const {
  const LoopAdapter* ad = model_->loop_adapter();
  if (ad == nullptr || rows == 0) return true;
  const std::size_t vec_bytes =
      static_cast<std::size_t>(rows) * LoopAdapter::kHcDim * sizeof(float);
  auto* temp_bf16 = reinterpret_cast<std::uint16_t*>(sc.qkvz);
  if (il == LoopAdapter::kCoreStart) {
    DropReadyQ8();
    LaunchLoopCopyBytes(sc.loop_anchor, sc.res, vec_bytes, stream_);
    return Check(hipGetLastError(), "loop anchor save", error_msg);
  }
  if (il == LoopAdapter::kCoreEnd) {
    DropReadyQ8();
    LaunchLoopCopyBytes(sc.loop_s_prev, sc.res, vec_bytes, stream_);
    if (ad->loop_cd_omega != 0.0f) {
      LaunchLoopCopyBytes(sc.loop_s0, sc.res, vec_bytes, stream_);
    }
    const int slot = ad->GateSlot(1, halt_t2);
    LaunchLoopWorkspaceEntry(*ad, slot, sc.loop_anchor,
                             sc.loop_s_prev, sc.res, temp_bf16, sc.loop_mid,
                             rows, stream_);
    LaunchLoopPreprojectMixers(*ad, sc.loop_s_prev, temp_bf16, sc.loop_mid,
                               rows, stream_);
    return Check(hipGetLastError(), "loop pass 1 entry", error_msg);
  }
  const std::uint32_t coda_start = ad->CodaStart();
  if (il == coda_start) {
    DropReadyQ8();
    if (ad->loop_cd_omega != 0.0f) {
      LaunchLoopCdHidden(sc.loop_s0, sc.res, ad->loop_cd_omega,
                         ad->loop_cd_outlier_thresh, ad->eps, rows, stream_);
      return Check(hipGetLastError(), "loop cd hidden", error_msg);
    }
    return true;
  }
  if (il > LoopAdapter::kCoreEnd && il < coda_start) {
    const std::uint32_t rel = il - LoopAdapter::kCoreStart;
    const std::uint32_t pass_idx = rel / LoopAdapter::kCoreLen;
    const std::uint32_t in_core = rel % LoopAdapter::kCoreLen;
    if (pass_idx == 2 && in_core == 0 && record_echolock) {
      // sc.loop_s_prev still holds Pass 0 output; sc.res holds Pass 1 output!
      LaunchLoopEchoLockMetric(sc.loop_s_prev, sc.res, ad->d_echolock_stats,
                               ad->eps, rows, stream_);
    }
    if (halt_t2 && pass_idx == 1) {
      if (in_core == 3 || in_core == 7 || in_core == 11 || in_core == 15) {
        DropReadyQ8();
        const int m_idx = static_cast<int>(in_core / 4);
        const float* mid_slice =
            sc.loop_mid + static_cast<std::size_t>(m_idx) * rows * 128;
        LaunchLoopApplyMixer(*ad, 2, m_idx, mid_slice, sc.res, rows, stream_);
        return Check(hipGetLastError(), "loop t2 mixer", error_msg);
      }
      return true;
    }
    if (halt_t2 && pass_idx == 2) {
      return true;
    }
    if (in_core == 0) {
      DropReadyQ8();
      LaunchLoopCopyBytes(sc.loop_s_prev, sc.res, vec_bytes, stream_);
      const int slot = ad->GateSlot(pass_idx, false);
      LaunchLoopWorkspaceEntry(*ad, slot, sc.loop_anchor, sc.loop_s_prev,
                               sc.res, temp_bf16, sc.loop_mid, rows, stream_);
      LaunchLoopPreprojectMixers(*ad, sc.loop_s_prev, temp_bf16, sc.loop_mid,
                                 rows, stream_);
      return Check(hipGetLastError(), "loop pass entry", error_msg);
    }
    if (in_core == 3 || in_core == 7 || in_core == 11 || in_core == 15) {
      DropReadyQ8();
      const int slot = ad->GateSlot(pass_idx, false);
      const int m_idx = static_cast<int>(in_core / 4);
      const float* mid_slice =
          sc.loop_mid + static_cast<std::size_t>(m_idx) * rows * 128;
      LaunchLoopApplyMixer(*ad, slot, m_idx, mid_slice, sc.res, rows, stream_);
      return Check(hipGetLastError(), "loop mixer", error_msg);
    }
  }
  return true;
}

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           std::string* error_msg,
                           std::span<PrefillCheckpoint* const> checkpoints,
                           bool embeddings_ready,
                           InGraphVerify in_graph_verify) const {
  UseYarn(session);
  const Config& c = config();
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(session.control_, control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  PassCheckpoints pass_rows;
  for (const auto* checkpoint : checkpoints)
    pass_rows.tokens[pass_rows.count++] = checkpoint->tokens;
  const LoopAdapter* body_loop = model_->loop_adapter();
  const bool ps_active =
      prefill_phase && !speculative && first_layer == 0 &&
      end_layer == c.num_layers && body_loop != nullptr &&
      body_loop->num_passes == 3 && body_loop->prompt_split_mode > 0 &&
      n >= body_loop->prompt_split_min_tokens;
  struct PromptSplitGuard {
    bool& flag;
    bool prev;
    PromptSplitGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
    ~PromptSplitGuard() { flag = prev; }
  } ps_guard(prompt_split_active_, ps_active);
  const bool use_bf16_res =
      Bf16ResEnabled() && prefill_phase && !speculative && !capturing_ &&
      !dflash2() && !ps_active && !prompt_layer_hook_ && body_loop == nullptr &&
      first_layer == 0 && end_layer == c.num_layers && wide_mixer_ &&
      MatrixRows(n) && c.hc_count == 4 && c.hidden_size % 128 == 0 &&
      c.hidden_size <= 2560 && n <= options_.max_batch;
  struct ResBf16Guard {
    bool& flag;
    ~ResBf16Guard() { flag = false; }
  } res_bf16_guard{res_bf16_};
  const std::size_t res_elems = static_cast<std::size_t>(n) * c.HcDim();
  const auto enter_bf16_res = [&]() {
    if (!use_bf16_res || res_bf16_) return;
    NarrowActivations(s_.res, s_.xn, /*bf16=*/true, res_elems, stream_);
    (void)hipMemcpyAsync(s_.res, s_.xn, res_elems * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream_);
    res_bf16_ = true;
  };
  const auto exit_bf16_res = [&]() {
    if (!res_bf16_) return;
    (void)hipMemcpyAsync(s_.xn, s_.res, res_elems * sizeof(std::uint16_t),
                         hipMemcpyDeviceToDevice, stream_);
    WidenBf16ToF32(reinterpret_cast<const std::uint16_t*>(s_.xn), s_.res,
                   res_elems, stream_);
    res_bf16_ = false;
  };
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  bool deferred_attn_strip = false;
  const bool op_prof = OpProfEnabled() && (n >= 256 || (!prefill_phase && n_logits > 0));
  auto& op = GetOpProf();
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer* view = &layers[il];
    if (prompt_layer_hook_ && prefill_phase &&
        !PromptLayer(il, n, &view, error_msg))
      return false;
    const DeviceLayer& l = *view;
    if (c.IsPleLayer(il)) exit_bf16_res();
    if (op_prof && c.IsPleLayer(il)) op.MarkStart(stream_);
    if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, speculative, error_msg,
                                 embeddings_ready, checkpoints)) {
      return false;
    }
    const LoopAdapter* cur_loop = model_->loop_adapter();
    if (ps_active && il == LoopAdapter::kCoreEnd) {
      // K9.6 Prompt-Split State-Fork: replicate Pass 0 (12..27) KV/Indexer/BlockK
      // and GDN (live + PrefillCheckpoints) into Pass 1 (28..43) and Pass 2 (44..59),
      // then jump directly to Coda (il == 60).
      PromptSplitKvForkArgs kv_fork{};
      for (int m = 0; m < 4; ++m) {
        const auto& sa = session.attention_[15 + 4 * m];
        auto& d1 = session.attention_[31 + 4 * m];
        auto& d2 = session.attention_[47 + 4 * m];
        kv_fork.src_k[m] = sa.k_cache;
        kv_fork.src_v[m] = sa.v_cache;
        kv_fork.src_ik[m] = sa.index_k;
        kv_fork.src_bk[m] = sa.block_k;
        kv_fork.dst1_k[m] = d1.k_cache;
        kv_fork.dst1_v[m] = d1.v_cache;
        kv_fork.dst1_ik[m] = d1.index_k;
        kv_fork.dst1_bk[m] = d1.block_k;
        kv_fork.dst2_k[m] = d2.k_cache;
        kv_fork.dst2_v[m] = d2.v_cache;
        kv_fork.dst2_ik[m] = d2.index_k;
        kv_fork.dst2_bk[m] = d2.block_k;
      }
      kv_fork.start_pos = start_pos;
      kv_fork.n_tokens = n;
      kv_fork.kv_dim = c.AttentionKvDim();
      kv_fork.idx_dim = c.indexer_head_dim;
      kv_fork.idx_cap = session.index_capacity_;
      const std::uint32_t first_bk = session.blocks_;
      const std::uint32_t end_bk =
          c.compress_ratio > 0 ? (start_pos + n) / c.compress_ratio : first_bk;
      kv_fork.first_block = first_bk;
      kv_fork.n_blocks = end_bk > first_bk ? (end_bk - first_bk) : 0u;
      LaunchLoopPromptSplitKvFork(kv_fork, stream_);

      const std::size_t state_bytes =
          static_cast<std::size_t>(GdnRollbackRowFloats(
              0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim)) *
          sizeof(float);
      const std::size_t conv_bytes =
          static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
          c.SsmConvChannels() * sizeof(float);
      for (std::uint32_t m = 0; m < 12; ++m) {
        const std::uint32_t sil = 12u + (m / 3u) * 4u + (m % 3u);
        LaunchLoopCopyBytes(session.linear_[sil + 16u].state,
                            session.linear_[sil].state, state_bytes, stream_);
        LaunchLoopCopyBytes(session.linear_[sil + 32u].state,
                            session.linear_[sil].state, state_bytes, stream_);
        LaunchLoopCopyBytes(session.linear_[sil + 16u].conv_state,
                            session.linear_[sil].conv_state, conv_bytes, stream_);
        LaunchLoopCopyBytes(session.linear_[sil + 32u].conv_state,
                            session.linear_[sil].conv_state, conv_bytes, stream_);
        for (const auto* checkpoint : checkpoints) {
          LaunchLoopCopyBytes(checkpoint->state->linear_[sil + 16u].state,
                              checkpoint->state->linear_[sil].state,
                              state_bytes, stream_);
          LaunchLoopCopyBytes(checkpoint->state->linear_[sil + 32u].state,
                              checkpoint->state->linear_[sil].state,
                              state_bytes, stream_);
          LaunchLoopCopyBytes(checkpoint->state->linear_[sil + 16u].conv_state,
                              checkpoint->state->linear_[sil].conv_state,
                              conv_bytes, stream_);
          LaunchLoopCopyBytes(checkpoint->state->linear_[sil + 32u].conv_state,
                              checkpoint->state->linear_[sil].conv_state,
                              conv_bytes, stream_);
        }
      }
      if (!Check(hipGetLastError(), "prompt split state fork", error_msg))
        return false;
      normed = false;
      il = 59;
      continue;
    }
    const bool rec_el = cur_loop != nullptr && !prefill_phase &&
                        cur_loop->num_passes == 3 && cur_loop->echolock_mode >= 1;
    if (cur_loop != nullptr && !ps_active &&
        !ApplyLoopBeforeLayer(il, s_, n, echolock_skip_pass2_, rec_el, error_msg)) {
      return false;
    }
    if (echolock_skip_pass2_ && il == 44) {
      EchoLockKvCopyArgs kv_args{};
      for (int m = 0; m < 4; ++m) {
        const auto& sa = session.attention_[31 + 4 * m];
        auto& da = session.attention_[47 + 4 * m];
        kv_args.src_k[m] = sa.k_cache;
        kv_args.src_v[m] = sa.v_cache;
        kv_args.src_ik[m] = sa.index_k;
        kv_args.src_bk[m] = sa.block_k;
        kv_args.dst_k[m] = da.k_cache;
        kv_args.dst_v[m] = da.v_cache;
        kv_args.dst_ik[m] = da.index_k;
        kv_args.dst_bk[m] = da.block_k;
      }
      kv_args.d_pos = &session.control_->position;
      kv_args.kv_dim = c.AttentionKvDim();
      kv_args.idx_dim = c.indexer_head_dim;
      kv_args.idx_cap = session.index_capacity_;
      kv_args.compress_ratio = c.compress_ratio;
      LaunchLoopEchoLockKvForward(kv_args, n, stream_);
      if (gdn_chain_ != nullptr) {
        EchoLockGdnCopyArgs gdn_args{};
        for (std::uint32_t m = 0; m < 12; ++m) {
          const std::uint32_t sil = 28u + (m / 3u) * 4u + (m % 3u);
          const std::uint32_t dil = sil + 16u;
          gdn_args.src_state[m] = session.linear_[sil].state;
          gdn_args.dst_state[m] = session.linear_[dil].state;
          gdn_args.src_ring[m] = session.linear_[sil].ring;
          gdn_args.dst_ring[m] = session.linear_[dil].ring;
          gdn_args.src_conv[m] = session.linear_[sil].conv_state;
          gdn_args.dst_conv[m] = session.linear_[dil].conv_state;
        }
        gdn_args.d_conv_table =
            session.rollback_table_ ? (session.rollback_table_ + c.num_layers) : nullptr;
        gdn_args.d_chain = gdn_chain_;
        gdn_args.state_floats = static_cast<std::uint32_t>(
            GdnRollbackRowFloats(0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim));
        gdn_args.ring_row_floats = static_cast<std::uint32_t>(
            GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim));
        gdn_args.conv_floats = static_cast<std::uint32_t>(
            (c.ssm_conv_kernel - 1) * c.SsmConvChannels());
        gdn_args.n_rows = n;
        gdn_args.speculative = speculative ? 1u : 0u;
        LaunchLoopEchoLockGdnForward(gdn_args, stream_);
      }
      normed = false;
      il = 59;
      continue;
    }
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input directly.
    const bool dmtp_mixed_il =
        dflash2() && options_.dflash2_post_next_hc_mix &&
        std::find(options_.dflash2_layers.begin(),
                  options_.dflash2_layers.end(),
                  il) != options_.dflash2_layers.end();
    const bool half_only =
        !dmtp_mixed_il && WidePrefill(n) && n <= options_.max_batch &&
        l.linear &&
        ((DenseF16Route(l.ssm_in, n) && l.ssm_in.lora == nullptr) ||
         (!speculative && CanUseHipBlasLtGdnIn(l, n))) &&
        (l.ssm_alpha_beta.type == GgmlType::kF16 ||
         CanUseHipBlasLtSmallF32(l.ssm_alpha_beta, n)) &&
        l.ssm_alpha_beta.cols == l.ssm_in.cols;
    const bool attn_no_q8 =
        !dmtp_mixed_il && prefill_phase && WidePrefill(n) &&
        n <= options_.max_batch && !speculative &&
        ((l.linear && CanUseHipBlasLtGdnIn(l, n)) ||
         (!l.linear && CanUseHipBlasLtAttnQkv(l, n)));
    if (op_prof) op.MarkStart(stream_);
    mix_next_ = l.linear ? &l.ssm_in : &l.attn_qkv;
    bool mixed_ok = false;
    if (deferred_attn_strip) {
      deferred_attn_strip = false;
      mixed_ok = CombineAndHcMixStripped(s_.res, l.hc_attn,
                                         InjectWeights(l.hc_attn), s_.mixed,
                                         s_.inject, n, error_msg, half_only,
                                         false, attn_no_q8);
    } else {
      if (!normed) exit_bf16_res();
      mixed_ok = HcMix(l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n,
                       error_msg, half_only, false, attn_no_q8);
    }
    mix_next_ = nullptr;
    if (op_prof) op.MarkEnd(OpProfStats::kHcAttn, stream_);
    if (!mixed_ok)
      return false;
    // The mixer settled the residual (a decode pass's last combine runs in
    // it): the drafter's features of this layer's input.
    if (dflash2())
      CaptureDflash(il,
                    options_.dflash2_post_next_hc_mix ? s_.mixed : s_.res,
                    n, prefill_phase, checkpoints,
                    options_.dflash2_post_next_hc_mix);
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile.
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                checkpoints.empty();
    if (l.linear) {
      GdnCheckpoint capture;
      for (const auto* checkpoint : checkpoints) {
        capture.state[capture.count] = checkpoint->state->linear_[il].state;
        capture.history[capture.count] =
            checkpoint->state->linear_[il].conv_state;
        capture.tokens[capture.count++] = checkpoint->tokens;
      }
      if (op_prof) op.MarkStart(stream_);
      if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, false, true, capture)) {
        return false;
      }
      if (op_prof) op.MarkEnd(OpProfStats::kGdn, stream_);
    } else {
      if (op_prof) op.MarkStart(stream_);
      if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg,
                          last_attention, false, true, pass_rows)) {
        return false;
      }
      if (op_prof) op.MarkEnd(OpProfStats::kQsa, stream_);
    }

    const LoopAdapter* loop_ad = model_->loop_adapter();
    const bool skip_p2_moe =
        echolock_skip_pass2_ && speculative && il >= 44 && il < 60;
    const bool loop_settle =
        (loop_ad != nullptr && loop_ad->SettlesAfter(il)) || skip_p2_moe;
    const float* next_norm =
        (il + 1 < c.num_layers && !loop_settle)
            ? (c.IsPleLayer(il + 1) ? nullptr
                                    : layers[il + 1].hc_attn.norm.f32())
            : nullptr;
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and each checkpoint's frontier row consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed = std::max(96U, n_logits);
    const char* full_dump_env = std::getenv("GUFO_DUMP_DFLASH_FULL");
    const bool full_dump = full_dump_env != nullptr && *full_dump_env != '\0';
    const auto skipped = !full_dump && prefill_phase && !session.mtp_enabled_ &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      if (skip_p2_moe) {
        Combine(s_.res, nullptr, rows, nullptr, nullptr);
        return true;
      }
      defer_residual_ =
          stages_->MoeDefersEpilogue(StageCtx(&l, rows, error_msg));
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert).
      const bool ffn_half_only =
          prefill_phase && defer_residual_ && rows <= options_.max_batch &&
          (l.router.type == GgmlType::kF16 ||
           CanUseHipBlasLtSmallF32(l.router, rows)) &&
          CanUseHipBlasLtSharedExpert(l, rows);
      const bool ffn_no_q8 =
          prefill_phase && defer_residual_ && rows <= options_.max_batch &&
          WmmaExperts(l, rows) && CanUseHipBlasLtSharedExpert(l, rows);
      const bool no_f32 =
          ffn_half_only ||
          (prefill_phase && defer_residual_ && rows <= options_.max_batch &&
           l.router.type == GgmlType::kF16 &&
           l.shexp_gate.type == GgmlType::kQ8_0 &&
           l.shexp_up.type == GgmlType::kQ8_0 &&
           l.shexp_gate.lora == nullptr && l.shexp_up.lora == nullptr);
      if (skipped == 0 && rows == n) enter_bf16_res();
      bool mixed_ok = false;
      if (CanStripCombineHcMix(l.hc_ffn, rows)) {
        if (op_prof) op.MarkStart(stream_);
        mix_next_ = &l.router;
        mixed_ok = CombineAndHcMixStripped(s_.res, l.hc_ffn,
                                           InjectWeights(l.hc_ffn), s_.mixed,
                                           s_.inject, rows, error_msg,
                                           ffn_half_only, no_f32, ffn_no_q8);
        mix_next_ = nullptr;
        if (op_prof) op.MarkEnd(OpProfStats::kHcFfn, stream_);
      } else {
        if (op_prof) op.MarkStart(stream_);
        Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
                &l.hc_ffn);
        if (op_prof) op.MarkEnd(OpProfStats::kCombine, stream_);
        if (op_prof) op.MarkStart(stream_);
        mix_next_ = &l.router;
        mixed_ok = HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows,
                         error_msg, ffn_half_only, no_f32, ffn_no_q8);
        mix_next_ = nullptr;
        if (op_prof) op.MarkEnd(OpProfStats::kHcFfn, stream_);
      }
      // A decode pass's MoE epilogue runs in the next layer's fused mixer
      // when the combine below joins it.
      moe_defer_ok_ = !prefill_phase && next_norm != nullptr &&
                      il + 1 < end_layer &&
                      FusedMixer(layers[il + 1].hc_attn, rows);
      if (op_prof) op.MarkStart(stream_);
      const bool moe_ok =
          mixed_ok && Moe(l, s_.mixed, s_.block_out, rows, error_msg);
      moe_defer_ok_ = false;
      if (op_prof) op.MarkEnd(OpProfStats::kMoe, stream_);
      if (!moe_ok) {
        moe_vec_pending_ = false;
        return false;
      }
      // The next layer's attention mixer follows the MoE epilogue.
      if (il + 1 < end_layer)
        Prefetch(rows, &layers[il + 1].hc_attn.down, kPrefetchMixerBytes);
      // The next layer's mixer follows in this pass (without a PLE step:
      // next_norm is null before a PLE layer). Defer Combine into layer il+1's
      // MALL-resident strip-tiled Combine+HcMix when eligible.
      const bool can_defer_strip =
          skipped == 0 && rows == n && il + 1 < end_layer &&
          next_norm != nullptr && !dflash2() &&
          model_->loop_adapter() == nullptr && !c.IsPleLayer(il + 1) &&
          CanStripCombineHcMix(layers[il + 1].hc_attn, rows);
      if (can_defer_strip) {
        deferred_attn_strip = true;
      } else {
        if (op_prof) op.MarkStart(stream_);
        Combine(s_.res, next_norm, rows, next_inject,
                il + 1 < end_layer ? &layers[il + 1].hc_attn : nullptr);
        if (op_prof) op.MarkEnd(OpProfStats::kCombine, stream_);
      }
      return true;
    };
    if (skipped != 0) {
      exit_bf16_res();
      // Row windows to finish: one ending at each checkpoint frontier (at
      // least 96 rows from a 128-row tile start) and the requested tail.
      std::vector<std::pair<std::uint32_t, std::uint32_t>> windows;
      for (const auto* checkpoint : checkpoints) {
        const auto end = checkpoint->tokens;
        if (end > skipped)
          break;
        windows.emplace_back(end > 96 ? (end - 96) / 128 * 128 : 0U, end);
      }
      windows.emplace_back(skipped, n);
      std::vector<std::pair<std::uint32_t, std::uint32_t>> merged;
      for (const auto& window : windows) {
        if (!merged.empty() && window.first <= merged.back().second)
          merged.back().second = std::max(merged.back().second, window.second);
        else
          merged.push_back(window);
      }
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      const Scratch base = s_;
      for (const auto& [first, end] : merged) {
        if (first == 0) {
          UseScratch(base);
        } else {
          auto rows = RowScratch(base, first);
          rows.inject =
              base.inject + std::size_t{first} * c.hc_count * inject_parts_;
          UseScratch(rows);
        }
        if (!finish(end - first))
          return false;
      }
    } else if (!finish(n)) {
      return false;
    }
    normed = next_norm != nullptr;
    // A pass whose n-gram rows were not prefetched (a prompt's first) waits
    // for the table read at the PLE layer: yield right after it as well.
    if (hook_ && prefill_phase && il + 1 < c.num_layers &&
        (std::ranges::binary_search(hook_layers_, il) ||
         (ple_cold_ && c.IsPleLayer(il))) &&
        !RunLayerHook(session, error_msg))
      return false;
  }
  exit_bf16_res();
  if (end_layer < c.num_layers) {
    return true;
  }
  if (const char* full_dump_env = std::getenv("GUFO_DUMP_DFLASH_FULL");
      full_dump_env != nullptr && *full_dump_env != '\0' &&
      prefill_phase && dflash2()) {
    PrefillPhase head_dump_phase(false);
    const DeviceMixer& head = model_->hc_head();
    for (std::uint32_t r0 = 0; r0 < n; r0 += 8U) {
      const std::uint32_t cnt = std::min(8U, n - r0);
      if (!HcMix(head, s_.res + static_cast<std::size_t>(r0) * c.HcDim(),
                 false, s_.block_out + static_cast<std::size_t>(r0) * c.hidden_size,
                 nullptr, cnt, error_msg)) {
        return false;
      }
    }
    (void)hipStreamSynchronize(stream_);
    std::vector<float> h_mix(static_cast<std::size_t>(n) * c.hidden_size);
    if (hipMemcpy(h_mix.data(), s_.block_out, h_mix.size() * sizeof(float),
                  hipMemcpyDeviceToHost) == hipSuccess) {
      dump_head_hid_.resize(h_mix.size());
      for (std::size_t idx = 0; idx < h_mix.size(); ++idx) {
        dump_head_hid_[idx] = static_cast<_Float16>(h_mix[idx]);
      }
    }
  }
  for (auto* checkpoint : checkpoints) {
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                              s_.res + std::size_t{checkpoint->tokens -
                                                   checkpoint->hidden_rows} *
                                           c.HcDim(),
                              std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                  sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !Dense(model_->output(), s_.mixed, s_.logits, 1, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept =
      std::min(!checkpoints.empty() && checkpoints.back()->tokens < n
                   ? n - checkpoints.back()->tokens
                   : n,
               options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  // DMTP slot 4 (target layer 39): post_next_hc_mix is model_->hc_head().
  const bool dmtp_final_reuse_head =
      dflash2() && options_.dflash2_post_next_hc_mix && !prefill_phase &&
      n_logits == n && n > 0;
  if (dflash2() && options_.dflash2_post_next_hc_mix &&
      !dmtp_final_reuse_head) {
    const auto f = LastDflashFeatures(prefill_phase);
    if (f.data != nullptr && f.count > 0) {
      const DeviceMixer& head = model_->hc_head();
      for (std::uint32_t i = 0; i < f.count; ++i) {
        const std::uint32_t first = f.ranges[i].first;
        const std::uint32_t total = f.ranges[i].rows;
        const std::uint32_t dst_row = f.ranges[i].row;
        for (std::uint32_t done = 0; done < total;) {
          const std::uint32_t cnt =
              std::min(total - done, options_.max_batch);
          if (!HcMix(head,
                     s_.res + static_cast<std::size_t>(first + done) * c.HcDim(),
                     false, s_.mixed, nullptr, cnt, error_msg)) {
            return false;
          }
          d2::CopyF32ToF16Slot(
              stream_, s_.mixed, 0, static_cast<int>(cnt),
              (prefill_phase ? dflash_wide_ : dflash_small_) +
                  static_cast<std::size_t>(dst_row + done) * d2::kFeat,
              d2::kFeat, 4);
          done += cnt;
        }
      }
    }
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (op_prof) op.MarkStart(stream_);
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg)) {
      return false;
    }
    if (op_prof) op.MarkEnd(OpProfStats::kHcHead, stream_);
    if (dmtp_final_reuse_head) {
      CaptureDflash(c.num_layers, s_.mixed, n, false, {}, true);
    }
    if (op_prof) op.MarkStart(stream_);
    if (!Dense(model_->output(), s_.mixed, s_.logits, n_logits, error_msg)) {
      return false;
    }
    if (op_prof) op.MarkEnd(OpProfStats::kLmHead, stream_);
    if (op_prof) op.MarkStart(stream_);
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    } else if (!download_logits && in_graph_verify == InGraphVerify::kGreedy &&
               ingraph_argmax_dev_ != nullptr && n_logits <= 8) {
      FastBatchedArgmaxGather(s_.logits, s_.mtp_argmax, ingraph_argmax_dev_,
                              n_logits, c.vocab_size, stream_);
    } else if (!download_logits && in_graph_verify == InGraphVerify::kSampled &&
               ingraph_candidates_dev_ != nullptr &&
               verification_ids_ != nullptr &&
               verification_scratch_ids_ != nullptr && n_logits <= 8) {
      GreedyPenaltyRows empty_pen{};
      VerificationCandidates(s_.logits, empty_pen, verification_ids_,
                             verification_scratch_ids_,
                             ingraph_candidates_dev_, n_logits, c.vocab_size,
                             stream_);
    }
  }
  if (op_prof) { op.MarkEnd(OpProfStats::kVerify, stream_); op.Dump(n, n_logits); }
  return true;
}

bool Executor::MaterializeGdn(const Session& session, std::string* error_msg,
                              bool chain) const {
  const Config& c = config();
  if (chain && (session.chain_rows_ != 0 || session.gdn_conv_pending_ != 0)) {
    GdnChainLayers layers;
    for (const auto& l : session.linear_) {
      if (l.state == nullptr)
        continue;
      if (layers.count == GdnChainLayers::kMax) {
        AssignError(error_msg, "too many recurrent layers to chain");
        return false;
      }
      layers.state[layers.count] = l.state;
      layers.ring[layers.count++] = l.ring;
    }
    ApplyGdnChains(layers, session.chain_start_, session.chain_rows_,
                   c.ssm_num_k_heads, c.ssm_num_v_heads, stream_);
    session.chain_start_ =
        (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
    session.chain_rows_ = 0;
    if (const auto conv = std::exchange(session.gdn_conv_pending_, 0)) {
      const std::size_t conv_elems =
          static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
      for (const auto& l : session.linear_) {
        if (l.state != nullptr &&
            !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[conv - 1],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg))
          return false;
      }
    }
    if (!Check(hipGetLastError(), "recurrent chain", error_msg) ||
        !Check(hipStreamSynchronize(stream_), "recurrent chain", error_msg))
      return false;
  }
  const std::uint32_t keep = session.gdn_pending_.exchange(0);
  if (keep == 0)
    return true;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  GdnRestoreLayers batch;
  bool fits = conv_elems <= UINT32_MAX;
  for (const auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (batch.count == GdnRestoreLayers::kMax) {
      fits = false;
      break;
    }
    batch.state[batch.count] = l.state;
    batch.rows[batch.count] = l.state_snapshots;
    batch.conv[batch.count] = l.conv_state;
    batch.conv_src[batch.count++] = l.conv_snapshots.rows[keep - 1];
  }
  const bool batched =
      fits &&
      RestoreGdnLayers(batch, keep, c.ssm_num_k_heads, c.ssm_num_v_heads,
                       static_cast<std::uint32_t>(conv_elems), stream_);
  for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
    const auto& l = session.linear_[il];
    if (l.state == nullptr)
      continue;
    RestoreGdnState(l.state, l.state_snapshots, keep, c.ssm_num_k_heads,
                    c.ssm_num_v_heads, stream_);
    if (!Check(hipGetLastError(), "state rollback", error_msg) ||
        !Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[keep - 1],
                              conv_elems * sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "conv rollback", error_msg))
      return false;
  }
  return Check(hipGetLastError(), "state rollback", error_msg) &&
         Check(hipStreamSynchronize(stream_), "state rollback", error_msg);
}

bool Executor::CommitTreePath(Session& session,
                              std::span<const std::uint32_t> win_rows,
                              std::uint32_t total_n,
                              std::string* error_msg,
                              bool copy_vlog) const {
  const Config& c = config();
  const std::uint32_t keep = static_cast<std::uint32_t>(win_rows.size());
  session.ClearTreeTopology();
  if (keep == 0 || keep > total_n || total_n > kVecBatch) {
    AssignError(error_msg, "invalid UBTree winning path");
    return false;
  }
  const std::uint32_t last_node = win_rows[keep - 1];
  bool non_prefix = false;
  for (std::uint32_t r = 0; r < keep; ++r) {
    if (win_rows[r] != r) non_prefix = true;
  }
  if (c.ple_layer >= 0) {
    const NgramHistory& final_ng = session.tree_ngrams_[last_node];
    if (keep == total_n) {
      session.ngram_ = final_ng;
    } else {
      session.ngram_snapshots_[keep - 1] = final_ng;
    }
  }
  if (!non_prefix) {
    return true;
  }
  // Non-prefix alternate branch won! Compact QSA + GDN + PLE + DFlash2 + Logits in ONE compute kernel:
  TreeCompactArgs& tc = *tree_compact_host_;
  tc = {};
  for (std::uint32_t r = 0; r < keep; ++r) tc.win_rows[r] = win_rows[r];
  tc.keep = keep;
  tc.base_pos = session.spec_base_;
  tc.kv_dim = c.AttentionKvDim();
  tc.idx_dim = c.indexer_head_dim;
  tc.idx_cap = session.index_capacity_;
  tc.pass_chain_slot =
      (session.chain_start_ + session.chain_rows_ + kGdnChainSlots - total_n) %
      kGdnChainSlots;
  tc.ring_row_floats = static_cast<std::uint32_t>(
      GdnRollbackRowFloats(1, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim));
  tc.conv_floats = static_cast<std::uint32_t>(
      (c.ssm_conv_kernel - 1) * c.SsmConvChannels());
  if (c.ple_layer >= 0) {
    const std::uint32_t hist = c.PleConvHistory();
    float* dst_ple = (keep == total_n) ? session.ple_history_
                                       : session.ple_snapshots_.rows[keep - 1];
    if (dst_ple != nullptr && s_.tree_ple_hist_before != nullptr &&
        s_.tree_ple_in != nullptr && hist <= 16u) {
      tc.ple_dst = dst_ple;
      tc.ple_hist = hist;
      tc.hc_dim = c.HcDim();
      for (std::uint32_t j = 0; j < hist; ++j) {
        const std::uint32_t idx = keep + j;
        tc.ple_src[j] =
            (idx < hist)
                ? (s_.tree_ple_hist_before + std::size_t{idx} * c.HcDim())
                : (s_.tree_ple_in + std::size_t{win_rows[idx - hist]} * c.HcDim());
      }
    }
  }
  if (dflash2() && dflash_small_ != nullptr) {
    tc.dflash_buf = reinterpret_cast<std::uint16_t*>(dflash_small_);
    tc.dflash_row_u16 = d2::kFeat;
  }
  if (copy_vlog) {
    tc.vlog_buf = const_cast<float*>(VerificationLogits());
    tc.vocab_size = c.vocab_size;
  } else {
    tc.vlog_buf = nullptr;
    tc.vocab_size = 0;
  }
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (model_->layers()[il].linear) {
      auto& ls = session.linear_[il];
      if (ls.state == nullptr || tc.num_gdn >= 56) continue;
      const std::uint32_t g = tc.num_gdn++;
      tc.gdn_ring[g] = ls.ring;
      tc.gdn_conv_src[g] = (last_node + 1 == total_n)
                               ? ls.conv_state
                               : ls.conv_snapshots.rows[last_node];
      tc.gdn_conv_dst[g] = (keep == total_n)
                               ? ls.conv_state
                               : ls.conv_snapshots.rows[keep - 1];
    } else {
      auto& as = session.attention_[il];
      if (as.k_cache == nullptr || tc.num_qsa >= 24) continue;
      const std::uint32_t qi = tc.num_qsa++;
      tc.qsa_k[qi] = as.k_cache;
      tc.qsa_v[qi] = as.v_cache;
      tc.qsa_ik[qi] = as.index_k;
    }
  }
  std::atomic_thread_fence(std::memory_order_release);
  LaunchCompactTreeState(tree_compact_dev_,
                         tc.num_qsa + tc.num_gdn + (copy_vlog ? 17u : 1u),
                         stream_);
  if (c.compress_ratio > 0) {
    session.blocks_ = std::min(session.blocks_, session.spec_base_ / c.compress_ratio);
  }
  return Check(hipGetLastError(), "tree state compact", error_msg);
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  // A chained verification's state rows stay pending: the chain drops the
  // rejected ones below.
  if (!MaterializeGdn(session, error_msg, false))
    return false;
  const bool chained = std::exchange(session.chain_spec_, false);
  if (session.continuation_hooks_ && keep < n) {
    const auto end = session.spec_base_ + keep;
    session.continuation_hooks_->BeforeWrite(
        false, end, session.position_,
        std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
  }
  session.spec_tokens_ = 0;
  if (logits != nullptr &&
      !Check(hipMemcpyAsync(
                 logits_host_,
                 VerificationLogits() +
                     static_cast<std::size_t>(keep - 1) * c.vocab_size,
                 c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_),
             "frontier download", error_msg)) {
    return false;
  }
  if (keep == n && logits == nullptr) {
    return true;
  }
  if (keep < n) {
    const std::size_t conv_elems =
        static_cast<std::size_t>(c.ssm_conv_kernel - 1) * c.SsmConvChannels();
    const std::size_t state_elems = GdnRollbackRowFloats(
        0, c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim);
    // A wide verification (ForwardWide) ran consecutive segments of at most
    // eight rows. Cut back within the segment holding the last kept row;
    // keeping a whole segment restores the next one's starting state.
    constexpr std::uint32_t kSegment =
        static_cast<std::uint32_t>(sizeof(RollbackRows::rows) /
                                   sizeof(float*)) +
        1;
    const std::uint32_t segment = (keep - 1) / kSegment;
    const std::uint32_t local = keep - segment * kSegment;
    const bool whole = local == std::min(kSegment, n - segment * kSegment);
    if (segment != 0 || whole) {
      if (n <= kSegment || wide_segments_.size() < (n - 1) / kSegment) {
        AssignError(error_msg, "rollback outside the wide verification");
        return false;
      }
    }
    const WideSegment* start = whole ? &wide_segments_[segment] : nullptr;
    const WideSegment* rows =
        !whole && segment != 0 ? &wide_segments_[segment - 1] : nullptr;
    const std::size_t slot = local - 1;
    // Within the first segment, the next decode pass rebuilds the state and
    // history from these rows itself (GdnPending); other readers apply the
    // rollback first (MaterializeGdn).
    bool batched = false;
    if (chained) {
      if (start != nullptr || rows != nullptr ||
          session.chain_rows_ < n - keep) {
        AssignError(error_msg, "chained rollback outside its pass");
        return false;
      }
      session.chain_rows_ -= n - keep;
      session.gdn_conv_pending_ = keep;
      batched = true;
    }
    if (!batched && start == nullptr && rows == nullptr && lazy_rollback_ &&
        session.rollback_table_ != nullptr && local < kSegment) {
      session.gdn_pending_ = local;
      batched = true;
    }
    // One launch restores every layer's state and history when it can.
    if (start == nullptr && !batched) {
      GdnRestoreLayers batch;
      bool fits = true;
      for (std::size_t il = 0; il < session.linear_.size() && fits; ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr)
          continue;
        if (batch.count == GdnRestoreLayers::kMax) {
          fits = false;
          break;
        }
        const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
        batch.state[batch.count] = l.state;
        batch.rows[batch.count] = rows ? rows->state[il] : l.state_snapshots;
        batch.conv[batch.count] = l.conv_state;
        batch.conv_src[batch.count++] = conv_rows.rows[slot];
      }
      batched =
          fits && conv_elems <= UINT32_MAX &&
          RestoreGdnLayers(batch, local, c.ssm_num_k_heads, c.ssm_num_v_heads,
                           static_cast<std::uint32_t>(conv_elems), stream_);
      if (batched && !Check(hipGetLastError(), "state rollback", error_msg))
        return false;
    }
    for (std::size_t il = 0; il < session.linear_.size() && !batched; ++il) {
      auto& l = session.linear_[il];
      if (l.state == nullptr) {
        continue;
      }
      if (start != nullptr) {
        if (!Check(hipMemcpyAsync(l.state, start->state_start[il],
                                  state_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "state rollback", error_msg) ||
            !Check(hipMemcpyAsync(l.conv_state, start->conv_start[il],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg))
          return false;
        continue;
      }
      const auto& state_rows = rows ? rows->state[il] : l.state_snapshots;
      const auto& conv_rows = rows ? rows->conv[il] : l.conv_snapshots;
      RestoreGdnState(l.state, state_rows, local, c.ssm_num_k_heads,
                      c.ssm_num_v_heads, stream_);
      if (!Check(hipGetLastError(), "state rollback", error_msg) ||
          !Check(hipMemcpyAsync(l.conv_state, conv_rows.rows[slot],
                                conv_elems * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 "conv rollback", error_msg)) {
        return false;
      }
    }
    if (session.ple_history_ != nullptr) {
      const std::size_t hist =
          static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
      const float* source = start  ? start->ple_start
                            : rows ? rows->ple.rows[slot]
                                   : session.ple_snapshots_.rows[slot];
      if (!Check(
              hipMemcpyAsync(session.ple_history_, source, hist * sizeof(float),
                             hipMemcpyDeviceToDevice, stream_),
              "PLE rollback", error_msg)) {
        return false;
      }
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    session.position_ = session.spec_base_ + keep;
    // Pooled block keys past the kept prefix are stale; they are rebuilt
    // from the raw keys when needed.
    session.blocks_ =
        c.compress_ratio == 0
            ? 0
            : std::min(session.blocks_, session.position_ / c.compress_ratio);
  }
  static const bool async_rollback_enabled = [] {
    const char* e = std::getenv("GUFO_INGRAPH_VERIFY");
    return e != nullptr && std::string_view(e) != "0";
  }();
  if (logits != nullptr || !async_rollback_enabled) {
    if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
      return false;
    }
    if (logits != nullptr) {
      std::copy_n(logits_host_, c.vocab_size, logits);
    }
  }
  return true;
}

constexpr std::array<char, 8> kSnapshotMagic{'Q', 'F', 'N', 'S',
                                             'N', 'A', 'P', '6'};

/// Fixed header ahead of the section bytes. It carries every geometry
/// value the section sizes derive from, so a payload of another artifact
/// or executor configuration is rejected before anything is copied.
struct SnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t num_layers;
  std::uint32_t full_attention_interval;
  std::uint32_t conv_elems;
  std::uint32_t state_elems;
  std::uint32_t kv_row;
  std::uint32_t indexer_head_dim;
  std::uint32_t compress_ratio;
  std::uint32_t hc_dim;
  std::uint32_t ple_elems;
  std::uint32_t has_mtp;
  std::uint32_t position;
  std::uint32_t blocks;
  std::uint32_t mtp_position;
  std::uint32_t mtp_blocks;
  std::uint32_t mtp_residual_valid;
  std::uint32_t hidden_rows;
  std::uint32_t image_count;
  // Rotated K depends on the rope scaling at every position.
  float rope_factor;
  std::uint32_t rope_original_context;
  float rope_beta_fast;
  float rope_beta_slow;
  std::array<std::int32_t, Config::kMaxPleNgram - 1> ngram_prev;
  std::uint64_t payload_bytes;
};
static_assert(std::is_trivially_copyable_v<SnapshotHeader>);
// The four rope fields must not push payload_bytes off its 8-byte alignment.
static_assert(offsetof(SnapshotHeader, payload_bytes) == 104);

namespace {

SnapshotHeader MakeSnapshotHeader(const Config& c, bool has_mtp,
                                  const Session& session) {
  SnapshotHeader h{};
  h.magic = kSnapshotMagic;
  h.num_layers = c.num_layers;
  h.full_attention_interval = c.full_attention_interval;
  h.conv_elems = (c.ssm_conv_kernel - 1) * c.SsmConvChannels();
  h.state_elems = c.ssm_num_v_heads * c.ssm_head_dim * c.ssm_head_dim;
  h.kv_row = c.AttentionKvDim();
  h.indexer_head_dim = c.indexer_head_dim;
  h.compress_ratio = c.compress_ratio;
  h.hc_dim = c.HcDim();
  h.ple_elems = c.ple_layer >= 0 ? c.PleConvHistory() * c.HcDim() : 0;
  h.has_mtp = has_mtp ? 1 : 0;
  h.position = session.position();
  h.image_count = std::ranges::count_if(
      session.VisionLayout().images,
      [&](const auto& image) { return image.offset < h.position; });
  // Disabled scaling has one disk-cache identity ("absolute-v1" from
  // RopePositionPolicy) regardless of whatever original_context/beta the
  // config happens to carry, so the header must normalize to the same
  // defaults rather than echo them raw (else two "off" configs that differ
  // only in those unused fields would collide on identity but disagree on
  // SameGeometry, and neither could restore the other's snapshot).
  const RopeScaling rope = NormalizedRopeScaling(c.rope_scaling);
  h.rope_factor = rope.factor;
  h.rope_original_context = rope.original_context;
  h.rope_beta_fast = rope.beta_fast;
  h.rope_beta_slow = rope.beta_slow;
  return h;
}

/// Whether `h` describes this executor's geometry (positions aside).
bool SameGeometry(const SnapshotHeader& h, const SnapshotHeader& mine) {
  return h.magic == mine.magic && h.num_layers == mine.num_layers &&
         h.full_attention_interval == mine.full_attention_interval &&
         h.conv_elems == mine.conv_elems && h.state_elems == mine.state_elems &&
         h.kv_row == mine.kv_row &&
         h.indexer_head_dim == mine.indexer_head_dim &&
         h.compress_ratio == mine.compress_ratio && h.hc_dim == mine.hc_dim &&
         h.ple_elems == mine.ple_elems && h.has_mtp == mine.has_mtp &&
         h.rope_factor == mine.rope_factor &&
         h.rope_original_context == mine.rope_original_context &&
         h.rope_beta_fast == mine.rope_beta_fast &&
         h.rope_beta_slow == mine.rope_beta_slow;
}

}  // namespace

template<typename Visit>
std::uint64_t Executor::WalkSnapshot(const SnapshotHeader& h,
                                     const Session* session, Visit&& visit) {
  std::uint64_t offset = sizeof(SnapshotHeader);
  const auto region = [&](void* device, std::uint64_t bytes, const char* what,
                          std::uint64_t row_bytes = 0, bool draft = false,
                          bool pooled = false) {
    if (bytes != 0 &&
        !visit(device, offset, bytes, what, row_bytes, draft, pooled)) {
      return false;
    }
    offset += bytes;
    return true;
  };
  const auto linear = [&](std::uint32_t il) -> const Session::LinearState* {
    return session != nullptr ? &session->linear_[il] : nullptr;
  };
  const auto attention =
      [&](std::uint32_t il) -> const Session::AttentionState* {
    return session != nullptr ? &session->attention_[il] : nullptr;
  };
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) != 0) {
      const auto* l = linear(il);
      if (!region(l != nullptr ? l->conv_state : nullptr,
                  std::uint64_t{h.conv_elems} * sizeof(float), "conv state") ||
          !region(l != nullptr ? l->state : nullptr,
                  std::uint64_t{h.state_elems} * sizeof(float),
                  "recurrent state")) {
        return 0;
      }
    }
  }
  if (!region(session != nullptr ? session->ple_history_ : nullptr,
              std::uint64_t{h.ple_elems} * sizeof(float), "PLE history")) {
    return 0;
  }
  const std::uint64_t kv_bytes =
      std::uint64_t{h.position} * h.kv_row * sizeof(__half);
  const std::uint64_t index_row_bytes =
      std::uint64_t{h.indexer_head_dim} * sizeof(float);
  const std::uint32_t index_begin = h.blocks * h.compress_ratio;
  const std::uint32_t index_rows = h.position - index_begin;
  const std::uint64_t block_bytes =
      std::uint64_t{h.blocks} * h.indexer_head_dim * sizeof(__half);
  for (std::uint32_t il = 0; il < h.num_layers; ++il) {
    if (((il + 1) % h.full_attention_interval) == 0) {
      const auto* at = attention(il);
      if (!region(at != nullptr ? at->k_cache : nullptr, kv_bytes, "K cache",
                  std::uint64_t{h.kv_row} * sizeof(__half)) ||
          !region(at != nullptr ? at->v_cache : nullptr, kv_bytes, "V cache",
                  std::uint64_t{h.kv_row} * sizeof(__half))) {
        return 0;
      }
      // Serialize only unpooled rows, in chronological order. The physical
      // ring may wrap, and a destination session may have another capacity.
      if (session == nullptr) {
        if (!region(nullptr, index_rows * index_row_bytes, "indexer keys"))
          return 0;
      } else {
        const auto first = index_begin & (session->index_capacity_ - 1);
        const auto tail =
            std::min(index_rows, session->index_capacity_ - first);
        if (!region(at->index_k + std::size_t{first} * h.indexer_head_dim,
                    tail * index_row_bytes, "indexer tail") ||
            !region(at->index_k, (index_rows - tail) * index_row_bytes,
                    "indexer wrap"))
          return 0;
      }
      if (!region(at != nullptr ? at->block_k : nullptr, block_bytes,
                  "pooled block keys",
                  std::uint64_t{h.indexer_head_dim} * sizeof(__half), false,
                  true))
        return 0;
    }
  }
  if (h.has_mtp != 0) {
    const auto* mtp = session != nullptr ? &session->mtp_ : nullptr;
    const std::uint32_t begin = h.mtp_blocks * h.compress_ratio;
    const std::uint32_t rows = h.mtp_position - begin;
    if (session == nullptr) {
      if (!region(nullptr, rows * index_row_bytes, "draft indexer keys"))
        return 0;
    } else {
      const auto first = begin & (session->index_capacity_ - 1);
      const auto tail = std::min(rows, session->index_capacity_ - first);
      if (!region(mtp->index_k + std::size_t{first} * h.indexer_head_dim,
                  tail * index_row_bytes, "draft indexer tail") ||
          !region(mtp->index_k, (rows - tail) * index_row_bytes,
                  "draft indexer wrap"))
        return 0;
    }
    if (!region(
            mtp ? mtp->block_k : nullptr,
            std::uint64_t{h.mtp_blocks} * h.indexer_head_dim * sizeof(__half),
            "draft pooled keys",
            std::uint64_t{h.indexer_head_dim} * sizeof(__half), true, true))
      return 0;
    const std::uint64_t mtp_kv_bytes =
        std::uint64_t{h.mtp_position} * h.kv_row * sizeof(__half);
    if (!region(mtp != nullptr ? mtp->k_cache : nullptr, mtp_kv_bytes,
                "draft K cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(mtp != nullptr ? mtp->v_cache : nullptr, mtp_kv_bytes,
                "draft V cache", std::uint64_t{h.kv_row} * sizeof(__half),
                true) ||
        !region(
            mtp != nullptr ? mtp->h : nullptr,
            h.mtp_residual_valid ? std::uint64_t{h.hc_dim} * sizeof(float) : 0,
            "draft residual") ||
        !region(mtp != nullptr ? mtp->target_hidden : nullptr,
                std::uint64_t{h.hidden_rows} * h.hc_dim * sizeof(float),
                "kept trunk rows")) {
      return 0;
    }
  }
  return offset +
         std::uint64_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
}

std::uint64_t Executor::SnapshotBytes(const Session& session,
                                      std::uint32_t hidden_rows) const {
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::SaveSnapshot(const Session& session, std::uint32_t hidden_rows,
                            std::span<std::uint8_t> payload,
                            std::string* error_msg,
                            std::shared_ptr<SnapshotState>* deferred,
                            std::shared_ptr<void> storage) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  if (session.spec_tokens_ != 0) {
    AssignError(error_msg,
                "snapshot with a pending speculative batch; roll back first");
    return false;
  }
  if (hidden_rows > session.position_ ||
      hidden_rows > options_.max_speculative) {
    AssignError(error_msg, "kept trunk rows exceed the position or batch");
    return false;
  }
  SnapshotHeader h =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  h.blocks = session.blocks_;
  h.mtp_blocks = session.mtp_.blocks;
  h.mtp_position = session.mtp_.position;
  h.mtp_residual_valid = session.mtp_.residual_valid;
  h.hidden_rows = hidden_rows;
  h.ngram_prev = session.ngram_.prev;
  h.payload_bytes = SnapshotBytes(session, hidden_rows);
  if (payload.size() != h.payload_bytes) {
    AssignError(error_msg, "snapshot buffer size does not match the payload");
    return false;
  }
  std::shared_ptr<SnapshotState> pending;
  const auto transfer = GetSnapshotAllocator()->Transfer();
  if (deferred) {
    if (!storage) {
      AssignError(error_msg, "borrowed snapshot needs owned payload storage");
      return false;
    }
    if (!session.snapshots_)
      session.snapshots_ =
          std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
    pending = std::make_shared<SnapshotState>();
    pending->registry_ = session.snapshots_;
    if (!session.snapshot_lineage_)
      session.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
    pending->lineage_ = session.snapshot_lineage_;
    pending->storage_ = std::move(storage);
    pending->payload_ = payload.data();
    std::uint64_t mutable_prefix = sizeof(SnapshotHeader);
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes != 0)
                           return false;
                         mutable_prefix = offset + bytes;
                         return true;
                       });
    std::uint64_t extra_bytes = 0;
    (void)WalkSnapshot(h, nullptr,
                       [&](void*, std::uint64_t offset, std::uint64_t bytes,
                           const char*, std::uint64_t row_bytes, bool, bool) {
                         if (row_bytes == 0 && offset >= mutable_prefix)
                           extra_bytes += bytes;
                         return true;
                       });
    pending->mutable_offset_ = sizeof(SnapshotHeader);
    pending->mutable_bytes_ = mutable_prefix - sizeof(SnapshotHeader);
    try {
      pending->mutable_storage_ =
          session.snapshots_->allocator->AllocateSpare(pending->mutable_bytes_);
      pending->mutable_device_ =
          static_cast<std::uint8_t*>(pending->mutable_storage_.get());
      if (extra_bytes != 0) {
        pending->extra_storage_ =
            session.snapshots_->allocator->Allocate(extra_bytes);
        pending->extra_bytes_ = extra_bytes;
      }
    } catch (const SnapshotDeviceExhausted&) {
      // No device room to freeze this capture: copy it to its host payload.
      pending.reset();
    }
  }
  if (!pending)
    PopulateSnapshotPrefix(payload.data(), payload.size());
  std::memcpy(payload.data(), &h, sizeof(h));
  const auto grid_bytes =
      std::size_t{h.image_count} * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(payload.data() + payload.size() - grid_bytes,
                session.VisionLayout().images.data(), grid_bytes);
  }
  std::uint64_t extra_used = 0;
  const bool saved =
      WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char*, std::uint64_t row_bytes, bool draft, bool pooled) {
            if (!session.CheckCancellation(error_msg))
              return false;
            if (pending && row_bytes != 0) {
              pending->regions_.push_back({device,
                                           payload.data() + offset,
                                           bytes,
                                           bytes,
                                           bytes,
                                           row_bytes,
                                           draft,
                                           pooled,
                                           {}});
            } else {
              auto* destination = payload.data() + offset;
              auto kind = hipMemcpyDeviceToHost;
              if (pending && offset >= pending->mutable_offset_ &&
                  offset + bytes <=
                      pending->mutable_offset_ + pending->mutable_bytes_) {
                destination = pending->mutable_device_ + offset -
                              pending->mutable_offset_;
                kind = hipMemcpyDeviceToDevice;
              } else if (pending && pending->extra_storage_) {
                if (extra_used + bytes > pending->extra_bytes_)
                  throw std::logic_error("snapshot extra regions overflow");
                destination =
                    static_cast<std::uint8_t*>(pending->extra_storage_.get()) +
                    extra_used;
                kind = hipMemcpyDeviceToDevice;
                pending->extras_.push_back({offset, bytes, destination});
                extra_used += bytes;
              }
              if (pending)
                transfer->Enqueue(destination, device, bytes, kind);
              else
                transfer->Copy(destination, device, bytes);
            }
            return true;
          }) != 0;
  transfer->Finish();
  if (saved && pending) {
    std::lock_guard lock(session.snapshots_->mutex);
    std::erase_if(session.snapshots_->pending,
                  [](const auto& entry) { return entry.expired(); });
    session.snapshots_->pending.push_back(pending);
    session.snapshot_position_ =
        std::max(session.snapshot_position_, session.position_);
    session.snapshot_mtp_position_ =
        std::max(session.snapshot_mtp_position_, session.mtp_.position);
    *deferred = std::move(pending);
  }
  return saved;
}

std::uint64_t Executor::PrefillCheckpointBytes(const Session& session,
                                               std::uint32_t position) const {
  const auto& c = config();
  auto h = MakeSnapshotHeader(c, session.mtp_enabled_, session);
  h.position = position;
  h.blocks =
      c.compress_ratio > 0 ? position / c.compress_ratio : session.blocks_;
  if (session.mtp_enabled_) {
    h.mtp_position = position - 1;
    h.mtp_blocks = c.compress_ratio > 0 ? h.mtp_position / c.compress_ratio
                                        : session.mtp_.blocks;
    h.hidden_rows =
        std::min(position - session.position_, options_.max_speculative);
  }
  return WalkSnapshot(h, nullptr,
                      [](void*, std::uint64_t, std::uint64_t, const char*,
                         std::uint64_t, bool, bool) { return true; });
}

bool Executor::RestoreSnapshot(Session& session,
                               std::span<const std::uint8_t> payload,
                               SnapshotInfo* info, std::string* error_msg,
                               std::uint32_t next_drafts,
                               const SnapshotState* deferred) const {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  if (!MaterializeGdn(session, error_msg))
    return false;
  session.ResetTransientDecodeState(EchoLockBurstLock());
  if (payload.size() < sizeof(SnapshotHeader)) {
    AssignError(error_msg, "snapshot payload is truncated");
    return false;
  }
  SnapshotHeader h{};
  std::memcpy(&h, payload.data(), sizeof(h));
  const SnapshotHeader mine =
      MakeSnapshotHeader(config(), session.mtp_enabled_, session);
  if (!SameGeometry(h, mine)) {
    AssignError(error_msg, "snapshot was taken with another model geometry");
    return false;
  }
  const std::uint32_t max_blocks =
      h.compress_ratio == 0 ? 0 : h.position / h.compress_ratio;
  if (h.image_count > h.position || h.position == 0 ||
      h.position > session.max_context_ || h.blocks != max_blocks ||
      h.mtp_position > h.position ||
      // Every pass pools the blocks it completes (payload version 21).
      h.mtp_blocks != h.mtp_position / h.compress_ratio ||
      h.mtp_position - h.mtp_blocks * h.compress_ratio >
          session.index_capacity_ ||
      h.hidden_rows > h.position || h.hidden_rows > options_.max_speculative ||
      h.mtp_residual_valid > 1 ||
      (h.mtp_residual_valid != 0 && h.mtp_position == 0) ||
      (h.has_mtp == 0 && (h.mtp_position != 0 || h.hidden_rows != 0 ||
                          h.mtp_residual_valid != 0))) {
    AssignError(error_msg, "snapshot positions do not fit this session");
    return false;
  }
  if (!EnsureKv(session, h.position, h.mtp_position, error_msg))
    return false;
  // The payload overwrites these rows: never in a page a checkpoint shares.
  if (!UnshareKv(session, false, 0, h.position, 0, 0, h.blocks, 0, error_msg) ||
      !UnshareKv(session, true, 0, h.mtp_position, 0, 0, h.mtp_blocks, 0,
                 error_msg))
    return false;
  if (h.position - h.blocks * h.compress_ratio > session.index_capacity_) {
    AssignError(error_msg, "unpooled indexer rows exceed the ring capacity");
    return false;
  }
  if (h.payload_bytes != payload.size() ||
      WalkSnapshot(h, nullptr,
                   [](void*, std::uint64_t, std::uint64_t, const char*,
                      std::uint64_t, bool, bool) { return true; }) !=
          payload.size()) {
    AssignError(error_msg, "snapshot payload size does not match its header");
    return false;
  }
  qwen::vision::RopeLayout layout;
  layout.images.resize(h.image_count);
  const auto grid_bytes =
      layout.images.size() * sizeof(qwen::vision::ImageGrid);
  if (grid_bytes != 0) {
    std::memcpy(layout.images.data(),
                payload.data() + payload.size() - grid_bytes, grid_bytes);
  }
  try {
    layout.Validate(session.max_context_);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return false;
  }
  if (!layout.images.empty() &&
      layout.Prefix(h.position) != session.VisionLayout().Prefix(h.position)) {
    AssignError(error_msg,
                "image snapshot layout does not match its prompt attachment");
    return false;
  }
  if (layout.images.empty())
    session.ConfigureVision(nullptr, nullptr, stream_);
  // The session's queued work targets buffers the copies overwrite.
  if (!Check(hipStreamSynchronize(stream_), "restore drain", error_msg)) {
    return false;
  }
  const bool borrowed = deferred && deferred->registry_ == session.snapshots_;
  std::unique_lock<std::mutex> snapshot_lock;
  std::unique_lock<std::mutex> source_lock;
  if (session.snapshots_)
    snapshot_lock =
        std::unique_lock(session.snapshots_->mutex, std::defer_lock);
  if (deferred && !borrowed)
    source_lock = std::unique_lock(deferred->registry_->mutex, std::defer_lock);
  if (snapshot_lock.mutex() && source_lock.mutex())
    std::lock(snapshot_lock, source_lock);
  else if (snapshot_lock.mutex())
    snapshot_lock.lock();
  else if (source_lock.mutex())
    source_lock.lock();
  if (session.snapshots_ && session.snapshots_->failure)
    std::rethrow_exception(session.snapshots_->failure);
  if (deferred && deferred->registry_->failure)
    std::rethrow_exception(deferred->registry_->failure);
  // A same-session restore retains the still-live prefix. Only detached rows
  // are uploaded. Save other checkpoints' overwritten suffixes first.
  std::uint32_t trunk_keep = 0;
  std::uint32_t draft_keep = 0;
  std::uint32_t trunk_blocks = 0;
  std::uint32_t draft_blocks = 0;
  if (borrowed) {
    trunk_keep = h.position;
    draft_keep = h.mtp_position;
    trunk_blocks = h.blocks;
    draft_blocks = h.mtp_blocks;
    for (const auto& region : deferred->regions_) {
      const auto rows =
          static_cast<std::uint32_t>(region.live_bytes / region.row_bytes);
      if (region.pooled) {
        if (region.draft)
          draft_blocks = std::min(draft_blocks, rows);
        else
          trunk_blocks = std::min(trunk_blocks, rows);
      } else {
        if (region.draft)
          draft_keep = std::min(draft_keep, rows);
        else
          trunk_keep = std::min(trunk_keep, rows);
      }
    }
  } else if (deferred) {
    const auto common = SnapshotLineage::Common(
        session.snapshot_lineage_, deferred->lineage_,
        {std::min(session.position_, h.position),
         std::min(session.mtp_.position, h.mtp_position),
         std::min(session.blocks_, h.blocks),
         std::min(session.mtp_.blocks, h.mtp_blocks)});
    trunk_keep = common[0];
    draft_keep = common[1];
    trunk_blocks = common[2];
    draft_blocks = common[3];
  }
  trunk_blocks = h.compress_ratio
                     ? std::min(trunk_blocks, trunk_keep / h.compress_ratio)
                     : 0;
  draft_blocks = h.compress_ratio
                     ? std::min(draft_blocks, draft_keep / h.compress_ratio)
                     : 0;
  auto restored_lineage =
      deferred ? std::make_shared<SnapshotLineage>(
                     deferred->lineage_,
                     SnapshotLineage::Rows{h.position, h.mtp_position, h.blocks,
                                           h.mtp_blocks})
               : nullptr;
  if (session.snapshots_) {
    session.snapshots_->Preserve(trunk_keep, draft_keep, trunk_blocks,
                                 draft_blocks);
  }
  // If restoration fails after a partial write, no provenance may survive.
  session.snapshot_lineage_.reset();
  // Every live state region is overwritten below. Retain only scratch that
  // the restored operation can use; this never allocates new rollback rows.
  // Explicit reset and failed restoration still release all scratch.
  const auto remaining = session.max_context_ - h.position;
  session.TrimRollback(std::min({next_drafts, options_.max_speculative - 1,
                                 remaining ? remaining - 1 : 0}));
  // A borrowed restore may reuse its source slot. Keep recorded graphs, but
  // let unrecorded shapes run eagerly once in the restored request before
  // recording them, just as they would in a fresh execution slot.
  std::erase_if(session.warmed_,
                [&](const auto key) { return !session.graphs_.contains(key); });
  std::unique_ptr<gufo::hip::SnapshotTransfer> fork_transfer;
  const auto upload = [&](void* device, const std::uint8_t* source,
                          std::uint64_t bytes, const char* what,
                          hipMemcpyKind kind = hipMemcpyHostToDevice) {
    if (!session.CheckCancellation(error_msg))
      return false;
    if (deferred) {
      if (!fork_transfer)
        fork_transfer = GetSnapshotAllocator()->Transfer();
      fork_transfer->Enqueue(device, source, bytes, kind);
      return true;
    }
    return Check(hipMemcpy(device, source, bytes, hipMemcpyHostToDevice), what,
                 error_msg);
  };

  if (WalkSnapshot(
          h, &session,
          [&](void* device, std::uint64_t offset, std::uint64_t bytes,
              const char* what, std::uint64_t row_bytes, bool draft,
              bool pooled) {
            const auto original_offset = offset;
            const auto original_bytes = bytes;
            if (deferred && row_bytes != 0) {
              auto rows = draft ? draft_keep : trunk_keep;
              if (pooled)
                rows = draft ? draft_blocks : trunk_blocks;
              const auto skip =
                  std::min(bytes, std::uint64_t{rows} * row_bytes);
              device = static_cast<std::uint8_t*>(device) + skip;
              offset += skip;
              bytes -= skip;
            }
            if (deferred && !borrowed && row_bytes != 0) {
              // Fork directly from the source's still-live prefix.
              // Its detached tail is already present in the payload.
              // Hold both registries until the copy completes so a
              // reset or destruction cannot invalidate either side.
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset)
                  continue;
                const auto skip = offset - original_offset;
                const auto copied =
                    region.live_bytes > skip
                        ? std::min(bytes, region.live_bytes - skip)
                        : 0;
                if (copied != 0) {
                  if (!session.CheckCancellation(error_msg))
                    return false;
                  if (!fork_transfer)
                    fork_transfer = GetSnapshotAllocator()->Transfer();
                  fork_transfer->Enqueue(
                      device,
                      static_cast<const std::uint8_t*>(region.device) + skip,
                      copied, hipMemcpyDeviceToDevice);
                }
                device = static_cast<std::uint8_t*>(device) + copied;
                offset += copied;
                bytes -= copied;
                break;
              }
            }
            if (bytes == 0)
              return true;
            if (deferred && row_bytes != 0) {
              for (const auto& region : deferred->regions_) {
                if (region.host != payload.data() + original_offset ||
                    region.saved.empty())
                  continue;
                const auto skip = offset - original_offset;
                for (const auto& saved : region.saved) {
                  const auto begin = std::max(skip, saved.offset);
                  const auto end =
                      std::min(original_bytes, saved.offset + saved.bytes);
                  if (begin < end) {
                    if (!session.CheckCancellation(error_msg))
                      return false;
                    if (!fork_transfer)
                      fork_transfer = GetSnapshotAllocator()->Transfer();
                    fork_transfer->Enqueue(
                        static_cast<std::uint8_t*>(device) + begin - skip,
                        saved.chunk->device + begin - saved.offset, end - begin,
                        hipMemcpyDeviceToDevice);
                  }
                }
                return true;
              }
            }
            const auto* source = payload.data() + offset;
            auto kind = hipMemcpyHostToDevice;
            if (deferred && deferred->mutable_storage_ &&
                offset >= deferred->mutable_offset_ &&
                offset + bytes <=
                    deferred->mutable_offset_ + deferred->mutable_bytes_) {
              source = deferred->mutable_device_ + offset -
                       deferred->mutable_offset_;
              kind = hipMemcpyDeviceToDevice;
            } else if (deferred && deferred->extra_storage_ && row_bytes == 0) {
              // The destination may split a ring region differently from the
              // source, so copy every overlapping frozen piece.
              auto* target = static_cast<std::uint8_t*>(device);
              for (const auto& extra : deferred->extras_) {
                const auto begin = std::max(offset, extra.offset);
                const auto end =
                    std::min(offset + bytes, extra.offset + extra.bytes);
                if (begin < end &&
                    !upload(target + (begin - offset),
                            extra.device + (begin - extra.offset), end - begin,
                            what, hipMemcpyDeviceToDevice))
                  return false;
              }
              return true;
            }
            return upload(device, source, bytes, what, kind);
          }) == 0) {
    if (fork_transfer)
      fork_transfer->Finish();
    if (snapshot_lock.owns_lock())
      snapshot_lock.unlock();
    session.Reset();
    return false;
  }
  if (fork_transfer)
    fork_transfer->Finish();
  session.RestoreVisionLayout(layout, stream_);
  session.position_ = h.position;
  session.blocks_ = h.blocks;
  session.mtp_.position = h.mtp_position;
  session.mtp_.blocks = h.mtp_blocks;
  session.mtp_.residual_valid = h.mtp_residual_valid != 0;
  session.snapshot_lineage_ = std::move(restored_lineage);
  if (borrowed)
    for (auto& region : deferred->regions_)
      region.live_bytes = region.bytes;
  session.snapshot_position_ = borrowed ? h.position : trunk_keep;
  session.snapshot_mtp_position_ = borrowed ? h.mtp_position : draft_keep;
  session.spec_base_ = h.position;
  session.spec_tokens_ = 0;
  session.ngram_.prev = h.ngram_prev;
  if (info != nullptr) {
    info->position = h.position;
    info->hidden_rows = h.hidden_rows;
  }
  return true;
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  const auto rows = std::max(options_.max_speculative, wide_rows_);
  if (row >= rows || logits.empty() || logits.size() % vocab != 0 ||
      logits.size() / vocab > rows - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  const bool ok =
      Check(hipMemcpyAsync(logits.data(), VerificationLogits() + row * vocab,
                           logits.size_bytes(), hipMemcpyDeviceToHost, stream_),
            "constrained verification row download", error_msg) &&
      Check(hipStreamSynchronize(stream_), "constrained verification", error_msg);
  verify_stream_pending_ = false;
  return ok;
}

bool Executor::GreedyMtpPredictions(std::span<ArgmaxCandidate> predictions,
                                    const sampling::SamplerState& sampler,
                                    std::span<const std::int32_t> drafts,
                                    std::string* error_msg,
                                    const std::uint8_t* tree_parents) const {
  const auto rows = predictions.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      selected_logits_ = logits + first * config().vocab_size;
      ok = GreedyMtpPredictions(predictions.subspan(first, count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = first; ok && i < first + count; ++i)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[i]));
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > options_.max_logit_rows || rows > 7 ||
      drafts.size() != rows || s_.mtp_ids == nullptr) {
    AssignError(error_msg, "invalid greedy MTP verification request");
    return false;
  }
  // Proposal selection has finished. Its two ID buffers and argmax scratch
  // can be reused until the next draft head overwrites them.
  const auto vocab = config().vocab_size;
  // Keep the host upload alive until the final stream synchronization. This
  // workspace is shared, never part of a session or its persistent snapshot.
  std::vector<sampling::TokenPenalty> penalties;
  if (sampler.config().penalties_enabled()) {
    penalties.reserve(rows * (sampler.penalties().size() + rows));
    // Drafts may violate the target grammar. Only their conditional penalty
    // history is needed here; FinishDecode checks each winner's grammar.
    GreedyPenaltyRows batch{};
    if (tree_parents != nullptr) {
      for (std::size_t row = 0; row < rows; ++row) {
        auto br_sampler = sampler.WithoutConstraint();
        std::uint8_t path[8]{};
        int plen = 0;
        std::uint8_t cur = static_cast<std::uint8_t>(row);
        while (cur > 0 && plen < 8) {
          path[plen++] = cur;
          cur = tree_parents[cur];
        }
        for (int pi = plen - 1; pi >= 0; --pi) {
          br_sampler.Accept(static_cast<sampling::TokenId>(drafts[path[pi] - 1]));
        }
        const auto counts = br_sampler.penalties();
        penalties.insert(penalties.end(), counts.begin(), counts.end());
        batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
      }
    } else {
      auto tentative = sampler.WithoutConstraint();
      for (std::size_t row = 0; row < rows; ++row) {
        const auto counts = tentative.penalties();
        penalties.insert(penalties.end(), counts.begin(), counts.end());
        batch.offsets[row + 1] = static_cast<std::uint32_t>(penalties.size());
        if (row + 1 < rows)
          tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
      }
    }
    if (penalties.size() > verification_penalty_capacity_) {
      const auto capacity =
          std::max(penalties.size(), 2 * verification_penalty_capacity_);
      sampling::TokenPenalty* allocated = nullptr;
      if (!Check(hip::AllocateDevice(&allocated, capacity * sizeof(*allocated)),
                 "verification penalty allocation", error_msg))
        return false;
      (void)hipFree(verification_penalties_);
      verification_penalties_ = allocated;
      verification_penalty_capacity_ = capacity;
    }
    batch.penalties = verification_penalties_;
    if (!penalties.empty() &&
        !Check(hipMemcpyAsync(verification_penalties_, penalties.data(),
                              penalties.size() * sizeof(penalties.front()),
                              hipMemcpyHostToDevice, stream_),
               "verification penalty upload", error_msg))
      return false;
    const auto& config = sampler.config();
    PenalizedArgmax(
        VerificationLogits(), batch, config.repeat_penalty,
        config.frequency_penalty, config.presence_penalty,
        reinterpret_cast<PenaltyArgmaxCandidate*>(s_.mtp_scratch_ids),
        s_.mtp_argmax, rows, vocab, stream_);
  } else {
    gufo::hip::LaunchBatchedGPUArgmax(
        VerificationLogits(), s_.mtp_ids, rows, vocab,
        {reinterpret_cast<float*>(s_.mtp_scratch_ids),
         MtpCandidateWorkspaceSize(vocab)},
        stream_);
    GatherArgmaxCandidates(VerificationLogits(), s_.mtp_ids, s_.mtp_argmax,
                           static_cast<std::uint32_t>(rows), vocab, stream_);
  }
  const bool use_pin =
      mtp_argmax_host_ != nullptr && predictions.size() <= 8;
  void* dst_host = use_pin ? static_cast<void*>(mtp_argmax_host_)
                           : static_cast<void*>(predictions.data());
  const bool copied = Check(
      hipMemcpyAsync(dst_host, s_.mtp_argmax, predictions.size_bytes(),
                     hipMemcpyDeviceToHost, stream_),
      "greedy MTP predictions download", error_msg);
  // Drain even after a failed download before releasing the upload source.
  const bool completed = Check(hipStreamSynchronize(stream_),
                               "greedy MTP verification", error_msg);
  verify_stream_pending_ = false;
  if (copied && completed && use_pin) {
    std::copy_n(mtp_argmax_host_, predictions.size(), predictions.data());
  }
  return copied && completed;
}

bool Executor::CanCompactWideVerification(const sampling::SamplerState& sampler,
                                          std::size_t rows) {
  return CanCompactMtpVerification(sampler) &&
         sampler.penalties().size() + rows + 8 <= kCompactPenaltyLimit;
}

bool Executor::CanCompactMtpVerification(
    const sampling::SamplerState& sampler) {
  const auto& config = sampler.config();
  return config.uses_random_sampling() && config.top_k > 0 &&
         std::size_t(config.top_k) <= kMtpCandidates &&
         config.min_keep <= kMtpCandidates &&
         sampler.penalties().size() + 8 <= kCompactPenaltyLimit &&
         !sampler.ForcedToken();
}

bool Executor::SampledMtpCandidates(
    std::span<std::span<const sampling::LogitCandidate>> output,
    const sampling::SamplerState& sampler, std::span<const std::int32_t> drafts,
    std::string* error_msg, const std::uint8_t* tree_parents) const {
  const auto rows = output.size();
  if (rows > 7 && rows < wide_rows_ && drafts.size() == rows &&
      selected_logits_ != nullptr &&
      CanCompactWideVerification(sampler, rows)) {
    // A wide copy verification: rows of at most seven at a time, each with
    // the penalty history of the drafts before it, kept beyond the next
    // piece's download.
    const float* logits = selected_logits_;
    auto tentative = sampler.WithoutConstraint();
    wide_candidates_.resize(std::max(wide_candidates_.size(), rows));
    bool ok = true;
    for (std::size_t first = 0; ok && first < rows; first += 7) {
      const auto count = std::min<std::size_t>(7, rows - first);
      std::array<std::span<const sampling::LogitCandidate>, 7> piece{};
      selected_logits_ = logits + first * config().vocab_size;
      ok = SampledMtpCandidates(std::span(piece).first(count), tentative,
                                drafts.subspan(first, count), error_msg);
      for (std::size_t i = 0; ok && i < count; ++i) {
        auto& kept = wide_candidates_[first + i];
        kept.assign(piece[i].begin(), piece[i].end());
        output[first + i] = kept;
        tentative.Accept(static_cast<sampling::TokenId>(drafts[first + i]));
      }
    }
    selected_logits_ = logits;
    return ok;
  }
  if (rows == 0 || rows > 7 || rows >= options_.max_speculative ||
      rows != drafts.size() || verification_ids_ == nullptr ||
      !CanCompactMtpVerification(sampler)) {
    AssignError(error_msg, "invalid compact MTP verification request");
    return false;
  }
  auto& penalties = verification_penalty_host_;
  penalties.clear();
  GreedyPenaltyRows batch{};
  std::uint32_t mask_stride = 0;
  std::uint32_t mask_active = 0;
  if (sampler.HasConstraint() && verification_allowed_masks_ != nullptr &&
      verification_allowed_masks_host_ != nullptr) {
    mask_stride = (config().vocab_size + 31U) / 32U;
    auto tentative = sampler;
    bool constraint_alive = true;
    std::uint32_t active_rows = 0;
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (constraint_alive && !tentative.ForcedToken()) {
        if (const auto bm = tentative.CachedConstraintBitmask();
            bm && bm->restricts) {
          auto* dst = verification_allowed_masks_host_ + row * mask_stride;
          const auto copy_words =
              std::min<std::size_t>(bm->words.size(), mask_stride);
          std::memcpy(dst, bm->words.data(),
                      copy_words * sizeof(std::uint32_t));
          if (copy_words < mask_stride) {
            std::memset(dst + copy_words, 0,
                        (mask_stride - copy_words) * sizeof(std::uint32_t));
          }
          mask_active |= (std::uint32_t{1} << row);
          active_rows = static_cast<std::uint32_t>(row + 1);
        }
      }
      if (row + 1 < rows) {
        const auto draft = static_cast<sampling::TokenId>(drafts[row]);
        if (constraint_alive) {
          if (tentative.AllowsToken(draft)) {
            tentative.Accept(draft);
          } else {
            constraint_alive = false;
            tentative = tentative.WithoutConstraint();
            tentative.Accept(draft);
          }
        } else {
          tentative.Accept(draft);
        }
      }
    }
    if (mask_active != 0 &&
        !Check(
            hipMemcpyAsync(
                verification_allowed_masks_, verification_allowed_masks_host_,
                std::size_t{active_rows} * mask_stride * sizeof(std::uint32_t),
                hipMemcpyHostToDevice, stream_),
            "verification constraint bitmask", error_msg))
      return false;
  } else if (tree_parents != nullptr) {
    for (std::size_t row = 0; row < rows; ++row) {
      auto br_sampler = sampler.WithoutConstraint();
      std::uint8_t path[8]{};
      int plen = 0;
      std::uint8_t cur = static_cast<std::uint8_t>(row);
      while (cur > 0 && plen < 8) {
        path[plen++] = cur;
        cur = tree_parents[cur];
      }
      for (int pi = plen - 1; pi >= 0; --pi) {
        br_sampler.Accept(static_cast<sampling::TokenId>(drafts[path[pi] - 1]));
      }
      const auto counts = br_sampler.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
    }
  } else {
    auto tentative = sampler.WithoutConstraint();
    for (std::size_t row = 0; row < rows; ++row) {
      const auto counts = tentative.penalties();
      penalties.insert(penalties.end(), counts.begin(), counts.end());
      batch.offsets[row + 1] = penalties.size();
      if (row + 1 < rows)
        tentative.Accept(static_cast<sampling::TokenId>(drafts[row]));
    }
  }
  batch.penalties = verification_penalties_;
  if (!penalties.empty()) {
    const void* pen_src = penalties.data();
    if (verify_penalties_host_ != nullptr &&
        penalties.size() <= verify_penalties_host_cap_) {
      std::copy_n(penalties.data(), penalties.size(), verify_penalties_host_);
      pen_src = verify_penalties_host_;
    }
    if (!Check(hipMemcpyAsync(verification_penalties_, pen_src,
                              penalties.size() * sizeof(penalties[0]),
                              hipMemcpyHostToDevice, stream_),
               "compact verification penalties", error_msg))
      return false;
  }
  VerificationCandidates(VerificationLogits(), batch, verification_ids_,
                         verification_scratch_ids_, verification_candidates_,
                         rows, config().vocab_size, stream_,
                         mask_active ? verification_allowed_masks_ : nullptr,
                         mask_stride, mask_active);
  const auto count = rows * kMtpCandidates + penalties.size();
  const bool copied = Check(
      hipMemcpyAsync(verification_candidates_host_, verification_candidates_,
                     count * sizeof(sampling::LogitCandidate),
                     hipMemcpyDeviceToHost, stream_),
      "compact verification candidates", error_msg);
  const bool completed =
      Check(hipStreamSynchronize(stream_), "compact verification", error_msg);
  verify_stream_pending_ = false;
  if (!copied || !completed)
    return false;
  for (std::size_t row = 0; row < rows; ++row)
    output[row] = {
        verification_candidates_host_ + row * kMtpCandidates +
            batch.offsets[row],
        kMtpCandidates + batch.offsets[row + 1] - batch.offsets[row]};
  return true;
}

bool Executor::MtpForward(Session& session,
                          std::span<const std::int32_t> tokens,
                          std::int32_t hidden_row, MtpOutput output,
                          std::string* error_msg,
                          const float* hidden_source) const {
  if (!DrainPendingVerify(error_msg)) {
    return false;
  }
  DropReadyQ8();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (session.owner_ != this ||
      std::any_of(tokens.begin(), tokens.end(), [&](auto t) {
        return t < 0 || static_cast<std::uint32_t>(t) >= config().vocab_size;
      })) {
    AssignError(error_msg, "invalid MTP session or token");
    return false;
  }
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!session.mtp_enabled_) {
    AssignError(error_msg, "no MTP block loaded");
    return false;
  }

  if (n == 0 || n > scratch_rows_ || (hidden_row < 0 && n != 1) ||
      (hidden_row >= 0 &&
       static_cast<std::uint32_t>(hidden_row) + n >
           (hidden_source
                ? scratch_rows_
                : std::max(options_.max_speculative, max_copy_rows())))) {
    AssignError(error_msg, "MTP batch outside the kept hidden rows");
    return false;
  }
  if (output.trace != nullptr &&
      !output.trace->Valid(config().hidden_size, config().HcDim())) {
    AssignError(error_msg, "invalid MTP trace destinations");
    return false;
  }
  if ((hidden_row < 0 && !session.mtp_.residual_valid) ||
      (output.kv_only &&
       (hidden_row < 0 || output.token != nullptr ||
        output.candidates != nullptr || output.trace != nullptr))) {
    AssignError(error_msg, "MTP residual requires a full known-hidden forward");
    return false;
  }
  const std::uint32_t pos = session.mtp_.position;
  if (pos + n > session.max_context_) {
    AssignError(error_msg, "MTP context is full");
    return false;
  }
  if (!EnsureKv(session, session.position_, pos + n, error_msg))
    return false;
  if (session.continuation_hooks_)
    session.continuation_hooks_->BeforeWrite(
        true, pos, pos + n, session.mtp_.blocks,
        config().compress_ratio > 0 ? (pos + n) / config().compress_ratio
                                    : session.mtp_.blocks);
  session.PreserveSnapshots(session.position_, session.mtp_.position);
  ++session.mutation_epoch_;
  session.mtp_.residual_valid = false;
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = session.position_;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = pos;
  control_host_->hidden_row = hidden_row;
  control_host_->gdn_keep = 0;
  control_host_->mtp_blocks = session.mtp_.blocks;
  const auto& c = config();
  const bool sparse = pos + n > c.indexer_top_k;
  const auto complete = (pos + n) / c.compress_ratio;
  const auto pool = complete - session.mtp_.blocks;
  const auto graph_pool = n / c.compress_ratio + 1;
  const bool graph = output.trace == nullptr && hidden_source == nullptr &&
                     n <= kVecBatch && pool <= graph_pool &&
                     pos + 1 >= session.VisionLayout().PrefixLength();
  // Captured graphs bake in the head; key on the one this draft reads.
  const bool subset = UseDraftSubset(session, output.draft_subset) &&
                      (output.token != nullptr || output.candidates != nullptr);
  const std::uint64_t key =
      static_cast<std::uint64_t>(n) |
      (static_cast<std::uint64_t>(hidden_row < 0) << 32) |
      (std::uint64_t{1} << 40) |
      (std::uint64_t{output.token != nullptr} << 41) |
      (std::uint64_t{output.candidates != nullptr} << 43) |
      (std::uint64_t{sparse} << 44) | (std::uint64_t{output.kv_only} << 45) |
      (std::uint64_t{subset} << 46);
  const auto body = [&] {
    return MtpBody(session, n, pos, output.token != nullptr,
                   output.candidates != nullptr, error_msg,
                   graph ? graph_pool : pool, hidden_source, output.trace,
                   output.kv_only, subset);
  };
  step_prefetch_ = graph && decode_prefetch_ &&
                   (output.token != nullptr || output.candidates != nullptr);
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (output.token != nullptr) {
    *output.token = mtp_token_host_[0];
    if (output.confidence != nullptr)
      *output.confidence = std::bit_cast<float>(mtp_token_host_[1]);
  }
  if (output.candidates != nullptr) {
    *output.candidates = *mtp_candidates_host_;
  }
  session.mtp_.position = pos + n;
  session.mtp_.residual_valid = !output.kv_only;
  session.mtp_.blocks = complete;
  return true;
}

bool Executor::MtpBody(Session& session, std::uint32_t n, std::uint32_t pos,
                       bool token, bool candidates, std::string* error_msg,
                       std::uint32_t pool_grid, const float* hidden_source,
                       MtpTrace* trace, bool kv_only, bool draft_subset) const {
  UseYarn(session);
  const Config& c = config();
  const DeviceLayer& l = model_->mtp();
  const std::uint32_t hc_dim = c.HcDim();
  const std::size_t final_row = static_cast<std::size_t>(n - 1) * hc_dim;
  const auto copy_trace = [&](const float* source,
                              std::span<float> destination) {
    return destination.empty() ||
           Check(hipMemcpyAsync(destination.data(), source,
                                destination.size_bytes(), hipMemcpyDeviceToHost,
                                stream_),
                 "MTP trace download", error_msg);
  };
  if (!Check(hipMemcpyAsync(session.control_, control_host_,
                            sizeof(Session::Control), hipMemcpyHostToDevice,
                            stream_),
             "control upload", error_msg) ||
      !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "token upload", error_msg)) {
    return false;
  }
  EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
              s_.tokens, s_.mtp_embd, n, c.hidden_size, 1, stream_);
  // MTP embeds shifted token IDs. Visual information arrives in the trunk
  // hidden stream; image embeddings belong only to the target input.
  RmsNormRows(s_.mtp_embd, l.nextn_enorm.f32(), s_.mtp_embd, n, c.hidden_size,
              1, c.rms_eps, stream_);
  // The hidden input: kept trunk rows from `hidden_row`, or the block's
  // own carried residual.
  const float* hidden = s_.mtp_h;
  if (hidden_source && control_host_->hidden_row >= 0) {
    // Eager catch-up can normalize the trunk rows directly. Graphs use the
    // device-selected source below because their hidden-row index can change
    // on replay. Neither path modifies the trunk residual.
    hidden = hidden_source +
             static_cast<std::size_t>(control_host_->hidden_row) * hc_dim;
  } else {
    MtpHidden(hidden_source ? hidden_source : session.mtp_.target_hidden,
              session.mtp_.h, &session.control_->hidden_row, s_.mtp_h, n,
              hc_dim, stream_);
  }
  // Unlike the HC mixers, this normalization spans the complete HC * H row.
  RmsNormRows(hidden, l.nextn_hnorm.f32(), s_.mtp_h, n, hc_dim, 1, c.rms_eps,
              stream_);
  if (trace && !copy_trace(s_.mtp_h + final_row, trace->normalized_hidden))
    return false;
  const bool wide_mtp_kv =
      prefill_phase && kv_only && !l.attn_qkv.empty() && MatrixRows(n);
  if (wide_mtp_kv) {
    q8t_src_ = nullptr;
    half_src_ = nullptr;
    if (!Dense(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
               error_msg) ||
        !Dense(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res, n * c.hc_count,
               error_msg)) {
      return false;
    }
  } else if (!DenseBatch(l.nextn_fc_embedding, s_.mtp_embd, s_.mtp_eproj, n,
                         error_msg) ||
             !DenseBatch(l.nextn_fc_hidden, s_.mtp_h, s_.mtp_res,
                         n * c.hc_count, error_msg)) {
    return false;
  }
  MtpAddEmbedding(s_.mtp_eproj, s_.mtp_res, n, c.hidden_size, c.hc_count,
                  stream_);
  if (trace && !copy_trace(s_.mtp_res + final_row, trace->fused))
    return false;
  Session::AttentionState attn;
  attn.rope = session.vision_input_.rope();
  attn.k_cache = session.mtp_.k_cache;
  attn.v_cache = session.mtp_.v_cache;
  attn.index_k = session.mtp_.index_k;
  attn.block_k = session.mtp_.block_k;
  // The draft block's attention runs at its own position.
  // Catch-up exports KV for every row but only carries its final residual.
  // Preserve that row's original query tile; earlier attention results
  // never contribute to the carried state.
  const bool last_only =
      !token && !candidates && n > 32 && control_host_->hidden_row >= 0;
  // Keep the final 128-column tile (and its predecessor for short tails).
  // At least 96 rows retain the wide mixer/projection arithmetic. Attention
  // still writes every KV/indexer row before the scratch view is narrowed.
  // Short catch-up also carries only its final row. Keep two rows so the
  // router and projections retain their multi-row arithmetic; the single
  // row route has a different floating-point reduction.
  const auto skipped =
      control_host_->hidden_row >= 0 && n > 2 && n <= kVecBatch
          ? n - 2
          : (last_only && n >= 224 ? (n - 96) / 128 * 128 : 0U);
  const bool cache_only = kv_only && !l.attn_qkv.empty();
  if (wide_mtp_kv) {
    q8t_src_ = nullptr;
    half_src_ = nullptr;
    if (!HcMix(l.hc_attn, s_.mtp_res, false, s_.mixed, nullptr, n, error_msg)) {
      return false;
    }
  } else if (!HcMixBatch(l.hc_attn, s_.mtp_res, false, s_.mixed,
                         cache_only ? nullptr : s_.inject, n, error_msg)) {
    return false;
  }
  if (cache_only) {
    // Known trunk rows replace the predictor residual on the next forward.
    // Only K/V and pooled indexer keys survive this catch-up. Slice the
    // packed Q/gate/K/V weight without copying or changing its arithmetic.
    auto kv = l.attn_qkv;
    const TensorRef layout{.type = kv.type, .cols = kv.cols};
    kv.data = static_cast<std::uint8_t*>(kv.data) +
              std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
    kv.rows = 2 * c.AttentionKvDim();
    const bool kv_ok = wide_mtp_kv ? Dense(kv, s_.mixed, s_.qg, n, error_msg)
                                   : DenseBatch(kv, s_.mixed, s_.qg, n, error_msg);
    if (!kv_ok ||
        !PrepareAttention(s_.qg, kv.rows, nullptr, l.attn_k_norm.f32(), nullptr,
                          nullptr, attn.k_cache, attn.v_cache, n, 0,
                          c.num_kv_heads, c.head_dim, c.rotary_dim,
                          &session.control_->mtp_position, c.rope_theta,
                          c.rms_eps, stream_, attn.rope, false, yarn_)) {
      AssignError(error_msg, "MTP cache projection failed");
      return false;
    }
    const auto capacity =
        IndexerCapacity(c, options_.max_batch, session.max_context_);
    const bool ik_ok =
        wide_mtp_kv ? Dense(l.indexer_k, s_.mixed, s_.ik, n, error_msg)
                    : DenseBatch(l.indexer_k, s_.mixed, s_.ik, n, error_msg);
    if (!ik_ok)
      return false;
    StoreRows(s_.ik, attn.index_k, n, c.indexer_head_dim,
              &session.control_->mtp_position, capacity, stream_);
    PoolIndexerBlocks(
        attn.index_k, l.indexer_k_norm.f32(), attn.block_k,
        &session.control_->mtp_blocks, &session.control_->mtp_position, n,
        pool_grid, c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
        c.rope_theta, c.rms_eps, capacity, stream_, attn.rope, yarn_);
    return true;
  }
  if (!l.attn_qkv.empty()) {
    if (!DenseBatch(l.attn_qkv, s_.mixed, s_.qg, n, error_msg))
      return false;
  } else if (!DenseBatch(l.attn_q, s_.mixed, s_.qg, n, error_msg) ||
             !DenseBatch(l.attn_k, s_.mixed, s_.k, n, error_msg) ||
             !DenseBatch(l.attn_v, s_.mixed, s_.v, n, error_msg)) {
    return false;
  }
  if (!Attention(l, attn, s_.mixed, s_.block_out, n,
                 &session.control_->mtp_position, &session.control_->mtp_blocks,
                 pos, pool_grid, session.max_context_,
                 pos + n > c.indexer_top_k, error_msg, last_only, true,
                 skipped == 0)) {
    return false;
  }
  struct RestoreScratch {
    const Executor* executor;
    Scratch scratch;
    bool changed;
    ~RestoreScratch() {
      if (changed)
        executor->UseScratch(scratch);
    }
  } restore{this, s_, skipped != 0};
  const auto tail_rows = n - skipped;
  const auto tail_last = static_cast<std::size_t>(tail_rows - 1) * hc_dim;
  if (skipped != 0) {
    auto tail = RowScratch(s_, skipped);
    // Keep the producer's inject stride: it may use vectorized partials or
    // a single quantized projection rather than RowScratch's scalar layout.
    tail.inject = s_.inject + static_cast<std::size_t>(skipped) * c.hc_count *
                                  inject_parts_;
    UseScratch(tail);
    if (!Dense(l.attn_out, s_.ctx, s_.block_out, tail_rows, error_msg))
      return false;
  }
  // A trace reads the residual before the mixer.
  Combine(s_.mtp_res, l.hc_ffn.norm.f32(), tail_rows, nullptr,
          trace == nullptr ? &l.hc_ffn : nullptr);
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->attention))
    return false;
  if (!session.CheckCancellation(error_msg))
    return false;
  if (!HcMix(l.hc_ffn, s_.mtp_res, true, s_.mixed, s_.inject, tail_rows,
             error_msg) ||
      (trace && !copy_trace(s_.mixed + static_cast<std::size_t>(tail_rows - 1) *
                                           c.hidden_size,
                            trace->ffn_input))) {
    return false;
  }
  if (skipped != 0 && tail_rows == 2 &&
      !Check(hipMemcpyAsync(s_.mixed, s_.mixed + c.hidden_size,
                            c.hidden_size * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP tail padding", error_msg)) {
    return false;
  }
  // The discarded padding row shares the final row's routed experts, so
  // preserving multi-row arithmetic does not reread another expert set.
  if (!Moe(l, s_.mixed, s_.block_out, tail_rows, error_msg, last_only)) {
    return false;
  }
  Combine(s_.mtp_res, nullptr, tail_rows);
  if (trace &&
      !copy_trace(s_.block_out +
                      static_cast<std::size_t>(tail_rows - 1) * c.hidden_size,
                  trace->ffn_output))
    return false;
  if (trace && !copy_trace(s_.mtp_res + tail_last, trace->hidden))
    return false;
  if (trace && !trace->head.empty()) {
    if (!HcMix(l.nextn_head, s_.mtp_res + tail_last, false, s_.mixed, nullptr,
               1, error_msg) ||
        !copy_trace(s_.mixed, trace->head))
      return false;
  }
  const float* last = s_.mtp_res + tail_last;
  if (!Check(hipMemcpyAsync(session.mtp_.h, last, hc_dim * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP hidden carry", error_msg)) {
    return false;
  }
  if (!token && !candidates)
    return true;
  if (!MtpHead(l.nextn_head, last, token, candidates,
               draft_subset ? &session : nullptr, error_msg))
    return false;
  if (session.mtp_.t1_hidden != nullptr &&
      !Check(hipMemcpyAsync(session.mtp_.t1_hidden, s_.mixed,
                            static_cast<std::size_t>(c.hidden_size) *
                                sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "MTP t1 hidden", error_msg)) {
    return false;
  }
  return true;
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
