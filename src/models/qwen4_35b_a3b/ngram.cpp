#include "src/models/qwen4_35b_a3b/ngram.hpp"

#include "src/models/qwen4_35b_a3b/ngram_remainder.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#endif
#if defined(_WIN32)
#include <intrin.h>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/platform/fs.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>
#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace gufo::models::qwen4_35b_a3b {
namespace {

constexpr std::size_t kPage = 4096;
// Next-chunk prefetch hides later gathers behind the current transformer
// pass, but a prefill's first chunk waits for its own gather. Readers block
// in `pread`, so the pool sets that gather's queue depth.
constexpr std::size_t kWorkers = 128;
constexpr std::size_t kMappedWorkers = 16;
constexpr std::size_t kReadBatch = 8;
constexpr std::size_t kMappedReadBatch = 64;

#if !defined(_WIN32)
std::uint64_t ReadLinuxNonCmaAvailableBytes() noexcept {
  std::ifstream meminfo("/proc/meminfo");
  if (!meminfo.is_open()) {
    return 0;
  }
  std::uint64_t mem_avail_kb = 0;
  std::uint64_t cma_free_kb = 0;
  std::string key;
  std::uint64_t val = 0;
  std::string unit;
  while (meminfo >> key >> val) {
    std::getline(meminfo, unit);
    if (key == "MemAvailable:") {
      mem_avail_kb = val;
    } else if (key == "CmaFree:") {
      cma_free_kb = val;
    }
  }
  return mem_avail_kb > cma_free_kb ? (mem_avail_kb - cma_free_kb) * 1024ULL
                                    : 0ULL;
}
#endif
constexpr std::size_t kBatchJobs = 1024;
constexpr std::size_t kCacheBytes = 128 * 1024 * 1024;
// An idle SSD leaves its active power state: on a WD SN7100 a 4 KiB direct
// read took 0.15 ms up to 24 ms after the previous one and 0.95 ms from
// 33 ms on. A decode step is longer than that, so every token's gather paid
// the wake-up while the GPU had already finished the layers before the PLE
// (about 0.4 ms idle per token). While decode-sized gathers keep arriving,
// one page is read at this interval; the reads stop kWarmWindow after the
// last gather.
constexpr auto kWarmInterval = std::chrono::milliseconds(10);
constexpr auto kWarmWindow = std::chrono::milliseconds(250);

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
// bf16 -> f32 is a 16-bit shift of the raw bits, so the widening needs no
// float conversions: zero-extend, shift, reinterpret each 16-lane group.
__attribute__((target("avx512f"))) void DecodeBf16Avx512(
    const std::uint8_t* src, float* dst, std::uint32_t dim) noexcept {
  std::uint32_t i = 0;
  for (; i + 16 <= dim; i += 16) {
    const __m512i bits = _mm512_cvtepu16_epi32(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i)));
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16)));
  }
  if (i < dim) {
    for (; i < dim; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(dst + i, &f, sizeof(float));
    }
  }
}

#endif

}  // namespace

void HashNgramRows(const Config& c, NgramHistory& history,
                   std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows) {
  const std::uint32_t n = c.ple_ngram_size;
  const std::int64_t eos = c.ple_eos_token;
  std::array<std::uint64_t, Config::kMaxPleNgram> ctx{};
#if defined(__SIZEOF_INT128__)
  // Cache by divisor value, so mutation or address reuse of Config is safe.
  thread_local std::array<detail::HeadRemainder, Config::kMaxPleHeads>
      remainders;
  for (std::uint32_t h = 0; h < c.ple_heads; ++h)
    remainders[h].SetDivisor(c.ple_head_vocab[h]);
#endif
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    // The token's own EOS does not cut its context, only an older one does.
    ctx[0] = static_cast<std::uint64_t>(tokens[i]);
    bool cut = false;
    for (std::uint32_t s = 1; s < n; ++s) {
      const std::int32_t t = cut ? NgramHistory::kNone : history.prev[s - 1];
      cut = cut || t < 0 || t == eos;
      ctx[s] = static_cast<std::uint64_t>(cut ? eos : t);
    }
    std::uint32_t* out = rows.data() + i * c.ple_heads;
    for (std::uint32_t order = 2; order <= n; ++order) {
      std::uint64_t mixed = ctx[0] * c.ple_multipliers[0];
      for (std::uint32_t j = 1; j < order; ++j) {
        mixed ^= ctx[j] * c.ple_multipliers[j];
      }
      const std::uint32_t base = (order - 2) * c.ple_heads_per_ngram;
      for (std::uint32_t g = 0; g < c.ple_heads_per_ngram; ++g) {
        const std::uint32_t h = base + g;
#if defined(__SIZEOF_INT128__)
        out[h] = remainders[h](mixed) + c.ple_head_offsets[h];
#else
        out[h] = static_cast<std::uint32_t>(mixed % c.ple_head_vocab[h]) +
                 c.ple_head_offsets[h];
#endif
      }
    }
    for (std::size_t s = history.prev.size(); s-- > 1;) {
      history.prev[s] = history.prev[s - 1];
    }
    history.prev[0] = tokens[i];
  }
}

NgramTable::~NgramTable() {
  (void)WaitRead();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  warm_.notify_all();
  for (auto& w : workers_) {
    w.join();
  }
  if (warmer_.joinable()) {
    warmer_.join();
  }
#if !defined(_WIN32)
  if (mapped_view_ != nullptr) {
    ::munmap(mapped_view_, mapped_view_size_);
    mapped_view_ = nullptr;
    mapped_rows_ = nullptr;
    mapped_view_size_ = 0;
  }
#else
  if (mapped_view_ != nullptr) {
    ::UnmapViewOfFile(mapped_view_);
    mapped_view_ = nullptr;
    mapped_rows_ = nullptr;
    mapped_view_size_ = 0;
  }
  if (mapped_section_ != nullptr) {
    ::CloseHandle(static_cast<HANDLE>(mapped_section_));
    mapped_section_ = nullptr;
  }
#endif
  if (file_ != platform::kInvalidFile) {
    platform::CloseFile(file_);
  }
}

std::unique_ptr<NgramTable> NgramTable::Open(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, core::GgmlType type, std::string* error_msg) {
  const bool blocked =
      type == core::GgmlType::kIQ4_NL || type == core::GgmlType::kQ8_0;
  const std::size_t block = blocked ? 32 : 1;
  const std::size_t block_bytes = type == core::GgmlType::kIQ4_NL ? 18
                                  : type == core::GgmlType::kQ8_0 ? 34
                                                                  : 2;
  if ((!blocked && type != core::GgmlType::kBF16) || row_dim == 0 ||
      row_dim % block != 0) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported n-gram table format";
    }
    return nullptr;
  }
  return OpenRows(file, file_offset, rows, row_dim,
                  row_dim / block * block_bytes, type, error_msg);
}

std::unique_ptr<NgramTable> NgramTable::OpenEncoded(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, std::size_t row_bytes, NgramRowDecoder decode,
    std::string* error_msg) {
  if (!decode || row_dim == 0 || row_bytes == 0 || row_bytes > kCacheBytes) {
    if (error_msg != nullptr) {
      *error_msg = "unsupported encoded n-gram table";
    }
    return nullptr;
  }
  auto t = OpenRows(file, file_offset, rows, row_dim, row_bytes,
                    core::GgmlType::kI32, error_msg);
  if (t != nullptr) {
    t->decode_ = std::move(decode);
  }
  return t;
}

std::unique_ptr<NgramTable> NgramTable::OpenRows(
    platform::PlatformFile file, std::uint64_t file_offset, std::uint64_t rows,
    std::uint32_t row_dim, std::size_t row_bytes, core::GgmlType type,
    std::string* error_msg) {
  std::unique_ptr<NgramTable> t(new NgramTable());
  t->type_ = type;
  t->row_dim_ = row_dim;
  t->row_bytes_ = row_bytes;
  t->rows_ = rows;
  t->base_offset_ = file_offset;
#if !defined(_WIN32)
  const char* mmap_env = std::getenv("GUFO_QWEN4_PLE_MMAP");
  const bool disable_mmap =
      mmap_env != nullptr && std::string_view(mmap_env) == "0";
  const bool force_mmap =
      mmap_env != nullptr && std::string_view(mmap_env) == "1";
  const std::uint64_t total_bytes = rows * static_cast<std::uint64_t>(row_bytes);
  const std::uint64_t non_cma_avail = ReadLinuxNonCmaAvailableBytes();
  if (!disable_mmap && platform::FileValid(file) && total_bytes > 0 &&
      (force_mmap || (total_bytes <= (16ULL << 30) &&
                      non_cma_avail >= total_bytes + (16ULL << 30)))) {
    const std::size_t page = platform::SystemPageSize();
    const std::uint64_t map_off =
        file_offset & ~static_cast<std::uint64_t>(page - 1);
    const std::size_t head_pad =
        static_cast<std::size_t>(file_offset - map_off);
    const std::size_t view_size =
        head_pad + static_cast<std::size_t>(total_bytes);
    void* view = ::mmap(nullptr, view_size, PROT_READ, MAP_SHARED, file,
                        static_cast<off_t>(map_off));
    if (view != MAP_FAILED) {
      (void)::madvise(view, view_size, MADV_WILLNEED);
      const char* prefault_env = std::getenv("GUFO_QWEN4_PLE_PREFAULT");
      const bool do_prefault =
          prefault_env == nullptr || std::string_view(prefault_env) != "0";
      if (do_prefault) {
        const auto* bytes = static_cast<const std::uint8_t*>(view);
        const std::size_t total_pages = (view_size + page - 1) / page;
        const std::size_t pf_threads =
            std::min<std::size_t>(kMappedWorkers, std::max<std::size_t>(1, total_pages));
        std::vector<std::thread> pfs;
        pfs.reserve(pf_threads);
        for (std::size_t tid = 0; tid < pf_threads; ++tid) {
          pfs.emplace_back([bytes, view_size, page, total_pages, pf_threads, tid] {
            const std::size_t begin_page = (total_pages * tid) / pf_threads;
            const std::size_t end_page = (total_pages * (tid + 1)) / pf_threads;
            std::uint64_t acc = 0;
            for (std::size_t p_idx = begin_page; p_idx < end_page; ++p_idx) {
              const std::size_t off = p_idx * page;
              if (off < view_size) {
                acc += bytes[off];
              }
            }
            asm volatile("" : : "r"(acc) : "memory");
          });
        }
        for (auto& th : pfs) {
          th.join();
        }
      }
      const char* mlock_env = std::getenv("GUFO_QWEN4_PLE_MLOCK");
      if (mlock_env != nullptr && std::string_view(mlock_env) == "1") {
        (void)::mlock(view, view_size);
      }
      t->mapped_view_ = view;
      t->mapped_view_size_ = view_size;
      t->mapped_rows_ = static_cast<const std::uint8_t*>(view) + head_pad;
      for (std::size_t i = 0; i < kMappedWorkers; ++i) {
        t->workers_.emplace_back([raw = t.get()] { raw->Worker(); });
      }
      return t;
    }
  }
#else
  const char* mmap_env = std::getenv("GUFO_QWEN4_PLE_MMAP");
  const bool disable_mmap =
      mmap_env != nullptr && std::string_view(mmap_env) == "0";
  const std::uint64_t total_bytes = rows * static_cast<std::uint64_t>(row_bytes);
  if (!disable_mmap && platform::FileValid(file) && total_bytes > 0) {
    SYSTEM_INFO si{};
    ::GetSystemInfo(&si);
    const std::uint64_t gran =
        si.dwAllocationGranularity > 0 ? si.dwAllocationGranularity : 65536ULL;
    const std::uint64_t map_off = file_offset & ~(gran - 1ULL);
    const std::size_t head_pad =
        static_cast<std::size_t>(file_offset - map_off);
    const std::size_t view_size =
        head_pad + static_cast<std::size_t>(total_bytes);
    HANDLE sec = ::CreateFileMappingW(
        static_cast<HANDLE>(file), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (sec != nullptr) {
      void* view = ::MapViewOfFile(
          sec, FILE_MAP_READ,
          static_cast<DWORD>(map_off >> 32),
          static_cast<DWORD>(map_off & 0xFFFFFFFFULL),
          view_size);
      if (view != nullptr) {
        t->mapped_section_ = sec;
        t->mapped_view_ = view;
        t->mapped_view_size_ = view_size;
        t->mapped_rows_ = static_cast<const std::uint8_t*>(view) + head_pad;
        for (std::size_t i = 0; i < kMappedWorkers; ++i) {
          t->workers_.emplace_back([raw = t.get()] { raw->Worker(); });
        }
        return t;
      }
      ::CloseHandle(sec);
    }
  }
#endif
  t->cache_count_ = std::bit_floor(kCacheBytes / t->row_bytes_);
  t->cache_entries_ = std::make_unique<CacheEntry[]>(t->cache_count_);
  t->cache_rows_.resize(t->cache_count_ * t->row_bytes_);
  // Linux direct I/O avoids retaining every touched row in the page cache;
  // Windows uses cached concurrent reads of the otherwise mapped model.
  // When the platform cannot provide it, rows read buffered through a
  // duplicate: the table always owns the handle it closes.
  t->file_ = platform::ReopenRandomReadFile(file, t->direct_);
  if (!platform::FileValid(t->file_)) {
    t->file_ = platform::DuplicateFile(file);
  }
  if (t->file_ == platform::kInvalidFile) {
    if (error_msg != nullptr) {
      *error_msg = "cannot open bound n-gram table";
    }
    return nullptr;
  }
  for (std::size_t i = 0; i < kWorkers; ++i) {
    t->workers_.emplace_back([raw = t.get()] { raw->Worker(); });
  }
  // Buffered rows come from the page cache, which has no wake-up to hide.
  if (t->direct_) {
    t->warmer_ = std::thread([raw = t.get()] { raw->KeepWarm(); });
  }
  return t;
}

void NgramTable::DecodeRow(const std::uint8_t* src, float* dst,
                           std::uint32_t row) const {
  if (decode_) {
    decode_(src, row, dst);
    return;
  }
  if (type_ == core::GgmlType::kIQ4_NL) {
    gufo::quant::DequantizeIQ4_NL(src, dst, row_dim_);
  } else if (type_ == core::GgmlType::kQ8_0) {
    gufo::quant::DequantizeQ8_0(src, dst, row_dim_);
  } else {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    static const bool has_avx512f = []() noexcept -> bool {
#if defined(_WIN32)
      int info[4] = {0, 0, 0, 0};
      __cpuidex(info, 7, 0);
      return (info[1] & (1 << 16)) != 0;
#else
      return __builtin_cpu_supports("avx512f");
#endif
    }();
    if (has_avx512f) {
      DecodeBf16Avx512(src, dst, row_dim_);
      return;
    }
#endif
    for (std::uint32_t i = 0; i < row_dim_; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src + 2 * i, 2);
      const std::uint32_t f = static_cast<std::uint32_t>(bits) << 16;
      std::memcpy(dst + i, &f, sizeof(float));
    }
  }
}

bool NgramTable::ReadCached(std::uint32_t row, float* dst) {
  if (mapped_rows_ != nullptr) {
    if (row >= rows_) {
      return false;
    }
    DecodeRow(mapped_rows_ + static_cast<std::size_t>(row) * row_bytes_, dst,
              row);
    return true;
  }
  if (cache_count_ == 0) {
    return false;
  }
  const std::size_t slot = (row * 2654435761U) & (cache_count_ - 1);
  CacheEntry& entry = cache_entries_[slot];
  if (entry.busy.test_and_set(std::memory_order_acquire)) {
    return false;
  }
  const bool hit = entry.valid && entry.row == row;
  if (hit) {
    DecodeRow(cache_rows_.data() + slot * row_bytes_, dst, row);
  }
  entry.busy.clear(std::memory_order_release);
  return hit;
}

bool NgramTable::ReadOne(std::uint32_t row, float* dst,
                         std::vector<std::uint8_t>& buf, NgramCounters* owner) {
  if (row >= rows_) {
    return false;
  }
  if (ReadCached(row, dst)) {
    if (owner != nullptr)
      owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  const std::uint64_t offset = base_offset_ + row * row_bytes_;
  const std::uint64_t begin = direct_ ? offset & ~(kPage - 1) : offset;
  const std::uint64_t end =
      direct_ ? (offset + row_bytes_ + kPage - 1) & ~(kPage - 1)
              : offset + row_bytes_;
  const std::size_t length = end - begin;
  if (buf.size() < length + kPage) {
    buf.resize(length + kPage);
  }
  // O_DIRECT needs a page-aligned buffer; align inside the vector.
  auto* base =
      reinterpret_cast<std::uintptr_t>(buf.data()) % kPage == 0
          ? buf.data()
          : buf.data() +
                (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage);
  // The aligned window may run past the end of the file: only the row's own
  // bytes have to arrive.
  const std::size_t needed = (offset - begin) + row_bytes_;
  const std::size_t slot =
      cache_count_ != 0 ? (row * 2654435761U) & (cache_count_ - 1) : 0;
  CacheEntry* entry = cache_count_ != 0 ? &cache_entries_[slot] : nullptr;
  std::uint8_t* cached =
      entry != nullptr ? cache_rows_.data() + slot * row_bytes_ : nullptr;
  std::size_t got = 0;
  std::error_code ec;
  while (got < needed) {
    const std::size_t n =
        platform::ReadAt(file_, begin + got, base + got, length - got, ec);
    if (n == 0 && ec == std::errc::interrupted) {
      continue;
    }
    if (n == 0) {
      return false;
    }
    got += n;
  }
  if (owner != nullptr)
    owner->disk_reads_.fetch_add(1, std::memory_order_relaxed);
  // Cache only a complete row, still in its original quantized format.
  // A busy slot is skipped; readers never wait for another row's I/O.
  if (entry != nullptr &&
      !entry->busy.test_and_set(std::memory_order_acquire)) {
    std::memcpy(cached, base + (offset - begin), row_bytes_);
    entry->row = row;
    entry->valid = true;
    entry->busy.clear(std::memory_order_release);
  }
  DecodeRow(base + (offset - begin), dst, row);
  return true;
}

void NgramTable::Worker() {
  std::vector<std::uint8_t> buf;
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    wake_.wait(lock,
               [&] { return stop_ || (active_ && next_job_ < jobs_.size()); });
    if (stop_) {
      return;
    }
    // Large gathers amortize the queue lock. Small gathers keep one read
    // per worker, so decode does not serialize its few rows into a batch.
    std::array<Job, kMappedReadBatch> batch;
    const std::size_t max_batch =
        mapped_rows_ != nullptr ? kMappedReadBatch : kReadBatch;
    const std::size_t count = std::min(
        jobs_.size() >= kBatchJobs ? max_batch : 1, jobs_.size() - next_job_);
    std::copy_n(jobs_.data() + next_job_, count, batch.data());
    next_job_ += count;
    lock.unlock();
    bool ok = true;
    for (std::size_t i = 0; i < count; ++i) {
      ok = ReadOne(batch[i].row, batch[i].dst, buf, batch[i].owner) && ok;
    }
    lock.lock();
    failed_ = failed_ || !ok;
    pending_ -= count;
    if (pending_ == 0) {
      done_.notify_all();
    }
  }
}

void NgramTable::KeepWarm() {
  std::vector<std::uint8_t> buf(2 * kPage);
  auto* page =
      buf.data() +
      (kPage - reinterpret_cast<std::uintptr_t>(buf.data()) % kPage) % kPage;
  const std::uint64_t offset = base_offset_ & ~(kPage - 1);
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    warm_.wait(lock, [&] { return stop_ || warm_armed_; });
    while (!stop_ && warm_armed_) {
      if (warm_.wait_for(lock, kWarmInterval, [&] { return stop_; }))
        break;
      if (std::chrono::steady_clock::now() >= warm_until_) {
        warm_armed_ = false;
        break;
      }
      // A gather in flight already keeps the device busy.
      if (active_ && pending_ != 0)
        continue;
      lock.unlock();
      std::error_code ec;
      (void)platform::ReadAt(file_, offset, page, kPage, ec);
      lock.lock();
    }
    if (stop_)
      return;
  }
}

bool NgramTable::ReadRawRange(std::uint64_t byte_offset, void* dst,
                              std::size_t bytes) const {
  const std::uint64_t total_bytes =
      rows_ * static_cast<std::uint64_t>(row_bytes_);
  if (byte_offset > total_bytes || bytes > total_bytes - byte_offset) {
    return false;
  }
  if (bytes == 0) return true;
  if (mapped_rows_ != nullptr) {
    std::memcpy(dst, mapped_rows_ + byte_offset, bytes);
    return true;
  }
  if (!platform::FileValid(file_)) {
    return false;
  }
  auto* out_bytes = static_cast<std::uint8_t*>(dst);
  if (!direct_) {
    std::size_t done = 0;
    std::error_code ec;
    while (done < bytes) {
      const std::size_t chunk = std::min<std::size_t>(bytes - done, 16ULL << 20);
      const std::size_t got = platform::ReadAt(
          file_, base_offset_ + byte_offset + done, out_bytes + done, chunk, ec);
      if (got == 0 && ec == std::errc::interrupted) continue;
      if (got == 0) return false;
      done += got;
    }
    return true;
  }
  const std::uint64_t abs_off = base_offset_ + byte_offset;
  const std::uint64_t aligned_begin = abs_off & ~(kPage - 1);
  const std::uint64_t aligned_end = (abs_off + bytes + kPage - 1) & ~(kPage - 1);
  const std::size_t head = static_cast<std::size_t>(abs_off - aligned_begin);
  const std::size_t aligned_len = static_cast<std::size_t>(aligned_end - aligned_begin);
  std::vector<std::uint8_t> tmp(aligned_len + kPage);
  auto* base = reinterpret_cast<std::uintptr_t>(tmp.data()) % kPage == 0
                   ? tmp.data()
                   : tmp.data() + (kPage - reinterpret_cast<std::uintptr_t>(tmp.data()) % kPage);
  std::size_t done = 0;
  std::error_code ec;
  while (done < aligned_len) {
    const std::size_t chunk = std::min<std::size_t>(aligned_len - done, 16ULL << 20);
    const std::size_t got = platform::ReadAt(file_, aligned_begin + done, base + done, chunk, ec);
    if (got == 0 && ec == std::errc::interrupted) continue;
    if (got == 0) break;
    done += got;
  }
  if (done < head + bytes) return false;
  std::memcpy(out_bytes, base + head, bytes);
  return true;
}

void NgramTable::ReleaseHostResources() {
  (void)WaitRead();
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  warm_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
  workers_.clear();
  if (warmer_.joinable()) {
    warmer_.join();
  }
#if !defined(_WIN32)
  if (mapped_view_ != nullptr) {
    (void)::munmap(mapped_view_, mapped_view_size_);
    mapped_view_ = nullptr;
    mapped_rows_ = nullptr;
    mapped_view_size_ = 0;
  }
#else
  if (mapped_view_ != nullptr) {
    ::UnmapViewOfFile(mapped_view_);
    mapped_view_ = nullptr;
    mapped_rows_ = nullptr;
    mapped_view_size_ = 0;
  }
  if (mapped_section_ != nullptr) {
    ::CloseHandle(mapped_section_);
    mapped_section_ = nullptr;
  }
#endif
  if (platform::FileValid(file_)) {
    platform::CloseFile(file_);
    file_ = platform::kInvalidFile;
  }
  cache_entries_.reset();
  cache_rows_.clear();
  cache_rows_.shrink_to_fit();
  cache_count_ = 0;
  first_rows_.clear();
  first_rows_.shrink_to_fit();
  jobs_.clear();
  jobs_.shrink_to_fit();
  copies_.clear();
  copies_.shrink_to_fit();
}

bool NgramTable::Read(std::span<const std::uint32_t> rows,
                      std::span<float> out) {
  return StartRead(rows, out) && WaitRead();
}

void NgramTable::ReserveGather(std::size_t rows) {
  const std::lock_guard lock(mutex_);
  if (active_)
    throw std::logic_error("cannot reserve an outstanding n-gram gather");
  if (rows > std::numeric_limits<std::size_t>::max() / 4)
    throw std::length_error("n-gram gather is too large");
  const auto capacity = std::bit_ceil(std::max<std::size_t>(2, rows * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  // Touch the reserved pages too: later, larger prefills should not fault
  // their scratch while cache backing is being populated.
  jobs_.resize(rows);
  jobs_.clear();
  copies_.resize(rows);
  copies_.clear();
}

bool NgramTable::StartRead(std::span<const std::uint32_t> rows,
                           std::span<float> out,
                           std::span<const NgramGatherOwner> owners) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::size_t owned = 0;
  for (const auto& owner : owners)
    owned += owner.rows;
  if (active_ || rows.size() > out.size() / row_dim_ ||
      rows.size() > std::numeric_limits<std::size_t>::max() / 4 ||
      (!owners.empty() && owned != rows.size()) ||
      std::any_of(rows.begin(), rows.end(),
                  [this](std::uint32_t row) { return row >= rows_; })) {
    return false;
  }
  for (const auto& owner : owners) {
    if (owner.counters != nullptr)
      owner.counters->rows_.fetch_add(owner.rows, std::memory_order_relaxed);
  }
  // A node-based map allocates on every gather. Those allocations can wait
  // behind background cache page registration before any GPU work is queued.
  // Keep a flat table at most half full and clear only this gather's size;
  // decode after a large prefill must not scan the whole retained capacity.
  constexpr auto empty = std::numeric_limits<std::size_t>::max();
  const auto capacity =
      std::bit_ceil(std::max<std::size_t>(2, rows.size() * 2));
  if (first_rows_.size() < capacity)
    first_rows_.resize(capacity);
  auto first = std::span(first_rows_).first(capacity);
  std::ranges::fill(first, empty);
  jobs_.clear();
  copies_.clear();
  jobs_.reserve(rows.size());
  copies_.reserve(rows.size());
  auto owner = owners.begin();
  std::size_t owner_end = owner != owners.end() ? owner->rows : rows.size();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    while (i == owner_end) {
      ++owner;
      owner_end += owner->rows;
    }
    NgramCounters* const counters =
        owner != owners.end() ? owner->counters : nullptr;
    const auto hash = std::uint64_t{rows[i]} * 0x9e3779b97f4a7c15ULL;
    auto slot = static_cast<std::size_t>(hash ^ (hash >> 32)) & (capacity - 1);
    while (first[slot] != empty && rows[first[slot]] != rows[i])
      slot = (slot + 1) & (capacity - 1);
    if (first[slot] == empty) {
      first[slot] = i;
      jobs_.push_back({rows[i], out.data() + i * row_dim_, counters});
    } else {
      copies_.push_back(
          {out.data() + first[slot] * row_dim_, out.data() + i * row_dim_});
      if (counters != nullptr)
        counters->dedup_rows_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  if (jobs_.size() >= kBatchJobs) {
    std::sort(jobs_.begin(), jobs_.end(),
              [](const Job& a, const Job& b) { return a.row < b.row; });
  } else {
    // Small cached gathers avoid waking the I/O pool for every decode
    // token. Large prefills still parallelize their row conversions.
    std::erase_if(jobs_, [this](const Job& job) {
      if (!ReadCached(job.row, job.dst))
        return false;
      if (job.owner != nullptr)
        job.owner->cache_hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    });
  }
  next_job_ = 0;
  pending_ = jobs_.size();
  failed_ = false;
  active_ = true;
  if (direct_ && rows.size() < kBatchJobs) {
    warm_until_ = std::chrono::steady_clock::now() + kWarmWindow;
    if (!warm_armed_) {
      warm_armed_ = true;
      warm_.notify_one();
    }
  }
  // A decode gather has a handful of reads: wake one reader per read, not
  // the whole pool. Readers keep taking jobs until the queue is empty.
  if (pending_ >= workers_.size()) {
    wake_.notify_all();
  } else {
    for (std::size_t i = 0; i < pending_; ++i)
      wake_.notify_one();
  }
  return true;
}

bool NgramTable::WaitRead() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!active_) {
    return false;
  }
  done_.wait(lock, [&] { return pending_ == 0; });
  if (!failed_) {
    for (const Copy& copy : copies_) {
      std::copy_n(copy.src, row_dim_, copy.dst);
    }
  }
  jobs_.clear();
  copies_.clear();
  active_ = false;
  return !failed_;
}

}  // namespace gufo::models::qwen4_35b_a3b
