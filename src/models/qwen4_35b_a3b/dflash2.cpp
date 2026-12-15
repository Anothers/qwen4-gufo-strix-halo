#include "src/models/qwen4_35b_a3b/dflash2.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <string_view>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <stdexcept>
#include <string_view>
#include <variant>

#include "src/models/qwen4_35b_a3b/kernels/rocm/dflash2.hpp"

namespace gufo::models::qwen4_35b_a3b {
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("flash-next dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int kE = d2::kEmbd;
constexpr int B = d2::kBlock;
constexpr int S = Dflash2::kMaxSessions;
// Rows per context GEMV pass. The GEMVs pick kernels by row count (Q4_K
// rounds differently above 16 rows, Q2_K above 8), and a position's row comes
// from a prompt pass, a decode commit (1..8 rows) or a restored window: at
// most 8 rows per pass round every row as a commit does, so the context, and
// a seeded request's drafts, do not depend on how its rows arrived.
constexpr int kInjectRows = 64;
// one session's attention split workspace (floats)
constexpr std::size_t kAttnWs = static_cast<std::size_t>(d2::kHeads) *
                                d2::kAttnSplits * B * (d2::kHead + 2);
constexpr std::size_t kDmtpAttnWs = static_cast<std::size_t>(d2::kHeads) *
                                    d2::kAttnSplits * B * (d2::kDmtpHead + 2);
static_assert(d2::kFeat == static_cast<int>(Dflash2::kFeatureValues));
static_assert(d2::kTableRows == static_cast<int>(Dflash2::kTableRows));

/// A K-quant weight matrix of the Q4_K_M recipe (Q4_K or Q6_K).
struct Mat {
  const void* w = nullptr;
  int type = 0;  // ggml type
};

}  // namespace

struct Dflash2::Impl {
  std::unique_ptr<GgufReader> reader;
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  Target target{};
  std::vector<void*> allocs;
  float theta = 1e4f, eps = 1e-6f, softcap = 0.f;
  bool is_causal = false;
  bool is_dmtp = false;
  bool post_next_hc_mix = false;
  bool consecutive_mask = false;
  float clip_mlp = 0.f;
  float mtp_prefix_eps = 1e-6f;
  int mask_id = 0;
  int head_rows = 0;
  void* head2 = nullptr;  // draft-only Q2_K copy of the target head

  struct Layer {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr;
    const float *aconv_base = nullptr, *fconv_base = nullptr;
    // DMTP HC + gated attention
    const float *attn_hc_norm = nullptr, *attn_hc_inject = nullptr;
    const float *ffn_hc_norm = nullptr, *ffn_hc_inject = nullptr;
    Mat attn_hc_down, attn_hc_up, ffn_hc_down, ffn_hc_up, wgate;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, kLayers> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;
  // DMTP global weights
  const float *hc_mixer_norm = nullptr, *mtp_prefix_norm = nullptr;
  Mat hc_mixer_down, hc_mixer_up, mtp_prefix_down, mtp_prefix_proj;

  // block scratch: kMaxSessions blocks of 8 rows
  float *x = nullptr, *h = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
        *y = nullptr, *g = nullptr, *u = nullptr, *coef = nullptr, *hid = nullptr,
        *logits = nullptr, *wsa = nullptr, *tk_ws = nullptr, *tk_vals = nullptr,
        *mask = nullptr, *d_conf = nullptr;
  // DMTP extra scratch
  float *H = nullptr, *H_n = nullptr, *hc_low = nullptr, *hc_up = nullptr,
        *gate = nullptr, *mask6 = nullptr, *mtp_low = nullptr, *mtp_delta = nullptr;
  int *tk_ids, *d_anchor, *d_pos, *d_tok;
  unsigned* d_mass;
  _Float16 *h16, *hc16, *a16, *o16;
  float *cand_v, *cand_x, *tab_x;
  int* cand_i;
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float *qs = nullptr, *xs = nullptr, *xs16 = nullptr;
  // injection scratch
  _Float16* c16;
  float *c, *kraw, *vraw;
  // pinned transfers (K7: zero-copy UMA + 16-slot LRU hipGraphExec_t cache)
  int* h_in = nullptr;
  int* d_in_pinned = nullptr;
  char* h_out = nullptr;
  char* d_out_pinned = nullptr;
  std::size_t h_out_bytes = 0;

  struct ProposeGraphKey {
    hipStream_t stream = nullptr;
    int ns = 0;
    int subset = 0;
    int any_candidates = 0;
    struct SeqKey {
      const void* kc0 = nullptr;
      const int* table = nullptr;
      const float* t1_hidden = nullptr;
      int n = 0;
      int first = 0;
      int nsplits = 0;
      int nsplits_full = 0;
      int table_count = 0;
      std::uint32_t temp_bits = 0;
      std::uint32_t topp_bits = 0;
      std::uint32_t minp_bits = 0;
      bool operator==(const SeqKey&) const noexcept = default;
    };
    std::array<SeqKey, S> seq{};
    bool operator==(const ProposeGraphKey&) const noexcept = default;
  };
  struct ProposeGraphSlot {
    ProposeGraphKey key{};
    hipGraphExec_t exec = nullptr;
    std::uint64_t last_used = 0;
  };
  static constexpr std::size_t kProposeGraphCap = 16;
  std::array<ProposeGraphSlot, kProposeGraphCap> graph_cache_{};
  std::uint64_t graph_clock_ = 0;

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, std::max<std::size_t>(1, n) * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  ~Impl() {
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);
    }
    for (auto& sl : graph_cache_) {
      if (sl.exec) {
        (void)hipGraphExecDestroy(sl.exec);
        sl.exec = nullptr;
      }
    }
    for (void* p : allocs)
      (void)hipFree(p);
    if (h_in)
      (void)hipHostFree(h_in);
    if (h_out)
      (void)hipHostFree(h_out);
  }

  /// y[i] = W[i] x for `n` matrices of one input (F16 rows of `k`
  /// values), the input quantized once; `ready`: its producer already wrote
  /// the int8 copy.
  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int kdim,
            const _Float16* x16, float* const* y, int rows,
            bool ready = false) {
    bool quantized = ready;
    for (const int type : {8, 12, 14}) {
      const void* p[d2::kMaxGemvMats] = {};
      int mm[d2::kMaxGemvMats] = {};
      float* yy[d2::kMaxGemvMats] = {};
      int cnt = 0;
      for (int i = 0; i < n; ++i)
        if (w[i].type == type) {
          p[cnt] = w[i].w;
          mm[cnt] = m[i];
          yy[cnt++] = y[i];
        }
      if (cnt == 0)
        continue;
      d2::GemvK(s, type, cnt, p, mm, kdim, x16, yy, rows, qa, qs, xs, xs16,
                quantized);
      quantized = true;
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int kdim, const _Float16* x16,
            float* y, int rows, bool ready = false) {
    Gemv(s, 1, &w, &m, kdim, x16, &y, rows, ready);
  }
  d2::KqOut Kq() { return {.qa = qa, .qs = qs, .xs = xs}; }
};

Dflash2::Dflash2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dflash2::~Dflash2() = default;

std::unique_ptr<Dflash2> Dflash2::Open(const std::string& path,
                                       const Target& target,
                                       std::string* error) {
  try {
    auto ip = std::make_unique<Impl>();
    Impl& D = *ip;
    std::string err;
    D.reader = GgufReader::OpenFile(path, &err);
    if (!D.reader)
      throw std::runtime_error(err);
    const GgufReader& r = *D.reader;
    if (r.GetMetadataString("general.architecture").value_or("") != "dflash")
      throw std::runtime_error("not a DFlash GGUF");
    if (r.FindTensor("selector_hidden.weight") == nullptr)
      throw std::runtime_error("not a DFlash2 GGUF (no candidate selector)");
    auto u32 = [&](const char* k) { return r.GetMetadataUint32(k); };
    if (const auto* m_dmtp = r.FindMetadata("dflash.dmtp")) {
      if (const auto* v_dmtp = std::get_if<bool>(&m_dmtp->value))
        D.is_dmtp = *v_dmtp;
    }
    if (D.is_dmtp) {
      if (u32("dflash.block_count") != 5u ||
          u32("dflash.embedding_length") != static_cast<unsigned>(kE) ||
          u32("dflash.feed_forward_length") != static_cast<unsigned>(d2::kDmtpFf) ||
          u32("dflash.attention.head_count") != 16u ||
          u32("dflash.attention.head_count_kv") != 2u ||
          u32("dflash.attention.key_length") != static_cast<unsigned>(d2::kDmtpHead) ||
          u32("dflash.rope.dimension_count") != static_cast<unsigned>(d2::kDmtpRotary) ||
          u32("dflash.block_size") != 8u ||
          u32("dflash.conv_kernel_size") != 2u ||
          u32("dflash.conv_group_size") != 16u ||
          u32("dflash.selector_rank") != 256u ||
          u32("dflash.selector_top_k") != 16u ||
          u32("dflash.attention.sliding_window") != kWindow)
        throw std::runtime_error("unsupported DMTP hyperparameters");
      D.post_next_hc_mix =
          r.GetMetadataString("dflash.feature_source").value_or("") ==
          "post_next_hc_mix";
      D.clip_mlp = r.GetMetadataFloat32("dflash.clip_mlp_output").value_or(1000.f);
      D.mtp_prefix_eps =
          r.GetMetadataFloat32("dflash.mtp_prefix_eps").value_or(1e-6f);
      if (const auto* m_cm = r.FindMetadata("dflash.consecutive_mask")) {
        if (const auto* v_cm = std::get_if<bool>(&m_cm->value))
          D.consecutive_mask = *v_cm;
      }
      const auto* m = r.FindMetadata("dflash.target_layers");
      std::vector<std::int64_t> ids;
      if (m != nullptr) {
        if (const auto* v = std::get_if<std::vector<std::uint64_t>>(&m->value))
          ids.assign(v->begin(), v->end());
        else if (const auto* vi =
                     std::get_if<std::vector<std::int64_t>>(&m->value))
          ids = *vi;
      }
      const std::vector<std::int64_t> want_dmtp{0, 10, 20, 30, 39};
      if (ids != want_dmtp)
        throw std::runtime_error("unsupported DMTP target layers");
    } else {
      if (u32("dflash.block_count") != 5u ||
          u32("dflash.embedding_length") != static_cast<unsigned>(kE) ||
          u32("dflash.feed_forward_length") != static_cast<unsigned>(d2::kFf) ||
          u32("dflash.attention.head_count") != 16u ||
          u32("dflash.attention.head_count_kv") != 2u ||
          u32("dflash.block_size") != 8u ||
          u32("dflash.conv_kernel_size") != 2u ||
          u32("dflash.conv_group_size") != 16u ||
          u32("dflash.selector_rank") != 256u ||
          u32("dflash.selector_top_k") != 16u ||
          u32("dflash.attention.sliding_window") != kWindow)
        throw std::runtime_error("unsupported DFlash2 hyperparameters");
      {
        // llama.cpp's convention: the target layers whose inputs are the
        // features (incoai's completed layers 5..45, plus one)
        const auto* m = r.FindMetadata("dflash.target_layers");
        std::vector<std::int64_t> ids;
        if (m != nullptr) {
          if (const auto* v = std::get_if<std::vector<std::uint64_t>>(&m->value))
            ids.assign(v->begin(), v->end());
          else if (const auto* vi =
                       std::get_if<std::vector<std::int64_t>>(&m->value))
            ids = *vi;
        }
        const auto want40 = TargetLayers(40);
        const auto want56 = TargetLayers(56);
        const auto want72 = TargetLayers(72);
        if (ids != std::vector<std::int64_t>(want40.begin(), want40.end()) &&
            ids != std::vector<std::int64_t>(want56.begin(), want56.end()) &&
            ids != std::vector<std::int64_t>(want72.begin(), want72.end()))
          throw std::runtime_error("unsupported DFlash2 target layers");
      }
    }
    D.theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4f);
    D.eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
                .value_or(1e-6f);
    D.softcap =
        r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(0.f);
    if (const auto* m_causal = r.FindMetadata("dflash.attention.causal")) {
      if (const auto* v_causal = std::get_if<bool>(&m_causal->value))
        D.is_causal = *v_causal;
    }
    const auto mask = r.GetMetadataUint32("tokenizer.ggml.mask_token_id");
    if (!mask || static_cast<int>(*mask) >= target.vocab)
      throw std::runtime_error("DFlash2 mask token outside the vocabulary");
    D.mask_id = static_cast<int>(*mask);
    if (target.vocab % 16 != 0)
      throw std::runtime_error("target vocabulary not a multiple of 16");
    D.target = target;
    D.head_rows = target.vocab;
    if (const char* full_dir = std::getenv("GUFO_DUMP_DFLASH_FULL");
        full_dir != nullptr && *full_dir != '\0') {
      std::filesystem::create_directories(full_dir);
      const std::size_t q8_bytes =
          static_cast<std::size_t>(target.vocab) * (2048 / 32) * 34;
      auto dump_q8 = [&](const char* fname, const void* dev_ptr) {
        const std::string p = std::string(full_dir) + "/" + fname;
        if (std::filesystem::exists(p) || dev_ptr == nullptr) return;
        std::vector<char> h_buf(q8_bytes);
        if (hipMemcpy(h_buf.data(), dev_ptr, q8_bytes,
                      hipMemcpyDeviceToHost) == hipSuccess) {
          if (FILE* fp = std::fopen(p.c_str(), "wb")) {
            (void)std::fwrite(h_buf.data(), 1, h_buf.size(), fp);
            std::fclose(fp);
          }
        }
      };
      dump_q8("target_embd_q8_0.bin", target.token_embd);
      dump_q8("target_output_q8_0.bin", target.output);
    }
    std::size_t total = 0;
    auto upload = [&](const GgufTensorInfo& t) -> const void* {
      void* p = D.Alloc<char>(t.size_bytes);
      std::string e;
      if (!D.upload)
        D.upload =
            ::gufo::hip::WeightUpload::Create(D.reader->GetMappedRegions(), &e);
      if (!D.upload || !D.upload->CopyMapped(t.data, t.size_bytes, p, &e))
        throw std::runtime_error("weight upload: " + e);
      total += t.size_bytes;
      return p;
    };
    auto f32 = [&](std::string_view n, std::uint64_t e) {
      const GgufTensorInfo* t = r.FindTensor(n);
      if (t == nullptr || t->type != GgmlType::kF32 || t->ElementCount() != e)
        throw std::runtime_error("unexpected tensor " + std::string(n));
      return static_cast<const float*>(upload(*t));
    };
    struct PendingQ8Pack {
      const void* raw;
      void* tiled;
      int rows;
      int cols;
    };
    std::vector<PendingQ8Pack> q8_packs;
    std::vector<void*> temp_raw;
    auto mat = [&](std::string_view n, std::uint64_t rows, std::uint64_t cols,
                   bool pack_tiles = true) {
      const GgufTensorInfo* t = r.FindTensor(n);
      if (t == nullptr)
        throw std::runtime_error("missing tensor " + std::string(n));
      if ((t->type != GgmlType::kQ8_0 && t->type != GgmlType::kQ4_K &&
           t->type != GgmlType::kQ6_K) ||
          t->ElementCount() != rows * cols)
        throw std::runtime_error("unexpected tensor " + std::string(n) +
                                 " (expected Q8_0, Q4_K, or Q6_K)");
      if (t->type == GgmlType::kQ8_0 && pack_tiles) {
        void* raw_dev = nullptr;
        Check(hipMalloc(&raw_dev, t->size_bytes), "q8 staging");
        temp_raw.push_back(raw_dev);
        std::string e;
        if (!D.upload)
          D.upload =
              ::gufo::hip::WeightUpload::Create(D.reader->GetMappedRegions(), &e);
        if (!D.upload || !D.upload->CopyMapped(t->data, t->size_bytes, raw_dev, &e))
          throw std::runtime_error("weight upload: " + e);
        void* tiled_dev = D.Alloc<char>(t->size_bytes);
        total += t->size_bytes;
        q8_packs.push_back({raw_dev, tiled_dev, static_cast<int>(rows),
                            static_cast<int>(cols)});
        return Mat{tiled_dev, static_cast<int>(t->type)};
      }
      return Mat{upload(*t), static_cast<int>(t->type)};
    };
    const std::uint64_t V = static_cast<std::uint64_t>(target.vocab);
    D.fc = mat("fc.weight", kE, d2::kFeat);
    D.enc_norm = f32("enc.output_norm.weight", kE);
    D.sel_hidden = mat("selector_hidden.weight", d2::kRank, kE);
    {
      const auto* p = r.FindTensor("selector_predecessor.weight");
      if (p == nullptr || p->ElementCount() != V * d2::kRank)
        throw std::runtime_error("unexpected DFlash2 selector codebooks");
    }
    D.pcb = mat("selector_predecessor.weight", V, d2::kRank, false);
    D.scb = mat("selector_successor.weight", V, d2::kRank, false);
    if (D.is_dmtp) {
      D.hc_mixer_norm = f32("hc_mixer.norm.weight", d2::kDmtpHcDim);
      D.hc_mixer_down = mat("hc_mixer.down.weight", d2::kDmtpHcRank, d2::kDmtpHcDim);
      D.hc_mixer_up = mat("hc_mixer.up.weight", d2::kDmtpHcDim, d2::kDmtpHcRank);
      D.mtp_prefix_norm = f32("mtp_prefix.norm.weight", kE);
      D.mtp_prefix_down = mat("mtp_prefix.down.weight", d2::kRank, kE);
      D.mtp_prefix_proj = mat("mtp_prefix.proj.weight", kE, d2::kRank);
      for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        auto& Y = D.layer[l];
        Y.attn_hc_norm = f32(b + "attn_hc_norm.weight", d2::kDmtpHcDim);
        Y.attn_hc_down = mat(b + "attn_hc_down.weight", d2::kDmtpHcRank, d2::kDmtpHcDim);
        Y.attn_hc_up = mat(b + "attn_hc_up.weight", d2::kDmtpHcDim, d2::kDmtpHcRank);
        Y.attn_hc_inject = f32(b + "attn_hc_inject.weight", 4ull * d2::kDmtpHcDim);
        Y.q_norm = f32(b + "attn_q_norm.weight", d2::kDmtpHead);
        Y.k_norm = f32(b + "attn_k_norm.weight", d2::kDmtpHead);
        Y.wq = mat(b + "attn_q.weight", d2::kDmtpQ, kE);
        Y.wk = mat(b + "attn_k.weight", d2::kDmtpKV, kE);
        Y.wv = mat(b + "attn_v.weight", d2::kDmtpKV, kE);
        Y.wo = mat(b + "attn_output.weight", kE, d2::kDmtpQ);
        Y.wgate = mat(b + "attn_gate.weight", d2::kDmtpQ, kE);
        Y.aconv_base = f32(b + "attn_conv_base", 4ull * kE);
        Y.aconv = mat(b + "attn_conv_proj.weight", d2::kConvCoef, kE);
        Y.ffn_hc_norm = f32(b + "ffn_hc_norm.weight", d2::kDmtpHcDim);
        Y.ffn_hc_down = mat(b + "ffn_hc_down.weight", d2::kDmtpHcRank, d2::kDmtpHcDim);
        Y.ffn_hc_up = mat(b + "ffn_hc_up.weight", d2::kDmtpHcDim, d2::kDmtpHcRank);
        Y.ffn_hc_inject = f32(b + "ffn_hc_inject.weight", 4ull * d2::kDmtpHcDim);
        Y.wg = mat(b + "ffn_gate.weight", d2::kDmtpFf, kE);
        Y.wu = mat(b + "ffn_up.weight", d2::kDmtpFf, kE);
        Y.wd = mat(b + "ffn_down.weight", kE, d2::kDmtpFf);
        Y.fconv_base = f32(b + "ffn_conv_base", 4ull * kE);
        Y.fconv = mat(b + "ffn_conv_proj.weight", d2::kConvCoef, kE);
      }
    } else {
      D.out_norm = f32("output_norm.weight", kE);
      for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        auto& Y = D.layer[l];
        Y.attn_norm = f32(b + "attn_norm.weight", kE);
        Y.ffn_norm = f32(b + "ffn_norm.weight", kE);
        Y.q_norm = f32(b + "attn_q_norm.weight", d2::kHead);
        Y.k_norm = f32(b + "attn_k_norm.weight", d2::kHead);
        Y.wq = mat(b + "attn_q.weight", d2::kQ, kE);
        Y.wk = mat(b + "attn_k.weight", d2::kKV, kE);
        Y.wv = mat(b + "attn_v.weight", d2::kKV, kE);
        Y.wo = mat(b + "attn_output.weight", kE, d2::kQ);
        Y.wg = mat(b + "ffn_gate.weight", d2::kFf, kE);
        Y.wu = mat(b + "ffn_up.weight", d2::kFf, kE);
        Y.wd = mat(b + "ffn_down.weight", kE, d2::kFf);
        Y.aconv_base = f32(b + "attn_conv_base", 4ull * kE);
        Y.fconv_base = f32(b + "ffn_conv_base", 4ull * kE);
        Y.aconv = mat(b + "attn_conv_proj.weight", d2::kConvCoef, kE);
        Y.fconv = mat(b + "ffn_conv_proj.weight", d2::kConvCoef, kE);
      }
    }
    if (D.upload) {
      std::string e;
      const bool ok = D.upload->Finish(&e);
      D.upload.reset();
      if (!ok) {
        for (void* p : temp_raw)
          (void)hipFree(p);
        throw std::runtime_error("weight upload: " + e);
      }
    }
    if (!q8_packs.empty()) {
      for (const auto& pk : q8_packs)
        d2::PackQ8Tiles(nullptr, pk.raw, pk.rows, pk.cols, pk.tiled);
      Check(hipDeviceSynchronize(), "q8 pack sync");
      for (void* p : temp_raw)
        (void)hipFree(p);
      temp_raw.clear();
    }
    constexpr std::size_t R = static_cast<std::size_t>(S) * B;
    D.x = D.Alloc<float>(R * kE);
    D.h = D.Alloc<float>(R * kE);
    D.y = D.Alloc<float>(R * kE);
    D.h16 = D.Alloc<_Float16>(R * kE);
    D.hc16 = D.Alloc<_Float16>(R * kE);
    const std::size_t q_dim = D.is_dmtp ? d2::kDmtpQ : d2::kQ;
    const std::size_t kv_dim = D.is_dmtp ? d2::kDmtpKV : d2::kKV;
    const std::size_t ff_dim = D.is_dmtp ? d2::kDmtpFf : d2::kFf;
    D.a16 = D.Alloc<_Float16>(R * ff_dim);
    D.q = D.Alloc<float>(R * q_dim);
    D.o16 = D.Alloc<_Float16>(R * q_dim);
    D.succ_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.pred_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.panc_f = D.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
    D.k = D.Alloc<float>(R * kv_dim);
    D.v = D.Alloc<float>(R * kv_dim);
    D.g = D.Alloc<float>(R * ff_dim);
    D.u = D.Alloc<float>(R * ff_dim);
    D.coef = D.Alloc<float>(R * d2::kConvCoef);
    D.hid = D.Alloc<float>(R * d2::kRank);
    D.logits = D.Alloc<float>(R * static_cast<std::size_t>(D.head_rows));
    D.head2 =
        D.Alloc<char>(static_cast<std::size_t>(D.head_rows) * (kE / 256) * 84);
    d2::Q8ToQ2K(nullptr, target.output, D.head_rows, kE, D.head2);
    D.cand_v = D.Alloc<float>(R * d2::kShortlist);
    D.cand_x = D.Alloc<float>(R * d2::kShortlist);
    D.cand_i = D.Alloc<int>(R * d2::kShortlist);
    D.tab_x = D.Alloc<float>(R * d2::kTableRows);
    D.wsa = D.Alloc<float>(static_cast<std::size_t>(S) *
                           (D.is_dmtp ? kDmtpAttnWs : kAttnWs));
    D.tk_ws =
        D.Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D.head_rows));
    D.tk_vals = D.Alloc<float>(R * d2::kTopK);
    D.tk_ids = D.Alloc<int>(R * d2::kTopK);
    D.mask = D.Alloc<float>(kE);
    D.d_anchor = D.Alloc<int>(S);
    D.d_pos = D.Alloc<int>(S);
    D.d_tok = D.Alloc<int>(R);
    D.d_conf = D.Alloc<float>(R);
    D.d_mass = D.Alloc<unsigned>(R * d2::kTopK);
    if (D.is_dmtp) {
      D.H = D.Alloc<float>(R * d2::kDmtpHcDim);
      D.H_n = D.Alloc<float>(R * d2::kDmtpHcDim);
      D.hc_low = D.Alloc<float>(R * d2::kDmtpHcRank);
      D.hc_up = D.Alloc<float>(R * d2::kDmtpHcDim);
      D.gate = D.Alloc<float>(R * d2::kDmtpQ);
      D.mask6 = D.Alloc<float>(6ull * kE);
      D.mtp_low = D.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
      D.mtp_delta = D.Alloc<float>(static_cast<std::size_t>(S) * kE);
    }
    // GEMV activation scratch: 64 rows of up to kFeat inputs
    const std::size_t qrows = 64;
    D.qa = D.Alloc<char>(qrows * d2::kFeat);
    D.qs = D.Alloc<float>(qrows * (d2::kFeat / 32));
    D.xs = D.Alloc<float>(qrows * (d2::kFeat / 32));
    D.xs16 = D.Alloc<float>(qrows * (d2::kFeat / 16));
    D.c16 = D.Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * kE);
    D.c = D.Alloc<float>(static_cast<std::size_t>(kInjectRows) * kE);
    D.kraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            kv_dim);
    D.vraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            kv_dim);
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in),
                        (4 * S + S * 8) * sizeof(int)),
          "pinned");
    Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&D.d_in_pinned),
                                  D.h_in, 0),
          "pinned in dev");
    D.h_out_bytes = R * (4 * sizeof(int) + d2::kTopK * 2 * sizeof(int));
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out), D.h_out_bytes),
          "pinned");
    Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&D.d_out_pinned),
                                  D.h_out, 0),
          "pinned out dev");
    // The mask row(s): target embeddings of mask token(s).
    Check(hipMemcpy(D.d_anchor, &D.mask_id, sizeof(int), hipMemcpyHostToDevice),
          "mask");
    d2::EmbedRow(nullptr, target.token_embd, D.d_anchor, D.mask);
    if (D.is_dmtp) {
      // DMTP consecutive mask slots 2..7 use mask_id + 1 .. mask_id + 6 (or mask_id if non-consecutive).
      for (int j = 0; j < 6; ++j) {
        const int mid = D.consecutive_mask ? (D.mask_id + 1 + j) : D.mask_id;
        if (mid >= target.vocab)
          throw std::runtime_error("DMTP consecutive mask id outside vocabulary");
        Check(hipMemcpy(D.d_anchor, &mid, sizeof(int), hipMemcpyHostToDevice),
              "dmtp mask");
        d2::EmbedRow(nullptr, target.token_embd, D.d_anchor,
                     D.mask6 + static_cast<std::size_t>(j) * kE);
      }
    }
    Check(hipDeviceSynchronize(), "mask");
    for (const auto& region : D.reader->GetMappedRegions())
      ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    std::unique_ptr<Dflash2> out(new Dflash2(std::move(ip)));
    out->weight_bytes_ = total;
    return out;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return nullptr;
  }
}

bool Dflash2::IsDmtp() const noexcept {
  return impl_->is_dmtp;
}

bool Dflash2::PostNextHcMix() const noexcept {
  return impl_->post_next_hc_mix;
}

std::array<std::uint32_t, 5> Dflash2::CaptureLayers(
    std::uint32_t num_layers) const noexcept {
  if (impl_->is_dmtp && impl_->post_next_hc_mix) {
    return {1u, 11u, 21u, 31u, num_layers};
  }
  return TargetLayers(num_layers);
}

std::size_t Dflash2::StateBytes() noexcept {
  return static_cast<std::size_t>(kLayers) * 2 * kRingRows * d2::kKV *
             sizeof(_Float16) +
         (kRingRows + kWindow) * kWindowRowBytes +
         kTableRows * sizeof(std::int32_t);
}

std::size_t Dflash2::SessionStateBytes() const noexcept {
  if (!impl_->is_dmtp)
    return StateBytes();
  const std::size_t kv_rows = 4 * kRingRows + kDmtpFullRing;
  return 2 * kv_rows * d2::kDmtpKV * sizeof(_Float16) +
         (kRingRows + kWindow) * kWindowRowBytes +
         kTableRows * sizeof(std::int32_t);
}

bool Dflash2::HasSubset() const noexcept {
  return impl_->target.prefix > 0;
}

void Dflash2::SetTable(hipStream_t s, State& st, std::size_t at,
                       std::span<const std::int32_t> ids) {
  if (at + ids.size() > kTableRows)
    throw std::runtime_error("flash-next dflash2: table overflow");
  if (!ids.empty()) {
    std::copy(ids.begin(), ids.end(), st.host_table + at);
    Check(hipMemcpyAsync(st.table + at, st.host_table + at, ids.size() * 4,
                         hipMemcpyHostToDevice, s),
          "table");
  }
  st.table_count = at + ids.size();
}

bool Dflash2::NewState(State* st, std::string* error) const {
  void* p = nullptr;
  const std::size_t bytes = SessionStateBytes();
  if (hipMalloc(&p, bytes) != hipSuccess) {
    if (error)
      *error = "DFlash2 session state allocation failed";
    return false;
  }
  auto* cur = static_cast<_Float16*>(p);
  const std::size_t kv_dim = impl_->is_dmtp ? d2::kDmtpKV : d2::kKV;
  st->kv_dim = kv_dim;
  for (int l = 0; l < kLayers; ++l) {
    const std::size_t cap =
        (impl_->is_dmtp && l == 4) ? kDmtpFullRing : kRingRows;
    st->ring_cap[l] = cap;
    st->k[l] = cur;
    cur += cap * kv_dim;
    st->v[l] = cur;
    cur += cap * kv_dim;
  }
  st->ctx = cur;
  st->restore = st->ctx + kRingRows * kE;
  st->table = reinterpret_cast<std::int32_t*>(st->restore + kWindow * kE);
  if (hipHostMalloc(reinterpret_cast<void**>(&st->host_table),
                    kTableRows * sizeof(std::int32_t)) != hipSuccess) {
    (void)hipFree(p);
    if (error)
      *error = "DFlash2 session table allocation failed";
    return false;
  }
  st->table_count = 0;
  st->memory = p;
  st->first = st->valid = st->pending = st->pending_end = 0;
  return true;
}

void Dflash2::FreeState(State& st) noexcept {
  if (st.memory)
    (void)hipFree(st.memory);
  if (st.host_table)
    (void)hipHostFree(st.host_table);
  st = {};
}

void Dflash2::Truncate(State& st, std::size_t pos) noexcept {
  if (pos >= st.valid)
    return;
  st.valid = pos;
  st.first = std::min(st.first, pos);
}

Dflash2::Window Dflash2::LiveWindow(const State& st) noexcept {
  Window w;
  const std::size_t lo =
      std::max(st.first, st.valid > kWindow ? st.valid - kWindow : 0);
  const std::size_t rows = st.valid - lo;
  w.header.rows = static_cast<std::uint32_t>(rows);
  w.header.end = st.valid;
  const std::size_t r0 = lo % kRingRows;
  const std::size_t head = std::min(rows, kRingRows - r0);
  w.data[0] = st.ctx + r0 * kE;
  w.bytes[0] = head * kWindowRowBytes;
  w.data[1] = st.ctx;
  w.bytes[1] = (rows - head) * kWindowRowBytes;
  return w;
}

void Dflash2::StoreContext(hipStream_t s, State& st, const _Float16* c16,
                           std::size_t pos0, int n, bool quantized) {
  Impl& D = *impl_;
  const int kv_dim = D.is_dmtp ? d2::kDmtpKV : d2::kKV;
  Mat w[2 * kLayers];
  int mm[2 * kLayers];
  float* y[2 * kLayers];
  const std::size_t kv = static_cast<std::size_t>(kInjectRows) * kv_dim;
  for (int l = 0; l < kLayers; ++l) {
    w[2 * l] = D.layer[l].wk;
    w[2 * l + 1] = D.layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = kv_dim;
    y[2 * l] = D.kraw + l * kv;
    y[2 * l + 1] = D.vraw + l * kv;
  }
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    const _Float16* c = c16 + static_cast<std::size_t>(done) * kE;
    const int p = static_cast<int>(pos0 + static_cast<std::size_t>(done));
    // every layer's K and V of the same rows, quantized once
    D.Gemv(s, 2 * kLayers, w, mm, kE, c, y, m, quantized && n <= kInjectRows);
    d2::KvStore5Args ka{};
    for (int l = 0; l < kLayers; ++l) {
      ka.k[l] = D.kraw + l * kv;
      ka.v[l] = D.vraw + l * kv;
      ka.knorm[l] = D.layer[l].k_norm;
      ka.kc[l] = st.k[l];
      ka.vc[l] = st.v[l];
      ka.cap[l] = static_cast<int>(st.ring_cap[l] ? st.ring_cap[l] : kRingRows);
    }
    ka.ld = kv_dim;
    ka.pos0 = p;
    ka.n = m;
    ka.theta = D.theta;
    ka.eps = D.eps;
    if (D.is_dmtp)
      d2::DmtpKvStore5_256(s, ka);
    else
      d2::KvStore5(s, ka);
    d2::StoreRing(s, c, st.ctx, static_cast<int>(kRingRows), p, m);
  }
}

void Dflash2::Inject(hipStream_t s, State& st, const _Float16* feats,
                     std::size_t pos0, int n) {
  Impl& D = *impl_;
  if (n <= 0)
    return;
  // a gap (or a rewrite reaching back past the ring's slack): the context
  // before pos0 is missing
  if (pos0 > st.valid || pos0 < st.first ||
      st.valid - pos0 > kRingRows - kWindow)
    st.first = pos0;
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, kE, d2::kFeat,
           feats + static_cast<std::size_t>(done) * d2::kFeat, D.c, m);
    // the encoded rows, and their int8 copy for the K/V projections
    d2::RmsNorm(s, D.c, D.enc_norm, nullptr, D.c16, m, D.eps, D.Kq());
    StoreContext(s, st, D.c16, pos0 + static_cast<std::size_t>(done), m, true);
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
}

void Dflash2::Encode(hipStream_t s, const _Float16* feats, int n,
                     _Float16* out) {
  Impl& D = *impl_;
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, kE, d2::kFeat,
           feats + static_cast<std::size_t>(done) * d2::kFeat, D.c, m);
    d2::RmsNorm(s, D.c, D.enc_norm, nullptr,
                out + static_cast<std::size_t>(done) * kE, m, D.eps);
  }
}

void Dflash2::Rebuild(hipStream_t s, State& st) {
  if (st.pending == 0)
    return;
  const std::size_t n = std::min(st.pending, kWindow);
  const std::size_t pos0 = st.pending_end - n;
  st.pending = 0;
  StoreContext(s, st, st.restore, pos0, static_cast<int>(n), false);
  st.first = pos0;
  st.valid = st.pending_end;
}

void Dflash2::Propose(hipStream_t s, std::span<Request> req) {
  Impl& D = *impl_;
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kMaxSessions)
    throw std::runtime_error("flash-next dflash2: bad proposal batch");
  int nmax = 0;
  float* const h_in_u = reinterpret_cast<float*>(D.h_in + 4 * S);
  const float* const d_in_u = reinterpret_cast<const float*>(D.d_in_pinned + 4 * S);
  const int* const d_in_anchor = D.d_in_pinned;
  const int* const d_in_pos = D.d_in_pinned + S;
  const int* const d_in_tcnt = D.d_in_pinned + 2 * S;
  const int* const d_in_t1 = D.d_in_pinned + 3 * S;
  int tcnt_bucket[S] = {};
  const int max_req_n = D.is_dmtp ? d2::kDmtpTail : kMaxDraft;
  for (int g = 0; g < ns; ++g) {
    req[g].n = std::clamp(req[g].n, 0, max_req_n);
    nmax = std::max(nmax, req[g].n);
    D.h_in[g] = req[g].anchor;
    D.h_in[S + g] = static_cast<int>(req[g].pos);
    const int tc = static_cast<int>(req[g].st->table_count);
    D.h_in[2 * S + g] = tc;
    D.h_in[3 * S + g] = req[g].t1;
    tcnt_bucket[g] = tc > 0 ? std::min(d2::kTableRows, ((tc + 127) / 128) * 128) : 0;
    if (req[g].sampled) {
      std::memcpy(h_in_u + g * 8, req[g].u.data(), 7 * sizeof(float));
    }
  }
  if (nmax == 0)
    return;
  std::atomic_thread_fence(std::memory_order_release);

  const auto row = [](int g) { return static_cast<std::size_t>(g) * B; };
  const int rows = B * ns;
  int off[S] = {};
  int hrows = 0;
  for (int g = 0; g < ns; ++g) {
    off[g] = hrows;
    hrows += req[g].n;
  }
  bool subset = D.target.prefix > 0;
  bool any_candidates = false;
  bool any_ubtree = false;
  for (int g = 0; g < ns; ++g) {
    subset = subset && (req[g].n == 0 || req[g].subset);
    any_candidates = any_candidates ||
                     ((req[g].sampled || req[g].constrained) && req[g].n > 0);
    any_ubtree = any_ubtree ||
                 (req[g].enable_ubtree && !req[g].constrained && req[g].n > 0);
  }

  const std::size_t hr = static_cast<std::size_t>(hrows);
  int* out_tok = reinterpret_cast<int*>(D.h_out);
  float* out_conf = reinterpret_cast<float*>(out_tok + hr);
  int* out_ids = reinterpret_cast<int*>(out_conf + hr);
  unsigned* out_mass = reinterpret_cast<unsigned*>(out_ids + hr * d2::kTopK);
  int* out_meta = reinterpret_cast<int*>(out_mass + hr * d2::kTopK);
  float* out_top = reinterpret_cast<float*>(out_meta + hr);

  int* dev_out_tok = reinterpret_cast<int*>(D.d_out_pinned);
  float* dev_out_conf = reinterpret_cast<float*>(dev_out_tok + hr);
  int* dev_out_ids = reinterpret_cast<int*>(dev_out_conf + hr);
  unsigned* dev_out_mass = reinterpret_cast<unsigned*>(dev_out_ids + hr * d2::kTopK);
  int* dev_out_meta = reinterpret_cast<int*>(dev_out_mass + hr * d2::kTopK);
  float* dev_out_top = reinterpret_cast<float*>(dev_out_meta + hr);

  int nsplits_arr[S] = {};
  int nsplits_full_arr[S] = {};
  Impl::ProposeGraphKey gkey{};
  gkey.stream = s;
  gkey.ns = ns;
  gkey.subset = subset ? 1 : 0;
  gkey.any_candidates = (any_candidates ? 1 : 0) | (any_ubtree ? 2 : 0);
  for (int g = 0; g < ns; ++g) {
    const State& st = *req[g].st;
    const int first_i = static_cast<int>(st.first);
    const int window_i = D.is_dmtp ? static_cast<int>(kWindow)
                                   : static_cast<int>(kWindow) - 1;
    const int pos_i = static_cast<int>(req[g].pos);
    const int lo = std::max(first_i, std::max(0, pos_i - window_i));
    nsplits_arr[g] = d2::AttnSplits(std::max(0, pos_i - lo) + B);
    if (D.is_dmtp) {
      const int lo_full = std::max(
          first_i, std::max(0, pos_i - static_cast<int>(kDmtpFullWindow)));
      nsplits_full_arr[g] = d2::AttnSplits(std::max(0, pos_i - lo_full) + B);
    }
    const float temp_f = req[g].sampled ? std::max(req[g].temperature, 1e-3f) : 0.f;
    auto& sk = gkey.seq[g];
    sk.kc0 = st.k[0];
    sk.table = st.table;
    sk.t1_hidden = req[g].t1_hidden;
    sk.n = req[g].n;
    sk.first = first_i;
    sk.nsplits = nsplits_arr[g];
    sk.nsplits_full = nsplits_full_arr[g];
    sk.table_count = tcnt_bucket[g];
    std::memcpy(&sk.temp_bits, &temp_f, 4);
    std::memcpy(&sk.topp_bits, &req[g].top_p, 4);
    std::memcpy(&sk.minp_bits, &req[g].min_p, 4);
  }

  auto emit_propose_ops = [&](hipStream_t st_run) {
    if (D.is_dmtp) {
      bool has_t1_hid = true;
      d2::DmtpPtrBatch pb{};
      pb.count = ns;
      for (int g = 0; g < ns; ++g) {
        pb.ptr[g] = req[g].t1_hidden;
        if (pb.ptr[g] == nullptr)
          has_t1_hid = false;
      }
      if (has_t1_hid) {
        d2::DmtpPrefixRmsNorm(st_run, pb, D.mtp_prefix_norm, D.mtp_prefix_eps,
                              D.Kq());
        D.Gemv(st_run, D.mtp_prefix_down, d2::kRank, kE, nullptr, D.mtp_low, ns,
               true);
        d2::QuantF32(st_run, D.mtp_low, ns, d2::kRank, D.Kq());
        D.Gemv(st_run, D.mtp_prefix_proj, kE, d2::kRank, nullptr, D.mtp_delta,
               ns, true);
      }
      d2::DmtpEmbedBroadcast(st_run, D.target.token_embd, d_in_anchor, d_in_t1,
                             D.mask6, has_t1_hid ? D.mtp_delta : nullptr, D.H,
                             ns);
      for (int l = 0; l < kLayers; ++l) {
        const auto& Y = D.layer[l];
        // Attention HC mix
        d2::DmtpHcNorm(st_run, D.H, Y.attn_hc_norm, D.H_n, rows, D.eps, D.Kq());
        D.Gemv(st_run, Y.attn_hc_down, d2::kDmtpHcRank, d2::kDmtpHcDim, nullptr,
               D.hc_low, rows, true);
        d2::DmtpHcSiluDiv4(st_run, D.hc_low, rows, D.Kq());
        D.Gemv(st_run, Y.attn_hc_up, d2::kDmtpHcDim, d2::kDmtpHcRank, nullptr,
               D.hc_up, rows, true);
        d2::DmtpHcMixGate(st_run, D.hc_up, D.H_n, D.h, nullptr, rows, D.Kq());
        // Attention conv prepare
        D.Gemv(st_run, Y.aconv, d2::kConvCoef, kE, nullptr, D.coef, rows, true);
        d2::DynConv(st_run, D.h, D.coef, Y.aconv_base, 0, nullptr, nullptr,
                    rows, D.Kq());
        // Q, K, V, output_gate (shared quantized input)
        {
          const Mat w[4] = {Y.wq, Y.wk, Y.wv, Y.wgate};
          const int m[4] = {d2::kDmtpQ, d2::kDmtpKV, d2::kDmtpKV, d2::kDmtpQ};
          float* y[4] = {D.q, D.k, D.v, D.gate};
          D.Gemv(st_run, 4, w, m, kE, nullptr, y, rows, true);
        }
        d2::DmtpQkNormRope256(st_run, D.q, D.k, Y.q_norm, Y.k_norm, d_in_pos,
                              D.theta, D.eps, ns);
        d2::DmtpAttnBatch ab{};
        ab.count = ns;
        ab.causal = D.is_causal;
        for (int g = 0; g < ns; ++g) {
          const State& st = *req[g].st;
          d2::DmtpAttnArgs& aa = ab.a[g];
          aa.q = D.q + row(g) * d2::kDmtpQ;
          aa.k = D.k + row(g) * d2::kDmtpKV;
          aa.v = D.v + row(g) * d2::kDmtpKV;
          aa.gate = D.gate + row(g) * d2::kDmtpQ;
          aa.kc = st.k[l];
          aa.vc = st.v[l];
          aa.cap = static_cast<int>(st.ring_cap[l]);
          aa.pos = d_in_pos + g;
          aa.window = (l == 4) ? static_cast<int>(kDmtpFullWindow)
                               : static_cast<int>(kWindow);
          aa.first = static_cast<int>(st.first);
          aa.ws = D.wsa + static_cast<std::size_t>(g) * kDmtpAttnWs;
          aa.out16 = nullptr;
          aa.kq = D.Kq();
          aa.nsplits = (l == 4) ? nsplits_full_arr[g] : nsplits_arr[g];
          aa.row0 = static_cast<int>(row(g));
        }
        d2::DmtpAttn256(st_run, ab);
        D.Gemv(st_run, Y.wo, kE, d2::kDmtpQ, nullptr, D.y, rows, true);
        d2::DmtpHcInjectCombine(st_run, D.y, D.coef, Y.aconv_base, D.H_n,
                                Y.attn_hc_inject, D.H, rows, 0.f);
        // MLP HC mix
        d2::DmtpHcNorm(st_run, D.H, Y.ffn_hc_norm, D.H_n, rows, D.eps, D.Kq());
        D.Gemv(st_run, Y.ffn_hc_down, d2::kDmtpHcRank, d2::kDmtpHcDim, nullptr,
               D.hc_low, rows, true);
        d2::DmtpHcSiluDiv4(st_run, D.hc_low, rows, D.Kq());
        D.Gemv(st_run, Y.ffn_hc_up, d2::kDmtpHcDim, d2::kDmtpHcRank, nullptr,
               D.hc_up, rows, true);
        d2::DmtpHcMixGate(st_run, D.hc_up, D.H_n, D.h, nullptr, rows, D.Kq());
        // MLP conv prepare + SwiGLU(512) + down
        D.Gemv(st_run, Y.fconv, d2::kConvCoef, kE, nullptr, D.coef, rows, true);
        d2::DynConv(st_run, D.h, D.coef, Y.fconv_base, 0, nullptr, nullptr,
                    rows, D.Kq());
        {
          const Mat w[2] = {Y.wg, Y.wu};
          const int m[2] = {d2::kDmtpFf, d2::kDmtpFf};
          float* y[2] = {D.g, D.u};
          D.Gemv(st_run, 2, w, m, kE, nullptr, y, rows, true);
        }
        d2::DmtpSwiglu512(st_run, D.g, D.u, nullptr, rows, D.Kq());
        D.Gemv(st_run, Y.wd, kE, d2::kDmtpFf, nullptr, D.y, rows, true);
        d2::DmtpHcInjectCombine(st_run, D.y, D.coef, Y.fconv_base, D.H_n,
                                Y.ffn_hc_inject, D.H, rows, D.clip_mlp);
      }
      // Final hc_mixer -> D.h16 [rows, 2048]
      d2::DmtpHcNorm(st_run, D.H, D.hc_mixer_norm, D.H_n, rows, D.eps, D.Kq());
      D.Gemv(st_run, D.hc_mixer_down, d2::kDmtpHcRank, d2::kDmtpHcDim, nullptr,
             D.hc_low, rows, true);
      d2::DmtpHcSiluDiv4(st_run, D.hc_low, rows, D.Kq());
      D.Gemv(st_run, D.hc_mixer_up, d2::kDmtpHcDim, d2::kDmtpHcRank, nullptr,
             D.hc_up, rows, true);
      d2::DmtpHcMixGate(st_run, D.hc_up, D.H_n, nullptr, D.h16, rows, {});
    } else {
      d2::Embed(st_run, D.target.token_embd, d_in_anchor, D.mask,
                D.layer[0].attn_norm, D.x, D.h, nullptr, ns, D.eps, D.Kq());
      for (int l = 0; l < kLayers; ++l) {
        const auto& Y = D.layer[l];
        D.Gemv(st_run, Y.aconv, d2::kConvCoef, kE, D.h16, D.coef, rows, true);
        d2::DynConv(st_run, D.h, D.coef, Y.aconv_base, 0, nullptr, nullptr, rows,
                    D.Kq());
        {
          const Mat w[3] = {Y.wq, Y.wk, Y.wv};
          const int m[3] = {d2::kQ, d2::kKV, d2::kKV};
          float* y[3] = {D.q, D.k, D.v};
          D.Gemv(st_run, 3, w, m, kE, D.a16, y, rows, true);
        }
        d2::QkNormRope(st_run, D.q, D.k, Y.q_norm, Y.k_norm, d_in_pos, D.theta,
                       D.eps, ns);
        d2::AttnBatch ab{};
        ab.count = ns;
        ab.causal = D.is_causal;
        for (int g = 0; g < ns; ++g) {
          const State& st = *req[g].st;
          d2::AttnArgs& aa = ab.a[g];
          aa.q = D.q + row(g) * d2::kQ;
          aa.k = D.k + row(g) * d2::kKV;
          aa.v = D.v + row(g) * d2::kKV;
          aa.kc = st.k[l];
          aa.vc = st.v[l];
          aa.cap = static_cast<int>(kRingRows);
          aa.pos = d_in_pos + g;
          aa.window = static_cast<int>(kWindow) - 1;
          aa.first = static_cast<int>(st.first);
          aa.ws = D.wsa + static_cast<std::size_t>(g) * kAttnWs;
          aa.out16 = nullptr;
          aa.kq = D.Kq();
          aa.nsplits = nsplits_arr[g];
          aa.row0 = static_cast<int>(row(g));
        }
        d2::Attn(st_run, ab);
        D.Gemv(st_run, Y.wo, kE, d2::kQ, D.o16, D.y, rows, true);
        d2::ConvAddNorm(st_run, D.y, D.coef, Y.aconv_base, D.x, Y.ffn_norm, D.h,
                        nullptr, rows, D.eps, D.Kq());
        D.Gemv(st_run, Y.fconv, d2::kConvCoef, kE, D.h16, D.coef, rows, true);
        d2::DynConv(st_run, D.h, D.coef, Y.fconv_base, 0, nullptr, nullptr, rows,
                    D.Kq());
        {
          const Mat w[2] = {Y.wg, Y.wu};
          const int m[2] = {d2::kFf, d2::kFf};
          float* y[2] = {D.g, D.u};
          D.Gemv(st_run, 2, w, m, kE, D.a16, y, rows, true);
        }
        d2::Swiglu(st_run, D.g, D.u, nullptr, rows * d2::kFf, D.Kq());
        D.Gemv(st_run, Y.wd, kE, d2::kFf, D.a16, D.y, rows, true);
        const bool last = l + 1 == kLayers;
        d2::ConvAddNorm(st_run, D.y, D.coef, Y.fconv_base, D.x,
                        last ? D.out_norm : D.layer[l + 1].attn_norm, D.h,
                        last ? D.h16 : nullptr, rows, D.eps,
                        last ? d2::KqOut{} : D.Kq());
      }
    }
    const _Float16* hh = D.h16 + kE;
    if (ns > 1) {
      for (int g = 0; g < ns; ++g)
        if (req[g].n > 0)
          Check(hipMemcpyAsync(D.hc16 + static_cast<std::size_t>(off[g]) * kE,
                               D.h16 + (row(g) + 1) * kE,
                               static_cast<std::size_t>(req[g].n) * kE * 2,
                               hipMemcpyDeviceToDevice, st_run),
                "head rows");
      hh = D.hc16;
    }
    {
      const void* w = D.head2;
      float* y = D.logits;
      const int m = subset ? D.target.prefix : D.head_rows;
      const int n = subset ? D.target.prefix : D.target.vocab;
      d2::GemvK(st_run, 10, 1, &w, &m, kE, hh, &y, hrows, D.qa, D.qs, D.xs,
                D.xs16);
      d2::TopK(st_run, D.logits, m, n, hrows, D.tk_ws, D.cand_v, D.cand_i,
               d2::kShortlist);
      d2::Rescore(st_run, D.target.output, hh, D.cand_i, hrows, D.cand_x);
      if (subset) {
        d2::TableBatch tb{};
        for (int g = 0; g < ns; ++g)
          if (req[g].n > 0)
            tb.seq[tb.count++] = {
                .ids = req[g].st->table,
                .count = tcnt_bucket[g],
                .row0 = off[g],
                .rows = req[g].n,
                .count_ptr = d_in_tcnt + g};
        d2::RescoreTable(st_run, D.target.output, hh, tb, D.tab_x);
        d2::Top16OfListTable(st_run, D.cand_x, D.cand_i, D.tab_x, tb, hrows,
                             D.tk_vals, D.tk_ids);
      } else {
        d2::Top16OfList(st_run, D.cand_x, D.cand_i, hrows, D.tk_vals, D.tk_ids);
      }
    }
    D.Gemv(st_run, D.sel_hidden, d2::kRank, kE, hh, D.hid, hrows, true);
    d2::DequantRows256(st_run, D.scb.type, D.scb.w, D.tk_ids, hrows * d2::kTopK,
                       D.succ_f);
    d2::DequantRows256(st_run, D.pcb.type, D.pcb.w, D.tk_ids, hrows * d2::kTopK,
                       D.pred_f);
    d2::DequantRows256(st_run, D.pcb.type, D.pcb.w,
                       D.is_dmtp ? d_in_t1 : d_in_anchor, ns, D.panc_f);
    d2::SelectBatch sb{};
    sb.count = 0;
    for (int g = 0; g < ns; ++g) {
      if (req[g].n == 0)
        continue;
      d2::SelectSeq& q = sb.seq[sb.count++];
      const std::size_t o = static_cast<std::size_t>(off[g]);
      q.vals = D.tk_vals + o * d2::kTopK;
      q.ids = D.tk_ids + o * d2::kTopK;
      q.hid = D.hid + o * d2::kRank;
      q.sf = D.succ_f + o * d2::kTopK * d2::kRank;
      q.pf = D.pred_f + o * d2::kTopK * d2::kRank;
      q.pa = D.panc_f + static_cast<std::size_t>(g) * d2::kRank;
      q.tokens = dev_out_tok + o;
      q.conf = dev_out_conf + o;
      q.mass = dev_out_mass + o * d2::kTopK;
      static const int env_max_br = [] {
        const char* e = std::getenv("GUFO_QWEN4_UBTREE_MAX_BR");
        return (e && *e) ? std::atoi(e) : 0;
      }();
      static const int env_max_br_depth = [] {
        const char* e = std::getenv("GUFO_QWEN4_UBTREE_MAX_BR_DEPTH");
        return (e && *e) ? std::atoi(e) : 4;
      }();
      static const float env_br_scale = [] {
        const char* e = std::getenv("GUFO_QWEN4_UBTREE_BR_SCALE");
        return (e && *e) ? static_cast<float>(std::atof(e)) : 1.0f;
      }();
      const bool use_ubtree = req[g].enable_ubtree && !req[g].constrained;
      q.out_ids = (any_candidates || (use_ubtree && req[g].sampled))
                      ? (dev_out_ids + o * d2::kTopK)
                      : nullptr;
      q.tree_meta = use_ubtree ? (dev_out_meta + o) : nullptr;
      q.top_out = use_ubtree ? (dev_out_top + o) : nullptr;
      q.ubtree_max_br = env_max_br > 0 ? env_max_br : 2;
      q.ubtree_max_br_depth = env_max_br_depth;
      q.ubtree_br_scale = env_br_scale;
      q.u_ptr = d_in_u + g * 8;
      q.n = req[g].n;
      q.temperature = req[g].sampled ? std::max(req[g].temperature, 1e-3f) : 0.f;
      q.top_p = req[g].top_p;
      q.min_p = req[g].min_p;
    }
    d2::Select(st_run, D.softcap, sb);
  };

  static const bool allow_d2_graph =
      std::getenv("GUFO_ENABLE_D2_GRAPH") != nullptr;
  static const bool d2_prof = [] {
    const char* e = std::getenv("GUFO_PHASE_PROFILE");
    return e != nullptr && std::string_view(e) != "0";
  }();
  const auto d2_t0 = d2_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  bool d2_cache_hit = false;
  bool launched = false;
  if (allow_d2_graph) {
    hipGraphExec_t exec = nullptr;
    for (auto& sl : D.graph_cache_) {
      if (sl.exec != nullptr && sl.key == gkey) {
        sl.last_used = ++D.graph_clock_;
        exec = sl.exec;
        d2_cache_hit = true;
        break;
      }
    }
    if (exec == nullptr) {
      if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) ==
          hipSuccess) {
        hipGraph_t cap_graph = nullptr;
        try {
          emit_propose_ops(s);
        } catch (...) {
          (void)hipStreamEndCapture(s, &cap_graph);
          if (cap_graph) (void)hipGraphDestroy(cap_graph);
          throw;
        }
        if (hipStreamEndCapture(s, &cap_graph) == hipSuccess &&
            cap_graph != nullptr) {
          hipGraphExec_t new_exec = nullptr;
          const hipError_t inst_err =
              hipGraphInstantiate(&new_exec, cap_graph, nullptr, nullptr, 0);
          // ROCm 10.1/10.2 bug workaround (gufo PR #1935 / ROCm/rocm-systems#15758).
          (void)hipStreamQuery(nullptr);
          if (inst_err == hipSuccess && new_exec != nullptr) {
            std::size_t victim = 0;
            for (std::size_t i = 0; i < Impl::kProposeGraphCap; ++i) {
              if (D.graph_cache_[i].exec == nullptr) {
                victim = i;
                break;
              }
              if (D.graph_cache_[i].last_used <
                  D.graph_cache_[victim].last_used) {
                victim = i;
              }
            }
            if (D.graph_cache_[victim].exec != nullptr) {
              (void)hipGraphExecDestroy(D.graph_cache_[victim].exec);
            }
            D.graph_cache_[victim] = {
                .key = gkey,
                .exec = new_exec,
                .last_used = ++D.graph_clock_};
            exec = new_exec;
          }
          (void)hipGraphDestroy(cap_graph);
        }
      }
    }
    if (exec != nullptr && hipGraphLaunch(exec, s) == hipSuccess) {
      launched = true;
    }
  }
  if (!launched) {
    emit_propose_ops(s);
  }
  Check(hipStreamSynchronize(s), "propose sync");
  std::atomic_thread_fence(std::memory_order_acquire); // K7_ZERO_COPY_PROPOSE
  const auto d2_t1 = d2_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  for (int g = 0; g < ns; ++g) {
    Request& rq = req[g];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    for (int j = 0; j < rq.n; ++j) {
      rq.tokens[j] = out_tok[o + j];
      rq.confidence[j] = out_conf[o + j];
      rq.top[j] = rq.confidence[j];
      const bool used_ubtree = rq.enable_ubtree && !rq.constrained;
      if (used_ubtree) {
        const int meta = out_meta[o + j];
        rq.tree_parents[j] = meta & 0xFF;
        rq.tree_depths[j] = (meta >> 8) & 0xFF;
        rq.top[j] = out_top[o + j];
      } else {
        rq.tree_parents[j] = j;
        rq.tree_depths[j] = j + 1;
      }
      if (rq.sampled || rq.constrained) {
        std::memcpy(rq.ids[j].data(), out_ids + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
        std::memcpy(rq.mass[j].data(), out_mass + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
      }
      if (rq.sampled && !used_ubtree) {
        const std::uint32_t top =
            *std::max_element(rq.mass[j].begin(), rq.mass[j].end());
        rq.top[j] = static_cast<float>(top) / static_cast<float>(1U << 24);
      }
    }
  }
  if (d2_prof) {
    const auto d2_t2 = std::chrono::steady_clock::now();
    static std::uint64_t calls = 0, hits = 0;
    static double gpu_us = 0.0, copy_us = 0.0;
    ++calls;
    if (d2_cache_hit) ++hits;
    gpu_us += std::chrono::duration<double, std::micro>(d2_t1 - d2_t0).count();
    copy_us += std::chrono::duration<double, std::micro>(d2_t2 - d2_t1).count();
    if (calls % 100 == 0) {
      std::fprintf(stderr,
                   "[PHASE_D2] calls=%llu hit=%.1f%% | gpu=%.2fms host_read=%.2fms | sum=%.2fms\n",
                   static_cast<unsigned long long>(calls),
                   100.0 * static_cast<double>(hits) / static_cast<double>(calls),
                   gpu_us / (1000.0 * static_cast<double>(calls)),
                   copy_us / (1000.0 * static_cast<double>(calls)),
                   (gpu_us + copy_us) / (1000.0 * static_cast<double>(calls)));
    }
  }
}

}  // namespace gufo::models::qwen4_35b_a3b
