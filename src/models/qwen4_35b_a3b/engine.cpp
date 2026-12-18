#include "src/models/qwen4_35b_a3b/engine.hpp"
#include "src/runtime/speculative/numbered_lines.hpp"
#include <chrono>
#include <cstdio>
namespace {
inline bool EngProfOn() noexcept {
  static const bool on = [] {
    const char* e = std::getenv("GUFO_PHASE_PROFILE");
    return e != nullptr && e[0] == '1';
  }();
  return on;
}
struct EngProfStats {
  std::uint64_t rounds{0};
  double propose_us{0}, forward_us{0}, finish_us{0};
  void Add(double p, double f, double fin) {
    rounds += 1;
    propose_us += p; forward_us += f; finish_us += fin;
    if (rounds % 100 == 0) {
      std::fprintf(stderr,
          "[PHASE_ENG] rounds=%llu | propose=%.2fms forward=%.2fms finish+rb=%.2fms | sum=%.2fms\n",
          (unsigned long long)rounds,
          propose_us / rounds / 1000.0,
          forward_us / rounds / 1000.0,
          finish_us / rounds / 1000.0,
          (propose_us + forward_us + finish_us) / rounds / 1000.0);
      std::fflush(stderr);
    }
  }
};
inline EngProfStats& GetEngProf() { static EngProfStats s; return s; }
thread_local double g_last_propose_us = 0.0;
}  // namespace

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/families/qwen/draft_vocab/draft_vocab.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>

#include "src/models/qwen4_35b_a3b/continuation_hooks.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/device_model.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/executor.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"
#include "src/models/qwen4_35b_a3b/mtp_sampling.hpp"
#include "src/models/qwen4_35b_a3b/ngram.hpp"
#include "src/models/qwen4_35b_a3b/stages.hpp"
#include "src/models/qwen4_35b_a3b/weight_source.hpp"
#include "src/models/qwen4_35b_a3b/weights.hpp"

namespace gufo::models::qwen4_35b_a3b {
namespace {

// The narrow prompt pass is the weight source's PreferredPrefillChunk():
// 4096 rows for GGUF. gfx1151, served repository prompts: 4096-token chunks
// prefill 24K-102K tokens 6-11% faster than 2048 (pp4096 +5% at d0, +6% at
// d32K). Each chunk's n-gram gather grows with it; next-chunk prefetch
// overlaps that read. Prefill logits do not depend on the chunk size
// (pre-budget queries always take the dense attention tiles).
// A prompt pass the scheduler leaves unbounded (no session decoding beside
// it, none free to admit an arrival) takes up to this many rows when the
// host has the memory: served prompts of 28K-85K tokens
// prefill 2-7% faster than in 4096-row passes (#952). Those passes run on a
// second set of the row buffers (4.6 GiB), mapped only while they run and
// freed at the next decode step, so loading costs no more memory than
// before. Passes beside decoders stay narrow: a decoder would wait for every
// layer group of a wider pass (1.4 s instead of 0.6 s between tokens). With
// the tail rows, the widest pass plus the indexer's top-k rows fills a
// 16,384-row ring.
constexpr std::uint32_t kWidePrefillChunkTokens = 16384;
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  /// Dynamic YaRN factor the saved keys are rotated with (1: native).
  float yarn_factor{1.0F};
  speculative::PromptLookup<>::State lookup;
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

/// The request's grammar for FitDflash2Block.
struct SamplerGrammar {
  sampling::SamplerState state;
  [[nodiscard]] bool Allows(std::int32_t token) const {
    return token >= 0 &&
           state.AllowsToken(static_cast<sampling::TokenId>(token));
  }
  void Accept(std::int32_t token) {
    state.Accept(static_cast<sampling::TokenId>(token));
  }
};

/// FitDflash2Block for a request with a grammar (tool calls, JSON);
/// `sampler` has not yet accepted the anchor.
void ConstrainDflash2Drafts(Dflash2::Request& rq,
                            const sampling::SamplerState& sampler) {
  if (!rq.constrained || rq.n == 0)
    return;
  SamplerGrammar grammar{sampler};
  grammar.Accept(rq.anchor);
  FitDflash2Block(rq, grammar);
}

}  // namespace

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  return Load(model_path, options, nullptr, nullptr, error_msg);
}

std::shared_ptr<Model> Model::Load(
    const std::string& model_path, const ModelOptions& options,
    std::unique_ptr<ext::qwen::qwen4::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4::WeightSource> weights,
    std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  auto resolve_dmtp_mtp = [&](const std::string& dflash_path,
                              const std::string& trunk_path,
                              bool* is_dmtp_out) -> std::string {
    *is_dmtp_out = false;
    if (dflash_path.empty()) return {};
    std::string rerr;
    auto rd = core::GgufReader::OpenFile(dflash_path, &rerr);
    if (!rd) return {};
    if (const auto* mv = rd->FindMetadata("dflash.dmtp")) {
      if (const auto* bv = std::get_if<bool>(&mv->value); bv && *bv) {
        *is_dmtp_out = true;
      }
    }
    if (!*is_dmtp_out) return {};
    if (!options.mtp_model_path.empty()) return options.mtp_model_path;
    if (const char* env = std::getenv("GUFO_DMTP_MTP_MODEL");
        env != nullptr && *env != '\0') {
      return std::string(env);
    }
    namespace fs = std::filesystem;
    const std::array<fs::path, 2> candidates = {
        fs::path(dflash_path).parent_path() / "mtp-Qwen4-35B-A3B-Q8_0.gguf",
        fs::path(trunk_path).parent_path() / "mtp-Qwen4-35B-A3B-Q8_0.gguf",
    };
    for (const auto& c : candidates) {
      if (fs::exists(c)) return c.string();
    }
    return {};
  };
  bool is_dmtp_draft = false;
  const std::string resolved_mtp_path =
      resolve_dmtp_mtp(options.dflash_model_path, model_path, &is_dmtp_draft);
  ModelOptions eff_options = options;
  if (const char* env = std::getenv("GUFO_MAX_DRAFT_TOKENS"); env != nullptr && *env != '\0') {
    const int v = std::atoi(env);
    if (v >= 1 && v <= static_cast<int>(kMaxMtpDraftTokens)) {
      eff_options.max_draft_tokens = static_cast<std::uint32_t>(v);
    }
  }
  if (is_dmtp_draft) {
    if (resolved_mtp_path.empty()) {
      AssignError(error_msg,
                  "DMTP draft requires native MTP GGUF (set GUFO_DMTP_MTP_MODEL "
                  "or place mtp-Qwen4-35B-A3B-Q8_0.gguf alongside the draft model)");
      return nullptr;
    }
    eff_options.mtp_model_path = resolved_mtp_path;
  } else if (!options.mtp_model_path.empty() && !options.dflash_model_path.empty()) {
    AssignError(error_msg, "MTP and DFlash2 drafters are exclusive");
    return nullptr;
  }
  if ((!eff_options.mtp_model_path.empty() || !eff_options.dflash_model_path.empty()) &&
      eff_options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next MTP supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = eff_options;
  m->source_ =
      weights ? std::move(weights) : ext::qwen::qwen4::CreateGgufWeightSource();
  m->stages_ =
      stages ? std::move(stages) : std::make_unique<ext::qwen::qwen4::Stages>();
  m->prefill_chunk_ = m->source_->PreferredPrefillChunk();
  if (m->prefill_chunk_ == 0) {
    AssignError(error_msg, "weight source prefill chunk must be positive");
    return nullptr;
  }
  if (!m->source_->Open(model_path, eff_options.mtp_model_path, error_msg)) {
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>();
  if (!m->source_->BindTrunk(m->weights_.get(), error_msg)) {
    return nullptr;
  }
  if (options.rope_scaling.has_value()) {
    if (!ValidateRopeScaling(*options.rope_scaling,
                             m->weights_->config.context_length, error_msg)) {
      return nullptr;
    }
    m->weights_->config.rope_scaling = *options.rope_scaling;
  }
  const Config& c = m->weights_->config;
  if (options.max_context == 0 || options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "context exceeds the model's " +
                               std::to_string(c.MaxContextLength()) +
                               " tokens");
    return nullptr;
  }
  try {
    m->vision_ =
        qwen::vision::Encoder::Open(m->source_->VisionPath(model_path),
                                    options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ = m->source_->Tokenizer(c, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (const auto think_end = m->tokenizer_->FindSpecialToken("</think>");
      think_end.has_value()) {
    m->think_end_token_ = *think_end;
  }
  if (c.ple_layer >= 0) {
    m->ngram_ = m->source_->Ngram(*m->weights_, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!eff_options.mtp_model_path.empty()) {
    m->mtp_weights_ = std::make_unique<MtpWeights>();
    if (!m->source_->BindMtp(c, m->mtp_weights_.get(), error_msg)) {
      return nullptr;
    }
  }
  m->device_ = rocm::DeviceModel::Upload(*m->weights_, m->mtp_weights_.get(),
                                         *m->source_, error_msg);
  if (!m->device_) {
    return nullptr;
  }
  {
    std::string lora_path = options.lora_path;
    if (const char* env_lp = std::getenv("GUFO_QWEN4_LORA");
        lora_path.empty() && env_lp != nullptr && *env_lp != '\0') {
      lora_path = env_lp;
    }
    float lora_scale = options.lora_scale;
    if (const char* env_ls = std::getenv("GUFO_QWEN4_LORA_SCALE");
        env_ls != nullptr && *env_ls != '\0') {
      lora_scale = std::strtof(env_ls, nullptr);
    }
    if (!lora_path.empty() && lora_scale != 0.0f) {
      if (!m->device_->AttachLoraAdapter(lora_path, lora_scale, error_msg)) {
        return nullptr;
      }
    }
  }
  {
    std::string loop_path = options.loop_adapter_path;
    if (const char* env_p = std::getenv("GUFO_QWEN4_LOOP_ADAPTER");
        loop_path.empty() && env_p != nullptr && *env_p != '\0') {
      loop_path = env_p;
    }
    std::uint32_t loop_depth = options.loop_depth;
    if (const char* env_d = std::getenv("GUFO_QWEN4_LOOP_DEPTH");
        loop_depth == 0 && env_d != nullptr && *env_d != '\0') {
      loop_depth = static_cast<std::uint32_t>(std::atoi(env_d));
    }
    if (!loop_path.empty() && loop_depth == 0) {
      loop_depth = 3;
    }
    float cd_omega = options.loop_cd_omega;
    if (const char* env_o = std::getenv("GUFO_QWEN4_LOOP_CD_OMEGA");
        env_o != nullptr && *env_o != '\0') {
      cd_omega = std::strtof(env_o, nullptr);
    }
    float cd_outlier = options.loop_cd_outlier_thresh;
    if (const char* env_th = std::getenv("GUFO_QWEN4_LOOP_CD_OUTLIER");
        env_th != nullptr && *env_th != '\0') {
      cd_outlier = std::strtof(env_th, nullptr);
    }
    int el_mode = options.echolock_mode;
    if (const char* env_el = std::getenv("GUFO_QWEN4_ECHOLOCK");
        env_el != nullptr && *env_el != '\0') {
      el_mode = std::atoi(env_el);
    }
    float el_sr = options.echolock_tau_sr;
    if (const char* env_sr = std::getenv("GUFO_QWEN4_ECHOLOCK_TAU_SR");
        env_sr != nullptr && *env_sr != '\0') {
      el_sr = std::strtof(env_sr, nullptr);
    }
    float el_cos = options.echolock_tau_cos;
    if (const char* env_cs = std::getenv("GUFO_QWEN4_ECHOLOCK_TAU_COS");
        env_cs != nullptr && *env_cs != '\0') {
      el_cos = std::strtof(env_cs, nullptr);
    }
    int el_burst = options.echolock_burst_lock;
    if (const char* env_b = std::getenv("GUFO_QWEN4_ECHOLOCK_BURST");
        env_b != nullptr && *env_b != '\0') {
      el_burst = std::atoi(env_b);
    }
    if (!loop_path.empty() && loop_depth >= 2) {
      if (!m->device_->AttachLoopAdapter(loop_path, loop_depth, cd_omega,
                                         cd_outlier, el_mode, el_sr, el_cos,
                                         el_burst, error_msg)) {
        return nullptr;
      }
    }
  }
  if (m->mtp_weights_ && m->device_->output().format_state != nullptr) {
    // Draft tables copy head rows, which only a GGUF matrix addresses.
    ext::qwen::qwen4::Tensor head;
    if (!m->source_->DraftHead(rocm::ToTensor(m->device_->output()), &head,
                               error_msg) ||
        (!head.empty() &&
         !m->device_->UseDraftSource(rocm::FromTensor(head), error_msg)))
      return nullptr;
  }
  if ((m->mtp_weights_ || !options.dflash_model_path.empty()) &&
      m->device_->output().rows > m->draft_prefix_) {
    std::vector<std::int32_t> specials;
    for (std::uint32_t id = m->draft_prefix_; id < m->device_->output().rows;
         ++id)
      if (m->tokenizer_->IsSpecialToken(id))
        specials.push_back(static_cast<std::int32_t>(id));
    // A vocabulary with more special tokens than table rows drafts over the
    // full head.
    const char* d2_subset_env = std::getenv("GUFO_QWEN4_D2_SUBSET");
    const bool use_d2_subset =
        d2_subset_env == nullptr || std::string_view(d2_subset_env) != "0";
    if (specials.size() < speculative::kDraftVocabExtraRows) {
      if (!eff_options.dflash_model_path.empty() && use_d2_subset) {
        m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
        m->d2_specials_ = specials;
        m->d2_subset_ = true;
      }
      if (m->mtp_weights_) {
        m->draft_specials_ = static_cast<std::uint32_t>(specials.size());
        if (!m->device_->SetDraftVocab(m->draft_prefix_, std::move(specials),
                                       error_msg))
          return nullptr;
        m->draft_subset_ = true;
      }
    }
  }
  if (!options.dflash_model_path.empty()) {
    const auto& embd = m->device_->token_embd();
    const auto& head = m->device_->output();
    if (embd.type != core::GgmlType::kQ8_0 ||
        head.type != core::GgmlType::kQ8_0 || head.format_state != nullptr ||
        embd.cols != 2048 || head.cols != 2048) {
      AssignError(error_msg,
                  "DFlash2 needs the Q8_0 token embedding and output head");
      return nullptr;
    }
    m->dflash_ = Dflash2::Open(
        options.dflash_model_path,
        {.token_embd = embd.data,
         .output = head.data,
         .vocab = static_cast<int>(c.vocab_size),
         .prefix = m->d2_subset_ ? static_cast<int>(m->draft_prefix_) : 0},
        error_msg);
    if (!m->dflash_)
      return nullptr;
  }
  rocm::Executor::Options exec;
  exec.max_batch = std::min(kWidePrefillChunkTokens + kPrefillTailTokens,
                            options.max_context);
  exec.narrow_batch = m->PrefillThroughCapacity();
  exec.max_logit_rows =
      m->mtp_weights_ || m->dflash_
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  exec.max_context = options.max_context;
  exec.stages = m->stages_.get();
  if (m->dflash_) {
    exec.dflash2_layers =
        m->dflash_->CaptureLayers(m->device_->config().num_layers);
    exec.dflash2_post_next_hc_mix = m->dflash_->PostNextHcMix();
  }
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  if (vision_) {
    // Image-capable slots can first serve text. Prepare the stable RoPE
    // descriptor before any graphs capture a null pointer: replacing it
    // later destroys those graphs during image admission (5–12 ms here).
    try {
      native->PrepareVision(executor_->stream());
    } catch (const std::exception& exception) {
      AssignError(error_msg, exception.what());
      return nullptr;
    }
  }
  std::unique_ptr<Session> session(
      new Session(shared_from_this(), std::move(native)));
  if (mode == core::SessionMode::kSpeculative && dflash_ &&
      !dflash_->NewState(&session->d2_, error_msg))
    return nullptr;
  return session;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(prefill_chunk_, options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(prefill_chunk_ + kPrefillTailTokens, options_.max_context);
}

std::size_t Model::StepThrough(std::size_t remaining,
                               std::size_t budget) const {
  const std::size_t narrow = PrefillThroughCapacity();
  const bool wide =
      budget > narrow && remaining > narrow && executor_->AcquireWidePasses();
  return wide ? std::size_t{executor_->pass_rows()} : narrow;
}

std::size_t Model::StepCapacity(std::size_t remaining,
                                std::size_t budget) const {
  const std::size_t through = StepThrough(remaining, budget);
  if (remaining <= through)
    return through;
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PlannedThrough() const noexcept {
  return executor_->max_batch();
}

std::size_t Model::PlannedChunk() const noexcept {
  const std::size_t through = PlannedThrough();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

std::size_t Model::PassThrough() const noexcept {
  return executor_->pass_rows();
}

std::size_t Model::PassChunk() const noexcept {
  const std::size_t through = executor_->pass_rows();
  return through > PrefillThroughCapacity() ? through - kPrefillTailTokens
                                            : PrefillCapacity();
}

void Model::ReleaseWidePasses() const {
  executor_->ReleaseWidePasses();
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

std::size_t Model::ExpandedQ8_0Tensors() const noexcept {
  std::size_t count = 0;
  for (const LayerWeights& layer : weights_->layers) {
    count += qwen4_35b_a3b::ExpandedQ8_0Tensors(layer);
  }
  return count;
}

bool Model::InDraftSubset(std::int32_t token) const {
  return token >= 0 && (static_cast<std::uint32_t>(token) < draft_prefix_ ||
                        tokenizer_->IsSpecialToken(
                            static_cast<tokenization::TokenId>(token)));
}

std::string Model::ModelName() const {
  return source_->ModelName();
}

std::string Model::ArtifactIdentity() const {
  return source_->Identity();
}

double Model::DflashTargetScale(bool echolock_halted) const noexcept {
  const auto* ad = device_ ? device_->loop_adapter() : nullptr;
  if (ad == nullptr) return 1.0;
  if (ad->num_passes == 2 || echolock_halted) return 1.36;
  return 1.78;
}

std::string Model::LoopAdapterIdentityTag() const {
  const auto* ad = device_ ? device_->loop_adapter() : nullptr;
  const auto* la = device_ ? device_->lora_adapter() : nullptr;
  if (ad == nullptr && la == nullptr) return "none";
  std::string tag;
  if (ad != nullptr) {
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "gufo-lq4:%s:T=%u:cd=%.4f:th=%.2f:el=%d:%.2f:%.2f",
                  ad->sha256_hex.c_str(), ad->num_passes, ad->loop_cd_omega,
                  ad->loop_cd_outlier_thresh, ad->echolock_mode,
                  ad->echolock_tau_sr, ad->echolock_tau_cos);
    tag = buf;
  }
  if (la != nullptr) {
    char lbuf[96];
    std::snprintf(lbuf, sizeof(lbuf), "gufo-lora:%s:s=%.4f",
                  la->sha256_hex.c_str(), la->user_scale);
    if (!tag.empty()) tag += "+";
    tag += lbuf;
  }
  return tag;
}

std::string Model::DraftIdentity() const {
  return source_->DraftIdentity();
}

const Config& Model::config() const noexcept {
  return device_ ? device_->config() : weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const {
  const std::size_t vision_rows = std::min<std::uint32_t>(context, 16384U);
  const std::size_t vision =
      vision_ ? vision_rows * (config().hidden_size * sizeof(float) +
                               3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         vision +
         (mode == core::SessionMode::kSpeculative && dflash_
              ? dflash_->SessionStateBytes()
              : 0);
}

std::size_t Model::DemandMappedBytes(core::SessionMode mode,
                                     std::uint32_t context) const {
  return executor_->DemandMappedBytes(mode, context);
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

void Model::LimitCopyRows(std::uint32_t rows) noexcept {
  executor_->LimitCopyRows(rows);
}

void Model::SetPrefillYield(std::size_t groups,
                            std::function<void()> yield) const {
  if (groups < 2 || !yield) {
    executor_->SetLayerHook({}, {});
    return;
  }
  executor_->SetLayerHook(executor_->LayerHookBoundaries(groups),
                          std::move(yield));
}

std::shared_ptr<mem::StateAccount> Session::StateAccount() const {
  return session_->state_account();
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

NgramTotals Session::NgramRowTotals() const noexcept {
  return session_->NgramRowTotals();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency()),
      draft_vocab_(speculative::kDraftVocabExtraRows -
                   model_->draft_specials_) {
  logits_.resize(model_->VocabSize());
}

bool Session::SyncDraftVocab(std::string* error_msg) {
  if (!model_->draft_subset_ || !MtpEnabled())
    return true;
  auto& exec = *model_->executor_;
  const auto first = model_->draft_specials_;
  if (draft_vocab_stale_ || draft_vocab_.scanned() > tokens_.size()) {
    if (!exec.ClearDraftRows(*session_, first, error_msg))
      return false;
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
  }
  const auto tabled = static_cast<std::uint32_t>(draft_vocab_.rare().size());
  draft_added_.clear();
  draft_vocab_.CatchUp(
      tokens_, [&](std::int32_t token) { return model_->InDraftSubset(token); },
      &draft_added_);
  return exec.AppendDraftRows(*session_, first + tabled, draft_added_,
                              error_msg);
}

Session::~Session() {
  Dflash2::FreeState(d2_);
}

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy cursor or widen its first step.
  lookup_.BeginRequest();
  view_lookup_.BeginRequest();
  ResetThinkCloseCache();
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  // Sampled widths learn within the request only: a seeded request replays
  // the same widths, and so the same text, whatever ran before it.
  d2_cal_sampled_ = Dflash2Calibration{true};
  d2_cal_sib_ = Dflash2Calibration{std::array<double, Dflash2Calibration::kBins>{
      0.16, 0.19, 0.23, 0.27, 0.31, 0.35, 0.39,
      0.43, 0.47, 0.51, 0.55, 0.59, 0.63, 0.68}};
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  ForgetDraftVocab();
  lookup_.Clear();
  ClearLineView();
  ResetThinkCloseCache();
  cached_frontier_.Clear();
  hidden_base_ = 0;
  draft_length_.Reset();
  d2_.first = d2_.valid = d2_.pending = 0;
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  return SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

void Session::EnsureHostLogits() const noexcept {
  if (!cached_frontier_.logits_deferred) return;
  if (model_ && model_->executor_ &&
      model_->executor_->logits_gen() == cached_frontier_.logits_gen) {
    std::string err;
    (void)model_->executor_->ReadVerificationRows(
        cached_frontier_.gpu_row, logits_, &err);
  }
  cached_frontier_.logits_deferred = false;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  EnsureHostLogits();
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
      .yarn_factor = model_->executor_->YarnFactor(state),
      .lookup = lookup_.Save(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  if (!speculative::PromptLookup<>::Valid(header.lookup, header.token_count)) {
    AssignError(error_msg, "session snapshot prompt-lookup state is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  auto next_drafts = MtpEnabled()
                         ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count)
                         : 0;
  if (MtpEnabled() && model_->draft_subset_) {
    // The next request's sampler/head is not known yet. Avoid discarding
    // existing scratch that either eligible policy can use after restore.
    next_drafts = std::max(next_drafts,
                           restored_policy.Choose(remaining ? remaining - 1 : 0,
                                                  header.token_count, 0, true));
  }
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  ForgetDraftVocab();
  lookup_.Restore(header.lookup);
  ClearLineView();
  ResetThinkCloseCache();
  logits_ = std::move(logits);
  cached_frontier_.Clear();
  hidden_base_ = info.position - info.hidden_rows;
  // (session snapshots carry no drafter context: it restarts at the end)
  d2_.first = d2_.valid = info.position;
  d2_.pending = 0;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  valid_ = true;
  // The restored keys keep the factor they were saved with; the next Feed or
  // decode moves the session to the factor its positions need.
  model_->executor_->AdoptYarnFactor(*session_, header.yarn_factor);
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg, "draft block fell behind the kept hidden rows");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool draft_subset) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && candidates == nullptr ? &draft_token_ : nullptr,
           .confidence = &draft_confidence_,
           .candidates = candidates,
           .kv_only = !propose,
           .draft_subset = draft_subset},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg,
                                std::span<const std::uint8_t> propose) {
  if (requests.empty())
    return true;
  if (!propose.empty() && propose.size() != requests.size()) {
    AssignError(error_msg, "draft catch-up head count differs from requests");
    return false;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row,
                     propose.empty() || !propose[i]});
  }
  return items.empty() || exec.MtpForwardBatch(items, error_msg);
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::span<const std::uint32_t> boundaries,
                   std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
                   double* capture_ms, std::span<const std::int32_t> after,
                   const PrefillCapture& consume) {
  const bool capturing = checkpoints != nullptr || bool(consume);
  if (checkpoints != nullptr)
    checkpoints->resize(boundaries.size());
  // The first boundary no pass has captured yet.
  std::size_t next_boundary = 0;
  rocm::Executor& exec = *model_->executor_;
  const std::size_t ratio =
      std::max<std::uint32_t>(1, model_->config().compress_ratio);
  // A prompt longer than one narrow pass takes wide passes when the host can
  // spare their scratch (the runner already asked when its step allows it).
  if (prefill && tokens.size() > exec.narrow_batch())
    (void)exec.AcquireWidePasses();
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto capacity = remaining <= exec.pass_rows()
                              ? std::size_t{exec.pass_rows()}
                              : model_->PassChunk();
    std::size_t n = std::min<std::size_t>(capacity, remaining);
    // A following pass starts on a selection block (WmmaCausalAttention).
    if (const auto end = tokens_.size() + n;
        prefill && off + n < tokens.size() && end % ratio != 0 &&
        n > end % ratio)
      n -= end % ratio;
    // This pass captures boundaries [next_boundary, last_boundary) in place.
    std::size_t last_boundary = next_boundary;
    // True when the pass ends at its only boundary and the live session is
    // captured there, without an in-pass checkpoint.
    bool live = false;
    if (capturing) {
      while (last_boundary < boundaries.size() &&
             boundaries[last_boundary] <= tokens_.size() + n)
        ++last_boundary;
      // A pass holds a bounded number of checkpoints; the next one starts
      // where the last of them ends.
      if (last_boundary - next_boundary > rocm::kMaxPassCheckpoints) {
        last_boundary = next_boundary + rocm::kMaxPassCheckpoints;
        n = boundaries[last_boundary - 1] - tokens_.size();
      }
      // Extended-context attention can fall back from WMMA to the per-token
      // kernel. Its checkpoint must end a pass: the fused in-pass path
      // requires WMMA for every query group. Preserve ordinary split-pass
      // arithmetic on either side of the boundary. Use the actual launch
      // capability rather than the model's independently configured native
      // context length.
      if (last_boundary > next_boundary &&
          boundaries[next_boundary] < tokens_.size() + n &&
          tokens_.size() + n >
              rocm::WmmaCausalAttentionContextLimit(
                  model_->config().num_heads, model_->config().num_kv_heads,
                  model_->config().head_dim, model_->config().compress_ratio)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
      }
      // Without device room for the checkpoint arena, end the pass at the
      // first boundary and capture the live session there instead:
      // split-pass rows are the same as in-pass rows.
      if (last_boundary > next_boundary &&
          !exec.ReservePrefillCheckpoint(*session_)) {
        n = boundaries[next_boundary] - tokens_.size();
        last_boundary = next_boundary + 1;
        live = true;
      }
    }
    const auto chunk = tokens.subspan(off, n);
    if (exec.DynamicYarn() &&
        !exec.SetYarnFactor(*session_, exec.YarnLevelFor(tokens_.size() + n),
                            error_msg)) {
      return false;
    }
    if (MtpEnabled() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::vector<std::unique_ptr<rocm::PrefillCheckpoint>> captures;
    std::vector<rocm::PrefillCheckpoint*> views;
    for (auto i = next_boundary; !live && i < last_boundary; ++i) {
      const auto prefix =
          static_cast<std::uint32_t>(boundaries[i] - tokens_.size());
      auto capture = exec.MakePrefillCheckpoint(
          *session_, chunk.first(n), prefix, error_msg,
          static_cast<std::uint32_t>(i - next_boundary),
          views.empty() ? 0 : views.back()->tokens);
      if (!capture) {
        if (views.empty())
          return false;
        // No device room for another checkpoint in this pass: end it at
        // the previous one, which the next pass follows.
        if (error_msg)
          error_msg->clear();
        n = views.back()->tokens;
        last_boundary = i;
        break;
      }
      views.push_back(capture.get());
      captures.push_back(std::move(capture));
    }
    const auto chunk_rows = tokens.subspan(off, n);
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.pass_rows() ? std::size_t{exec.pass_rows()}
                                        : model_->PassChunk(),
        rest.size()));
    if (D2Enabled())
      exec.ClearDflashFeatures(prefill);
    cached_frontier_.Clear();
    if (!exec.Forward(*session_, chunk_rows, 1, logits_.data(), mode, error_msg,
                      views, next)) {
      return false;
    }
    for (auto* view : views)
      D2CheckpointWindow(*view, tokens_.size());
    // The checkpoints' consumers read (and release) their storage beside
    // this stream: their windows must be written first.
    if (D2Enabled() && !views.empty() &&
        hipStreamSynchronize(exec.stream()) != hipSuccess) {
      AssignError(error_msg, "DFlash2 checkpoint window failed");
      return false;
    }
    D2Commit(prefill, tokens_.size(), static_cast<std::uint32_t>(n));
    const auto kept = !views.empty() && views.back()->tokens < n
                          ? n - views.back()->tokens
                          : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk_rows.begin(), chunk_rows.end());
    if (const char* full_dir = std::getenv("GUFO_DUMP_DFLASH_FULL");
        full_dir != nullptr && *full_dir != '\0' && prefill &&
        !dump_d2_feats_.empty() && tokens_.size() == n &&
        exec.dump_head_hid().size() == static_cast<std::size_t>(n) * 2048u) {
      static std::atomic<std::uint64_t> full_seq{0};
      const std::uint64_t idx = full_seq.fetch_add(1);
      std::filesystem::create_directories(full_dir);
      char path_buf[512];
      std::snprintf(path_buf, sizeof(path_buf), "%s/sample_%05llu.bin",
                    full_dir, static_cast<unsigned long long>(idx));
      if (FILE* fp = std::fopen(path_buf, "wb")) {
        const std::uint32_t magic = 0x394B4644u;
        const std::uint32_t nn = static_cast<std::uint32_t>(n);
        const std::uint32_t hidden = 2048u;
        (void)std::fwrite(&magic, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(&nn, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(&hidden, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(tokens_.data(), sizeof(std::int32_t), nn, fp);
        (void)std::fwrite(dump_d2_feats_.data(), sizeof(_Float16),
                          dump_d2_feats_.size(), fp);
        (void)std::fwrite(exec.dump_head_hid().data(), sizeof(_Float16),
                          exec.dump_head_hid().size(), fp);
        std::fclose(fp);
      }
      dump_d2_feats_.clear();
    }
    for (auto i = next_boundary; i < last_boundary; ++i) {
      const auto* capture = live ? nullptr : captures[i - next_boundary].get();
      const auto started = std::chrono::steady_clock::now();
      if (consume) {
        consume(i, capture);
      } else {
        auto& checkpoint = (*checkpoints)[i];
        checkpoint = SaveSnapshotImpl(
            capture ? *capture->state : *session_,
            std::span<const std::int32_t>(tokens_).first(boundaries[i]),
            capture ? std::span<const float>(capture->logits)
                    : std::span<const float>(logits_),
            capture ? capture->hidden_rows : KeptHiddenRows(), error_msg,
            SnapshotMode::kBorrowed);
        if (capture_ms)
          *capture_ms += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - started)
                             .count();
        if (!checkpoint)
          return false;
      }
    }
    if (captures.size() > 1)
      exec.ReleasePassCheckpointStorage();
    next_boundary = last_boundary;
    off += n;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, {}, nullptr, nullptr, next);
}

bool Session::ValidCheckpointBoundaries(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries, std::string* error_msg) const {
  for (std::size_t i = 0; i < boundaries.size(); ++i)
    if (boundaries[i] <= tokens_.size() || boundaries[i] > prompt.size() ||
        (i != 0 && boundaries[i] <= boundaries[i - 1])) {
      AssignError(error_msg,
                  "checkpoints must ascend beyond the frontier in the prompt");
      return false;
    }
  return !boundaries.empty();
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint) {
    AssignError(error_msg, "missing checkpoint destination");
    return false;
  }
  checkpoint->reset();
  std::vector<std::unique_ptr<SessionSnapshot>> checkpoints;
  const std::uint32_t boundaries[] = {boundary};
  if (!SyncThrough(prompt, boundaries, &checkpoints, error_msg, capture_ms))
    return false;
  *checkpoint = std::move(checkpoints.front());
  return true;
}

bool Session::SyncThrough(
    std::span<const std::int32_t> prompt,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    std::string* error_msg, double* capture_ms) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoints ||
      !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "checkpoints must ascend beyond the frontier in the prompt");
    return false;
  }
  checkpoints->clear();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundaries, checkpoints, capture_ms);
}

bool Session::SyncThroughComponents(std::span<const std::int32_t> prompt,
                                    std::span<const std::uint32_t> boundaries,
                                    const PrefillCapture& capture,
                                    std::string* error_msg,
                                    std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!capture || !ValidCheckpointBoundaries(prompt, boundaries, error_msg)) {
    AssignError(error_msg,
                "component checkpoints must ascend beyond the frontier in the "
                "prompt");
    return false;
  }
  return SyncImpl(prompt, error_msg, boundaries, nullptr, nullptr, next,
                  capture);
}

bool Session::SyncImpl(
    std::span<const std::int32_t> prompt, std::string* error_msg,
    std::span<const std::uint32_t> boundaries,
    std::vector<std::unique_ptr<SessionSnapshot>>* checkpoints,
    double* capture_ms, std::span<const std::int32_t> next,
    const PrefillCapture& capture) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  lookup_.BeginRequest();
  view_lookup_.BeginRequest();
  ResetThinkCloseCache();
  copy_rows_ = 0;
  copy_streak_ = 0;
  copy_trust_ = 1.0F;
  d2_cal_sampled_ = Dflash2Calibration{true};
  d2_cal_sib_ = Dflash2Calibration{std::array<double, Dflash2Calibration::kBins>{
      0.16, 0.19, 0.23, 0.27, 0.31, 0.35, 0.39,
      0.43, 0.47, 0.51, 0.55, 0.59, 0.63, 0.68}};
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  valid_ = false;
  const bool ok = Feed(prompt.subspan(common), error_msg, true, boundaries,
                       checkpoints, capture_ms, next, capture);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  model_->ReleaseWidePasses();
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

struct Session::PendingDecode {
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  std::size_t width{0};
  /// The chain stops after a proposal below its gate (GateStops).
  bool gated{false};
  /// The greedy gate: kMtpAloneGateProbability for a request decoding alone.
  float gate{kMtpGateProbability};
  float draft_confidence{1.0F};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  bool draft_subset{false};  ///< this cycle drafts through the subset head
  bool sampled_subset_cost{false};
  bool planned_greedy{false};
  /// Trailing chain tokens copied by prompt lookup (after the MTP drafts).
  std::uint32_t lookup{0};
  /// Committed index the copied tokens were taken from, or with lookup_view
  /// the index in view_tokens_.
  std::size_t lookup_start{0};
  bool lookup_view{false};
  /// Identical copy budget in isolated and batched execution; zero on the
  /// request's first speculative step.
  std::size_t lookup_cap{0};
  std::uint32_t policy_concurrency{0};
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
  /// DFlash2 proposes this cycle's drafts (D2Append); their positions'
  /// top-candidate probabilities feed the acceptance calibration.
  bool d2{false};
  bool dmtp{false};
  std::uint32_t d2_drafts{0};
  std::array<float, Dflash2::kMaxDraft> d2_top{};
  bool is_tree{false};
  std::array<std::uint8_t, 8> tree_parents{};
  std::array<std::uint8_t, 8> tree_depths{};
  std::array<float, 8> tree_cond_p{};
  /// The session's first row in a batched pass (DecodeBatchImpl).
  std::uint32_t batch_offset{0};
  rocm::Executor::InGraphVerify in_graph_verify{
      rocm::Executor::InGraphVerify::kNone};
};

bool Session::GateStops(const PendingDecode& pending) {
  if (!pending.gated)
    return false;
  static const float sampled_gate = [] {
    if (const char* e = std::getenv("GUFO_SAMPLED_GATE"); e != nullptr && *e != '\0')
      return std::strtof(e, nullptr);
    return kMtpSampledGateProbability;
  }();
  static const float greedy_gate_override = [] {
    if (const char* e = std::getenv("GUFO_GREEDY_GATE"); e != nullptr && *e != '\0')
      return std::strtof(e, nullptr);
    return -1.0F;
  }();
  const float g = greedy_gate_override >= 0.0F ? greedy_gate_override : pending.gate;
  return pending.sampled
             ? pending.proposals.back().probability < sampled_gate
             : pending.draft_confidence < g;
}

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

std::size_t Session::SampledLookupSourceEnd() {
  const std::uint32_t request_start = lookup_.Save().request_start;
  if (request_start == speculative::PromptLookup<>::kNoState ||
      request_start > tokens_.size()) {
    return tokens_.size();
  }
  const std::int32_t think_end = model_->ThinkEndToken();
  if (think_end < 0) {
    return request_start;
  }
  if (think_scan_request_start_ != request_start ||
      think_scan_pos_ > tokens_.size()) {
    think_scan_request_start_ = request_start;
    think_scan_pos_ = request_start;
    think_close_pos_ = std::numeric_limits<std::size_t>::max();
  }
  if (think_close_pos_ == std::numeric_limits<std::size_t>::max()) {
    for (; think_scan_pos_ < tokens_.size(); ++think_scan_pos_) {
      if (tokens_[think_scan_pos_] == think_end) {
        think_close_pos_ = think_scan_pos_;
        break;
      }
    }
  }
  if (think_close_pos_ != std::numeric_limits<std::size_t>::max() &&
      think_close_pos_ > request_start) {
    return think_close_pos_;
  }
  return request_start;
}

void Session::ClearLineView() {
  view_lookup_.Clear();
  view_tokens_.clear();
  view_scanned_ = 0;
  view_last_ = -1;
}

void Session::ExtendLineView() {
  // The prompt part of the history: answers are copied from the prompt.
  const auto request_start = lookup_.Save().request_start;
  const std::size_t end =
      request_start == speculative::PromptLookup<>::kNoState
          ? tokens_.size()
          : std::min<std::size_t>(request_start, tokens_.size());
  if (view_scanned_ > tokens_.size() ||
      (view_scanned_ != 0 && tokens_[view_scanned_ - 1] != view_last_))
    ClearLineView();
  if (end <= view_scanned_)
    return;
  const auto& tokenizer = *model_->tokenizer_;
  std::vector<tokenization::TokenId> range(tokens_.begin() + view_scanned_,
                                           tokens_.begin() + end);
  const auto blocks = speculative::StripNumberedLines(tokenizer.Decode(range));
  for (const auto& block : blocks) {
    for (const auto token :
         tokenizer.Encode(block, {.parse_special_tokens = false}))
      view_tokens_.push_back(static_cast<std::int32_t>(token));
    view_tokens_.push_back(-1);
  }
  view_scanned_ = end;
  view_last_ = tokens_[end - 1];
  if (!blocks.empty())
    view_lookup_.Extend(view_tokens_);
}

bool Session::AppendViewLookup(PendingDecode& pending, std::size_t start,
                               bool stop_at_eos, std::size_t minimum) {
  // A copy ends with its block (at the separator) or the copy budget.
  const std::size_t room = pending.lookup_cap - pending.chain.size();
  std::size_t available = 0;
  while (available < room && start + available < view_tokens_.size() &&
         view_tokens_[start + available] >= 0)
    ++available;
  if (available < minimum || available == 0)
    return false;
  std::size_t count = 0;
  while (count < available) {
    const std::int32_t token = view_tokens_[start + count++];
    pending.chain.push_back(token);
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = start;
  pending.lookup_view = true;
  pending.width = pending.chain.size();
  return true;
}

bool Session::AppendLookup(PendingDecode& pending, bool stop_at_eos,
                           std::size_t minimum, bool require_resume,
                           bool long_match) {
  const auto cap = pending.lookup_cap;
  if (pending.chain.size() >= cap) {
    return false;
  }
  if (stop_at_eos && model_->IsStopToken(pending.chain.back())) {
    return false;
  }
  auto match =
      lookup_.Find(tokens_, pending.chain,
                   pending.sampled || long_match
                       ? speculative::PromptLookup<>::kSampledMinMatch
                       : speculative::PromptLookup<>::kMinMatch,
                   require_resume);
  // A greedy copy of numbered prompt lines finds them without their numbers;
  // the longer match wins. Before any neural draft (chain = anchor), a view
  // copy only resumes one: a diff copying numbered lines marks each line,
  // and a fresh view match there displaced better MTP drafts.
  bool view = false;
  if (!pending.sampled && !view_tokens_.empty()) {
    const auto viewed = view_lookup_.FindIn(
        std::span<const std::int32_t>(view_tokens_), tokens_, pending.chain,
        long_match ? speculative::PromptLookup<>::kSampledMinMatch
                   : speculative::PromptLookup<>::kMinMatch,
        [](std::size_t) { return true; },
        require_resume || pending.chain.size() == 1);
    if (viewed.length > match.length) {
      match = viewed;
      view = true;
    }
  }
  if (match.length == 0) {
    return false;
  }
  if (view)
    return AppendViewLookup(pending, match.start, stop_at_eos, minimum);
  // The newest suffix can run out of committed continuation immediately.
  // When another identical occurrence supplies a longer verified span, use
  // that one instead. Only the proposal changes; verification is unchanged.
  if (pending.gpu_greedy && !pending.sampled && !pending.d2 && !pending.dmtp &&
      match.length >= speculative::PromptLookup<>::kMinMatch &&
      cap > pending.chain.size() + 1) {
    const auto budget = std::min<std::size_t>(cap - pending.chain.size(), 15);
    const auto end = lookup_.IndexedTokens();
    if (match.start < end && end - match.start < budget) {
      const auto older = lookup_.Find(
          tokens_, pending.chain, match.length, [=](std::size_t source) {
            return source < end && end-source >= budget;
          }, false);
      if (older.length >= match.length) match = older;
    }
  }
  const std::size_t available = std::min(cap - pending.chain.size(),
                                         lookup_.IndexedTokens() - match.start);
  if (available < minimum)
    return false;
  std::size_t count = 0;
  for (; count < available; ++count) {
    const std::int32_t token = tokens_[match.start + count];
    pending.chain.push_back(token);
    if (pending.sampled) {
      // A point-mass proposal: accepted with the target's p(token), and a
      // rejection resamples from the target with the token removed.
      MtpProposal proposal;
      proposal.ids[0] = static_cast<sampling::TokenId>(token);
      proposal.probabilities[0] = 1.0F;
      proposal.size = 1;
      proposal.token = proposal.ids[0];
      proposal.probability = 1.0F;
      pending.proposals.push_back(proposal);
    }
    if (stop_at_eos && model_->IsStopToken(token)) {
      ++count;
      break;
    }
  }
  pending.lookup = static_cast<std::uint32_t>(count);
  pending.lookup_start = match.start;
  pending.lookup_view = false;
  pending.width = pending.chain.size();
  return count != 0;
}

void Session::D2Commit(bool prompt, std::size_t pos0, std::uint32_t keep,
                       std::uint32_t offset) {
  if (!D2Enabled() || keep == 0)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(prompt);
  // the captured range holding the last kept row, from its start
  const std::uint32_t end = offset + keep;
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (end - 1 >= f.ranges[i].first &&
        end - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  if (f.data == nullptr || range == nullptr) {
    // no features: the context restarts after these rows
    d2_.first = d2_.valid = pos0 + keep;
    return;
  }
  // only the last window of rows is ever read
  const std::uint32_t lo =
      std::max({offset, range->first,
                end > Dflash2::kWindow
                    ? end - static_cast<std::uint32_t>(Dflash2::kWindow)
                    : 0U});
  const _Float16* feat_ptr =
      f.data + static_cast<std::size_t>(range->row + (lo - range->first)) *
                   Dflash2::kFeatureValues;
  const std::size_t tok_pos = pos0 + (lo - offset);
  const std::uint32_t nrows = end - lo;
  if (const char* dump_dir = std::getenv("GUFO_DUMP_DFLASH_DATA");
      dump_dir != nullptr && *dump_dir != '\0' && prompt && nrows >= 16) {
    (void)hipStreamSynchronize(exec.stream());
    std::vector<_Float16> h_feats(static_cast<std::size_t>(nrows) *
                                  Dflash2::kFeatureValues);
    if (hipMemcpy(h_feats.data(), feat_ptr,
                  h_feats.size() * sizeof(_Float16),
                  hipMemcpyDeviceToHost) == hipSuccess) {
      static std::atomic<std::uint64_t> dump_seq{0};
      const std::uint64_t idx = dump_seq.fetch_add(1);
      std::filesystem::create_directories(dump_dir);
      char path_buf[512];
      std::snprintf(path_buf, sizeof(path_buf), "%s/sample_%05llu.bin",
                    dump_dir, static_cast<unsigned long long>(idx));
      if (FILE* fp = std::fopen(path_buf, "wb")) {
        const std::uint32_t magic = 0x33544644u;
        const std::uint32_t hidden = 2048u;
        (void)std::fwrite(&magic, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(&nrows, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(&hidden, sizeof(std::uint32_t), 1, fp);
        (void)std::fwrite(h_feats.data(), sizeof(_Float16),
                          h_feats.size(), fp);
        std::fclose(fp);
      }
    }
  }
  if (const char* full_dir = std::getenv("GUFO_DUMP_DFLASH_FULL");
      full_dir != nullptr && *full_dir != '\0' && prompt &&
      pos0 == 0 && lo == 0 && nrows >= 16) {
    (void)hipStreamSynchronize(exec.stream());
    dump_d2_feats_.resize(static_cast<std::size_t>(nrows) *
                          Dflash2::kFeatureValues);
    if (hipMemcpy(dump_d2_feats_.data(), feat_ptr,
                  dump_d2_feats_.size() * sizeof(_Float16),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      dump_d2_feats_.clear();
    }
  }
  model_->dflash_->Inject(exec.stream(), d2_, feat_ptr, tok_pos,
                          static_cast<int>(nrows));
}

void Session::D2CheckpointWindow(rocm::PrefillCheckpoint& checkpoint,
                                 std::size_t pos0) {
  if (!D2Enabled() || checkpoint.dflash_window == nullptr)
    return;
  auto& exec = *model_->executor_;
  model_->dflash_->Rebuild(exec.stream(), d2_);
  const auto f = exec.LastDflashFeatures(true);
  const std::size_t t = checkpoint.tokens;  // pass rows before the boundary
  const std::size_t boundary = pos0 + t;
  const std::size_t lo =
      boundary > Dflash2::kWindow ? boundary - Dflash2::kWindow : 0;
  // the pass's captured rows ending at the boundary
  const rocm::Executor::DflashRange* range = nullptr;
  for (std::uint32_t i = 0; i < f.count; ++i)
    if (t >= 1 && t - 1 >= f.ranges[i].first &&
        t - 1 < f.ranges[i].first + f.ranges[i].rows)
      range = &f.ranges[i];
  std::size_t pass_lo = boundary;  // first position from the pass's rows
  if (range != nullptr)
    pass_lo = std::max(lo, pos0 + range->first);
  // older rows from the ring (the context before this pass)
  std::size_t ring_lo = pass_lo;
  if (pass_lo == pos0 && d2_.valid == pos0)
    ring_lo = std::max(
        {lo, d2_.first, pos0 > Dflash2::kWindow ? pos0 - Dflash2::kWindow : 0});
  auto* out = static_cast<_Float16*>(checkpoint.dflash_window);
  constexpr std::size_t kRow = Dflash2::kWindowRowBytes;
  std::size_t at = 0;
  for (std::size_t p = ring_lo; p < pass_lo;) {
    const std::size_t r = p % Dflash2::kRingRows;
    const std::size_t n = std::min(pass_lo - p, Dflash2::kRingRows - r);
    (void)hipMemcpyAsync(reinterpret_cast<std::byte*>(out) + at * kRow,
                         reinterpret_cast<const std::byte*>(d2_.ctx) + r * kRow,
                         n * kRow, hipMemcpyDeviceToDevice, exec.stream());
    at += n;
    p += n;
  }
  if (range != nullptr && pass_lo < boundary) {
    const std::size_t row = range->row + (pass_lo - pos0 - range->first);
    model_->dflash_->Encode(exec.stream(),
                            f.data + row * Dflash2::kFeatureValues,
                            static_cast<int>(boundary - pass_lo),
                            reinterpret_cast<_Float16*>(
                                reinterpret_cast<std::byte*>(out) + at * kRow));
    at += boundary - pass_lo;
  }
  checkpoint.dflash_rows = static_cast<std::uint32_t>(at);
}

bool Session::D2DraftSubset(std::int32_t anchor) {
  if (!model_->dflash_->HasSubset())
    return false;
  const hipStream_t s = model_->executor_->stream();
  const auto common = [&](std::int32_t token) {
    return model_->InDraftSubset(token);
  };
  if (MtpEnabled()) {
    // SyncDraftVocab owns draft_vocab_ updates when native MTP is active;
    // mirror its rare table into d2_.table incrementally.
    const std::size_t nspec = model_->d2_specials_.size();
    const auto& rare = draft_vocab_.rare();
    const std::size_t want = nspec + rare.size();
    if (d2_.table_count == 0 || d2_.table_count > want) {
      Dflash2::SetTable(s, d2_, 0, model_->d2_specials_);
      if (!rare.empty())
        Dflash2::SetTable(s, d2_, nspec, rare);
    } else if (d2_.table_count < want) {
      const std::size_t have_rare = d2_.table_count - nspec;
      Dflash2::SetTable(
          s, d2_, d2_.table_count,
          std::span<const std::int32_t>(rare).subspan(have_rare));
    }
    return draft_vocab_.Fits(anchor, common);
  }
  if (draft_vocab_stale_ || draft_vocab_.scanned() == 0 ||
      draft_vocab_.scanned() > tokens_.size()) {
    draft_vocab_.Reset();
    draft_vocab_stale_ = false;
    Dflash2::SetTable(s, d2_, 0, model_->d2_specials_);
  }
  draft_added_.clear();
  draft_vocab_.CatchUp(tokens_, common, &draft_added_);
  Dflash2::SetTable(s, d2_, d2_.table_count, draft_added_);
  return draft_vocab_.Fits(anchor, common);
}

Dflash2::Request Session::D2Request(const PendingDecode& pending,
                                    const sampling::SamplerState& sampler,
                                    std::int32_t anchor) {
  Dflash2::Request rq;
  rq.st = &d2_;
  rq.anchor = anchor;
  rq.subset = D2DraftSubset(anchor);
  rq.constrained = sampler.HasConstraint() || sampler.ForcedToken();
  static const bool allow_ubtree = [] {
    const char* e = std::getenv("GUFO_QWEN4_UBTREE");
    return e == nullptr || *e == '\0' || std::atoi(e) != 0;
  }();
  static const bool allow_ubtree_sampled = [] {
    const char* e = std::getenv("GUFO_QWEN4_UBTREE_SAMPLED");
    return e == nullptr || *e == '\0' || std::atoi(e) != 0;
  }();
  rq.enable_ubtree = allow_ubtree && !rq.constrained &&
                     (!pending.sampled || allow_ubtree_sampled);
  rq.pos = pending.base;
  rq.n = static_cast<int>(pending.width) - 1;
  rq.sampled = pending.sampled;
  if (pending.sampled) {
    const auto& cfg = sampler.config();
    rq.temperature = cfg.temperature;
    rq.top_p = cfg.top_p > 0 && cfg.top_p < 1 ? cfg.top_p : 1.0F;
    rq.min_p = cfg.min_p > 0 ? cfg.min_p : 0.0F;
    // the proposal stream's own uniforms (PrepareDecode's draft_rng)
    std::uint64_t rng = pending.draft_rng;
    for (auto& u : rq.u)
      u = static_cast<float>(sampling::Uniform(&rng));
    for (auto& u : rq.redraw)
      u = static_cast<float>(sampling::Uniform(&rng));
  }
  return rq;
}

void Session::D2Append(PendingDecode& pending, const Dflash2::Request& rq,
                       int width, bool stop_at_eos) {
  if (!pending.dmtp)
    pending.d2_drafts = 0;
  pending.is_tree = false;
  if (rq.enable_ubtree && !rq.constrained && width > 0) {
    pending.tree_parents[0] = 0xFFu;
    pending.tree_depths[0] = 0u;
    pending.tree_cond_p[0] = 1.0F;
    int remap[8] = {0, -1, -1, -1, -1, -1, -1, -1};
    bool non_linear = false;
    for (int j = 0; j < width && j < rq.n; ++j) {
      const int orig_par = rq.tree_parents[j];
      if (orig_par < 0 || orig_par > j || remap[orig_par] < 0) continue;
      const int par = remap[orig_par];
      if (par > 0 && stop_at_eos && model_->IsStopToken(pending.chain[par])) continue;
      const int u = static_cast<int>(pending.chain.size());
      if (u >= 8) break;
      remap[j + 1] = u;
      const std::int32_t token = rq.tokens[j];
      pending.chain.push_back(token);
      pending.tree_parents[u] = static_cast<std::uint8_t>(par);
      pending.tree_depths[u] = static_cast<std::uint8_t>(pending.tree_depths[par] + 1u);
      pending.tree_cond_p[u] = rq.top[j];
      pending.d2_top[pending.d2_drafts++] = rq.top[j];
      if (pending.sampled) {
        MtpProposal proposal;
        proposal.size = Dflash2::kTopK;
        for (int c = 0; c < Dflash2::kTopK; ++c) {
          proposal.ids[c] = static_cast<sampling::TokenId>(rq.ids[j][c]);
          proposal.probabilities[c] =
              static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
        }
        proposal.token = static_cast<sampling::TokenId>(token);
        proposal.probability = rq.confidence[j];
        pending.proposals.push_back(proposal);
      }
      if (par != u - 1) non_linear = true;
    }
    pending.width = pending.chain.size();
    if (non_linear && pending.chain.size() >= 3 && session_) {
      pending.is_tree = true;
      session_->SetTreeTopology(
          pending.tree_parents.data(), pending.tree_depths.data(),
          static_cast<std::uint32_t>(pending.chain.size()));
    } else if (!non_linear && !pending.sampled &&
               pending.chain.size() < pending.lookup_cap &&
               !(stop_at_eos && model_->IsStopToken(pending.chain.back()))) {
      (void)AppendLookup(pending, stop_at_eos);
    }
    pending.speculative = pending.chain.size() > 1;
    return;
  }
  for (int j = 0; j < width && j < rq.n; ++j) {
    const std::int32_t token = rq.tokens[j];
    pending.chain.push_back(token);
    pending.d2_top[pending.d2_drafts++] = rq.top[j];
    if (pending.sampled) {
      MtpProposal proposal;
      proposal.size = Dflash2::kTopK;
      for (int c = 0; c < Dflash2::kTopK; ++c) {
        proposal.ids[c] = static_cast<sampling::TokenId>(rq.ids[j][c]);
        proposal.probabilities[c] =
            static_cast<float>(rq.mass[j][c]) / static_cast<float>(1U << 24);
      }
      proposal.token = static_cast<sampling::TokenId>(token);
      proposal.probability = rq.confidence[j];
      pending.proposals.push_back(proposal);
      pending.draft_sampler->Accept(proposal.token);
    }
    if (stop_at_eos && model_->IsStopToken(token))
      break;
  }
  pending.width = pending.chain.size();
  // copies may continue a fully drafted chain
  if (pending.chain.size() < pending.lookup_cap &&
      !(stop_at_eos && model_->IsStopToken(pending.chain.back())))
    (void)AppendLookup(pending, stop_at_eos);
  // without drafts the anchor decodes as an ordinary step
  pending.speculative = pending.chain.size() > 1;
}

void Session::D2ProposeBatch(std::span<const DecodeRequest> requests,
                             std::vector<PendingDecode>& pending) {
  std::array<Dflash2::Request, Dflash2::kMaxSessions> rq{};
  std::array<std::size_t, Dflash2::kMaxSessions> who{};
  int n = 0;
  int fixed_rows = 0, fixed_sessions = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    auto& session = *requests[i].session;
    if (p.chain.empty())
      continue;
    const std::size_t expect_chain = p.dmtp ? 2u : 1u;
    const std::size_t min_width = p.dmtp ? 3u : 2u;
    if (!p.d2 || p.chain.size() != expect_chain || p.width < min_width ||
        session.session_->Cancelled()) {
      if (p.d2) {  // nothing to propose: the chain stays as it is
        p.width = p.chain.size();
        p.speculative = p.chain.size() > 1;
      }
      fixed_rows += static_cast<int>(p.chain.size());
      ++fixed_sessions;
      continue;
    }
    who[n] = i;
    rq[n] = session.D2Request(p, *requests[i].sampler, p.chain.front());
    if (p.dmtp) {
      rq[n].t1 = p.draft;
      rq[n].t1_hidden = session.session_->mtp_t1_hidden();
      rq[n].n = std::min(static_cast<int>(p.width) - 2, Dflash2::kMaxDraft - 1);
      rq[n].enable_ubtree = false;
    }
    if (requests.size() > 1) rq[n].enable_ubtree = false;
    ++n;
  }
  if (n == 0)
    return;
  // Every session proposes its whole block: the joint widths use them
  // (capping eight sessions at four drafts each cost 0.8%, at two 3.5%).
  // Greedy sessions share one drafter pass. A batched pass rounds unlike a
  // single one, and a sampled session's drafts decide its text, so each
  // sampled session drafts alone: a seeded request replays in any batch.
  std::array<int, Dflash2::kMaxSessions> order{};
  std::iota(order.begin(), order.begin() + n, 0);
  const int shared = static_cast<int>(
      std::stable_partition(order.begin(), order.begin() + n,
                            [&](int g) { return !rq[g].sampled; }) -
      order.begin());
  {
    const auto unsorted = rq;
    const auto unsorted_who = who;
    for (int g = 0; g < n; ++g) {
      rq[g] = unsorted[order[g]];
      who[g] = unsorted_who[order[g]];
    }
  }
  auto& model = *requests.front().session->model_;
  if (shared != 0)
    model.dflash_->Propose(model.executor_->stream(),
                           std::span(rq).first(shared));
  for (int g = shared; g < n; ++g)
    model.dflash_->Propose(model.executor_->stream(), std::span(&rq[g], 1));
  for (int g = 0; g < n; ++g)
    ConstrainDflash2Drafts(rq[g], *requests[who[g]].sampler);
  // A sampled session's width depends on its own drafts alone, as when it
  // decodes alone: a seeded request then replays the same text in any batch.
  // Its rows are fixed rows of the greedy sessions' joint widths.
  std::array<int, Dflash2::kMaxSessions> widths{}, greedy{};
  std::array<std::array<float, Dflash2::kMaxDraft>, Dflash2::kMaxSessions>
      joint_tops{};
  int joint = 0;
  bool any_dmtp = false;
  for (int g = 0; g < n; ++g) {
    const auto& p = pending[who[g]];
    if (p.dmtp) {
      any_dmtp = true;
      joint_tops[g][0] = p.d2_top[0];
      for (int k = 0; k < rq[g].n; ++k)
        joint_tops[g][1 + k] = rq[g].top[k];
    }
    if (!p.sampled) {
      greedy[joint++] = g;
      continue;
    }
    const double tscale = requests[who[g]].session->model_->DflashTargetScale();
    if (p.dmtp) {
      const int total_w = ChooseDflash2Width(
          joint_tops[g].data(), 1 + rq[g].n,
          requests[who[g]].session->d2_cal_sampled_, p.base,
          Dflash2Costs::Draft(1) + 3.75, false, tscale, 1.0);
      widths[g] = std::clamp(total_w - 1, 0, rq[g].n);
      fixed_rows += 2 + widths[g];
    } else {
      widths[g] = ChooseDflash2Width(rq[g].top.data(), rq[g].n,
                                     requests[who[g]].session->d2_cal_sampled_,
                                     p.base, Dflash2Costs::Draft(1), false,
                                     tscale, 1.0);
      fixed_rows += 1 + widths[g];
    }
    ++fixed_sessions;
  }
  if (joint != 0) {
    std::array<const float*, Dflash2::kMaxSessions> conf{};
    std::array<int, Dflash2::kMaxSessions> count{}, joint_widths{};
    std::array<const Dflash2Calibration*, Dflash2::kMaxSessions> cal{};
    std::uint32_t context = 0;
    for (int j = 0; j < joint; ++j) {
      const int g = greedy[j];
      const auto& p = pending[who[g]];
      conf[j] = p.dmtp ? joint_tops[g].data() : rq[g].top.data();
      count[j] = p.dmtp ? (1 + rq[g].n) : rq[g].n;
      cal[j] = &requests[who[g]].session->d2_cal_;
      context = std::max<std::uint32_t>(context, p.base);
    }
    const double batch_tscale =
        requests[who[greedy[0]]].session->model_->DflashTargetScale();
    const double batch_draft_ms =
        Dflash2Costs::Draft(n) + (any_dmtp ? 3.75 : 0.0);
    ChooseDflash2BatchWidths(joint, conf.data(), count.data(), cal.data(),
                             context, batch_draft_ms, true,
                             joint_widths.data(), fixed_rows, fixed_sessions,
                             batch_tscale);
    for (int j = 0; j < joint; ++j) {
      const int g = greedy[j];
      widths[g] = pending[who[g]].dmtp
                      ? std::clamp(joint_widths[j] - 1, 0, rq[g].n)
                      : joint_widths[j];
    }
  }
  for (int g = 0; g < n; ++g)
    requests[who[g]].session->D2Append(pending[who[g]], rq[g], widths[g],
                                       requests[who[g]].stop_at_eos);
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts,
                            std::uint32_t occupancy) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  if (exec.DynamicYarn() &&
      !exec.SetYarnFactor(
          *session_, exec.YarnLevelFor(tokens_.size() + cap + 1), error_msg)) {
    return false;
  }
  // Head eligibility is speculative::DraftSubsetAllowed. Sampled cohorts are
  // never jointly planned (DecodeBatchImpl), so a sampled request decides the
  // same way alone and in any batch. A greedy request decoding alone has no
  // peers to delay, so it drafts as on one session. Every request keeps the
  // established length controller and AR backoff.
  const bool allow_subset = speculative::DraftSubsetAllowed(
      sampler.config().uses_random_sampling(), model_->DecodeConcurrency(),
      occupancy, batch_drafts.has_value());
  pending->policy_concurrency = MtpPolicyConcurrency(
      sampler.config().uses_random_sampling(), sampler.config().seed >= 0,
      batch_drafts.has_value(), occupancy);
  pending->planned_greedy =
      batch_drafts.has_value() && !sampler.config().uses_random_sampling();
  // Every chain ends after its first proposal below the gate (greedy: the
  // head's confidence, read back with each draft token in every path;
  // sampled: host-side q). An unplanned cycle drafts to its budget; a jointly
  // planned greedy batch keeps the planned width as its cap. The controller
  // still backs off to AR.
  std::uint32_t drafts = 0;
  const bool d2 = D2Enabled() && cap > 1;
  const bool dmtp = DmtpEnabled() && cap > 1;
  if (d2)  // propose the full block; the policy picks the width after
    drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                     model_->options_.max_draft_tokens);
  if (MtpEnabled() && !dmtp && cap > 1) {
    drafts = batch_drafts ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                          : draft_length_.Choose(
                                static_cast<std::uint32_t>(cap - 1),
                                static_cast<std::uint32_t>(tokens_.size()),
                                pending->policy_concurrency);
    if (!batch_drafts && drafts != 0)
      drafts = std::min<std::uint32_t>(static_cast<std::uint32_t>(cap - 1),
                                       model_->options_.max_draft_tokens);
  }
  const std::size_t width = (MtpEnabled() || d2) && cap > 1 ? 1 + drafts : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  std::int32_t anchor = 0;
  std::optional<sampling::TokenLogprobs> anchor_logprobs;
  bool used_cached_anchor = false;
  if (cached_frontier_.valid && !sampler.config().logprobs &&
      !sampler.ForcedToken()) {
    const auto draw = sampler.SaveDrawState();
    if (draw.pending.has_value()) {
      sampler.RestoreDrawState({draw.rng, std::nullopt});
      anchor = static_cast<std::int32_t>(*draw.pending);
      used_cached_anchor = true;
    } else if (cached_frontier_.is_greedy &&
               sampler.config().temperature == 0.0F &&
               !sampler.config().penalties_enabled() &&
               std::isfinite(cached_frontier_.greedy_value) &&
               sampler.CanSelectArgmax(
                   static_cast<sampling::TokenId>(cached_frontier_.greedy_index),
                   /*penalties_applied=*/true)) {
      anchor = cached_frontier_.greedy_index;
      used_cached_anchor = true;
    } else if (!cached_frontier_.is_greedy &&
               sampler.config().uses_random_sampling() &&
               !sampler.config().penalties_enabled() &&
               !sampler.NeedsConstraintMask() &&
               sampler.config().top_k > 0 &&
               std::size_t(sampler.config().top_k) <= kMtpCandidates &&
               cached_frontier_.candidate_count > 0) {
      auto dist = sampler.TryDistributionFromCandidates(
          std::span<const sampling::LogitCandidate>(
              cached_frontier_.candidates.data(),
              cached_frontier_.candidate_count),
          kMtpCandidates);
      if (dist) {
        anchor = static_cast<std::int32_t>(
            dist->Sample(sampler.mutable_rng_state()));
        used_cached_anchor = true;
      }
    }
  }
  if (!used_cached_anchor) {
    EnsureHostLogits();
    anchor = static_cast<std::int32_t>(sampler.Sample(logits_));
    anchor_logprobs =
        sampling::CollectLogprobs(logits_, anchor, sampler.config().logprobs);
  }
  if (is_stop(anchor)) {
    result->terminal_logprobs = std::move(anchor_logprobs);
    result->stop = true;
    return true;
  }
  if (anchor_logprobs)
    result->logprobs.push_back(std::move(*anchor_logprobs));
  if ((!MtpEnabled() && !d2) || width < 2) {
    if (MtpEnabled() && !defer_head &&
        !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  if (session_) session_->ClearTreeTopology();
  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->gated = true;
  pending->gate = !sampled && !batch_drafts && occupancy <= 1
                      ? kMtpAloneGateProbability
                      : kMtpGateProbability;
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  // Both execution paths use the same request-local copy rule. Scheduling
  // a peer must not change a sampled request's proposals or RNG sequence.
  // A request's first speculative step copies nothing (see
  // speculative::PromptLookup<>).
  pending->lookup_cap = lookup_.Step(base) ? cap : 0;
  (void)view_lookup_.Step(base);
  if (pending->lookup_cap != 0) {
    if (sampled) {
      const std::size_t source_end = SampledLookupSourceEnd();
      const std::uint32_t request_start = lookup_.Save().request_start;
      if (request_start != speculative::PromptLookup<>::kNoState &&
          source_end > request_start) {
        lookup_.Extend(std::span<const std::int32_t>(tokens_).first(source_end),
                       false);
      } else {
        lookup_.Extend(tokens_, true);
      }
    } else {
      lookup_.Extend(tokens_, false);
      ExtendLineView();
    }
  }
  // A session decoding alone may verify a copy wider than the MTP
  // chain (Executor::ForwardWide): the shared projections read their
  // weights once for every row. The width grows only while whole copies
  // are accepted, so a copy that diverges costs at most the last width.
  // Sampled requests qualify when nothing replays them (no seed) and their
  // rows verify compactly on the device.
  pending->wide = !defer_head && pending->lookup_cap != 0 &&
                  (gpu_greedy || (sampled && sampler.config().seed < 0 &&
                                  rocm::Executor::CanCompactWideVerification(
                                      sampler, exec.max_copy_rows())));
  const std::size_t wide_rows =
      pending->wide
          ? std::min<std::size_t>(
                {max_tokens, room, exec.max_copy_rows(),
                 std::max<std::size_t>(copy_rows_, exec.max_speculative())})
          : 0;
  if (wide_rows > pending->lookup_cap)
    pending->lookup_cap = wide_rows;
  // A sampled copy can skip the neural head only after an accepted copy
  // established its source and a full sampled match still holds. New or
  // short matches retain the neural proposal: replacing it based only on
  // shared syntax previously regressed an identical Pi code write by 9%.
  // DFlash2's drafts are cheap and good: once the request's copies mostly
  // fail (copy_trust_), a new 12..23-token match no longer displaces them
  // (thinking-heavy copy prompts +5.5%; resumed copies keep their rule).
  if (AppendLookup(*pending, stop_at_eos, 3, sampled,
                   d2 && copy_trust_ < 0.5F)) {
    return defer_head || (d2 && !dmtp) || DraftCatchUp(anchor, false, error_msg);
  }
  pending->lookup_cap = std::min(pending->lookup_cap, cap);
  if (d2) {
    pending->d2 = true;
    pending->dmtp = dmtp;
    pending->gated = false;
    if (dmtp) {
      if (allow_subset && !SyncDraftVocab(error_msg))
        return false;
      pending->draft_subset =
          allow_subset && model_->draft_subset_ &&
          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
            return model_->InDraftSubset(token);
          });
    }
    model_->dflash_->Rebuild(exec.stream(), d2_);
    // A restored or reused context without drafter rows restarts it here.
    if (!Dflash2::Ready(d2_, base))
      d2_.first = d2_.valid = base;
    if (defer_head)
      return true;
    if (dmtp) {
      if (!DraftCatchUp(anchor, true, error_msg,
                        sampled ? &pending->candidates : nullptr,
                        pending->draft_subset)) {
        return false;
      }
      pending->draft = draft_token_;
      pending->draft_confidence = draft_confidence_;
      if (sampled) {
        AppendDraft(*pending);
        pending->d2_top[0] = pending->proposals.back().probability;
      } else {
        if (sampler.HasConstraint() || sampler.ForcedToken()) {
          if (!sampler.CanSelectArgmax(
                  static_cast<sampling::TokenId>(pending->draft), true)) {
            pending->width = pending->chain.size();
            pending->speculative = false;
            return true;
          }
        }
        pending->chain.push_back(pending->draft);
        pending->d2_top[0] = pending->draft_confidence;
      }
      pending->d2_drafts = 1;
      if ((stop_at_eos && model_->IsStopToken(pending->draft)) ||
          pending->width <= 2) {
        pending->width = pending->chain.size();
        pending->speculative = pending->chain.size() > 1;
        return true;
      }
    }
    Dflash2::Request rq = D2Request(*pending, sampler, anchor);
    if (dmtp) {
      rq.t1 = pending->draft;
      rq.t1_hidden = session_->mtp_t1_hidden();
      rq.n = std::min(static_cast<int>(pending->width) - 2, Dflash2::kMaxDraft - 1);
      rq.enable_ubtree = false;
    }
    const auto t_pr0 = EngProfOn() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    model_->dflash_->Propose(exec.stream(), std::span(&rq, 1));
    if (EngProfOn()) {
      g_last_propose_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_pr0).count();
    }
    ConstrainDflash2Drafts(rq, sampler);
    const auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    bool el_halted = false;
    double surv_mult = 1.0;
    if (session_) {
      el_halted = session_->echolock_halted();
      if (const auto* ad = model_->device_->loop_adapter();
          ad != nullptr && ad->echolock_mode >= 1 && !sampled) {
        const float sr = session_->echolock_sr_clean();
        const float cs = session_->echolock_exit_cos();
        if (sr < ad->echolock_tau_sr && cs >= ad->echolock_tau_cos) {
          surv_mult = 1.02;
        } else if (sr > 0.45f) {
          surv_mult = 0.92;
        }
      }
    }
    const double tscale = model_->DflashTargetScale(
        el_halted && model_->device_->loop_adapter() != nullptr &&
        model_->device_->loop_adapter()->echolock_mode >= 2);
    int w = 0;
    if (rq.enable_ubtree && !rq.constrained) {
      static const int fixed_tree_w = [] {
        const char* env = std::getenv("GUFO_D2_FIXED_WIDTH");
        return env != nullptr ? std::atoi(env) : -1;
      }();
      if (fixed_tree_w >= 0) {
        w = std::min(rq.n, fixed_tree_w);
      } else {
        double node_surv[8] = {1.0};
        double rem_surv[8] = {1.0};
        int child_seen[8] = {0};
        int sib_rows = 0;
        double expect = 1.0;
        const double d_ms = Dflash2Costs::Draft(1);
        double best_rate = 1.0 / (d_ms + Dflash2Costs::Verify(1, base, 1, tscale));
        for (int m = 1; m <= rq.n; ++m) {
          const int par = rq.tree_parents[m - 1];
          if (par < 0 || par >= m || node_surv[par] <= 0.0) {
            if (sampled) break;
            continue;
          }
          const bool is_first_child = (child_seen[par] == 0);
          child_seen[par] += 1;
          if (!is_first_child) sib_rows += 1;
          if (sampled) {
            // Strictly pre-draw survival + online calibrated sibling acceptance + zero-lookahead!
            const double ep = std::clamp(
                (is_first_child ? cal.Estimate(rq.top[m - 1])
                                : d2_cal_sib_.Estimate(rq.top[m - 1])) *
                    surv_mult,
                0.01, 0.995);
            const double base_s = is_first_child ? node_surv[par] : rem_surv[par];
            node_surv[m] = base_s * ep;
            rem_surv[m] = node_surv[m];
            rem_surv[par] = base_s * (1.0 - ep);
          } else {
            const double ep =
                std::clamp(cal.Estimate(rq.top[m - 1]) * surv_mult, 0.01, 0.999);
            node_surv[m] = node_surv[par] * ep;
          }
          expect += node_surv[m];
          const double v_ms =
              Dflash2Costs::VerifyTree(m + 1, sib_rows, base, tscale);
          const double rate = expect / (d_ms + v_ms);
          if (rate > best_rate) {
            best_rate = rate;
            w = m;
          } else if (sampled) {
            // Strict stopping rule: guarantees 0.000% lookahead bias!
            break;
          }
          if (!sampled && stop_at_eos && model_->IsStopToken(rq.tokens[m - 1])) {
            node_surv[m] = 0.0;
          }
        }
      }
    } else if (dmtp) {
      static const int fixed_dmtp_w = [] {
        const char* env = std::getenv("GUFO_D2_FIXED_WIDTH");
        return env != nullptr ? std::atoi(env) : -1;
      }();
      if (fixed_dmtp_w >= 0) {
        w = std::min(rq.n, std::max(0, fixed_dmtp_w - 1));
      } else {
        std::array<float, Dflash2::kMaxDraft> joint_top{};
        joint_top[0] = pending->d2_top[0];
        for (int j = 0; j < rq.n; ++j)
          joint_top[1 + j] = rq.top[j];
        // DMTP pays both native MTP catch-up (~2.5ms) and 5-layer HC draft (~2.6ms).
        const double dmtp_draft_ms = Dflash2Costs::Draft(1) + 3.75;
        const int total_w = ChooseDflash2Width(
            joint_top.data(), 1 + rq.n, cal, base, dmtp_draft_ms,
            !sampled, tscale, surv_mult);
        w = std::clamp(total_w - 1, 0, rq.n);
      }
    } else {
      w = ChooseDflash2Width(rq.top.data(), rq.n, cal, base,
                             Dflash2Costs::Draft(1), !sampled,
                             tscale, surv_mult);
    }
    D2Append(*pending, rq, w, stop_at_eos);
    return true;
  }
  if (allow_subset && !SyncDraftVocab(error_msg))
    return false;
  pending->draft_subset = allow_subset && model_->draft_subset_ &&
                          draft_vocab_.Fits(anchor, [&](std::int32_t token) {
                            return model_->InDraftSubset(token);
                          });
  // Wider verification slowed short resumed replies in matched controls.
  // Keep the established costs within two blocks of the remaining budget.
  // Full target rows (for example, active tool constraints) also keep their
  // original costs; the smaller-head curve does not price their transfers.
  // The confidence gate already sets the chain length, so the curve only
  // prices the controller's AR backoff (FinishDecode).
  pending->sampled_subset_cost =
      sampled && gpu_verification && pending->draft_subset &&
      std::min(max_tokens, room) > 2 * exec.max_speculative();
  const bool trim_last = !defer_head && !batch_drafts && occupancy <= 1 &&
      !sampled && gpu_greedy && !sampler.HasConstraint() &&
      !d2 && !dmtp && tokens_.size()<4096;
  if (trim_last) pending->gate = 0.85F;
  if (!defer_head && !DraftCatchUp(anchor, true, error_msg,
                                   sampled ? &pending->candidates : nullptr,
                                   pending->draft_subset)) {
    return false;
  }
  pending->draft = draft_token_;
  pending->draft_confidence = draft_confidence_;
  if (!defer_head) {
    while (pending->chain.size() < pending->width) {
      AppendDraft(*pending);
      if (stop_at_eos && model_->IsStopToken(pending->chain.back())) {
        pending->width = pending->chain.size();
        break;
      }
      if (AppendLookup(*pending, stop_at_eos)) {
        break;
      }
      if (GateStops(*pending)) {
        // The anchor has already been replayed through MTP. If the
        // only tentative proposal is removed, use ordinary target decode.
        if (trim_last && pending->draft_confidence < 0.50F) {
          pending->chain.pop_back();
          pending->speculative = pending->chain.size()>1;
        }
        pending->width = pending->chain.size();
        break;
      }
      if (pending->chain.size() < pending->width &&
          !exec.MtpForward(
              *session_, std::span<const std::int32_t>(&pending->draft, 1), -1,
              {.token = sampled ? nullptr : &pending->draft,
               .confidence = &pending->draft_confidence,
               .candidates = sampled ? &pending->candidates : nullptr,
               .draft_subset = pending->draft_subset},
              error_msg)) {
        return false;
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    cached_frontier_.Clear();
    draft_length_.ObserveArToken();
    D2Commit(false, base, 1, pending.batch_offset);
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  const bool igv_greedy =
      pending.in_graph_verify == rocm::Executor::InGraphVerify::kGreedy;
  const bool igv_sampled =
      pending.in_graph_verify == rocm::Executor::InGraphVerify::kSampled;
  std::array<rocm::ArgmaxCandidate, rocm::Executor::kWideRows - 1> greedy{};
  std::array<rocm::ArgmaxCandidate, 8> igv_greedy_all{};
  if (igv_greedy) {
    const auto res = exec.InGraphGreedyResults(k);
    for (std::uint32_t r = 0; r < k; ++r) {
      igv_greedy_all[r] = res[r];
      if (r + 1 < k) greedy[r] = res[r];
    }
  } else if (gpu_greedy &&
             !exec.GreedyMtpPredictions(
                 std::span(greedy).first(k - 1), sampler,
                 std::span(chain).subspan(1), error_msg,
                 pending.is_tree ? pending.tree_parents.data() : nullptr)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  std::optional<std::int32_t> stop_token;
  bool cpu_rows = false;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                          vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    cpu_rows = true;
    return true;
  };
  std::array<std::span<const sampling::LogitCandidate>,
             rocm::Executor::kWideRows - 1>
      candidates{};
  if (gpu_verification && !gpu_greedy) {
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (igv_sampled && !sampler.NeedsConstraintMask() &&
        !sampler.ForcedToken() && rocm::Executor::CanCompactMtpVerification(sampler)) {
      for (std::uint32_t r = 0; r + 1 < k; ++r) {
        candidates[r] = exec.InGraphSampledRow(r);
      }
    } else if (!rocm::Executor::CanCompactMtpVerification(sampler) ||
               (k > exec.max_speculative() &&
                !rocm::Executor::CanCompactWideVerification(sampler, k))) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(
                   std::span(candidates).first(k - 1), sampler,
                   std::span(chain).subspan(1), error_msg,
                   pending.is_tree ? pending.tree_parents.data() : nullptr)) {
      return false;
    }
  }
  std::vector<std::uint32_t> tree_win_rows;
  if (sampled && pending.is_tree) {
    auto eval_target_at =
        [&](std::uint32_t row_idx) -> std::optional<sampling::SamplingDistribution> {
      if (gpu_verification && !cpu_rows) {
        auto compact = sampler.TryDistributionFromCandidates(
            candidates[row_idx], kMtpCandidates);
        if (compact) return compact;
        verify_logits_.resize(
            std::max<std::size_t>(exec.max_speculative(), k) * vocab);
        auto row = std::span(verify_logits_).subspan(row_idx * vocab, vocab);
        if (!exec.ReadVerificationRows(row_idx, row, error_msg))
          return std::nullopt;
        return sampler.Distribution(std::span<const float>(row));
      }
      return sampler.Distribution(
          std::span<const float>(verify_logits_).subspan(row_idx * vocab, vocab));
    };

    tree_win_rows.reserve(k);
    tree_win_rows.push_back(0);
    std::uint32_t cur = 0;
    while (cur + 1 < k) {
      std::uint32_t children[8]{};
      std::uint32_t n_ch = 0;
      for (std::uint32_t ch = cur + 1; ch < k; ++ch) {
        if (pending.tree_parents[ch] == cur) {
          children[n_ch++] = ch;
        }
      }
      if (n_ch == 0) break;

      auto dist_opt = eval_target_at(cur);
      if (!dist_opt) return false;
      sampling::SamplingDistribution cur_dist = std::move(*dist_opt);

      bool accepted_any = false;
      bool emitted_corr = false;
      for (std::uint32_t ci = 0; ci < n_ch; ++ci) {
        const std::uint32_t ch = children[ci];
        const auto& prop = proposals[ch - 1];
        if (prop.size == 0 || prop.size > kMtpCandidates ||
            prop.token >= vocab || !std::isfinite(prop.probability) ||
            prop.probability <= 0.0f || prop.probability > 1.0f) {
          AssignError(error_msg, "invalid UBTree sampled proposal");
          return false;
        }
        if (sampler.Uniform() * static_cast<double>(prop.probability) <
            cur_dist.probability(prop.token)) {
          accepted_any = true;
          if (is_stop(chain[ch])) {
            stop_token = chain[ch];
            result->stop = true;
          } else {
            sampler.Accept(static_cast<sampling::TokenId>(chain[ch]));
            tree_win_rows.push_back(ch);
            cur = ch;
          }
          break;
        }
        if (ci + 1 == n_ch) {
          const auto token = static_cast<std::int32_t>(cur_dist.SampleResidual(
              std::span(prop.ids).first(prop.size),
              std::span(prop.probabilities).first(prop.size),
              sampler.mutable_rng_state()));
          if (is_stop(token)) {
            stop_token = token;
            result->stop = true;
          } else {
            correction = token;
          }
          emitted_corr = true;
          break;
        }
        std::vector<sampling::Probability> res_entries;
        res_entries.reserve(cur_dist.entries().size());
        double res_sum = 0.0;
        for (const auto& e : cur_dist.entries()) {
          double qv = 0.0;
          for (std::size_t q_i = 0; q_i < prop.size; ++q_i) {
            if (prop.ids[q_i] == e.token) {
              qv += static_cast<double>(prop.probabilities[q_i]);
            }
          }
          const double diff = e.value - qv;
          if (diff > 0.0) {
            res_entries.push_back({e.token, diff});
            res_sum += diff;
          }
        }
        if (res_entries.empty() || !(res_sum > 0.0)) {
          const auto token = static_cast<std::int32_t>(
              cur_dist.Sample(sampler.mutable_rng_state()));
          if (is_stop(token)) {
            stop_token = token;
            result->stop = true;
          } else {
            correction = token;
          }
          emitted_corr = true;
          break;
        }
        cur_dist = sampling::SamplingDistribution(std::move(res_entries));
      }
      if (!accepted_any || result->stop || emitted_corr) break;
    }
    keep = static_cast<std::uint32_t>(tree_win_rows.size());
    const bool copy_vlog_sampled =
        !(igv_sampled && gpu_verification && !cpu_rows && !result->stop &&
          !sampler.config().logprobs && !sampler.NeedsConstraintMask() &&
          !sampler.ForcedToken());
    if (!exec.CommitTreePath(*session_, tree_win_rows, k, error_msg,
                             copy_vlog_sampled)) {
      return false;
    }
  } else if (sampled) {
    // Target rows are evaluated with the draft prefix accepted on a copy.
    auto walk = sampler;
    const auto target =
        [&](std::size_t i) -> std::optional<sampling::SamplingDistribution> {
      if (i > 0)
        walk.Accept(static_cast<sampling::TokenId>(chain[i]));
      if (gpu_verification && !cpu_rows) {
        auto compact =
            walk.TryDistributionFromCandidates(candidates[i], kMtpCandidates);
        if (compact)
          return compact;
        verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                              vocab);
        auto row = std::span(verify_logits_).subspan(i * vocab, vocab);
        if (!exec.ReadVerificationRows(static_cast<std::uint32_t>(i), row,
                                       error_msg))
          return std::nullopt;
        return walk.Distribution(std::span<const float>(row));
      }
      return walk.Distribution(
          std::span<const float>(verify_logits_).subspan(i * vocab, vocab));
    };
    const auto verified = VerifyMtpBlock(
        vocab, std::span(proposals).first(k - 1), sampler, target);
    if (!verified)
      return false;
    for (std::size_t j = 1; j <= verified->accepted; ++j) {
      if (is_stop(chain[j])) {
        stop_token = chain[j];
        result->stop = true;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(chain[j]));
      ++keep;
    }
    if (!result->stop && verified->residual) {
      const auto token = static_cast<std::int32_t>(*verified->residual);
      if (is_stop(token)) {
        stop_token = token;
        result->stop = true;
      } else {
        correction = token;
      }
    }
  }
  if (pending.is_tree && !sampled) {
    tree_win_rows.reserve(k);
    tree_win_rows.push_back(0);
    std::uint32_t cur = 0;
    while (cur + 1 < k) {
      std::int32_t pred_tok = -1;
      if (gpu_greedy && !cpu_rows) {
        const auto& prediction = greedy[cur];
        if (!std::isfinite(prediction.value)) {
          AssignError(error_msg, "logit distribution contains no finite values");
          return false;
        }
        if (!sampler.CanSelectArgmax(prediction.index, /*penalties_applied=*/true)) {
          if (!download_remaining(0))
            return false;
          continue;
        }
        pred_tok = prediction.index;
      } else {
        auto copy_s = sampler;
        pred_tok = static_cast<std::int32_t>(copy_s.Sample(
            std::span<const float>(verify_logits_).subspan(cur * vocab, vocab)));
      }
      if (is_stop(pred_tok)) {
        stop_token = pred_tok;
        result->stop = true;
        break;
      }
      std::uint32_t matched_ch = 0;
      for (std::uint32_t ch = cur + 1; ch < k; ++ch) {
        if (pending.tree_parents[ch] == cur && chain[ch] == pred_tok) {
          matched_ch = ch;
          break;
        }
      }
      if (matched_ch == 0) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(pred_tok));
      tree_win_rows.push_back(matched_ch);
      cur = matched_ch;
    }
    keep = static_cast<std::uint32_t>(tree_win_rows.size());
    const bool copy_vlog_greedy =
        !(igv_greedy && gpu_verification && !cpu_rows && !result->stop &&
          !sampler.config().logprobs && !sampler.HasConstraint());
    if (!exec.CommitTreePath(*session_, tree_win_rows, k, error_msg,
                             copy_vlog_greedy)) {
      return false;
    }
  }
  while (!pending.is_tree && !sampled && keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        if (!download_remaining(keep - 1))
          return false;
        continue;
      }
      if (is_stop(prediction.index)) {
        stop_token = prediction.index;
        result->stop = true;
        break;
      }
      if (prediction.index != chain[keep]) {
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(prediction.index));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      if (result->stop && sampler.config().logprobs) {
        auto copy = sampler;
        stop_token = static_cast<std::int32_t>(
            copy.Sample(std::span<const float>(verify_logits_)
                            .subspan((keep - 1) * vocab, vocab)));
      }
      break;
    }
    ++keep;
  }
  if (sampler.config().logprobs) {
    const auto rows = keep - 1 + (stop_token ? 1 : 0);
    std::vector<float> raw(rows * vocab);
    if (rows && !exec.ReadVerificationRows(0, raw, error_msg))
      return false;
    for (std::uint32_t i = 1; i < keep; ++i) {
      const std::int32_t kept_tok = pending.is_tree ? chain[tree_win_rows[i]] : chain[i];
      result->logprobs.push_back(*sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((i - 1) * vocab, vocab), kept_tok,
          sampler.config().logprobs));
    }
    if (stop_token)
      result->terminal_logprobs = sampling::CollectLogprobs(
          std::span<const float>(raw).subspan((keep - 1) * vocab, vocab),
          *stop_token, sampler.config().logprobs);
  }
  D2Commit(false, base, keep, pending.batch_offset);
  const std::uint32_t win_row =
      (pending.is_tree && !tree_win_rows.empty()) ? tree_win_rows[keep - 1]
                                                  : (keep - 1);
  const bool defer_frontier =
      gpu_verification && !cpu_rows && !result->stop &&
      !sampler.config().logprobs &&
      ((igv_greedy && !sampler.HasConstraint()) ||
       (igv_sampled && !sampler.NeedsConstraintMask() &&
        !sampler.ForcedToken()));
  if (defer_frontier) {
    cached_frontier_.Clear();
    cached_frontier_.valid = true;
    cached_frontier_.gpu_row = win_row;
    cached_frontier_.logits_gen = exec.logits_gen();
    cached_frontier_.logits_deferred = true;
    if (igv_greedy) {
      cached_frontier_.is_greedy = true;
      cached_frontier_.greedy_value = igv_greedy_all[win_row].value;
      cached_frontier_.greedy_index = igv_greedy_all[win_row].index;
    } else {
      cached_frontier_.is_greedy = false;
      const auto f_cands = exec.InGraphSampledRow(win_row);
      const auto cnt =
          std::min<std::size_t>(f_cands.size(), cached_frontier_.candidates.size());
      std::copy_n(f_cands.data(), cnt, cached_frontier_.candidates.data());
      cached_frontier_.candidate_count = static_cast<std::uint32_t>(cnt);
    }
  } else {
    cached_frontier_.Clear();
  }
  if (!exec.Rollback(
          *session_, keep, error_msg,
          (gpu_verification && !cpu_rows && !defer_frontier) ? logits_.data()
                                                             : nullptr)) {
    return false;
  }
  if (pending.d2 && pending.is_tree && !tree_win_rows.empty()) {
    auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    for (std::size_t idx = 0; idx < tree_win_rows.size(); ++idx) {
      const std::uint32_t u = tree_win_rows[idx];
      if (u + 1 >= k || (idx + 1 == tree_win_rows.size() && result->stop))
        break;
      const std::uint32_t win_ch =
          (idx + 1 < tree_win_rows.size()) ? tree_win_rows[idx + 1] : 0;
      bool first_seen = false;
      for (std::uint32_t ch = u + 1; ch < k; ++ch) {
        if (pending.tree_parents[ch] != u) continue;
        const bool hit = (ch == win_ch);
        if (!first_seen) {
          cal.Observe(pending.tree_cond_p[ch], hit);
          first_seen = true;
          if (hit || !sampled) break;
        } else {
          // Sibling 0 rejected so residual sibling ch was actually tested!
          d2_cal_sib_.Observe(pending.tree_cond_p[ch], hit);
          if (hit) break;
        }
      }
    }
  } else if (pending.d2) {
    // Calibrate on the observed drafts: those kept and the first rejected.
    auto& cal = sampled ? d2_cal_sampled_ : d2_cal_;
    const std::uint32_t seen =
        std::min(pending.d2_drafts, keep - 1 + (result->stop ? 0 : 1));
    for (std::uint32_t j = 0; j < seen; ++j)
      cal.Observe(pending.d2_top[j], j + 1 < keep);
  }
  if (!gpu_verification || cpu_rows) {
    const std::size_t last_r =
        (pending.is_tree && !tree_win_rows.empty()) ? tree_win_rows[keep - 1] : (keep - 1);
    std::copy_n(verify_logits_.data() + last_r * vocab, vocab,
                logits_.begin());
  }
  hidden_base_ = base;
  if (pending.is_tree && !tree_win_rows.empty()) {
    result->tokens.clear();
    result->tokens.reserve(keep);
    for (std::uint32_t r = 0; r < keep; ++r) {
      const std::int32_t tok = chain[tree_win_rows[r]];
      tokens_.push_back(tok);
      result->tokens.push_back(tok);
    }
  } else {
    tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
    result->tokens.assign(chain.begin(), chain.begin() + keep);
  }
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.small_head_cycles += pending.draft_subset;
  // Copied proposals trail the MTP drafts. After a fully accepted MTP part,
  // the length controller also counts the accepted copied tokens as accepted
  // drafts: a copy that ended drafting early would otherwise make a perfect
  // chain look short, and the controller would probe shallower afterwards. A
  // rejected copy says nothing about the MTP head, so it is not a failure.
  const std::uint32_t mtp_drafts = k - 1 - pending.lookup;
  const std::uint32_t mtp_accepted = std::min(keep - 1, mtp_drafts);
  stats_.lookup += pending.lookup;
  stats_.lookup_accepted += keep - 1 - mtp_accepted;
  if (pending.lookup != 0) {
    (pending.lookup_view ? view_lookup_ : lookup_)
        .Observe(pending.lookup_start, pending.lookup, keep - 1 - mtp_accepted);
    if (mtp_accepted == mtp_drafts)  // the copy was reached
      copy_trust_ = 0.7F * copy_trust_ +
                    0.3F * static_cast<float>(keep - 1 - mtp_accepted) /
                        static_cast<float>(pending.lookup);
    // Only a copy-only cycle that may verify wide sets the width
    // (PrepareDecode): two whole copies in a row at the current width
    // double it, and any rejected copy returns it to the ordinary width.
    if (mtp_drafts == 0 && pending.wide) {
      const auto width = std::max(copy_rows_, exec.max_speculative());
      if (keep < k) {
        copy_rows_ = exec.max_speculative();
        copy_streak_ = 0;
      } else if (k >= width && ++copy_streak_ >= 2) {
        copy_rows_ = std::min(
            2 * width, std::max(exec.max_copy_rows(), exec.max_speculative()));
        copy_streak_ = 0;
      }
    }
  }
  const bool mtp_all = mtp_accepted == mtp_drafts;
  const std::uint32_t observed = mtp_all ? keep - 1 : mtp_accepted;
  // A target stop ends the request; it does not classify the remaining
  // proposals as failed predictions.
  draft_length_.Observe(observed,
                        result->stop || mtp_all ? observed : mtp_drafts, base,
                        pending.policy_concurrency, pending.sampled_subset_cost,
                        pending.planned_greedy);

  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  if (MtpEnabled())
    exec.MtpRewind(*session_, base);
  if (MtpEnabled() && keep > exec.max_speculative()) {
    // Snapshots and batched cycles keep at most max_speculative() hidden
    // rows. Catch the draft block up to the last kept row now (K/V only,
    // as for prompt rows) and keep that row's hidden.
    const std::vector<std::int32_t> replay(tokens_.begin() + base + 1,
                                           tokens_.begin() + base + keep);
    if (!exec.MtpForward(*session_, replay, 0, {.kv_only = true}, error_msg) ||
        !exec.KeepHiddenRow(*session_, keep - 1, error_msg))
      return false;
    hidden_base_ = base + keep - 1;
  }
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos,
                         std::uint32_t occupancy) {
  // Decoding means the wide passes are over: their scratch goes back to the
  // host before this step, as later passes run beside a decoder.
  model_->ReleaseWidePasses();
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  if (!PrepareDecode(request, &pending, error_msg, false, std::nullopt,
                     occupancy)) {
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    return true;
  }
  if (pending.lookup != 0)
    model_->batch_policy_.SkipCycle();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  auto& exec = *model_->executor_;
  if (D2Enabled())
    exec.ClearDflashFeatures(false);
  if (pending.chain.size() > exec.max_speculative()) {
    // A wide copy (PrepareDecode).
    if (!pending.gpu_verification)
      verify_logits_.resize(std::max(
          verify_logits_.size(), pending.chain.size() * model_->VocabSize()));
    if (!exec.ForwardWide(*session_, pending.chain, error_msg) ||
        !exec.SelectBatchLogits(
            0, static_cast<std::uint32_t>(pending.chain.size()),
            pending.gpu_verification ? nullptr : verify_logits_.data(),
            error_msg))
      return false;
  } else {
    static const bool ingraph_verify_enabled = [] {
      const char* e = std::getenv("GUFO_INGRAPH_VERIFY");
      return e != nullptr && std::string_view(e) != "0";
    }();
    rocm::Executor::InGraphVerify igv = rocm::Executor::InGraphVerify::kNone;
    if (ingraph_verify_enabled && pending.speculative &&
        pending.gpu_verification && pending.chain.size() <= 8 &&
        !sampler.config().penalties_enabled() && !sampler.ForcedToken() &&
        !sampler.config().logprobs) {
      if (pending.gpu_greedy &&
          exec.InGraphVerifyReady(rocm::Executor::InGraphVerify::kGreedy)) {
        igv = rocm::Executor::InGraphVerify::kGreedy;
      } else if (pending.sampled && !sampler.HasConstraint() &&
                 !sampler.NeedsConstraintMask() &&
                 sampler.config().top_k > 0 &&
                 std::size_t(sampler.config().top_k) <= kMtpCandidates &&
                 exec.InGraphVerifyReady(
                     rocm::Executor::InGraphVerify::kSampled)) {
        igv = rocm::Executor::InGraphVerify::kSampled;
      }
    }
    pending.in_graph_verify = igv;
    const auto t_f0 = EngProfOn() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!exec.Forward(
            *session_, pending.chain, pending.chain.size(), logits,
            pending.speculative ? rocm::Executor::ForwardMode::kVerify
                                : rocm::Executor::ForwardMode::kDecode,
            error_msg, {}, {}, igv)) {
      return false;
    }
    const auto t_f1 = EngProfOn() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const bool ok = FinishDecode(request, pending, error_msg);
    if (EngProfOn()) {
      const auto t_f2 = std::chrono::steady_clock::now();
      GetEngProf().Add(
          g_last_propose_us,
          std::chrono::duration<double, std::micro>(t_f1 - t_f0).count(),
          std::chrono::duration<double, std::micro>(t_f2 - t_f1).count());
      g_last_propose_us = 0.0;
    }
    valid_ = ok;
    return ok;
  }
  const bool ok = FinishDecode(request, pending, error_msg);
  valid_ = ok;
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<sampling::SamplerState::DrawState, 8> draws{};
  std::array<speculative::PromptLookup<>::State, 8> lookup_states{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
      lookup_states[i] = r.session->lookup_.Save();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
          session.lookup_.Restore(lookup_states[i]);
          session.ResetThinkCloseCache();
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  if (!requests.empty())
    requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  if (!requests.empty())
    requests.front().session->model_->ReleaseWidePasses();
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->DecodeStep(
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  bool clipped_by_tail = false;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(requests, [](const auto& r) {
        return r.session->MtpEnabled() && !r.session->D2Enabled();
      }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    const auto active = std::span(rows).first(requests.size());
    // A short cohort often ends up with a small verifier after the
    // per-token confidence gate. Do not interrupt every row for a peer
    // at EOS or an autoregressive timing probe in this context bin.
    // PrepareDecode still clips each proposal to the request's own cap.
    const bool use_ceiling = requests.size() >= 2 && requests.size() <= 4 &&
        batch_context < 4096 &&
        std::ranges::all_of(requests, [](const auto& r) {
          return r.sampler->config().temperature == 0.0F &&
                 !r.sampler->HasConstraint();
        });
    if (use_ceiling) {
      std::uint32_t longest = 0;
      for (const auto& row : active)
        longest = std::max(longest, row.budget);
      batch_drafts = std::min(longest, 5U);
      for (const auto& row : active)
        clipped_by_tail |= row.budget < *batch_drafts;
    } else {
      batch_drafts = policy.Choose(active, batch_context);
    }
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      if (!r.session->PrepareDecode(
              r, &pending[i], &r.outcome->error, true, batch_drafts,
              static_cast<std::uint32_t>(requests.size())))
        pending[i] = {};
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  std::vector<std::uint8_t> propose;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty()) {
      catchup.push_back({requests[i].session, pending[i].chain.front()});
      propose.push_back(pending[i].speculative &&
                        pending[i].chain.size() < pending[i].width);
    }
  }
  if (!DraftCatchUpBatch(catchup, error_msg, propose))
    return false;
  {
    std::vector<rocm::Executor::MtpHeadItem> dmtp_heads;
    std::vector<std::size_t> dmtp_idx;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.dmtp &&
          p.speculative && p.chain.size() == 1 && p.width >= 2) {
        dmtp_heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .confidence = p.sampled ? nullptr : &p.draft_confidence,
              .candidates = p.sampled ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
        dmtp_idx.push_back(i);
      }
    }
    if (!dmtp_heads.empty()) {
      if (!exec.MtpHeads(dmtp_heads, error_msg))
        return false;
      for (std::size_t i : dmtp_idx) {
        auto& p = pending[i];
        auto& session = *requests[i].session;
        AppendDraft(p);
        p.d2_top[0] = p.sampled ? p.proposals.back().probability
                                : p.draft_confidence;
        p.d2_drafts = 1;
        if ((requests[i].stop_at_eos && session.model_->IsStopToken(p.draft)) ||
            p.width <= 2) {
          p.width = p.chain.size();
        }
      }
    }
  }
  D2ProposeBatch(requests, pending);
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          !p.d2 && p.chain.size() < p.width) {
        heads.push_back(
            {requests[i].session->session_.get(),
             {.token = p.sampled ? nullptr : &p.draft,
              .confidence = p.sampled ? nullptr : &p.draft_confidence,
              .candidates = p.sampled ? &p.candidates : nullptr,
              .draft_subset = p.draft_subset}});
      }
    }
    if (heads.empty())
      break;
    if (!exec.MtpHeads(heads, error_msg))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.d2 || p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      auto& session = *requests[i].session;
      if (requests[i].stop_at_eos &&
          session.model_->IsStopToken(p.chain.back())) {
        p.width = p.chain.size();
        continue;
      }
      if (session.AppendLookup(p, requests[i].stop_at_eos))
        continue;
      if (GateStops(p)) {
        if (batch_drafts && !p.sampled &&
            p.draft_confidence < kMtpBatchDropProbability) {
          // Without proposals left the anchor decodes as an ordinary step;
          // the catch-up already wrote its predictor row.
          p.chain.pop_back();
          p.speculative = p.chain.size() > 1;
        }
        p.width = p.chain.size();
        continue;
      }
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!bodies.empty() && !exec.MtpForwardBatch(bodies, error_msg))
      return false;
  }
  // In an all-greedy cohort, full copies can widen verification far beyond
  // the neural planner's chosen shape and delay peers producing new text.
  // Keep full width when every active row copies. In a mixed cohort, bound
  // copies to half the verifier, or the already planned width if larger.
  // Only copied suffixes are trimmed; sampled proposal/RNG streams are fixed.
  const bool mixed_lookup =
      batch_drafts && std::ranges::any_of(pending, [](const auto& p) {
        return !p.chain.empty() && p.lookup == 0;
      });
  if (mixed_lookup) {
    for (auto& p : pending) {
      if (p.lookup == 0)
        continue;
      const auto cap =
          std::max<std::size_t>(1 + *batch_drafts, (p.lookup_cap + 1) / 2);
      if (p.chain.size() > cap) {
        p.lookup -= static_cast<std::uint32_t>(p.chain.size() - cap);
        p.chain.resize(cap);
        p.width = cap;
      }
    }
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  if (requests.front().session->D2Enabled())
    exec.ClearDflashFeatures(false);
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    p.batch_offset = row_offset;
    if (included)
      offset += p.chain.size();
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                 &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
    }
  }
  const bool used_lookup =
      std::ranges::any_of(pending, [](const auto& p) { return p.lookup != 0; });
  if (used_lookup || clipped_by_tail)
    policy.SkipCycle();
  if (!used_lookup && !clipped_by_tail && batch_drafts && items.size() == requests.size() &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  if (requests.front().session->D2Enabled())
    exec.ClearDflashFeatures(false);
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.cached_frontier_.Clear();
      session.D2Commit(false, session.tokens_.size(), 1,
                       static_cast<std::uint32_t>(i));
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace gufo::models::qwen4_35b_a3b
