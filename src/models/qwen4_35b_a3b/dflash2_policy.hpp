// Adaptive DFlash2 verification width for Qwen3.8 Flash-Next (host only).
//
// A cycle proposes up to seven tokens in one drafter pass (a fixed cost, about
// a tenth of a decode step), then verifies the anchor plus the first W of
// them in one target pass whose cost grows with W. The width maximises the
// expected emitted tokens per cost: the drafter's probability of its top
// candidate at each position, mapped through an acceptance calibration that
// keeps learning from the outcomes, gives the chance that a prefix survives.
// The costs are a fixed table, never request timings, so a seeded sampled
// request replays the same widths (MtpLengthController's rule). None of this
// changes a greedy token: verification is exact. A sampled width must also
// leave the distribution exact: whether a draft is verified may depend only
// on what was known before it was drawn (the earlier drafts and its
// position's distribution). Choosing by the drawn token's own probability,
// or looking past a draft at later positions (whose distributions follow
// from it), favours the drafter's likely tokens (exact enumeration: up to 5%
// total variation on a three-token toy), so sampled widths stop at the first
// width that does not pay.
#pragma once

#include <algorithm>
#include <string_view>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "src/models/qwen4_35b_a3b/dflash2.hpp"

namespace gufo::models::qwen4_35b_a3b {

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior. Tenths below 0.9, then bins by how close to 1.
class Dflash2Calibration {
public:
  static constexpr std::size_t kBins = 14;
  /// Priors measured on this drafter with every draft verified (8 chat
  /// prompts x 400 tokens and 4 three-turn conversations, greedy; the same
  /// prompts at the default sampling, seeds 100..400 and block verification,
  /// 3,363 cycles, smoothed to rise with the bin). Sampled positions are
  /// binned by their top candidate's probability; at the default top-p most
  /// of them are a single candidate (the last bin, 96% kept).
  explicit Dflash2Calibration(bool sampled = false)
      : Dflash2Calibration(
            sampled ? std::array<double, kBins>{0.26, 0.26, 0.38, 0.43, 0.47,
                                                0.49, 0.55, 0.60, 0.64, 0.68,
                                                0.69, 0.70, 0.80, 0.96}
                    : std::array<double, kBins>{0.10, 0.34, 0.19, 0.30, 0.39,
                                                0.50, 0.54, 0.62, 0.71, 0.85,
                                                0.89, 0.93, 0.96, 0.99}) {}
  explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p != p)  // NaN: the lowest bin
      p = 0.f;
    if (p < 0.9f)
      return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

/// Cycle costs in milliseconds (gfx1151, Q4 target), measured with HTTP
/// decode at short context (2026-12-01): a verification pass over `rows`
/// rows of `sessions` sessions, and the drafter's pass over the sessions'
/// blocks. A session's one-row step is an ordinary decode; each further row
/// adds the experts it routes to (fewer new ones as the union fills). Context
/// costs little (GDN layers and sparse attention): at 30K tokens one session's
/// pass takes about 1 ms more at any width, four sessions' a few ms. Fixed,
/// never request timings: a seeded sampled request replays the same widths.
struct Dflash2Costs {
  static constexpr int kMaxRows = 64;
  [[nodiscard]] static double Verify(int rows, std::uint32_t context = 0,
                                     int sessions = 1,
                                     double target_scale = 1.0) {
    // Measured on Stock Qwen4-35B-A3B 40L (gfx1151, UD-Q4_K_XL, 2026-12-06):
    // Convex MoE curve: M=2..4 adds ~2.2ms/row, M=4..6 adds ~2.7ms/row, M=6..8 adds ~3.6ms/row.
    static constexpr std::array<double, 9> kOneLinux{
        0.0, 18.3, 21.0, 23.2, 25.4, 28.0, 30.8, 34.3, 38.0};
    // Measured on nova01 Windows (gfx1151, LPDDR5X-7500, PLE_VRAM=1, 2026-12-07):
    static constexpr std::array<double, 9> kOneNova01{
        0.0, 18.6, 20.8, 22.8, 24.5, 26.3, 28.2, 29.7, 31.3};
    static const bool use_nova01_cost = [] {
      const char* e = std::getenv("GUFO_D2_COST_PROFILE");
      return e != nullptr && std::string_view(e) == "nova01";
    }();
    const auto& kOne = use_nova01_cost ? kOneNova01 : kOneLinux;
    static constexpr std::array<double, 9> kBase{0.0,  18.3, 26.5, 31.0, 37.5,
                                                 44.0, 49.5, 54.5, 56.0};
    sessions = std::clamp(sessions, 1, 8);
    rows = std::max(rows, sessions);
    double ms;
    if (sessions == 1 && rows <= 8) {
      ms = kOne[rows];
    } else {
      const double slope = sessions <= 3 ? 3.1 : sessions == 4 ? 2.9 : 2.7;
      ms = kBase[sessions] + slope * (rows - sessions);
    }
    const double k = std::min<double>(context, 262144) / 4096.0;
    ms += k * (0.22 * sessions + 0.015 * (rows - sessions));
    if (target_scale <= 1.001) return ms;
    // On looped passes, Core weights are hot in MALL/L2 from Pass 0,
    // so marginal draft rows add smaller incremental latency than 1-row base!
    const double base_one = sessions == 1 ? kOne[1] : kBase[sessions];
    const double slope_scale = 1.0 + 0.35 * (target_scale - 1.0);
    return base_one * target_scale + (ms - base_one) * slope_scale;
  }
  /// Tree verification cost: sibling branches at the same position share
  /// hidden state & MoE experts (~25% cheaper marginal MoE cost than a new depth).
  [[nodiscard]] static double VerifyTree(int total_rows, int sibling_rows,
                                         std::uint32_t context = 0,
                                         double target_scale = 1.0) {
    const double eff = std::max(1.0, static_cast<double>(total_rows) -
                                         0.25 * static_cast<double>(sibling_rows));
    const int lo = std::clamp(static_cast<int>(eff), 1, 8);
    const int hi = std::min(8, lo + 1);
    const double frac = eff - static_cast<double>(lo);
    const double c_lo = Verify(lo, context, 1, target_scale);
    const double c_hi = Verify(hi, context, 1, target_scale);
    return c_lo + frac * (c_hi - c_lo);
  }
  [[nodiscard]] static double Draft(int sessions) {
    return 1.35 + 0.40 * (std::max(sessions, 1) - 1);
  }
};

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// position's top-candidate probability: argmax over W of E[emitted] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W + 1). Without `lookahead` (sampled drafts) the first W
/// whose successor does not raise the rate ends the search, so draft W + 1
/// is kept or dropped by p[0..W] alone.
[[nodiscard]] inline int ChooseDflash2Width(const float* p, int n,
                                            const Dflash2Calibration& cal,
                                            std::uint32_t context,
                                            double draft_ms, bool lookahead,
                                            double target_scale = 1.0,
                                            double survival_mult = 1.0) {
  static const int fixed_width = [] {
    const char* env = std::getenv("GUFO_D2_FIXED_WIDTH");
    return env != nullptr ? std::atoi(env) : -1;
  }();
  if (fixed_width >= 0) {
    return std::min(n, fixed_width);
  }
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate =
      1 / (draft_ms + Dflash2Costs::Verify(1, context, 1, target_scale));
  for (int w = 1; w <= n; ++w) {
    survive *= std::clamp(cal.Estimate(p[w - 1]) * survival_mult, 0.01, 0.999);
    expect += survive;
    const double rate = expect /
        (draft_ms + Dflash2Costs::Verify(w + 1, context, 1, target_scale));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// Widths of a batched cycle (several sessions in one verification pass):
/// rows go one at a time to the session whose next draft is the most likely
/// to survive, and the row count that maximises E[emitted] / (draft +
/// Verify(rows)) is kept. `fixed_rows` rows of `fixed_sessions` other
/// sessions share the pass (each counted as one emitted token). Without
/// `lookahead` (a sampled session takes part) the first row that does not
/// raise the rate ends the search, as in ChooseDflash2Width.
inline void ChooseDflash2BatchWidths(int sessions, const float* const* p,
                                     const int* n,
                                     const Dflash2Calibration* const* cal,
                                     std::uint32_t context, double draft_ms,
                                     bool lookahead, int* w, int fixed_rows = 0,
                                     int fixed_sessions = 0,
                                     double target_scale = 1.0) {
  static const int fixed_batch_width = [] {
    const char* env = std::getenv("GUFO_D2_FIXED_WIDTH");
    return env != nullptr ? std::atoi(env) : -1;
  }();
  if (fixed_batch_width >= 0) {
    for (int i = 0; i < sessions; ++i) {
      w[i] = std::min(n[i], fixed_batch_width);
    }
    return;
  }
  const int all = sessions + fixed_sessions;
  std::array<double, 8> survive{};
  std::array<int, 8> at{};
  std::array<int, Dflash2Costs::kMaxRows + 1> order{};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = sessions + fixed_rows;
  double expect = sessions + fixed_rows;
  double best_rate = expect /
      (draft_ms + Dflash2Costs::Verify(rows, context, all, target_scale));
  int best_rows = rows;
  while (rows < Dflash2Costs::kMaxRows) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i])
        continue;
      const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
      if (pick < 0 || g > gain) {
        pick = i;
        gain = g;
      }
    }
    if (pick < 0)
      break;
    survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
    ++at[pick];
    order[rows] = pick;
    ++rows;
    expect += gain;
    const double rate = expect /
        (draft_ms + Dflash2Costs::Verify(rows, context, all, target_scale));
    if (rate > best_rate) {
      best_rate = rate;
      best_rows = rows;
    } else if (!lookahead) {
      break;
    }
  }
  for (int r = sessions + fixed_rows; r < best_rows; ++r)
    ++w[order[r]];
}

/// Fits a DFlash2 block to a grammar (tool calls, JSON): the target only
/// emits tokens the grammar admits, so a refused draft is a certain
/// rejection. `grammar` (Allows(token), Accept(token)) is in its state after
/// the anchor. Each position's proposal becomes the drafter's candidates the
/// grammar admits, renormalized; the block ends before a position that admits
/// none.
///
/// Greedy: a refused draft becomes the most likely admitted candidate, and
/// each draft's confidence is its share of the admitted mass (what the width
/// policy prices). The later drafts keep their picks; the target verifies
/// every one.
/// Sampled: a draft the grammar admits stays (its proposal is the admitted
/// mass, renormalized). A refused draft is redrawn from that proposal with an
/// independent uniform, and the block ends after it: the drafter chose the
/// later positions after the refused candidate. The draft then follows the
/// renormalized proposal exactly, and the block ends with probability equal
/// to the refused mass, whichever draft is drawn: widths stay a stopping
/// rule. A draft's top probability, which the width uses, is the
/// renormalized proposal's, known before the draw.
template<typename Grammar>
void FitDflash2Block(Dflash2::Request& rq, Grammar& grammar) {
  constexpr std::uint32_t kUnits = 1U << 24;
  for (int j = 0; j < rq.n; ++j) {
    const auto& ids = rq.ids[j];
    auto& mass = rq.mass[j];
    std::array<bool, Dflash2::kTopK> admitted{};
    std::uint64_t kept = 0;
    bool refused = false;
    int drawn = -1;
    // Most likely candidates first. Greedy only prices its drafts: once its
    // draft is admitted and the checked candidates hold 63/64 of the mass,
    // the rest count as admitted, unchecked and never drafted (a lazy grammar
    // that admits everything costs one check). A refused draft checks them
    // all: its replacement must be one the grammar admits.
    std::array<int, Dflash2::kTopK> order{};
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      order[c] = c;
      if (ids[c] == rq.tokens[j] && drawn < 0)
        drawn = c;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return mass[a] > mass[b]; });
    std::uint64_t checked = 0;
    bool drawn_checked = false;
    for (const int c : order) {
      if (mass[c] == 0)
        break;
      if (!rq.sampled && drawn_checked && checked >= kUnits - kUnits / 64) {
        admitted[c] = true;
      } else {
        admitted[c] = grammar.Allows(ids[c]);
        checked += mass[c];
        drawn_checked = drawn_checked || (c == drawn && admitted[c]);
      }
      if (admitted[c])
        kept += mass[c];
      else
        refused = true;
    }
    const bool drawn_admitted =
        drawn >= 0 ? admitted[drawn] ||
                         (mass[drawn] == 0 && grammar.Allows(rq.tokens[j]))
                   : grammar.Allows(rq.tokens[j]);
    if (!refused && drawn_admitted) {
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    if (kept == 0) {
      rq.n = j;
      return;
    }
    // the admitted mass as a proposal: the kernel's rule (floored shares,
    // the remainder to the best candidate)
    std::array<std::uint32_t, Dflash2::kTopK> share{};
    std::uint32_t total = 0;
    int best = -1;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      if (!admitted[c])
        continue;
      share[c] =
          static_cast<std::uint32_t>(std::uint64_t{mass[c]} * kUnits / kept);
      total += share[c];
      if (best < 0 || mass[c] > mass[best])
        best = c;
    }
    share[best] += kUnits - total;
    const float top =
        static_cast<float>(*std::max_element(share.begin(), share.end())) /
        static_cast<float>(kUnits);
    if (!rq.sampled) {
      const int pick = drawn_admitted && drawn >= 0 ? drawn : best;
      if (!drawn_admitted)
        rq.tokens[j] = ids[pick];
      rq.confidence[j] = rq.top[j] =
          static_cast<float>(share[pick]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    mass = share;
    rq.top[j] = top;
    if (drawn_admitted && drawn >= 0) {
      rq.confidence[j] =
          static_cast<float>(share[drawn]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    const std::uint32_t draw = std::min(
        static_cast<std::uint32_t>(rq.redraw[j] * static_cast<float>(kUnits)),
        kUnits - 1);
    std::uint32_t run = 0;
    int pick = best;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      run += share[c];
      if (draw < run) {
        pick = c;
        break;
      }
    }
    rq.tokens[j] = ids[pick];
    rq.confidence[j] =
        static_cast<float>(share[pick]) / static_cast<float>(kUnits);
    rq.n = j + 1;
    return;
  }
}

}  // namespace gufo::models::qwen4_35b_a3b
