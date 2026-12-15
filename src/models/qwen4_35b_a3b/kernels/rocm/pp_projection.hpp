// Internal gfx1151 prefill kernels. Included after the normal ROCm kernels.
#include <hipblaslt/hipblaslt.h>

#include <string_view>

#include "src/models/qwen4_35b_a3b/kernels/rocm/pp_tiles.hpp"
namespace gufo::models::qwen4_35b_a3b::rocm::pp {
namespace detail {
inline bool IsLegacyBlasLt100401() {
  static const bool matched = []() {
    hipblasLtHandle_t probe = nullptr;
    if (hipblasLtCreate(&probe) != HIPBLAS_STATUS_SUCCESS)
      return false;
    int version = 0;
    char rev[512] = {};
    const bool ok =
        hipblasLtGetVersion(probe, &version) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtGetGitRevision(probe, rev) == HIPBLAS_STATUS_SUCCESS &&
        version == 100401 && std::string_view(rev) == "8d1ae90e";
    hipblasLtDestroy(probe);
    return ok;
  }();
  return matched;
}

inline int CanonicalId(int m, int n, int k) {
  if (n < 512 || n > 4096)
    return 0;
  if (m == 2048 && k == 4096)
    return 2485;
  if (m == 4096 && k == 2048) {
    if (n <= 832) return 2433;
    if (n <= 1088) return 2463;
    if (n <= 1344) return 2154;
    if (n <= 2880) return 2149;
    if (n <= 3392) return 2189;
    return n <= 3904 ? 2149 : 2147;
  }
  if ((m == 8192 || m == 9216) && k == 2048)
    return n == 512 ? 2445 : (n <= 1024 ? 2150 : 2161);
  return 0;
}
}  // namespace detail

bool Enabled() {
  static const bool enabled = []() {
    hipDeviceProp_t props{};
    int id = -1;
    if (hipGetDevice(&id) != hipSuccess ||
        hipGetDeviceProperties(&props, id) != hipSuccess ||
        std::string_view(props.gcnArchName).substr(0, 7) != "gfx1151" ||
        props.warpSize != 32)
      return false;
    if (const char* v = std::getenv("GUFO_PP_PANEL"); v && v[0] == '0')
      return false;
    return true;
  }();
  return enabled;
}
namespace {
using Half16 = __attribute__((__vector_size__(32))) _Float16;
using Floats8 = __attribute__((__vector_size__(32))) float;
__device__ __forceinline__ Floats8 Dot(Half16 a, Half16 b, Floats8 acc) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}
// Each weight panel holds columns [64p,64p+64) of all output rows.
// The lane permutation makes each result store eight adjacent halfs.
template<bool Inverse>
__global__ void ReorderWeight(const __half* src, __half* dst, int m, int k) {
  const int tile = blockIdx.x, t = threadIdx.x;
  const int a = (tile % ((k / 64) / 8)) * 8, b = (tile / ((k / 64) / 8)) * 8;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int p = t / 8 + i * 32;
    int r = b + p % 8, c = a + p / 8;
    const int row = (r & ~15) | ((r & 1) << 3) | ((r & 15) >> 1);
    const int linear = row * k + c * 64 + (t & 7) * 8;
    const int packed = (c * m + r) * 64 + (t & 7) * 8;
    *reinterpret_cast<uint4*>(dst + (Inverse ? linear : packed)) =
        *reinterpret_cast<const uint4*>(src + (Inverse ? packed : linear));
  }
}
template<int K, bool Full>
__global__ void PackInput(const __half* src, __half* dst, int n) {
  const int a = (blockIdx.x % ((K / 64) / 8)) * 8;
  const int b = (blockIdx.x / ((K / 64) / 8)) * 8;
  const int lane = threadIdx.x, off = lane % 8;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int p = lane / 8 + i * 32;
    const int r = b + p % 8, c = a + p / 8;
    if (Full || r < n)
      *reinterpret_cast<uint4*>(dst + (c * 4096 + r) * 64 + off * 8) =
          *reinterpret_cast<const uint4*>(src + r * K + c * 64 + off * 8);
  }
}

// K is consumed in the original solution's cyclic order. Negative rotation
// widths identify row-dependent solutions. Two disjoint 64-token strips may
// share the entire A tile only when their starting K positions coincide.
template<int BM, int BN, int WM, int WN, int TILE, int ROT, int Depth,
         bool Full = false, bool Join = false>
__global__ __launch_bounds__(256) void PanelGemm(const __half* __restrict__ w,
                                                 const __half* __restrict__ x,
                                                 __half* __restrict__ out,
                                                 int m, int n) {
  constexpr int V = 8, V0 = BM * V, V1 = BN * V;
  constexpr int wa = BM / (16 * WM), wb = BN / (16 * WN);
  static_assert(wa * wb == 8 && V0 % 256 == 0 && V1 % 256 == 0);
  static_assert(!Join || (Full && BN == 128 && ROT == 64 &&
                          ((2048 / 64) * 128) % Depth == 0));
  constexpr int Vec = (V0 + V1) / 256;
  __shared__ __attribute__((aligned(16))) uint4 memory[V0 + V1];
  const int t = threadIdx.x, wave = t / 32, sub = t % 16, half = (t >> 4) & 1;
  int bx = blockIdx.x, by = blockIdx.y;
  if constexpr (TILE > 0) {
    const int flat = by * gridDim.x + bx;
    bx = (flat / (gridDim.y * TILE)) * TILE + flat % TILE;
    by = (flat / TILE) % gridDim.y;
  }
  constexpr int step = Join ? 64 : (ROT == 80 ? 80 : BN);
  const int row = bx * BM, col = by * step;
  const int ar = (Full ? wave / wb : wave % wa) * WM * 16;
  const int br = (Full ? wave % wb : wave / wa) * WN * 16;
  constexpr int blocks = Depth / 64;
  const int mask = (ROT == -96 && m == 4096) ? 15 : blocks - 1;
  int pos = ((ROT < 0 ? row / (-ROT) : col / ROT) * 2) & mask;
  auto index = [](int r, int c) { return r * 8 + (c ^ (r & 7)); };
  using Tmp = __attribute__((ext_vector_type(Vec * 4))) unsigned;
  Tmp data;
  auto fetch = [&](int p) {
#pragma unroll
    for (int j = 0; j < Vec; ++j) {
      const int q = t + j * 256;
      uint4 el;
      if (q < V0) {
        const int rr = row + q / 8;
        const int rm = (BM == 96 && rr >= m) ? 0 : rr;
        el = *reinterpret_cast<const uint4*>(w + (p * m + rm) * 64 +
                                             (q % 8) * 8);
      } else {
        const int cc = (q - V0) / 8;
        const int cn = col + cc + (Join && cc >= 64 ? 2048 - 64 : 0);
        el = *reinterpret_cast<const uint4*>(x + (p * 4096 + cn) * 64 +
                                             (q % 8) * 8);
      }
      data[j * 4] = el.x;
      data[j * 4 + 1] = el.y;
      data[j * 4 + 2] = el.z;
      data[j * 4 + 3] = el.w;
    }
  };
  auto stage = [&]() {
#pragma unroll
    for (int j = 0; j < Vec; ++j) {
      memory[index(t / 8 + j * 32, t % 8)] = make_uint4(
          data[j * 4], data[j * 4 + 1], data[j * 4 + 2], data[j * 4 + 3]);
    }
  };
  auto read = [&](int r, int i) {
    const uint4 parts[2] = {memory[index(r, i * 2)],
                            memory[index(r, i * 2 + 1)]};
    Half16 v;
    __builtin_memcpy(&v, parts, 32);
    return v;
  };
  auto barrier = []() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };
  Floats8 acc[WM][WN] = {};
  fetch(pos);
#pragma unroll 1
  for (int l = 0; l < blocks; ++l) {
    stage();
    barrier();
    pos = (pos + 1) & (blocks - 1);
    fetch(pos);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      Half16 a[WM], b[WN];
#pragma unroll
      for (int i = 0; i < WM; ++i)
        a[i] = read(ar + i * 16 + sub, p);
#pragma unroll
      for (int j = 0; j < WN; ++j)
        b[j] = read(BM + br + j * 16 + sub, p);
#pragma unroll
      for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j)
          acc[i][j] = Dot(a[i], b[j], acc[i][j]);
      asm volatile("" ::: "memory");
      if constexpr (Full)
        __builtin_amdgcn_sched_barrier(0);
    }
    barrier();
  }
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int sn = br + j * 16 + sub, sm = row + ar + 16 * i + half * 8;
      if (!Full && (col + sn >= n || sn >= step || (BM == 96 && sm >= m)))
        continue;
      const int cn = col + sn + (Join && sn >= 64 ? 2048 - 64 : 0);
      using Half8 = __attribute__((__vector_size__(16))) _Float16;
      Half8 val = __builtin_convertvector(acc[i][j], Half8);
      *reinterpret_cast<uint4*>(out + cn * m + sm) =
          __builtin_bit_cast(uint4, val);
    }
}
static inline int Shape(int m, int k, int id) {
  if ((m == 8192 || m == 9216) && k == 2048) {
    if (id == 2445)
      return -96;
    if (id == 2150 || id == 2161)
      return 128;
  }
  if (m == 4096 && k == 2048) {
    if (id == 2433)
      return -64;
    if (id == 2463)
      return -96;
    if (id == 2154)
      return 128;
    if (id == 2149)
      return 80;
    if (id == 2147 || id == 2189)
      return 64;
  }
  if (m == 2048 && k == 4096 && id == 2485)
    return 65;
  return 0;
}

static inline void Launch(const __half* w, const __half* x, __half* out, int m,
                          int n, int shape, hipStream_t stream) {
  if (n == 4096) {
    if (shape == 128)
      PanelGemm<128, 128, 4, 2, 4, 128, 2048, true>
          <<<dim3(m / 128, 32), 256, 0, stream>>>(w, x, out, m, n);
    else if (shape == 64)
      PanelGemm<128, 128, 4, 2, 0, 64, 2048, true, true>
          <<<dim3(m / 128, 32), 256, 0, stream>>>(w, x, out, m, n);
    else
      PanelGemm<128, 128, 4, 2, 0, 64, 4096, true, true>
          <<<dim3(m / 128, 32), 256, 0, stream>>>(w, x, out, m, n);
  } else if (shape == -96)
    PanelGemm<96, 128, 3, 2, 0, -96, 2048>
        <<<dim3((m + 95) / 96, (n + 127) / 128), 256, 0, stream>>>(w, x, out, m,
                                                                   n);
  else if (shape == -64)
    PanelGemm<64, 128, 2, 2, 4, -64, 2048>
        <<<dim3(m / 64, (n + 127) / 128), 256, 0, stream>>>(w, x, out, m, n);
  else if (shape == 80)
    PanelGemm<128, 96, 2, 3, 4, 80, 2048>
        <<<dim3(m / 128, (n + 79) / 80), 256, 0, stream>>>(w, x, out, m, n);
  else if (shape == 128)
    PanelGemm<128, 128, 4, 2, 4, 128, 2048>
        <<<dim3(m / 128, (n + 127) / 128), 256, 0, stream>>>(w, x, out, m, n);
  else if (shape == 64)
    PanelGemm<256, 64, 4, 2, 0, 64, 2048>
        <<<dim3(m / 256, (n + 63) / 64), 256, 0, stream>>>(w, x, out, m, n);
  else if (shape == 65)
    PanelGemm<256, 64, 4, 2, 4, 64, 4096>
        <<<dim3(m / 256, (n + 63) / 64), 256, 0, stream>>>(w, x, out, m, n);
}

bool Certified(int m, int n, int k, int id) {
  if (n < 512 || n > 4096 || !Shape(m, k, id))
    return false;
  if (m == 2048)
    return id == 2485;
  if (m == 4096) {
    if (n <= 832)
      return id == 2433;
    if (n <= 1088)
      return id == 2463;
    if (n <= 1344)
      return id == 2154;
    if (n <= 2880)
      return id == 2149;
    if (n <= 3392)
      return id == 2189;
    return id == (n <= 3904 ? 2149 : 2147);
  }
  return id == (n == 512 ? 2445 : n <= 1024 ? 2150 : 2161);
}
}  // namespace

bool Pack(const Index& tensors, std::string* error) {
  __half* buffer = nullptr;
  if (hipMalloc(&buffer, kScratchBytes) != hipSuccess) {
    if (error)
      *error = "Could not allocate temporary prefill packing buffer";
    return false;
  }
  bool ok = true;
  for (const auto& [address, weight] : tensors) {
    auto* dst = static_cast<__half*>(const_cast<void*>(address));
    const int m = weight.m, k = weight.k;
    const std::size_t size = std::size_t(m) * k * sizeof(__half);
    if (size > kScratchBytes || m % 64 || k % 512) {
      ok = false;
      break;
    }
    ReorderWeight<false><<<m * k / 4096, 256>>>(dst, buffer, m, k);
    if (hipGetLastError() != hipSuccess ||
        hipMemcpy(dst, buffer, size, hipMemcpyDeviceToDevice) != hipSuccess) {
      ok = false;
      break;
    }
  }
  if (hipDeviceSynchronize() != hipSuccess)
    ok = false;
  if (hipFree(buffer) != hipSuccess)
    ok = false;
  if (!ok && error)
    *error = "Incomplete layout transformation in the F16 LoRA cache";
  return ok;
}
bool Workspace::Bind(const Index& tensors, __half* buffer) {
  if (tensors.empty() || !buffer ||
      hipMemset(buffer, 0, kScratchBytes) != hipSuccess)
    return false;
  index = &tensors;
  temp = buffer;
  Reset();
  return true;
}
void Workspace::Reset() {
  next = nullptr;
  source = nullptr;
  rows = 0;
}
__half* Workspace::PrepareMix(const void* weights, const __half* x, int n) {
  Reset();
  if (!index || !weights || n != 4096)
    return nullptr;
  const auto it = index->find(weights);
  if (it == index->end() || (it->second.role != Role::GdnInput &&
                             it->second.role != Role::AttentionInput))
    return nullptr;
  next = weights;
  source = x;
  rows = n;
  return temp;
}
bool PanelOutput(const Workspace& ws, const void* tensor, int n,
                 int algorithm) {
  const int check_n = n >= 4096 ? 4096 : n;
  const int eff_id =
      detail::IsLegacyBlasLt100401() ? algorithm : detail::CanonicalId(2048, check_n, 4096);
  if (!ws.index || !tensor || n < 4096 || eff_id != 2485)
    return false;
  const auto it = ws.index->find(tensor);
  return it != ws.index->end() && it->second.role == Role::Output;
}
Outcome Project(Workspace& ws, const __half*& w, const __half* x, __half* out,
                int m, int n, int k, int id, hipStream_t stream,
                bool panel_input) {
  if (!detail::IsLegacyBlasLt100401()) {
    const int canon = detail::CanonicalId(m, n, k);
    if (canon != 0) id = canon;
  }
  if (!ws.index)
    return panel_input ? Outcome::Error : Outcome::Library;
  const bool ready = ws.next == w && ws.source == x && ws.rows == n;
  ws.Reset();
  const auto it = ws.index->find(w);
  if (it == ws.index->end())
    return panel_input ? Outcome::Error : Outcome::Library;
  const auto& desc = it->second;
  if (m != desc.m || k != desc.k)
    return Outcome::Error;
  if (n > 4096) {
    for (int off = 0; off < n; off += 4096) {
      const int ch = (n - off) > 4096 ? 4096 : (n - off);
      __half* out_sub = out + static_cast<std::size_t>(off) * m;
      if (panel_input) {
        const __half* x_sub = x + static_cast<std::size_t>(off) * 4096ULL;
        const int sub_shape =
            ch >= 512 ? Shape(m, k, detail::CanonicalId(m, ch, k)) : 65;
        Launch(w, x_sub, out_sub, m, ch, sub_shape, stream);
      } else {
        const __half* x_sub = x + static_cast<std::size_t>(off) * k;
        if (ch == 4096) {
          if (k == 2048)
            PackInput<2048, true><<<2048, 256, 0, stream>>>(x_sub, ws.temp, ch);
          else
            PackInput<4096, true><<<4096, 256, 0, stream>>>(x_sub, ws.temp, ch);
          if (hipGetLastError() != hipSuccess)
            return Outcome::Error;
          Launch(w, ws.temp, out_sub, m, 4096,
                 Shape(m, k, detail::CanonicalId(m, 4096, k)), stream);
        } else {
          if (k == 2048)
            PackInput<2048, false>
                <<<(ch + 7) / 8 * 4, 256, 0, stream>>>(x_sub, ws.temp, ch);
          else
            PackInput<4096, false>
                <<<(ch + 7) / 8 * 8, 256, 0, stream>>>(x_sub, ws.temp, ch);
          if (hipGetLastError() != hipSuccess)
            return Outcome::Error;
          const int sub_shape =
              ch >= 512 ? Shape(m, k, detail::CanonicalId(m, ch, k))
                        : (k == 4096 ? 65 : 128);
          Launch(w, ws.temp, out_sub, m, ch, sub_shape, stream);
        }
      }
      if (hipGetLastError() != hipSuccess)
        return Outcome::Error;
    }
    return Outcome::Complete;
  }
  if (!Certified(m, n, k, id)) {
    // A different ROCm plan, a nonstandard pass size or a future extension
    // must see the original bit representation and row order.
    if (panel_input)
      return Outcome::Error;
    ReorderWeight<true><<<m * k / 4096, 256, 0, stream>>>(w, ws.temp, m, k);
    if (hipGetLastError() != hipSuccess)
      return Outcome::Error;
    w = ws.temp;
    return Outcome::Library;
  }
  if (!ready && !panel_input) {
    if (n == 4096) {
      if (k == 2048)
        PackInput<2048, true><<<2048, 256, 0, stream>>>(x, ws.temp, n);
      else
        PackInput<4096, true><<<4096, 256, 0, stream>>>(x, ws.temp, n);
    } else {
      if (k == 2048)
        PackInput<2048, false>
            <<<(n + 7) / 8 * 4, 256, 0, stream>>>(x, ws.temp, n);
      else
        PackInput<4096, false>
            <<<(n + 7) / 8 * 8, 256, 0, stream>>>(x, ws.temp, n);
    }
    if (hipGetLastError() != hipSuccess)
      return Outcome::Error;
  }
  Launch(w, panel_input ? x : ws.temp, out, m, n, Shape(m, k, id), stream);
  if (hipGetLastError() != hipSuccess)
    return Outcome::Error;
  // GDN's QKV and Z calls are adjacent on the same stream.
  if (desc.role == Role::GdnInput) {
    ws.next = w + std::size_t(m) * k;
    ws.source = x;
    ws.rows = n;
  }
  return Outcome::Complete;
}

Outcome ProjectWidePair(Workspace& ws, const __half* w1, const __half* w2,
                        const __half* x, __half* out1, __half* out2, int m1,
                        int m2, int n, int k, hipStream_t stream) {
  ws.Reset();
  if (!ws.index || k != 2048 || n <= 4096)
    return Outcome::Library;
  const auto it1 = ws.index->find(w1);
  const auto it2 = ws.index->find(w2);
  if (it1 == ws.index->end() || it2 == ws.index->end())
    return Outcome::Library;
  if (it1->second.m != m1 || it1->second.k != k || it2->second.m != m2 ||
      it2->second.k != k)
    return Outcome::Error;
  for (int off = 0; off < n; off += 4096) {
    const int ch = (n - off) > 4096 ? 4096 : (n - off);
    const __half* x_sub = x + static_cast<std::size_t>(off) * k;
    __half* o1 = out1 + static_cast<std::size_t>(off) * m1;
    __half* o2 = out2 + static_cast<std::size_t>(off) * m2;
    if (ch == 4096) {
      PackInput<2048, true><<<2048, 256, 0, stream>>>(x_sub, ws.temp, ch);
    } else {
      PackInput<2048, false>
          <<<(ch + 7) / 8 * 4, 256, 0, stream>>>(x_sub, ws.temp, ch);
    }
    if (hipGetLastError() != hipSuccess)
      return Outcome::Error;
    const int s1 = ch >= 512 ? Shape(m1, k, detail::CanonicalId(m1, ch, k)) : 128;
    const int s2 = ch >= 512 ? Shape(m2, k, detail::CanonicalId(m2, ch, k)) : 128;
    Launch(w1, ws.temp, o1, m1, ch, s1, stream);
    if (hipGetLastError() != hipSuccess)
      return Outcome::Error;
    Launch(w2, ws.temp, o2, m2, ch, s2, stream);
    if (hipGetLastError() != hipSuccess)
      return Outcome::Error;
  }
  return Outcome::Complete;
}
}  // namespace gufo::models::qwen4_35b_a3b::rocm::pp
