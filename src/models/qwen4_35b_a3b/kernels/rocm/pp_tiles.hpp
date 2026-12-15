#pragma once
// Optional Qwen4-35B-A3B prefill for the certified gfx1151 stack.
// Panel weights belong to one immutable LoRA cache. Workspaces and transient
// activation associations belong to one executor and its HIP stream.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
namespace gufo::models::qwen4_35b_a3b::rocm::pp {
enum class Role { GdnInput, GdnGate, AttentionInput, Output };
struct Weight {
  int m;
  int k;
  Role role;
};
using Index = std::unordered_map<const void*, Weight>;
constexpr std::size_t kScratchBytes = 36ull << 20;
bool Enabled();
bool Pack(const Index& tensors, std::string* error);
struct Workspace {
  const Index* index = nullptr;
  __half* temp = nullptr;
  const void* next = nullptr;
  const __half* source = nullptr;
  int rows = 0;
  bool Bind(const Index& tensors, __half* buffer);
  __half* PrepareMix(const void* weights, const __half* x, int n);
  void Reset();
};
// No library algorithm identifier is inferred from tensor size. Unknown
// combinations are returned to the exact cached hipBLASLt plan.
enum class Outcome { Library, Complete, Error };
Outcome Project(Workspace&, const __half*& w, const __half* x, __half* out,
                int m, int n, int k, int algorithm, hipStream_t stream,
                bool panel_input);
Outcome ProjectWidePair(Workspace& ws, const __half* w1, const __half* w2,
                        const __half* x, __half* out1, __half* out2, int m1,
                        int m2, int n, int k, hipStream_t stream);
bool PanelOutput(const Workspace& ws, const void* tensor, int n, int algorithm);
}  // namespace gufo::models::qwen4_35b_a3b::rocm::pp
