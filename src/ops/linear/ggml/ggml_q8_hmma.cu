// The sm_70 tensor-core route of the Q8_0 linears, pairs, and FP32 heads at verify widths (ggml_q8_hmma.cuh).
#include "ninfer/ops/linear.h"
#include "ops/linear/ggml/ggml_launch.h"
#include "ops/linear/ggml/ggml_shapes.h"

#if defined(NINFER_SM70)
#include "ops/linear/ggml/ggml_q8_hmma.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {

namespace {

#if defined(NINFER_SM70)
// NINFER_GGML_Q8_HMMA=0 keeps the dp4a GEMV (the same bits; for A/B runs). Read once.
bool q8_hmma_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("NINFER_GGML_Q8_HMMA");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

template <int K>
void launch_k(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
              __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t t, bool residual,
              cudaStream_t stream) {
    if (t <= 8) {
        if (residual) {
            ggml::launch_q8_hmma_instance<K, 8, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
        } else {
            ggml::launch_q8_hmma_instance<K, 8, false>(w1, w2, x, out1, out2, n1, n2, t, stream);
        }
    } else if (residual) {
        ggml::launch_q8_hmma_instance<K, 16, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
    } else {
        ggml::launch_q8_hmma_instance<K, 16, false>(w1, w2, x, out1, out2, n1, n2, t, stream);
    }
}

template <int K>
void launch_fp32_k(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n, std::int32_t t,
                   cudaStream_t stream) {
    if (t <= 8) {
        ggml::launch_q8_hmma_instance<K, 8, false, float>(w, nullptr, x, out, nullptr, n, 0, t, stream);
    } else {
        ggml::launch_q8_hmma_instance<K, 16, false, float>(w, nullptr, x, out, nullptr, n, 0, t, stream);
    }
}

bool take_shape(std::int32_t k, std::int32_t t, std::int32_t total_n, bool fp32_out) {
    if (!q8_hmma_enabled() || !(k == 2048 || k == 4096) || t > kGgmlQ8HmmaMaxTokens) { return false; }
    // For FP32 248K LM head (K = 2048, large N), ggml_q8_hmma<2048, 8, float> (622.7 us) beats
    // dp4a mmvq (673.3 / 677.1 us) starting at T = 3 (T = 2 stays on 620.3 us mmvq).
    // For large BF16 K = 2048 pairs (total_n >= 8192: qkv+z 12,288 and q+kv 9,216), ggml_q8_hmma<2048, 8>
    // (~42.3 us) beats ggml_mmvq_pair at T = 4 (44.8 us), while T = 2/3 (37.5 / 40.6 us) and smaller
    // matrices stay on mmvq/mmvq_pair through T = 4.
    // For K = 4096, staged Q8_1 GEMV + stage stays faster than 29.9 us HMMA through T = 8; switch at T = 9.
    std::int32_t min_t = ggml_q8_hmma_min_tokens(k);
    if (fp32_out && k == 2048 && total_n >= 2048) { min_t = 3; }
    if (!fp32_out && k == 2048 && total_n >= 8192) { min_t = 4; }
    return t >= min_t;
}

bool launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
            __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t, bool residual,
            cudaStream_t stream) {
    if (n1 % ggml::kQ8HmmaTileRows != 0 || n2 % ggml::kQ8HmmaTileRows != 0 || !aligned16(w1) ||
        (w2 != nullptr && !aligned16(w2)) || !aligned16(x)) {
        return false;
    }
    if (k == 2048) {
        launch_k<2048>(w1, w2, x, out1, out2, n1, n2, t, residual, stream);
    } else {
        launch_k<4096>(w1, w2, x, out1, out2, n1, n2, t, residual, stream);
    }
    return true;
}
#endif

} // namespace

bool ggml_q8_hmma_covers(std::int32_t k) {
#if defined(NINFER_SM70)
    return q8_hmma_enabled() && (k == 2048 || k == 4096);
#else
    (void)k;
    return false;
#endif
}

std::int32_t ggml_q8_hmma_min_tokens(std::int32_t k) {
    // At K = 4096, staged Q8_1 GEMV + stage stays faster than ggml_q8_hmma<4096, 8> (29.9 us) through T = 8.
    // At K = 2048, small matrices (N < 2048) switch at T = 5; large matrices (N >= 2048) switch at T = 2 (T = 3 FP32).
    return k == 4096 ? 9 : 5;
}

bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n, false)) { return false; }
    return launch(w, nullptr, x, out, nullptr, n, 0, k, t, residual, stream);
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)residual, (void)stream;
    return false;
#endif
}

bool ggml_q8_hmma_pair_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                              __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2,
                              std::int32_t k, std::int32_t t, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n1 + n2, false)) { return false; }
    return launch(w1, w2, x, out1, out2, n1, n2, k, t, false, stream);
#else
    (void)w1, (void)w2, (void)x, (void)out1, (void)out2, (void)n1, (void)n2, (void)k, (void)t, (void)stream;
    return false;
#endif
}

bool ggml_q8_hmma_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n,
                              std::int32_t k, std::int32_t t, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (!take_shape(k, t, n, true) || !aligned16(w) || !aligned16(x)) { return false; }
    if (k == 2048) {
        launch_fp32_k<2048>(w, x, out, n, t, stream);
    } else {
        launch_fp32_k<4096>(w, x, out, n, t, stream);
    }
    return true;
#else
    (void)w, (void)x, (void)out, (void)n, (void)k, (void)t, (void)stream;
    return false;
#endif
}

// ------------------------------------------------------------------------------------------- A16

namespace {

// -1: follow set_ggml_q8_a16; 0 / 1: NINFER_GGML_Q8_A16. Read once.
int q8_a16_override() {
    static const int value = [] {
        const char* v = std::getenv("NINFER_GGML_Q8_A16");
        if (v == nullptr || *v == '\0') { return -1; }
        return std::strcmp(v, "0") == 0 ? 0 : 1;
    }();
    return value;
}
std::atomic<bool> g_q8_a16{false};
std::atomic<bool> g_q8_a16_fallback_reported{false};
std::atomic<std::uint64_t> g_q8_a16_fallbacks{0};

void report_a16_fallback(std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t) {
    g_q8_a16_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (!g_q8_a16_fallback_reported.exchange(true)) {
        std::fprintf(stderr,
                     "[ggml] WARNING: a Q8_0 linear (n %d + %d, k %d, %d columns) has no 16-bit-activation route and "
                     "falls back to Q8_1 activations (reported once)\n",
                     static_cast<int>(n1), static_cast<int>(n2), static_cast<int>(k), static_cast<int>(t));
    }
}

#if defined(NINFER_SM70)
// Small K (the shared expert's down projection, K = 512): a half-warp per row, lane l of it takes blocks l, l + 16,
// ...; a block against a column is lo = fma chain over its 32 values in order from 0, then acc = fma(d_w, lo, acc);
// the half-warp's accs by the xor butterfly (8, 4, 2, 1). x in shared memory as FP32 (BF16 widened exactly),
// transposed: value j of block b of column c at (c 32 + j) blocks + b, so a half-warp reads 16 consecutive words.
// Columns are independent: every column has its one-column bits.
constexpr int kA16SmallThreads = 256;
template <bool Residual, class OutType>
__global__ void __launch_bounds__(kA16SmallThreads)
    q8_a16_small_kernel(const std::uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                        OutType* __restrict__ out, int n, int k, int t) {
    extern __shared__ float xs[]; // [t][32][blocks]
    const int blocks = k / 32;
    for (int i = static_cast<int>(threadIdx.x); i < t * k; i += kA16SmallThreads) {
        const int c = i / k, v = i - c * k, b = v >> 5, j = v & 31;
        xs[(c * 32 + j) * blocks + b] = __bfloat162float(x[i]);
    }
    __syncthreads();
    const int lane = static_cast<int>(threadIdx.x) & 31, sub = lane & 15;
    const int rows_per_cta = kA16SmallThreads / 16;
    const std::size_t row_bytes = static_cast<std::size_t>(blocks) * 34;
    for (int row0 = static_cast<int>(blockIdx.x) * rows_per_cta; row0 < n; row0 += static_cast<int>(gridDim.x) * rows_per_cta) {
        const int row = row0 + (static_cast<int>(threadIdx.x) >> 4);
        const bool live = row < n;
        float acc[16];
#pragma unroll
        for (int c = 0; c < 16; ++c) { acc[c] = 0.0F; }
        if (live) {
            for (int b = sub; b < blocks; b += 16) {
                const std::uint8_t* blk = w + static_cast<std::size_t>(row) * row_bytes + static_cast<std::size_t>(b) * 34;
                const float dw = __half2float(*reinterpret_cast<const __half*>(blk));
                // The 32 codes from 9 aligned words (the hmma kernel's funnel shift).
                const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(blk + 2);
                const auto* words       = reinterpret_cast<const std::uint32_t*>(at & ~static_cast<std::uintptr_t>(3));
                const unsigned shift    = static_cast<unsigned>(at & 2) * 8U;
                std::uint32_t raw[9];
#pragma unroll
                for (int i = 0; i < 8; ++i) { raw[i] = __ldg(words + i); }
                raw[8] = shift != 0 ? __ldg(words + 8) : 0U; // the 34-byte block ends inside word 8 only when shifted
                float wv[32];
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const std::uint32_t v = __funnelshift_r(raw[q], raw[q + 1], shift) ^ 0x80808080U;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        wv[4 * q + e] = __uint_as_float(__byte_perm(v, 0x4B000000U, 0x7540U + e)) - 8388736.0F;
                    }
                }
#pragma unroll
                for (int c = 0; c < 16; ++c) {
                    if (c < t) {
                        const float* a = xs + static_cast<std::size_t>(c) * 32 * blocks + b;
                        float lo = 0.0F;
#pragma unroll
                        for (int j = 0; j < 32; ++j) { lo = __fmaf_rn(wv[j], a[j * blocks], lo); }
                        acc[c] = __fmaf_rn(dw, lo, acc[c]);
                    }
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            if (c < t) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) { acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xFFFFFFFFU, acc[c], o)); }
                if (live && sub == 0) {
                    const std::size_t o = static_cast<std::size_t>(c) * n + row;
                    if constexpr (std::is_same_v<OutType, float>) {
                        out[o] = acc[c];
                    } else {
                        float y = acc[c];
                        if constexpr (Residual) { y += __bfloat162float(out[o]); }
                        out[o] = __float2bfloat16_rn(y);
                    }
                }
            }
        }
    }
}

template <bool Residual, class OutType>
void launch_a16_small(const std::uint8_t* w, const __nv_bfloat16* x, OutType* out, int n, int k, int t,
                      cudaStream_t stream) {
    const std::size_t shared = static_cast<std::size_t>(t) * k * sizeof(float);
    const int rows_per_cta   = kA16SmallThreads / 16;
    const int grid           = std::min((n + rows_per_cta - 1) / rows_per_cta, 80 * 8);
    q8_a16_small_kernel<Residual, OutType><<<grid, kA16SmallThreads, shared, stream>>>(w, x, out, n, k, t);
    ggml::mmvq_check(cudaGetLastError(), "q8 a16 small launch");
}

// The tensor-core A16 kernel for K = 2048 / 4096: TP 8, or TP 16 at K = 2048 (K = 4096 at TP 16 does not fit the
// binary16 activations in shared memory; such a call runs as two of at most 8 columns).
template <int K, bool Residual, class OutType>
void launch_a16_hmma(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, OutType* out1,
                     OutType* out2, int n1, int n2, int t, cudaStream_t stream) {
    if (t <= 8) {
        ggml::launch_q8_hmma_instance<K, 8, Residual, OutType, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
    } else if constexpr (K == 2048) {
        ggml::launch_q8_hmma_instance<K, 16, Residual, OutType, true>(w1, w2, x, out1, out2, n1, n2, t, stream);
    } else {
        ggml::launch_q8_hmma_instance<K, 8, Residual, OutType, true>(w1, w2, x, out1, out2, n1, n2, 8, stream);
        ggml::launch_q8_hmma_instance<K, 8, Residual, OutType, true>(
            w1, w2, x + static_cast<std::size_t>(8) * K, out1 + static_cast<std::size_t>(8) * n1,
            out2 != nullptr ? out2 + static_cast<std::size_t>(8) * n2 : nullptr, n1, n2, t - 8, stream);
    }
}

template <bool Residual, class OutType>
bool a16_chunk(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, OutType* out1, OutType* out2,
               int n1, int n2, int k, int t, cudaStream_t stream) {
    // Any row count: the kernel zero-loads the rows past n1 / n2 and masks them on store (the LM head has
    // 248,077 rows).
    const bool tiles = aligned16(w1) && (w2 == nullptr || aligned16(w2)) && aligned16(x);
    if (tiles && k == 2048) {
        launch_a16_hmma<2048, Residual, OutType>(w1, w2, x, out1, out2, n1, n2, t, stream);
        return true;
    }
    if (tiles && k == 4096) {
        launch_a16_hmma<4096, Residual, OutType>(w1, w2, x, out1, out2, n1, n2, t, stream);
        return true;
    }
    if (k % 32 != 0 || k > 512 || (reinterpret_cast<std::uintptr_t>(w1) & 1U) != 0 ||
        (w2 != nullptr && (reinterpret_cast<std::uintptr_t>(w2) & 1U) != 0)) {
        return false;
    }
    launch_a16_small<Residual, OutType>(w1, x, out1, n1, k, t, stream);
    if (w2 != nullptr) { launch_a16_small<Residual, OutType>(w2, x, out2, n2, k, t, stream); }
    return true;
}
#endif

} // namespace

bool ggml_q8_a16_enabled() {
#if defined(NINFER_SM70)
    const int forced = q8_a16_override();
    return forced >= 0 ? forced == 1 : g_q8_a16.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

void set_ggml_q8_a16(bool on) { g_q8_a16.store(on, std::memory_order_relaxed); }

std::uint64_t ggml_q8_a16_fallbacks() { return g_q8_a16_fallbacks.load(std::memory_order_relaxed); }

template <class OutType>
bool ggml_q8_a16_launch_t(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, OutType* out1,
                          OutType* out2, std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t,
                          bool residual, cudaStream_t stream) {
#if defined(NINFER_SM70)
    if (t < 1) { return false; }
    for (std::int32_t first = 0; first < t; first += kGgmlQ8HmmaMaxTokens) {
        const std::int32_t width = std::min<std::int32_t>(kGgmlQ8HmmaMaxTokens, t - first);
        const __nv_bfloat16* xc  = x + static_cast<std::size_t>(first) * k;
        OutType* o1              = out1 + static_cast<std::size_t>(first) * n1;
        OutType* o2              = out2 != nullptr ? out2 + static_cast<std::size_t>(first) * n2 : nullptr;
        const bool ok = residual ? a16_chunk<true, OutType>(w1, w2, xc, o1, o2, n1, n2, k, width, stream)
                                 : a16_chunk<false, OutType>(w1, w2, xc, o1, o2, n1, n2, k, width, stream);
        if (!ok) {
            if (first > 0) { throw std::logic_error("ggml q8 a16: a call's shape changed between chunks"); }
            report_a16_fallback(n1, n2, k, t);
            return false;
        }
    }
    return true;
#else
    (void)w1, (void)w2, (void)x, (void)out1, (void)out2, (void)n1, (void)n2, (void)k, (void)t, (void)residual,
        (void)stream;
    return false;
#endif
}

bool ggml_q8_a16_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
                        __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t,
                        bool residual, cudaStream_t stream) {
    return ggml_q8_a16_launch_t<__nv_bfloat16>(w1, w2, x, out1, out2, n1, n2, k, t, residual, stream);
}

bool ggml_q8_a16_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n, std::int32_t k,
                             std::int32_t t, cudaStream_t stream) {
    return ggml_q8_a16_launch_t<float>(w, nullptr, x, out, nullptr, n, 0, k, t, false, stream);
}

} // namespace ninfer::ops::detail

namespace ninfer::ops {

void set_ggml_q8_a16(bool on) { detail::set_ggml_q8_a16(on); }

bool linear_swiglu_q8_k512(const Tensor& gate, const Tensor& up, const Weight& w, Tensor& out,
                           cudaStream_t stream) {
#if defined(NINFER_SM70)
    // A16: the caller's SwiGLU then the A16 linear (no Q8_1 cast of the product).
    if (detail::ggml_q8_a16_enabled()) { return false; }
    if (w.qtype != QType::GGML_Q8_0 || w.k != 512 || w.qdata == nullptr ||
        gate.dtype != DType::BF16 || up.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        !gate.is_contiguous() || !up.is_contiguous() || !out.is_contiguous() ||
        gate.ne[0] != 512 || up.ne[0] != 512 || out.ne[0] != w.n ||
        gate.ne[1] != up.ne[1] || gate.ne[1] != out.ne[1] || gate.ne[1] < 1 || gate.ne[1] > 16 ||
        (reinterpret_cast<std::uintptr_t>(gate.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(up.data) & 15U) != 0 ||
        (reinterpret_cast<std::uintptr_t>(out.data) & 15U) != 0) {
        return false;
    }
    const auto* wp = static_cast<const std::uint8_t*>(w.qdata);
    const auto* gp = static_cast<const __nv_bfloat16*>(gate.data);
    const auto* up_p = static_cast<const __nv_bfloat16*>(up.data);
    auto* op = static_cast<__nv_bfloat16*>(out.data);
    const int n = w.n;
    const auto launch_chunk = [&](int col0, int tc) {
        const auto* gc = gp + static_cast<std::size_t>(col0) * 512;
        const auto* uc = up_p + static_cast<std::size_t>(col0) * 512;
        auto* oc       = op + static_cast<std::size_t>(col0) * n;
        switch (tc) {
        case 1: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 1>(wp, gc, uc, oc, n, stream); break;
        case 2: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 2>(wp, gc, uc, oc, n, stream); break;
        case 3: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 3>(wp, gc, uc, oc, n, stream); break;
        case 4: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 4>(wp, gc, uc, oc, n, stream); break;
        case 5: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 5>(wp, gc, uc, oc, n, stream); break;
        case 6: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 6>(wp, gc, uc, oc, n, stream); break;
        case 7: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 7>(wp, gc, uc, oc, n, stream); break;
        default: ggml::launch_mmvq_swiglu_instance<QType::GGML_Q8_0, 512, 8>(wp, gc, uc, oc, n, stream); break;
        }
        ggml::mmvq_check(cudaGetLastError(), "swiglu q8 k512 launch");
    };
    const int t = gate.ne[1];
    if (t <= 8) {
        launch_chunk(0, t);
    } else {
        launch_chunk(0, 8);
        launch_chunk(8, t - 8);
    }
    return true;
#else
    (void)gate, (void)up, (void)w, (void)out, (void)stream;
    return false;
#endif
}

} // namespace ninfer::ops
