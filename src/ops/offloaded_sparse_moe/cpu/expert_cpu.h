#pragma once

// Private host side of offloaded_sparse_moe: the exact sub-block decode of the GGML expert formats,
// and the row, unit and down-row routines the CPU routes (scalar, AVX2) and the worker team share.
// The arithmetic is canonical_ggml.h's; every routine returns the same bits for every ISA.

#include "ninfer/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_ggml.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::offloaded_moe::detail {

inline constexpr int kGateUpGroups = kHidden / canon::kA8Values;       // 80 A8 groups of x
inline constexpr int kHGroups      = kIntermediate / canon::kA8Values; // 20 A8 groups of h
inline constexpr int kUnitRows     = canon::kA8Values;                 // intermediates per gate/up unit
inline constexpr int kUnits        = kIntermediate / kUnitRows;        // 20
inline constexpr int kDownRowsPerItem = 64;                            // down rows per team item
inline constexpr int kDownItems       = kHidden / kDownRowsPerItem;    // 40

// The CPU routes' shape rule: gate/up units of 32 intermediates, down items of 64 rows and the A8 cast in eight
// slices of a column's groups (hidden a multiple of 8 x 32 = 256, intermediate of 32, hidden of 64).
inline void require_cpu_shape(const RecordGeometry& g) {
    if (g.hidden <= 0 || g.intermediate <= 0 || g.hidden % 256 != 0 || g.intermediate % kUnitRows != 0 ||
        g.hidden % kDownRowsPerItem != 0) {
        throw std::invalid_argument("offloaded_sparse_moe: the CPU route needs hidden % 256 == 0 and intermediate % 32 == 0");
    }
}

// The shared preflight of expert_forward_cpu and CpuExpertTeam::run: a record, 1..8 columns and a
// non-null x and y for every active column (the workers dereference all of them).
inline void require_expert_job(const char* who, const std::uint8_t* record, int ncols,
                               const std::uint16_t* const* x, std::uint16_t* const* y) {
    if (record == nullptr) { throw std::invalid_argument(std::string(who) + ": null record"); }
    if (ncols < 1 || ncols > kMaxColumns) { throw std::invalid_argument(std::string(who) + ": ncols must be in [1, 8]"); }
    if (x == nullptr || y == nullptr) { throw std::invalid_argument(std::string(who) + ": null column arrays"); }
    for (int c = 0; c < ncols; ++c) {
        if (x[c] == nullptr || y[c] == nullptr) {
            throw std::invalid_argument(std::string(who) + ": null x or y of an active column");
        }
    }
}

// One A8-cast activation column: k codes and k / 32 scales.
struct A8Act {
    const std::int8_t* q = nullptr;
    const float* d       = nullptr;
};

// Exact binary16 -> binary32 widening.
inline float fp16_to_f32(std::uint16_t h) {
    const std::uint32_t sign     = static_cast<std::uint32_t>(h & 0x8000U) << 16;
    const std::uint32_t exponent = (h >> 10) & 0x1FU;
    const std::uint32_t mantissa = h & 0x3FFU;
    if (exponent == 0x1F) { return canon::f32_from_bits(sign | 0x7F800000U | (mantissa << 13)); }
    if (exponent != 0) { return canon::f32_from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)); }
    const float magnitude = static_cast<float>(mantissa) * 0x1p-24F; // exact
    return canon::f32_from_bits(sign | canon::f32_bits(magnitude));
}

inline std::uint16_t load_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8));
}

inline std::uint32_t load_u32(const std::uint8_t* p) {
    return static_cast<std::uint32_t>(load_u16(p)) | (static_cast<std::uint32_t>(load_u16(p + 2)) << 16);
}

// One 32-value sub-block decoded exactly: W[j] = c * m[j / 16] * w[j] (canonical_ggml.h step 2).
struct ExpertSub {
    std::int8_t w[32];
    int m[2];
    float c;
    float o;  // the offset of an affine format (Q4_K, Q5_K): W[j] = c m w - o; 0 for the others
    float c1; // a split-scale format's (NVFP4) scale of values 16-31: c then scales values 0-15, m = {1, 1}
};

// Q4_K and Q5_K sub-blocks carry an offset (canonical_ggml.h step 4b).
constexpr bool is_affine_format(QType format) noexcept {
    return format == QType::GGML_Q4_K || format == QType::GGML_Q5_K;
}

// NVFP4 sub-blocks keep one FP32 scale per 16-value half (ExpertSub::c, c1): their UE4M3 half scales differ by up
// to 2^17, so no int32 multiplier pair holds them exactly. The rowdot accumulates the halves' exact integer
// products one after the other, values 0-15 first (the GPU's sub_accumulate, moe_layer.cu).
constexpr bool is_split_format(QType format) noexcept { return format == QType::GGML_NVFP4; }

// Half of a UE4M3 scale byte (NVFP4's values are decoded doubled, as the signed bytes 0 +-1 +-2 +-3 +-4 +-6 +-8
// +-12): 2^(e - 8) (1 + m / 8), m 2^-10 for e = 0; 0x7F (NaN) as 0, like ggml; the sign bit ignored. The GPU's
// nvfp4_scale_half (expert_decode.cuh), bit for bit.
inline float nvfp4_scale_half(std::uint32_t x) {
    const std::uint32_t exponent = (x >> 3) & 0xF, mantissa = x & 7;
    if (x == 0x7F) { return 0.0F; }
    if (exponent == 0) { return static_cast<float>(mantissa) * 0.0009765625F; }
    return canon::f32_from_bits(((exponent + 119U) << 23) | (mantissa << 20));
}

// Sub-block s (0-based along K) of a row of `format`.
ExpertSub decode_sub(QType format, const std::uint8_t* row, int s);

// FP32 row values (canonical rowdot) of rows [r0, r1) of a matrix of `format` with k values per
// row and row_bytes per row, against ncols A8 columns: out[(r - r0) * ncols + c].
void row_values(CpuIsa isa, QType format, const std::uint8_t* matrix, std::size_t row_bytes, int k,
                int r0, int r1, const A8Act* acts, int ncols, float* out);

void row_values_scalar(QType format, const std::uint8_t* matrix, std::size_t row_bytes, int k, int r0,
                       int r1, const A8Act* acts, int ncols, float* out);
void row_values_avx2(QType format, const std::uint8_t* matrix, std::size_t row_bytes, int k, int r0,
                     int r1, const A8Act* acts, int ncols, float* out);
// Multi-column Q8_0 AVX2 row dot (1 <= ncols <= kMaxCpuSplitColumns): decodes each weight row once
// across all columns. Bit-identical to calling row_values_avx2 in <=8-column strips.
void row_values_avx2_q8_many(const std::uint8_t* matrix, std::size_t row_bytes, int k, int r0,
                             int r1, const A8Act* acts, int ncols, float* out);
void gate_up_unit_q8_many(const RecordGeometry& geometry, const std::uint8_t* record, const A8Act* x,
                          int ncols, int u, std::int8_t* const* hq, float* const* hd);
void down_rows_q8_many(const RecordGeometry& geometry, const std::uint8_t* record, const A8Act* h,
                       int ncols, int r0, int r1, std::uint16_t* const* y);

// The A8 cast of a column of k values (k a multiple of 32).
void quantize_bf16(const std::uint16_t* x, int k, std::int8_t* q, float* d);
void quantize_f32(const float* x, int k, std::int8_t* q, float* d);

// Gate/up unit u: intermediates 32u..32u+31 of every column, SwiGLU, and their A8 group
// (codes hq[c] + 32u, scale hd[c][u]).
// factors: an NVFP4 expert's gate, up and down factors (null for the other formats), applied to each row value
// with one FP32 product before SwiGLU (gate, up) and before the BF16 rounding (down).
void gate_up_unit(CpuIsa isa, const RecordGeometry& geometry, const std::uint8_t* record,
                  const A8Act* x, int ncols, int u, std::int8_t* const* hq, float* const* hd,
                  const float* factors = nullptr);

// Down rows [r0, r1) of every column, rounded to BF16 into y[c][r].
void down_rows(CpuIsa isa, const RecordGeometry& geometry, const std::uint8_t* record,
               const A8Act* h, int ncols, int r0, int r1, std::uint16_t* const* y, const float* factors = nullptr);

// A16 (W4A16): NVFP4 records keep their activations at 16 bits or more. The gate/up input is the BF16 x widened
// exactly to FP32 and h, the gate/up output, stays FP32: nothing is cast to A8. The canonical A16 step of sub-block
// s against one column a: lo = 0, lo = fma(w_j, a_j, lo) over values 0..15 in order, hi the same over 16..31, then
// partial = fma(c, lo, partial), partial = fma(c1, hi, partial); the lane partials and the reduction as the A8
// rowdot. The GPU's narrow kernels (moe_layer.cu, kA16) compute the same bits.
constexpr bool is_a16_format(QType format) noexcept { return is_split_format(format); }
void widen_bf16(const std::uint16_t* x, int k, float* out);
// kAvx2: eight rows per vector, one row per lane (row_values_avx2_a16), the same bits as kScalar.
void row_values_a16(CpuIsa isa, QType format, const std::uint8_t* matrix, std::size_t row_bytes, int k, int r0, int r1,
                    const float* const* acts, int ncols, float* out);
// NVFP4 rows [r0, r1), r1 - r0 a multiple of 8 (expert_avx2.cpp).
void row_values_avx2_a16(const std::uint8_t* matrix, std::size_t row_bytes, int k, int r0, int r1,
                         const float* const* acts, int ncols, float* out);
// Gate/up unit u of an A16 record: intermediates kUnitRows u.. of every column, SwiGLU, into h[c] (FP32).
void gate_up_unit_a16(CpuIsa isa, const RecordGeometry& geometry, const std::uint8_t* record, const float* const* x,
                      int ncols, int u, float* const* h, const float* factors);
// Down rows [r0, r1) of an A16 record against the FP32 h columns, rounded to BF16 into y[c][r].
void down_rows_a16(CpuIsa isa, const RecordGeometry& geometry, const std::uint8_t* record, const float* const* h,
                   int ncols, int r0, int r1, std::uint16_t* const* y, const float* factors);

} // namespace ninfer::ops::offloaded_moe::detail
