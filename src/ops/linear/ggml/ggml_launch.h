#pragma once

// Private launchers of the GGML block-format linears (src/ops/linear/ggml). Not a contract: the
// wrappers in linear.cpp and wrapper/linear_add.cpp validate and dispatch through ggml_dispatch.h.

#include "core/weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {

// Decode route, 1 <= t <= kGgmlDecodeMaxTokens: one kernel that applies the Q8_1 cast to x in
// shared memory and runs a dp4a GEMV over the weight rows. `residual` selects the LinearAdd
// epilogue (out += W x); otherwise out = W x.
template <QType F>
void ggml_mmvq_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                      std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                      cudaStream_t stream);

// The opt-in int8 tensor-core decode route (ggml_mma_decode.cuh, LinearPolicy::AllowA8GgmlDecodeMma),
// 1 <= t <= kGgmlDecodeMaxTokens: the same Q8_1 cast in shared memory, then mma.sync s8 tiles of 16
// rows by 8 columns in ggml_mma_emulation.h's fixed order. w is 16-byte aligned and n % 16 == 0.
// The staged decode route (sm_70 builds; ggml_mmvq.cuh, mmvq_body's Direct): x cast once into
// `staged` (ggml_mmvq_staged_bytes(k, t) bytes, 16-byte aligned), then the GEMV reads it. Returns
// false, launching nothing, when the build, the format or K does not take it; the caller then runs
// ggml_mmvq_launch, which gives the same bits.
template <QType F>
bool ggml_mmvq_staged_launch(const std::uint8_t* w, const __nv_bfloat16* x, unsigned char* staged,
                             __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                             cudaStream_t stream);

// The staging bytes of one staged call: T * K codes, then T * K / 32 FP32 scales.
inline std::size_t ggml_mmvq_staged_bytes(std::int32_t k, std::int32_t t) {
    return static_cast<std::size_t>(t) * static_cast<std::size_t>(k) +
           static_cast<std::size_t>(t) * static_cast<std::size_t>(k / 32) * 4;
}

template <QType F>
void ggml_mma_decode_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out,
                            std::int32_t n, std::int32_t k, std::int32_t t, bool residual,
                            cudaStream_t stream);

// linear_pair's decode route: out1 = W1 x and out2 = W2 x in one launch, each row computed as
// ggml_mmvq_launch computes it. (first, second, n1, n2, k) must satisfy ggml_pair_registered.
void ggml_mmvq_pair_launch(QType first, QType second, const std::uint8_t* w1, const std::uint8_t* w2,
                           const __nv_bfloat16* x, __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1,
                           std::int32_t n2, std::int32_t k, std::int32_t t, cudaStream_t stream);

// The sm_70 tensor-core route of the Q8_0 linears (ggml_q8_hmma.cuh): mma.sync.m8n8k4 over the
// GEMV's Q8_1 cast, with the one-column GEMV's bits in every column. Returns false, launching
// nothing, unless the build is sm_70, NINFER_GGML_Q8_HMMA is not 0, K is 2048 or 4096,
// ggml_q8_hmma_min_tokens(k) <= t <= kGgmlQ8HmmaMaxTokens, N is a multiple of 16 (any N for fp32)
// and w and x are 16-byte aligned. Needs no workspace.
std::int32_t ggml_q8_hmma_min_tokens(std::int32_t k);
bool ggml_q8_hmma_covers(std::int32_t k);
// A16 (W8A16) Q8_0 linears (ggml_q8_hmma.cu): on for a process whose model has NVFP4 experts (set_ggml_q8_a16, from
// the Qwen4 loader) or with NINFER_GGML_Q8_A16=1 (=0 forces it off). Under it every Q8_0 linear, pair and FP32 head
// below the tensor-core prefill width runs with its activations kept at 16 bits (binary16 under a power-of-two
// group scale; exact for values at least 2^-31 of the group's largest) on the tensor cores (K = 2048, 4096) or in FP32 (K <= 512): no Q8_1 cast.
bool ggml_q8_a16_enabled();
void set_ggml_q8_a16(bool on);
// How many A16 calls found no route and returned false (the caller then casts to Q8_1; reported once on stderr).
std::uint64_t ggml_q8_a16_fallbacks();
// Any t >= 1 (calls of more than 16 columns run in chunks of 16); w2 / out2 null for one matrix. False when the
// shape has no A16 route (then nothing ran).
bool ggml_q8_a16_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x, __nv_bfloat16* out1,
                        __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2, std::int32_t k, std::int32_t t,
                        bool residual, cudaStream_t stream);
bool ggml_q8_a16_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n, std::int32_t k,
                             std::int32_t t, cudaStream_t stream);

bool ggml_q8_hmma_launch(const std::uint8_t* w, const __nv_bfloat16* x, __nv_bfloat16* out, std::int32_t n,
                         std::int32_t k, std::int32_t t, bool residual, cudaStream_t stream);
bool ggml_q8_hmma_pair_launch(const std::uint8_t* w1, const std::uint8_t* w2, const __nv_bfloat16* x,
                              __nv_bfloat16* out1, __nv_bfloat16* out2, std::int32_t n1, std::int32_t n2,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);
bool ggml_q8_hmma_fp32_launch(const std::uint8_t* w, const __nv_bfloat16* x, float* out, std::int32_t n,
                              std::int32_t k, std::int32_t t, cudaStream_t stream);

// Wide route: int8 tensor-core GEMM over the Q8_1 activation in (xq, xd), written by
// ggml_quantize_q8_1_launch. Requires n % 128 == 0 and k % 128 == 0.
template <QType F>
void ggml_mmq_launch(const std::uint8_t* w, const std::int8_t* xq, const float* xd,
                     __nv_bfloat16* out, std::int32_t n, std::int32_t k, std::int32_t t,
                     bool residual, cudaStream_t stream);

// The Q8_1 cast of a BF16 [K,T] activation: xq int8 [T][K] (row t at xq + t k) and one FP32 scale
// per 32 values, xd [T][K / 32]. k % 32 == 0.
void ggml_quantize_q8_1_launch(const __nv_bfloat16* x, std::int32_t k, std::int32_t t,
                               std::int8_t* xq, float* xd, cudaStream_t stream);

} // namespace ninfer::ops::detail
