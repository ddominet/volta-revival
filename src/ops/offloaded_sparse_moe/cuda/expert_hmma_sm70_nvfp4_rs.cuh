// Role-split fused NVFP4 expert kernels for sm_70 (included inside expert_hmma_sm70.cu's anonymous namespace, after
// expert_hmma_sm70_q6_rs.cuh, whose tile shape, operand buffers, HMMA role and epilogue they share).
//
// The Q6_K role-split kernel with the staging warps' weight decode replaced. NVFP4 rows (llama.cpp's export of a
// ModelOpt checkpoint) are 36-byte blocks of 64 values: four UE4M3 scales (one per 16 values), then four 8-byte groups
// whose byte j holds values j (low nibble) and j + 8 (high nibble) of the group. A 256-value super-block is four
// blocks, 144 bytes = nine 16-byte chunks, and every super-block of every row is 16-byte aligned (rows are 1,152 or
// 288 bytes, records 16-byte aligned), so the raw area takes whole chunks with no skew to shift out.
//
// Each 16-value group becomes FP16 exactly: the E2M1 code's FP16 high byte from a register table (0 0.5 1 1.5 2 3 4
// 6 and their negatives), times the group's UE4M3 scale as FP16 (every product has at most 5 significant bits and lies
// in 2^-10 .. 2688). The expert's per-matrix factors (MoeExpertSource::expert_scales, a ModelOpt weight_scale_2) scale
// the FP32 results: gate and up before SwiGLU, down before the BF16 rounding.

constexpr int kNvRsRawLd  = 9;  // uint4s a row of the shared raw area: one super-block (odd: 4-way access)
constexpr int kNvRsChunks = 9;  // 16-byte chunks of a super-block
constexpr int kNvRsSmemK  = (kRsBufs * (kRsABuf + kRsBBuf) + kRsRows * kNvRsRawLd) * 16;
constexpr int kNvRsSmem   = (kNvRsSmemK > kRsSmemC ? kNvRsSmemK : kRsSmemC) + kRsCols * 4;
static_assert(kNvRsSmem <= 96 * 1024, "one CTA's shared memory on sm_70");

// A UE4M3 scale byte as an FP16 pair (0x7F, NaN, as 0 like ggml; the sign bit ignored): the narrow kernels' value.
__device__ __forceinline__ __half2 nvfp4_rs_scale(std::uint32_t byte) {
    return __float2half2_rn(2.0F * device::nvfp4_scale_half(byte));
}

// One 16-value group (its two words of nibbles) as FP16 times c: values 0-7 in lo8, 8-15 in hi8, in K order.
__device__ __forceinline__ void nvfp4_rs_group(std::uint32_t w0, std::uint32_t w1, __half2 c,
                                               const std::uint32_t (&table)[4], uint4& lo8, uint4& hi8) {
    const int2 a = ggml::iq4_lookup(static_cast<int>(w0), table); // .x values 0-3, .y values 8-11
    const int2 b = ggml::iq4_lookup(static_cast<int>(w1), table); // .x values 4-7, .y values 12-15
    const auto pair = [&](int high_bytes, std::uint32_t sel) {
        const std::uint32_t v = __byte_perm(static_cast<std::uint32_t>(high_bytes), 0U, sel);
        const __half2 h       = __hmul2(*reinterpret_cast<const __half2*>(&v), c);
        return *reinterpret_cast<const std::uint32_t*>(&h);
    };
    lo8 = make_uint4(pair(a.x, 0x1404U), pair(a.x, 0x3424U), pair(b.x, 0x1404U), pair(b.x, 0x3424U));
    hi8 = make_uint4(pair(a.y, 0x1404U), pair(a.y, 0x3424U), pair(b.y, 0x1404U), pair(b.y, 0x3424U));
}

// XBf16 (gate/up): x is read as BF16 and converted in the staging warps (bf16x8_to_f16x8, the same bits as the
// precast copy), for calls of several passes, where `outputs` cannot hold the precast x. Probe (measurement only):
// 1 skips the weight decode (the raw words go to the tile), 2 skips the HMMA.
template <bool GateUp, bool XBf16 = false, int Probe = 0>
__global__ void __launch_bounds__(kRsThreads, 1)
    nvfp4_rs_kernel(const __half* __restrict__ x_f16, MoeDispatch dispatch, MoeExpertSource source, RecordLayout g,
                    const std::uint8_t* const* __restrict__ job_records, const std::int32_t* __restrict__ flags,
                    int base, int top_k, float* __restrict__ h_rows, bf16* __restrict__ outputs, int skip_upto) {
    constexpr int kSb     = kSuperBytes<QType::GGML_NVFP4>; // 144
    constexpr int kK      = GateUp ? kHidden : kIntermediate;
    constexpr int kSteps  = kK / 32;
    constexpr int kSupers = kK / 256;
    constexpr int kRowB   = kSb * kSupers;
    static_assert(kRowB % 16 == 0 && kSb % 16 == 0, "NVFP4 super-blocks are whole 16-byte chunks");
    const int job = base + static_cast<int>(blockIdx.z);
    if (job >= *dispatch.job_count || (flags != nullptr && flags[job] != 0)) { return; }
    const int expert = dispatch.jobs[job];
    const int first  = dispatch.offsets[expert];
    const int count  = dispatch.offsets[expert + 1] - first;
    if (count <= skip_upto) { return; }
    const int pass0 = static_cast<int>(blockIdx.y) * kRsCols;
    if (pass0 >= count) { return; }

    const int m0               = static_cast<int>(blockIdx.x) * (GateUp ? kRsRows / 2 : kRsRows);
    const std::uint8_t* record = record_of(source, job_records, expert, job);
    const std::uint8_t* rows0  = record + (GateUp ? 0U : g.down_offset) + static_cast<std::size_t>(m0) * kRowB;
    const long up_delta        = GateUp ? static_cast<long>(g.up_offset) - static_cast<long>(kRsRows / 2) * kRowB : 0L;
    const float* factors       = source.expert_scales + 3 * expert;

    extern __shared__ __align__(16) unsigned char smem[];
    uint4* As   = reinterpret_cast<uint4*>(smem);
    uint4* Bs   = As + kRsBufs * kRsABuf;
    uint4* raw4 = Bs + kRsBufs * kRsBBuf;
    float* Cs   = reinterpret_cast<float*>(smem);
    std::int32_t* out_col = reinterpret_cast<std::int32_t*>(smem + (kNvRsSmemK > kRsSmemC ? kNvRsSmemK : kRsSmemC));

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    for (int pass = pass0; pass < count; pass += static_cast<int>(gridDim.y) * kRsCols) {
        const int n = min(kRsCols, count - pass);
        if (warp < kRsMmaWarps) {
            // ---------------- HMMA role (as q6_rs_kernel) ----------------
            const int wm = warp & 1, wn = warp >> 1;
            const int qp = (lane >> 2) & 3, hi = (lane >> 4) & 1, pos = (lane & 3) + 4 * hi;
            const int qm = qp & 1, qn = qp >> 1;
            const uint4* a0 = As + rs_perm(wm * 64 + qm * 8 + pos);
            const uint4* b0 = Bs + rs_perm(wn * 64 + qn * 8 + pos);
            const int nin   = min(4, max(0, (n - wn * 64 + 15) >> 4));
            float acc[4][4][8];
#pragma unroll
            for (int im = 0; im < 4; ++im)
#pragma unroll
                for (int in = 0; in < 4; ++in)
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[im][in][e] = 0.0F; }
            __syncthreads(); // the raw area holds super-block 0
            __syncthreads(); // buffers 0 and 1 hold K steps 0 and 1
            if (Probe == 2) {
#pragma unroll 1
                for (int s = 0; s < kSteps; s += 2) { __syncthreads(); }
            } else if (nin == 4) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 4; ++in)
#pragma unroll
                            for (int im = 0; im < 4; ++im) {
                                mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                            }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else if (nin > 0) {
#pragma unroll 1
                for (int s = 0; s < kSteps; ++s) {
                    const uint4* a = a0 + (s & 3) * kRsABuf;
                    const uint4* b = b0 + (s & 3) * kRsBBuf;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 fa[4], fb[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            fa[i] = a[c * kRsALd + i * 16];
                            fb[i] = b[c * kRsBLd + i * 16];
                        }
#pragma unroll
                        for (int in = 0; in < 3; ++in) {
                            if (in < nin) {
#pragma unroll
                                for (int im = 0; im < 4; ++im) {
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].x, fa[im].y, fb[in].x, fb[in].y);
                                    mma_m8n8k4_row_col(acc[im][in], fa[im].z, fa[im].w, fb[in].z, fb[in].w);
                                }
                            }
                        }
                    }
                    if (s & 1) { __syncthreads(); }
                }
            } else {
#pragma unroll 1
                for (int s = 0; s < kSteps; s += 2) { __syncthreads(); }
            }
            const int row_a = (lane & 1) | (4 * hi), col_a = 2 * ((lane >> 1) & 1);
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                if (in < nin) {
#pragma unroll
                    for (int im = 0; im < 4; ++im)
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int r = wm * 64 + im * 16 + qm * 8 + row_a + (e & 2);
                            const int c = wn * 64 + in * 16 + qn * 8 + col_a + (e & 1) + 4 * (e >> 2);
                            Cs[c * kRsCLd + r] = acc[im][in][e];
                        }
                }
            }
        } else {
            // ---------------- staging role ----------------
            const int ts = tid - kRsMmaWarps * 32; // decodes weight row ts
            const int lc = ts & 3, cg = ts >> 2;
            const uint4* xq[4];
            bool live[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = cg + 32 * j;
                live[j]       = col < n;
                const int e   = first + pass + (live[j] ? col : 0);
                if constexpr (GateUp) {
                    const int token = dispatch.entries[e] / top_k; // x_f16 holds BF16 values when XBf16
                    xq[j] = reinterpret_cast<const uint4*>(x_f16 + static_cast<std::size_t>(token) * kHidden) + lc;
                } else {
                    xq[j] = reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(
                                h_rows + static_cast<std::size_t>(e) * kIntermediate)) + lc;
                }
            }
            if constexpr (!GateUp) { out_col[ts] = ts < n ? __ldg(&dispatch.entries[first + pass + ts]) : 0; }
            uint4* a_dst0 = As + rs_perm(ts);
            uint4* b_dst0 = Bs + lc * kRsBLd + rs_perm(cg);
            // Raw staging as the Q6_K kernel's: slot i (of 16) of this thread is chunk `part` of row rrow0 + 2 i, so a
            // warp instruction reads two rows' consecutive chunks; nine real chunks a row (lanes of parts 9-15 idle).
            const int part  = ts & 15;
            const int rrow0 = (ts & ~31) + ((ts >> 4) & 1);
            const std::uint8_t* rbase =
                rows0 + static_cast<std::size_t>(rrow0) * kRowB + (rrow0 >= 64 ? up_delta : 0L) + 16 * part;
            uint4* rdst        = raw4 + rrow0 * kNvRsRawLd + part;
            const bool carrier = part < kNvRsChunks;
            const auto raw_ldg = [&](int sb, int i) -> uint4 {
                return __ldg(reinterpret_cast<const uint4*>(rbase + static_cast<std::size_t>(sb) * kSb +
                                                            static_cast<std::size_t>(2 * i) * kRowB));
            };
            const auto raw_sts = [&](int i, uint4 v) { rdst[2 * i * kNvRsRawLd] = v; };
            uint4 xb[4];
            const auto x_load = [&]() {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if constexpr (XBf16) {
                        xb[j] = live[j] ? bf16x8_to_f16x8(__ldg(xq[j])) : make_uint4(0, 0, 0, 0);
                    } else {
                        xb[j] = live[j] ? __ldg(xq[j]) : make_uint4(0, 0, 0, 0);
                    }
                    xq[j] += 4;
                }
            };
            // The current super-block of row ts: block b's scale word at 9 b, its eight nibble words after it.
            std::uint32_t bk[36];
            const auto take_row = [&]() {
#pragma unroll
                for (int i = 0; i < kNvRsChunks; ++i) {
                    const uint4 ch = raw4[ts * kNvRsRawLd + i];
                    bk[4 * i] = ch.x; bk[4 * i + 1] = ch.y; bk[4 * i + 2] = ch.z; bk[4 * i + 3] = ch.w;
                }
            };
            std::uint32_t table[4];
            table[0] = 0x3E3C3800U; // FP16 high bytes of the E2M1 values 0 0.5 1 1.5 | 2 3 4 6 | negatives
            table[1] = 0x46444240U;
            table[2] = 0xBEBCB880U;
            table[3] = 0xC6C4C2C0U;
            uint4 rp[4];
            x_load();
            if (carrier) {
                uint4 r0[16];
#pragma unroll
                for (int i = 0; i < 16; ++i) { r0[i] = raw_ldg(0, i); }
#pragma unroll
                for (int i = 0; i < 16; ++i) { raw_sts(i, r0[i]); }
            }
            __syncthreads();
#pragma unroll 1
            for (int sb = 0; sb < kSupers; ++sb) {
                take_row();
#pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const int buf = sub & 3;
                    const int blk = 9 * (sub >> 1), h = sub & 1; // block sub / 2, its half h: groups 2 h and 2 h + 1
                    const std::uint32_t sc = bk[blk];
                    uint4* a_dst = a_dst0 + buf * kRsABuf;
                    uint4 lo8, hi8;
                    if constexpr (Probe == 1) {
                        a_dst[0] = make_uint4(bk[blk + 1 + 4 * h], bk[blk + 2 + 4 * h], sc, 0);
                        a_dst[kRsALd] = make_uint4(sc, bk[blk + 2 + 4 * h], 0, 0);
                        a_dst[2 * kRsALd] = make_uint4(bk[blk + 3 + 4 * h], sc, 0, 0);
                        a_dst[3 * kRsALd] = make_uint4(bk[blk + 4 + 4 * h], 0, sc, 0);
                    } else {
                    nvfp4_rs_group(bk[blk + 1 + 4 * h], bk[blk + 2 + 4 * h], nvfp4_rs_scale((sc >> (16 * h)) & 0xFFU),
                                   table, lo8, hi8);
                    a_dst[0] = lo8;
                    a_dst[kRsALd] = hi8;
                    nvfp4_rs_group(bk[blk + 3 + 4 * h], bk[blk + 4 + 4 * h],
                                   nvfp4_rs_scale((sc >> (16 * h + 8)) & 0xFFU), table, lo8, hi8);
                    a_dst[2 * kRsALd] = lo8;
                    a_dst[3 * kRsALd] = hi8;
                    }
                    uint4* b_dst = b_dst0 + buf * kRsBBuf;
#pragma unroll
                    for (int j = 0; j < 4; ++j) { b_dst[32 * j] = xb[j]; }
                    if (sb * 8 + sub + 1 < kSteps) { x_load(); }
                    // The next super-block's raw, on the Q6_K kernel's schedule (loads in sub-steps 1..6, each stored
                    // a sub-step later; this block's rows were taken before sub-step 1's barrier).
                    if (sb + 1 < kSupers && carrier) {
                        if (sub == 2 || sub == 3) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) { raw_sts(4 * (sub - 2) + q, rp[q]); }
                        } else if (sub >= 4) {
                            raw_sts(2 * sub, rp[0]);
                            raw_sts(2 * sub + 1, rp[1]);
                        }
                        if (sub == 1) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) { rp[q] = raw_ldg(sb + 1, q); }
                        } else if (sub == 2) {
#pragma unroll
                            for (int q = 0; q < 4; ++q) { rp[q] = raw_ldg(sb + 1, 4 + q); }
                        } else if (sub >= 3 && sub <= 6) {
                            rp[0] = raw_ldg(sb + 1, 2 * sub + 2);
                            rp[1] = raw_ldg(sb + 1, 2 * sub + 3);
                        }
                    }
                    if (sub & 1) { __syncthreads(); }
                }
            }
            __syncthreads(); // the HMMA warps' last step
        }
        __syncthreads(); // the result tile is whole
        if constexpr (GateUp) {
            const float fg = __ldg(factors), fu = __ldg(factors + 1);
            const int u0   = m0;
            for (int idx = tid; idx < kRsCols * 8; idx += kRsThreads) {
                const int c = idx >> 3, k8 = (idx & 7) * 8;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + k8;
                    const float4 g0 = *reinterpret_cast<const float4*>(col), g1 = *reinterpret_cast<const float4*>(col + 4);
                    const float4 v0 = *reinterpret_cast<const float4*>(col + 64), v1 = *reinterpret_cast<const float4*>(col + 68);
                    float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    float uv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        gv[i] = canon::mul_rn(gv[i], fg);
                        uv[i] = canon::mul_rn(uv[i], fu);
                    }
                    float hv[8];
                    rs_silu8(gv, hv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { hv[i] = saturate_f16(canon::mul_rn(hv[i], uv[i])); }
                    uint4 packed;
                    auto* h2 = reinterpret_cast<__half2*>(&packed);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { h2[i] = __floats2half2_rn(hv[2 * i], hv[2 * i + 1]); }
                    const std::size_t entry = static_cast<std::size_t>(first + pass + c);
                    auto* dst_h = reinterpret_cast<__half*>(h_rows + entry * kIntermediate) + u0 + k8;
                    *reinterpret_cast<uint4*>(dst_h) = packed;
                }
            }
        } else {
            const float fd = __ldg(factors + 2);
            for (int idx = tid; idx < kRsCols * 16; idx += kRsThreads) {
                const int c = idx >> 4, v = idx & 15;
                if (c < n) {
                    const float* col = Cs + c * kRsCLd + 8 * v;
                    const float4 f0 = *reinterpret_cast<const float4*>(col), f1 = *reinterpret_cast<const float4*>(col + 4);
                    const float fv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
                    uint4 packed;
                    auto* o = reinterpret_cast<std::uint16_t*>(&packed);
#pragma unroll
                    for (int i = 0; i < 8; ++i) { o[i] = canon::f32_to_bf16_rn(canon::mul_rn(fv[i], fd)); }
                    const int column = out_col[c];
                    reinterpret_cast<uint4*>(outputs + static_cast<std::size_t>(column) * kHidden + m0)[v] = packed;
                }
            }
        }
        __syncthreads(); // the next pass reuses the tile
    }
}
