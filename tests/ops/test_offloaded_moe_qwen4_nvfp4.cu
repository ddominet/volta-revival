// NVFP4 routed experts at Qwen4-35B-A3B's expert shape [256, 2048, 512] top-8 (GGML_REC_NVFP4_NVFP4: llama.cpp's
// export of a ModelOpt NVFP4 checkpoint such as nvidia/Qwen4-35B-A3B-NVFP4), with per-expert factors
// (MoeExpertSource::expert_scales, the checkpoint's weight_scale_2 of gate, up and down).
//
// Random banks whose UE4M3 half scales are realistic, plus a share of extreme ones (exponent 0 to 15, the 0x00 and
// 0x7F zero codes, the sign bit set, halves of one sub-block far apart: the split-scale accumulate), and random
// factors. Widths 1, 3, 8, 9, 64, 1024 and 4608 in five placements (resident, zero-copy, staged, staged with
// zero-copy misses, mixed with the precast input) and both entries, bit for bit among themselves; sampled entries
// against an FP64 oracle of offloaded_sparse_moe.h's formula with the factors (A8 casts on the canonical route; on
// sm_70's FP16 tensor-core route, when it serves NVFP4, the exact value within that route's criterion). CPU-served
// misses (the miss service with the host factors) bit for bit against the GPU, and the scalar and AVX2 CPU routes
// against each other. Refusals: no factors (GPU, CPU route, miss service).
//
// --small: widths 1 and 9.

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ggml_blocks_decode.h"
#include "ninfer/ops/offloaded_sparse_moe.h"
#include "offloaded_moe_fixtures.h"
#include "ops/offloaded_sparse_moe/cuda/expert_hmma_sm70.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::moe;
namespace ops = ninfer::ops;

constexpr om::MoeShape kShape = om::kQwen4A3bShape;
constexpr int kH = kShape.hidden, kI = kShape.intermediate;
constexpr int kExperts = 256, kTopK = 8;
constexpr QType kFormat = QType::GGML_REC_NVFP4_NVFP4;

bool g_small = false;

// The engine's NVFP4 tensor-core threshold (moe_layer.cu): calls of at least this many columns use the FP16 tensor
// cores.
int nvfp4_tensor_core_columns() {
    const char* v = std::getenv("NINFER_SM70_MOE_NVFP4_TC_COLUMNS");
    const int n   = v != nullptr && *v != '\0' ? std::atoi(v) : 0;
    return n >= 1 ? n : 2;
}

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Pinned {
    std::uint8_t* host   = nullptr;
    std::uint8_t* device = nullptr;
    explicit Pinned(std::size_t bytes) {
        cuda_ok(cudaHostAlloc(reinterpret_cast<void**>(&host), bytes, cudaHostAllocMapped | cudaHostAllocPortable),
                "cudaHostAlloc");
        cuda_ok(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device), host, 0), "cudaHostGetDevicePointer");
    }
    ~Pinned() { cudaFreeHost(host); }
    Pinned(const Pinned&)            = delete;
    Pinned& operator=(const Pinned&) = delete;
};

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
    std::vector<T> out(count);
    cuda_ok(cudaMemcpy(out.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return out;
}

// A UE4M3 scale byte: mostly exponents 4-11 (a ModelOpt block's amax / 6 under a weight_scale_2 of amax / 2688), one
// in 16 any byte at all (zero, subnormal, 0x7F, the sign bit set: ggml ignores it).
std::uint8_t scale_byte(std::mt19937& rng) {
    std::uniform_int_distribution<int> pick(0, 15), e(4, 11), m(0, 7), any(0, 255);
    if (pick(rng) == 0) { return static_cast<std::uint8_t>(any(rng)); }
    return static_cast<std::uint8_t>((e(rng) << 3) | m(rng));
}

void fill_nvfp4(std::uint8_t* out, std::size_t blocks, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    for (std::size_t b = 0; b < blocks; ++b) {
        std::uint8_t* p = out + b * 36;
        for (int s = 0; s < 4; ++s) { p[s] = scale_byte(rng); }
        for (int i = 4; i < 36; ++i) { p[i] = static_cast<std::uint8_t>(byte(rng)); }
    }
}

std::vector<std::uint8_t> random_record(std::mt19937& rng) {
    const auto g = om::record_geometry(kFormat, kShape);
    std::vector<std::uint8_t> r(g.bytes, 0);
    const std::size_t blocks = static_cast<std::size_t>(kI) * kH / 64;
    fill_nvfp4(r.data(), blocks, rng);
    fill_nvfp4(r.data() + g.up_offset, blocks, rng);
    fill_nvfp4(r.data() + g.down_offset, blocks, rng);
    return r;
}

std::vector<std::uint16_t> random_x(int columns, std::mt19937& rng) {
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(columns) * kH);
    for (auto& v : x) { v = bf16_bits(n(rng)); }
    std::uniform_int_distribution<int> at(0, kH - 1);
    for (int c = 0; c < columns; ++c) {
        for (int i = 0; i < 4; ++i) { x[static_cast<std::size_t>(c) * kH + at(rng)] = bf16_bits(12.0F * n(rng)); }
    }
    return x;
}

// FP64 oracle of one expert on one BF16 column: A8(x), gate and up rowdots times their factors, SwiGLU rounded to
// binary32, A8(h), the down rowdot times its factor. a8 false: no casts (the exact value).
std::vector<double> oracle(const std::uint8_t* record, const float* factors, const std::uint16_t* x, bool a8 = true) {
    const auto g       = om::record_geometry(kFormat, kShape);
    const auto span_of = [&](std::uint64_t offset, std::uint64_t bytes) {
        return std::span<const std::byte>(reinterpret_cast<const std::byte*>(record) + offset, bytes);
    };
    const auto gate = ninfer::test::ggml::decode_blocks(QType::GGML_NVFP4, span_of(0, g.gate_up_row_bytes * kI));
    const auto up   = ninfer::test::ggml::decode_blocks(QType::GGML_NVFP4, span_of(g.up_offset, g.gate_up_row_bytes * kI));
    const auto down = ninfer::test::ggml::decode_blocks(QType::GGML_NVFP4, span_of(g.down_offset, g.down_row_bytes * kH));
    std::vector<float> xf(kH);
    for (int i = 0; i < kH; ++i) { xf[i] = bf16_value(x[i]); }
    std::vector<double> xa(kH);
    for (int s = 0; s < kH / 32; ++s) {
        std::int8_t q[32];
        const double d = a8_cast(xf.data() + 32 * s, 32, q);
        for (int j = 0; j < 32; ++j) { xa[32 * s + j] = a8 ? d * q[j] : xf[32 * s + j]; }
    }
    std::vector<float> h(kI);
    for (int r = 0; r < kI; ++r) {
        double gv = 0.0, uv = 0.0;
        for (int k = 0; k < kH; ++k) {
            gv += static_cast<double>(gate[static_cast<std::size_t>(r) * kH + k]) * xa[k];
            uv += static_cast<double>(up[static_cast<std::size_t>(r) * kH + k]) * xa[k];
        }
        h[r] = static_cast<float>(silu(gv * factors[0]) * (uv * factors[1]));
    }
    std::vector<double> ha(kI);
    for (int s = 0; s < kI / 32; ++s) {
        std::int8_t q[32];
        const double d = a8_cast(h.data() + 32 * s, 32, q);
        for (int j = 0; j < 32; ++j) { ha[32 * s + j] = a8 ? d * q[j] : h[32 * s + j]; }
    }
    std::vector<double> y(kH);
    for (int r = 0; r < kH; ++r) {
        double sum = 0.0;
        for (int k = 0; k < kI; ++k) { sum += static_cast<double>(down[static_cast<std::size_t>(r) * kI + k]) * ha[k]; }
        y[r] = sum * factors[2];
    }
    return y;
}

struct Routed {
    DeviceBuffer logits, ids, weights, shared_gate, dispatch;
    ops::MoeRouting routing;
    ops::MoeDispatch view;
    std::vector<std::int32_t> host_ids;

    // share: how much of the logits' spread every column has in common (0: independent top-k sets; near 1: the
    // columns route to the same experts, so a job holds most of the call's columns).
    Routed(int t, std::mt19937& rng, float share = 0.0F)
        : logits(static_cast<std::size_t>(kExperts + 1) * t * 4), ids(static_cast<std::size_t>(kTopK) * t * 4),
          weights(static_cast<std::size_t>(kTopK) * t * 4), shared_gate(static_cast<std::size_t>(t) * 4),
          dispatch(ops::moe_dispatch_bytes(kExperts, kTopK * t)) {
        routing.ids         = Tensor(ids.p, DType::I32, {kTopK, t});
        routing.weights     = Tensor(weights.p, DType::FP32, {kTopK, t});
        routing.shared_gate = Tensor(shared_gate.p, DType::FP32, {t});
        view                = ops::carve_moe_dispatch(dispatch.p, kExperts, kTopK * t);
        std::normal_distribution<float> n(0.0F, 2.0F);
        std::vector<float> host_logits(static_cast<std::size_t>(kExperts + 1) * t), common(kExperts + 1);
        for (auto& v : common) { v = n(rng); }
        for (std::size_t i = 0; i < host_logits.size(); ++i) {
            host_logits[i] = (1.0F - share) * n(rng) + share * common[i % (kExperts + 1)];
        }
        logits.copy_from_host(host_logits.data(), host_logits.size() * 4);
        const Tensor lt(logits.p, DType::FP32, {kExperts + 1, t});
        ops::moe_route_dispatch(lt, kTopK, routing, view, nullptr, nullptr);
        cuda_ok(cudaDeviceSynchronize(), "route/dispatch");
        host_ids = download<std::int32_t>(ids.p, static_cast<std::size_t>(kTopK) * t);
    }
};

struct Placement {
    const char* name;
    int resident_every;
    int staging_slots;
    int zero_copy_misses;
    bool precast;
};

constexpr Placement kPlacements[] = {
    {"device", 1, 0, 0, false},
    {"zero-copy", 0, 0, 0, false},
    {"staged-4", 0, 4, 0, false},
    {"staged-8-zero-copy-2", 0, 8, 2, false},
    {"mixed-staged-3-precast", 3, 3, 0, true},
};

struct Bank {
    std::uint64_t stride = 0;
    std::vector<std::vector<std::uint8_t>> records;
    std::vector<float> factors; // [E][3]
    std::unique_ptr<Pinned> pinned;
    std::unique_ptr<DeviceBuffer> frames, scales;
};

Bank make_bank(std::mt19937& rng) {
    Bank b;
    for (int e = 0; e < kExperts; ++e) { b.records.push_back(random_record(rng)); }
    std::uniform_real_distribution<float> f(-11.0F, -7.0F); // 2^-11 .. 2^-7 (weight_scale_2 = amax / 2688)
    for (int i = 0; i < 3 * kExperts; ++i) { b.factors.push_back(std::exp2(f(rng))); }
    b.stride = (om::record_geometry(kFormat, kShape).bytes + 255) / 256 * 256;
    std::vector<std::uint8_t> flat(static_cast<std::size_t>(kExperts) * b.stride, 0);
    for (int e = 0; e < kExperts; ++e) {
        std::memcpy(flat.data() + static_cast<std::size_t>(e) * b.stride, b.records[e].data(), b.records[e].size());
    }
    b.pinned = std::make_unique<Pinned>(flat.size());
    std::memcpy(b.pinned->host, flat.data(), flat.size());
    b.frames = std::make_unique<DeviceBuffer>(flat.size());
    b.frames->copy_from_host(flat.data(), flat.size());
    b.scales = std::make_unique<DeviceBuffer>(b.factors.size() * 4);
    b.scales->copy_from_host(b.factors.data(), b.factors.size() * 4);
    return b;
}

ops::MoeExpertSource base_source(const Bank& bank, const void* frames) {
    ops::MoeExpertSource source;
    source.format        = kFormat;
    source.frame_base    = static_cast<const std::uint8_t*>(bank.frames->p);
    source.frames        = static_cast<const std::int32_t*>(frames);
    source.host_records  = bank.pinned->device;
    source.record_stride = bank.stride;
    source.expert_scales = static_cast<const float*>(bank.scales->p);
    return source;
}

std::vector<std::uint16_t> run(const Bank& bank, const Placement& p, const Routed& r, const DeviceBuffer& x_dev,
                               int columns, bool narrow, const ops::MoeCpuChannel* cpu = nullptr,
                               bool separate_wait = false) {
    const int max_jobs = std::min(kExperts, kTopK * columns);
    std::vector<std::int32_t> frames(kExperts, -1);
    for (int e = 0; e < kExperts; ++e) {
        if (p.resident_every > 0 && e % p.resident_every == 0) { frames[e] = e; }
    }
    DeviceBuffer d_frames(frames.size() * 4);
    d_frames.copy_from_host(frames.data(), frames.size() * 4);
    std::unique_ptr<DeviceBuffer> staging;
    if (p.staging_slots > 0) { staging = std::make_unique<DeviceBuffer>(bank.stride * p.staging_slots); }
    const std::size_t bytes =
        narrow ? ops::moe_experts_narrow_workspace_bytes(kShape, max_jobs, kTopK * columns, columns, p.precast)
               : ops::moe_experts_workspace_bytes(max_jobs, kTopK * columns, columns, p.precast);
    DeviceBuffer workspace(bytes);
    cuda_ok(cudaMemset(workspace.p, 0xA5, workspace.bytes), "poison the workspace");
    DeviceBuffer outputs(static_cast<std::size_t>(kTopK) * columns * kH * 2);
    cuda_ok(cudaMemset(outputs.p, 0xFF, outputs.bytes), "poison the outputs");
    ops::MoeExpertSource source = base_source(bank, d_frames.p);
    source.staging_base         = staging ? static_cast<std::uint8_t*>(staging->p) : nullptr;
    source.staging_slots        = p.staging_slots;
    source.zero_copy_misses     = p.zero_copy_misses;
    source.precast_input        = p.precast;
    if (cpu != nullptr) { source.cpu = *cpu; }
    const Tensor x(x_dev.p, DType::BF16, {kH, columns});
    Tensor out(outputs.p, DType::BF16, {kH, kTopK * columns});
    if (narrow) {
        ops::moe_experts_narrow(kShape, x, r.view, source, kTopK, max_jobs, workspace.p, out, nullptr, !separate_wait);
    } else {
        ops::moe_experts(x, r.view, source, kTopK, max_jobs, workspace.p, out, nullptr, !separate_wait);
    }
    if (separate_wait) { ops::moe_experts_cpu_wait(x, r.view, source, max_jobs, workspace.p, out, nullptr); }
    cuda_ok(cudaDeviceSynchronize(), p.name);
    return download<std::uint16_t>(outputs.p, static_cast<std::size_t>(kTopK) * columns * kH);
}

template <class F>
bool refuses(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_refusals(const Bank& bank, std::mt19937& rng) {
    const Routed r(1, rng);
    const auto x = random_x(1, rng);
    DeviceBuffer x_dev(x.size() * 2);
    x_dev.copy_from_host(x.data(), x.size() * 2);
    std::vector<std::int32_t> frames(kExperts);
    for (int e = 0; e < kExperts; ++e) { frames[e] = e; }
    DeviceBuffer d_frames(frames.size() * 4);
    d_frames.copy_from_host(frames.data(), frames.size() * 4);
    DeviceBuffer workspace(ops::moe_experts_workspace_bytes(kTopK, kTopK, 1, false));
    DeviceBuffer outputs(static_cast<std::size_t>(kTopK) * kH * 2);
    const Tensor xt(x_dev.p, DType::BF16, {kH, 1});
    Tensor out(outputs.p, DType::BF16, {kH, kTopK});
    const ops::MoeExpertSource source = base_source(bank, d_frames.p);
    const auto call = [&](const ops::MoeExpertSource& s) {
        ops::moe_experts(xt, r.view, s, kTopK, kTopK, workspace.p, out, nullptr, true);
    };
    call(source);
    cuda_ok(cudaDeviceSynchronize(), "baseline");
    ops::MoeExpertSource none = source;
    none.expert_scales        = nullptr;
    check(refuses([&] { call(none); }), "NVFP4 records without per-expert factors are refused");
    om::CpuMissService::Options options;
    options.workers = 1;
    options.shape   = kShape;
    check(refuses([&] { om::CpuMissService service({{bank.pinned->host, bank.stride, kFormat}}, options); }),
          "a CPU miss layer of NVFP4 records without host factors is refused");
    std::vector<std::uint16_t> y(kH);
    const std::uint16_t* xs[1] = {x.data()};
    std::uint16_t* ys[1]       = {y.data()};
    check(refuses([&] {
              om::expert_forward_cpu(om::CpuIsa::kScalar, kFormat, kShape, bank.records[0].data(), 1, xs, ys);
          }),
          "the CPU route refuses NVFP4 records without factors");
    cuda_ok(cudaDeviceSynchronize(), "after the refusals");
    std::printf("nvfp4 refusals: ok\n");
}

void test_widths(const Bank& bank, std::mt19937& rng) {
    // CPU-served misses (Qwen4-35B-A3B's --cpu-verify-misses): the miss service over this bank with its host factors,
    // every miss offered to the CPU (no PCIe share) up to 4 jobs a call, the rest staged on the GPU in the same call.
    om::CpuMissService::Options cpu_options;
    cpu_options.workers      = 4;
    cpu_options.max_jobs     = 4;
    cpu_options.max_columns  = 64;
    cpu_options.pcie_divisor = 0;
    cpu_options.shape        = kShape;
    om::CpuMissService::Layer layer{bank.pinned->host, bank.stride, kFormat};
    layer.expert_scales = bank.factors.data();
    om::CpuMissService service({layer}, cpu_options);
    const ops::MoeCpuChannel channel   = service.channel(0);
    const std::uint64_t served_before  = service.served_experts();
    // (columns, share): independent routing at every width, and at verify widths routing the columns share, where
    // jobs hold up to all of the call's columns (the 16-column kernels' second group of 8, a group partly filled).
    struct Width {
        int columns;
        float share;
    };
    const std::vector<Width> widths = g_small ? std::vector<Width>{{1, 0.0F}, {9, 0.0F}, {12, 0.95F}}
                                              : std::vector<Width>{{1, 0.0F},  {3, 0.0F},    {8, 0.0F},    {9, 0.0F},
                                                                   {6, 0.95F}, {12, 0.95F},  {16, 0.95F},  {64, 0.0F},
                                                                   {1024, 0.0F}, {4608, 0.0F}};
    const auto parts = om::record_geometry(kFormat, kShape);
    for (const Width& width : widths) {
        const int columns = width.columns;
        const Routed r(columns, rng, width.share);
        int widest_job = 0;
        {
            std::vector<int> per_expert(kExperts, 0);
            for (const std::int32_t e : r.host_ids) { widest_job = std::max(widest_job, ++per_expert[e]); }
        }
        const auto x = random_x(columns, rng);
        DeviceBuffer x_dev(x.size() * 2);
        x_dev.copy_from_host(x.data(), x.size() * 2);
        std::vector<std::vector<std::uint16_t>> results;
        for (const Placement& p : kPlacements) { results.push_back(run(bank, p, r, x_dev, columns, false)); }
        results.push_back(run(bank, kPlacements[2], r, x_dev, columns, true));
        // Each CPU-served run on its own must have had the CPU serve (the count is cumulative over the test).
        std::uint64_t served[3] = {service.served_experts(), 0, 0};
        results.push_back(run(bank, kPlacements[2], r, x_dev, columns, false, &channel));
        served[1] = service.served_experts();
        results.push_back(run(bank, kPlacements[1], r, x_dev, columns, true, &channel, /*separate_wait=*/true));
        served[2] = service.served_experts();
        if (columns <= cpu_options.max_columns) {
            check(served[1] > served[0], "nvfp4: the CPU served nothing in the staged run at T=" + std::to_string(columns));
            check(served[2] > served[1],
                  "nvfp4: the CPU served nothing in the zero-copy run at T=" + std::to_string(columns));
        }
        check(service.failure().empty(), "nvfp4: the CPU miss service failed: " + service.failure());
        // NVFP4 calls of two or more columns take the FP16 tensor cores (moe_layer.cu, nvfp4_tensor_core_columns),
        // CPU-served misses or not: a CPU-served run then mixes the tensor cores' bits with the CPU's canonical A16
        // ones, so it is held to the exact value, not to the device runs' bits.
        const bool tensor = om::hmma::enabled() && columns >= nvfp4_tensor_core_columns() &&
                            om::hmma::serves(parts.gate_up, parts.down);
        // On sm_70 a call this wide runs the FP16 tensor-core kernels unless the CPU serves misses: the placements
        // agree bit for bit among themselves, the CPU-served runs among themselves (canonical, as narrower calls).
        const std::size_t cpu  = std::size(kPlacements) + 1; // the first CPU-served run
        const bool split       = tensor && columns <= cpu_options.max_columns;
        for (std::size_t i = 1; i < results.size(); ++i) {
            const std::size_t ref = split && i >= cpu ? cpu : 0;
            if (i == ref || (tensor && i >= cpu)) { continue; }
            const std::size_t extra = i - std::size(kPlacements);
            const std::string name  = i < std::size(kPlacements) ? kPlacements[i].name
                                      : extra == 0              ? "moe_experts_narrow staged-4"
                                      : extra == 1              ? "staged-4 + CPU misses"
                                                                : "zero-copy + CPU misses, separate wait";
            check(results[i] == results[ref], "nvfp4: " + name + " differs from " +
                                                  (ref == 0 ? kPlacements[0].name : "staged-4 + CPU misses") +
                                                  " at T=" + std::to_string(columns));
        }
        if (tensor) {
            // At a tensor-core width a CPU-served run mixes the two arithmetics entry by entry: an entry the GPU
            // computed has the device run's bits, one the CPU served has the CPU route's canonical A16 bits for
            // that expert and column (expert_forward_cpu; its scalar and AVX2 routes agree, test_cpu_isas).
            const om::CpuIsa isa = om::best_cpu_isa();
            for (std::size_t run_index = cpu; run_index < results.size(); ++run_index) {
                int from_cpu = 0, from_gpu = 0;
                for (int entry = 0; entry < columns * kTopK; ++entry) {
                    const std::size_t at = static_cast<std::size_t>(entry) * kH;
                    if (std::equal(results[run_index].begin() + at, results[run_index].begin() + at + kH,
                                   results[0].begin() + at)) {
                        ++from_gpu;
                        continue;
                    }
                    const int expert = r.host_ids[entry], column = entry / kTopK;
                    std::vector<std::uint16_t> want(kH);
                    const std::uint16_t* xp[1] = {x.data() + static_cast<std::size_t>(column) * kH};
                    std::uint16_t* wp[1]       = {want.data()};
                    om::expert_forward_cpu(isa, kFormat, kShape, bank.records[expert].data(), 1, xp, wp,
                                           bank.factors.data() + 3 * expert);
                    check(std::equal(want.begin(), want.end(), results[run_index].begin() + at),
                          "nvfp4: entry " + std::to_string(entry) + " of CPU-served run " +
                              std::to_string(run_index - cpu) + " at T=" + std::to_string(columns) +
                              " has neither the GPU's bits nor the CPU route's");
                    ++from_cpu;
                }
                if (columns <= cpu_options.max_columns) {
                    check(from_cpu > 0, "nvfp4: CPU-served run " + std::to_string(run_index - cpu) + " at T=" +
                                            std::to_string(columns) + " has no CPU-computed entry");
                }
                std::printf("nvfp4+nvfp4      T=%-4d CPU-served run %zu: %d entries the GPU's bits, %d the CPU route's\n",
                            columns, run_index - cpu, from_gpu, from_cpu);
            }
        }
        std::map<int, int> sample;
        for (int slot = 0; slot < kTopK; ++slot) { sample[slot] = 1; }
        sample[(columns - 1) * kTopK] = 1;
        sample[(columns / 2) * kTopK + 3] = 1;
        double worst_norm = 0.0, worst_elem = 0.0;
        for (const auto& [entry, unused] : sample) {
            (void)unused;
            const int expert = r.host_ids[entry], column = entry / kTopK;
            const std::uint16_t* xc = x.data() + static_cast<std::size_t>(column) * kH;
            const float* f          = bank.factors.data() + 3 * expert;
            const auto got = [&](std::size_t run_index) {
                return std::span<const std::uint16_t>(results[run_index]).subspan(static_cast<std::size_t>(entry) * kH, kH);
            };
            const auto exact = oracle(bank.records[expert].data(), f, xc, false);
            double bound = 0.0;
            if (tensor) {
                const auto a8 = oracle(bank.records[expert].data(), f, xc, true);
                double diff = 0.0, norm = 0.0;
                for (std::size_t i = 0; i < exact.size(); ++i) {
                    diff += (a8[i] - exact[i]) * (a8[i] - exact[i]);
                    norm += exact[i] * exact[i];
                }
                bound = (norm > 0.0 ? std::sqrt(diff / norm) : 0.0) + 0x1p-8;
                const auto t = measure(got(0), exact);
                check(t.finite && t.normwise <= bound,
                      "nvfp4: entry " + std::to_string(entry) + " T=" + std::to_string(columns) +
                          ": the tensor-core route is outside its criterion against FP64 (normwise " +
                          std::to_string(t.normwise) + ")");
            }
            // The canonical run (the CPU-served one at a tensor-core width) against the exact value: NVFP4 is A16
            // (no A8 casts) on the canonical route.
            const bool canonical = !tensor || split;
            const auto c = measure(got(split ? cpu : 0), exact);
            check(canonical ? accept(c) : c.finite && c.normwise <= bound,
                  "nvfp4: entry " + std::to_string(entry) + " T=" + std::to_string(columns) +
                      " is outside its criterion against FP64 (normwise " + std::to_string(c.normwise) + ", worst " +
                      std::to_string(c.worst) + ")");
            worst_norm = std::max(worst_norm, c.normwise);
            worst_elem = std::max(worst_elem, c.worst);
        }
        std::printf("nvfp4+nvfp4      T=%-4d (widest job %d columns) %zu runs bit-identical; %zu entries vs FP64 (%s): "
                    "normwise %.2e, worst %.2e\n",
                    columns, widest_job, results.size(), sample.size(),
                    !tensor || split ? "exact, canonical A16" : "exact, tensor cores", worst_norm, worst_elem);
    }
    // The CPU really served some (a run that silently kept every miss on the GPU would pass the comparison).
    check(service.served_experts() > served_before, "nvfp4: the CPU served no expert");
    std::printf("nvfp4+nvfp4      CPU-served misses: %llu experts, bit-identical to the GPU\n",
                static_cast<unsigned long long>(service.served_experts() - served_before));
}

// The scalar and AVX2 CPU routes on whole experts with their factors: the same bits.
void test_cpu_isas(const Bank& bank, std::mt19937& rng) {
    if (!om::cpu_isa_supported(om::CpuIsa::kAvx2)) {
        std::printf("nvfp4 CPU routes: no AVX2 here, scalar only\n");
        return;
    }
    for (const int ncols : {1, 3, 8}) {
        const auto x = random_x(ncols, rng);
        for (const int e : {0, 77, 255}) {
            std::vector<std::uint16_t> ys(static_cast<std::size_t>(ncols) * kH), ya(ys.size(), 0xFFFF);
            const std::uint16_t* xp[om::kMaxColumns]{};
            std::uint16_t* sp[om::kMaxColumns]{};
            std::uint16_t* ap[om::kMaxColumns]{};
            for (int c = 0; c < ncols; ++c) {
                xp[c] = x.data() + static_cast<std::size_t>(c) * kH;
                sp[c] = ys.data() + static_cast<std::size_t>(c) * kH;
                ap[c] = ya.data() + static_cast<std::size_t>(c) * kH;
            }
            const float* f = bank.factors.data() + 3 * e;
            om::expert_forward_cpu(om::CpuIsa::kScalar, kFormat, kShape, bank.records[e].data(), ncols, xp, sp, f);
            om::expert_forward_cpu(om::CpuIsa::kAvx2, kFormat, kShape, bank.records[e].data(), ncols, xp, ap, f);
            check(ys == ya, "nvfp4: the AVX2 CPU route differs from the scalar one (expert " + std::to_string(e) +
                                ", " + std::to_string(ncols) + " columns)");
            const auto want = oracle(bank.records[e].data(), f, xp[0], false);
            check(accept(measure(std::span<const std::uint16_t>(ys).subspan(0, kH), want)),
                  "nvfp4: the CPU route is outside its criterion against FP64 (expert " + std::to_string(e) + ")");
        }
    }
    std::printf("nvfp4 CPU routes: scalar and AVX2 bit-identical, within the A16 criterion against the exact value\n");
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--small") { g_small = true; }
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    std::mt19937 rng(4040);
    const Bank bank = make_bank(rng);
    test_refusals(bank, rng);
    test_cpu_isas(bank, rng);
    test_widths(bank, rng);
    std::printf("offloaded_moe NVFP4 at [256, 2048, 512] top-8: ok\n");
    return 0;
}
