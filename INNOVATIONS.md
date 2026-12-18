# What made it fast

These changes raised Qwen4-35B-A3B prompt processing on one Tesla V100 from about 1,300 tok/s to 7,000, and decode
speed to 200 to 570 tok/s. Each figure is the effect measured when the change landed on the same card and host.
Gains are not additive, and some figures come from profiler GPU time rather than end-to-end runs. Details and
failed attempts are in [docs/maintainer/volta-port.md](docs/maintainer/volta-port.md).

Every item is part of the deployed configuration (`deploy/v100-qwen4/serve.sh two-sessions`): on by default or
enabled by the profile's flags. Items marked *extended* build on existing engine code and state what was already
there; all other items are new.
The baseline already included FP16 tensor-core kernels for expert layers, the wide attention route, the
hyper-connection mixer, the dense tensor-core route, partial RAM residency with expert lending, the elastic
attention cache, the MTP drafter, n-gram copy drafts up to 7 tokens, partial RAM storage for the
n-gram table, and prompt calls of 8,192 tokens.

Reference times for a cold 30,600-token prompt on this card: 11.4 s with the first all-VRAM expert build, 9.42 s
at the start of kernel work, 5.47 s after the tensor-core overhaul, and 4.08 s in the best clean run (7,510 tok/s).
Before this work, the engine ran a 261K prompt at 1,285 tok/s here with Q8_0 experts.

## Prompt processing

### Keeping the model on the card

1. **Every routed expert in VRAM.** At Q8_0, the 10,240 experts occupy 32.7 GiB and about 80% fit, forcing misses
   over PCIe or onto the CPU. At Q6_K, they occupy 24.6 GiB and 10,239 stay resident alongside a 524,288-token
   context. *Extended: the 6-bit re-encoding tool and full-residency design came from NInfer-3090; items 4 to 7
   build the runtime support around it.*
2. **Streaming experts by DMA.** Before all experts fit, the copy engine streamed missing experts from pinned RAM
   on a dedicated ring concurrently with kernel execution. Together with chunked gated-delta-net kernels and
   grouped CPU experts, prompt speed at 261K rose from 1,285 to 3,128 tok/s. *Extended: the expert stream existed;
   it now supports partial RAM residency.*
3. **An attention cache that grows on demand.** The KV pool starts at 420 MiB and reclaims expert frames only as
   context grows, evicting displaced experts back to RAM. One process can expose half a million tokens of context
   while keeping every expert resident for ordinary prompts. *Extended: the elastic pool came with the Qwen4 code;
   it now supports partial RAM residency and writes displaced experts back.*
4. **Lending frames to wide calls.** A fully resident expert cache leaves no free VRAM for a wide call's workspace,
   so it lends expert frames for the call and refills them afterwards. 30K prompt: 11.4 to 9.6 s. *Extended:
   lending existed for a partly resident cache; a fully resident cache now lends as well.*
5. **Workspace from free VRAM first.** When free VRAM is sufficient, the call allocates its workspace there and
   evicts nothing.
6. **No cold start.** Start-up populates every free frame, so the first prompt finds all experts in VRAM.
7. **No staging copies.** With every expert resident, kernels read expert records in place. At 30K this saved
   545 ms in gate/up, 149 ms in down and 42 ms in staging, and merged four prompt passes into one.

### Expert layers on Volta's tensor cores

The V100 provides FP16 tensor cores only, with no integer or BF16 tensor instructions.

8. **6-bit weights decoded in registers, multiplied on the tensor cores**, at every call width. Because Q6_K
   210-byte super-blocks fit poorly in block-level kernels, warp-level kernels were written first. *Extended:
   tensor-core expert kernels existed; Q6_K now uses them at every width.*
9. **Two blocks per SM over 128 columns.** 30K: 9.42 to 8.63 s; 121K: 37.8 to 34.5 s.
10. **Native `mma.sync` m8n8k4 kernels over 128 x 256 tiles**, packing the input to FP16 once into an otherwise
    unused buffer: 557 ms faster than the prior kernels at 30K.
11. **FP16 rows for wide jobs and a pre-cast input:** 155 ms saved in down, 70 ms in gate/up.
12. **Role-split kernels.** Separate warps handle decode and multiply. Follow-up changes eliminated register spills,
    added a branch-free SiLU, ran more column passes concurrently, batched two K steps per barrier and staged
    output columns in shared memory. 30K: 5.47 to 5.04 s across the first two steps; gate/up dropped from 797 to
    774 ms with the third.
13. **Routing fused with the input cast**, scheduled on SMs left idle by routing. This removed the separate cast
    kernel and cut routing from 12.2 to 11.3 µs.

### Attention

14. **Shared key/value tiles for several queries.** First two queries per tile (15K: 5.11 to 4.58 s combined with
    item 5), then a cooperative four-query kernel keeping softmax in registers across all 32 lanes at three blocks
    per SM. Attention at 30K dropped from 935 to 619 ms. *Extended: the tensor-core wide attention kernel existed,
    handling one query per block.*
15. **Fewer instructions around the tensor-core steps.** Replacing XOR swizzles with 272-byte row strides and
    loading and widening eight code words per stage cut attention from 620 to 498 ms (30K: 5.03 to 4.89 s).
16. **Less work per block.** Resolved each block's page once, sized score rows to the call's positions, prefetched
    keys a tile ahead, used one warp to derive tile rows and widened values without a subtraction. Combined with
    the gated-delta-net work in item 20, 30K dropped from 4.49 to 4.25 s.
17. **Index scoring on the tensor cores.**

### Dense layers and the rest of the model

18. **cuBLAS in FP16 with a scale that cannot overflow**, explicit Volta algorithm selection and 8,192-token
    slices. This cut 432 ms of GPU time at 30K. Large products now run at 87 to 91 TFLOPS against about 98 from
    cuBLAS on this card. *Extended: the tensor-core route existed; FP16 output, scaling and algorithm selection
    are new.*
19. **Hyper-connections.** Coalesced 64 x 64 up kernel; FP16 weight rows; cuBLAS down product with rows padded to
    16 (140 ms saved); single-barrier partials (101 ms saved in decode); inject and gate rows folded into the
    statistics launch; up product in 8,192-column slices; INT8 mixer weights, halving memory traffic. *Extended:
    the mixer already had Volta kernels; these changes modify them.*
20. **Gated delta net.** Chunked recurrence on FP16 WMMA, helper warps in the sequential kernel, register-held
    block inverse and prefetched loads.
21. **Small kernels.** Sliding-window vectorised causal convolution (46 ms saved), prefetched 64 x 128 tensor-core
    router projection (33 ms saved) and a split direct projection kernel that eliminates register spills (56 ms
    saved in decode).

### Call structure

22. **Wide calls.** Prompts execute in calls up to 16,384 tokens. Dropping mixer temporaries before the expert
    layers cut workspace to 72 KiB per token, so a 30K prompt finishes in two calls: 4.69 to 4.52 s. *Extended:
    calls were 8,192 tokens.*
23. **The n-gram table in RAM.** The 20 GB per-layer embedding table resides in unused RAM expert slots (4.89 to
    4.69 s), while a background thread reads the next call's rows during the current call. *Extended: roughly half
    the table fit in RAM before; now all of it fits, with background reads.*
24. **A short first call when the table is cold**, preventing a wide call from stalling on disk I/O.
25. **Less work around the call.** Drafter cells are written four times wider, the conversation checkpoint copies
    its pages after the first token instead of before, and FP32 to BF16 rounding uses an add and a shift: 4.25 to
    4.10 s combined.

## Writing

From the start of kernel work to release on this model file: math 187 to 244 tok/s, edited file 325 to 571, story
112 to 138, code 204.

26. **Seven drafts per step.** The built-in MTP drafter proposes up to seven tokens and the model verifies them in
    one pass (previously two or three on V100). *Extended: the drafter existed.*
27. **Copying up to 15 tokens per step.** When output repeats existing conversation text, each step verifies up to
    15 copied tokens instead of 7, with exact verification paths widened from 8 to 16 columns. Edited file: 325 to
    445 tok/s, reaching 571 with the remaining kernel work. *Extended: copy drafts existed, capped at 7 tokens.*
28. **Copying on a multi-session server.** Copy drafting previously disabled itself whenever more than one session
    was configured; it now runs whenever a single request decodes alone. Edited file on two sessions: 346 to
    570 tok/s.
29. **Faster single-token Q6_K kernels.** In-place gate/up decode (8 to 13% faster decode); aligned-word sub-block
    decode using a funnel shift and exact bitwise bias (4 to 7%, edited file 303 to 323 tok/s); dot products
    initialised from a shared activation sum.
30. **Less per step.** Kernel changes cut decode GPU time by 12.8%. Skipping staging launches on a full cache saved
    291 ms in the decode benchmark, alongside the single-barrier hyper-connection partials and split projection
    kernel above.

## Conversation checkpoints (0.24.0-v100-qwen4.3)

31. **Checkpoints off the critical path.** A checkpoint larger than half the RAM cache used to be written to disk
    before the request finished (8.6 s at 260K, 15.9 s at 500K, up to 77 s on a busy disk). It now goes to free
    RAM, up to 4 GiB more is written later from the GPU pages the request leaves, and those extra writes wait
    until no request runs, so they never compete with the n-gram reads of a prompt or an answer: 260K 50.2 to
    44.4 s, 500K 107.8 to 94.7 s to the first token.
32. **Shared history.** The end of the history before a final user message is a checkpoint boundary of its own,
    so separate questions after one document resume from it: 0.7 to 0.8 s each after a 260K document instead
    of a full re-read.
33. **A full store keeps new conversations.** A prompt that extends an earlier request's prompt counts as a
    conversation in use, so long one-off prompts no longer crowd out its checkpoints.

## Images and video (0.24.0-v100-qwen4.4)

34. **Images without giving up experts.** The vision tower (0.85 GiB) stays in pinned RAM and streams in for
    each image; the image is encoded in expert memory lent for about 0.15 s, after the experts there that
    live only on the card are copied to RAM. Every expert stays resident the rest of the time, so prefill
    and decode are unchanged (within 0.4% from 8K to 500K tokens), and smaller image buffers keep the full
    4 GiB RAM checkpoint cache.

## Correctness

These optimisations preserve model output within rounding, enforced by the checks below.

35. **Repeatable output.** The four-query attention kernel previously built its block set in thread completion
    order, shifting about 1% of outputs by one BF16 step between runs. It now builds the set in a fixed order,
    matching the single-thread reference bit for bit at the same speed.
36. **Exhaustively checked shortcuts.** Add-and-shift BF16 rounding and branch-free SiLU were verified against the
    originals across all 2^32 inputs.
37. **Exact speculative decoding (Q6).** The model verifies every drafted or copied token, and on Q6 tests check
    output token for token against plain decoding, including on a two-session server (on NVFP4 in `qwen4.7`
    every drafted token is still verified, but verification uses FP16 tensor cores rather than one-token FP32
    fused multiply-adds, so greedy output can differ slightly from plain decoding).

## Checkpoint writes beside decode (0.24.0-v100-qwen4.5)

38. **Checkpoint writes beside decode.** Background NVMe checkpoint writes previously waited until no
    request was running (`NINFER_NVME_WRITE_GATE=idle`), taking 19 to 146 s under steady traffic and
    holding GPU pages that left about 1,500 fewer experts in VRAM for the next long request. They now
    run while answers decode and pause only during prompt prefill (`NINFER_NVME_WRITE_GATE=prefill`),
    where they would compete with n-gram reads. Writes finish in 3 to 7 s with lone prefill and decode
    unchanged, while a 30K prompt after long ones drops from 6.2-6.3 to 4.2-4.3 s, two 30K prompts at
    once decode at 80 and 80 tok/s instead of 35 and 65-66, and decode at 500K context rises from
    58 and 84 to 101 tok/s.

## NVFP4 experts and sessions decoded together (0.24.0-v100-qwen4.6)

39. **NVFP4 routed experts without requantisation.** The server loads NVIDIA's NVFP4 checkpoint
    (`nvidia/Qwen4-35B-A3B-NVFP4`, made with ModelOpt) via a llama.cpp GGUF export. The 256 routed
    experts per layer keep NVIDIA's NVFP4 values as they are: 4-bit E2M1 values, one FP8 (E4M3)
    scale per 16 weights and one FP32 scale per matrix. Other weights (BF16 in the checkpoint) are
    stored as Q8_0, as in the Q6 file. The converted file is 22.5 GB against 30.8 GB for UD-Q6_K_XL,
    leaving more VRAM for the attention cache: at 500K context NVFP4 decodes the 8-prompt set at
    159 vs 63 tok/s on Q6, and in one session a 1,048,576-token KV cache fits beside all 10,239
    routed expert frames (939,019-token prompt in 200.0 s at 4,695 tok/s, then 93 tok/s decode).
40. **NVFP4 kernels on Volta and CPU.** Volta has no FP4 tensor cores. In `qwen4.6`, single-token decode used
    integer dot-product kernels on the 4-bit values (24-prompt decode set: 212.7 tok/s mean vs 201.5
    on Q6; edited file: 623.2-623.7 vs 571.5-571.6 tok/s); this was replaced by 16-bit activations in `qwen4.7`
    (item 45). Prompt processing decodes the 4-bit values to FP16 in
    registers and multiplies on the FP16 tensor cores using the same role-split 128 x 128 tile
    design as Q6_K (separate warps decode and multiply). An expert layer over 4,096 tokens takes
    5.1 ms, matching Q6_K (5.2 ms) and down from 11.4 ms in the first NVFP4 kernel. Experts served
    from RAM by the CPU have scalar and AVX2 NVFP4 paths whose results are bit-identical to the GPU.
41. **Base model's MTP drafter (`--mtp-gguf`).** NVIDIA's NVFP4 checkpoint ships its own MTP
    drafter, which predicts worse at depth so drafts stop earlier. Conversion instead takes the base
    model's drafter from Unsloth's Q8_0 GGUF. Output is identical because every drafted token is
    verified; code decoding rose from 192 to 230 tok/s.
42. **Batched attention for multi-session decode.** When several sessions decode in one pass, each
    attention step (cache append, block pooling, block selection and attention) runs as one launch
    for all sessions instead of one per session. Exact: same text as before.
43. **Batched verification (`--mtp-rows-verify`).** Decoding sessions verify their drafted tokens
    in the same pass, with attention batched as above, verifying up to 16 positions per pass with up
    to 3 drafted tokens per session for up to 4 decoding sessions. Exact. `deploy/v100-qwen4/serve.sh`
    now passes `--mtp-rows-verify` on `two-sessions`, `four-sessions` and `eight-sessions`. Before,
    sessions stopped drafting while other sessions were decoding.
44. **Batched drafter.** The drafter runs one step for all active sessions at once, captured as one
    CUDA graph per (sessions, steps), cutting a 4-session round from 35.4 to 30.9 ms. Exact. Together
    with batched attention and verification, total concurrent decode speed rose across every profile:
    on NVFP4, 2 x 30K went from 170 to 268 tok/s (Q6: 164 to 251), 4 x 30K from 241 to 366 (Q6: 215
    to 296), and 8 x 30K from 340 to 428 (Q6: 272 to 324).

## NVFP4 with 16-bit activations (0.24.0-v100-qwen4.7)

45. **NVFP4 routed experts with 16-bit activations at every width.** One-token calls multiply 4-bit weights by
    BF16 activations in FP32 fused multiply-adds in a fixed order, widening weights with byte-permute and an FP32
    add and holding activations transposed in shared memory. Calls of 2 or more tokens run on FP16 tensor-core
    kernels (`NINFER_SM70_MOE_NVFP4_TC_COLUMNS`, default 2). NVFP4 experts skip the 8-bit `moe-precast-input`
    cast. Experts served from RAM by the CPU use the same 16-bit arithmetic, with an AVX2 + FMA path
    bit-identical to scalar and GPU one-token output.
46. **Dense Q8_0 layers of the NVFP4 file with scaled FP16 activations.** Each 32-value activation group is
    scaled by a power of two into [2^14, 2^15) and stored as FP16. K = 2048 and 4096 run on FP16 tensor cores,
    K = 512 on FP32, and 64+-token calls take the prefill route or 16-token chunks. Every Q8_0 linear, including
    the output head, uses this route (`NINFER_GGML_Q8_A16=1`). Relative L2 error against BF16 drops from
    3.6e-3-3.9e-3 to 1.53e-3-1.68e-3, and non-multiple-of-16 FP32 heads reach 5.5e-8 to 7.4e-8.
47. **No `--hc-int8` for NVFP4.** `deploy/v100-qwen4/serve.sh` omits `--hc-int8` for NVFP4 model files, leaving
    hyper-connection mixer weights in BF16 while Q6 files keep `--hc-int8`. The script reads the expert format
    from the file's manifest rather than its name, so renamed files and symlinks behave the same, and
    `NINFER_HC_INT8=0` or `1` overrides the choice.
48. **Images and video on NVFP4.** Adding Unsloth's `mmproj-BF16.gguf` tower with `tools.convert.add_mmproj`
    (333 vision objects, 23.4 GB against 22.5 GB text-only) and serving with `NINFER_VISION=1` streams 852 MiB
    into lent expert memory. All 23 checks in `tools/v100/qwen4_vision_check.py` passed on both files on
    `two-sessions`. On NVFP4, new images and a 24-frame video reach their first token in 0.26 to 1.17 s (140.0
    to 322.7 ms to encode), and a 900-token text answer decodes at 112.2-121.4 tok/s beside image questions
    against 138.3-139.5 alone.
49. **Repeatable NVFP4 output across expert-cache states.** Verification calls copy missing NVFP4 experts to the
    GPU and compute them on FP16 tensor cores, so greedy output does not depend on what the expert cache holds.
    On `tools/v100/qwen4_repeat_probe.py` (12 greedy 300-token prompts, two passes), a full-cache server
    (10,239 / 10,240 experts) and `--expert-cache-mib 11000` (6,518 / 10,240, 63.7%) matched on 12 of 12 prompts
    across both passes. Setting `NINFER_NVFP4_CPU_VERIFY=1` restores CPU verification (0 / 12 and 2 / 12
    matching) when experts do not fit in VRAM.
50. **Kernels for small NVFP4 expert calls.** Calls of at most 16 token columns use tensor-core kernels built
    for draft verification: two warps per block over 8 columns, eight blocks per SM, direct work indexing,
    active-group staging, decode-order nibble multiplies, binary16 scale packing, and 16-byte loads. The arithmetic
    is that of the wider kernels (`mma.m8n8k4` into FP32); `NINFER_SM70_MOE_NVFP4_NARROW=0` disables them. They raised the
    24-prompt decode mean from 184.9 to 203.4 tok/s on the same server and day (203.5 on the release build),
    with one layer taking 93.2 to 155.6 µs at 4 to 16 shared-routing columns.
51. **A shared attention cache (`--kv-pool-tokens`).** Without this flag, the server reserves every session's
    full context at once. With `--kv-pool-tokens N`, each session can reach `--max-context` while active
    sessions together stay within `N` tokens, and a request that does not fit waits until another finishes
    instead of being refused. On NVFP4 `two-sessions` (2 x 1,048,576 sharing 1,310,720 tokens), a
    1,000,000-token prompt and a 200,000-token prompt arriving 30 s later both answered correctly (256.3 s and
    86.8 s to first token; 74 and 14 tok/s decode).
52. **Decoding beside a long prompt (`--prefill-decode-share`).** Multi-session profiles pass
    `--prefill-decode-share 50`: while one session reads a long prompt, other sessions decode between prefill
    steps for half as long as each step took. Beside a 500,000-token prompt on `two-sessions`, a short request
    reaches its first token in 2.5 to 3.0 s and decodes at 46.1 to 49.0 tok/s on NVFP4 and 21.6 to 23.4 on Q6,
    against 3.0 and 2.8 without the option. The long prompt takes 7% longer on NVFP4 (84.4 against 78.8 s) and
    14% longer on Q6 (98.2 against 86.3 s).
