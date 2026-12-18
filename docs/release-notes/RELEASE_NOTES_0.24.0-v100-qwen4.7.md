# NInfer 0.24.0-v100-qwen4.7 (Tesla V100, Qwen4-35B-A3B)

NVFP4 with 16-bit activations at every width, small-call NVFP4 tensor-core kernels, model-aware profiles up to 1,048,576 tokens, a shared attention cache, and decode interleaving beside long prompts.

## What changed

1. **NVFP4 with 16-bit activations (W4A16) at every width.** In `qwen4.6`, decode-width calls of the NVFP4 file rounded activations to 8 bits. In this release, one-token expert calls run on an FP32 fused-multiply-add kernel with BF16 activations, and multi-token calls run on FP16 tensor cores. Dense Q8_0 layers run on scaled-FP16 kernels, and `deploy/v100-qwen4/serve.sh` omits `--hc-int8` for NVFP4 files.
2. **Tensor-core kernels for small NVFP4 expert calls.** Verification calls of at most 16 token columns use kernels built for that size (`NINFER_SM70_MOE_NVFP4_NARROW=0` disables them). Mean decode speed on the 24-prompt set is 203.5 tok/s.
3. **Profiles for each model file.** `deploy/v100-qwen4/serve.sh` reads the expert format from the model file and picks matching contexts. NVFP4 experts take 16.87 GiB of VRAM against 24.61 GiB for UD-Q6_K_XL, leaving about 9.6 GB free for the attention cache at start. New environment variables `NINFER_MAX_CONTEXT` and `NINFER_KV_POOL_TOKENS` override the profile defaults.
4. **Shared attention cache (`--kv-pool-tokens N`).** Each session can reach `--max-context` while all active sessions stay within `N` tokens together. A request that does not fit waits until another finishes rather than being refused. On NVFP4 `two-sessions`, one session can hold 1,000,000 tokens while the other holds about 260,000, or both can hold 500,000.
5. **Decoding beside a long prompt (`--prefill-decode-share 50`).** Multi-session profiles interleave decode steps between long prefill steps for half as long as each prefill step took. Beside a 500,000-token prompt, a short request gets its first token in 2.5 to 3.0 s. It decodes at 46.1 to 49.0 tok/s on NVFP4 and 21.6 to 23.4 tok/s on Q6, against 3.0 and 2.8 tok/s without the option. The long prompt takes 7% longer on NVFP4 (84.4 s against 78.8 s alone) and 14% longer on Q6 (98.2 s against 86.3 s).
6. **Images, video and repeatable NVFP4 output.** Adding Unsloth's `mmproj-BF16.gguf` vision tower with `tools.convert.add_mmproj` enables images and video on NVFP4 (`NINFER_VISION=1`), with all 23 checks passing on both model files. Verification calls keep missing NVFP4 experts on the GPU by default (`NINFER_NVFP4_CPU_VERIFY=1` restores the CPU route), so greedy output matches across 12 of 12 prompts regardless of expert cache size.
7. **Benchmark tool updates.** `tools/v100/qwen4_bench.py` adds `750k` and `1m` context lengths and the `beside` mode (`qwen4_bench.py beside OUT.jsonl --url ... --beside-length 500000`).
8. **Unchanged.** The UD-Q6_K_XL arithmetic, the MTP drafter's routed experts (which keep 8-bit activations, with every drafted token verified by the model), and the INT8 attention cache are unchanged.

## Upgrade note

No model reconversion is needed: existing NVFP4 and UD-Q6_K_XL `.ninfer` and `.ngram` files work as they are. The NVFP4 profiles in `deploy/v100-qwen4/serve.sh` changed: `two-sessions` is 2 x 1,048,576 sharing 1,310,720 instead of 2 x 524,288. `one-session` is 1 x 1,048,576, `four-sessions` is 4 x 524,288 sharing 1,310,720, and `eight-sessions` is 8 x 131,072. All multi-session profiles pass `--prefill-decode-share 50`. The UD-Q6_K_XL profiles are unchanged. To enable images and video on an existing NVFP4 file, run `tools.convert.add_mmproj` with Unsloth's `mmproj-BF16.gguf` and serve with `NINFER_VISION=1`.

## Measured (Tesla V100-PCIe-32GB, ECC off, memory clock 1,053 MHz, 2026-12-18)

### One request at a time (`two-sessions`)

| Prompt (tokens: NVFP4 / Q6) | NVFP4 first token (tok/s) | Q6 first token (tok/s) |
|---|---|---|
| 2K (1,960 / 1,959) | 0.45 s (4,373) | 0.43 s (4,587) |
| 8K (7,604 / 7,605) | 1.25 s (6,069) | 1.18 s (6,438) |
| 30K (29,501 / 29,502) | 4.35 s (6,782) | 4.39 s (6,723) |
| 60K (57,411 / 57,411) | 7.94 s (7,233) | 8.19 s (7,012) |
| 121K (115,270 / 115,268) | 16.39 s (7,034) | 17.46 s (6,601) |
| 260K (243,677 / 243,677) | 36.78 s (6,625) | 39.30 s (6,201) |
| 500K (469,666 / 469,669) | 79.03 s (5,943) | 85.99 s (5,462) |

Warm turn on a cached ~30K conversation (3,686 new tokens): NVFP4 0.80 s, Q6 0.88 s.

| Decode workload, one request | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, range) | 203.5 (139.7-296.1) | 201.9 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 618.4 | 570.7-571.8 |
| Python package, temperature 0.6 | 210.0 | 204.7-205.0 |
| Math with thinking, greedy | 228.3-228.5 | 191.8-192.3 |
| Story, temperature 0.6 | 134.2 | 130.7-130.8 |

### Decode speed by context length

Next turn after a cached document (`two-sessions` up to 500K; `one-session` for 750K and 1M on NVFP4).

| Context (NVFP4 / Q6) | NVFP4 24 prompts (range) | NVFP4 edit | Q6 24 prompts (range) | Q6 edit |
|---|---|---|---|---|
| 1,934 / 1,931 | 205 (148-315) | 610 | 201 (142-272) | 554 |
| 7,571 / 7,571 | 201 (140-311) | 607 | 195 (131-273) | 559 |
| 29,470 / 29,473 | 194 (139-283) | 595 | 186 (135-243) | 541 |
| 57,380 / 57,382 | 188 (128-287) | 590 | 192 (130-301) | 543 |
| 115,237 / 115,234 | 179 (136-258) | 575 | 175 (125-267) | 518 |
| 243,645 / 243,647 | 168 (142-232) | 543 | 141 (108-195) | 397 |
| 469,638 / 469,636 | 156 (133-207) | 515 | 113 (84-155) | 261 |
| 703,247 / — | 133 (111-183) | 490 | — | — |
| 936,771 / — | 124 (97-165) | 386 | — | — |

Cold 1,000,000-token prompt on NVFP4 `one-session`: first token in 207.2 s (4,520 tok/s), decode 84 tok/s, 31,862 MiB of 32,768 VRAM used.

### Concurrent requests: total decode tok/s across sessions

Eight-session rows show two separate server starts (first / second). A dash means the prompt is longer than that profile's context for the file.

| Profile, sessions x prompt | NVFP4 | Q6 |
|---|---|---|
| `two-sessions`, 2 x 2K | 260 | 226 |
| `two-sessions`, 2 x 30K | 266 | 243 |
| `two-sessions`, 2 x 121K | 226 | 164 |
| `two-sessions`, 2 x 500K | 158 | 86 |
| `four-sessions`, 4 x 2K | 352 | 353 |
| `four-sessions`, 4 x 30K | 358 | 298 |
| `four-sessions`, 4 x 121K | 318 | 162 |
| `four-sessions`, 4 x 300K | 130 | — |
| `eight-sessions`, 8 x 2K | 440 / 412 | 396 / 404 |
| `eight-sessions`, 8 x 30K | 414 / 429 | 326 / 326 |
| `eight-sessions`, 8 x 121K | 200 | — |

### Short request beside a 500,000-token prompt (`two-sessions`)

| Request | NVFP4 first token | NVFP4 decode tok/s | Q6 first token | Q6 decode tok/s |
|---|---|---|---|---|
| Short request on an idle server | 0.1 s | 101.4 | 0.1 s | 125.7 |
| Short request beside 500K prompt (3 runs) | 2.5 / 2.6 / 2.7 s | 46.1 / 47.0 / 49.0 | 2.7 / 2.9 / 3.0 s | 23.4 / 22.5 / 21.6 |
| The 500K prompt itself | 84.4 s (5,568 tok/s) | 140 | 98.2 s (4,785 tok/s) | 90 |

### Shared attention cache (`two-sessions`, NVFP4)

One session sends a 1,000,000-token prompt; 30 s later the second session sends a 200,000-token prompt.

| Prompt tokens | First token | Prompt tok/s | TFLOPS | Decode tok/s | Reply |
|---|---|---|---|---|---|
| 1,000,000 | 256.3 s | 3,655 | 21.9 | 74 | correct |
| 200,000 | 86.8 s | 2,177 | 13.0 | 14 | correct |

Full tables and raw data: [BENCHMARKS.md](../../BENCHMARKS.md) (section 15) and `docs/benchmarks/v100-qwen4/data/qwen4.7/`.
