# NInfer 0.24.0-v100-qwen4.6 (Tesla V100, Qwen4-35B-A3B)

NVFP4 routed experts on Volta, and multi-session servers that decode and verify sessions together.

## What changed

- **NVFP4 routed experts.** The server now loads NVIDIA's NVFP4 checkpoint of Qwen4-35B-A3B
  (`nvidia/Qwen4-35B-A3B-NVFP4`, exported to GGUF with llama.cpp) without requantising the 256 routed
  experts per layer: 4-bit E2M1 values, one FP8 (E4M3) scale per 16 weights and one FP32 scale per
  matrix. Other weights are stored as Q8_0. On Volta, single-token decode uses integer dot-product
  kernels on the 4-bit values, and prompt processing decodes to FP16 in registers and multiplies on
  the FP16 tensor cores with the same role-split 128 x 128 tile design as Q6_K (5.1 ms for an expert
  layer over 4,096 tokens, matching Q6_K's 5.2 ms). Experts served from RAM by the CPU have scalar
  and AVX2 paths bit-identical to the GPU. The converted file is 22.5 GB against 30.8 GB for
  UD-Q6_K_XL, leaving more VRAM for long contexts.
- **Base model's MTP drafter (`--mtp-gguf`).** Conversion replaces the NVFP4 checkpoint's own drafter
  with the base model's drafter from Unsloth's Q8_0 GGUF. Output is identical because every drafted
  token is verified; code decoding rose from 192 to 230 tok/s.
- **Sessions decoded together.** When several sessions decode in one pass, attention (cache append,
  block pooling, block selection and attention) runs as one launch for all sessions, verification
  runs together (`--mtp-rows-verify`, up to 16 positions per pass, up to 3 drafts per session, up to
  4 decoding sessions), and the drafter runs one step for all sessions as one CUDA graph per
  (sessions, steps), cutting a 4-session round from 35.4 to 30.9 ms. All three are exact.
  `deploy/v100-qwen4/serve.sh` now passes `--mtp-rows-verify` on `two-sessions`, `four-sessions` and
  `eight-sessions`.

## Measured (Tesla V100-PCIe-32GB, ECC off, memory clock 1,053 MHz, 2026-12-17)

### One request at a time (`two-sessions`)

| Prompt (tokens: NVFP4 / Q6) | NVFP4 first token (tok/s) | Q6 first token (tok/s) |
|---|---|---|
| 2K (1,958 / 1,962) | 0.45 s (4,381) | 0.44 s (4,442) |
| 8K (7,602 / 7,602) | 1.19 s (6,403) | 1.17 s (6,522) |
| 30K (29,501 / 29,503) | 4.41 s (6,684) | 4.38 s (6,730) |
| 60K (57,413 / 57,412) | 7.96 s (7,216) | 8.21 s (6,991) |
| 121K (115,264 / 115,267) | 16.44 s (7,011) | 17.52 s (6,580) |
| 260K (243,679 / 243,674) | 37.48 s (6,501) | 39.23 s (6,212) |
| 500K (469,664 / 469,668) | 80.97 s (5,801) | 85.80 s (5,474) |

Warm turn on a cached ~30K conversation (3,686 new tokens): NVFP4 0.81 s, Q6 0.95 s.

| Decode workload, one request | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, range) | 212.7 (154.8-311.3) | 201.5 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 623.2-623.7 | 571.5-571.6 |
| Python package, temperature 0.6 | 222.8 | 203.6-204.9 |
| Math with thinking, greedy | 234.5-235.2 | 192.2-192.7 |
| Story, temperature 0.6 | 141.7 | 128.5-129.3 |

At 500K context (469,638 tokens, 8 varied prompts), NVFP4 decodes at 159 tok/s against 63 tok/s for
Q6, because its smaller experts leave more VRAM for the attention cache.

### Concurrent requests: total decode tok/s across sessions, before and after

Before-runs were measured on 2026-12-16 (without `--mtp-rows-verify`), after-runs on 2026-12-17.

| Profile, sessions x prompt | NVFP4 before | NVFP4 after | Q6 before | Q6 after |
|---|---|---|---|---|
| `two-sessions`, 2 x 2K | 152 | 257 | 135 | 230 |
| `two-sessions`, 2 x 30K | 170 | 268 | 164 | 251 |
| `two-sessions`, 2 x 121K | 162 | 241 | 134 | 171 |
| `four-sessions`, 4 x 2K | 238 | 372 | 248 | 341 |
| `four-sessions`, 4 x 30K | 241 | 366 | 215 | 296 |
| `four-sessions`, 4 x 121K | 229 | 339 | 138 | 163 |
| `eight-sessions`, 8 x 2K | 342 | 432 | 324 | 406 |
| `eight-sessions`, 8 x 30K | 340 | 428 | 272 | 324 |

Two 500K requests at once (`two-sessions`): NVFP4 first tokens 171.3 / 165.2 s, decode 72 / 26 tok/s
(98 total); Q6 first tokens 196.5 / 196.3 s, decode 43 / 41 tok/s (84 total).

### One million tokens of context (NVFP4, one session)

Started by hand with `--max-context 1048576 --kv-capacity 1048576`: a 939,019-token prompt reached
its first token in 200.0 s (4,695 tok/s) and decoded at 93 tok/s with a correct answer.

Data: `docs/benchmarks/v100-qwen4/data/qwen4.6/`.
