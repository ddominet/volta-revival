# Benchmarks: Qwen4-35B-A3B on one Tesla V100 32 GB

Sections 1 to 10: release `0.24.0-v100-qwen4.2` with Unsloth's UD-Q6_K_XL model file, as deployed on
2026-12-11. Section 11: release `0.24.0-v100-qwen4.3`, which changes only how conversation checkpoints
are stored, re-measured on 2026-12-12 against the earlier release on the same disk. Section 12: release
`0.24.0-v100-qwen4.4` serving images, measured on 2026-12-12 against the same server without them.
Section 13: release `0.24.0-v100-qwen4.5`, which runs background NVMe checkpoint writes beside decode
and pauses them only during prefill, measured on 2026-12-13 against the earlier `idle` behaviour on the
same card and disk. Section 14: release `0.24.0-v100-qwen4.6`, which adds NVFP4 routed experts and
multi-session batched decoding (`--mtp-rows-verify`), measured on 2026-12-16 and 2026-12-17. Section 15:
release `0.24.0-v100-qwen4.7`, which computes the NVFP4 model file with 16-bit activations (W4A16) at every
width, re-measured in full for both model files on 2026-12-18. Every figure was measured over the HTTP API of a running `ninfer-serve` instance
on the hardware below. Raw records
live in [docs/benchmarks/v100-qwen4/data/](docs/benchmarks/v100-qwen4/data/). The tables in
sections 3, 4 and 7 are generated from those files by `tools/v100/qwen4_bench.py report`; the
remaining tables are assembled from the same files by hand.

1. [Conditions](#1-conditions)
2. [Method](#2-method)
3. [One request at a time](#3-one-request-at-a-time)
4. [Two requests at once](#4-two-requests-at-once)
5. [Choosing the model file](#5-choosing-the-model-file)
6. [A lone request on each profile](#6-a-lone-request-on-each-profile)
7. [Four and eight sessions](#7-four-and-eight-sessions)
8. [Best clean run of prompt processing](#8-best-clean-run-of-prompt-processing)
9. [Where a long prompt's time goes](#9-where-a-long-prompts-time-goes)
10. [Reproducing these numbers](#10-reproducing-these-numbers)
11. [Release 0.24.0-v100-qwen4.3: checkpoint fixes](#11-release-0240-v100-qwen43-checkpoint-fixes)
12. [Release 0.24.0-v100-qwen4.4: images and video](#12-release-0240-v100-qwen44-images-and-video)
13. [Release 0.24.0-v100-qwen4.5: checkpoint writes beside decode](#13-release-0240-v100-qwen45-checkpoint-writes-beside-decode)
14. [Release 0.24.0-v100-qwen4.6: NVFP4 and sessions decoded together](#14-release-0240-v100-qwen46-nvfp4-and-sessions-decoded-together)
15. [Release 0.24.0-v100-qwen4.7: NVFP4 with 16-bit activations](#15-release-0240-v100-qwen47-nvfp4-with-16-bit-activations)

## 1. Conditions

| | |
|---|---|
| GPU | Tesla V100-PCIe-32GB, 250 W power limit (the default), **ECC off, memory clock 1,053 MHz** (stock: 877 MHz), PCIe Gen3 x8 |
| CPU | AMD Ryzen 9 5950X, 16 cores, 32 threads |
| RAM | 62.7 GiB visible. A second model server on another GPU of the same host held its share throughout; 28.5 GiB were available to this server when it started. |
| Disk | one NVMe drive for the model files, the n-gram table and the conversation checkpoints |
| Software | Ubuntu 24.04, kernel 6.8, NVIDIA driver 580.178, CUDA 12.8.1. The server runs in a Kubernetes pod (no swap allowance). |
| Model | Qwen4-35B-A3B: 40 layers, 256 routed experts per layer, 8 used per token. Unsloth's UD-Q6_K_XL GGUF converted with `tools.convert`: routed experts Q6_K, other weights as stored in the GGUF (mostly Q8_0). Text only. |
| Server | `deploy/v100-qwen4/serve.sh two-sessions`: two sessions of 524,288 tokens, MTP drafter with 7 drafts, n-gram copy drafts of up to 15 tokens, INT8 attention cache, n-gram table in RAM, 4 GiB RAM checkpoint tier, 64 GiB NVMe checkpoint tier |
| Date | 2026-12-11 |

A card at stock settings was not measured; expect lower speed by an unknown amount.

## 2. Method

- **Prompts.** English reference text (wikitext-2, test split) cut to the requested length, with
  one invented fact (a "registry entry" with a tag) in the middle and a question about it at the
  end. Each prompt starts with a random nonce so no prefix can hit the cache; every cold prompt is
  processed from its first token.
- **Correct reply.** The reply states the tag. Every cold and concurrent prompt in this report was
  answered correctly. A warm follow-up turn asks about the newly added text instead, so
  `"tag": false` in its raw record does not apply.
- **Time to first token.** The server's `prompt_ms`, measured from queue exit to the first token.
  With concurrent requests it is measured on the client clock so it includes waiting on the other
  request.
- **Prompt speed.** Prompt tokens divided by time to first token. This covers everything before
  the first token: model computation, n-gram reads from disk and, with the NVMe tier, checkpoint
  writes. Section 9 separates them.
- **TFLOPS.** Prompt speed times 5.98 GFLOP, the matrix-multiply work of one prompt token in this
  model (3.59 dense products, 2.01 experts, 0.34 attention, 0.04 router), taken from a per-call
  trace of a 30.6K prompt.
- **Writing.** The decode set is 24 varied prompts (code, math, translation, prose, explanations),
  greedy, 256 tokens each; each prompt runs twice and the second answer is timed. Four single
  cases run 512 output tokens each across three timed trials after one discarded: *math* (a
  derivation, thinking on, greedy), *edit* (a 98-line file returned with one constant changed, up
  to 1,600 tokens, greedy, must equal the expected file exactly), *code* (a Python package,
  temperature 0.6, seed 7) and *story* (temperature 0.6, seed 7). A sampled case follows different
  text on each model file, and drafter acceptance depends on the text, so compare files on the
  decode set.
- **Samples.** Each cold prompt and concurrent case is one sample unless a range is given.
  Differences of a few percent between single samples are not meaningful.

## 3. One request at a time

| decode case | tok/s (warm trials) | exact |
|---|---|---|
| math | 164.4-192.3 |  |
| edit | 571.4-571.5 | yes |
| code | 204.0-204.6 |  |
| story | 128.6-129.5 |  |

| prompt tokens | time to first token | prompt tok/s | TFLOPS | decode tok/s | reply |
|---|---|---|---|---|---|
| 2,124 | 0.59 s | 3,576 | 21.4 | 189 | correct |
| 8,036 | 1.33 s | 6,026 | 36.0 | 200 | correct |
| 30,643 | 4.53 s | 6,761 | 40.4 | 163 | correct |
| 59,954 | 8.51 s | 7,047 | 42.1 | 168 | correct |
| 121,695 | 18.39 s | 6,618 | 39.6 | 142 | correct |
| 260,108 | 50.21 s | 5,180 | 31.0 | 137 | correct |
| 499,836 | 107.84 s | 4,635 | 27.7 | 113 | correct |

Warm turn on a 30,895-token cached conversation: 3,880 new tokens, 0.84 s to first token.

Decode set over 24 prompts: mean 198.7 tok/s, median 187.1, range 144.5 to 280.4. Across its three
trials on the same greedy text, *math* ranged from 164 to 192 tok/s.


Prompt speed peaks between 30K and 60K tokens. Short prompts pay a fixed start cost and vary most
from run to run (a 2K prompt took 0.47 to 0.80 s across the runs in this report). Long prompts pay
for attention over more history, n-gram rows read from disk and checkpoint writes (section 9). The
decode column above is the 256-token answer about each document; the next subsection measures every decode workload
at each context length.

### Decode speed by context length

Measured with `tools/v100/qwen4_bench.py decode-ctx` on the deployed server. Each length starts with a cold
document prompt answered with "OK". Each workload then runs as the next turn, so generation attends over the
document while only the new turn is processed. Workloads match the decode set and four single cases in section 2,
with identical settings. Values are mean decode tok/s, with ranges in brackets.

| context | 24 varied prompts | edited file | code | math | story |
|---|---|---|---|---|---|
| 2,093 | 188 (136-274) | 554 (549-560) | 240 (240-241) | 195 (192-198) | 128 (126-130) |
| 8,003 | 187 (130-278) | 554 | 204 (203-204) | 192 | 134 |
| 30,610 | 183 (138-236) | 545 (543-547) | 210 (204-216) | 186 (184-188) | 124 |
| 59,924 | 182 (137-244) | 528 (527-529) | 206 (202-209) | 172 (161-183) | 123 (120-126) |
| 121,663 | 125 (93-193) | 486 (470-503) | 122 (96-148) | 118 (117-118) | 98 (87-110) |
| 260,077 | 109 (86-149) | 366 | 133 | 127 | 92 |
| 499,807 | 90 (71-111) | 240 | 100 | 107 | 78 |

- Answers per cell: up to 121K, 24 varied prompts and 2 per single case; at 260K and 500K, 8 and 1, since each
  answer writes a checkpoint of several GiB (see below).
- The first column is the exact document length. The cached prefix was reused for 176 of 184 answers. The
  exceptions are the first *math* answer at each length (both at 121K), where thinking mode alters prompt
  rendering and forces a full re-read. This affects time to first token, not decode speed.
- Decode stays flat to 60K, then drops. Attention searches more history each step, and above about 60K the
  attention cache reclaims VRAM from expert slots: 300 to 900 of 10,239 at 121K, about 950 at 260K and about 2,100
  at 500K. Up to about 1%, 2% and 4% of decode lookups missed VRAM at those lengths.
- The edited file matched exactly at every length.
- An earlier run filled the 64 GiB checkpoint store by 260K, forcing every answer to re-read the full document.
  The pod was restarted with an empty store to re-measure 260K and 500K. Most of the store had filled during the
  earlier benchmarks, with their long one-off prompts, and the eviction policy kept those in preference to the new
  document's checkpoint. Release `0.24.0-v100-qwen4.3` fixes this: separate questions after one document now
  resume from the history they share (section 11).

Data: `decode-by-context-2k-121k.jsonl`, `decode-by-context-260k-500k.jsonl`.

## 4. Two requests at once

Both requests are sent simultaneously with different prompts. Single-request rows come from the
same run.

| prompt tokens each | sessions | first token, each | prompt tok/s, all | TFLOPS | decode tok/s, each | decode tok/s, all | replies |
|---|---|---|---|---|---|---|---|
| 2,048 | 1 | 0.8 s | 2,814 | 16.8 | 170 | 170 | 1/1 correct |
| 2,048 | 2 | 0.8 / 0.8 s | 5,029 | 30.1 | 80 / 81 | 161 | 2/2 correct |
| 30,000 | 1 | 4.6 s | 6,702 | 40.1 | 173 | 173 | 1/1 correct |
| 30,000 | 2 | 9.2 / 9.2 s | 6,672 | 39.9 | 77 / 77 | 154 | 2/2 correct |
| 121,000 | 1 | 18.2 s | 6,671 | 39.9 | 144 | 144 | 1/1 correct |
| 121,000 | 2 | 38.7 / 38.8 s | 6,281 | 37.6 | 62 / 62 | 124 | 2/2 correct |
| 500,000 | 1 | 108.3 s | 4,615 | 27.6 | 120 | 120 | 1/1 correct |
| 500,000 | 2 | 291.0 / 291.2 s | 3,433 | 20.5 | 26 / 27 | 53 | 2/2 correct |

Prompt processing is shared rather than additive: two prompts finish in about the time of one
prompt of twice the length. Decoding is batched, so two requests run at 62 to 81 tok/s each where
one runs at 144 to 173; copy drafts run only while a request decodes alone.

Two full 500K contexts are the worst case. Their attention cache takes 44% of the expert frames
(5,730 of 10,239 remain) and nearly all of the n-gram table's RAM, pushing table reads onto disk
for 116 s of the 291 s in this run. The same case took 240 s and 407 s in two other runs. Run
sequentially, two such prompts would take about 108 s and 216 s.

## 5. Choosing the model file

All routed experts fit on the card only at 6 bits. Two 6-bit options were measured:

- **Unsloth's UD-Q6_K_XL**, converted directly. Routed experts are Q6_K and remaining weights stay
  as stored by Unsloth, quantised once from the original weights.
- **NInfer-3090's published Q8_0 model with experts re-encoded to Q6_K** by
  `tools/convert/requant_experts.py` (llama.cpp's quantiser, Unsloth's importance matrix). Same
  layout, but the experts are quantised twice.

### Quality

Measured with llama.cpp `llama-perplexity --kl-divergence` on wikitext-2 (test split, 40 chunks of
1,024 tokens) against the saved logits of Unsloth's Q8_0 model, using the exact expert encoding
from the served files:

| Model | Mean KL divergence | Median | 99% | 99.9% | Maximum | Same top token | Perplexity |
|---|---|---|---|---|---|---|---|
| Unsloth UD-Q6_K_XL, converted directly (deployed) | 0.021040 ± 0.000413 | 0.006909 | 0.225945 | 0.817140 | 1.766041 | 94.154 ± 0.164% | 6.405382 |
| Q8_0 with its experts re-encoded to Q6_K | 0.020282 ± 0.000369 | 0.006756 | 0.214550 | 0.736781 | 1.635388 | 94.119 ± 0.165% | 6.424526 |
| Unsloth UD-Q4_K_M, for scale | 0.035026 ± 0.000625 | 0.012597 | 0.366722 | 1.105186 | 2.523005 | 92.309 ± 0.186% | 6.432914 |
| Q8_0 itself, run again (the noise floor) | -0.000000 ± 0.000000 | -0.000000 | 0.000038 | 0.000053 | 0.000061 | 100.000 ± 0.000% | 6.424403 |

The two Q6 files differ by 4% in mean KL divergence (about one and a half standard errors), while
their perplexities lean the other way; in practice they are equal. Because the Q8_0 reference is
the re-encoded file's own parent, the comparison favours that file if anything. The Q8_0 reference
scored 6.417 perplexity on its first run and 6.424 on its repeat, so perplexity cannot separate
these files while KL divergence can.

### Speed

Both files were served sequentially by the same binary and profile under identical conditions.

| | Unsloth UD-Q6_K_XL | Re-encoded Q6_K |
|---|---|---|
| Decode set, mean | 201.2 tok/s | 197.7 tok/s |
| Decode set, median | 189.2 tok/s | 188.2 tok/s |
| 30K prompt, model's own processing (second prompt of the run) | 4.12 s | 4.47 s |
| 260K prompt, model's own processing | 41.23 s | 41.80 s |
| 500K prompt, model's own processing | 91.63 s | 90.92 s |
| Expert frames in VRAM at start | 10,239 | 10,239 |

Per prompt of the decode set (tok/s):

| Prompt | Unsloth | Re-encoded |
|---|---|---|
| 1 | 190.4 | 188.8 |
| 2 | 218.3 | 227.9 |
| 3 | 273.6 | 269.7 |
| 4 | 159.6 | 154.0 |
| 5 | 213.9 | 192.5 |
| 6 | 166.6 | 179.0 |
| 7 | 165.0 | 169.7 |
| 8 | 188.1 | 179.2 |
| 9 | 235.7 | 235.4 |
| 10 | 194.5 | 202.4 |
| 11 | 146.6 | 138.1 |
| 12 | 283.2 | 273.4 |
| 13 | 209.7 | 217.8 |
| 14 | 184.9 | 187.9 |
| 15 | 184.2 | 175.8 |
| 16 | 202.7 | 212.1 |
| 17 | 162.0 | 163.1 |
| 18 | 161.3 | 168.8 |
| 19 | 182.6 | 184.5 |
| 20 | 229.8 | 188.4 |
| 21 | 274.9 | 267.7 |
| 22 | 235.0 | 213.0 |
| 23 | 180.2 | 172.0 |
| 24 | 185.6 | 183.4 |

Unsloth's file is deployed: it matches the re-encoded file in quality and speed, is quantised
once, and reproduces from a published download without an importance matrix or llama.cpp's
library.

## 6. A lone request on each profile

Measured with the re-encoded file on release `0.24.0-v100-qwen4.1` (one-session, four-sessions,
eight-sessions) and `.2` (two-sessions). Section 5 shows both model files run at the same speed;
the `.2` change (copy drafts above one session) affects only the *edit* row.

| | one-session | two-sessions | four-sessions | eight-sessions |
|---|---|---|---|---|
| Context per session | 524,288 | 524,288 | 262,144 | 65,536 |
| Decode: math / code / story | 244 / 205 / 138 | 244 / 203 / 138 | 244 / 210 / 138 | 237 / 204 / 132 (test harness) |
| Decode: edit | 568 | 569 to 570 | 346 | 339 (test harness) |
| 2K prompt | 0.47 s | 0.50 s | 0.47 s | 0.58 s |
| 8K prompt | 1.22 s | 1.30 s | 1.26 s | 1.44 s |
| 30K prompt | 4.17 s; 4.61 s the same hour as two-sessions | 4.54 s | 4.32 s | 5.15 s |
| 60K prompt | 8.43 s | 8.50 s | 9.18 s | 9.96 s |
| 121K prompt | 18.2 s | 18.4 s | 18.4 s | does not fit |
| 260K prompt | 42.5 s; 49.7 s the same hour | 49.6 s | not measured | does not fit |
| 500K prompt | 97.4 s; 107.5 s the same hour | 108.3 s | does not fit | does not fit |

- **one-session and two-sessions** match on a lone request. Model computation time is equal (41.0
  and 41.2 s at 260K; 90.8 and 91.2 s at 500K). The two one-session runs differ more from each
  other than the profiles do, owing to checkpoint writes and the n-gram table's state (section 9).
- **four-sessions** keeps every expert in VRAM at start and tracks one-session closely. It ran
  without copy drafts, which accounts for the *edit* figure.
- **eight-sessions** reserves 1.3 GiB for decode graphs. Only 9,838 of 10,239 expert frames fit in
  VRAM and the n-gram table keeps about half its blocks in RAM, so a lone 30K prompt reads 130,547
  blocks from disk in 1.20 s compared with 22,193 in 0.16 s on one-session.

## 7. Four and eight sessions

Measured with the re-encoded file on release `0.24.0-v100-qwen4.1`, without copy drafts.

### four-sessions (4 x 262,144 tokens)

| prompt tokens each | sessions | first token, each | prompt tok/s, all | TFLOPS | decode tok/s, each | decode tok/s, all | replies |
|---|---|---|---|---|---|---|---|
| 2,048 | 1 | 0.5 s | 4,398 | 26.3 | 155 | 155 | 1/1 correct |
| 2,048 | 2 | 0.8 / 0.8 s | 5,058 | 30.2 | 70 / 70 | 140 | 2/2 correct |
| 2,048 | 4 | 1.6 / 1.7 / 1.7 / 1.6 s | 5,058 | 30.2 | 52 / 52 / 52 / 52 | 207 | 4/4 correct |
| 8,192 | 1 | 1.5 s | 5,213 | 31.2 | 187 | 187 | 1/1 correct |
| 8,192 | 2 | 2.3 / 2.3 s | 6,902 | 41.3 | 76 / 77 | 153 | 2/2 correct |
| 8,192 | 4 | 4.7 / 4.7 / 4.7 / 4.7 s | 6,774 | 40.5 | 58 / 58 / 58 / 58 | 232 | 4/4 correct |
| 30,000 | 1 | 4.3 s | 7,068 | 42.3 | 171 | 171 | 1/1 correct |
| 30,000 | 2 | 9.3 / 10.4 s | 5,871 | 35.1 | 51 / 65 | 116 | 2/2 correct |
| 30,000 | 4 | 17.5 / 17.5 / 17.4 / 18.6 s | 6,588 | 39.4 | 45 / 45 / 45 / 55 | 190 | 4/4 correct |
| 60,000 | 1 | 8.8 s | 6,847 | 40.9 | 161 | 161 | 1/1 correct |
| 60,000 | 2 | 18.6 / 18.5 s | 6,456 | 38.6 | 69 / 69 | 139 | 2/2 correct |
| 60,000 | 4 | 40.1 / 32.0 / 40.2 / 40.2 s | 5,960 | 35.6 | 48 / 20 / 49 / 49 | 166 | 4/4 correct |

### eight-sessions (8 x 65,536 tokens)

| prompt tokens each | sessions | first token, each | prompt tok/s, all | TFLOPS | decode tok/s, each | decode tok/s, all | replies |
|---|---|---|---|---|---|---|---|
| 2,048 | 1 | 0.6 s | 3,652 | 21.8 | 155 | 155 | 1/1 correct |
| 2,048 | 2 | 0.9 / 0.9 s | 4,554 | 27.2 | 72 / 72 | 144 | 2/2 correct |
| 2,048 | 4 | 1.8 / 1.8 / 1.8 / 1.8 s | 4,639 | 27.7 | 58 / 59 / 59 / 58 | 234 | 4/4 correct |
| 2,048 | 8 | 3.4 / 3.4 / 3.4 / 3.6 / 3.5 / 3.5 / 3.5 / 3.6 s | 4,680 | 28.0 | 40 / 40 / 40 / 40 / 40 / 40 / 40 / 40 | 321 | 8/8 correct |
| 8,192 | 1 | 1.4 s | 5,566 | 33.3 | 190 | 190 | 1/1 correct |
| 8,192 | 2 | 2.6 / 2.6 s | 6,152 | 36.8 | 76 / 77 | 153 | 2/2 correct |
| 8,192 | 4 | 5.2 / 5.2 / 5.1 / 5.1 s | 6,122 | 36.6 | 54 / 54 / 54 / 54 | 216 | 4/4 correct |
| 8,192 | 8 | 10.0 / 10.2 / 10.4 / 10.1 / 10.1 / 10.2 / 10.3 / 10.2 s | 6,180 | 37.0 | 39 / 39 / 39 / 39 / 39 / 39 / 39 / 39 | 311 | 8/8 correct |
| 30,000 | 1 | 5.2 s | 5,947 | 35.6 | 175 | 175 | 1/1 correct |
| 30,000 | 2 | 8.7 / 8.6 s | 7,049 | 42.2 | 81 / 76 | 157 | 2/2 correct |
| 30,000 | 4 | 15.5 / 18.9 / 15.4 / 15.5 s | 6,483 | 38.8 | 32 / 54 / 32 / 32 | 149 | 4/4 correct |
| 30,000 | 8 | 50.5 / 24.5 / 50.3 / 50.2 / 50.1 / 50.6 / 50.8 / 51.0 s | 4,806 | 28.7 | 32 / 8 / 31 / 31 / 30 / 32 / 33 / 33 | 230 | 8/8 correct |
| 60,000 | 1 | 10.0 s | 6,020 | 36.0 | 169 | 169 | 1/1 correct |
| 60,000 | 2 | 19.9 / 20.0 s | 6,004 | 35.9 | 79 / 78 | 157 | 2/2 correct |
| 60,000 | 4 | 45.2 / 45.3 / 45.2 / 45.3 s | 5,292 | 31.6 | 52 / 52 / 53 / 52 | 209 | 4/4 correct |
| 60,000 | 8 | 111.1 / 111.9 / 111.5 / 111.3 / 111.0 / 112.1 / 111.7 / 111.2 s | 4,279 | 25.6 | 23 / 25 / 24 / 24 / 24 / 25 / 24 / 24 | 193 | 8/8 correct |

In rows with one outlier, such as 30K x 8 where one session answers at 24.5 s and the rest at
about 50 s, the server admitted one prompt ahead of the batch.

## 8. Best clean run of prompt processing

Run on the test harness with the same source, the re-encoded file, one session and no NVMe
checkpoint tier (nothing written before the first token), alone on its GPU inside a no-swap scope.

| Prompt tokens | Time to first token | Prompt speed | TFLOPS |
|---|---|---|---|
| 2.1K | 0.40 to 0.46 s | 4,600 to 5,300 tok/s | 28 to 32 |
| 8.0K | 1.23 s | 6,530 tok/s | 39 |
| 15.8K | 2.09 to 2.18 s | 7,220 to 7,540 tok/s | 43 to 45 |
| **30.6K** | **4.08 s** | **7,510 tok/s** | **44.9** |
| 60.0K | 8.37 to 8.39 s | 7,140 tok/s | 42.7 |
| 121.7K | 18.0 s | 6,750 tok/s | 40.4 |
| 260.1K | 41.6 s | 6,260 tok/s | 37.4 |
| 499.8K | 91.5 s | 5,460 tok/s | 32.7 |

Decode speeds on the harness: math 244, edit 568 to 570 (exact), code 205 and story 138 tok/s. A
warm turn of 3,880 new tokens on a 30.9K cached prefix took 0.79 s.

Inside cuBLAS, the large dense products of a prompt run at 87 to 91 TFLOPS against about 98 TFLOPS
that cuBLAS reaches on this card; a 30.6K prompt's dense products execute 110 TFLOP in 1.41 s. The
remaining time goes to expert layers, attention, the gated delta net and the hyper-connection
kernels.

## 9. Where a long prompt's time goes

Single request on the deployed server (section 3), taken from the server log:

| Prompt | Model's processing | of which n-gram rows read from disk | Checkpoint written to NVMe before the first token | Time to first token |
|---|---|---|---|---|
| 30.6K | 4.46 s | 1.17 s | 0.07 s | 4.53 s |
| 60.0K | 8.36 s | 0.92 s | 0.12 s | 8.51 s |
| 121.7K | 17.99 s | 2.55 s | 0.24 s | 18.39 s |
| 260.1K | 41.36 s | 8.73 s | 8.58 s | 50.21 s |
| 499.8K | 91.38 s | 21.81 s | 15.86 s | 107.84 s |

- **Checkpoint writes** account for the gap between model processing and the first token above
  120K tokens. Across the runs in this report they ranged from 8.6 to 65 s at 260K and from 15.9
  to 77 s at 500K, depending on competing disk activity. Without the NVMe tier
  (`NINFER_CONTEXT_DIR` unset), checkpoints stay in RAM and copy after the first token. Release
  `0.24.0-v100-qwen4.3` no longer waits for the disk: 0.5 s at 260K and 3.0 s at 500K (section 11).
- **N-gram reads** depend on how much of the 20 GiB table is resident in RAM from prior work. They
  are the main source of run-to-run variation at 30K (4.1 to 4.6 s).

## 10. Reproducing these numbers

```bash
# the server, with the profile under test
NINFER_MODEL=... NINFER_NGRAM_VOLUME=... NINFER_CONTEXT_DIR=... deploy/v100-qwen4/serve.sh two-sessions

# sections 3 and 4
tools/v100/qwen4_bench.py single     out/one-request.jsonl  --gpu 0 --corpus wiki.test.raw
tools/v100/qwen4_bench.py decode-set out/decode-set.jsonl
tools/v100/qwen4_bench.py multi      out/two-requests.jsonl --gpu 0 --corpus wiki.test.raw \
    --sessions 1,2 --lengths 2048,30000,121000,500000

# print the tables again from the result files
tools/v100/qwen4_bench.py report out/one-request.jsonl out/decode-set.jsonl out/two-requests.jsonl
```

Pass the wikitext-2 test split (`wiki.test.raw`) to `--corpus`; without it, the tool uses the
wikitext sample in `eval/corpora/`, which tokenises slightly differently and shifts prompt token
counts. Use `--url` and `--api-key` for a remote server. The single run takes about 8 minutes, the
decode set 3 and the concurrent run with 500K prompts about 12.

Section 5 quality figures come from llama.cpp:

```bash
llama-perplexity -m Q8_0.gguf -f wiki.test.raw -c 1024 --chunks 40 --kl-divergence-base q8.logits
llama-perplexity -m UD-Q6_K_XL.gguf -f wiki.test.raw -c 1024 --chunks 40 \
    --kl-divergence-base q8.logits --kl-divergence
```

Raw data:

| File | Section |
|---|---|
| `two-sessions-one-request.jsonl`, `two-sessions-decode-24-prompts.txt` | 3 |
| `decode-by-context-2k-121k.jsonl`, `decode-by-context-260k-500k.jsonl` | 3 (decode by context length) |
| `two-sessions-concurrent.jsonl` | 4 |
| `model-comparison/` (KL divergence logs, decode sets, long prompts, the re-encoded file's two-session runs) | 5 |
| `one-session.jsonl`, `one-session-same-hour.jsonl`, `four-sessions-one-request.jsonl` | 6 |
| `four-sessions-concurrent.jsonl`, `eight-sessions-concurrent.jsonl` | 6, 7 |

## 11. Release 0.24.0-v100-qwen4.3: checkpoint fixes

Three changes to how the server keeps conversation checkpoints (README, "Problems the benchmarks
found"): a full store no longer refuses a new conversation's checkpoints; separate questions after one
document resume from the history they share; and a long prompt no longer waits for its checkpoint to
reach the disk. Checkpoint bytes are stored in other places and at other times, never with other
values: greedy answers resumed from them were compared token for token with answers resumed from
checkpoints kept in RAM, on a 60K-token document, and matched every time.

### Long prompts, deployed server

The `two-sessions` deployment on 2026-12-12, one request at a time, a fresh store:

| Prompt | Model's processing | of which n-gram rows read from disk | Checkpoint before the first token | Time to first token | Prompt speed | Decode | Reply |
|---|---|---|---|---|---|---|---|
| 260,108 | 43.28 s | 9.13 s | 0.51 s | 44.35 s (was 50.21 s) | 5,864 tok/s | 108 tok/s | correct |
| 499,837 | 91.00 s | 15.13 s | 3.03 s | 94.67 s (was 107.84 s) | 5,280 tok/s | 128 tok/s | correct |

The 500K prompt followed the 260K one at once, so part of the 260K checkpoint was still waiting to be
written and the 500K checkpoint found less free RAM: 3.0 s of it was written before its first token.

Three different questions sent as the next turn after one 260K-token document reached their first token
in 0.80, 0.81 and 0.71 s, each restoring 3.1 GB from RAM in 0.49 s. In section 3's decode-by-context run
such questions re-read the document, 54 to 128 s each.

### Full store, small reproduction

A 4 GiB disk store filled with six 60K-token one-off prompts, then a 30K-token document (reply OK) and
ten next turns, on the same server configuration:

| | Released build | This release |
|---|---|---|
| ten different questions after the document | each re-read it: 4.13 to 4.17 s | the first re-read it (4.6 s); the others resumed: 0.19 to 0.36 s |
| ten turns of one conversation | each re-read it: 4.14 to 4.91 s | the first re-read it; turns 2 to 10 resumed: 0.16 to 0.20 s |

### Unchanged figures

The released and the fixed build on the same server and disk, 2026-12-12, one after the other. The
drive had written several hundred GB of test checkpoints that day and read and wrote more slowly than
on 2026-12-11, which affects long prompts most.

| Measure | 2026-12-11 (sections 3 and 4) | Released build | This release |
|---|---|---|---|
| 2K prompt, first token | 0.47 to 0.80 s | 0.68 / 0.64 s | 0.50 / 0.51 s |
| 8K prompt | 1.33 s | 1.31 / 1.48 s | 1.38 / 1.34 s |
| 30K prompt | 4.53 s | 4.53 / 4.58 s | 4.54 / 4.54 s |
| 60K prompt | 8.51 s | 8.52 / 8.58 s | 8.51 / 8.53 s |
| 121K prompt | 18.39 s | 18.36 / 18.43 s | 18.40 / 18.38 s |
| warm turn, 3,881 tokens on 30.9K cached | 0.84 s | 0.83 / 0.83 s | 0.85 / 0.89 s |
| decode: math / edit / code / story | 164-192 / 571 / 204 / 129 | 192 / 571 / 204 / 129 | 183-193 / 569-571 / 204-205 / 130 |
| decode set, 24 prompts, mean / median | 198.7 / 187.1 | 201.2 / 188.0 | 201.3 / 188.1 |
| two 30K prompts: first tokens, decode each | 9.2 s, 77 tok/s | 8.8 s, 79 tok/s | 8.8 s, 80-81 tok/s |
| two 121K prompts: first tokens, decode each | 38.7 s, 62 tok/s | 38.9-43.4 s, 54-56 tok/s | 38.2 s, 60 tok/s |

Each pair of figures is two runs of that build; the edit case was exact in every run. A decode figure for
one 256-token answer depends on its text, so single answers (the decode column of section 3) vary by 20%
or more between runs of either build.

Back to back, without pauses (260K, 500K, 260K, 500K, then a 30K conversation and its next turn, then a
260K document and three questions), on that same disk; the questions, sent before the earlier prompts'
checkpoints were written, restore partly from disk:

| | Released build | This release |
|---|---|---|
| 260K, 500K, 260K, 500K: first token | 62.3, 108.0, 57.0, 121.0 s | 44.9, 95.5, 53.1, 111.4 s |
| 30K conversation's next turn | 2.47 s | 1.55 s |
| 260K document, then three questions | 64.4 s, then 4.6, 12.6, 16.0 s | 53.6 s, then 3.3, 3.5, 3.2 s |

### What was found along the way

- **Background writes compete with reads.** Prompts and answers read n-gram rows from the same disk. An
  early version of the fix wrote checkpoints beside them: a 500K prompt's processing went from 94 to
  138 s, and two 30K answers decoded 5% slower. The extra writes now wait until no request runs, and
  pause while a checkpoint is read back; only what something waits for goes at once.
- **Not changed by this release, seen in both builds:** a third 500K prompt in a row decodes its answer
  at about 41 tok/s (96% of expert lookups hit VRAM on the first, 86 to 87% on the third), as experts the
  attention cache displaced crowd the n-gram table out of RAM.
- **Two long prompts sent together are served in turn.** The second is admitted once the first's current
  16K-token call ends, so its log shows about 2 s in the queue. This is first come, first served, not lost
  time: the pair reaches its first tokens after the time of two prompts (6.8 to 7.0 s and 8.7 to 9.1 s for
  two 30K prompts, each 4.2 to 4.6 s alone), and starting both at once would only delay the first. One pair
  of 2K prompts once took 2.8 s instead of 0.8 s, during the heavy disk load of these runs; 21 later pairs
  on the deployed server all took 0.80 to 0.84 s.

Data: `data/qwen4.3/` (deployed runs, the small reproduction and both builds' same-disk runs).

## 12. Release 0.24.0-v100-qwen4.4: images and video

`deploy/v100-qwen4/serve.sh two-sessions` with `NINFER_VISION=1` and the model file with Unsloth's vision
tower added (`qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer`), against the same profile without them. Four servers
in A B B A order on 2026-12-12, each running the whole suite of sections 3 and 4 plus decode by context
length (A: release `0.24.0-v100-qwen4.3`, text only; B: this release with images). No thermal throttling
was recorded.

### Prompt processing, one request at a time

| Prompt | A, first run | B, first run | B, second run | A, second run |
|---|---:|---:|---:|---:|
| 2K | 2,273 tok/s (first request after start) | 4,654 | 4,739 | 4,516 |
| 8K | 6,572 | 6,596 | 6,588 | 6,660 |
| 30K | 6,756 | 6,755 | 6,758 | 6,755 |
| 60K | 7,037 | 7,053 | 7,040 | 7,058 |
| 121K | 6,640 | 6,616 | 6,620 | 6,625 |
| 260K | 6,181 | 6,164 | 6,158 | 6,163 |
| 500K | 5,418 (92.25 s) | 5,417 (92.27 s) | 5,412 (92.35 s) | 5,414 (92.33 s) |

### Decoding

| | A, first | B, first | B, second | A, second |
|---|---|---|---|---|
| math / edit / code / story, tok/s | 192 / 571 / 204 / 129 | 182-192 / 570 / 204 / 129 | 192 / 567-570 / 204 / 129 | 192 / 571 / 204 / 130 |
| 24-prompt decode set, mean | 193.7 | 194.3 | 194.8 | 196.9 |
| decode set text | | same as A, all 24 | same as A, all 24 | |

### Two requests at once

| Prompts | A, first | B, first | B, second | A, second |
|---|---|---|---|---|
| 2 x 2K, first tokens / decode each | 1.5 s / 70 | 1.5 s / 73 | 1.5 s / 76 | 1.5 s / 76 |
| 2 x 30K | 7.5 and 11.2 s / 35 and 64 | 7.7 and 11.4 s / 34 and 64 | 7.6 and 11.3 s / 34 and 68 | 7.5 and 11.1 s / 35 and 68 |
| 2 x 121K | 39.8 s / 70 | 44.2 s / 41 | 39.5 s / 69 | 40.2 s / 69 |

The first B server's 2 x 121K pair arrived 0.1 s after the previous 121K prompt, while that prompt's
checkpoint was still being written in the background; the pages it held left about 1,500 fewer experts
in VRAM for the pair. The same can happen on either build, and the second B server, given the time,
matched A.

### Images

42 of 42 questions answered correctly over the two B servers: the color and text of a test card, the
busiest day and its count on a bar chart, an invoice number and total, a shape and its color, words on a
1920 x 1080 photo, the direction of a ball in a 24-frame video, three images in one prompt, a follow-up
question about an image already in the conversation, and an image after a 30K-token document.

| | |
|---|---|
| encode, new image up to 1024 x 1024 | 0.14 to 0.2 s |
| encode, 1920 x 1080 | 0.6 s |
| encode, first image after a 500K-token request | 1.1 s, while the expert cache refills |
| a repeated image | read from the checkpoint cache, no encode |
| another session decoding while 4 images arrive | 114 to 116 tok/s, against 127 beside 4 text questions |
| VRAM / pinned RAM for the vision tower | 10 MiB / 0.85 GiB; the expert cache keeps all 10,239 frames |

Data: `data/qwen4.4/` (`A1`, `B1`, `B2`, `A2` in run order; `*-vis.jsonl` are the image questions, asked by
`tools/v100/qwen4_vision_check.py` with the images in `tools/v100/vision-fixtures/`).

## 13. Release 0.24.0-v100-qwen4.5: checkpoint writes beside decode

`deploy/v100-qwen4/serve.sh two-sessions` (524,288-token context, images on), measured on 2026-12-13
across six servers on the same card and disk, two of each `NINFER_NVME_WRITE_GATE` mode in the order
`idle`, `prefill`, `never`, `never`, `prefill`, `idle`.

| | before (`idle`), two runs | this release (`prefill`), two runs |
|---|---|---|
| prompt 8K / 30K / 121K / 500K | 1.22-1.24 / 4.53-4.54 / 18.35-18.39 / 92.1-92.4 s | 1.23-1.26 / 4.54 / 18.38-18.42 / 92.5-92.6 s |
| decode math / edit / code / story, tok/s | 192 / 570 / 204 / 129-130 | 192 / 570 / 204 / 130 |
| 24-prompt decode set, mean tok/s | 196.1 / 194.9 | 199.8 / 199.9 |
| warm turn on a 30K conversation | 1.21 / 1.39 s | 0.91 / 0.87 s |
| a 30K prompt right after long ones | 6.2-6.3 s | 4.2-4.3 s |
| a 121K prompt right after long ones | 20.7-20.8 s | 18.2 s |
| two 30K prompts at once, decode each | 35 and 65-66 tok/s | 80 and 80 tok/s |
| two 121K prompts at once | 39.8-42.0 s, 54-69 tok/s each | 38.5-38.7 s, 70-75 tok/s each |
| decode with a 500K-token context | 58 / 84 tok/s | 101 / 101 tok/s |

A checkpoint larger than half of the RAM cache keeps up to 4 GiB of its pages on the GPU until they are
written to the NVMe tier. Previously (`idle`), those writes waited until no request ran at all, taking
19 to 146 s under steady traffic and leaving about 1,500 fewer experts in VRAM for a long request
arriving meanwhile. Running them beside decoding and pausing only during prefill (`prefill`, the default)
lets them finish in 3 to 7 s: follow-up prompts, concurrent 30K and 121K runs, and decode at 500K context
improve, while lone prompt prefill (8K to 500K) and single-request decode are unchanged. `never` measured
like `prefill` except one warm turn (1.78 s), as writes ran beside its prefill.

Data: [docs/benchmarks/v100-qwen4/data/qwen4.5/](docs/benchmarks/v100-qwen4/data/qwen4.5/).

## 14. Release 0.24.0-v100-qwen4.6: NVFP4 and sessions decoded together

### Conditions and method

Same card and host as the earlier releases: Tesla V100-PCIe-32GB, 250 W, ECC off, memory clock 1,053 MHz
(stock 877 MHz), PCIe Gen3 x8, Ryzen 9 5950X, 64 GB RAM shared with another model server, NVMe drive.
Prompts are wikitext-2 text with an invented fact and a question (as in section 2); token counts are a few
percent below the nominal lengths with this tokenizer. Every reply in every table below was correct.

- **Release runs (both files, all profiles):** measured 2026-12-17 on the release build for both NVIDIA's
  NVFP4 checkpoint and Unsloth's UD-Q6_K_XL, using `deploy/v100-qwen4/serve.sh` and its profiles, with the
  NVMe checkpoint tier on. Copy drafts (`--ngram-draft-tokens 15`) are on in `one-session` and `two-sessions`
  only, not in `four-sessions` or `eight-sessions`.
- **1M context:** NVFP4, one session started by hand with `--max-context 1048576 --kv-capacity 1048576`
  (no profile ships this), measured 2026-12-16 on the release build.

### One request at a time, cold prompts (`two-sessions` profile)

| Prompt (tokens: NVFP4 / Q6) | NVFP4 TTFT | NVFP4 tok/s (TFLOPS) | NVFP4 decode | Q6 TTFT | Q6 tok/s (TFLOPS) | Q6 decode |
|---|---|---|---|---|---|---|
| 2K (1,958 / 1,962) | 0.45 s | 4,381 (26.2) | 217 | 0.44 s | 4,442 (26.6) | 192 |
| 8K (7,602 / 7,602) | 1.19 s | 6,403 (38.3) | 211 | 1.17 s | 6,522 (39.0) | 212 |
| 30K (29,501 / 29,503) | 4.41 s | 6,684 (40.0) | 224 | 4.38 s | 6,730 (40.2) | 198 |
| 60K (57,413 / 57,412) | 7.96 s | 7,216 (43.2) | 230 | 8.21 s | 6,991 (41.8) | 202 |
| 121K (115,264 / 115,267) | 16.44 s | 7,011 (41.9) | 205 | 17.52 s | 6,580 (39.4) | 166 |
| 260K (243,679 / 243,674) | 37.48 s | 6,501 (38.9) | 178 | 39.23 s | 6,212 (37.1) | 138 |
| 500K (469,664 / 469,668) | 80.97 s | 5,801 (34.7) | 161 | 85.80 s | 5,474 (32.7) | 127 |

Warm turn on a cached ~30K conversation (3,686 new tokens): NVFP4 0.81 s (29,756 cached tokens), Q6 0.95 s
(29,760 cached tokens).

### Decoding, one request (`two-sessions`)

| Workload | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, median, range) | 212.7, 197.4 (154.8-311.3) | 201.5, 189.6 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 623.2-623.7 | 571.5-571.6 |
| Python package, temperature 0.6 | 222.8 | 203.6-204.9 |
| Math with thinking, greedy | 234.5-235.2 | 192.2-192.7 |
| Story, temperature 0.6 | 141.7 | 128.5-129.3 |

Sampled cases follow different text on each model file, so compare files on the 24-prompt set.

### Decode by context length, 2K to 121K (24 varied prompts, 2 answers per case)

Decode tok/s, mean (range) over the answers. The document came from the cache for 155 of 160 answers on both
files (the most tokens any answer had to process first was 115,292 on NVFP4 and 115,295 on Q6).

**NVFP4:**

| Context | 24 varied prompts | Edited file | Code | Math | Story |
|---|---|---|---|---|---|
| 1,929 | 205 (146-299) | 613 (612-614) | 210 (205-216) | 218 | 136 (132-140) |
| 7,574 | 202 (144-304) | 611 (611-612) | 231 (220-242) | 223 | 136 (133-140) |
| 29,469 | 204 (143-305) | 605 | 227 | 242 | 131 (129-134) |
| 57,383 | 195 (139-311) | 599 | 218 (212-224) | 195 (194-196) | 128 (126-130) |
| 115,235 | 189 (135-299) | 577 (573-581) | 144 (142-145) | 211 (210-212) | 131 (128-133) |

**Q6 (UD-Q6_K_XL):**

| Context | 24 varied prompts | Edited file | Code | Math | Story |
|---|---|---|---|---|---|
| 1,928 | 193 (144-261) | 560 (557-562) | 219 (218-220) | 192 | 130 (128-131) |
| 7,567 | 191 (139-265) | 555 (554-557) | 229 (226-231) | 200 (199-201) | 130 (129-130) |
| 29,466 | 191 (133-294) | 540 (540-541) | 211 (209-212) | 200 (197-202) | 127 |
| 57,382 | 187 (137-282) | 472 (398-546) | 204 (193-215) | 209 (208-209) | 127 |
| 115,238 | 175 (124-261) | 517 (505-530) | 170 (164-177) | 207 (202-212) | 104 (81-126) |

### Decode by context length, 260K and 500K (8 varied prompts, 1 answer per case, fresh server)

Decode tok/s, mean (range) over the answers. The document came from the cache for 22 of 24 answers on both
files (the most tokens any answer had to process first was 469,695 on both).

| Context (NVFP4 / Q6) | NVFP4: 8 prompts / edit / code / math / story | Q6: 8 prompts / edit / code / math / story |
|---|---|---|
| 243,645 / 243,647 | 174 (142-224) / 555 / 198 / 196 / 134 | 143 (102-207) / 390 / 167 / 160 / 113 |
| 469,638 / 469,638 | 159 (143-216) / 523 / 178 / 178 / 121 | 63 (26-107) / 252 / 85 / 110 / 63 |

Decode on a long context is where NVFP4 gains most: its experts take less VRAM, so the growing attention
cache takes fewer expert slots and fewer expert lookups miss VRAM (at 500K context on 8 varied prompts,
NVFP4 decodes at 159 tok/s against 63 tok/s for Q6).

### Concurrent requests: `two-sessions` (1 and 2 requests at once, 2K to 500K)

| Prompt tokens each | Sessions | NVFP4 first token, each | NVFP4 prompt tok/s (TFLOPS) | NVFP4 decode, each (all) | Q6 first token, each | Q6 prompt tok/s (TFLOPS) | Q6 decode, each (all) |
|---|---|---|---|---|---|---|---|
| 2,048 | 1 | 0.5 s | 3,791 (22.7) | 205 (205) | 0.6 s | 3,461 (20.7) | 178 (178) |
| 2,048 | 2 | 0.8 / 0.8 s | 4,954 (29.6) | 126 / 131 (257) | 0.8 / 0.8 s | 4,899 (29.3) | 116 / 113 (230) |
| 30,000 | 1 | 4.4 s | 6,722 (40.2) | 211 (211) | 4.4 s | 6,674 (39.9) | 185 (185) |
| 30,000 | 2 | 8.1 / 8.1 s | 7,250 (43.4) | 137 / 131 (268) | 8.5 / 8.4 s | 6,965 (41.7) | 127 / 124 (251) |
| 121,000 | 1 | 16.4 s | 7,026 (42.0) | 221 (221) | 17.6 s | 6,556 (39.2) | 177 (177) |
| 121,000 | 2 | 33.3 / 33.3 s | 6,919 (41.4) | 120 / 121 (241) | 36.5 / 36.5 s | 6,310 (37.7) | 82 / 88 (171) |
| 500,000 | 1 | 80.7 s | 5,821 (34.8) | 158 (158) | 86.5 s | 5,430 (32.5) | 128 (128) |
| 500,000 | 2 | 171.3 / 165.2 s | 5,483 (32.8) | 72 / 26 (98) | 196.5 / 196.3 s | 4,781 (28.6) | 43 / 41 (84) |

### Concurrent requests: `four-sessions` and `eight-sessions`

**NVFP4:**

| Profile, sessions x prompt | First token, each | Prompt tok/s, all (TFLOPS) | Decode tok/s, each | Decode tok/s, all |
|---|---|---|---|---|
| `four-sessions`, 4 x 2,048 | 1.5 / 1.5 / 1.6 / 1.6 s | 4,914 (29.4) | 94 / 94 / 93 / 91 | 372 |
| `four-sessions`, 4 x 30,000 | 16.2 / 16.3 / 16.3 / 16.3 s | 7,225 (43.2) | 96 / 91 / 88 / 91 | 366 |
| `four-sessions`, 4 x 121,000 | 67.2 / 67.3 / 67.3 / 67.2 s | 6,849 (41.0) | 90 / 85 / 85 / 80 | 339 |
| `eight-sessions`, 8 x 2,048 | 3.0 / 3.0 / 3.0 / 3.1 / 3.2 / 3.2 / 3.1 / 3.2 s | 4,889 (29.2) | 55 / 54 / 54 / 54 / 54 / 54 / 54 / 54 | 432 |
| `eight-sessions`, 8 x 30,000 | 32.8 / 33.0 / 32.9 / 33.0 / 33.1 / 32.9 / 32.9 / 33.0 s | 7,134 (42.7) | 54 / 53 / 54 / 53 / 53 / 53 / 53 / 53 | 428 |

**Q6 (UD-Q6_K_XL):**

| Profile, sessions x prompt | First token, each | Prompt tok/s, all (TFLOPS) | Decode tok/s, each | Decode tok/s, all |
|---|---|---|---|---|
| `four-sessions`, 4 x 2,048 | 1.6 / 1.6 / 1.7 / 1.6 s | 4,661 (27.9) | 85 / 87 / 86 / 83 | 341 |
| `four-sessions`, 4 x 30,000 | 16.9 / 16.9 / 17.0 / 17.1 s | 6,917 (41.4) | 77 / 72 / 73 / 74 | 296 |
| `four-sessions`, 4 x 121,000 | 81.1 / 74.8 / 81.6 / 81.4 s | 5,648 (33.8) | 44 / 22 / 50 / 48 | 163 |
| `eight-sessions`, 8 x 2,048 | 3.5 / 3.4 / 3.3 / 3.2 / 3.4 / 3.3 / 3.5 / 3.4 s | 4,467 (26.7) | 51 / 50 / 51 / 52 / 50 / 51 / 51 / 50 | 406 |
| `eight-sessions`, 8 x 30,000 | 35.0 / 35.1 / 35.7 / 35.4 / 35.5 / 35.2 / 35.3 / 35.8 s | 6,591 (39.4) | 40 / 40 / 42 / 40 / 41 / 39 / 40 / 43 | 324 |

### Concurrent requests: total decode tok/s across sessions

Each session sends a different prompt of the given length; total is the sum of the sessions' decode speeds
("decode tok/s, all"), measured on 2026-12-17 with `--mtp-rows-verify`.

| Profile, sessions x prompt | NVFP4 | Q6 |
|---|---|---|
| `two-sessions`, 2 x 2K | 257 | 230 |
| `two-sessions`, 2 x 30K | 268 | 251 |
| `two-sessions`, 2 x 121K | 241 | 171 |
| `four-sessions`, 4 x 2K | 372 | 341 |
| `four-sessions`, 4 x 30K | 366 | 296 |
| `four-sessions`, 4 x 121K | 339 | 163 |
| `eight-sessions`, 8 x 2K | 432 | 406 |
| `eight-sessions`, 8 x 30K | 428 | 324 |

### Profiles compared, one request at a time

`four-sessions` and `eight-sessions` run without copy drafts (`--ngram-draft-tokens`), so a single request's
edited-file case is slower there (NVFP4 372, Q6 338-346 tok/s) than on `one-session` and `two-sessions`.

**NVFP4:**

| Profile | 30K prompt | 121K prompt | Warm turn (~30K) | Edit | Math | Code | Story |
|---|---|---|---|---|---|---|---|
| `one-session` | 4.58 s (6,440 tok/s) | 16.39 s (7,034 tok/s) | 0.83 s | 615.0-623.8 | 233.5-234.5 | 197.9-222.6 | 139.5-140.4 |
| `two-sessions` | 4.41 s (6,684 tok/s) | 16.44 s (7,011 tok/s) | 0.81 s | 623.2-623.7 | 234.5-235.2 | 222.8 | 141.7 |
| `four-sessions` | 4.42 s (6,680 tok/s) | 16.48 s (6,997 tok/s) | 0.82 s | 372.2-372.6 | 233.2-233.7 | 228.1-228.8 | 139.4-141.0 |
| `eight-sessions` | 4.55 s (6,478 tok/s) | does not fit | 0.82 s | 371.9-372.3 | 232.5-233.4 | 228.0-229.6 | 139.1-139.4 |

**Q6 (UD-Q6_K_XL):**

| Profile | 30K prompt | 121K prompt | Warm turn (~30K) | Edit | Math | Code | Story |
|---|---|---|---|---|---|---|---|
| `one-session` | 4.53 s (6,518 tok/s) | 17.31 s (6,660 tok/s) | 0.86 s | 570.1-570.6 | 192.1-192.5 | 176.0-204.7 | 127.5-128.0 |
| `two-sessions` | 4.38 s (6,730 tok/s) | 17.52 s (6,580 tok/s) | 0.95 s | 571.5-571.6 | 192.2-192.7 | 203.6-204.9 | 128.5-129.3 |
| `four-sessions` | 4.54 s (6,505 tok/s) | 17.64 s (6,535 tok/s) | 0.89 s | 346.0-346.1 | 191.8-192.7 | 207.0-207.3 | 130.2-130.5 |
| `eight-sessions` | 4.99 s (5,917 tok/s) | does not fit | 0.98 s | 337.8-338.1 | 185.8-186.3 | 201.4 | 125.8-126.1 |

### One million tokens of context (NVFP4, one session)

Started by hand with `--max-context 1048576 --kv-capacity 1048576`: a 939,019-token prompt reached its first
token after 200.0 s (4,695 tok/s) and decoded at 93 tok/s with a correct answer.

### Data files

Data: [docs/benchmarks/v100-qwen4/data/qwen4.6/](docs/benchmarks/v100-qwen4/data/qwen4.6/):

- `nvfp4-` and `q6-` files (all `.jsonl`): `two-single`, `two-decode-set`, `two-decode-ctx-2k-121k`,
  `two-decode-ctx-261k-512k`, `two-multi`, `one-single`, `four-single`, `four-multi`, `eight-single`,
  `eight-multi`
- `nvfp4-one-million-context.jsonl`

They print as tables with `tools/v100/qwen4_bench.py report FILE...`.

## 15. Release 0.24.0-v100-qwen4.7: NVFP4 with 16-bit activations

### Conditions and method

Card: Tesla V100-PCIe-32GB, ECC off, memory clock raised from 877 MHz to 1,053 MHz. Host: Ryzen 9 5950X, 62.7 GiB RAM, NVMe drive. All runs were measured on 2026-12-18 through the HTTP API with the flags of `deploy/v100-qwen4/serve.sh` and the NVMe checkpoint tier on.

Prompts are wikitext-2 text with an invented fact and a question, as in section 2. Token counts are a few percent below the nominal lengths with this tokenizer. Every reply in every table below was correct.

- `deploy/v100-qwen4/serve.sh` reads the expert format from the model file and picks the matching contexts: up to 1,048,576 tokens per session on NVFP4 and 524,288 on UD-Q6_K_XL.
- Copy drafts (`--ngram-draft-tokens 15`) are on in `one-session` and `two-sessions`, and off in `four-sessions` and `eight-sessions`. Multi-session profiles pass `--prefill-decode-share 50`.
- The `eight-sessions` profile was measured on two separate server starts (first start, second start) for both model files.

### One request at a time, cold prompts (`two-sessions` profile)

| Prompt (tokens: NVFP4 / Q6) | NVFP4 TTFT | NVFP4 tok/s (TFLOPS) | NVFP4 decode | Q6 TTFT | Q6 tok/s (TFLOPS) | Q6 decode |
|---|---|---|---|---|---|---|
| 2K (1,960 / 1,959) | 0.45 s | 4,373 (26.2) | 199 | 0.43 s | 4,587 (27.4) | 209 |
| 8K (7,604 / 7,605) | 1.25 s | 6,069 (36.3) | 210 | 1.18 s | 6,438 (38.5) | 216 |
| 30K (29,501 / 29,502) | 4.35 s | 6,782 (40.6) | 207 | 4.39 s | 6,723 (40.2) | 206 |
| 60K (57,411 / 57,411) | 7.94 s | 7,233 (43.3) | 195 | 8.19 s | 7,012 (41.9) | 193 |
| 121K (115,270 / 115,268) | 16.39 s | 7,034 (42.1) | 186 | 17.46 s | 6,601 (39.5) | 166 |
| 260K (243,677 / 243,677) | 36.78 s | 6,625 (39.6) | 205 | 39.30 s | 6,201 (37.1) | 156 |
| 500K (469,666 / 469,669) | 79.03 s | 5,943 (35.5) | 173 | 85.99 s | 5,462 (32.7) | 121 |

Warm turn on a cached ~30K conversation (3,686 new tokens): NVFP4 0.80 s (29,758 cached tokens), Q6 0.88 s (29,756 cached tokens).

### Decoding, one request (`two-sessions`)

| Workload | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, median, range) | 203.5, 197.2 (139.7-296.1) | 201.9, 189.6 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 618.4 | 570.7-571.8 |
| Python package, temperature 0.6 | 210.0 | 204.7-205.0 |
| Math with thinking, greedy | 228.3-228.5 | 191.8-192.3 |
| Story, temperature 0.6 | 134.2 | 130.7-130.8 |

Sampled cases follow different text on each model file, so compare files on the 24-prompt set.

### Decode by context length, 2K to 500K (`two-sessions`)

Decode tok/s, mean (range) over the answers. The document came from the cache for 177 of 184 answers on both files; the most tokens any answer processed first was 469,695 on NVFP4 and 469,693 on Q6.

| Context (NVFP4 / Q6) | NVFP4: 24 prompts / edit / code / math / story | Q6: 24 prompts / edit / code / math / story |
|---|---|---|
| 1,934 / 1,931 | 205 (148-315) / 610 (610-611) / 232 (231-233) / 207 (201-214) / 132 | 201 (142-272) / 554 (548-559) / 245 (243-247) / 210 (208-212) / 134 (133-136) |
| 7,571 / 7,571 | 201 (140-311) / 607 (605-608) / 222 (221-224) / 206 / 134 | 195 (131-273) / 559 (558-559) / 232 (227-238) / 198 / 129 |
| 29,470 / 29,473 | 194 (139-283) / 595 (592-598) / 243 (240-246) / 217 / 127 (124-129) | 186 (135-243) / 541 (540-542) / 225 (221-229) / 197 / 132 |
| 57,380 / 57,382 | 188 (128-287) / 590 (588-592) / 243 (241-244) / 210 (210-211) / 125 (123-127) | 192 (130-301) / 543 (541-546) / 215 (212-218) / 174 (172-175) / 125 (122-127) |
| 115,237 / 115,234 | 179 (136-258) / 575 / 200 (200-201) / 208 / 121 | 175 (125-267) / 518 (506-529) / 191 (189-192) / 194 (190-198) / 123 (122-123) |
| 243,645 / 243,647 | 168 (142-232) / 543 / 210 / 189 / 127 | 141 (108-195) / 397 / 166 / 187 / 114 |
| 469,638 / 469,636 | 156 (133-207) / 515 / 118 / 174 / 112 | 113 (84-155) / 261 / 108 / 110 / 87 |

NVFP4 experts take 16.87 GiB of VRAM against 24.61 GiB for Q6. That leaves about 9.6 GB free for the attention cache on NVFP4 before it borrows expert slots from VRAM.

### Concurrent requests: `two-sessions` (1 and 2 requests at once, 2K to 500K)

| Prompt tokens each | Sessions | NVFP4 first token, each | NVFP4 prompt tok/s (TFLOPS) | NVFP4 decode, each (all) | Q6 first token, each | Q6 prompt tok/s (TFLOPS) | Q6 decode, each (all) |
|---|---|---|---|---|---|---|---|
| 2,048 | 1 | 0.5 s | 3,934 (23.5) | 193 (193) | 0.6 s | 3,594 (21.5) | 175 (175) |
| 2,048 | 2 | 0.8 / 0.8 s | 4,861 (29.1) | 127 / 133 (260) | 0.8 / 0.8 s | 4,791 (28.7) | 111 / 114 (226) |
| 30,000 | 1 | 4.4 s | 6,715 (40.2) | 227 (227) | 4.4 s | 6,666 (39.9) | 196 (196) |
| 30,000 | 2 | 8.1 / 8.1 s | 7,260 (43.4) | 132 / 134 (266) | 8.5 / 8.5 s | 6,939 (41.5) | 120 / 123 (243) |
| 121,000 | 1 | 16.4 s | 7,034 (42.1) | 205 (205) | 17.6 s | 6,564 (39.3) | 165 (165) |
| 121,000 | 2 | 33.3 / 33.3 s | 6,926 (41.4) | 112 / 114 (226) | 36.5 / 36.6 s | 6,297 (37.7) | 82 / 82 (164) |
| 500,000 | 1 | 78.8 s | 5,959 (35.6) | 162 (162) | 86.3 s | 5,441 (32.5) | 117 (117) |
| 500,000 | 2 | 170.1 / 160.6 s | 5,522 (33.0) | 131 / 27 (158) | 193.2 / 193.0 s | 4,861 (29.1) | 42 / 44 (86) |

In the concurrent tables, "decode tok/s, each" is a session's own average over its answer. Sessions that finish reading early decode at the reduced share until the others finish, giving rows like `131 / 27` or `47 / 49 / 17 / 17`.

### A short request beside a long prompt

One session reads a 500,000-token prompt on `two-sessions` (`--prefill-decode-share 50`) while the other session sends short requests.

| Short request | NVFP4 first token | NVFP4 decode tok/s | Q6 first token | Q6 decode tok/s |
|---|---|---|---|---|
| On an idle server | 0.1 s | 101.4 | 0.1 s | 125.7 |
| Beside the long prompt (run 1) | 2.5 s | 46.1 | 2.7 s | 23.4 |
| Beside the long prompt (run 2) | 2.6 s | 47.0 | 2.9 s | 22.5 |
| Beside the long prompt (run 3) | 2.7 s | 49.0 | 3.0 s | 21.6 |

The 500,000-token prompt itself while serving the short requests:

| File | Prompt tokens | First token | Prompt tok/s (TFLOPS) | Decode tok/s | Reply |
|---|---|---|---|---|---|
| NVFP4 | 500,000 | 84.4 s | 5,568 (33.3) | 140 | correct |
| Q6 | 500,000 | 98.2 s | 4,785 (28.6) | 90 | correct |

### A shared attention cache (NVFP4)

On `two-sessions` (2 x 1,048,576 sharing 1,310,720 tokens), one session sends a 1,000,000-token prompt and 30 s later the second session sends a 200,000-token prompt.

| Prompt tokens | Sessions | First token | Prompt tok/s (TFLOPS) | Decode tok/s | Reply |
|---|---|---|---|---|---|
| 1,000,000 | 1 | 256.3 s | 3,655 (21.9) | 74 | correct |
| 200,000 | 1 | 86.8 s | 2,177 (13.0) | 14 | correct |

### Concurrent requests: `four-sessions` and `eight-sessions`

**NVFP4:**

| Profile, sessions x prompt | First token, each | Prompt tok/s, all (TFLOPS) | Decode tok/s, each | Decode tok/s, all |
|---|---|---|---|---|
| `four-sessions`, 4 x 2,048 | 1.5 / 1.6 / 1.6 / 1.5 s | 4,822 (28.8) | 87 / 88 / 87 / 90 | 352 |
| `four-sessions`, 4 x 30,000 | 16.4 / 16.5 / 16.5 / 16.4 s | 7,151 (42.8) | 94 / 87 / 89 / 87 | 358 |
| `four-sessions`, 4 x 121,000 | 66.5 / 66.5 / 66.4 / 66.4 s | 6,933 (41.5) | 79 / 81 / 78 / 80 | 318 |
| `four-sessions`, 4 x 300,000 | 196.3 / 196.1 / 185.3 / 185.1 s | 5,720 (34.2) | 47 / 49 / 17 / 17 | 130 |
| `eight-sessions`, 8 x 2,048 (first start) | 3.0 / 3.2 / 3.0 / 3.1 / 3.2 / 3.1 / 3.0 / 3.2 s | 4,878 (29.2) | 55 / 55 / 56 / 55 / 55 / 54 / 55 / 55 | 440 |
| `eight-sessions`, 8 x 2,048 (second start) | 3.0 / 3.2 / 3.0 / 3.1 / 3.2 / 3.0 / 3.1 / 3.2 s | 4,908 (29.3) | 52 / 51 / 52 / 51 / 51 / 52 / 51 / 51 | 412 |
| `eight-sessions`, 8 x 30,000 (first start) | 32.7 / 32.8 / 32.7 / 32.6 / 32.6 / 32.8 / 32.6 / 32.5 s | 7,196 (43.0) | 52 / 52 / 52 / 52 / 52 / 52 / 51 / 53 | 414 |
| `eight-sessions`, 8 x 30,000 (second start) | 32.6 / 32.6 / 32.6 / 32.7 / 32.7 / 32.8 / 32.8 / 32.8 s | 7,192 (43.0) | 54 / 54 / 53 / 54 / 53 / 53 / 54 / 54 | 429 |
| `eight-sessions`, 8 x 121,000 (first start) | 143.0 / 142.8 / 142.7 / 154.0 / 153.8 / 142.4 / 142.4 / 153.6 s | 5,989 (35.8) | 16 / 16 / 15 / 42 / 41 / 15 / 15 / 40 | 200 |

**Q6 (UD-Q6_K_XL):**

| Profile, sessions x prompt | First token, each | Prompt tok/s, all (TFLOPS) | Decode tok/s, each | Decode tok/s, all |
|---|---|---|---|---|
| `four-sessions`, 4 x 2,048 | 1.6 / 1.6 / 1.6 / 1.7 s | 4,718 (28.2) | 85 / 89 / 92 / 88 | 353 |
| `four-sessions`, 4 x 30,000 | 17.0 / 16.9 / 16.9 / 16.8 s | 6,949 (41.6) | 75 / 80 / 71 / 72 | 298 |
| `four-sessions`, 4 x 121,000 | 75.3 / 86.7 / 86.2 / 86.4 s | 5,318 (31.8) | 19 / 49 / 46 / 48 | 162 |
| `eight-sessions`, 8 x 2,048 (first start) | 3.3 / 3.5 / 3.3 / 3.3 / 3.5 / 3.4 / 3.4 / 3.4 s | 4,483 (26.8) | 50 / 49 / 50 / 49 / 50 / 49 / 49 / 49 | 396 |
| `eight-sessions`, 8 x 2,048 (second start) | 3.5 / 3.4 / 3.3 / 3.3 / 3.5 / 3.3 / 3.3 / 3.4 s | 4,510 (27.0) | 50 / 50 / 50 / 50 / 50 / 52 / 51 / 50 | 404 |
| `eight-sessions`, 8 x 30,000 (first start) | 51.6 / 51.1 / 51.2 / 51.7 / 51.9 / 51.1 / 51.3 / 51.5 s | 4,550 (27.2) | 41 / 40 / 40 / 42 / 43 / 40 / 40 / 40 | 326 |
| `eight-sessions`, 8 x 30,000 (second start) | 49.9 / 49.6 / 49.8 / 49.6 / 49.4 / 49.7 / 50.0 / 50.2 s | 4,705 (28.1) | 41 / 40 / 40 / 40 / 40 / 40 / 42 / 43 | 326 |

With eight 30,000-token sessions, Q6 prompt speed depends on how much of the 20.35 GiB n-gram table fits in 62.7 GiB RAM beside the experts; the rest streams from NVMe.

### Concurrent requests: total decode tok/s across sessions

Each session sends a different prompt of the given length; total is the sum of the sessions' decode speeds. Eight-session rows show both starts (first / second). A dash means the prompt is longer than that profile's context for the file.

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

### Profiles compared, one request at a time

`four-sessions` and `eight-sessions` run without n-gram copy drafts, so the edited-file case is slower there than on `one-session` and `two-sessions`.

**NVFP4:**

| Profile | 30K prompt | 121K prompt | Warm turn (~30K) | Edit | Math | Code | Story |
|---|---|---|---|---|---|---|---|
| `one-session` | 4.43 s (6,664 tok/s) | 16.40 s (7,030 tok/s) | 0.82 s | 619.0-619.5 | 226.7-227.4 | 209.0-209.3 | 103.7-134.0 |
| `two-sessions` | 4.35 s (6,782 tok/s) | 16.39 s (7,034 tok/s) | 0.80 s | 618.4 | 228.3-228.5 | 210.0 | 134.2 |
| `four-sessions` | 4.43 s (6,661 tok/s) | 16.42 s (7,020 tok/s) | 0.84 s | 369.5-369.6 | 228.9 | 209.7-210.3 | 134.1-134.2 |
| `eight-sessions` (first start) | 4.68 s (6,298 tok/s) | — | 0.82 s | 369.2-369.5 | 228.2-228.7 | 209.8-210.1 | 134.0-134.1 |
| `eight-sessions` (second start) | 4.61 s (6,395 tok/s) | — | 0.86 s | 369.5-369.6 | 228.7-228.9 | 209.8-210.0 | 133.9-134.0 |

**Q6 (UD-Q6_K_XL):**

| Profile | 30K prompt | 121K prompt | Warm turn (~30K) | Edit | Math | Code | Story |
|---|---|---|---|---|---|---|---|
| `one-session` | 5.03 s (5,869 tok/s) | 17.28 s (6,671 tok/s) | 0.83 s | 569.5-570.4 | 192.0-192.5 | 168.6-204.1 | 121.8-129.1 |
| `two-sessions` | 4.39 s (6,723 tok/s) | 17.46 s (6,601 tok/s) | 0.88 s | 570.7-571.8 | 191.8-192.3 | 204.7-205.0 | 130.7-130.8 |
| `four-sessions` | 4.75 s (6,217 tok/s) | 17.64 s (6,534 tok/s) | 0.87 s | 346.0-346.1 | 191.4-192.5 | 205.6-206.9 | 118.9-128.9 |
| `eight-sessions` (first start) | 4.96 s (5,945 tok/s) | — | 0.89 s | 333.5-337.1 | 179.6-185.9 | 195.2-198.9 | 121.2-123.9 |
| `eight-sessions` (second start) | 5.87 s (5,031 tok/s) | — | 0.93 s | 334.0-335.7 | 135.1-185.2 | 195.4-195.8 | 121.9-124.0 |

### Decoding with 750K and 1M tokens of context (NVFP4)

Measured on the `one-session` profile. Decode tok/s, mean (range) over the answers. The document came from the cache for 22 of 24 answers; the most tokens any answer processed first was 936,828.

| Context | 24 varied prompts | Edited file | Code | Math | Story |
|---|---|---|---|---|---|
| 703,247 | 133 (111-183) | 490 | 170 | 153 | 93 |
| 936,771 | 124 (97-165) | 386 | 147 | 142 | 87 |

### One million tokens of context (NVFP4, one session)

Cold nominal 1,000,000-token prompt on the `one-session` profile. VRAM in use at the end: 31,862 MiB of 32,768.

| Prompt tokens | Sessions | First token | Prompt tok/s (TFLOPS) | Decode tok/s | Reply |
|---|---|---|---|---|---|
| 1,000,000 | 1 | 207.2 s | 4,520 (27.0) | 84 | correct |

### Images and video

Measured with `tools/v100/qwen4_vision_check.py` on `two-sessions` with `NINFER_VISION=1`. NVFP4 was checked on the final build; UD-Q6_K_XL was checked earlier the same day, before the NVFP4 kernel and profile work, with no later change to its code path.

Unsloth's `mmproj-BF16.gguf` (902,822,144 bytes) was added with `tools.convert.add_mmproj` (333 vision objects, every text weight copied unchanged; NVFP4 output is 23,369,526,016 bytes / 23.4 GB against 22.5 GB text-only; `.ngram` unchanged). Every check passed on both files (23 records each, no failure). The suite tests five images and a 24-frame video three times each (18 of 18), three images in one prompt, a follow-up question, an image after a 30K-token document, and images during text decode.

Time to first token for a new image or video (not cached):

| Case | NVFP4 | Q6 |
|---|---|---|
| `card.png` (1,064 prompt tokens) | 0.87 s | 0.78 s |
| `chart.png` (919) | 0.60 s | 0.60 s |
| `invoice.png` (337) | 0.34 s | 0.37 s |
| `small.png` (118) | 0.26 s | 0.27 s |
| `big.jpg` (2,076) | 1.17 s | 1.15 s |
| `ball.mp4` (24 frames, 720) | 0.52 s | 0.57 s |

Three images in one prompt (2,260 prompt tokens): first token in 1.15 s (NVFP4) and 1.08 s (Q6). An image after a 30K-token document (29,772 prompt tokens): 5.35 s (NVFP4) and 5.28 s (Q6). Encoding on NVFP4 took 322.7 ms for 1,024 image tokens, 198.2 ms for 880, and 140.0 ms for 300; 852 MiB of the tower streams into expert memory lent for the moment.

Decode speed of a 900-token text answer:

| Condition | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| Alone | 138.3-139.5 | 142.8-143.2 |
| While four image questions arrived | 112.2-121.4 | 123.2-123.3 |
| While four text questions arrived | 123.4-131.0 | 131.6-132.4 |

### Kernel timings and dense-layer error (NVFP4 W4A16)

One routed-expert layer (`bench/ops/offloaded_moe_bench`): every token column routed to 8 of 256 experts (2048 x 512 per expert), microseconds per call, median of 40. "Independent" picks experts per column on its own; "shared" shares 60% of the routing logits' spread (`NINFER_BENCH_SHARE=0.6`), matching drafted tokens of one sentence.

| Token columns | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| NVFP4, shared routing | 43.0 | 69.6 | 72.7 | 93.2 | 108.5 | 111.6 | 116.7 | 141.3 | 155.6 |
| NVFP4, independent routing | 43.0 | 69.6 | 103.4 | 113.7 | 139.3 | 162.8 | 183.3 | 272.4 | 338.9 |
| UD-Q6_K_XL (Q6_K), shared routing | 55.3 | 68.6 | 79.9 | 97.3 | 130.0 | 121.9 | 145.4 | 182.3 | 247.8 |
| UD-Q6_K_XL (Q6_K), independent routing | 55.3 | 75.8 | 100.4 | 127.0 | 159.7 | 180.2 | 233.5 | 318.5 | 416.8 |

Dense Q8_0 layers of the NVFP4 file (scaled-FP16 activations against an exact BF16 reference) have relative L2 error 1.53e-3 to 1.68e-3, against 3.6e-3 to 3.9e-3 with 8-bit activations. FP32 heads with 1,013 and 4,109 rows (K = 512, 2048 and 4096) have error 5.5e-8 to 7.4e-8, against 3.6e-3 to 4.2e-3 for 8-bit activations.

### Repeatability against the expert cache

Measured on 2026-12-18 with `tools/v100/qwen4_repeat_probe.py` (twelve fixed prompts, greedy, 300 tokens, one request at a time, two passes per server) before the small-call kernels were added (which use the same arithmetic). By default, a verification call's missing NVFP4 experts are copied to the GPU and computed on the FP16 tensor cores; `NINFER_NVFP4_CPU_VERIFY=1` hands them to the CPU instead.

| Server | Experts in VRAM | Answers equal to the full-cache server's | Two passes equal |
|---|---|---|---|
| Full cache | 10,239 / 10,240 | 12 / 12 (reference) | yes |
| `--expert-cache-mib 11000` (65,536-token context) | 6,518 / 10,240 (63.7%) | 12 / 12 | yes |
| The same with `NINFER_NVFP4_CPU_VERIFY=1` | 6,518 / 10,240 (63.7%) | 0 / 12 and 2 / 12 (first, second pass) | no |

In every NVFP4 benchmark of this release, the expert cache was full at start (10,239 of 10,240 experts in VRAM on all four profiles) and the CPU served none. One-token decode uses FP32 fused multiply-adds and multi-token calls use FP16 tensor cores, so the same prompt can give slightly different text alone and beside other requests; both are valid.

Raw answers: [docs/benchmarks/v100-qwen4/data/qwen4.7/repeatability/](docs/benchmarks/v100-qwen4/data/qwen4.7/repeatability/) (`full-1.json`, `full-2.json`, `small-1.json`, `small-2.json`, `smallcpu-1.json`, `smallcpu-2.json`).

### Data files

Data: [docs/benchmarks/v100-qwen4/data/qwen4.7/](docs/benchmarks/v100-qwen4/data/qwen4.7/):

- `nvfp4-` and `q6-` files (all `.jsonl`): `two-decode-set`, `two-single`, `two-decode-ctx-2k-121k`, `two-decode-ctx-261k-512k`, `two-multi`, `two-beside`, `two-beside-long`, `one-single`, `four-single`, `four-multi`, `eight-single`, `eight-multi`, `eight-single-r2`, `eight-multi-r2`, `vision`
- NVFP4 only: `nvfp4-two-pool-1m.jsonl`, `nvfp4-two-pool-200k.jsonl`, `nvfp4-one-decode-ctx-750k-1m.jsonl`, `nvfp4-one-million-context.jsonl`
- `repeatability/`: `full-1.json`, `full-2.json`, `small-1.json`, `small-2.json`, `smallcpu-1.json`, `smallcpu-2.json`

They print as tables with `tools/v100/qwen4_bench.py report FILE...`.
