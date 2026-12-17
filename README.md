# volta-revival-35B

**Qwen4-35B-A3B on one Tesla V100.** This inference server runs **Qwen4-35B-A3B** with a **524,288-token context** on a single Tesla
V100 32 GB (or 1,048,576 tokens in one session with NVFP4). It runs either NVIDIA's NVFP4 checkpoint or Unsloth's
UD-Q6_K_XL; NVFP4 is the faster of the two. It processes a 30,000-token prompt in 4.4 seconds and generates 154.8 to
311.3 tokens a second on the 24-prompt set with NVFP4 (146.7 to 283.4 with Q6), depending on the text. With the Q6 vision
file it also reads images and video, at no cost to text speed.

This repository is the Qwen4 line of [volta-revival-27B](https://github.com/ddominet/volta-revival-27B) (formerly ninfer-v100-fast).
That project forked [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) to serve
Qwen3.8-27B. This Qwen4 engine uses a different base: it extends the V100 port and Qwen4 support
from [NInfer-3090](https://github.com/ashalliants/ninfer-3090). Both lines trace back to
[Neroued/ninfer](https://github.com/Neroued/ninfer).

Version `0.24.0-v100-qwen4.6`. [Benchmarks](BENCHMARKS.md) ·
[Setup guide for an LLM agent](LLM_SETUP.md) · [What made it fast](INNOVATIONS.md) ·
[Engineering notes](docs/maintainer/volta-port.md) ·
[Release notes](docs/release-notes/RELEASE_NOTES_0.24.0-v100-qwen4.6.md)

## Benchmarks

All figures below were measured on 2026-12-17 on one Tesla V100-PCIe-32GB over the HTTP API with the
flags of `deploy/v100-qwen4/serve.sh` (NVMe checkpoint tier on) for both NVIDIA's NVFP4 checkpoint and Unsloth's
UD-Q6_K_XL (the "before" columns of the concurrent table and the 1M-context run on 2026-12-16). The card runs with ECC off
and its memory clock raised from the stock 877 MHz to 1,053 MHz; a stock card was not measured. Method, hardware
and raw data are in [BENCHMARKS.md](BENCHMARKS.md) (section 14 for this release).

### Prompt processing and decoding by context length

One request at a time on the `two-sessions` profile. Cold prompts have no cached prefix; token counts are a few
percent below the nominal lengths with this tokenizer. Every reply was correct.

| Prompt (tokens: NVFP4 / Q6) | NVFP4 time to first token | NVFP4 tok/s | Q6 time to first token | Q6 tok/s |
|---|---|---|---|---|
| 2K (1,958 / 1,962) | 0.45 s | 4,381 | 0.44 s | 4,442 |
| 8K (7,602 / 7,602) | 1.19 s | 6,403 | 1.17 s | 6,522 |
| 30K (29,501 / 29,503) | 4.41 s | 6,684 | 4.38 s | 6,730 |
| 60K (57,413 / 57,412) | 7.96 s | 7,216 | 8.21 s | 6,991 |
| 121K (115,264 / 115,267) | 16.44 s | 7,011 | 17.52 s | 6,580 |
| 260K (243,679 / 243,674) | 37.48 s | 6,501 | 39.23 s | 6,212 |
| 500K (469,664 / 469,668) | 80.97 s | 5,801 | 85.80 s | 5,474 |

Warm turn on a cached ~30K conversation (3,686 new tokens): NVFP4 0.81 s, Q6 0.95 s.

With NVFP4 in one session started by hand (`--max-context 1048576 --kv-capacity 1048576`), a 939,019-token prompt
reached its first token in 200.0 s (4,695 tok/s) and decoded at 93 tok/s with a correct answer.

Decode speed (tok/s) as the next turn after a cached document, 2K to 121K (24 varied prompts and 2 answers per
case):

| Context (NVFP4 / Q6) | NVFP4: 24 prompts / edit / code / math / story | Q6: 24 prompts / edit / code / math / story |
|---|---|---|
| 1,929 / 1,928 | 205 (146-299) / 613 / 210 / 218 / 136 | 193 (144-261) / 560 / 219 / 192 / 130 |
| 7,574 / 7,567 | 202 (144-304) / 611 / 231 / 223 / 136 | 191 (139-265) / 555 / 229 / 200 / 130 |
| 29,469 / 29,466 | 204 (143-305) / 605 / 227 / 242 / 131 | 191 (133-294) / 540 / 211 / 200 / 127 |
| 57,383 / 57,382 | 195 (139-311) / 599 / 218 / 195 / 128 | 187 (137-282) / 472 / 204 / 209 / 127 |
| 115,235 / 115,238 | 189 (135-299) / 577 / 144 / 211 / 131 | 175 (124-261) / 517 / 170 / 207 / 104 |

Decode speed (tok/s) at 260K and 500K (8 varied prompts and 1 answer per case, fresh server):

| Context (NVFP4 / Q6) | NVFP4: 8 prompts / edit / code / math / story | Q6: 8 prompts / edit / code / math / story |
|---|---|---|
| 243,645 / 243,647 | 174 (142-224) / 555 / 198 / 196 / 134 | 143 (102-207) / 390 / 167 / 160 / 113 |
| 469,638 / 469,638 | 159 (143-216) / 523 / 178 / 178 / 121 | 63 (26-107) / 252 / 85 / 110 / 63 |

Decode on a long context is where NVFP4 gains most: its experts take less VRAM, so the growing attention cache
takes fewer expert slots and fewer expert lookups miss VRAM (at 500K context on 8 varied prompts, NVFP4 decodes
at 159 tok/s against 63 tok/s for Q6).

### Decoding

One request at a time (`two-sessions`):

| Workload | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, range) | 212.7 (154.8-311.3) | 201.5 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 623.2-623.7 | 571.5-571.6 |
| Python package, temperature 0.6 | 222.8 | 203.6-204.9 |
| Math with thinking, greedy | 234.5-235.2 | 192.2-192.7 |
| Story, temperature 0.6 | 141.7 | 128.5-129.3 |

Throughput depends mainly on how many tokens the built-in drafter predicts correctly, so it varies
by prompt more than by anything else. Copied text is the fastest case because the server verifies
up to 15 tokens per step. Sampled cases follow different text on each model file, so compare files
on the 24-prompt set.

### Concurrent requests

Two requests sent at once on `two-sessions` (different prompts of the given length; every reply was correct):

| Prompts | NVFP4 first token, each | NVFP4 decode, each (all) | Q6 first token, each | Q6 decode, each (all) |
|---|---|---|---|---|
| 2 x 2K | 0.8 / 0.8 s | 126 / 131 (257) | 0.8 / 0.8 s | 116 / 113 (230) |
| 2 x 30K | 8.1 / 8.1 s | 137 / 131 (268) | 8.5 / 8.4 s | 127 / 124 (251) |
| 2 x 121K | 33.3 / 33.3 s | 120 / 121 (241) | 36.5 / 36.5 s | 82 / 88 (171) |
| 2 x 500K | 171.3 / 165.2 s | 72 / 26 (98) | 196.5 / 196.3 s | 43 / 41 (84) |

Total decode tok/s across all sessions when each session sends a different prompt of the given length at once.
"Before" was measured on 2026-12-16 without `--mtp-rows-verify` and without batched attention/drafter; "after"
is this release on 2026-12-17 with `--mtp-rows-verify`. Copy drafts (`--ngram-draft-tokens 15`) were on in
`two-sessions` only, as in the profiles.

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

Per-session decode with this release: on NVFP4, 4 x 30K 96/91/88/91 tok/s (first tokens at 16.2-16.3 s),
4 x 121K 90/85/85/80 tok/s (67.2-67.3 s), and 8 x 30K 53-54 tok/s each (32.8-33.1 s); on Q6, 4 x 30K
77/72/73/74 tok/s (16.9-17.1 s), 4 x 121K 44/22/50/48 tok/s (74.8-81.6 s), and 8 x 30K 39-43 tok/s each
(35.0-35.8 s).

### Profiles compared

One request at a time on each profile (time to first token and warm-trial edited-file decode). `four-sessions`
and `eight-sessions` run without copy drafts (`--ngram-draft-tokens`), so the edited-file case is slower there
(NVFP4 372, Q6 338-346 tok/s) than on `one-session` and `two-sessions`.

| Profile | Context each | NVFP4 30K / 121K prompt | NVFP4 edited file | Q6 30K / 121K prompt | Q6 edited file |
|---|---|---|---|---|---|
| `one-session` | 524,288 | 4.58 s / 16.39 s | 615.0-623.8 tok/s | 4.53 s / 17.31 s | 570.1-570.6 tok/s |
| `two-sessions` | 524,288 | 4.41 s / 16.44 s | 623.2-623.7 tok/s | 4.38 s / 17.52 s | 571.5-571.6 tok/s |
| `four-sessions` | 262,144 | 4.42 s / 16.48 s | 372.2-372.6 tok/s | 4.54 s / 17.64 s | 346.0-346.1 tok/s |
| `eight-sessions` | 65,536 | 4.55 s / does not fit | 371.9-372.3 tok/s | 4.99 s / does not fit | 337.8-338.1 tok/s |

### Model file

For Q6, the experts must be 6-bit for all of them to fit on the card. Two ways to produce them were
compared in llama.cpp against the Q8_0 model on wikitext-2 (40 chunks of 1,024 tokens):

| Model file | Mean KL divergence | Same top token | Perplexity | Decode, 24 prompts |
|---|---|---|---|---|
| Unsloth UD-Q6_K_XL, converted directly | 0.0210 | 94.15% | 6.405 | 201 tok/s |
| Q8_0 with its experts re-encoded to Q6_K | 0.0203 | 94.12% | 6.425 | 198 tok/s |
| Unsloth UD-Q4_K_M, for scale | 0.0350 | 92.31% | 6.433 | not served |

Mean KL divergences differ by 4%, about one and a half standard errors, while perplexities lean
the other way; in practice the two Q6 files are equal. Because the reference is the Q8_0 parent of
the re-encoded file, the comparison favours that file if anything. Unsloth's file is quantised
once from the original weights and comes from a published download.

## Getting started

Requirements: a V100 with 32 GB, CUDA 12.8 or 12.9 (CUDA 13 no longer compiles for this card),
about 64 GB of RAM, Linux, Python 3.11 or newer, and about 130 GB free on an NVMe drive (64 GB
more if you enable the disk checkpoint tier).

RAM: the server itself needs about 27 GiB with the `two-sessions` profile (18.3 GiB of expert slots, which also
hold most of the n-gram table, 4 GiB of conversation checkpoints, 3 GiB of buffers and margins). A machine that
runs nothing else needs at least 32 GB; 64 GB was the tested size, shared with a second model server. The
`one-session` profile needs about 6 GiB less. Sizes other than the tested one were not tried.

```bash
git clone https://github.com/ddominet/volta-revival-35B.git && cd volta-revival-35B

# 1. Build the server (an hour the first time on 16 cores)
scripts/v100_build.sh ninfer-serve
```

Choose one of the two model files below: NVFP4 (faster, 22.5 GB, text only) or Unsloth's UD-Q6_K_XL
(30.8 GB, optional vision tower).

**Option A: NVFP4 (faster, text only)**

```bash
# NVIDIA's NVFP4 checkpoint (about 22 GB)
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvidia-Qwen4-35B-A3B-NVFP4

# Export it to GGUF with llama.cpp's converter (tested at llama.cpp commit 08c00f2); the experts stay NVFP4
git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 08c00f2
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python3 llama.cpp/convert_hf_to_gguf.py models/nvidia-Qwen4-35B-A3B-NVFP4 --outtype bf16 \
    --outfile models/gguf/qwen4-35b-a3b-nvfp4.gguf

# The base model's MTP drafter comes from Unsloth's Q8_0 GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir models/gguf

# Convert (CPU only, about 6 minutes)
python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B-NVFP4 --device cpu --dense-format q8_0 \
    --model models/gguf/qwen4-35b-a3b-nvfp4.gguf \
    --mtp-gguf models/gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
    --out models/qwen4_35b_a3b_nvfp4.ninfer \
    --ngram-out models/qwen4_35b_a3b_nvfp4.ngram

# Serve: same script and profiles as the Q6 file
NINFER_MODEL=models/qwen4_35b_a3b_nvfp4.ninfer NINFER_NGRAM_VOLUME=models/qwen4_35b_a3b_nvfp4.ngram \
deploy/v100-qwen4/serve.sh two-sessions
```

The exported GGUF is 66.5 GB (the dense weights are BF16 there), the `.ninfer` file is 22.5 GB, and the n-gram
table is 21.8 GB. The GGUF files can be deleted after conversion. The NVFP4 file has no vision tower in this
release (images were only validated with the Q6 vision file).

**Option B: Unsloth UD-Q6_K_XL (with optional vision tower)**

```bash
# 2. Download Unsloth's UD-Q6_K_XL GGUF (two files, 52 GB)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/gguf

# 3. Convert it to the server's format (CPU only, about 7 minutes; needs torch, numpy, safetensors)
python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
    --model models/gguf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --out models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
    --ngram-out models/qwen4_35b_a3b_ud_q6_k_xl.ngram

# 3b. Optional, for images and video: add Unsloth's vision tower (0.9 GB, about 3 minutes)
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models/gguf
python3 -m tools.convert.add_mmproj models/qwen4_35b_a3b_ud_q6_k_xl.ninfer models/gguf/mmproj-BF16.gguf \
    models/qwen4_35b_a3b_ud_q6_k_xl_vision.ninfer

# 4. Serve it (for images: the _vision.ninfer file and NINFER_VISION=1)
NINFER_MODEL=models/qwen4_35b_a3b_ud_q6_k_xl.ninfer \
NINFER_NGRAM_VOLUME=models/qwen4_35b_a3b_ud_q6_k_xl.ngram \
deploy/v100-qwen4/serve.sh two-sessions
```

**Check and measure either model:**

```bash
curl -s http://127.0.0.1:8080/health
tools/v100/qwen4_bench.py single results/one-request.jsonl
```

Conversion repacks the GGUF into the server's format without altering any weight: experts are
grouped into one record per expert, and the 20 GB n-gram embedding table is written to a separate
file. You can delete the GGUF files afterwards.

The server exposes the OpenAI and Anthropic HTTP APIs ([docs/serving.md](docs/serving.md)).
[LLM_SETUP.md](LLM_SETUP.md) covers these steps with verification checks and systemd or Kubernetes
deployment; it is written so a coding agent can follow it unattended.

Put the checkpoint folder (`NINFER_CONTEXT_DIR`) on an NVMe drive and run TRIM on that drive every hour
(a systemd timer; [deploy/v100-qwen4/README.md](deploy/v100-qwen4/README.md#deploying-qwen4-35b-a3b-on-a-tesla-v100)
shows it). The server creates and deletes a 64 GiB file at every start, and a drive that is not told
the space is free, a QLC drive above all, gets much slower.

### Other Qwen4-35B-A3B GGUFs

The converter also takes Qwen4-35B-A3B GGUFs that mix GGML types the server has no kernel for, such as nokeepai's
[Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF) builds. Three things differ:

- **Q4_0 MTP drafter.** Q4_0 values fit Q8_0 without change, so the drafter's experts become Q8_0 records exactly and
  its other matrices are rounded once to BF16, like every drafter. `--mtp-gguf` can also replace the file's drafter
  with a separate NextN drafter GGUF, such as nokeepai's `MTP/mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf`.
- **Mixed expert types.** Layers where gate and up experts have different types (such as Q5_K gate with Q8_0 up and
  down in the first ten layers of Q5_K_M) are re-encoded as Q8_0 by default, adding about 0.6% relative RMS error to
  the Q5_K gate rows and about 1.9 GB to the Q5_K_M file. `--mixed-experts dominant` instead re-encodes them to the model's
  most common expert types with llama.cpp's quantizers (`--ggml-base` path to `libggml-base`, optional `--imatrix`);
  `--mixed-experts refuse` stops with an error.
- **Q4_0, Q5_0 or Q5_1 n-gram table.** The server reads it only as Q8_0 or IQ4_NL, so it is written as Q8_0 (exact
  for Q4_0 and Q5_0, nearly exact for Q5_1). `--ple-gguf FILE` reads the table from another GGUF instead, such as
  nokeepai's `engram/Qwen4-35B-A3B-Unbound-engram-Q8_0.gguf_file`.

```bash
python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B-Unbound --device cpu \
    --model models/gguf/Q5_K_M/Qwen4-35B-A3B-Unbound-Q5_K_M-00001-of-00002.gguf \
    --mtp-gguf models/gguf/MTP/mtp-Qwen4-35B-A3B-Unbound-Q8_0.gguf \
    --out models/qwen4_35b_a3b_unbound_q5_k_m.ninfer \
    --ngram-out models/qwen4_35b_a3b_unbound_q5_k_m.ngram
```

On one V100 with `two-sessions` (24-prompt decode set, 256 tokens each), Unbound 1.4 Q5_K_M gets 65.1% MTP draft
acceptance and 187 tok/s mean decode with the file's own Q4_0 drafter, and 65.7% and 189 tok/s with nokeepai's
separate Q8_0 drafter. If the drafter's Q4_0 values are decoded wrongly (for example with the 4-bit halves of
each byte interleaved: Q4_0 keeps a block's first 16 values in the low halves and the last 16 in the high halves), acceptance drops to 0% and decode to 81 tok/s while answers still look right, so
acceptance near zero points at the conversion, not the model.

### Profiles

All profiles use the same binary and work with either model file; they differ only in how the 32 GB are
partitioned. `two-sessions`, `four-sessions` and `eight-sessions` decode their sessions together
(`--mtp-rows-verify`).

| Profile | Sessions x context | Use it for |
|---|---|---|
| `two-sessions` | 2 x 524,288 | the default: long contexts, and a second request does not wait |
| `one-session` | 1 x 524,288 | strictly one request at a time |
| `four-sessions` | 4 x 262,144 | a few agents working in parallel |
| `eight-sessions` | 8 x 65,536 | many short conversations |

## What is new

**0.24.0-v100-qwen4.6: NVFP4 experts on Volta and sessions decoded together**
- Loads NVIDIA's NVFP4 checkpoint (`nvidia/Qwen4-35B-A3B-NVFP4`, exported via llama.cpp) without
  requantising the 256 routed experts per layer, with the base model's MTP drafter (`--mtp-gguf`).
  On Volta, single-token decode uses integer dot-product kernels on the 4-bit values and prompt
  processing decodes to FP16 in registers for the FP16 tensor cores; CPU fallback has scalar and
  AVX2 paths bit-identical to the GPU. The 22.5 GB file leaves more VRAM for long contexts.
- Multi-session decode batches attention, verification (`--mtp-rows-verify`) and the drafter across
  active sessions in one pass, keeping speculative drafting active during concurrent decoding.

NInfer-3090 already ran Qwen4-35B-A3B on a V100 at about 930 to 1,340 tok/s for prompts and 104 to
163 tok/s for decoding on its maintainers' machine (Q8_0 experts, a different host). The work below
is about making it fast on that card; [INNOVATIONS.md](INNOVATIONS.md) lists every change with its
measured effect.

**All experts in VRAM**
- Every routed expert (10,239 of 10,240) stays in VRAM alongside a 524,288-token context. At Q8_0
  only about 80% fit.
- The attention cache starts at 420 MiB and reclaims memory from the experts only as a context
  grows.
- Resident experts are read in place, avoiding staging copies and cold misses on the first prompt.

**Volta tensor cores on every heavy kernel**
- The V100 provides FP16 tensor cores only, with no integer or BF16 tensor instructions.
- Expert layers decode 6-bit weights in registers and multiply on tensor cores, splitting decode
  and multiply across separate warps.
- Attention processes four queries at once from shared key/value blocks, keeping softmax in
  registers.
- Large dense products run through FP16 cuBLAS with overflow-safe scaling at 87 to 91 TFLOPS,
  against about 98 TFLOPS that cuBLAS reaches on this card.
- The hyper-connection mixer, gated delta net, router and convolution also use tensor-core or
  vectorised kernels.

**Larger prompt chunks**
- Prompts run in calls of up to 16,384 tokens at 72 KiB of workspace per token, so a 30K prompt
  takes two calls.
- The 20 GB n-gram table stays in RAM, in memory the experts are not using, and rows for the next
  call are read from disk while the current call runs.
- Conversation checkpoints held in RAM are copied after the first token instead of before.

**Faster decoding**
- Faster single-token Q6_K kernels.
- The server verifies up to 15 copied tokens per step instead of 7, which produces the 571.5-571.6 tok/s
  (Q6) and 623.2-623.7 tok/s (NVFP4) edited-file results.
- Copy drafting stays active on multi-session servers whenever a single request decodes alone;
  previously it turned off whenever more than one session was configured.

**Deterministic and verified**
- Output is repeatable across runs. Previously, one attention kernel assembled a set in thread
  completion order, shifting about 1% of its outputs by a rounding step.
- Speculative decoding is exact: the model verifies every drafted or copied token, and tests check
  output token for token against plain decoding.
- Two fast replacements for rounding and SiLU were verified against the originals over all 2^32
  32-bit inputs.

**Images and video**
- `--vision` now works on these profiles. An image is encoded in expert memory lent for a moment,
  after the experts that would be overwritten are copied to RAM, so the expert cache, prefill and
  decode stay as they were: within 0.4% at every prompt length from 8K to 500K tokens, and the same
  decode text and speed (BENCHMARKS.md, section 12).
- A new image takes 0.14 to 0.2 s to encode, a 1920 x 1080 one 0.6 s; 42 of 42 test questions about
  photos of text, a chart, an invoice, a video and several images at once were answered correctly.

**Serving fixes**
- A full checkpoint store no longer refuses a new conversation's checkpoints turn after turn.
- Separate questions about one document, and a regenerated last message, resume from the shared history.
- Long prompts no longer wait for their checkpoint to reach the disk.
- Background checkpoint writes to NVMe now run while answers decode, pausing only during prompt
  prefill, so long checkpoints finish in 3 to 7 s instead of 19 to 146 s under steady traffic and
  free their GPU pages for the next long request ([BENCHMARKS.md](BENCHMARKS.md), section 13).
- An eight-session server now passes start-up checks and starts cleanly.
- Mid-prompt checkpoints can no longer be left partially written.

## Limits

- No vision tower was tested with the NVFP4 file. Images need the Q6 model file with the vision tower (31.7 GB
  instead of 30.8 GB) and 0.85 GiB more RAM. While images are being encoded, the other session's answer decodes
  about 10% slower for those seconds.
- The 1M-token context (NVFP4) needs a one-session server started by hand with `--max-context 1048576 --kv-capacity 1048576`.
- Greedy output depends on how many sessions are decoded in one pass (rounding in the 4-bit path and concurrent
  batching), so the same prompt can give slightly different text alone and beside other requests; both are valid.
- The checkpoint of a prompt of 250K tokens or more is written to disk between requests. Under continuous load the
  part that is still waiting is written when its space is needed, and that request then waits for it, as every
  long prompt did before.
- Two 500K requests sent at once reach their first token in 171.3 / 165.2 s and decode at 72 / 26 tok/s (98 total)
  on NVFP4, and 196.5 / 196.3 s and 43 / 41 tok/s (84 total) on Q6.
- A long document and a question sent in one message cannot share a checkpoint with the next question about
  the same document unless the client marks the end of the document as a cache breakpoint.
- All measurements come from one host: a 16-core Ryzen 9 5950X, 64 GB of RAM shared with another
  model server, PCIe Gen3 x8 and an NVMe drive.

## Thanks

- [NInfer-3090](https://github.com/ashalliants/ninfer-3090) provides the engine: the V100 port
  this work started from, Qwen4 support, the context cache, copy drafting and the converter. Its
  README is kept as [README.ninfer-3090.md](README.ninfer-3090.md) and its contributors are listed
  in [CONTRIBUTORS.md](CONTRIBUTORS.md).
- [Neroued/ninfer](https://github.com/Neroued/ninfer), the original NInfer repository.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), the V100 fork from which
  [volta-revival-27B](https://github.com/ddominet/volta-revival-27B) (formerly ninfer-v100-fast) originated.
- [Infernix](https://github.com/wallawalla47/infernix), source of the Qwen4 model code: forward
  pass, expert cache, elastic attention cache and drafter rules.
- [Unsloth](https://huggingface.co/unsloth) for the GGUF files.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) for the weight formats and quality
  measurements.
- [jajmangold](https://github.com/jajmangold), whose NInfer-3090 contribution showed that FP16
  cuBLAS serves a V100 much better than emulated integer instructions.

## Licence

Apache-2.0, matching NInfer-3090. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
