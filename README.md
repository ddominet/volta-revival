# volta-revival-35B

This inference server runs Qwen4-35B-A3B on one Tesla V100 32 GB, a 2017 card, over an OpenAI-compatible HTTP API. The model has 35 B parameters across 256 experts a layer, with about 3 B active a token. Both NVIDIA's NVFP4 checkpoint (4-bit weights, 16-bit activations) and Unsloth's UD-Q6_K_XL GGUF run without requantising, and both read images and video when the vision tower is added.

| Measure | NVIDIA NVFP4 | Unsloth UD-Q6_K_XL |
|---|---|---|
| Decode mean, 24 varied prompts (range) | 203.5 tok/s (139.7-296.1) | 201.9 tok/s (146.7-283.4) |
| Edited file rewrite | 618 tok/s | 572 tok/s |
| Peak prompt processing | 7,233 tok/s | 7,012 tok/s |
| Cold 30,000-token prompt, first token | 4.35 s | 4.39 s |
| Context per session | 1,048,576 tokens | 524,288 tokens |
| Cold 1,000,000-token prompt, first token | 207 s | — |
| Decode at 937K tokens of context | 124 tok/s | — |
| Eight short sessions at once, total decode | 412-440 tok/s | 396-404 tok/s |

NVIDIA's NVFP4 checkpoint is the default choice. It matches or beats UD-Q6_K_XL in every measurement except prompts under about 10K tokens. It is faster with long contexts or several sessions, and holds twice the context.

Version `0.24.0-v100-qwen4.7`. [Benchmarks](BENCHMARKS.md) ·
[Setup guide](LLM_SETUP.md) · [What made it fast](INNOVATIONS.md) ·
[Engineering notes](docs/maintainer/volta-port.md) ·
[Release notes](docs/release-notes/RELEASE_NOTES_0.24.0-v100-qwen4.7.md)

## Benchmarks

All figures were measured on 2026-12-18 on one Tesla V100-PCIe-32GB over the HTTP API using `deploy/v100-qwen4/serve.sh` with the NVMe checkpoint tier on. The card runs with ECC off and a 1,053 MHz memory clock (stock 877 MHz). Full tables and raw data are in [BENCHMARKS.md](BENCHMARKS.md) (section 15).

### How fast is a prompt

One request at a time on the `two-sessions` profile, cold prompts with no cached prefix. Every reply was correct.

| Prompt (tokens: NVFP4 / Q6) | NVFP4 first token | NVFP4 tok/s | Q6 first token | Q6 tok/s |
|---|---|---|---|---|
| 2K (1,960 / 1,959) | 0.45 s | 4,373 | 0.43 s | 4,587 |
| 8K (7,604 / 7,605) | 1.25 s | 6,069 | 1.18 s | 6,438 |
| 30K (29,501 / 29,502) | 4.35 s | 6,782 | 4.39 s | 6,723 |
| 60K (57,411 / 57,411) | 7.94 s | 7,233 | 8.19 s | 7,012 |
| 121K (115,270 / 115,268) | 16.39 s | 7,034 | 17.46 s | 6,601 |
| 260K (243,677 / 243,677) | 36.78 s | 6,625 | 39.30 s | 6,201 |
| 500K (469,666 / 469,669) | 79.03 s | 5,943 | 85.99 s | 5,462 |

A warm turn of 3,686 new tokens on a cached ~30K conversation reaches its first token in 0.80 s on NVFP4 and 0.88 s on Q6.

### How fast is decoding

One request at a time on `two-sessions`.

| Workload | NVFP4 tok/s | Q6 tok/s |
|---|---|---|
| 24 varied prompts, greedy, 256 tokens (mean, range) | 203.5 (139.7-296.1) | 201.9 (146.7-283.4) |
| Edited 98-line file, greedy, exact | 618.4 | 570.7-571.8 |
| Python package, temperature 0.6 | 210.0 | 204.7-205.0 |
| Math with thinking, greedy | 228.3-228.5 | 191.8-192.3 |
| Story, temperature 0.6 | 134.2 | 130.7-130.8 |

Decode speed depends mainly on how many tokens the built-in drafter predicts correctly. Copied text is fastest because the server verifies up to 15 tokens per step.

### What happens with long contexts

Decode speed (tok/s) as the next turn after a cached document on `two-sessions`.

| Context (NVFP4 / Q6) | NVFP4 24 prompts (range) | NVFP4 edit | Q6 24 prompts (range) | Q6 edit |
|---|---|---|---|---|
| 1,934 / 1,931 | 205 (148-315) | 610 | 201 (142-272) | 554 |
| 7,571 / 7,571 | 201 (140-311) | 607 | 195 (131-273) | 559 |
| 29,470 / 29,473 | 194 (139-283) | 595 | 186 (135-243) | 541 |
| 57,380 / 57,382 | 188 (128-287) | 590 | 192 (130-301) | 543 |
| 115,237 / 115,234 | 179 (136-258) | 575 | 175 (125-267) | 518 |
| 243,645 / 243,647 | 168 (142-232) | 543 | 141 (108-195) | 397 |
| 469,638 / 469,636 | 156 (133-207) | 515 | 113 (84-155) | 261 |

NVFP4 experts use 16.87 GiB of VRAM against 24.61 GiB for Q6, leaving about 9.6 GB free for the attention cache before borrowing expert slots.

### What a million tokens of context costs

NVFP4 supports 1,048,576 tokens per session; Q6 caps at 524,288 tokens. The INT8 attention cache costs 11.75 KiB a token, or 12 GiB for 1,048,576 tokens.

| Case (NVFP4) | Profile | Result |
|---|---|---|
| Cold 1,000,000-token prompt | `one-session` | 207.2 s first token (4,520 tok/s), 84 tok/s decode, 31,862 MiB VRAM |
| Decode at 703,247 tokens | `one-session` | 133 tok/s mean (111-183) on 24 prompts, 490 tok/s edit |
| Decode at 936,771 tokens | `one-session` | 124 tok/s mean (97-165) on 24 prompts, 386 tok/s edit |
| 1,000,000 + 200,000 tokens (30 s apart) | `two-sessions` | 256.3 s / 86.8 s first token, 74 / 14 tok/s decode |

### What happens with several sessions

Total decode tok/s across all sessions when each session sends a different prompt at once. Eight-session results show two separate server starts (first / second). A dash means the prompt is longer than that profile's context for the file.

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

While one session reads a 500,000-token prompt, a short request in another session gets its first token in 2.5 to 3.0 s. It decodes at 46.1 to 49.0 tok/s with NVFP4 and 21.6 to 23.4 tok/s with Q6. Full per-session tables and vision timings are in [BENCHMARKS.md](BENCHMARKS.md) (section 15).

### Which profile to choose

All profiles use the same binary and work with either file. `deploy/v100-qwen4/serve.sh` reads the model file and picks the matching contexts.

| Profile | NVFP4 | UD-Q6_K_XL | Use it for |
|---|---|---|---|
| `two-sessions` (default) | 2 x 1,048,576, sharing 1,310,720 | 2 x 524,288 | long contexts, and a second request does not wait |
| `one-session` | 1 x 1,048,576 | 1 x 524,288 | strictly one request at a time |
| `four-sessions` | 4 x 524,288, sharing 1,310,720 | 4 x 262,144 | a few agents working in parallel |
| `eight-sessions` | 8 x 131,072 | 8 x 65,536 | many short conversations |

"Sharing" means each session can reach its full context while the sessions together stay within the shared pool. A request that does not fit beside the others waits until one of them finishes.

The four- and eight-session profiles run without n-gram copy drafts, so rewriting existing text is slower there: 369 tok/s against 618 on NVFP4.

### Model file

For Q6, the experts must be 6-bit for all of them to fit on the card. Two ways to produce them were compared in llama.cpp against the Q8_0 model on wikitext-2 (40 chunks of 1,024 tokens):

| Model file | Mean KL divergence | Same top token | Perplexity | Decode, 24 prompts |
|---|---|---|---|---|
| Unsloth UD-Q6_K_XL, converted directly | 0.0210 | 94.15% | 6.405 | 201 tok/s |
| Q8_0 with its experts re-encoded to Q6_K | 0.0203 | 94.12% | 6.425 | 198 tok/s |
| Unsloth UD-Q4_K_M, for scale | 0.0350 | 92.31% | 6.433 | not served |

Mean KL divergences differ by 4% (about 1.5 standard errors), while perplexities lean the other way; in practice both Q6 files are equal. Unsloth's file is quantised once from the original weights.

## Getting started

Requirements: one Tesla V100 32 GB, CUDA 12.8 or 12.9 (CUDA 13 does not compile for this card), 64 GB of RAM, Linux, and Python 3.11+. You also need about 130 GB free on an NVMe drive, plus 64 GB for the disk checkpoint tier. The server itself takes about 27 GiB of RAM with `two-sessions`. Conversion runs on the CPU and needs `torch`, `numpy` and `safetensors`.

```bash
git clone https://github.com/ddominet/volta-revival-35B.git && cd volta-revival-35B
scripts/v100_build.sh ninfer-serve # about an hour the first time on 16 cores
```

**Option A: NVIDIA NVFP4 (default, 22.5 GB)**

```bash
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvidia-Qwen4-35B-A3B-NVFP4

git clone https://github.com/ggml-org/llama.cpp && git -C llama.cpp checkout 08c00f2
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python3 llama.cpp/convert_hf_to_gguf.py models/nvidia-Qwen4-35B-A3B-NVFP4 --outtype bf16 \
    --outfile models/gguf/qwen4-35b-a3b-nvfp4.gguf

hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir models/gguf

python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B-NVFP4 --device cpu --dense-format q8_0 \
    --model models/gguf/qwen4-35b-a3b-nvfp4.gguf \
    --mtp-gguf models/gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
    --out models/qwen4_35b_a3b_nvfp4.ninfer --ngram-out models/qwen4_35b_a3b_nvfp4.ngram

NINFER_MODEL=models/qwen4_35b_a3b_nvfp4.ninfer NINFER_NGRAM_VOLUME=models/qwen4_35b_a3b_nvfp4.ngram \
deploy/v100-qwen4/serve.sh two-sessions
```

The exported GGUF is 66.5 GB, the `.ninfer` file is 22.5 GB, and the n-gram table is 21.8 GB. You can delete the GGUF files after conversion.

**Option B: Unsloth UD-Q6_K_XL (30.8 GB)**

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/gguf

python3 -m tools.convert --recipe qwen4_exp_gguf --name Qwen4-35B-A3B --device cpu \
    --model models/gguf/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf \
    --out models/qwen4_35b_a3b_ud_q6_k_xl.ninfer --ngram-out models/qwen4_35b_a3b_ud_q6_k_xl.ngram

NINFER_MODEL=models/qwen4_35b_a3b_ud_q6_k_xl.ninfer NINFER_NGRAM_VOLUME=models/qwen4_35b_a3b_ud_q6_k_xl.ngram \
deploy/v100-qwen4/serve.sh two-sessions
```

**Optional vision tower (either model):** download `mmproj-BF16.gguf` from `unsloth/Qwen4-35B-A3B-GGUF`, run `python3 -m tools.convert.add_mmproj MODEL.ninfer models/gguf/mmproj-BF16.gguf MODEL_vision.ninfer`, and serve with `NINFER_VISION=1`.

**Check and measure:** `curl -s http://127.0.0.1:8080/health` and `tools/v100/qwen4_bench.py single results/one-request.jsonl`.

The server exposes the OpenAI and Anthropic HTTP APIs; see [docs/serving.md](docs/serving.md). [LLM_SETUP.md](LLM_SETUP.md) covers setup checks and systemd or Kubernetes deployment. Put `NINFER_CONTEXT_DIR` on an NVMe drive and run TRIM hourly, as shown in [deploy/v100-qwen4/README.md](deploy/v100-qwen4/README.md#deploying-qwen4-35b-a3b-on-a-tesla-v100), because the server creates and deletes a 64 GiB file at every start.

Other Qwen4-35B-A3B GGUFs with mixed expert types or Q4_0 drafters, such as [Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF), also convert with `tools.convert`; [LLM_SETUP.md](LLM_SETUP.md#option-c-other-qwen4-35b-a3b-ggufs) has the options.

## What is new

Changes in `0.24.0-v100-qwen4.7`:

- **NVFP4 with 16-bit activations (W4A16).** NVFP4 experts and dense Q8_0 layers compute with 16-bit activations at every width. Dense-layer relative L2 error is 1.53e-3 to 1.68e-3 against an exact BF16 reference.
- **Small-call NVFP4 tensor-core kernels.** Decode calls of at most 16 token columns use kernels tuned for that width, reaching 203.5 tok/s mean decode on the 24-prompt set.
- **Model-aware profiles.** `deploy/v100-qwen4/serve.sh` reads the model file and sets NVFP4 contexts up to 1,048,576 tokens a session.
- **Shared attention cache (`--kv-pool-tokens`).** Multi-session NVFP4 profiles share a 1,310,720-token pool, allowing a million-token prompt beside a 200,000-token prompt. Requests that do not fit wait until another session finishes.
- **Decoding beside a long prompt (`--prefill-decode-share 50`).** Multi-session profiles interleave decode steps between long prefill steps. A short request beside a 500,000-token prompt decodes at 46.1 to 49.0 tok/s on NVFP4, with first token in 2.5 to 3.0 s.
- **Images, video and repeatable output on NVFP4.** Adding Unsloth's vision tower passes all 23 vision checks on both files. Missing NVFP4 experts stay on the GPU during verification, so greedy output matches on 12 of 12 prompts regardless of cache size.
- **Benchmark tool updates.** `tools/v100/qwen4_bench.py` adds `750k` and `1m` context lengths and the `beside` mode.

See the [release notes](docs/release-notes/RELEASE_NOTES_0.24.0-v100-qwen4.7.md) for the upgrade note and change list, [INNOVATIONS.md](INNOVATIONS.md) for each technique's effect, and [docs/maintainer/volta-port.md](docs/maintainer/volta-port.md) for engineering details.

## Limits

- Images and video require the `_vision.ninfer` file (23.4 GB for NVFP4, 31.7 GB for Q6) and 0.85 GiB more RAM.
- One-token decode uses FP32 fused multiply-adds and multi-token calls use FP16 tensor cores, so greedy output can differ slightly alone and beside other requests. Setting `NINFER_NVFP4_CPU_VERIFY=1` routes missing experts to the CPU and makes output depend on the cache state.
- Checkpoints of 250K tokens or more write to disk between requests. Under continuous load, a request waits if its space is needed first.
- Two 500,000-token requests at once reach their first token in 160.6 / 170.1 s on NVFP4 (158 tok/s total). On Q6 they take 193.0 / 193.2 s (86 tok/s total).
- A document and question in one message share a checkpoint with later questions only if the client marks a cache breakpoint after the document.
- All measurements come from one host: a 16-core Ryzen 9 5950X, 62.7 GiB of RAM, PCIe Gen3 x8 and an NVMe drive.

## Thanks

This repository is the Qwen4 line of [volta-revival-27B](https://github.com/ddominet/volta-revival-27B) (formerly ninfer-v100-fast), which forked [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100). This engine extends the V100 port and Qwen4 support from [NInfer-3090](https://github.com/ashalliants/ninfer-3090); both trace back to [Neroued/ninfer](https://github.com/Neroued/ninfer).

- [NInfer-3090](https://github.com/ashalliants/ninfer-3090): engine, V100 port, Qwen4 support, context cache, copy drafting and converter ([README.ninfer-3090.md](README.ninfer-3090.md), [CONTRIBUTORS.md](CONTRIBUTORS.md)).
- [Neroued/ninfer](https://github.com/Neroued/ninfer): original NInfer repository.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100): V100 fork behind [volta-revival-27B](https://github.com/ddominet/volta-revival-27B).
- [Infernix](https://github.com/wallawalla47/infernix): Qwen4 forward pass, expert cache, elastic attention cache and drafter rules.
- [Unsloth](https://huggingface.co/unsloth): GGUF files.
- [llama.cpp](https://github.com/ggml-org/llama.cpp): weight formats and quality measurements.
- [jajmangold](https://github.com/jajmangold): showed that FP16 cuBLAS beats emulated integer instructions on V100.

## Licence

Apache-2.0, matching NInfer-3090. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
