# Deploying Qwen4-35B-A3B on a Tesla V100

| File | What it is |
|---|---|
| `serve.sh` | starts `ninfer-serve` with a validated profile; every flag and switch the benchmarks used |
| `ninfer-qwen4.service` | a systemd unit around `serve.sh` (no swap allowance, restart on failure) |
| `kubernetes.example.yaml` | a Deployment, Service and Secret around `serve.sh`, with a guard for nodes that have other GPUs |

```bash
NINFER_MODEL=/srv/ninfer/models/qwen4_35b_a3b_nvfp4.ninfer \
NINFER_NGRAM_VOLUME=/srv/ninfer/models/qwen4_35b_a3b_nvfp4.ngram \
NINFER_CONTEXT_DIR=/srv/ninfer/context \
./serve.sh two-sessions
```

`NINFER_MODEL` and `NINFER_NGRAM_VOLUME` accept either the NVFP4 (`qwen4_35b_a3b_nvfp4.*`) or UD-Q6_K_XL
(`qwen4_35b_a3b_ud_q6_k_xl.*`) model files. `two-sessions`, `four-sessions` and `eight-sessions` pass
`--mtp-rows-verify` to decode sessions together and `--prefill-decode-share 50` so other sessions decode
between a long prompt's prefill steps. `serve.sh` reads the expert format from the model file's manifest
rather than its name (so renamed files and links behave the same) and picks the matching contexts and
`--hc-int8` setting: `--hc-int8` is off for NVFP4 (leaving hyper-connection mixer weights BF16) and on for
Q6. `NINFER_MAX_CONTEXT`, `NINFER_KV_POOL_TOKENS` and `NINFER_HC_INT8=0|1` override those choices. On NVFP4,
setting `NINFER_NVFP4_CPU_VERIFY=1` hands a verification call's missing experts to the CPU for faster decode
when the experts do not all fit in VRAM, at the price of output that varies with the expert cache's state.

| Profile | NVFP4 | UD-Q6_K_XL | N-gram copy drafts |
|---|---|---|---|
| `two-sessions` (default) | 2 x 1,048,576, sharing 1,310,720 | 2 x 524,288 | yes, while a request decodes alone |
| `one-session` | 1 x 1,048,576 | 1 x 524,288 | yes |
| `four-sessions` | 4 x 524,288, sharing 1,310,720 | 4 x 262,144 | no |
| `eight-sessions` | 8 x 131,072 | 8 x 65,536 | no |

On shared NVFP4 profiles (`--kv-pool-tokens`), each session can reach its full context while active sessions
together stay within the shared pool; a request that does not fit beside active ones waits until another
finishes.

`serve.sh` refuses to start when the card is not a 32 GB Tesla V100, when the card is in use, when the server
would listen beyond the loopback address without `NINFER_API_KEY`, or when the process could be swapped out and
no no-swap scope is available. Its header lists every variable.

**Images and video.** Add the vision tower to either the NVFP4 or Q6 model file (LLM_SETUP.md, step 3c), point
`NINFER_MODEL` at the `_vision.ninfer` file and set `NINFER_VISION=1`. All 23 vision checks pass on both files
(BENCHMARKS.md, section 15).

**Disk.** Put `NINFER_CONTEXT_DIR` on an NVMe drive and run TRIM on it every hour. The server creates and
deletes a 64 GiB scratch file at every start, and a drive that is never told the space is free (QLC drives
above all) loses its fast write cache. On systemd:

```bash
sudo mkdir -p /etc/systemd/system/fstrim.timer.d
printf '[Timer]\nOnCalendar=\nOnCalendar=hourly\nRandomizedDelaySec=5min\nPersistent=true\n' |
  sudo tee /etc/systemd/system/fstrim.timer.d/hourly.conf
sudo systemctl daemon-reload && sudo systemctl enable --now fstrim.timer
```

How to get the model files, how to check a deployment and what numbers to expect:
[LLM_SETUP.md](../../LLM_SETUP.md) and [BENCHMARKS.md](../../BENCHMARKS.md).
