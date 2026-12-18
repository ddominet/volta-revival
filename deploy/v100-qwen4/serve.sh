#!/usr/bin/env bash
# serve.sh [PROFILE]: start ninfer-serve for Qwen4-35B-A3B (NVFP4 or UD-Q6_K_XL) on one Tesla V100 32 GB with a
# validated profile. Every flag and switch below is the set the published benchmarks were measured with
# (BENCHMARKS.md); change them only to measure something else.
#
#   PROFILE         UD-Q6_K_XL                 NVFP4                                     n-gram copy drafts
#   two-sessions    2 x 524,288 tokens         2 x 1,048,576, 1,310,720 between them     yes, while a request decodes alone
#   one-session     1 x 524,288                1 x 1,048,576                             yes
#   four-sessions   4 x 262,144                4 x 524,288, 1,310,720 between them       no (not validated with them)
#   eight-sessions  8 x  65,536                8 x 131,072                               no (not validated with them)
#
# The context is what one session may hold. The NVFP4 experts take 16.9 GiB of the card where UD-Q6_K_XL's take
# 24.6, so an NVFP4 server has about 9.8 GB for the attention cache before it borrows from the expert cache, and
# its profiles allow longer contexts. "Between them" is the attention cache the sessions share
# (--kv-pool-tokens): each session can reach its full context while the sessions together stay within the pool,
# and a request that does not fit beside the others waits for one of them to finish.
#
# Required:
#   NINFER_MODEL          the converted model (qwen4_35b_a3b_nvfp4.ninfer or qwen4_35b_a3b_ud_q6_k_xl.ninfer,
#                         see LLM_SETUP.md)
#   NINFER_NGRAM_VOLUME   its n-gram table (.ngram)
# Optional:
#   NINFER_SERVER         the sm_70 binary (default: build-v100/apps/ninfer-serve in this checkout)
#   NINFER_GPU            nvidia-smi index or UUID of the V100 (default: the only V100, else refuse)
#   NINFER_HOST           listen address (default 127.0.0.1); NINFER_PORT (default 8080)
#   NINFER_API_KEY        bearer key; required when NINFER_HOST is not a loopback address
#   NINFER_ALLOWED_HOST   an extra host name clients may use in the Host header (a DNS or Service name)
#   NINFER_CONTEXT_DIR    a folder on an NVMe drive for the context cache's disk tier (64 GiB);
#                         without it conversation checkpoints stay in RAM only (4 GiB)
#   NINFER_CPU_WORKERS    CPU threads that compute experts missing from VRAM (default 16, as measured)
#   NINFER_VISION=1       accept images and video; NINFER_MODEL must be the file with the vision tower
#                         (the _vision.ninfer file, see LLM_SETUP.md). Measured with two-sessions
#   NINFER_MAX_CONTEXT    tokens one session may hold, instead of the profile's
#   NINFER_KV_POOL_TOKENS the attention cache the sessions share, in tokens, instead of the profile's (0: every
#                         session's full context at once)
#   NINFER_HC_INT8=0|1    int8 copies of the hyper-connection mixers (--hc-int8); default: off for a model file
#                         with NVFP4 experts, on otherwise (read from the file's manifest, not its name)
#   NINFER_ALLOW_SWAP=1   start even though the process could be swapped (see the note below)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
profile="${1:-two-sessions}"
case "$profile" in
  one-session|two-sessions|four-sessions|eight-sessions) ;;
  *) echo "unknown profile '$profile': one-session, two-sessions, four-sessions or eight-sessions" >&2; exit 2 ;;
esac

server="${NINFER_SERVER:-$repo/build-v100/apps/ninfer-serve}"
model="${NINFER_MODEL:?set NINFER_MODEL to the converted model file}"
ngram="${NINFER_NGRAM_VOLUME:?set NINFER_NGRAM_VOLUME to the n-gram table of the model}"
host="${NINFER_HOST:-127.0.0.1}"
port="${NINFER_PORT:-8080}"
for f in "$server" "$model" "$ngram"; do
  [ -e "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

# Which model file this is comes from its manifest (the expert banks' format, in the first megabytes of the file),
# so a renamed file or a link is served the same way.
if [ "$(head -c 16777216 "$model" | grep -a -c 'ggml_rec_nvfp4' || true)" -gt 0 ]; then nvfp4=1; else nvfp4=0; fi
pool=0
if [ "$nvfp4" = 1 ]; then
  case "$profile" in
    one-session)    lanes=1 context=1048576 copies=1 ;;
    two-sessions)   lanes=2 context=1048576 copies=1 pool=1310720 ;;
    four-sessions)  lanes=4 context=524288  copies=0 pool=1310720 ;;
    eight-sessions) lanes=8 context=131072  copies=0 ;;
  esac
else
  case "$profile" in
    one-session)    lanes=1 context=524288 copies=1 ;;
    two-sessions)   lanes=2 context=524288 copies=1 ;;
    four-sessions)  lanes=4 context=262144 copies=0 ;;
    eight-sessions) lanes=8 context=65536  copies=0 ;;
  esac
fi
context="${NINFER_MAX_CONTEXT:-$context}"
pool="${NINFER_KV_POOL_TOKENS:-$pool}"

# The card: a Tesla V100 with 32 GB and nothing on it. The server takes the whole card.
gpu="${NINFER_GPU:-}"
if [ -z "$gpu" ]; then
  mapfile -t v100s < <(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/V100/ {print $1}')
  [ "${#v100s[@]}" -eq 1 ] || { echo "found ${#v100s[@]} Tesla V100 cards: set NINFER_GPU to the one to use" >&2; exit 1; }
  gpu="${v100s[0]}"
fi
IFS=, read -r name total used < <(nvidia-smi -i "$gpu" --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits)
total="${total// /}"; used="${used// /}"
case "$name" in *V100*) ;; *) echo "GPU $gpu is '$name', not a Tesla V100" >&2; exit 1 ;; esac
[ "$total" -ge 32000 ] || { echo "GPU $gpu has $total MiB: the profiles need the 32 GB card" >&2; exit 1; }
[ "$used" -le 600 ] || { echo "GPU $gpu already has $used MiB in use: stop what runs on it first" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)"

case "$host" in
  127.*|localhost|::1) ;;
  *) [ -n "${NINFER_API_KEY:-}" ] || { echo "NINFER_HOST=$host is reachable from other machines: set NINFER_API_KEY" >&2; exit 1; } ;;
esac

# The sm_70 routes the measurements used. Each is a switch of this build; none changes results beyond rounding.
export NINFER_PARTIAL_ELASTIC_KV=1               # the KV pool grows out of expert frames as a context fills
export NINFER_PARTIAL_WIDE_LEND=1                # wide prompt calls borrow expert frames for their workspace
export NINFER_WIDE_CHUNK=16384                   # a prompt is processed in calls of up to 16,384 tokens
export NINFER_SM70_QSA_INDEX_HMMA=1              # attention index scoring on the tensor cores
export NINFER_QSA_SKIP_DENSE_HIST=1
export NINFER_SM70_MOE_EXPERT_HMMA=1             # expert MoE prefill on the tensor cores
export NINFER_SM70_MOE_EXPERT_Q8_WIDE=1
export NINFER_SM70_MOE_EXPERT_HMMA_CPU_PREFILL=1
export NINFER_SM70_PROJECTION_HMMA=1             # router projection on the tensor cores
export NINFER_SM70_GDN_CHUNKED=1                 # chunked gated-delta-net recurrence
export NINFER_SM70_TENSOR_CORES=1                # dense linears and hyper-connections on the tensor cores

args=(
  "$model"
  --host "$host" --port "$port"
  --model-id qwen4-35b-a3b
  --config "$repo/scripts/profiles/qwen4-35b-a3b-tuned.json"
  --max-concurrency "$lanes"
  --max-context "$context" --kv-capacity "$context"
  --spec mtp --draft-tokens 7
  --mtp-joint-acceptance --gdn-async-commit --mtp-staged-drafts
  --cpu-verify-misses
  --ngram-ram-mib auto --ngram-volume "$ngram"
  --partial-ram-residency --no-expert-state
  --host-context-mib 4096
  --allow-unlocked-host-memory
  --ram-headroom-mib 1024
  --hot-embedding-rows 8192
  --cpu-verify-workers "${NINFER_CPU_WORKERS:-16}"
  --moe-fused-route
  --prefill-chunk 1024
)
# NVFP4 runs W4A16 throughout (the engine keeps every activation at 16 bits for an NVFP4 file), so its
# hyper-connection mixers keep the checkpoint's BF16 weights; UD-Q6_K_XL reads int8 copies of them.
# NINFER_HC_INT8 overrides.
hc_int8="${NINFER_HC_INT8:-}"
if [ -z "$hc_int8" ]; then
  if [ "$nvfp4" = 1 ]; then hc_int8=0; else hc_int8=1; fi
fi
[ "$pool" != 0 ] && args+=(--kv-pool-tokens "$pool")
[ "$hc_int8" = 1 ] && args+=(--hc-int8)
[ "$copies" = 1 ] && args+=(--ngram-draft-tokens 15)
# Several sessions decode in one pass and verify their drafts together (batched attention and drafter). While one
# session reads a long prompt, the others decode between its steps for half as long as each step took: a short
# request beside a 500,000-token prompt decodes at 46 to 49 tokens a second with NVFP4 and 22 to 23 with
# UD-Q6_K_XL (3 without this), and the long prompt takes 7 and 14 percent longer while that lasts.
[ "$lanes" -gt 1 ] && args+=(--mtp-rows-verify --prefill-decode-share 50)
[ -n "${NINFER_API_KEY:-}" ] && args+=(--api-key "$NINFER_API_KEY")
[ -n "${NINFER_ALLOWED_HOST:-}" ] && args+=(--allowed-host "$NINFER_ALLOWED_HOST")
# Images: encoded in expert frames lent for the moment (NINFER_PARTIAL_WIDE_LEND above). The smaller media
# budgets keep the 4 GiB RAM checkpoint cache whole; 512 MiB holds about forty 1024 x 1024 images in flight.
[ "${NINFER_VISION:-0}" = 1 ] && args+=(--vision --media-cache-mib 256 --media-live-mib 512)
if [ -n "${NINFER_CONTEXT_DIR:-}" ]; then
  mkdir -p "$NINFER_CONTEXT_DIR"
  args+=(--context-nvme-mib 65536 --context-nvme-dir "$NINFER_CONTEXT_DIR")
fi

# Swap. The n-gram table is held in ordinary (pageable) RAM. On a host that swaps, the kernel can move
# several GiB of it out, and the first prompts after a start then take seconds longer. A process whose
# cgroup has no swap allowance is not affected: a Kubernetes pod, or the systemd unit beside this script
# (MemorySwapMax=0). Started by hand on a host with swap, the server runs inside a no-swap scope.
wrap=()
cgroup="$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2>/dev/null || true)"
swap_max="$(cat "/sys/fs/cgroup${cgroup%/}/memory.swap.max" 2>/dev/null || echo unknown)"
if [ -n "$(swapon --noheadings 2>/dev/null)" ] && [ "$swap_max" != 0 ] && [ "${NINFER_ALLOW_SWAP:-0}" != 1 ]; then
  if systemd-run --user --scope --quiet -p MemorySwapMax=0 true 2>/dev/null; then
    wrap=(systemd-run --user --scope --quiet -p MemorySwapMax=0)
  else
    echo "this host has swap and this process may be swapped: run under the systemd unit, turn swap off," >&2
    echo "or set NINFER_ALLOW_SWAP=1 to start anyway (slower first prompts)." >&2
    exit 1
  fi
fi

echo "profile $profile: $lanes x $context tokens on GPU $CUDA_VISIBLE_DEVICES, http://$host:$port" >&2
exec ${wrap[@]+"${wrap[@]}"} "$server" "${args[@]}"
