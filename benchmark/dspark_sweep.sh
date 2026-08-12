#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# DSpark tuning sweep for DeepSeek-V4-Flash-0731 on 1x RTX PRO 6000 (96GB) +
# 96GB RAM. Answers two coupled questions:
#
#   1. OFFLOAD: what is the lowest --n-cpu-moe (fewest expert layers in RAM,
#      so fastest decode) that still fits in VRAM?
#   2. DSPARK: does the drafter actually pay for the ~10.2GB of VRAM it takes,
#      given that VRAM would otherwise hold ~3 more expert layers?
#
# Those two fight each other, which is why they must be swept together rather
# than tuned one at a time. unsloth's drafter README says DSpark "pays off when
# the target model is resident on GPU. If you are offloading most of the target
# to CPU, the drafter competes for the same VRAM and can end up slower than no
# speculative decoding." This sweep measures whether that applies to this box.
#
# Why docker run and not the compose files: compose cannot conditionally omit
# arguments, and the baseline arm needs -md/--spec-type ABSENT entirely (not
# just disabled). The compose files stay the production entry points; this
# script builds equivalent arg lists so baseline and DSpark are byte-comparable.
#
# Usage:
#   ./benchmark/dspark_sweep.sh              # full sweep
#   ./benchmark/dspark_sweep.sh iq4_dspark_n20   # one config by name
#   DRY_RUN=1 ./benchmark/dspark_sweep.sh    # print plans, start nothing
#
# Each arm: cold-load the model (~127GB off disk, several minutes), wait for
# /health, record VRAM + RAM, run speed_bench_v2.py, tear down. Budget roughly
# 15-25 min per arm.
#
# Results land in benchmark/results_speed_v2.csv (tg_tps_med, accept_pct, ...)
# and benchmark/results_dspark_mem.csv (VRAM/RAM per arm). Cross-tabulate with:
#   uv run benchmark/speed_bench_v2_summary.py
# -----------------------------------------------------------------------------
set -euo pipefail

# GPU cooldown between arms so a hot/throttled card does not skew later
# results, and so the previous container's VRAM is actually released first.
# shellcheck source=benchmark/gpu_settle.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_settle.sh"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda-b10290}"
PORT="${PORT:-8000}"
CONTAINER="dspark_sweep"
HF_HUB="${HOME}/.cache/huggingface"
SNAP="${SNAP:-$HF_HUB/hub/models--unsloth--DeepSeek-V4-Flash-0731-GGUF/snapshots/fbbb5b93fb787c21338159b0af3318bb3f4d9768}"
DRAFTER="$SNAP/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf"
MEM_CSV="$REPO_DIR/benchmark/results_dspark_mem.csv"

# Bench shape. Short prompts keep the arms decode-dominated, which is what
# offload and DSpark actually move; prefill is measured too but is not the
# thing being tuned here.
LENGTHS="${LENGTHS:-1024,8192}"
N_PREDICT="${N_PREDICT:-256}"
NUM_PROMPTS="${NUM_PROMPTS:-4}"

# Health wait: a cold --no-mmap load of ~127GB off NVMe takes minutes.
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-2700}"

# name|n_cpu_moe|spec_type|spec_n|ctx|extra_args
#
# spec_type is passed straight to --spec-type and accepts a COMMA-SEPARATED
# list, so drafter-based and ngram speculation can run together. Values this
# build supports: none, draft-dspark, ngram-map-k, ngram-map-k4v, ngram-mod,
# ngram-simple, ngram-cache. "none" omits -md/--spec-type entirely.
#
# The key asymmetry: draft-dspark costs 10.2GB of VRAM (~3.5 expert layers
# pushed back to RAM), while every ngram variant is model-free and costs
# essentially nothing. On a box where decode is bound by DDR5 streaming of
# offloaded experts, that difference can outweigh raw acceptance rate.
#
# Rounds 1-2 (already in the CSVs) swept offload with dspark on/off and showed
# DSpark is worth only ~3-7% at matched VRAM, while offload alone (n22->n14) is
# worth +27%. Round 3 below therefore asks the questions that remain:
#   - how much CONTEXT fits (compose defaults to 256K; everything so far ran 32K)
#   - how many draft heads are optimal (2-5, not the assumed 3)
#   - does free ngram speculation beat the 10.2GB drafter here
#   - does quantized KV work on the DSA path, and what does it cost
CONFIGS=(
  # --- context ceiling. KV is MLA and small (~1.8GB @256K) and the fused
  # indexer makes the compute buffer ubatch-bound, so this should scale far
  # further than the old un-fused wall. n19 leaves ~10GB headroom at 32K.
  "ctx_256k|19|draft-dspark|3|262144|"
  "ctx_512k|19|draft-dspark|3|524288|"
  "ctx_1m|19|draft-dspark|3|1048576|"

  # --- draft heads. n=3 is unsloth's default and measured 32.73 t/s at n19.
  # Acceptance is 71-79%, so the optimum may well be lower (less waste per
  # rejection) or slightly higher (more tokens per accepted step).
  "heads_n2|19|draft-dspark|2|32768|"
  "heads_n4|19|draft-dspark|4|32768|"
  "heads_n5|19|draft-dspark|5|32768|"

  # --- ngram: no drafter, so the offload can go to the baseline floor (n14,
  # 90.5GB) instead of n18. If ngram acceptance holds up on code, this is
  # strictly better than DSpark on this hardware.
  "ngram_n14|14|ngram-map-k|3|32768|"
  "ngram_mod_n14|14|ngram-mod|3|32768|"
  # both together: drafter for general text, ngram for the repetitive
  # copy-heavy spans that dominate coding output
  "dspark_ngram_n18|18|draft-dspark,ngram-map-k|3|32768|"

  # --- quantized KV. The old compose file warned this produced garbage on the
  # DSA path (on the LID fork). Mainline may differ - the coherence probe in
  # run_arm is what actually decides, not the throughput number.
  "kvq8_n19|19|draft-dspark|3|32768|--cache-type-k q8_0 --cache-type-v q8_0"

  # --- Q4_K_XL draft-token count, on the Phase 2/3 winner (-cmoed, n19).
  # Run with:
  #   QUANT=UD-Q4_K_XL SHARD=DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
  #     CTX=262144 ./benchmark/dspark_sweep.sh q4k_heads2
  # heads=2 won on IQ4_XS, but per-position acceptance on Q4_K_XL (90.7% at
  # position 0, 80.1% at position 1) decays gently enough that a third position
  # may still pay. Do not assume the IQ4_XS result transfers across quants.
  "q4k_heads2|19|draft-dspark|2|262144|-cmoed"
  "q4k_heads3|19|draft-dspark|3|262144|-cmoed"
  "q4k_heads4|19|draft-dspark|4|262144|-cmoed"
)

CTX="${CTX:-32768}"      # sweep is about decode/offload, not long context
UBATCH="${UBATCH:-2048}"
THREADS="${THREADS:-10}"

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

if [[ ! -f "$DRAFTER" ]]; then
  echo "Drafter not found: $DRAFTER"
  echo "It is queued in scripts/download_models.sh - check with: dmod watch"
  exit 1
fi

if [[ ! -f "$MEM_CSV" ]]; then
  echo "timestamp,tag,n_cpu_moe,dspark,vram_used_mib,vram_total_mib,ram_used_gib,ram_total_gib,load_s" > "$MEM_CSV"
fi

run_arm() {
  local name="$1" ncpumoe="$2" spectype="$3" specn="$4" arm_ctx="$5" extra="$6"
  # Overridable so the same sweep can target either quant, e.g.
  #   QUANT=UD-Q4_K_XL SHARD=DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf
  local quant="${QUANT:-UD-IQ4_XS}"
  local shard="${SHARD:-DeepSeek-V4-Flash-0731-UD-IQ4_XS-00001-of-00004.gguf}"
  local model="$SNAP/$quant/$shard"
  local snapname; snapname="$(basename "$SNAP")"
  local base="/hf/hub/models--unsloth--DeepSeek-V4-Flash-0731-GGUF/snapshots/$snapname"

  arm_ctx="${arm_ctx:-$CTX}"
  specn="${specn:-3}"

  if [[ ! -f "$model" ]]; then
    echo "SKIP $name - model missing: $model"
    return 0
  fi

  local args=(
    -m "$base/$quant/$shard"
    --alias deepseek-v4-flash
    --host 0.0.0.0 --port 8000
    -ngl 999 --n-cpu-moe "$ncpumoe"
    --fit off --no-mmap --threads "$THREADS"
    -c "$arm_ctx" --ubatch-size "$UBATCH" --batch-size "$UBATCH" -fa on
    --parallel 1 --metrics --jinja
    --temp 1.0 --top-p 1.0 --min-p 0.01
  )
  # A drafter file is only needed for model-based speculation; every ngram
  # variant is model-free and must NOT be given -md/-ngld.
  if [[ "$spectype" != none ]]; then
    args+=(--spec-type "$spectype" --spec-draft-n-max "$specn")
    if [[ "$spectype" == *draft-dspark* ]]; then
      args+=(-md "$base/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf" -ngld 99)
    fi
  fi
  # shellcheck disable=SC2206
  [[ -n "$extra" ]] && args+=($extra)

  echo "=============================================================="
  echo "ARM $name  (n_cpu_moe=$ncpumoe spec=$spectype n=$specn ctx=$arm_ctx ${extra})"
  echo "=============================================================="

  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '  %s\n' "${args[@]}"
    return 0
  fi

  cleanup
  # Wait for the previous arm's VRAM to be released and the card to cool, so
  # late arms are not measured on a throttled GPU (see gpu_settle.sh).
  gpu_settle
  docker run -d --name "$CONTAINER" --gpus all --ipc host \
    -p "$PORT:8000" \
    -e CUDA_VISIBLE_DEVICES=0 -e GGML_CUDA_NO_PINNED=1 \
    -v "$HF_HUB:/hf:ro" \
    "$IMAGE" "${args[@]}" >/dev/null

  local t0 elapsed=0
  t0=$(date +%s)
  echo -n "loading"
  while true; do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo " ready in $(( $(date +%s) - t0 ))s"
      break
    fi
    if ! docker ps -q -f name="$CONTAINER" | grep -q .; then
      echo
      echo "CONTAINER DIED - last log:"
      docker logs --tail 40 "$CONTAINER" 2>&1 || true
      echo "SKIP $name (likely OOM: raise n_cpu_moe)"
      return 0
    fi
    elapsed=$(( $(date +%s) - t0 ))
    if (( elapsed > HEALTH_TIMEOUT )); then
      echo " TIMEOUT after ${elapsed}s"; docker logs --tail 40 "$CONTAINER" 2>&1 || true
      return 0
    fi
    echo -n "."
    sleep 15
  done
  local load_s=$(( $(date +%s) - t0 ))

  # Memory snapshot while the model is resident and idle.
  local vram_used vram_total ram_used ram_total
  read -r vram_used vram_total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',' | head -1)
  ram_used=$(free -g | awk '/^Mem:/{print $3}')
  ram_total=$(free -g | awk '/^Mem:/{print $2}')
  echo "  VRAM ${vram_used}/${vram_total} MiB   RAM ${ram_used}/${ram_total} GiB"

  echo "$(date +%Y%m%d_%H%M%S),$name,$ncpumoe,$spectype,$vram_used,$vram_total,$ram_used,$ram_total,$load_s" >> "$MEM_CSV"

  # Coherence probe. Throughput cannot tell you the output is GARBAGE, which is
  # exactly the documented failure mode for quantized KV on the DSA path - it
  # stays fast while emitting nonsense. Read this line for every arm, not just
  # the kv ones; a speculation bug shows up here too.
  local probe
  probe=$(curl -sS --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"In one sentence, what does this Python return? def f(n): return sum(i*i for i in range(n))"}],"max_tokens":1200,"temperature":0}' \
    2>/dev/null | python3 -c "
import sys,json
m=json.load(sys.stdin)['choices'][0]['message']
# A thinking model puts its chain of thought in reasoning_content and can spend
# the whole budget there. Reading only 'content' with a small max_tokens made
# this probe print <empty> for every arm of an earlier sweep and look like the
# model was broken. Show content, fall back to reasoning.
t=(m.get('content') or '').strip() or '[reasoning only] '+(m.get('reasoning_content') or '').strip()
print(t.replace(chr(10),' ')[:180] or '<no text at all>')" 2>/dev/null) \
    || probe="(probe failed)"
  echo "  COHERENCE: ${probe:-<empty>}"

  uv run benchmark/speed_bench_v2.py \
    --port "$PORT" --tag "$name" \
    --lengths "$LENGTHS" --n-predict "$N_PREDICT" --num-prompts "$NUM_PROMPTS" \
    || echo "  bench failed for $name (continuing)"

  cleanup
  sleep 5
}

only="${1:-}"
for spec in "${CONFIGS[@]}"; do
  IFS='|' read -r name ncpumoe spectype specn arm_ctx extra <<< "$spec"
  if [[ -n "$only" && "$only" != "$name" ]]; then continue; fi
  run_arm "$name" "$ncpumoe" "$spectype" "$specn" "$arm_ctx" "$extra"
done

echo
echo "Sweep done. Cross-config tables:"
echo "  uv run benchmark/speed_bench_v2_summary.py"
echo "Memory per arm: $MEM_CSV"
