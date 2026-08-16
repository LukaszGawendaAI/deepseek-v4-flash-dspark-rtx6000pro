#!/usr/bin/env bash
# Real-coding-workload A/B for DeepSeek-V4-Flash UD-Q4_K_XL.
#
# Runs benchmark/bench_ngram.py (18-turn cumulative coding conversation, capped
# at --turns 9) against one server config per arm, tearing the container down
# and cooling the GPU between arms.
#
# Why docker run and not the compose file: compose cannot conditionally OMIT
# -md/--spec-type, and the whole point of the base arm is running WITHOUT a
# drafter. Same reason benchmark/dspark_sweep.sh does it this way.
#
# Why turns are capped at 9: turn 10 is "show me the complete final file",
# which is near-perfectly draftable (99% acceptance measured) and inflates any
# speculation method. Turns 1-9 are the build phase - the model extending its
# own codebase feature by feature, which is the honest agentic-coding shape.
#
# Usage:
#   ./benchmark/coding_ab.sh              # every arm
#   ./benchmark/coding_ab.sh q4_base      # one arm by name
#   TURNS=5 ./benchmark/coding_ab.sh      # shorter smoke run
set -euo pipefail

# GPU cooldown between arms so a hot/throttled card does not skew later results,
# and so the previous container's VRAM is actually released first.
# shellcheck source=benchmark/gpu_settle.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_settle.sh"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

IMAGE="${IMAGE:-ghcr.io/ggml-org/llama.cpp:server-cuda-b10290}"
PORT="${PORT:-8000}"
CONTAINER="coding_ab"
HF_HUB="${HOME}/.cache/huggingface"
SNAP="${SNAP:-$HF_HUB/hub/models--unsloth--DeepSeek-V4-Flash-0731-GGUF/snapshots/fbbb5b93fb787c21338159b0af3318bb3f4d9768}"
MEM_CSV="$REPO_DIR/benchmark/results_coding_ab_mem.csv"

QUANT="${QUANT:-UD-Q4_K_XL}"
SHARD="${SHARD:-DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf}"

TURNS="${TURNS:-9}"
CTX="${CTX:-262144}"
UBATCH="${UBATCH:-2048}"
THREADS="${THREADS:-10}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-2700}"

# Host RAM floor. Q4_K_XL at n22 already sits at ~70GB of 91GB, and the Phase 3
# arms move drafter weights INTO RAM. Under this much free, the failure mode is
# the OOM killer taking out the container (or the shell), not a clean error.
MIN_FREE_RAM_GIB="${MIN_FREE_RAM_GIB:-10}"

# name|n_cpu_moe|spec_type|spec_n|draft_place|extra
#
# draft_place: gpu     -> -ngld 99      (drafter fully on GPU, 10.2GB VRAM)
#              cpu     -> -cmoed        (all drafter MoE weights in RAM)
#              ncmoe:N -> -ncmoed N     (first N drafter MoE layers in RAM)
#              -       -> no drafter at all (spec_type must be none)
#
# The base arm gets a LOWER n_cpu_moe on purpose: without the 10.2GB drafter the
# same ~92GB VRAM budget holds ~3 more expert layers (~3.39GB each on this
# quant). That is exactly the trade being measured - drafter vs more model on
# the GPU - so comparing at equal VRAM is the only honest form of the question.
CONFIGS=(
  # --- Phase 2: does the drafter earn its VRAM? both land ~92GB
  "q4_base|19|none|0|-|"
  "q4_dspark_gpu|22|draft-dspark|2|gpu|"

  # --- Phase 3: can the drafter live in RAM instead? VRAM freed by -cmoed is
  # handed back to expert layers so total VRAM stays ~92GB and arms compare.
  "q4_dspark_cpu|19|draft-dspark|2|cpu|"

  # --- The isolation arm. q4_dspark_gpu and q4_dspark_cpu differ in TWO ways at
  # once: where the drafter lives AND how many target expert layers are on the
  # GPU (22 vs 19). So "RAM beats VRAM" and "3 more layers beat the drafter"
  # are not separable from those two runs alone.
  #
  # This holds n_cpu_moe at 22, matching q4_dspark_gpu, so placement is the only
  # variable left:
  #   ~= 29.86  -> placement is neutral, the whole gain was the 3 layers
  #    < 29.86  -> RAM placement genuinely costs, layers are worth even more
  #
  # The other row of the 2x2 cannot be run: drafter in VRAM at n19 needs
  # ~100.4GB and does not fit in 96GB.
  #
  # NOTE the draft count is 2, not the current default of 3: the two arms this
  # is being compared against were measured before the heads sweep, at 2. Using
  # 3 here would add a second variable and void the comparison.
  "q4_dspark_cpu_n22|22|draft-dspark|2|cpu|"
)

cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM

[[ -f "$SNAP/$QUANT/$SHARD" ]] || { echo "model missing: $SNAP/$QUANT/$SHARD"; exit 1; }
[[ -f "$SNAP/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf" ]] || { echo "drafter missing"; exit 1; }

if [[ ! -f "$MEM_CSV" ]]; then
  echo "timestamp,tag,n_cpu_moe,spec_type,spec_n,draft_place,ctx,vram_used_mib,vram_total_mib,ram_used_gib,ram_free_gib,load_s" > "$MEM_CSV"
fi

run_arm() {
  local name="$1" ncpumoe="$2" spectype="$3" specn="$4" place="$5" extra="$6"
  local snapname; snapname="$(basename "$SNAP")"
  local base="/hf/hub/models--unsloth--DeepSeek-V4-Flash-0731-GGUF/snapshots/$snapname"

  echo "=============================================================="
  echo "ARM $name  (n_cpu_moe=$ncpumoe spec=$spectype n=$specn draft=$place ctx=$CTX)"
  echo "=============================================================="

  local args=(
    -m "$base/$QUANT/$SHARD"
    --alias deepseek-v4-flash
    --host 0.0.0.0 --port 8000
    -ngl 999 --n-cpu-moe "$ncpumoe"
    --fit off --no-mmap --threads "$THREADS"
    -c "$CTX" --ubatch-size "$UBATCH" --batch-size "$UBATCH" -fa on
    --parallel 1 --metrics --jinja
    # DeepSeek-V4-Flash-0731 card values, identical across every arm so the
    # comparison is not confounded by sampling. top-k 0 disables llama.cpp's
    # built-in default of 40.
    --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0
  )

  if [[ "$spectype" != none ]]; then
    args+=(--spec-type "$spectype" --spec-draft-n-max "$specn")
    if [[ "$spectype" == *draft-dspark* ]]; then
      args+=(-md "$base/dspark-DeepSeek-V4-Flash-0731-Q8_0.gguf")
      case "$place" in
        gpu)      args+=(-ngld 99) ;;
        cpu)      args+=(-ngld 99 -cmoed) ;;
        ncmoe:*)  args+=(-ngld 99 -ncmoed "${place#ncmoe:}") ;;
        *) echo "SKIP $name - bad draft_place '$place'"; return 0 ;;
      esac
    fi
  fi
  # shellcheck disable=SC2206
  [[ -n "$extra" ]] && args+=($extra)

  # Fresh container every arm - never `restart`. A reused server would carry a
  # warm KV/prefix cache and slot state into the next arm, silently flattering
  # whichever ran second.
  cleanup
  gpu_settle

  local t0 elapsed=0
  t0=$(date +%s)
  docker run -d --name "$CONTAINER" --gpus all --ipc host \
    -p "$PORT:8000" \
    -e CUDA_VISIBLE_DEVICES=0 -e GGML_CUDA_NO_PINNED=1 \
    -v "$HF_HUB:/hf:ro" \
    "$IMAGE" "${args[@]}" >/dev/null

  echo -n "loading"
  while true; do
    if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      echo " ready in $(( $(date +%s) - t0 ))s"
      break
    fi
    if ! docker ps -q -f name="$CONTAINER" | grep -q .; then
      echo
      echo "CONTAINER DIED - last log:"
      docker logs --tail 30 "$CONTAINER" 2>&1 || true
      echo "SKIP $name (likely VRAM OOM: raise n_cpu_moe on BOTH arms to keep them matched)"
      return 0
    fi
    elapsed=$(( $(date +%s) - t0 ))
    if (( elapsed > HEALTH_TIMEOUT )); then
      echo " TIMEOUT after ${elapsed}s"; docker logs --tail 30 "$CONTAINER" 2>&1 || true
      return 0
    fi
    echo -n "."
    sleep 10
  done
  local load_s=$(( $(date +%s) - t0 ))

  local vram_used vram_total ram_used ram_free
  read -r vram_used vram_total < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',' | head -1)
  read -r ram_used ram_free < <(free -g | awk 'NR==2{print $3, $7}')
  echo "  VRAM ${vram_used}/${vram_total} MiB   RAM used ${ram_used} free ${ram_free} GiB"
  echo "$(date +%Y%m%d_%H%M%S),$name,$ncpumoe,$spectype,$specn,$place,$CTX,$vram_used,$vram_total,$ram_used,$ram_free,$load_s" >> "$MEM_CSV"

  if (( ram_free < MIN_FREE_RAM_GIB )); then
    echo "  ABORT $name - only ${ram_free}GiB RAM free (floor ${MIN_FREE_RAM_GIB}GiB)."
    echo "  Next step is the OOM killer, not a clean failure. Lower n_cpu_moe or CTX."
    cleanup
    return 0
  fi

  uv run benchmark/bench_ngram.py \
    --url "http://localhost:$PORT" --turns "$TURNS" --tag "$name" \
    || echo "  bench failed for $name (continuing)"

  cleanup
}

only="${1:-}"
for spec in "${CONFIGS[@]}"; do
  IFS='|' read -r name ncpumoe spectype specn place extra <<< "$spec"
  if [[ -n "$only" && "$only" != "$name" ]]; then continue; fi
  run_arm "$name" "$ncpumoe" "$spectype" "$specn" "$place" "$extra"
done

echo
echo "done. per-arm memory: $MEM_CSV"
echo "runs: benchmark/bench_results/  (bench_ngram prints a cross-run table each time)"
