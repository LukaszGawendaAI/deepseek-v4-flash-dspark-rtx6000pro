#!/usr/bin/env bash
# Find the largest context that fits at a given --n-cpu-moe, without giving up
# expert layers (and therefore without losing decode speed).
#
# The question this answers: 256K runs at 31.16 t/s with n_cpu_moe=19, but 1M
# needs n_cpu_moe=22 and drops to 22.63 t/s (-27%). How much context can be had
# while STAYING at 19?
#
# Method: try each context in turn, record whether the server reaches /health
# and how much VRAM it takes. Loading is cheap (~40s from page cache) compared
# with benchmarking, so mapping the fit boundary this way costs minutes rather
# than hours. Quality is NOT checked here - validate the winner separately with
# benchmark/needle_test.py, because quantized KV can load fine and still degrade
# retrieval at depth.
#
# Usage:
#   ./benchmark/ctx_ladder.sh                      # n19, q8 KV, default ladder
#   N=20 ./benchmark/ctx_ladder.sh                 # same sweep one layer up
#   KV=f16 ./benchmark/ctx_ladder.sh               # what f16 manages, for comparison
#   CTXS="262144 393216 524288" ./benchmark/ctx_ladder.sh
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/gpu_settle.sh"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE="$REPO_DIR/docker/docker-compose.yaml"

N="${N:-19}"
KV="${KV:-q8_0}"
CTXS="${CTXS:-262144 393216 524288 655360 786432 1048576}"
OUT="$REPO_DIR/benchmark/results_ctx_ladder.csv"

[[ -f "$OUT" ]] || echo "timestamp,n_cpu_moe,kv,ctx,fits,vram_used_mib,vram_total_mib,ram_used_gib,ram_free_gib,load_s,decode_tps" > "$OUT"

echo "n_cpu_moe=$N  kv=$KV"
printf '%10s  %-6s  %10s  %8s  %s\n' CONTEXT FITS VRAM RAM DECODE

for ctx in $CTXS; do
  docker compose -f "$COMPOSE" down >/dev/null 2>&1 || true
  COOLDOWN_MIN=10 gpu_settle >/dev/null

  t0=$(date +%s)
  CTX="$ctx" N_CPU_MOE="$N" \
    CACHE_K="$KV" CACHE_V="$KV" CACHE_K_DRAFT="$KV" CACHE_V_DRAFT="$KV" \
    docker compose -f "$COMPOSE" up -d >/dev/null 2>&1

  fits=no; load_s=""; decode=""
  for _ in $(seq 1 100); do
    if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
      fits=yes; load_s=$(( $(date +%s) - t0 )); break
    fi
    # A dead container means it did not fit. The interesting detail is WHICH
    # allocation failed - the target model's or the drafter's MTP context.
    if ! docker ps -q -f name=LlamaCpp_DSpark_Quality | grep -q .; then
      load_s=$(( $(date +%s) - t0 )); break
    fi
    sleep 5
  done

  read -r vram vtot < <(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits | tr -d ',' | head -1)
  read -r ram_u ram_f < <(free -g | awk 'NR==2{print $3, $7}')

  if [[ "$fits" == yes ]]; then
    # Short greedy generation: enough to read decode t/s, cheap enough to run
    # at every rung of the ladder.
    decode=$(curl -s http://localhost:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Write a Python function that returns the first n primes, with a short docstring."}],"max_tokens":400,"temperature":0}' \
      | python3 -c "import sys,json;print(f\"{json.load(sys.stdin)['timings']['predicted_per_second']:.2f}\")" 2>/dev/null || echo "")
    printf '%10s  %-6s  %7.1f Gi  %5s Gi  %s t/s\n' "$ctx" yes "$(echo "$vram/1024"|bc -l)" "$ram_u" "${decode:-?}"
  else
    why=$(docker logs LlamaCpp_DSpark_Quality 2>&1 | grep -oE "failed to create MTP context|failed to allocate compute buffers|out of memory" | tail -1)
    printf '%10s  %-6s  %s\n' "$ctx" no "${why:-did not become healthy}"
    vram=0
  fi

  echo "$(date +%Y%m%d_%H%M%S),$N,$KV,$ctx,$fits,$vram,$vtot,$ram_u,$ram_f,${load_s:-},${decode:-}" >> "$OUT"
  [[ "$fits" == no ]] && { echo "  stopping: larger contexts will not fit either"; break; }
done

docker compose -f "$COMPOSE" down >/dev/null 2>&1 || true
echo
echo "-> $OUT"
echo "Validate the winner for QUALITY before trusting it:"
echo "  uv run benchmark/needle_test.py --tokens <ctx*0.9> --depths 10,50,90"
