#!/usr/bin/env bash
# The harness behind the 2026-08-16 correction runs.
#
# Three tests, chained so they run unattended on two servers rather than four:
#   B  PCIe + GPU utilisation sample on the shipped config (nvidia-smi dmon)
#   C  draft acceptance vs context length, 1K / 8K / 32K / 128K
#   D  draft tokens 3 vs 5 on the real 9-turn coding workload
#
# The isolation arm itself (drafter in RAM at n_cpu_moe 22, "Test A") is not
# here: it is an arm of benchmark/coding_ab.sh, run with MIN_FREE_RAM_GIB
# lowered because that config leaves only 4-7 GiB of host RAM free.
#
# Note this loads the server from the local-path compose file in the DFlash
# repo next door, which points at weights already on disk. The compose file in
# THIS repo pulls via -hf and is not what these measurements used.
set -uo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$R"
source benchmark/gpu_settle.sh
COMPOSE="${COMPOSE:-$R/../DFlash/docker/docker-compose dspark-quality.yaml}"

say(){ echo; echo "######## $* ########"; date '+%H:%M:%S'; }

start_server(){   # $1=SPEC_N  $2=CTX
  docker compose -f "$COMPOSE" down >/dev/null 2>&1
  docker rm -f coding_ab deepseek_v4_flash_dspark LlamaCpp_DSpark_Quality >/dev/null 2>&1
  COOLDOWN_MIN=20 gpu_settle
  SPEC_N="$1" CTX="$2" docker compose -f "$COMPOSE" up -d >/dev/null 2>&1
  for _ in $(seq 1 60); do
    curl -fsS http://localhost:8000/health >/dev/null 2>&1 && return 0
    docker ps -q -f name=LlamaCpp_DSpark_Quality | grep -q . || { echo "CONTAINER DIED"; docker logs --tail 15 LlamaCpp_DSpark_Quality 2>&1; return 1; }
    sleep 5
  done
  echo "TIMEOUT waiting for health"; return 1
}

# ---------- server 1: default config, heads 3 ----------
say "server 1: n19 / drafter RAM / heads 3 / q8 KV / ctx 512K"
if start_server 3 524288; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  free -g | awk 'NR==2{print "RAM used "$3" free "$7}'

  # ---- TEST B part 2: PCIe + utilisation on the shipped config ----
  say "TEST B: PCIe sample on shipped config (during a live generation)"
  ( curl -s http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Write a detailed technical explanation of how speculative decoding works, at least 1500 words."}],"max_tokens":2000,"temperature":0}' \
      >/dev/null 2>&1 ) &
  sleep 8
  nvidia-smi dmon -s put -d 1 -c 45 2>/dev/null | awk '
    /^#/{next} { pwr+=$2; sm+=$5; mem+=$6; rx+=$11; tx+=$12; n++; if($5>smx)smx=$5; if($11>rxx)rxx=$11 }
    END{ printf "SHIPPED CONFIG  samples=%d  sm=%.1f%% (max %d)  mem=%.1f%%  rxpci=%.0fMB/s (max %d)  txpci=%.0fMB/s  pwr=%.0fW\n", n, sm/n, smx, mem/n, rx/n, rxx, tx/n, pwr/n }' \
    | tee "$R/results/profiling_pcie_gpu.txt"
  wait

  # ---- TEST C: acceptance vs context length ----
  say "TEST C: acceptance vs context length (1k / 8k / 32k / 128k)"
  uv run benchmark/speed_bench_v2.py --port 8000 --tag ctxaccept \
    --lengths 1024,8192,32768,131072 --n-predict 256 --num-prompts 6 2>&1 | tail -6

  # ---- TEST D arm 1: heads 3 on the real coding workload ----
  say "TEST D arm 1: heads 3, 9-turn coding bench"
  uv run benchmark/bench_ngram.py --url http://localhost:8000 --turns 9 --tag coding_h3 2>&1 | tail -4
else
  echo "server 1 failed to start, skipping B/C/D arm1"
fi

# ---------- server 2: heads 5 ----------
say "server 2: same, heads 5"
if start_server 5 524288; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  say "TEST D arm 2: heads 5, 9-turn coding bench"
  uv run benchmark/bench_ngram.py --url http://localhost:8000 --turns 9 --tag coding_h5 2>&1 | tail -4
else
  echo "server 2 failed to start, skipping D arm2"
fi

docker compose -f "$COMPOSE" down >/dev/null 2>&1
say "ALL DONE (B part2, C, D)"
