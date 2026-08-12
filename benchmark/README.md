# Benchmark harnesses

Every number in the top level README came from one of these. They all talk to a
running server on `localhost:8000`, so start the stack first:

```bash
docker compose -f docker/docker-compose.yaml up -d
```

| script | what it measures | typical run |
|---|---|---|
| `speed_bench_v2.py` | prefill and decode against prompt length, plus draft acceptance. Prompts are real LiveCodeBench problems padded to an exact token count, ending on a complete problem so decode measures real generation rather than copying. | 10 min |
| `bench_ngram.py` | a cumulative coding conversation: the model builds one app then extends it, each turn carrying all previous code. `--turns 9` stops before the re-emit turns that inflate speculation. | 30 min |
| `coding_ab.sh` | drives `bench_ngram.py` across several server configs, fresh container and GPU cooldown per arm. | 1.5 h |
| `ctx_ladder.sh` | walks context sizes at a fixed offload to find the largest that fits. | 12 min |
| `dspark_sweep.sh` | synthetic sweep over offload, draft count and KV type. Set `QUANT` and `SHARD` to target a specific model file. | varies |
| `needle_test.py` | hides one fact in a long document and asks for it back, at several depths. Forces a cold read and runs a short control first. | 25 min at 240K |
| `lcb_pass1.py` | pass@1 on the extracted LiveCodeBench set, graded with LiveCodeBench's own scorer. **Needs a LiveCodeBench checkout with `datasets 3.6.0`; not vendored.** | 80 min |
| `gpu_settle.sh` | sourced by the others. Waits for the previous container's VRAM to be released and the card to cool, so results are not order dependent. | - |

Examples:

```bash
uv run benchmark/speed_bench_v2.py --port 8000 --tag mytest --lengths 1024,8192 --num-prompts 10
uv run benchmark/bench_ngram.py --url http://localhost:8000 --turns 9 --tag mytest
uv run benchmark/needle_test.py --tokens 240000 --depths 10,50,90
N=19 KV=q8_0 ./benchmark/ctx_ladder.sh
```

Two things worth knowing before trusting your own numbers:

- Run one server at a time and let the GPU cool between arms. Back to back runs
  on a hot card measure order, not configuration.
- `speed_bench_v2.py` reports a median of a few samples. Differences under a
  couple of percent are noise unless you raise `--num-prompts` well above 4.
