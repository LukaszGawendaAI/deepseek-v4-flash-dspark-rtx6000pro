# DeepSeek V4 Flash + DSpark

DeepSeek-V4-Flash-0731 (284B MoE, ~13B active) with **DSpark speculative
decoding** on llama.cpp, on **one** RTX PRO 6000. The model is 166.9 GB and the
card holds 96 GB, so the real questions are: *what do you keep on the GPU, does
DSpark still pay off when half the model lives in system RAM, and how much
context can you get without losing decode speed?*

Short answers: DSpark is worth **15 to 17%** even under heavy CPU offload, the
drafter belongs in **system RAM** (not because RAM is faster for it, but because
vacating that VRAM buys three target expert layers that are worth more), and an
8 bit KV cache buys **3x the context for free**.

The full write up, with the mechanism behind each result and everything the
tests do not prove, lives in [`FINDINGS.md`](FINDINGS.md).

We discuss it here: [reddit thread - link TBD]

## YouTube

LOCAL AI / SPECULATIVE DECODING SERIES:

- **NEW:** DeepSeek V4 Flash 284B on a single RTX 6000 PRO with DSpark https://youtu.be/EDls1Popv1o
- Up to 8x Faster AI N-gram Explained, Deployed & Benchmarked on Qwen 3.6 27B llama.cpp! https://youtu.be/zNUoHONUHGk
- Up to 6x Faster AI? DFlash Explained, Deployed & Benchmarked on Qwen 3.6 27B. llama.cpp! https://www.youtube.com/watch?v=TUdihA_dJjo

## Hardware

All numbers here are measured on a single card:

| | |
|---|---|
| **GPU** | NVIDIA RTX PRO 6000 Blackwell (sm_120), 96 GB VRAM (~92 GB usable) |
| **CPU** | AMD Ryzen 9 9950X, 16 cores / 32 threads, 5.76 GHz boost, 64 MB L3 |
| **RAM** | 96 GB DDR5 dual channel (~91 GB usable) |
| **llama.cpp** | `ghcr.io/ggml-org/llama.cpp:server-cuda-b10290`. DSpark needs `>= b10228`, and `b10259`-`b10268` fail to load the drafter, so the image is pinned |
| **GPU layout** | single GPU, `-ngl 999` with `--n-cpu-moe 19`, no tensor split |
| **Model** | `unsloth/DeepSeek-V4-Flash-0731-GGUF:UD-Q4_K_XL`, 144.4 GiB, 93% the size of DeepSeek's own release |
| **Raw baseline** (no speculation) | **26.52 tok/s** on the 9 turn coding session |

## Quick start

```bash
docker compose -f docker/docker-compose.yaml up -d
curl -s localhost:8000/health          # wait for {"status":"ok"}
```

The weights (~155 GB) download themselves on first start into
`~/.cache/llama.cpp` and are reused after that. llama.cpp fetches the DSpark
drafter from the same repo automatically, so there is no setup script and no
snapshot hash to keep up to date.

Context variants, all measured:

```bash
CTX=262144  docker compose -f docker/docker-compose.yaml up -d   # most headroom
CTX=786432  docker compose -f docker/docker-compose.yaml up -d   # tested maximum
CTX=1048576 N_CPU_MOE=20 docker compose -f docker/docker-compose.yaml up -d   # 1M
```

## Results summary

Machine readable copies of everything below are in [`results/`](results/):
per arm speed in [`speed_v2.csv`](results/speed_v2.csv), memory and load times
in [`coding_ab_mem.csv`](results/coding_ab_mem.csv), the context sweep in
[`ctx_ladder.csv`](results/ctx_ladder.csv), per problem coding scores in
[`lcb_pass1_q4kxl.json`](results/lcb_pass1_q4kxl.json), and the raw per turn
data for each coding run under [`results/coding_runs/`](results/coding_runs/).

### Drafter placement - the main result

DSpark ships as a separate 10.15 GB file, and 10.15 GB of VRAM is worth about
3 expert layers of the main model. So the question is not "is speculation good",
it is "what is the best use of a fixed 90 GB". All three arms below are pinned
to roughly the same VRAM, on the 9 turn coding workload:

| arm | `--n-cpu-moe` | layers on GPU | drafter | decode | accepted |
|---|---|---|---|---|---|
| no drafter | 19 | 21 | - | 26.52 tok/s | - |
| drafter in VRAM | 22 | 18 | `-ngld 99` | 29.86 tok/s | 78.6% |
| drafter in RAM, same layers | 22 | 18 | `-ncmoed 99` | 28.35 tok/s | 81.5% |
| **drafter in RAM** (shipped) | 19 | 21 | `-ncmoed 99` | **31.16 tok/s** | 82.4% |

Unsloth's own drafter README warns that DSpark "pays off when the target model
is resident on GPU" and can end up slower than no speculative decoding when most
of the target is offloaded. This box offloads 19 of 40 expert layers and it
still wins clearly, by 15 to 17%.

**Where the win actually comes from.** The third row above exists because the
first published version of this comparison changed two things at once: where the
drafter lives *and* how many target expert layers fit on the GPU. Holding the
layer count at 18 and moving only the drafter separates them:

    drafter VRAM -> RAM   (18 layers both)   29.86 -> 28.35   -5.1%
    3 more expert layers  (drafter in RAM)   28.35 -> 31.16   +9.9%
                                             ---------------------
    net                                      29.86 -> 31.16   +4.4%

So the drafter is about **5% slower** in system RAM, not faster. It wins only
because the 10.15 GB it vacates buys three target expert layers, and those are
worth roughly twice the penalty. The advice is unchanged - put the drafter in
RAM - but the reason is that expert layers are more valuable per gigabyte than
the drafter is, not that RAM is a better home for it.

Both off-diagonal configurations are close to infeasible on 96 GB, which is
worth knowing before trying to replicate: drafter-in-VRAM at `n19` needs about
100 GB of VRAM, and drafter-in-RAM at `n22` needs 86 GB of the 91 GB of usable
system RAM.

An earlier version of this test also compared DSpark at 90.7 GB against a
baseline at 76.6 GB, which flattered it further. Matched, the figure is **15 to
17%**, not a precise 17.5%.

### Draft tokens per step

10 samples per point:

| guesses ahead | @1k | @8k | mean | accepted @1k / @8k |
|---|---|---|---|---|
| 2 | 33.17 | 32.26 | 32.72 | 82.9% / 81.4% |
| **3** | **34.07** | **32.73** | **33.40** | 74.7% / 73.7% |
| 4 | 32.82 | 29.83 | 31.32 | 72.0% / 65.3% |
| 5 | 32.01 | 28.31 | 30.16 | 67.2% / 56.5% |

Three wins **despite being wrong more often** than two. Acceptance rate is the
wrong thing to optimise; what matters is free tokens collected per step, about
1.7 at two guesses versus 2.2 at three. Past three it falls off because guesses
are verified in order, so a rejected third guess discards the fourth and fifth
even when they were right. The drafter's metadata reports `block_size = 5`,
which is likely the hard ceiling, and five is where it performs worst.

An earlier pass at 4 samples per point called this "no measurable difference".
It was simply too noisy to see a 2% effect.

**Confirmed on the real coding workload**, after a suggestion that 5 might win
for code generation. It does not:

| guesses ahead | decode (9 turn coding) | accepted |
|---|---|---|
| **3** | **32.01 tok/s** | 78.8% |
| 5 | 29.72 tok/s | 66.3% |

Five is 7.2% slower with acceptance 12 points lower, so the synthetic result
transfers. Higher acceptance on real coding does *not* push the optimum up.

### Context - 3x more, at no cost to decode

The KV cache competes for the same VRAM as the expert layers, so a bigger
context normally means fewer layers on the GPU and slower generation. Storing it
at `q8_0` halves the cache. Retrieval was tested **before** speed: 4/4 at
239,457 tokens, identical to `f16`, costing 1 to 2% of prefill.

| context | `--n-cpu-moe` | VRAM | decode |
|---|---|---|---|
| 256K | 19 | 89.5 GiB | 32.36 tok/s |
| **512K** (shipped) | 19 | 91.6 GiB | **32.24 tok/s** |
| 768K | 19 | 94.2 GiB | 32.12 tok/s |
| 1M | 20 | 93.3 GiB | 29.22 tok/s |

Three times the context and decode does not move, because nothing had to leave
the GPU. Only the last step to 1M costs a layer. With `f16` KV, 1M needed
`--n-cpu-moe 22` and ran at 22.63 tok/s, so quantizing the cache is worth **+29%
at 1M**.

When 1M does not fit, the error is `failed to create MTP context`: it is the
**drafter's** allocation that fails, not the model's. The draft model inherits
`-c` and sizes its own KV cache to the full window even though it only looks
back a few tokens, and there is no flag to give it a smaller context.

### Long context retrieval

A unique fact planted in a long document, retrieved at three depths, with a
short control run first and the cache disabled so every run is a cold read.

| context | tokens | result | prefill | time to read |
|---|---|---|---|---|
| 240K, `f16` KV | 239,457 | 4/4 | ~500 tok/s | ~8 min |
| 240K, `q8_0` KV | 239,457 | 4/4 | ~491 tok/s | ~8 min |
| 900K, `q8_0` KV | 897,961 | passed | 240 tok/s | **62 min** |

Prefill is flat across *depth* within a given document, and drops sharply across
document *sizes*. Budget around the 62 minutes, not the decode speed.

### Coding accuracy

**28 of 30 correct, 93.3% pass@1** on LiveCodeBench problems, generated against
the local server and graded with LiveCodeBench's own scorer
([`benchmark/lcb_pass1.py`](benchmark/lcb_pass1.py)).

Both failures generated ~36,950 tokens against a 36,864 token budget, hit the
length limit mid reasoning and never emitted a code block. Neither was a wrong
answer.

**Read this before quoting the number.** Those 30 problems are the *oldest* in
`release_v5`, from 2023, and only 20% are rated hard against 48% in a 2024
slice. Older problems are also likelier to sit in training data. So 93.3% is
evidence that compressing to 144 GB did not break the model. It is **not** a
general capability score.

## Choosing a quant

DeepSeek ships this model with `expert_dtype: fp4`, so it is already compressed
before anyone quantizes it. Its 166.9 GB release is about 4.4 bits per weight,
where a 16 bit model this size would be ~600 GB. That means "download a bigger
quant" buys much less here than usual:

| version | who made it | size | bits/weight | share of DeepSeek's release |
|---|---|---|---|---|
| official release | DeepSeek | 155.4 GiB | 4.39 | 100% |
| UD-Q8_K_XL | Unsloth | 150.8 GiB | 4.26 | 97% |
| **UD-Q4_K_XL** (used here) | Unsloth | **144.4 GiB** | **4.08** | **93%** |
| UD-IQ4_XS | Unsloth | 127.3 GiB | 3.59 | 82% |
| UD-IQ3_XXS | Unsloth | 97.1 GiB | 2.74 | 62% |
| UD-IQ1_S | Unsloth | 76.9 GiB | 2.17 | 49% |

Only UD-Q4_K_XL and UD-IQ4_XS were downloaded and run. The rest are listed to
show the range. Sizes verified three ways and in agreement: local files,
Unsloth's repo listing, DeepSeek's repo listing.

IQ4_XS and Q4_K_XL tie on decode (32.53 vs 32.73 tok/s) because i-quants cost
more CPU work to unpack, cancelling the smaller file. At 240K their prefill is
within 4%. So Q4_K_XL takes 96% of the available precision for essentially
nothing and is the default.

## The config, flag by flag

| flag | value | why |
|---|---|---|
| `--n-cpu-moe` | 19 | 19 of 40 expert layers in system RAM. Lower is faster until VRAM runs out |
| `--n-cpu-moe-draft` | 99 | the drafter's experts in RAM too (99 covers all 3 of its layers). Worth +17% |
| `--spec-type` | `draft-dspark` | selects DSpark rather than generic draft-model speculation |
| `--spec-draft-n-max` | 3 | measured peak |
| `-ngld` | 99 | drafter's non expert layers on GPU. Never pass `-devd`: it has no embeddings and borrows the target's |
| `--cache-type-k/v` | `q8_0` | halves the KV cache, which is what buys the context |
| `--spec-draft-type-k/v` | `q8_0` | the drafter keeps its own cache and inherits `-c`, so quantize it too |
| `--fit off` | | stops llama.cpp's auto planner silently overriding the manual split |
| `--top-k` | 0 | llama.cpp defaults `top_k` to 40 even when never set, which truncates harder than the `top_p` you are tuning |
| `--temp` / `--top-p` | 1.0 / 0.95 | DeepSeek's card values for agentic use |

If it OOMs: raise `N_CPU_MOE` for a GPU OOM, lower `CTX` for a host OOM. Never
raise `N_CPU_MOE` to fix a host OOM, since higher N puts *more* in RAM.

## Benchmarks - run them yourself

Full descriptions in [`benchmark/README.md`](benchmark/README.md). Start the
server first, and run one server on the GPU at a time.

### Drafter placement A/B

```bash
./benchmark/coding_ab.sh              # all three arms, ~1.5 h
./benchmark/coding_ab.sh q4_base      # one arm by name
```

Fresh container and GPU cooldown per arm, so a hot card cannot make the second
arm look slower than the first.

### Speed sweep

```bash
uv run benchmark/speed_bench_v2.py --port 8000 --tag mytest \
  --lengths 1024,8192 --n-predict 256 --num-prompts 10
uv run benchmark/speed_bench_v2_summary.py
```

Prompts are real LiveCodeBench problems padded to an exact token count and
ending on a complete problem, so decode measures real generation rather than the
drafter copying visible text.

### Context ladder

```bash
N=19 KV=q8_0 ./benchmark/ctx_ladder.sh
KV=f16 ./benchmark/ctx_ladder.sh        # what an unquantized cache manages
```

### Long context retrieval

```bash
uv run benchmark/needle_test.py --tokens 240000 --depths 10,50,90
uv run benchmark/needle_test.py --tokens 900000 --depths 50    # ~1 h
```

### Coding accuracy

```bash
# needs a LiveCodeBench checkout with datasets 3.6.0; not vendored here
LiveCodeBench/.venv/bin/python benchmark/lcb_pass1.py --n 30 --tag q4kxl
# regrade saved generations without regenerating
LiveCodeBench/.venv/bin/python benchmark/lcb_pass1.py --regrade results/lcb_pass1_q4kxl.json
```

### Iterative coding session

```bash
uv run benchmark/bench_ngram.py --url http://localhost:8000 --turns 9 --tag mytest
```

18 fixed prompts as one cumulative conversation. `--turns 9` stops at the build
phase: turn 10 asks the model to re emit the whole file and scores 99% draft
acceptance, which flatters any speculation method.

## Reproduce all results

```bash
# 1. serve
docker compose -f docker/docker-compose.yaml up -d

# 2. drafter placement (the headline)
./benchmark/coding_ab.sh

# 3. draft tokens per step
for H in 2 3 4 5; do
  SPEC_N=$H docker compose -f docker/docker-compose.yaml up -d
  uv run benchmark/speed_bench_v2.py --port 8000 --tag heads$H \
    --lengths 1024,8192 --num-prompts 10
done

# 4. context ladder
N=19 KV=q8_0 ./benchmark/ctx_ladder.sh

# 5. retrieval and coding accuracy
uv run benchmark/needle_test.py --tokens 240000 --depths 10,50,90
LiveCodeBench/.venv/bin/python benchmark/lcb_pass1.py --n 30 --tag q4kxl
```

## What this does not prove

Stated up front, because a benchmark without its limits is marketing. The full
list is in [`FINDINGS.md`](FINDINGS.md); the ones that matter most:

- **Every arm is a single run.** The 15 to 17% gap is far too large to be
  chance. The 4.4% VRAM versus RAM difference is smaller and partly confounded
  by the coding bench using sampled rather than greedy decoding, so each arm
  wrote slightly different code.
- **q8_0 KV retrieval is verified at 240K**, and 512K is what ships. That rests
  on exact `f16` parity at every depth tested, but it is an extrapolation.
- **30 problems gives roughly a +/-8 point margin** on the coding score. It
  detects a broken model, not a 1 to 3 point quality difference.
- **IQ4_XS and Q4_K_XL were never compared head to head** on the real coding
  workload, only on synthetic prompts and document reading.
- **IQ3_XXS was never tested.** It would cut RAM resident layers from 19 to
  about 8 and is the largest remaining lever on this box.

## References

- DeepSeek-V4-Flash-0731: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731
- Unsloth GGUFs and the DSpark drafter: https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF
- llama.cpp PR #25784 (DSpark / MTP), merged 2026-08-02
- llama.cpp PR #24231 (fused DSA lightning indexer), merged 2026-07-11
- Qwen 27B speculative decoding benchmarks: https://github.com/LukaszGawendaAI/DFlash2_Qwen3.8_3.6_27B_LlamaCPP
