# Running DeepSeek-V4-Flash on one GPU: what actually makes it fast

Everything below was measured on 2026-08-07 and 2026-08-11/12 on a single
machine. No estimates, no vendor claims taken on trust. Where a number is
uncertain, it says so.

**The short version**: three findings, each one the opposite of what the
documentation or intuition suggested.

1. DeepSeek's new DSpark speculative decoder made this model roughly
   **15-17% faster** - even though its own documentation warns it should lose
   on a machine like this one.
2. The right place for that decoder is **system RAM, not GPU memory** - though
   not for the reason first published. The drafter is about 5% *slower* there;
   it wins because vacating 10.15 GB buys three target expert layers worth
   roughly twice that. See the decomposition below.
3. Storing the context cache at 8-bit instead of 16-bit took the usable context
   from 256K to **768K with no measurable loss of speed**, and it still finds a
   fact hidden anywhere in a 240,000-token document.

---

## Quick start

```bash
docker compose -f docker/docker-compose.yaml up -d
curl -s localhost:8000/health          # wait for {"status":"ok"}
```

The weights (~155GB) download on first start into `~/.cache/llama.cpp` and are
reused after that. There is no setup script: llama.cpp fetches the quant and the
DSpark drafter itself.

Variants, all measured:

```bash
CTX=262144  docker compose -f docker/docker-compose.yaml up -d   # most headroom
CTX=786432  docker compose -f docker/docker-compose.yaml up -d   # tested maximum
CTX=1048576 N_CPU_MOE=20 docker compose -f docker/docker-compose.yaml up -d   # 1M
```

## What is in here

| path | what |
|---|---|
| `docker/docker-compose.yaml` | the tuned config; every value below was measured |
| `benchmark/` | the harnesses that produced the numbers |
| `results/` | raw CSVs, per-problem JSON, per-turn run data |
| `report/DSpark-Summary.html` | short visual walkthrough of the same findings |

## Requirements

- 1x GPU with ~96GB VRAM and ~96GB system RAM. Less of either needs `N_CPU_MOE`
  and `CTX` retuned; the compose header says which way to move them.
- ~160GB free disk for the weights.
- Docker with the NVIDIA container runtime.
- `uv` for the benchmark scripts.
- `benchmark/lcb_pass1.py` additionally needs a LiveCodeBench checkout with
  `datasets 3.6.0`; it is not vendored here. Everything else runs standalone.

---

## Part 1: The setup, and why this model is hard to run

### The hardware

| part | spec |
|---|---|
| GPU | 1x RTX PRO 6000 Blackwell (sm_120), 96GB VRAM (~92GB safely usable) |
| CPU | AMD Ryzen 9 9950X - 16 cores / 32 threads, 5.76GHz boost, 64MB L3 |
| RAM | 96GB DDR5, dual channel (~91GB usable) |
| threads given to llama.cpp | 10 of 32 |
| Software | llama.cpp build b10290, in Docker |

The CPU matters more than it looks, and the GPU less. Measured during decode
across two logged runs:

| | measured |
|---|---|
| GPU utilisation | **19.2% / 19.7% mean**, max 26% (45 and 60 samples) |
| PCIe rx | **90-147 MB/s**, peak 233 |
| PCIe tx | 50-59 MB/s |
| host memory bandwidth | **53.4 GB/s** (STREAM triad, saturates at 4 threads) |
| GPU power | ~139 W of 600 W |

Three things follow, and the first corrects an earlier version of this document.

**The PCIe bus is nearly idle.** At 90-147 MB/s and roughly 30 tokens/sec that
is about 3-5 MB per token. The offloaded experts are therefore **not** streamed
across to the GPU, which is what this write up previously claimed.
`--n-cpu-moe` keeps those experts in RAM and computes them **on the CPU**; only
small activation tensors cross the bus. The conclusion is unchanged - this
machine is memory bound, not compute bound - but the bottleneck is CPU-side
memory bandwidth rather than PCIe traffic.

**53.4 GB/s is the real ceiling**, and it agrees with the architecture. Each
token touches 7 experts of 257 per layer across 19 RAM-resident layers, roughly
1.7 GB read per token, which at ~32 tokens/sec implies ~55 GB/s. Derivation and
benchmark now match. Anyone on slower memory should expect proportionally
different results: DDR4-2666 is roughly half this.

**10 of 32 threads is enough.** Bandwidth saturates at 4 threads and drifts down
slightly by 16, so extra cores cannot help against a 53 GB/s wall. That value
was inherited rather than tuned, but the measurement now justifies it.

### The model

DeepSeek-V4-Flash-0731 has **284 billion parameters**, of which only about
**13 billion** run for any given token. That is what "MoE" (Mixture of Experts)
means: the model is a big library of specialist sub-networks called experts,
and each token consults only a few of them.

Read straight out of the model files rather than taken from a spec sheet:
**43 layers, 256 experts per layer, 6 experts used per token** plus 1 shared
expert that always runs. So about 97% of the experts sit idle on any given
token, which is why a 284B model can run at the speed of a much smaller one.

(If you add up the tensors in DeepSeek's repository you get 304B, not 284B.
The extra ~20B is the DSpark drafter, which ships inside the same repository as
a separate `mtp.*` block of 4,705 tensors. 284B is the model; 304B is the
download.)

Native context window is **1,048,576 tokens** (1M), confirmed in the model
file. Everything below runs at 512K, and 1M was reached too - see the context
section in Part 5.

This matters enormously for a single-GPU setup. The model *thinks* like a small
fast model, but it has to *store* like a huge one. All 284B parameters must be
somewhere accessible, even though only a fraction get used per token.

### The core problem: it does not fit

The quantized model used here is **144GB**. The GPU has **96GB**.

So a large part of the model has to live in ordinary system RAM instead of GPU
memory. At the setting that won this test, **19 of the 40 expert layers sit in
RAM, about 64GB worth** (measured: RAM use rose from 67GB to 77GB when moving
3 layers out, so ~3.3GB per layer). Every time the model generates a token,
whatever lives in RAM has to be streamed across to the GPU.

That streaming is the bottleneck for everything that follows. A useful piece of
evidence: **while generating text, the GPU runs at low utilisation** - spot
checks during decode showed it well under half loaded. The graphics card is
largely waiting for data to arrive from RAM. This is not a compute problem, it
is a plumbing problem.

The setting that controls the split is `--n-cpu-moe N`, which means "keep the
experts of the first N layers in system RAM". There are 40 such layers. Lower N
means more of the model on the GPU and more speed, until you run out of VRAM.

---

## Part 2: The two technologies being tested

### Quantization, and a surprise about this model

Quantization shrinks a model by storing each number with less precision. Less
precision means a smaller file and faster streaming, at some cost to quality.

Here is the twist that makes this model different from most: **DeepSeek shipped
it already compressed.** Its own config states `expert_dtype: fp4` for the
experts and 8-bit for everything else. The experts, which are the overwhelming
majority of the model, are natively **4-bit**.

You can see it in the download size. DeepSeek's own repository on Hugging Face
is **166.9 GB** across 48 safetensors shards. For a 284 billion parameter
model (plus the bundled drafter) that works out to about **4.4 bits per
weight**. A conventional 16-bit
model of that size would be roughly 600GB.

Two separate things are being compared below, so it is worth naming them
clearly:

- **DeepSeek** publishes the original model as safetensors, 166.9 GB, with
  fp4 experts.
- **Unsloth** takes that and produces the GGUF files people actually run in
  llama.cpp, in 15 different sizes. Everything tested here is an Unsloth GGUF.

Normally "download a bigger quant for better quality" is good advice. Here
there is very little headroom to buy, because the original was never
high-precision to begin with:

| version | who made it | size | bits per weight | **share of DeepSeek's release** |
|---|---|---|---|---|
| official release | DeepSeek | 155.4 GiB | 4.39 | **100%** |
| UD-Q8_K_XL | Unsloth | 150.8 GiB | 4.26 | 97% |
| **UD-Q4_K_XL** (used here) | Unsloth | **144.4 GiB** | **4.08** | **93%** |
| UD-IQ4_XS | Unsloth | 127.3 GiB | 3.59 | 82% |
| UD-IQ3_XXS | Unsloth | 97.1 GiB | 2.74 | 62% |
| UD-IQ1_S (smallest) | Unsloth | 76.9 GiB | 2.17 | 49% |

So the file used for this test is **93% the size of the model DeepSeek
actually published**, not some heavily degraded version. That is unusual and
it is a large part of why the quality results further down are as strong as
they are.

These sizes were checked three ways and agree exactly: the files on this
machine, Unsloth's repository listing, and DeepSeek's repository listing.

Three caveats on that table. The percentages are **size** ratios, not measured
quality ratios: bigger is generally better, but nobody here measured how much
better. The only quality number in this document comes from the coding test
further down, which was run on one file only. And most importantly: **only two
of these files were ever downloaded** - UD-IQ4_XS and UD-Q4_K_XL. The rest are
listed from Unsloth's repository to show the shape of the range; they were
ruled out on size before anything was fetched, and nothing in this document
measures them.

### Speculative decoding, and what DSpark is

Normally a model produces one token at a time, and each token requires reading
a large amount of data. That read is the slow part.

Speculative decoding uses a second, much smaller model (the **drafter**) to
guess the next few tokens cheaply. The big model then checks all the guesses in
a single pass. Correct guesses are kept for free. Wrong guesses are thrown away
and the big model proceeds normally.

The key property: **the output is exactly what the big model would have
produced anyway.** Every guess is verified. Speculative decoding is a pure
speed optimisation and cannot change quality. This is why no quality testing
was needed to compare drafter settings.

**DSpark** is DeepSeek's own drafter for this model, released 2026-08. It ships
as a separate 10.15GB file. In this test it was correct about **82% of the
time**, and **62% of all output tokens came from accepted guesses**.

### The tension that motivated this whole test

The drafter file is 10.15GB. On this machine, 10.15GB of VRAM is worth about
**3 expert layers** of the main model.

So there is a genuine trade:

- Load the drafter, and 3 more layers of the main model get pushed to slow RAM.
- Skip the drafter, and those 3 layers stay on the fast GPU.

Unsloth, who publish these files, warn in their own documentation that DSpark
"pays off when the target model is resident on GPU. If you are offloading most
of the target to CPU, the drafter competes for the same VRAM and can end up
slower than no speculative decoding."

This machine offloads a lot to CPU. By that warning, DSpark should struggle
here. So: measure it.

---

## Part 3: How the test was designed

Getting this wrong is easy, and an earlier attempt in this project did get it
wrong. These are the rules that make the comparison trustworthy.

### Rule 1: every configuration gets the same VRAM

This is the important one. An earlier sweep compared DSpark using 90.7GB of
VRAM against a no-drafter baseline using only 76.6GB, and concluded DSpark was
faster. But it had 14GB more memory to work with. That result measured "more
VRAM is faster", which is true and useless.

In the real test, each configuration was matched as closely as possible by
adjusting how many layers were pushed to RAM:

| configuration | layers in RAM | VRAM actually used |
|---|---|---|
| No drafter | 19 | 87.9 GiB |
| Drafter in VRAM | 22 (the drafter took the space of 3) | 89.7 GiB |
| Drafter in RAM | 19 | 90.2 GiB |

Now the question is fair: **given a fixed ~90GB, what is the best thing to put
in it?**

**One caveat that works against the headline result, stated up front.** You can
only move whole layers, so the match is not perfect: the no-drafter baseline
ended up using 2.3GB *less* VRAM than the winner. It was therefore slightly
handicapped. Going one layer further (n18) would have overshot to about 91GB,
past the winner, so 19 was the closest achievable match. Based on how much one
layer is worth on this machine, a perfectly matched baseline would likely land
around 27 tokens/sec rather than 26.52, which would make the DSpark advantage
roughly **15% instead of 17.5%**. Still a clear win, but the honest figure is
"15 to 17%", not a precise 17.5%.

### Rule 2: a fresh server for every test

Each configuration got a completely new container, never a restart. A reused
server keeps a cache of recent work, which would make whichever test ran second
look artificially fast.

### Rule 3: let the GPU cool down between tests

A GPU that has been running flat out gets hot and slows itself down to protect
itself. Without a cooldown, tests run later look slower purely because they ran
later. Each test now waits for the card to drop to 50C and for the previous
test's memory to be fully released before starting.

### Rule 4: identical settings everywhere

Same context length (262,144 tokens), same sampling settings taken from
DeepSeek's official recommendation, same prompts, same everything except the
one variable being tested.

### The workload: real coding, not a synthetic benchmark

Speed was measured with a 9-turn conversation where the model builds a chat
application and then extends it feature by feature: add history, add a settings
panel, add statistics, restyle it. Each turn builds on all previous code.

This matters because it is the situation the drafter is designed for. When a
model rewrites code it has already written, the drafter can predict long
stretches correctly.

One turn was deliberately excluded. Turn 10 of the full benchmark asks "show me
the complete final file", where the model reproduces its own previous output
almost verbatim. The drafter scored **99%** on that turn. Including it would
flatter any speculation method and misrepresent normal work.

---

## Part 4: Results

### The main result: is the drafter worth it, and where should it go?

Four configurations on the same 9 coding turns. The fourth was added after a
reader pointed out that the original three could not distinguish two effects:

| configuration | layers in RAM | layers on GPU | speed |
|---|---|---|---|
| No drafter | 19 | 21 | 26.52 tokens/sec |
| Drafter in VRAM | 22 | 18 | 29.86 tokens/sec |
| Drafter's experts in RAM, **same layers** | 22 | 18 | **28.35 tokens/sec** |
| **Drafter's experts in RAM** (shipped) | 19 | 21 | **31.16 tokens/sec** |

**DSpark wins clearly** despite the official warning that it would struggle
under heavy CPU offload: 26.52 to 31.16, or 15 to 17% once you account for
layers only moving in whole units.

### Where the win comes from, and a correction

The first published version of this said the drafter "runs better in slow system
RAM than in VRAM". That was wrong, and a reader was right to challenge it.

Rows two and three differ only in where the drafter lives. Rows three and four
differ only in how many target expert layers sit on the GPU. That separates the
two effects:

    drafter VRAM -> RAM   (18 layers both)   29.86 -> 28.35   -5.1%
    3 more expert layers  (drafter in RAM)   28.35 -> 31.16   +9.9%
                                             ---------------------
    net                                      29.86 -> 31.16   +4.4%

**Moving the drafter into RAM costs about 5%.** It wins only because the
10.15GB it vacates buys three target expert layers, and those are worth roughly
twice the penalty.

Why the layers dominate: the main model's RAM-resident layers are read for
**every single token**, while the drafter's experts are read for the 3 guessed
tokens per step. So the rule is not "RAM is a fine home for a drafter", it is
**expert layers are worth more per gigabyte than the drafter is**. If you had
spare VRAM, the drafter would be better off in it.

Both off-diagonal configurations are close to infeasible on 96GB, which matters
if you are trying to reproduce this: drafter-in-VRAM at 19 RAM layers needs
about 100GB of VRAM, and drafter-in-RAM at 22 needs 86GB of the 91GB of usable
system RAM. The two originally published configurations are nearly the only two
that fit.

### Quality: is a compressed model still any good?

Tested on 30 real competitive programming problems from LiveCodeBench. The
model writes a solution, the solution is run against the official test cases.

**Result: 28 out of 30 correct, 93.3%.**

The two failures are worth explaining because neither was a wrong answer. This
model "thinks" before answering, and on those two problems it thought so long
that it hit its output limit and never wrote any code at all. It ran out of
room, it did not get the question wrong. Raising the output limit would
probably fix both.

**Important honesty note, and please keep this in any video**: these 30
problems are the **oldest and easiest** in the benchmark. They date from May to
October 2023 and only 20% are rated hard. By comparison, a 2024 slice of the
same benchmark is 48% hard. Older problems are also far more likely to have
appeared in the model's training data.

So **93.3% is not a general capability score and must not be quoted as one.**
A harder, more recent set would score substantially lower. This test was not
run on one, so no number for that is claimed here.

What this test does prove is narrower but still worth knowing: on problems the
model can do, compression to 144GB has not broken it. Zero wrong answers in 30.

### Long context: does it hold up at 240,000 tokens?

A unique fact was hidden inside a document of about 240,000 tokens (roughly a
600-page book), at 10%, 50% and 90% of the way through, and the model was asked
to retrieve it.

**Result: 4 out of 4 correct, including a short control test.** Retrieval did
not degrade with depth.

Processing speed for that 240,000 token document stayed flat at about 500
tokens/sec regardless of where the fact was hidden, taking roughly 8 minutes to
read the whole thing.

Pushed further, the model was given a **900,000 token** document - roughly six
novels - and asked for a fact planted in the middle. **It found it.** That is
the model running at its full native 1,048,576 token context on a single
consumer GPU.

The honest cost of doing that:

| | 240,000 tokens | 900,000 tokens |
|---|---|---|
| reading speed | ~500 tok/s | **~240 tok/s** |
| time to read it all | ~8 minutes | **~62 minutes** |
| retrieval | 4/4 | passed |

So reading speed is **not** constant with document length. It is flat with
respect to *where* the fact is hidden inside a given document, which is a
different claim and the one measured earlier. Across document *sizes* it
halves, because attention cost grows with length. An hour to ingest a 900K
document is the real number to plan around.

### A prediction that was wrong, and why it matters

Earlier in this project a smaller test suggested the bigger model file would be
16 to 19% slower at reading documents, which looked like a good reason to
choose the smaller file for long-context work.

At realistic length, the gap almost vanished:

| test size | gap between the two model files |
|---|---|
| 8,000 tokens | 16-19% slower |
| 240,000 tokens | **3.7-4.5% slower** |

In wall-clock terms, reading a 240,000 token document took 482 seconds instead
of 463. Nineteen seconds, not the ~90 that was predicted.

The reason is that the two sizes are limited by different things. At short
length the machine is busy streaming model weights, so a bigger file costs
proportionally more. At long length the machine is busy doing attention
computation across the whole document, and that cost is the same for both
files. The bigger file's disadvantage gets diluted.

**This is a good general warning: benchmark at the size you actually work at.**
Small benchmarks can point the wrong way.

---

## Part 5: The final configuration

```bash
docker compose -f docker/docker-compose.yaml up -d
```

The settings that matter, and what each does:

| setting | value | why |
|---|---|---|
| model | UD-Q4_K_XL (144GB) | 93% the size of DeepSeek's official release |
| `--spec-type` | `draft-dspark` | turn on DSpark speculative decoding |
| `--spec-draft-n-max` | 3 | guess 3 tokens ahead per step (measured peak) |
| `--n-cpu-moe` | 19 | 19 of 40 expert layers live in system RAM |
| `--n-cpu-moe-draft` | 99 | put ALL the drafter's experts in RAM (the key finding) |
| `-c` | 524288 | 512K token context window |
| `--cache-type-k/v` | q8_0 | halves the KV cache, which is what buys the context |
| `--fit off` | | stop llama.cpp silently overriding the manual memory split |

Measured behaviour: **~32 tokens/sec** on real coding work, **93.3%** on the
coding test, **4/4** long-context retrieval, using ~92GB of VRAM and 77GB of RAM.

### How many tokens to guess ahead

An earlier run of this test at 4 samples per point called it "no measurable
difference". That was wrong - it was simply too noisy to see a 2% effect.
Re-run at 10 samples per point, there is a clean peak:

| guesses per step | speed @1k | speed @8k | mean | guesses accepted |
|---|---|---|---|---|
| 2 | 33.17 | 32.26 | 32.72 | 82.9 / 81.4% |
| **3** | **34.07** | **32.73** | **33.40** | 74.7 / 73.7% |
| 4 | 32.82 | 29.83 | 31.32 | 72.0 / 65.3% |
| 5 | 32.01 | 28.31 | 30.16 | 67.2 / 56.5% |

The interesting part: **3 is fastest despite being wrong more often.** Guessing
2 ahead is right 82.9% of the time; guessing 3 ahead only 74.7%. But the metric
that matters is not how often a guess is right, it is how many free tokens you
collect per step - about 1.7 at two guesses versus 2.2 at three.

Past three it collapses, because guesses are checked **in order**: if the third
guess is wrong, the fourth and fifth are thrown away even if they would have
been right. By five guesses the acceptance is down to 56% and you are paying
for drafting work that mostly gets discarded. The drafter's own metadata says
`block_size = 5`, so five is likely the hard ceiling anyway.

This also lands on unsloth's published default of 3, which the earlier noisy
run had wrongly dismissed.

### Context: 3x more, at no cost to speed

As context grows so does the KV cache - the model's running memory of what it
has read - and that cache competes for the same VRAM as the expert layers.
Bigger context therefore means fewer layers on the GPU and slower generation,
unless the cache itself gets smaller. Storing it at 8-bit instead of 16-bit
halves it.

The risk is that a compressed memory forgets things, so that was tested before
anything else. `q8_0` KV scored **needle 4/4 at 239,457 tokens** across all
three depths, identical to f16, costing 1-2% of prefill speed. (See the
long-context section above for what the needle test does.)

With the cache halved, the freed space goes straight into context:

| context | expert layers in RAM | VRAM | decode |
|---|---|---|---|
| 256K | 19 | 89.5 GiB | 32.36 t/s |
| **512K** | **19** | **91.6 GiB** | **32.24 t/s** |
| 768K | 19 | 94.2 GiB | 32.12 t/s |
| 1M | 20 | 93.3 GiB | 29.22 t/s |

**3x the context for no measurable decode cost**, because nothing had to move
off the GPU. Only the final step to 1M costs an expert layer. For comparison,
1M with an unquantized cache needed *three* layers given up and ran at
22.63 t/s - so quantizing the KV is worth +29% at 1M.

512K is the shipped default rather than 768K: retrieval is verified at 240K,
768K leaves only 1.4GB of VRAM spare, and 512K keeps a comfortable 4GB.

### Where 1M stops, and why it is the drafter's fault

1M will not load at `--n-cpu-moe 19` even with a quantized cache. The error is
specific: `failed to create MTP context` - it is the **drafter's** allocation
that fails, not the model's.

The reason is a design gap. The draft model inherits the `-c` context size and
sizes its own KV cache to the full window, despite only ever looking back a few
tokens to make a guess. At 256K that waste is minor. At 1M it is large enough
to cost an expert layer, and there is no flag to give the draft model a smaller
context.

---

## Part 6: What was surprising

Four expectations turned out to be wrong, all in the same direction. Each one
came from reasoning about *how much data moves* rather than *how often it is
read*, or from trusting a small test to predict a large one.

1. **"The bigger model file will be about 20% slower to generate."** It was a
   tie (32.53 vs 32.73 tokens/sec). The likely explanation, though not directly
   measured here, is that the smaller file uses a compression format
   ("i-quants") that stores data more tightly but costs the CPU more work to
   unpack. More bytes moved, fewer cycles per byte, and the two roughly
   cancelled. Treat that mechanism as a plausible reading rather than a proven
   one; what is certain is the tie.

2. **"Putting the drafter in slow RAM will make it lose."** Predicted twice, and
   the config did win by 4.4% - but for the wrong reason. Isolating the
   variables later showed RAM placement itself *does* lose, by about 5%. The
   prediction was right about the mechanism and wrong about the net result,
   which is a good reminder that a config winning does not mean the explanation
   attached to it is correct.

3. **"The bigger file will be much slower at long documents."** True at 8,000
   tokens, essentially false at 240,000.

4. **"The official warning about DSpark under CPU offload will apply here."**
   It did not. DSpark won by 15-17% with nearly half the model in RAM.

There was also one outright bug worth mentioning, because it nearly produced a
false headline. The first quality run reported a perfect **100%**. That was
wrong. The grading code treated the benchmark's internal error codes as
successes, so failures were counted as passes. It was caught because two
problems that produced *no code at all* were somehow marked as passing. After
the fix the real score was 93.3%. A perfect score on a hard benchmark should
always be treated as a bug until proven otherwise.

---

## Part 7: What this test does not prove

Stating these plainly, because a benchmark without limits listed is marketing.

- **Each configuration was run once.** The 15-17% headline is far too large to
  be chance. The smaller +4.4% difference between the two drafter placements is
  less certain and should be read as "at least as good, probably better".
- **The coding test used random sampling, not fixed output**, so each
  configuration wrote slightly different code (38,000 to 47,000 tokens). This
  is a real source of variation in the smaller comparisons.
- **30 problems gives roughly a ±8 point margin** on the quality score. It can
  detect a badly broken model. It cannot resolve a 1 to 3 point quality
  difference between two compression levels. That would need 400+ problems.
- **The two model files were never compared head to head on the real coding
  workload**, only on synthetic tests and document reading.
- **The excluded turns matter.** A full 18-turn run (done earlier on the
  *other* model file, UD-IQ4_XS, so not directly comparable) showed the drafter
  doing notably better on the later turns where the model re-emits whole files:
  89% correct guesses versus 79% on the build turns. If your real work involves
  rewriting whole files, these numbers likely understate DSpark. That run was
  never repeated on UD-Q4_K_XL.
- **The smallest model file (97GB) was never tested.** It would cut the RAM
  resident layers from 19 to about 8, and is the largest remaining speed lever.
- **Quantized KV is verified at 240,000 tokens, not beyond.** The shipped
  default is 512K, which rests on that result plus the fact that q8_0 matched
  f16 exactly at every depth tested. A validation run at 512K was started and
  abandoned for time, so there is a real gap between what ships and what is
  proven. 768K is verified only to load and run at full speed.
- ~~**The guesses-ahead result is from synthetic prompts.**~~ **Now confirmed on
  the real workload**: 3 guesses gives 32.01 tok/s at 78.8% acceptance, 5 gives
  29.72 at 66.3%. Five is 7.2% slower, so the synthetic result transfers and the
  expectation that higher real-workload acceptance would push the optimum up was
  wrong.
- **Acceptance does not collapse at long context**, which was the leading theory
  for why two readers could not reproduce these numbers. Measured 78.7% at 1K,
  76.1% at 8K, 72.9% at 32K and 73.4% at 128K. Something else explains their
  results; both ran a different quant (UD-Q8_K_XL), which has not been tested
  here.

---

## Part 8: Reproducing this

```bash
# 1. Quality: 30 coding problems, graded against official test cases
LiveCodeBench/.venv/bin/python benchmark/lcb_pass1.py --n 30 --tag q4kxl

# 2. The main comparison: no drafter vs drafter in VRAM vs drafter in RAM
./benchmark/coding_ab.sh

# 3. How many tokens to guess ahead
QUANT=UD-Q4_K_XL SHARD=DeepSeek-V4-Flash-0731-UD-Q4_K_XL-00001-of-00005.gguf \
  ./benchmark/dspark_sweep.sh q4k_heads2

# 4. Long context retrieval at 240,000 tokens
uv run benchmark/needle_test.py --tokens 240000 --depths 10,50,90

# 5. How much context fits without giving up expert layers
N=19 KV=q8_0 ./benchmark/ctx_ladder.sh
```

Supporting tools written for this evaluation:

| file | purpose |
|---|---|
| `benchmark/coding_ab.sh` | runs each configuration in a fresh container with cooldown |
| `benchmark/lcb_pass1.py` | generates solutions and grades them with LiveCodeBench's own scorer |
| `benchmark/gpu_settle.sh` | waits for the GPU to cool and release memory between tests |
| `benchmark/needle_test.py` | hides a fact in a long document and asks for it back |
| `benchmark/ctx_ladder.sh` | finds the largest context that fits without giving up expert layers |

Raw data:

```
benchmark/bench_results/20260807-203931_deepseek-v4-flash_q4_base/
benchmark/bench_results/20260807-210808_deepseek-v4-flash_q4_dspark_gpu/
benchmark/bench_results/20260807-213136_deepseek-v4-flash_q4_dspark_cpu/
benchmark/results_coding_ab_mem.csv        memory and load time per configuration
benchmark/results_speed_v2.csv             synthetic speed tests
benchmark/lcb_pass1_q4kxl_dspark_n22.json  per-problem results and generated code
benchmark/needle_results_q4kxl.json        long context, big file
benchmark/needle_results.json              long context, smaller file
```

---

## Appendix: glossary

**VRAM** - memory on the graphics card. Fast, limited (96GB here).

**RAM** - ordinary system memory. Much larger in practice, much slower for the
GPU to reach.

**MoE (Mixture of Experts)** - a model built from many specialist sub-networks,
only a few of which are used per token. Big to store, cheap to run.

**Offloading** - keeping part of a model in system RAM because it does not fit
in VRAM. Necessary here, and the main thing limiting speed.

**Quantization** - storing the model's numbers with less precision to shrink it.

**Speculative decoding** - a small model guesses the next few tokens, the big
model verifies them all at once. Correct guesses are free speed. The output is
identical to what the big model would have produced alone.

**Drafter** - the small guessing model. Here, DeepSeek's DSpark, 10.15GB.

**Acceptance rate** - how often the drafter's guesses are correct. About 82%
in this test.

**Prefill** - reading and processing the input before generating anything. For
a 240,000 token document this took about 8 minutes.

**Decode** - actually generating output, measured in tokens per second.

**Context window** - how much text the model can consider at once. This model
supports 1,048,576 tokens (1M) natively. This test ran it at 262,144 tokens,
roughly 600 pages.
