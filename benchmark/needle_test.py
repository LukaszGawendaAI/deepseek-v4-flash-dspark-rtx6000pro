#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx>=0.27"]
# ///
"""Needle-in-a-haystack retrieval test for long context.

Motivation: the speed sweeps in this folder measure throughput only. A common
claim about DeepSeek-V4-Flash is that quantization "destroys its long context
managing ability" while the full-precision model handles 250K+ well. That is a
QUALITY claim, and nothing in the speed benches can confirm or refute it.

This plants a unique fact at a given depth in a long filler document and asks
the model to retrieve it. A quant that has lost long-context ability typically
fails at depth (especially mid-document) while still passing at short context,
so the short-context control run is what makes a failure interpretable.

Filler is deliberately non-repetitive log lines: repeated text would be
trivially compressible and would also inflate n-gram/speculative accept rates,
making the run unrepresentative.

Usage (server must already be running, one at a time):
  uv run benchmark/needle_test.py --url http://localhost:8000
  uv run benchmark/needle_test.py --tokens 240000 --depths 10,50,90
  uv run benchmark/needle_test.py --control          # 8K control run only
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import httpx

NEEDLE_FACT = "The access code for the Zurich vault is PLUM-7741-QX."
NEEDLE_ANSWER = "PLUM-7741-QX"
NEEDLE_QUESTION = (
    "What is the access code for the Zurich vault? "
    "Answer with the code only, nothing else."
)

SUBSYSTEMS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
EVENTS = [
    "system check nominal", "cache warm complete", "heartbeat received",
    "index rebuilt", "checkpoint written", "replica synced",
    "quota recalculated", "session reaped", "metrics flushed",
    "config reloaded", "lease renewed", "compaction finished",
]


def filler_line(i: int, rng: random.Random) -> str:
    return (
        f"Entry {i:07d}: {rng.choice(EVENTS)}, subsystem {rng.choice(SUBSYSTEMS)}, "
        f"latency {rng.randint(1, 999)}ms, region r{rng.randint(1, 9)}."
    )


def count_tokens(client: httpx.Client, base: str, text: str) -> int:
    """Exact token count from llama.cpp's own tokenizer."""
    r = client.post(f"{base}/tokenize", json={"content": text}, timeout=600.0)
    r.raise_for_status()
    return len(r.json().get("tokens", []))


def build_haystack(client, base, target_tokens: int, seed: int = 7) -> list[str]:
    """Grow filler lines until the document hits target_tokens.

    Calibrates tokens-per-line on a sample instead of assuming, since the
    tokenizer is model specific.
    """
    rng = random.Random(seed)
    sample = "\n".join(filler_line(i, rng) for i in range(200))
    per_line = count_tokens(client, base, sample) / 200
    n_lines = int(target_tokens / per_line)
    rng = random.Random(seed)
    return [filler_line(i, rng) for i in range(n_lines)]


def run_probe(client, base, model, lines, depth_pct, max_tokens):
    """Insert the needle at depth_pct and ask for it back."""
    idx = int(len(lines) * depth_pct / 100)
    doc = "\n".join(lines[:idx] + [NEEDLE_FACT] + lines[idx:])
    prompt = (
        "Below is a long system log. Read it carefully, then answer the "
        "question that follows.\n\n<log>\n" + doc + "\n</log>\n\n" + NEEDLE_QUESTION
    )

    t0 = time.time()
    r = client.post(
        f"{base}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "cache_prompt": False,  # force a real prefill every probe
        },
        timeout=7200.0,
    )
    elapsed = time.time() - t0
    r.raise_for_status()
    d = r.json()

    msg = d["choices"][0]["message"]
    # Thinking models put the chain of thought in reasoning_content and can
    # exhaust max_tokens before emitting any content - check both, or a pass
    # gets scored as a failure.
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    usage = d.get("usage", {}) or {}
    timings = d.get("timings", {}) or {}

    return {
        "depth_pct": depth_pct,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "found_in_content": NEEDLE_ANSWER in content,
        "found_in_reasoning": NEEDLE_ANSWER in reasoning,
        "passed": NEEDLE_ANSWER in content,
        "finish_reason": d["choices"][0].get("finish_reason"),
        "answer": content[:200],
        "reasoning_chars": len(reasoning),
        "prefill_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "wall_s": round(elapsed, 1),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--model", default=None, help="default: first model the server reports")
    p.add_argument("--tokens", type=int, default=240000,
                   help="haystack size; keep below the server's -c minus answer room")
    p.add_argument("--depths", default="10,50,90")
    p.add_argument("--max-tokens", type=int, default=2048,
                   help="generous by default: a thinking model needs room to "
                        "reason before it can emit the answer")
    p.add_argument("--control", action="store_true",
                   help="run only an 8K control (is retrieval fine at short ctx?)")
    p.add_argument("--out", default="benchmark/needle_results.json")
    args = p.parse_args()

    base = args.url.rstrip("/")
    client = httpx.Client()

    model = args.model
    if not model:
        data = client.get(f"{base}/v1/models", timeout=10.0).json().get("data") or []
        model = data[0]["id"]
    print(f"server {base}  model {model}")

    results = []
    depths = [int(x) for x in args.depths.split(",") if x.strip()]

    # Control first: cheap, and a failure here means the run tells you nothing
    # about long context - it means the probe itself is broken.
    print("\n== control: 8K context ==")
    ctrl_lines = build_haystack(client, base, 8000)
    r = run_probe(client, base, model, ctrl_lines, 50, args.max_tokens)
    r["ctx_target"] = 8000
    results.append(r)
    print(f"  depth 50%  ctx {r['prompt_tokens']}  "
          f"{'PASS' if r['passed'] else 'FAIL'}  {r['wall_s']}s  -> {r['answer'][:60]!r}")

    if not args.control:
        print(f"\n== long: {args.tokens} tokens ==")
        lines = build_haystack(client, base, args.tokens)
        for d in depths:
            r = run_probe(client, base, model, lines, d, args.max_tokens)
            r["ctx_target"] = args.tokens
            results.append(r)
            print(f"  depth {d:>2}%  ctx {r['prompt_tokens']}  "
                  f"{'PASS' if r['passed'] else 'FAIL'}  "
                  f"prefill {r['prefill_tps']} t/s  {r['wall_s']}s  "
                  f"-> {r['answer'][:60]!r}")

    out = pathlib.Path(args.out)
    out.write_text(json.dumps({"server": base, "model": model, "results": results}, indent=2))
    passed = sum(1 for r in results if r["passed"])
    print(f"\n{passed}/{len(results)} passed -> {out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
