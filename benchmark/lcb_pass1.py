#!/usr/bin/env python3
"""pass@1 on the extracted LiveCodeBench set, against a local llama.cpp server.

Why this exists rather than the official runner or aiperf:

- aiperf's `--accuracy-benchmark lcb_codegeneration` reports a FALSE 0% pass@1
  on full profile runs. Its own grader scores the same code 1.0 in isolation,
  so the bug is in aiperf's streamed-capture -> grader path. Do not use it for
  coding accuracy.
- The official `lcb_runner.runner.main` subsets only by DATE WINDOW - it has no
  question-id filter - so it cannot reproduce the exact set already extracted in
  benchmark/data/lcb_release_v5_first100.inputs.json.

So: replay those extracted prompts verbatim, then grade with LiveCodeBench's
OWN extractor and metrics. Nothing about scoring is hand-rolled here.

The extracted file carries prompts but no test cases, so test cases are pulled
from the `code_generation_lite` dataset and matched by question_id (each entry's
session_id is `q<idx>_<question_id>`, so the mapping is explicit, not positional).

Must run with LiveCodeBench's venv - it has `datasets 3.6.0` (5.x dropped the
script-based loading this dataset needs) and the `lcb_runner` package:

  LiveCodeBench/.venv/bin/python benchmark/lcb_pass1.py --n 30

Stdlib-only for HTTP so it adds no dependency to that venv.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import urllib.request

REPO = pathlib.Path(__file__).resolve().parent.parent
LCB = REPO / "LiveCodeBench"
sys.path.insert(0, str(LCB))

from lcb_runner.benchmarks.code_generation import load_code_generation_dataset  # noqa: E402
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics  # noqa: E402
from lcb_runner.lm_styles import LMStyle  # noqa: E402
from lcb_runner.utils.extraction_utils import extract_code  # noqa: E402



def _passed(detail: dict, idx: int) -> bool:
    """Read one problem's pass@1 from LCB's detail dict.

    Keys are ints in-process but become strings after a JSON round-trip, so a
    re-grade of a saved file sees the other type. Accept both.
    """
    v = detail.get(idx, detail.get(str(idx)))
    return v == 1.0


def server_model(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def generate(base_url: str, payload: dict, label: str) -> dict:
    """Stream one completion. Returns content, reasoning and timings.

    A thinking model can spend a long budget in `reasoning_content` before it
    emits any `content`; both are collected so an answer is never scored as
    empty just because the visible text arrived late.
    """
    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json"},
    )
    content, reasoning, timings = [], [], {}
    finish_reason = None
    n = 0
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                    n += 1
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                    n += 1
            if n % 200 == 0:
                el = time.time() - t0
                print(f"\r  {label} {n} tok  {n/max(el,1e-9):.1f} t/s", end="", flush=True)
    el = time.time() - t0
    print(f"\r  {label} {n} tok  {n/max(el,1e-9):.1f} t/s  {el:.0f}s" + " " * 12)
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "timings": timings,
        "wall_s": round(el, 1),
        # "length" means the token budget ran out mid-generation. On a thinking
        # model that usually means it never reached the code block, which is a
        # budget failure rather than a wrong answer - worth separating in the
        # writeup, since raising max_completion_tokens would fix it.
        "finish_reason": finish_reason,
        "tokens": n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=30, help="how many problems (from the top)")
    ap.add_argument("--data", default=str(REPO / "benchmark/data/lcb_release_v5_first100.inputs.json"))
    ap.add_argument("--release", default="release_v5")
    ap.add_argument("--tag", default="q4kxl")
    ap.add_argument("--timeout", type=int, default=6, help="per-test-case timeout for grading")
    ap.add_argument("--num-process-evaluate", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--regrade", default=None,
                    help="re-grade a previous run's saved generations instead of "
                         "generating again (grading is seconds, generation is ~an hour)")
    args = ap.parse_args()

    if args.regrade:
        prev = json.loads(pathlib.Path(args.regrade).read_text())
        rows = prev["results"]
        print(f"re-grading {len(rows)} saved generations from {args.regrade}")
        problems = {p.question_id: p for p in load_code_generation_dataset(args.release)}
        samples = [problems[r["question_id"]].get_evaluation_sample() for r in rows]
        metrics, _res, _meta = codegen_metrics(
            samples, [[r["code"]] for r in rows], k_list=[1],
            num_process_evaluate=args.num_process_evaluate, timeout=args.timeout,
        )
        detail = metrics["detail"]["pass@1"]
        for idx, r in enumerate(rows):
            r["passed"] = _passed(detail, idx)
        passed = sum(r["passed"] for r in rows)
        prev["pass1_pct"] = round(100.0 * passed / len(rows), 1)
        prev["lcb_metrics"] = metrics
        out = pathlib.Path(args.out or args.regrade)
        out.write_text(json.dumps(prev, indent=2))
        print(f"pass@1: {passed}/{len(rows)} = {prev['pass1_pct']}%")
        for r in rows:
            if not r["passed"]:
                why = "hit token budget, no code emitted" if r.get("empty_code") else "wrong answer"
                print(f"  FAIL {r['question_id']}  ({why})")
        print(f"saved -> {out}")
        return 0

    base = args.url.rstrip("/")
    model = server_model(base)
    print(f"server {base}  model {model}")

    blob = json.loads(pathlib.Path(args.data).read_text())
    entries = [e for e in blob["data"] if not e["session_id"].startswith("warmup_")]
    entries = entries[: args.n]
    # session_id is "q<idx>_<question_id>" - split once past the index so ids
    # containing underscores (e.g. 1873_A) survive intact.
    qids = [e["session_id"].split("_", 1)[1] for e in entries]
    print(f"{len(entries)} problems: {', '.join(qids[:5])}{' ...' if len(qids) > 5 else ''}")

    print(f"loading {args.release} dataset for test cases...")
    problems = {p.question_id: p for p in load_code_generation_dataset(args.release)}
    missing = [q for q in qids if q not in problems]
    if missing:
        print(f"ERROR: {len(missing)} question_ids not in {args.release}: {missing[:5]}")
        return 2

    rows = []
    for i, (entry, qid) in enumerate(zip(entries, qids), 1):
        payload = dict(entry["payloads"][0])
        payload["model"] = model      # alias changes with the compose file
        payload["stream"] = True
        gen = generate(base, payload, f"[{i}/{len(entries)}] {qid}")
        code = extract_code(gen["content"], LMStyle.OpenAIChat)
        rows.append({
            "question_id": qid,
            "code": code,
            "content": gen["content"],
            "reasoning_chars": len(gen["reasoning"]),
            "wall_s": gen["wall_s"],
            "decode_tps": (gen["timings"] or {}).get("predicted_per_second"),
            "accept_pct": (
                round(100.0 * gen["timings"]["draft_n_accepted"] / gen["timings"]["draft_n"], 1)
                if (gen["timings"] or {}).get("draft_n") else None
            ),
            "empty_code": not code.strip(),
            "finish_reason": gen["finish_reason"],
            "truncated": gen["finish_reason"] == "length",
            "tokens": gen["tokens"],
        })

    n_empty = sum(r["empty_code"] for r in rows)
    if n_empty:
        # Not automatically a model failure: extract_code needs fenced code, so
        # a truncated generation (budget spent reasoning) also lands here.
        print(f"WARNING: {n_empty}/{len(rows)} produced no extractable code block")

    print("grading with LiveCodeBench codegen_metrics...")
    samples = [problems[r["question_id"]].get_evaluation_sample() for r in rows]
    generations = [[r["code"]] for r in rows]
    metrics, results, _meta = codegen_metrics(
        samples, generations, k_list=[1],
        num_process_evaluate=args.num_process_evaluate, timeout=args.timeout,
    )

    # Take pass/fail from LCB's OWN aggregation, not from `results`.
    # `results[idx]` holds raw per-test-case status codes where -1 is "wrong
    # answer" and -2 is "error" - so bool(results[idx][0][0]) is True for
    # FAILURES too, and reading it directly scores everything as passed.
    detail = metrics["detail"]["pass@1"]
    for idx, r in enumerate(rows):
        r["passed"] = _passed(detail, idx)

    passed = sum(r["passed"] for r in rows)
    pass1 = 100.0 * passed / len(rows)

    out = pathlib.Path(args.out or REPO / f"benchmark/lcb_pass1_{args.tag}.json")
    out.write_text(json.dumps({
        "server": base, "model": model, "tag": args.tag,
        "release": args.release, "n": len(rows),
        "pass1_pct": round(pass1, 1),
        "lcb_metrics": metrics,
        "results": rows,
    }, indent=2))

    n_trunc = sum(1 for r in rows if r.get("truncated") and not r["passed"])
    print()
    print(f"pass@1: {passed}/{len(rows)} = {pass1:.1f}%")
    if n_trunc:
        print(f"  of {len(rows)-passed} failures, {n_trunc} hit the token budget "
              f"mid-reasoning and never emitted code (raise max_completion_tokens "
              f"to separate 'ran out of room' from 'got it wrong')")
    print(f"  (n={len(rows)} -> standard error roughly +/-{100*(pass1/100*(1-pass1/100)/len(rows))**0.5:.0f} points;")
    print("   this is a degradation smoke test, not a quant comparison)")
    print(f"saved -> {out}")
    for r in rows:
        if not r["passed"]:
            print(f"  FAIL {r['question_id']}"
                  f"{'  (no code extracted)' if r['empty_code'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
