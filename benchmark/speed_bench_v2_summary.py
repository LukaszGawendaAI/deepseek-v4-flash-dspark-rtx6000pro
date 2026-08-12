# /// script
# requires-python = ">=3.12"
# ///
"""Cross-config summary tables for speed bench v2.

Reads benchmark/results_speed_v2.csv (written by speed_bench_v2.py, one run
per server config) and prints README-ready markdown:

  Table 1  prefill tok/s + TTFT vs prompt length, per config
  Table 2  decode tok/s (+ draft acceptance) vs prompt length, per config

For each (tag, length) the LATEST run in the CSV wins, so re-running a
config simply refreshes its column.

Usage:
    uv run benchmark/speed_bench_v2_summary.py
    uv run benchmark/speed_bench_v2_summary.py --tags base,dflash,mtp
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS_CSV = SCRIPT_DIR / "results_speed_v2.csv"

TAG_ORDER = ["base", "dflash", "mtp", "dflash_ngram"]
TAG_LABELS = {
    "base": "base",
    "dflash": "DFlash",
    "mtp": "MTP",
    "dflash_ngram": "DFlash+ngram",
}


def load_latest() -> dict[tuple[str, int], dict]:
    if not RESULTS_CSV.exists():
        raise SystemExit(f"{RESULTS_CSV} not found - run speed_bench_v2.py first.")
    latest: dict[tuple[str, int], dict] = {}
    with RESULTS_CSV.open() as f:
        for row in csv.DictReader(f):
            key = (row["tag"], int(row["length"]))
            # rows are appended chronologically, so later rows overwrite
            latest[key] = row
    return latest


def fnum(value: str | None, digits: int = 0) -> str:
    if value in (None, "", "None"):
        return "-"
    try:
        v = float(value)
    except ValueError:
        return "-"
    return f"{v:,.{digits}f}"


def ratio(a: str | None, b: str | None) -> str:
    try:
        return f"{float(a) / float(b):.2f}x"
    except (TypeError, ValueError, ZeroDivisionError):
        return "-"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tags", default=None,
                        help="Comma-separated tag subset/order (default: all found).")
    args = parser.parse_args()

    latest = load_latest()
    found_tags = {tag for tag, _ in latest}
    if args.tags:
        tags = [t for t in args.tags.split(",") if t in found_tags]
    else:
        tags = [t for t in TAG_ORDER if t in found_tags]
        tags += sorted(found_tags - set(tags))  # unknown tags at the end
    if not tags:
        raise SystemExit("No matching tags in the CSV.")
    lengths = sorted({length for _, length in latest})

    def cell(tag: str, length: int) -> dict | None:
        return latest.get((tag, length))

    labels = [TAG_LABELS.get(t, t) for t in tags]

    print("### Prefill (prompt processing) vs prompt length\n")
    header = ["Prompt tokens"] + [f"{l} pp tok/s" for l in labels]
    if "base" in tags:
        header += [f"{TAG_LABELS.get(t, t)} vs base" for t in tags if t != "base"]
    header += [f"{l} TTFT" for l in labels]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for length in lengths:
        row = [f"{length:,}"]
        for tag in tags:
            c = cell(tag, length)
            row.append(fnum(c["pp_tps_med"]) if c else "-")
        if "base" in tags:
            base = cell("base", length)
            for tag in tags:
                if tag == "base":
                    continue
                c = cell(tag, length)
                row.append(ratio(c["pp_tps_med"], base["pp_tps_med"]) if c and base else "-")
        for tag in tags:
            c = cell(tag, length)
            if c and c.get("ttft_ms_med") not in (None, "", "None"):
                row.append(f"{float(c['ttft_ms_med']) / 1000:.2f} s")
            else:
                row.append("-")
        print("| " + " | ".join(row) + " |")

    print("\n### Decode at depth (after prefill) \n")
    header = ["Prompt tokens"] + [f"{l} tg tok/s" for l in labels]
    header += [f"{l} accept" for l in labels if l != "base"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for length in lengths:
        row = [f"{length:,}"]
        for tag in tags:
            c = cell(tag, length)
            row.append(fnum(c["tg_tps_med"], 1) if c else "-")
        for tag in tags:
            if tag == "base":
                continue
            c = cell(tag, length)
            acc = c.get("accept_pct") if c else None
            row.append(f"{acc}%" if acc not in (None, "", "None") else "-")
        print("| " + " | ".join(row) + " |")

    print(
        "\nNotes: pp tok/s = median server-side `prompt_per_second`; TTFT = median "
        "`prompt_ms`. Prompts are real LiveCodeBench problems packed to the exact "
        "token count; tg tok/s = median `predicted_per_second` while the model "
        "writes a fresh Python solution to the final problem (real generation, "
        "not prompt continuation), early-stopped generations excluded. MTP uses "
        "a different target GGUF (Qwen3.6-27B-MTP) than the baseline, so its "
        "numbers are not a pure apples-to-apples delta."
    )
    missing = [t for t in TAG_ORDER if t not in found_tags]
    if missing:
        print(f"Configs not yet benchmarked: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
