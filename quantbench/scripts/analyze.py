#!/usr/bin/env python3
"""Summarize quantbench CSV benchmark output into a Markdown report."""

from __future__ import annotations

import argparse
import csv
import sys
from typing import TextIO


def format_report(stream: TextIO) -> str:
    reader = csv.DictReader(stream)
    rows = list(reader)
    if not rows:
        return "No benchmark rows found."

    lines = [
        "# Quantization Benchmark Summary",
        "",
        "| Elements | Format | Memory (KB) | Compression | RMSE | Cosine Sim | Dot Rel Error | Dot Latency (ms) |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        kb = int(row["bytes"]) / 1024.0
        lines.append(
            f"| {int(row['elements']):,} | {row['format']} | {kb:,.2f} | "
            f"{float(row['compression_ratio']):.2f}x | {float(row['rmse']):.6f} | "
            f"{float(row['cosine_similarity']):.6f} | {float(row['dot_rel_error']):.5f} | "
            f"{float(row['dot_ms']):.4f} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_file",
        nargs="?",
        help="Path to CSV output from `quantbench --csv` (defaults to stdin).",
    )
    args = parser.parse_args()

    if args.csv_file:
        with open(args.csv_file, "r", encoding="utf-8") as fh:
            print(format_report(fh))
    else:
        print(format_report(sys.stdin))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
