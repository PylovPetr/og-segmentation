#!/usr/bin/env python3
"""Compare the numbers in a freshly produced summary.md with a reference summary.md.

Usage:
    python scripts/compare_summary.py NEW_summary.md REFERENCE_summary.md [--rtol 1e-6] [--atol 1e-9]
                                      [--skip-time]

Both files are Markdown reports written by the experiment scripts. Every table row is matched
by its first two cells (row label), and all numbers in the row are compared in order.
Decimal commas are accepted. Columns with run times can be ignored with --skip-time, because
wall-clock times are machine dependent. Exit code 0 means that all compared numbers agree.
"""
import argparse
import re
import sys

NUM = re.compile(r"[-+−]?\d+(?:[.,]\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
TIME_HINTS = ("время", "time", ", с", " с |", "мкс", "ускорение", "speed", "t sl", "t ml", "t(p")


def parse(path):
    rows = {}
    header = None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue
        if header is None:
            header = cells
            continue
        key = " | ".join(cells[:2])
        values = []
        for j, cell in enumerate(cells[2:], start=2):
            col = header[j].lower() if j < len(header) else ""
            for m in NUM.findall(cell):
                values.append((col, float(m.replace(",", ".").replace("−", "-"))))
        rows.setdefault(key, []).append(values)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new")
    ap.add_argument("ref")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-9)
    ap.add_argument("--skip-time", action="store_true")
    a = ap.parse_args()
    new, ref = parse(a.new), parse(a.ref)
    bad = compared = 0
    for key, ref_rows in ref.items():
        if key not in new:
            print(f"MISSING row: {key}")
            bad += 1
            continue
        for rr, nr in zip(ref_rows, new[key]):
            for (col, x), (_, y) in zip(rr, nr):
                if a.skip_time and any(h in col for h in TIME_HINTS):
                    continue
                compared += 1
                if abs(x - y) > a.atol + a.rtol * abs(x):
                    bad += 1
                    print(f"DIFF [{key}] column '{col}': reference {x:g}, new {y:g}")
    print(f"compared {compared} numbers, {bad} differences")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
