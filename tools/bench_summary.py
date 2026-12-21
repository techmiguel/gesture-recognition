"""Summarize serial logs of the inference firmware into the on-device table.

Reads the [BOOT], [T] and [BENCH] lines that esp32s3_inference.ino prints and
writes one Markdown row per log: inference count, median and maximum of the
preprocessing and Invoke() times, tensor arena used, the lowest free internal
heap seen, free PSRAM, the effective sample rate and, with the sliding-window
firmware, the IMU samples lost because inference fell behind (dropped=).

    python tools/bench_summary.py bench_float32.log bench_int8.log
    python tools/bench_summary.py bench_*.log --out server_python_capture_data/results/on_device_bench.md
"""
import argparse
import re
import statistics
import sys
from pathlib import Path

KV = re.compile(r"(\w+)=([\w.]+)")


def fields(line):
    return {k: v for k, v in KV.findall(line)}


def summarize(path):
    boot, t_lines, bench = None, [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("[BOOT]"):
            boot, t_lines, bench = fields(line), [], []  # a reset starts a new run
        elif line.startswith("[T]"):
            t_lines.append(fields(line))
        elif line.startswith("[BENCH]"):
            bench.append(fields(line))
    if boot is None or not t_lines:
        raise SystemExit(f"{path}: no [BOOT] line followed by [T] lines; is this a log of the bench firmware?")

    invoke = [int(t["invoke_us"]) for t in t_lines]
    pre = [int(t["pre_us"]) for t in t_lines]
    # the first window starts before the sketch has settled; skip it for the rate
    windows = [int(t["window_us"]) for t in t_lines[1:]] or [int(t_lines[0]["window_us"])]
    mem = bench or [boot]
    return {
        "log": Path(path).name,
        "model": boot["model"],
        "model_kb": int(boot["model_bytes"]) / 1024,
        "n": len(t_lines),
        "invoke_med_ms": statistics.median(invoke) / 1000,
        "invoke_max_ms": max(invoke) / 1000,
        "pre_med_ms": statistics.median(pre) / 1000,
        "pre_max_ms": max(pre) / 1000,
        "arena_kb": int(boot["arena_used"]) / 1024,
        "arena_size_kb": int(boot["arena_size"]) / 1024,
        "heap_int_min_kb": min(int(m["heap_int_min"]) for m in mem) / 1024,
        "psram_free_kb": min(int(m["psram_free"]) for m in mem) / 1024,
        "stack_free_b": min(int(m["stack_free"]) for m in mem),
        "sample_hz": 99 / (statistics.median(windows) / 1e6),
        # cumulative counter in [BENCH]; absent in logs of the old firmware
        "dropped": max((int(m["dropped"]) for m in bench if "dropped" in m), default=None),
    }


HEADER = (
    "| Model | Size | Inferences | Invoke median / max | Preprocess median / max "
    "| Arena used (of allocated) | Min free internal heap | Free PSRAM | Loop stack free | Sample rate "
    "| Samples dropped | Log |\n"
    "|---|---|---|---|---|---|---|---|---|---|---|---|"
)


def row(s):
    return (f"| {s['model']} | {s['model_kb']:.1f} KB | {s['n']} "
            f"| {s['invoke_med_ms']:.2f} / {s['invoke_max_ms']:.2f} ms "
            f"| {s['pre_med_ms']:.2f} / {s['pre_max_ms']:.2f} ms "
            f"| {s['arena_kb']:.1f} KB ({s['arena_size_kb']:.0f} KB) "
            f"| {s['heap_int_min_kb']:.1f} KB | {s['psram_free_kb']:.0f} KB "
            f"| {s['stack_free_b']} B | {s['sample_hz']:.1f} Hz "
            f"| {'–' if s['dropped'] is None else s['dropped']} | `{s['log']}` |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", help="also write the table to this Markdown file")
    args = ap.parse_args(argv)
    table = "\n".join([HEADER] + [row(summarize(p)) for p in args.logs])
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
    return table


if __name__ == "__main__":
    main(sys.argv[1:])
