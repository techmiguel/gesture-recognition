"""Record the inference firmware's serial output to a file for a fixed time.

Opening the port resets the ESP32-S3, so the log starts with the [BOOT] line.

    python tools/serial_log.py --port COM3 --seconds 300 --out bench_float32.log
"""
import argparse
import sys
import time

import serial


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    end = time.monotonic() + args.seconds
    lines = 0
    with serial.Serial(args.port, args.baud, timeout=1) as port, \
            open(args.out, "w", encoding="utf-8") as out:
        while time.monotonic() < end:
            raw = port.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").rstrip()
            out.write(line + "\n")
            lines += 1
            if line.startswith(("[BOOT]", "[BENCH]", "ERROR")):
                print(line)
            left = int(end - time.monotonic())
            sys.stderr.write(f"\r{lines} lines, {left:>4} s left ")
    sys.stderr.write("\n")
    print(f"Saved {lines} lines to {args.out}")


if __name__ == "__main__":
    main()
