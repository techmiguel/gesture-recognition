# =============================================================================
# Inference monitor: reads ESP32-S3 predictions from the serial port
#
# The ESP32-S3 prints lines in this format:
#   Gesture: arriba | Confidence: 0.9821
#
# This script:
#   - Prints each prediction in a readable format
#   - Counts detected gestures per class
#   - Saves a CSV log with the PC timestamp and the received data
#
# Dependencies:
#   pip install pyserial
#
# Usage:
#   python inference_server.py [--port COM3] [--baud 115200]
#   (connect the ESP32-S3 over USB first)
# =============================================================================

from __future__ import annotations

import serial
import serial.tools.list_ports
import csv
import re
import argparse
import sys
from datetime import datetime
from collections import defaultdict

# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_BAUD = 115200
LOG_FILE     = f"inference_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
CSV_HEADER   = ["pc_timestamp", "gesture", "confidence"]

# Firmware line format: "Gesture: Arriba | Confidence: 0.9821"
LINE_PATTERN = re.compile(
    r"Gesture:\s*(\w+)\s*\|\s*Confidence:\s*([0-9.]+)",
    re.IGNORECASE
)

ICONS = {
    "arriba":    "↑",
    "abajo":     "↓",
    "izquierda": "←",
    "derecha":   "→",
    "reposo":    "·",
}

# ── Serial port auto-detection ───────────────────────────────────────────
def find_esp32_port() -> str | None:
    """Return the first port whose description matches a Silicon Labs or CH340 chip."""
    for p in serial.tools.list_ports.comports():
        desc = (p.description or "").lower()
        if any(kw in desc for kw in ("silicon labs", "ch340", "cp210", "esp32", "uart")):
            return p.device
    return None

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Inference logger — ESP32-S3 Serial")
    parser.add_argument("--port", default=None,
                        help="Serial port (e.g. COM3, /dev/ttyUSB0). "
                             "Auto-detected if omitted.")
    parser.add_argument("--baud", type=int, default=DEFAULT_BAUD,
                        help=f"Baudrate (default: {DEFAULT_BAUD})")
    args = parser.parse_args()

    port = args.port or find_esp32_port()
    if not port:
        print("[ERROR] No ESP32 found on USB.")
        print("        Connect the device or pass the port with --port COMx")
        sys.exit(1)

    print()
    print("=" * 60)
    print("  Gesture inference monitor, serial")
    print("=" * 60)
    print(f"  Port   : {port}  |  Baud rate: {args.baud}")
    print(f"  Log    : {LOG_FILE}")
    print()
    print(f"  {'GESTURE':<14} {'CONF':>6}  {'BAR':<20}  {'#':>5}  TOTAL")
    print("  " + "-" * 56)

    counters = defaultdict(int)

    with open(LOG_FILE, "w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(CSV_HEADER)
        log_file.flush()

        try:
            with serial.Serial(port, args.baud, timeout=2) as ser:
                print(f"[CONN] Connected to {port}\n")
                while True:
                    try:
                        raw = ser.readline()
                    except serial.SerialException as e:
                        print(f"\n[ERROR] Connection lost: {e}")
                        break

                    if not raw:
                        continue

                    try:
                        line = raw.decode("utf-8", errors="replace").strip()
                    except Exception:
                        continue

                    m = LINE_PATTERN.search(line)
                    if not m:
                        continue

                    gesture    = m.group(1).lower()
                    confidence = float(m.group(2))
                    pc_ts      = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

                    counters[gesture] += 1
                    total = sum(counters.values())

                    icon = ICONS.get(gesture, "?")
                    bar  = "█" * int(confidence * 20)
                    print(f"  {icon}  {gesture:<12} {confidence:.4f}  {bar:<20}  "
                          f"#{counters[gesture]:>4}  |  total: {total}")

                    writer.writerow([pc_ts, gesture, f"{confidence:.6f}"])
                    log_file.flush()

        except serial.SerialException as e:
            print(f"\n[ERROR] Could not open {port}: {e}")
            print("        Check that the port is correct and not in use.")
            sys.exit(1)
        except KeyboardInterrupt:
            pass

    print(f"\n[EXIT] Session ended.")
    print("\n  Summary:")
    for gesture, count in sorted(counters.items()):
        print(f"    {gesture:<12}: {count}")
    print(f"\n  Log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()
