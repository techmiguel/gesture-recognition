# =============================================================================
# Gesture capture server: WebSocket → one CSV per label
#
# Labels (keyboard):
#   ↑  → arriba      ↓  → abajo
#   ←  → izquierda   →  → derecha
#   SPACE → reposo   ESC → quit
#
# Each label is written to its own CSV file:
#   data_arriba.csv, data_abajo.csv, data_izquierda.csv,
#   data_derecha.csv, data_reposo.csv
#
# Dependencies:
#   pip install websockets pynput
#
# Usage:
#   python capture_server.py
#   (start it BEFORE powering the ESP32-S3)
# =============================================================================

import asyncio
import websockets
import csv
import os
from datetime import datetime
from pynput import keyboard
from collections import deque

# ── Configuration ─────────────────────────────────────────────────────────────
SAMPLE_RATE  = 100
WINDOW_SIZE  = 100   # samples = 1 second at 100 Hz
STEP_SIZE    = 50    # 50% overlap

LABELS = {
    keyboard.Key.up:    "arriba",
    keyboard.Key.down:  "abajo",
    keyboard.Key.left:  "izquierda",
    keyboard.Key.right: "derecha",
    keyboard.Key.space: "reposo",
}

NUM_AXES = 6
AXES     = ["ax", "ay", "az", "gx", "gy", "gz"]

HEADER = [f"{ax}_{i}" for i in range(WINDOW_SIZE) for ax in AXES]

# ── Global state ─────────────────────────────────────────────────────────────
buffer        = deque(maxlen=WINDOW_SIZE)
pending_label = None

# Per-label counters for console feedback
counters = {name: 0 for name in LABELS.values()}

# CSV writers, one per label, opened in append mode
csv_writers  = {}
csv_files    = {}

# ── CSV file handling ───────────────────────────────────────────────────
def get_writer(label: str):
    """Return the csv.writer for a label, creating the file if needed."""
    if label in csv_writers:
        return csv_writers[label]

    filepath = f"data_{label}.csv"
    file_exists = os.path.isfile(filepath)

    f = open(filepath, "a", newline="")
    writer = csv.writer(f)

    if not file_exists:
        writer.writerow(HEADER)
        print(f"[CSV] Created: {filepath}")
    else:
        # Count existing samples to report at startup
        with open(filepath, "r") as tmp:
            existing = sum(1 for _ in tmp) - 1  # minus the header
        counters[label] = max(existing, 0)
        print(f"[CSV] Opened (existing): {filepath}, {counters[label]} previous samples")

    csv_files[label]   = f
    csv_writers[label] = writer
    return writer

def save_window(label: str):
    if len(buffer) < WINDOW_SIZE:
        print(f"[WARN] Incomplete buffer ({len(buffer)}/{WINDOW_SIZE}), discarded")
        return

    row = [v for sample in list(buffer) for v in sample]
    writer = get_writer(label)
    writer.writerow(row)
    csv_files[label].flush()   # write to disk immediately

    counters[label] += 1
    total = sum(counters.values())
    print(f"[SAVE] {label:<12} #{counters[label]:>3}   |   "
          + "  ".join(f"{k}: {v}" for k, v in counters.items())
          + f"   |   total: {total}")

    # Advance the buffer for overlap
    for _ in range(STEP_SIZE):
        if buffer:
            buffer.popleft()

def close_all():
    for label, f in csv_files.items():
        f.close()
    print("[CSV] All files closed.")

# ── Keyboard ───────────────────────────────────────────────────────────────────
def on_key_press(key):
    global pending_label
    if key in LABELS:
        pending_label = LABELS[key]
        print(f"[KEY] Pending label → '{pending_label}'")
    elif key == keyboard.Key.esc:
        print("\n[EXIT] ESC received, shutting down...")
        close_all()
        os._exit(0)

# ── WebSocket ─────────────────────────────────────────────────────────────────
async def ws_handler(websocket):
    global pending_label
    print(f"[CONN] ESP32-S3 connected from {websocket.remote_address}")

    try:
        async for message in websocket:
            try:
                values = tuple(float(x) for x in message.strip().split(","))
                if len(values) != NUM_AXES:
                    print(f"[WARN] Expected {NUM_AXES} values, received {len(values)}")
                    continue

                buffer.append(values)

                if pending_label and len(buffer) == WINDOW_SIZE:
                    save_window(pending_label)
                    pending_label = None

            except ValueError:
                print(f"[WARN] Malformed message: '{message}'")

    except websockets.exceptions.ConnectionClosed:
        print("[CONN] ESP32-S3 disconnected")

# ── Main ──────────────────────────────────────────────────────────────────────
async def main():
    # Open every CSV at startup to report the initial state
    for label in LABELS.values():
        get_writer(label)

    listener = keyboard.Listener(on_press=on_key_press)
    listener.start()

    print()
    print("=" * 60)
    print("  Gesture capture server, WebSocket :8765")
    print("=" * 60)
    print("  ↑  arriba      ↓  abajo")
    print("  ←  izquierda   →  derecha")
    print("  SPACE  reposo  |  ESC  quit")
    print("=" * 60)
    print(f"  Window: {WINDOW_SIZE} samples @ {SAMPLE_RATE} Hz = {WINDOW_SIZE/SAMPLE_RATE:.1f} s")
    print(f"  Overlap: {STEP_SIZE} samples (50%)")
    print("=" * 60)
    print()

    async with websockets.serve(ws_handler, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
