"""Run the inference firmware in Espressif's QEMU (ESP32-S3), with no board.

Two checks:

  boot    Boots an unmodified firmware image (the release factory image) and
          expects it to start, allocate the tensor arena in PSRAM and stop at the
          sensor check with "ERROR: MPU6050 not responding": the QEMU ESP32-S3
          machine emulates no I2C controller, so that is as far as the real
          binary can go here.

  stream  Boots the *_qemu build of the firmware (esp32s3_inference_qemu or
          esp32s3_inference_int8_qemu: the same sketch with the MPU6050 driver
          replaced by esp32s3_inference/imu_uart.h) and replays on UART1 the
          trial streams of tools/stream_sim.py, sample by sample. The sampler
          task, the queue, the sliding window, TFLite Micro and the decision all
          run as compiled for the board. The firmware's [T]/[G]/[BENCH] lines
          are compared with the same pipeline run on the host on the same input
          (every window's class and score, every decision) and each trial's
          outcome with the published simulation. With the float32 model the
          firmware matches the host window by window; with int8 its TFLite Micro
          gives other scores than LiteRT in part of the windows (LiteRT's
          reference kernels too), see --exact.

How the samples get in: each recorded value is turned back into the int16 the
MPU6050 would return (round(g * 16384), round(deg/s * 131)); the firmware scales
them as with the real sensor. The capture kept 4 decimals (accel) and 2 (gyro),
so the replayed values differ from the CSV by up to half an LSB; the host side of
the comparison uses the same int16 values. Trials are concatenated into one
stream, each starting on a multiple of the hop (a few repeated samples in
between), so the firmware sees, for every trial, the same windows as the
simulation.

Time: QEMU runs with -icount shift=0, i.e. one guest instruction = 1 ns of guest
time, so the firmware's invoke_us is the number of instructions executed while
Invoke() runs, divided by 1000 (both cores count; core 0 only samples, a few
tens of thousands of instructions per sample). The Xtensa LX7 core of the ESP32-S3 issues at most one
instruction per cycle, so instructions / 240 MHz is a lower bound for Invoke() on
the board; cache misses (weights in flash, tensor arena in PSRAM) only add to it.
This is not a measurement: the board measurement is GR-C4. With one instruction
per nanosecond the emulated CPU is fast enough that no sample is dropped, which
is what makes the window-by-window comparison possible; whether the board keeps
up is the timing question above.

    # after: pio run -e esp32s3_inference_qemu (in esp32s3_inference/)
    python .github/release/package_firmware.py --project esp32s3_inference \\
        --env esp32s3_inference_qemu --name qemu-float32 --out build/qemu
    python tools/qemu_run.py stream --model float32 --image build/qemu/qemu-float32-factory.bin \\
        --trials 5 --jobs 2 --out build/qemu/float32.md
    python tools/qemu_run.py boot --image dist/...-float32-factory.bin

Needs qemu-system-xtensa from Espressif's QEMU fork (esp-develop) on PATH or in
$QEMU, g++, and the packages in tests/requirements.txt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stream_sim as ss  # noqa: E402

ROOT = ss.ROOT
SKETCH = ss.FW / "esp32s3_inference.ino"
FLASH_BYTES = 16 * 1024 * 1024   # see flash_image()
BENCH_EVERY = 100                # inferences per [BENCH] line, as in the sketch
GUARD_SAMPLES = 3000             # sent after the stream, see run_firmware()
ACC_LSB, GYR_LSB = 16384.0, 131.0
ICOUNT = "shift={shift},align=off,sleep=off"
CLASS_NAMES = ["Abajo", "Arriba", "Derecha", "Izquierda", "Reposo"]   # GESTURE_NAMES
MODELS = {"float32": "gesture_model_float32.tflite", "int8": "gesture_model_int8.tflite"}


# ── QEMU ─────────────────────────────────────────────────────────────────────

def qemu_path(arg):
    exe = arg or os.environ.get("QEMU") or shutil.which("qemu-system-xtensa")
    if not exe:
        sys.exit("qemu-system-xtensa not found: put Espressif's QEMU on PATH or set $QEMU")
    return exe


def flash_image(factory: Path, out: Path):
    """The factory image padded with 0xFF to 16 MB. QEMU picks its flash chip from
    the image size; with the 8 MB chip the firmware's switch to QIO mode fails
    (status register 2 write is not kept) and the app asserts in
    esp_flash_init_default_chip(). The 16 MB chip accepts it. The header still says
    8 MB, so the firmware uses 8 MB as on the module."""
    data = factory.read_bytes()
    if len(data) > FLASH_BYTES:
        sys.exit(f"{factory} is larger than {FLASH_BYTES} bytes")
    out.write_bytes(data + b"\xff" * (FLASH_BYTES - len(data)))


def qemu_cmd(exe, image, uart0_log, imu_sock=None, icount=None):
    cmd = [exe, "-nographic", "-machine", "esp32s3",
           # ESP32-S3-WROOM-1-N8R8: 8 MB octal PSRAM
           "-m", "8M", "-global", "ssi_psram.is_octal=true",
           "-drive", f"file={image},if=mtd,format=raw",
           "-monitor", "none", "-serial", f"file:{uart0_log}"]
    if imu_sock:
        cmd += ["-chardev", f"socket,id=imu,path={imu_sock},server=on,wait=on",
                "-serial", "chardev:imu"]
    if icount:
        cmd += ["-icount", icount]
    return cmd


def qemu_version(exe):
    out = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout
    return out.splitlines()[0] if out else "?"


def read_text(path):
    try:
        return Path(path).read_bytes().decode("utf-8", errors="replace").replace("\r", "")
    except FileNotFoundError:
        return ""


FATAL = ("Guru Meditation", "assert failed", "Rebooting...", "abort() was called")


# ── boot ─────────────────────────────────────────────────────────────────────

def boot(args):
    exe = qemu_path(args.qemu)
    with tempfile.TemporaryDirectory() as tmp:
        image, log = Path(tmp) / "flash.bin", Path(tmp) / "uart0.log"
        flash_image(args.image, image)
        p = subprocess.Popen(qemu_cmd(exe, image, log), stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        t0, text = time.time(), ""
        try:
            while time.time() - t0 < args.timeout:
                time.sleep(0.5)
                text = read_text(log)
                if "ERROR:" in text or any(f in text for f in FATAL):
                    time.sleep(1)
                    text = read_text(log)
                    break
        finally:
            p.kill()
            p.wait()
    lines = [ln for ln in text.splitlines() if ln.strip()]
    ok = "=== BOOT ===" in text and "ERROR: MPU6050 not responding" in text \
        and "ps_malloc failed" not in text and not any(f in text for f in FATAL)
    report = ["## Unmodified firmware in QEMU", "",
              f"`{args.image.name}` in {qemu_version(exe)}, machine esp32s3, 8 MB octal PSRAM.", "",
              "```", *lines[-12:], "```", "",
              ("Boots, allocates the tensor arena in PSRAM and stops at the MPU6050 check, as "
               "expected: QEMU's ESP32-S3 has no I2C controller." if ok else
               "**Unexpected output** (expected `=== BOOT ===` then `ERROR: MPU6050 not responding`).")]
    print("\n".join(report))
    if args.out:
        args.out.write_text("\n".join(report) + "\n", encoding="utf-8")
    return 0 if ok else 1


# ── stream: input ────────────────────────────────────────────────────────────

def to_raw(stream):
    """Recorded values -> the int16 registers the MPU6050 would return."""
    raw = np.empty(stream.shape, dtype=np.int16)
    raw[:, :3] = np.clip(np.rint(stream[:, :3].astype(np.float64) * ACC_LSB), -32768, 32767)
    raw[:, 3:] = np.clip(np.rint(stream[:, 3:].astype(np.float64) * GYR_LSB), -32768, 32767)
    return raw


def from_raw(raw):
    """What the firmware computes from the registers (float32, as in samplerTask)."""
    v = raw.astype(np.float32)
    v[:, :3] *= np.float32(1.0) / np.float32(ACC_LSB)
    v[:, 3:] *= np.float32(1.0) / np.float32(GYR_LSB)
    return v


def assemble(streams, hop):
    """One stream for the firmware: every trial starts on a multiple of `hop`, so
    the windows the firmware classifies inside a trial are those of the simulation.
    The gaps (under `hop` samples) repeat the previous sample. The tail is padded the
    same way so the last window closes a [BENCH] line (its dropped= is the total)."""
    parts, starts, pos = [], [], 0
    for s in streams:
        gap = (-pos) % hop
        if gap and parts:
            parts.append(np.repeat(parts[-1][-1:], gap, axis=0))
            pos += gap
        starts.append(pos)
        parts.append(s)
        pos += len(s)
    windows = (pos - ss.WINDOW) // hop + 1
    windows += (-windows) % BENCH_EVERY
    extra = ss.WINDOW + (windows - 1) * hop - pos
    if extra:
        parts.append(np.repeat(parts[-1][-1:], extra, axis=0))
    return np.concatenate(parts), starts


# ── stream: host reference ───────────────────────────────────────────────────

def sketch_norm():
    """NORM_MEAN / NORM_STD as written in the sketch (the firmware's constants)."""
    text = SKETCH.read_text(encoding="utf-8")
    out = []
    for name in ("NORM_MEAN", "NORM_STD"):
        m = re.search(name + r"\[NUM_AXES\]\s*=\s*\{([^}]*)\}", text)
        out.append(np.array([float(v.strip().rstrip("f")) for v in m.group(1).split(",")],
                            dtype=np.float32))
    return out


class FirmwareSideModel:
    """The .tflite run with the firmware's preprocessing: float32 z-score with the
    sketch's constants, and for int8 lroundf(x / scale) + zero_point, clipped."""

    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self.interp = Interpreter(model_path=str(path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.mean, self.std = sketch_norm()

    def __call__(self, windows):
        probs = []
        for w in windows:
            x = (w.astype(np.float32) - self.mean) / self.std
            if self.inp["dtype"] == np.int8:
                scale, zp = self.inp["quantization"]
                q = x / np.float32(scale)
                q = np.sign(q) * np.floor(np.abs(q) + np.float32(0.5)) + zp   # lroundf
                x = np.clip(q, -128, 127).astype(np.int8)
            self.interp.set_tensor(self.inp["index"], x[None])
            self.interp.invoke()
            y = self.interp.get_tensor(self.out["index"])[0]
            if self.out["dtype"] == np.int8:
                scale, zp = self.out["quantization"]
                y = (y.astype(np.float32) - zp) * np.float32(scale)
            probs.append(y)
        return np.array(probs)


# ── stream: firmware run ─────────────────────────────────────────────────────

T_RE = re.compile(r"^\[T\] n=(\d+) pre_us=(\d+) invoke_us=(\d+) window_us=(\d+) class=(\w+) score=([\d.]+)", re.M)
G_RE = re.compile(r"^\[G\] n=(\d+) class=(\w+) score=([\d.]+) votes=(\d+) windows=(\d+)", re.M)
B_RE = re.compile(r"^\[BENCH\] .*?dropped=(\d+) backlog=(\d+)", re.M)


def run_firmware(exe, image, raw, hop, expected_windows, workdir, timeout, shift=0):
    """Boot the image, send `raw` on UART1, return the UART0 text once the firmware
    printed every expected [T] line and the [BENCH] line after the last one."""
    log = workdir / "uart0.log"
    sock = workdir / "imu.sock"
    # The stream, then the last sample repeated: a firmware that waits for UART data
    # that never comes stalls QEMU's guest clock, and the run must reach the
    # [BENCH] line after its last window.
    fed = np.concatenate([raw, np.repeat(raw[-1:], GUARD_SAMPLES, axis=0)])
    frames = np.empty((len(fed), 14), dtype=np.uint8)
    frames[:, 0], frames[:, 1] = ord("I"), ord("M")
    frames[:, 2:] = fed.astype("<i2").view(np.uint8).reshape(len(fed), 12)
    payload = frames.tobytes()

    p = subprocess.Popen(qemu_cmd(exe, image, log, sock, ICOUNT.format(shift=shift)), stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE)
    t0 = time.time()
    while not sock.exists():
        if p.poll() is not None:
            raise RuntimeError(f"QEMU exited: {p.stderr.read().decode(errors='replace')}")
        if time.time() - t0 > 30:
            raise RuntimeError("QEMU did not open the UART1 socket")
        time.sleep(0.05)
    conn = socket.socket(socket.AF_UNIX)
    conn.connect(str(sock))
    # QEMU stops reading the socket while the guest's RX buffer is full, so this
    # blocks as needed and never loses a sample.
    sender = threading.Thread(target=lambda: _send(conn, payload), daemon=True)
    sender.start()
    text = ""
    try:
        while True:
            time.sleep(1.0)
            text = read_text(log)
            if any(f in text for f in FATAL) or re.search(r"^ERROR:", text, re.M):
                raise RuntimeError("firmware error:\n" + "\n".join(text.splitlines()[-15:]))
            n_t = len(T_RE.findall(text))
            benches = B_RE.findall(text)
            if n_t >= expected_windows and len(benches) >= expected_windows // BENCH_EVERY:
                break
            # A firmware that drops samples classifies fewer windows: stop once the
            # sampler has taken every sample (windowed + dropped, as of the last [BENCH]).
            dropped = int(benches[-1][0]) if benches else 0
            if dropped and n_t and ss.WINDOW + (n_t - 1) * hop + dropped >= len(raw):
                break
            if p.poll() is not None:
                raise RuntimeError("QEMU exited before the run ended")
            if time.time() - t0 > timeout:
                raise RuntimeError(f"timeout after {timeout} s: {n_t}/{expected_windows} windows")
    finally:
        p.kill()
        p.wait()
        conn.close()
    return text, time.time() - t0


def _send(conn, payload):
    try:
        conn.sendall(payload)
    except OSError:
        pass   # QEMU killed at the end of the run


def parse_firmware(text):
    boot = re.search(r"^\[BOOT\][^\n]*", text, re.M)
    t = [dict(n=int(m[0]), pre_us=int(m[1]), invoke_us=int(m[2]), window_us=int(m[3]),
              cls=CLASS_NAMES.index(m[4]), score=float(m[5])) for m in T_RE.findall(text)]
    g = [dict(n=int(m[0]), cls=CLASS_NAMES.index(m[1]), score=float(m[2]), votes=int(m[3]),
              windows=int(m[4])) for m in G_RE.findall(text)]
    b = [dict(dropped=int(m[0]), backlog=int(m[1])) for m in B_RE.findall(text)]
    return (boot.group(0) if boot else None), t, g, b


# ── stream: comparison ───────────────────────────────────────────────────────

def attribute(decisions, starts, lengths, hop):
    """Per trial, the decisions whose event started inside it, as (class, sample
    count at the decision relative to the trial start, votes)."""
    per = [[] for _ in starts]
    for d in decisions:
        first_end = ss.WINDOW + (d["n"] - d["windows"]) * hop   # end of the event's first window
        end = ss.WINDOW + (d["n"] - 1) * hop
        for i in range(len(starts) - 1, -1, -1):
            if first_end > starts[i]:
                per[i].append((ss.CLASSES[d["cls"]], end - starts[i], d["votes"]))
                break
    return per


def trial_ok(label, decisions):
    if label == ss.REST:
        return not decisions
    return bool(decisions) and decisions[0][0] == ss.CLASSES[label]


def run_shard(exe, image, model_path, harness, trials, hop, workdir, timeout, shift=0):
    streams = [t["stream"] for t in trials]
    stream, starts = assemble(streams, hop)
    raw = to_raw(stream)
    fw_in = from_raw(raw)
    ends, wins = ss.sliding_windows(fw_in, hop)
    host_probs = FirmwareSideModel(model_path)(wins)
    host_dec = ss.harness_decide(harness, [host_probs])[0]

    text, wall = run_firmware(exe, image, raw, hop, len(ends), workdir, timeout, shift)
    (workdir / "uart0.log").replace(workdir / "uart0.txt")
    boot_line, t, g, b = parse_firmware(text)
    t = t[:len(ends)]
    dropped = b[-1]["dropped"] if b else None
    if dropped or len(t) < len(ends):
        # windows no longer line up with the stream: report timing and drops only
        return {"boot": boot_line, "wall_s": wall, "windows": len(t), "class_mismatch": None,
                "max_score_diff": math.nan, "decisions_fw": len(g), "decisions_host": len(host_dec),
                "decisions_equal": False, "dropped": dropped, "backlog": b[-1]["backlog"] if b else None,
                "invoke_us": [x["invoke_us"] for x in t], "pre_us": [x["pre_us"] for x in t],
                "window_us": [x["window_us"] for x in t], "trials": []}

    fw_cls = np.array([x["cls"] for x in t])
    fw_score = np.array([x["score"] for x in t])
    host_cls = host_probs.argmax(axis=1)
    host_score = host_probs.max(axis=1)
    host_g = [dict(n=w + 1, cls=c, votes=v, windows=n) for w, c, v, n, _ in host_dec]
    fw_g = [dict(n=x["n"], cls=x["cls"], votes=x["votes"], windows=x["windows"]) for x in g
            if x["n"] <= len(ends)]

    lengths = [len(s) for s in streams]
    fw_per = attribute(g, starts, lengths, hop)
    return {
        "boot": boot_line,
        "wall_s": wall,
        "windows": len(ends),
        "class_mismatch": [int(i) + 1 for i in np.nonzero(fw_cls != host_cls)[0]],
        "max_score_diff": float(np.max(np.abs(fw_score - host_score))) if len(t) else math.nan,
        "score_diff_over_001": int(np.sum(np.abs(fw_score - host_score) > 0.01)),
        "decisions_fw": len(fw_g),
        "decisions_host": len(host_g),
        "decisions_equal": fw_g == host_g,
        "dropped": b[-1]["dropped"] if b else None,
        "invoke_us": [x["invoke_us"] for x in t],
        "pre_us": [x["pre_us"] for x in t],
        "window_us": [x["window_us"] for x in t],
        "trials": [dict(index=tr["index"], label=tr["label"], sim=tr["sim"],
                        fw=fw_per[k], sim_ok=trial_ok(tr["label"], tr["sim"]),
                        fw_ok=trial_ok(tr["label"], fw_per[k]))
                   for k, tr in enumerate(trials)],
    }


def select(n_trials, labels, per_class):
    if not per_class:
        return list(range(n_trials))
    picked = []
    for c in range(len(ss.CLASSES)):
        picked += [i for i in range(n_trials) if labels[i] == c][:per_class]
    return sorted(picked)


def stream_cmd(args):
    exe = qemu_path(args.qemu)
    hop = ss.hop_from_header()
    model_path = ss.DATA / MODELS[args.model]
    X, y = ss.load_dataset()
    X_test, y_test = ss.holdout(X, y)
    X_rest = X[y == ss.REST]
    chunks, bias = ss.rest_chunks(X_rest), ss.gyro_bias(X_rest)
    all_trials = ss.make_trials(X_test, y_test, chunks, bias, args.mode, args.seed)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        harness = ss.build_harness(tmp)
        # The published simulation, per trial (recorded floats, host model)
        sim = ss.simulate(ss.TFLiteModel(model_path), harness, X_test, y_test, chunks, bias,
                          args.mode, args.seed)
        idx = select(len(all_trials), [t[2] for t in all_trials], args.trials)
        trials = [dict(index=i, stream=all_trials[i][0], label=all_trials[i][2],
                       sim=sim[i]["decisions"]) for i in idx]
        image = tmp / "flash.bin"
        flash_image(args.image, image)
        shards = [trials[k::args.jobs] for k in range(args.jobs) if trials[k::args.jobs]]
        results = [None] * len(shards)
        errors = []

        def work(k):
            wd = tmp / f"shard{k}"
            wd.mkdir()
            img = wd / "flash.bin"
            shutil.copyfile(image, img)   # one image per QEMU instance
            try:
                results[k] = run_shard(exe, img, model_path, harness, shards[k], hop, wd,
                                       args.timeout, args.shift)
            except Exception as e:  # noqa: BLE001
                errors.append(f"shard {k}: {e}")
            if args.log_dir and (wd / "uart0.txt").exists():
                args.log_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(wd / "uart0.txt", args.log_dir / f"{args.model}-shard{k}-uart0.txt")

        threads = [threading.Thread(target=work, args=(k,)) for k in range(len(shards))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2

    rep, ok = report(args, exe, results, hop)
    print(rep)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rep + "\n", encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    return 0 if (ok or not args.check) else 1


def report(args, exe, results, hop):
    windows = sum(r["windows"] for r in results)
    if any(r["class_mismatch"] is None for r in results):
        return drop_report(args, exe, results, hop), False
    mism = sum(len(r["class_mismatch"]) for r in results)
    dec_eq = all(r["decisions_equal"] for r in results)
    dropped = sum(r["dropped"] or 0 for r in results)
    dropped_known = all(r["dropped"] is not None for r in results)
    trials = sorted((t for r in results for t in r["trials"]), key=lambda t: t["index"])
    n = len(trials)
    fw_ok = sum(t["fw_ok"] for t in trials)
    sim_ok = sum(t["sim_ok"] for t in trials)
    same_outcome = [t for t in trials if [d[0] for d in t["fw"]] == [d[0] for d in t["sim"]]]
    same_exact = [t for t in trials if t["fw"] == t["sim"]]
    differ = [t for t in trials if [d[0] for d in t["fw"]] != [d[0] for d in t["sim"]]]
    inv = np.array([v for r in results for v in r["invoke_us"]])
    pre = np.array([v for r in results for v in r["pre_us"]])
    insn = inv * 1000.0 / 2 ** args.shift   # icount: 1 instruction = 2^shift ns
    span = np.array([v for r in results for v in r["window_us"]]) / 1e6
    ok = dropped_known and dropped == 0 and not differ
    if args.exact:
        ok = ok and mism == 0 and dec_eq

    out = [
        f"## Firmware in QEMU, {args.model} model ({args.mode} streams)",
        "",
        f"Generated by `tools/qemu_run.py`. {qemu_version(exe)}, machine esp32s3, 8 MB octal "
        f"PSRAM, `-icount {ICOUNT.format(shift=args.shift)}`. Build `esp32s3_inference{'_int8' if args.model == 'int8' else ''}_qemu`: "
        "the firmware with the MPU6050 driver replaced by recorded samples on UART1.",
        "",
        f"- **Boot**: `{results[0]['boot']}`",
        f"- **Trials**: {n} of 201 ({'all' if not args.trials else f'the first {args.trials} of each class'}), "
        f"{windows} windows in {len(results)} QEMU run(s), "
        f"{max(r['wall_s'] for r in results):.0f} s of wall time.",
        f"- **Same class as the host, window by window**: {windows - mism}/{windows}"
        f" (top score differs by more than 0.01 in {sum(r['score_diff_over_001'] for r in results)} windows; "
        f"largest difference {max(r['max_score_diff'] for r in results):.2g}; the firmware prints 4 decimals).",
        f"- **Same decisions as the host** (window, class, votes): {'yes' if dec_eq else '**no**'}.",
        f"- **Samples dropped by the firmware**: {dropped if dropped_known else 'unknown'}; "
        f"each window spans {np.mean(span):.3f} s on average (max {np.max(span):.3f} s, 0.99 s when none is dropped).",
        f"- **Trials correct**: firmware {fw_ok}/{n}, published simulation {sim_ok}/{n}; "
        f"same decided classes in {len(same_outcome)}/{n} trials, same classes, timing "
        f"and votes in {len(same_exact)}/{n}.",
        f"- **Invoke()**: {np.mean(insn) / 1e6:.2f} M guest instructions while it runs "
        f"(min {np.min(insn) / 1e6:.2f}, max {np.max(insn) / 1e6:.2f}), i.e. at least "
        f"{np.mean(insn) / 240e3:.0f} ms at 240 MHz (one instruction per cycle at best); "
        f"preprocessing {np.mean(pre):.0f} k instructions. The hop is {hop * 10} ms.",
        "",
    ]
    if differ:
        out += ["Trials whose decided classes differ from the published simulation "
                "(the replayed samples are the recorded ones rounded to the sensor's LSB):", "",
                "| Trial | Label | Simulation | Firmware in QEMU |", "|---|---|---|---|"]
        for t in differ:
            fmt = lambda ds: ", ".join(f"{c} @{e} ({v} votes)" for c, e, v in ds) or "none"  # noqa: E731
            out.append(f"| {t['index']} | {ss.CLASSES[t['label']]} | {fmt(t['sim'])} | {fmt(t['fw'])} |")
        out.append("")
    if mism:
        out.append("Windows where the class differs from the host (inference number within each "
                   "QEMU run, first 20 per run): "
                   + "; ".join(", ".join(str(w) for w in r["class_mismatch"][:20])
                               for r in results if r["class_mismatch"]) + ".")
        out.append("")
    out.append("Not measured on the board: timing in QEMU is an instruction count, not cycles.")
    return "\n".join(out), ok


def drop_report(args, exe, results, hop):
    inv = np.array([v for r in results for v in r["invoke_us"]])
    span = np.array([v for r in results for v in r["window_us"]]) / 1e6
    sent = sum(len(r["window_us"]) for r in results)
    insn = inv * 1000.0 / 2 ** args.shift
    return "\n".join([
        f"## Firmware in QEMU, {args.model} model, {2 ** args.shift} ns per instruction",
        "",
        f"Generated by `tools/qemu_run.py --shift {args.shift}`. {qemu_version(exe)}, "
        f"`-icount {ICOUNT.format(shift=args.shift)}`: the emulated CPU runs "
        f"{1000 / 2 ** args.shift:.0f} M instructions per second.",
        "",
        f"- **Invoke()**: {np.mean(insn) / 1e6:.2f} M guest instructions while it runs, {np.mean(inv) / 1000:.0f} ms of guest "
        f"time; the hop is {hop * 10} ms.",
        f"- **Samples dropped**: {sum(r['dropped'] or 0 for r in results)} "
        f"(queue backlog {', '.join(str(r.get('backlog')) for r in results)} of 64) "
        f"in {sent} classified windows.",
        f"- **Window span**: {np.mean(span):.2f} s on average (max {np.max(span):.2f} s) "
        "instead of 0.99 s: the model sees gestures squeezed in time.",
        "",
        "Windows no longer line up with the recorded stream, so no comparison with the host.",
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("boot", help="boot an unmodified image; expect the MPU6050 error")
    b.add_argument("--image", type=Path, required=True, help="factory image (flash at 0x0)")
    b.add_argument("--qemu")
    b.add_argument("--timeout", type=float, default=120)
    b.add_argument("--out", type=Path)
    s = sub.add_parser("stream", help="replay recorded streams on a *_qemu build")
    s.add_argument("--image", type=Path, required=True, help="factory image of a *_qemu env")
    s.add_argument("--model", choices=sorted(MODELS), required=True,
                   help="model the image was built with (for the host side)")
    s.add_argument("--mode", choices=ss.MODES, default="captured")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--trials", type=int, default=0,
                   help="first N trials of each class (default: all 201)")
    s.add_argument("--jobs", type=int, default=1, help="QEMU instances in parallel")
    s.add_argument("--timeout", type=float, default=7200, help="seconds per QEMU run")
    s.add_argument("--shift", type=int, default=0,
                   help="icount shift: one instruction = 2^shift ns of guest time. 0 (default) leaves "
                        "Invoke() well inside the hop; 2 is about 250 MHz at one instruction per cycle, "
                        "the best the board could do, and shows the firmware dropping samples")
    s.add_argument("--qemu")
    s.add_argument("--out", type=Path, help="Markdown report")
    s.add_argument("--json", type=Path, help="raw results")
    s.add_argument("--log-dir", type=Path, help="keep the firmware's UART0 output here")
    s.add_argument("--check", action="store_true",
                   help="exit 1 if a sample was dropped or a trial's decided classes differ from the "
                        "published simulation")
    s.add_argument("--exact", action="store_true",
                   help="with --check, also require every window's class and every decision to match "
                        "the host (holds for float32; the int8 kernels of the firmware's TFLite Micro "
                        "round differently from LiteRT's)")
    args = ap.parse_args(argv)
    return boot(args) if args.cmd == "boot" else stream_cmd(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
