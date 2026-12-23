"""Simulate the inference firmware's windowing on recorded data (host, no board).

Each holdout window of the published dataset (the 201 of the random split in
train.py) is put in a continuous IMU stream between stretches of recorded rest,
and the stream is classified two ways:

  back-to-back  the old firmware: consecutive 1 s windows from a random start,
                one trial decided with tools/protocol.py's old rule (the confident
                gesture with the highest score, else rest);
  sliding       the current firmware: a window every GR_HOP samples, decided by
                gr::GestureDecider. The windowing and the decision run in the
                firmware's own C++ (esp32s3_inference/gesture_stream.h), compiled
                for the host from tests/host/stream_harness.cpp.

Two ways of building the stream:

  captured      the whole 1 s window as recorded. Most training windows start with
                the tail of an earlier movement, so this is the gesture as the
                model saw it in training.
  isolated      only the last movement of the window (from the quietest point in
                its middle), after rest. Closer to the on-device test, where the
                person holds still before each gesture. The model was not trained
                on that, so expect a lower figure.

Limits: every recorded window ends while the hand is still moving (the key was
pressed before the movement ended), so what follows the window in the stream is a
10-sample blend into rest, not the real end of the movement. The rest stretches
come from the whole reposo capture, training part included (rest is the easy
class). This checks the windowing and the decision rule, not the accuracy on a
person: that is GR-T1.

    python tools/stream_sim.py                      # Markdown report on stdout
    python tools/stream_sim.py --out server_python_capture_data/results/streaming_sim.md
    python tools/stream_sim.py --hop 20             # as the firmware built with -DGR_HOP=20

Needs g++ (or $CXX) and the packages in tests/requirements.txt.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "server_python_capture_data"
FW = ROOT / "esp32s3_inference"
HARNESS_SRC = ROOT / "tests" / "host" / "stream_harness.cpp"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protocol import decide as old_decide  # noqa: E402

CLASSES = ["abajo", "arriba", "derecha", "izquierda", "reposo"]  # LabelEncoder order
REST = CLASSES.index("reposo")
WINDOW, AXES = 100, 6
SAMPLE_HZ = 100
FADE = 10
MODES = ("captured", "isolated")


# ── Data ─────────────────────────────────────────────────────────────────────

def load_dataset():
    import pandas as pd
    X, y = [], []
    for c, label in enumerate(CLASSES):
        values = pd.read_csv(DATA / f"data_{label}.csv").values.astype(np.float32)
        X.append(values.reshape(-1, WINDOW, AXES))
        y += [c] * len(values)
    return np.concatenate(X), np.array(y)


def holdout(X, y):
    """The 201 test windows of train.py's random split (labels encoded the same way:
    train.py lists the classes in another order, but LabelEncoder sorts them)."""
    from sklearn.model_selection import train_test_split
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    return X_test, y_test


def rest_chunks(X_rest):
    """Continuous rest recordings: consecutive reposo windows that share 50 samples."""
    chunks, cur = [], list(X_rest[0])
    for prev, win in zip(X_rest[:-1], X_rest[1:]):
        if win[0].tobytes() == prev[50].tobytes():
            cur += list(win[50:])
        else:
            chunks.append(np.array(cur))
            cur = list(win)
    chunks.append(np.array(cur))
    return chunks


def gyro_bias(X_rest):
    return X_rest[:, :, 3:].reshape(-1, 3).mean(axis=0)


def isolate(window, bias):
    """The window from the quietest point in its middle: the last movement only."""
    g = np.linalg.norm(window[:, 3:] - bias, axis=1)
    g = np.convolve(g, np.ones(5) / 5, mode="same")
    return window[15 + int(np.argmin(g[15:75])):]


def take_rest(rng, chunks, n):
    long_enough = [c for c in chunks if len(c) >= n]
    c = long_enough[rng.integers(len(long_enough))]
    start = rng.integers(len(c) - n + 1)
    return c[start:start + n]


def join(parts, fade=FADE):
    """Concatenate segments, blending each junction over `fade` samples."""
    out = parts[0].copy()
    for p in parts[1:]:
        p = p.copy()
        k = min(fade, len(p))
        p[:k] += (out[-1] - p[0]) * np.linspace(1, 0, k + 1)[1:, None]
        out = np.concatenate([out, p])
    return out


def make_trial(rng, window, chunks, mode, bias):
    """rest (0.8-2 s) + gesture + rest (2.6 s). Returns the stream and the sample
    index just after the gesture segment."""
    seg = window if mode == "captured" else isolate(window, bias)
    pre = take_rest(rng, chunks, int(rng.integers(80, 200)))
    post = take_rest(rng, chunks, 260)
    return join([pre, seg, post]), len(pre) + len(seg)


# ── Firmware logic on the host ───────────────────────────────────────────────

def build_harness(out_dir, hop=None):
    """Compile the harness; `hop` overrides GR_HOP as a -D flag would in the firmware."""
    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError("no C++ compiler (g++ or $CXX) to build the stream harness")
    exe = Path(out_dir) / f"stream_harness{'' if hop is None else f'_hop{hop}'}"
    flags = [] if hop is None else [f"-DGR_HOP={int(hop)}"]
    subprocess.run([cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{FW}", *flags,
                    str(HARNESS_SRC), "-o", str(exe)], check=True)
    return exe


def harness_windows(exe, stream):
    """(sample counts, windows) exactly as the firmware's SampleRing produces them."""
    text = "\n".join(" ".join(f"{v:.9g}" for v in s) for s in stream) + "\n"
    out = subprocess.run([str(exe), "windows"], input=text, capture_output=True,
                         text=True, check=True).stdout
    rows = [np.array(line.split(), dtype=np.float64) for line in out.splitlines()]
    counts = np.array([int(r[0]) for r in rows])
    windows = np.array([r[1:].reshape(WINDOW, AXES) for r in rows], dtype=np.float32)
    return counts, windows


def hop_from_header():
    import re
    m = re.search(r"#define GR_HOP (\d+)", (FW / "gesture_stream.h").read_text(encoding="utf-8"))
    return int(m.group(1))


def sliding_windows(stream, hop):
    """Same windows as the firmware (checked against the harness in the tests):
    one ending at every sample count WINDOW, WINDOW + hop, ..."""
    ends = np.arange(WINDOW, len(stream) + 1, hop)
    return ends, np.stack([stream[e - WINDOW:e] for e in ends])


def harness_decide(exe, trials):
    """trials: list of (n, 5) probability arrays, one per stream. Returns, per
    stream, the decisions as (window index, class, votes, windows, mean score)."""
    lines = []
    for probs in trials:
        lines.append("R")
        lines += [f"{int(p.argmax())} {float(p.max()):.9g}" for p in probs]
    out = subprocess.run([str(exe), "decide"], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True).stdout
    decisions = [[] for _ in trials]
    for line in out.splitlines():
        s, w, c, votes, windows, score = line.split()
        decisions[int(s)].append((int(w), int(c), int(votes), int(windows), float(score)))
    return decisions


# ── Model ────────────────────────────────────────────────────────────────────

class TFLiteModel:
    """A .tflite run as the firmware runs it (normalization, int8 scaling)."""

    def __init__(self, path):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter
        self.interp = Interpreter(model_path=str(path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        p = np.load(DATA / "norm_params.npz")
        self.mean, self.std = p["mean"].reshape(AXES), p["std"].reshape(AXES)
        self.name = "int8" if self.inp["dtype"] == np.int8 else "float32"

    def __call__(self, windows):
        probs = []
        for x in (windows - self.mean) / (self.std + 1e-8):
            x = x[None].astype(np.float32)
            if self.inp["dtype"] == np.int8:
                scale, zp = self.inp["quantization"]
                x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            y = self.interp.get_tensor(self.out["index"])[0]
            if self.out["dtype"] == np.int8:
                scale, zp = self.out["quantization"]
                y = (y.astype(np.float32) - zp) * scale
            probs.append(y)
        return np.array(probs)


# ── Simulation ───────────────────────────────────────────────────────────────

def make_trials(X_test, y_test, chunks, bias, mode, seed=0):
    """The trial streams of simulate(), in order, as (stream, seg_end, label, phase):
    phase is the start of the back-to-back windowing. tools/qemu_run.py replays the
    same streams on the firmware."""
    rng = np.random.default_rng(seed)
    trials = []
    for window, label in zip(X_test, y_test):
        stream, seg_end = make_trial(rng, window, chunks, mode, bias)
        trials.append((stream, seg_end, int(label), int(rng.integers(WINDOW))))
    return trials


def simulate(predict, exe, X_test, y_test, chunks, bias, mode, seed=0, hop=None):
    """Per-trial results of both windowings for one model and one stream mode."""
    hop = hop or hop_from_header()
    trials, sliding_probs = [], []
    for stream, seg_end, label, phase in make_trials(X_test, y_test, chunks, bias, mode, seed):
        ends, wins = sliding_windows(stream, hop)
        sliding_probs.append(predict(wins))
        old_ends = np.arange(WINDOW + phase, len(stream) + 1, WINDOW)
        old_probs = predict(np.stack([stream[e - WINDOW:e] for e in old_ends]))
        old_pred, _, _ = old_decide([(CLASSES[int(p.argmax())], float(p.max())) for p in old_probs])
        trials.append({"label": int(label), "ends": ends, "seg_end": seg_end, "old": old_pred})
    for t, dec in zip(trials, harness_decide(exe, sliding_probs)):
        t["decisions"] = [(CLASSES[c], int(t["ends"][w]), votes) for w, c, votes, _, _ in dec]
    return trials


def metrics(trials):
    gest = [t for t in trials if t["label"] != REST]
    rest = [t for t in trials if t["label"] == REST]

    def sliding_ok(t):
        if t["label"] == REST:
            return not t["decisions"]
        return bool(t["decisions"]) and t["decisions"][0][0] == CLASSES[t["label"]]

    def old_ok(t):
        return t["old"] == CLASSES[t["label"]]

    lat = [(t["decisions"][0][1] - t["seg_end"]) / SAMPLE_HZ for t in gest if t["decisions"]]
    n = len(trials)
    return {
        "n": n, "gestures": len(gest), "rest": len(rest),
        "old_correct": sum(map(old_ok, trials)),
        "old_missed": sum(t["old"] in (None, "reposo") for t in gest),
        "correct": sum(map(sliding_ok, trials)),
        "missed": sum(not t["decisions"] for t in gest),
        "wrong": sum(bool(t["decisions"]) and t["decisions"][0][0] != CLASSES[t["label"]] for t in gest),
        "false_on_rest": sum(bool(t["decisions"]) for t in rest),
        "extra": sum(max(0, len(t["decisions"]) - 1) for t in trials),
        "latency_med": float(np.median(lat)) if lat else float("nan"),
        "latency_p95": float(np.percentile(lat, 95)) if lat else float("nan"),
    }


def report(results, hop):
    out = [
        "# Streaming simulation: back-to-back vs sliding windows",
        "",
        "Generated by `tools/stream_sim.py` (see its docstring for the method and its limits). "
        "Each of the 201 holdout windows of the random split is placed in a continuous stream "
        "between stretches of recorded rest and classified with the published models. "
        "**Back-to-back** is the old firmware (consecutive 1 s windows from a random start, "
        "decided with the old `protocol.decide()` rule). **Sliding** is the current firmware: "
        f"a window every {hop} samples ({1000 * hop // SAMPLE_HZ} ms), decided by "
        "`gr::GestureDecider` compiled from `esp32s3_inference/gesture_stream.h`. "
        "A rest trial is correct when no gesture is decided.",
        "",
        "| Stream | Model | Back-to-back correct | Sliding correct | Missed | Wrong gesture "
        "| Gesture on rest | Extra decisions | Decision after the gesture (median / p95) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (mode, model), m in results.items():
        n = m["n"]
        out.append(
            f"| {mode} | {model} | {m['old_correct']}/{n} ({100 * m['old_correct'] / n:.1f}%) "
            f"| **{m['correct']}/{n} ({100 * m['correct'] / n:.1f}%)** | {m['missed']} | {m['wrong']} "
            f"| {m['false_on_rest']} of {m['rest']} | {m['extra']} "
            f"| {m['latency_med']:.2f} / {m['latency_p95']:.2f} s |")
    out += [
        "",
        "*captured*: the whole recorded window, so the gesture is as the model saw it in training "
        "(most windows start with the tail of an earlier movement). *isolated*: only the last "
        "movement, after rest, which is closer to the on-device test and is not how the training "
        "windows look. \"Decision after the gesture\" is counted from the end of the recorded "
        "segment, which ends while the hand is still moving.",
        "",
        "Not measured on the board.",
        "",
    ]
    return "\n".join(out)


def run(predictors, exe, seed=0, modes=MODES, hop=None):
    """`hop` must match the GR_HOP the harness was built with (default: the header's)."""
    X, y = load_dataset()
    X_test, y_test = holdout(X, y)
    X_rest = X[y == REST]
    chunks, bias = rest_chunks(X_rest), gyro_bias(X_rest)
    results = {}
    for mode in modes:
        for predict in predictors:
            trials = simulate(predict, exe, X_test, y_test, chunks, bias, mode, seed, hop)
            results[(mode, predict.name)] = metrics(trials)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write the Markdown report here")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hop", type=int, help="samples between windows (default: GR_HOP in gesture_stream.h)")
    args = ap.parse_args(argv)
    hop = args.hop or hop_from_header()
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_harness(tmp, args.hop)
        models = [TFLiteModel(DATA / "gesture_model_float32.tflite"),
                  TFLiteModel(DATA / "gesture_model_int8.tflite")]
        text = report(run(models, exe, args.seed, hop=hop), hop)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
