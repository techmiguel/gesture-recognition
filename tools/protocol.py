"""Run the on-device accuracy test (GR-T1) for one person.

The script dictates each gesture in a seeded random order (20 repetitions of each
of the 5 classes by default) and records, with PC timestamps, every line the
inference firmware prints on the serial port next to the gesture that was asked
for. Nothing is shown about the predictions until the session ends, so the
person cannot adapt to the model.

    python tools/protocol.py --port COM3 --person P1 --seed 1

Each trial has three phases (seconds, configurable):

    prep  1.0  the next gesture is announced, hold still
    act   2.0  "NOW": do the gesture once
    still 1.2  hold still while the windows that contain the gesture are classified

Gesture onsets are therefore 4.2 s apart (the protocol asks for at least 2 s).
Every [T] line that arrives during the act or still phase of a trial belongs to
that trial. The current firmware also decides on the board, once per gesture,
and prints a [G] line about 1 s after the gesture ends; a [G] line belongs to
the trial running when it arrives or, if it arrives in the announcement of the
next trial, to the one before. How the trial's prediction is decided is in decide().

Output: one JSON Lines file per session (the raw data: session header, every
serial line, trial start and end events), by default in
server_python_capture_data/results/on_device_<YYYYMMDD>/<person>_<time>.jsonl.
tools/on_device_eval.py turns one or more of them into the results table.

The serial port is read directly, not through inference_server.py: that script
only keeps the "Gesture:" lines (score >= 0.90), so the trials where the model
did not decide would be missing, and it adds its own timestamps after parsing.
The [T] lines carry the class and score of every inference.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_summary import fields  # noqa: E402  ([T] line parser shared with GR-C4)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "server_python_capture_data" / "results"

# Same classes and order as the firmware's GESTURE_NAMES (lower case, as in the CSVs)
LABELS = ("abajo", "arriba", "derecha", "izquierda", "reposo")
REST = "reposo"
ARROWS = {"abajo": "↓", "arriba": "↑", "derecha": "→", "izquierda": "←", "reposo": "·"}
THRESHOLD = 0.90          # CONFIDENCE_THRESHOLD in esp32s3_inference.ino
FORMAT_VERSION = 1
PERSON_ID = re.compile(r"^[A-Za-z0-9_-]{1,16}$")

DEFAULT_TIMING = {"prep": 1.0, "act": 2.0, "still": 1.2}


# ── Pure helpers (tested on the host) ──────────────────────────────────────────

def make_schedule(seed, reps=20, labels=LABELS):
    """Balanced random order: each label exactly `reps` times, shuffled with `seed`."""
    order = [label for label in labels for _ in range(reps)]
    random.Random(seed).shuffle(order)
    return order


def parse_t_line(line):
    """(class, score) from a firmware [T] line, or None for any other line."""
    line = line.strip()
    if not line.startswith("[T]"):
        return None
    f = fields(line)
    if "class" not in f or "score" not in f:
        return None
    return f["class"].lower(), float(f["score"])


def parse_g_line(line):
    """(class, score) from a firmware [G] line (one decision per gesture), else None."""
    line = line.strip()
    if not line.startswith("[G]"):
        return None
    f = fields(line)
    if "class" not in f or "score" not in f:
        return None
    return f["class"].lower(), float(f["score"])


def decide(inferences, threshold=THRESHOLD, decisions=None):
    """Prediction for one trial.

    With `decisions` (the trial's [G] lines, from a firmware that decides on the
    board with a sliding window): the first decision is the prediction; with no
    decision the board reported no gesture, so the prediction is rest, unless no
    inference arrived at all (no decision). Returns (prediction, its score or
    None, number of distinct gestures decided).

    Without `decisions` (sessions recorded with the old firmware, which
    classified back-to-back 1 s windows not aligned with the gesture, so one
    gesture usually spanned two windows), from the (class, score) inferences:
      - inferences below the threshold are ignored (the firmware prints no
        "Gesture:" line for them);
      - if any confident inference is a gesture (not rest), the prediction is
        the confident gesture with the highest score;
      - otherwise, if there is a confident rest inference, the prediction is rest;
      - otherwise the trial has no decision (prediction None).
    Returns (prediction, score of that prediction or best score seen, number of
    distinct confident gesture classes).
    """
    if decisions is not None:
        distinct = len({c for c, _ in decisions if c != REST})
        if decisions:
            return decisions[0][0], decisions[0][1], distinct
        if inferences:
            return REST, None, 0
        return None, None, 0
    confident = [(c, s) for c, s in inferences if s >= threshold]
    gestures = [(c, s) for c, s in confident if c != REST]
    distinct = len({c for c, _ in gestures})
    if gestures:
        c, s = max(gestures, key=lambda x: x[1])
        return c, s, distinct
    if confident:
        return REST, max(s for _, s in confident), 0
    best = max((s for _, s in inferences), default=None)
    return None, best, 0


def read_session(path):
    """Parse a session JSONL file into its header, trials and boot/reset info."""
    header, trials, boots, end = None, {}, [], None
    serial, pauses = [], []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        ev = json.loads(raw)
        kind = ev["event"]
        if kind == "session":
            header = ev
        elif kind == "serial":
            serial.append((ev["t"], ev["line"]))
            if ev["line"].startswith("[BOOT]"):
                boots.append((ev["t"], fields(ev["line"])))
        elif kind == "trial_start":
            trials[ev["trial"]] = {"trial": ev["trial"], "label": ev["label"],
                                   "practice": ev.get("practice", False),
                                   "t_start": ev["t"], "t_end": None}
        elif kind == "trial_end":
            trials[ev["trial"]]["t_end"] = ev["t"]
        elif kind == "pause":
            pauses.append(ev["t"])
        elif kind == "end":
            end = ev
    if header is None:
        raise ValueError(f"{path}: no session header; is this a protocol.py file?")

    ordered = sorted(trials.values(), key=lambda t: t["trial"])
    starts = sorted(t["t_start"] for t in ordered)
    for tr in ordered:
        t_end = tr["t_end"] if tr["t_end"] is not None else float("inf")
        tr["inferences"] = [p for t, line in serial
                            if tr["t_start"] <= t < t_end and (p := parse_t_line(line))]
        # a decision may come after trial_end: it belongs here until the next
        # trial starts or the session pauses (the person holds still meanwhile)
        until = min([t for t in starts + pauses if t > tr["t_start"]], default=float("inf"))
        tr["decisions"] = [p for t, line in serial
                           if tr["t_start"] <= t < until and (p := parse_g_line(line))]
        tr["complete"] = tr["t_end"] is not None
    first_trial = ordered[0]["t_start"] if ordered else float("inf")
    model = boots[-1][1].get("model", "unknown") if boots else "unknown"
    return {
        # firmware with the sliding window prints hop= at boot and decides on the board
        "decides_on_board": bool(boots) and "hop" in boots[-1][1],
        "path": str(path),
        "header": header,
        "person": header["person"],
        "seed": header["seed"],
        "model": model,
        "resets": sum(1 for t, _ in boots if t >= first_trial),
        "trials": ordered,
        "aborted": end is None or end.get("aborted", False),
    }


# ── Session runner ───────────────────────────────────────────────────────────

class Session:
    """Drives one person's session. `port` needs readline() -> bytes (with a short
    timeout) and reset_input_buffer(); `clock` returns seconds. Both are swapped
    for fakes in the tests."""

    def __init__(self, port, out, *, person, seed, schedule, practice=(), timing=None,
                 threshold=THRESHOLD, break_every=50, clock=time.monotonic, say=print,
                 wait=input):
        self.port, self.out = port, out
        self.person, self.seed = person, seed
        self.schedule, self.practice = list(schedule), list(practice)
        self.timing = dict(DEFAULT_TIMING, **(timing or {}))
        self.threshold, self.break_every = threshold, break_every
        self.clock, self.say, self.wait = clock, say, wait
        self.t0 = None
        self.last_t = None        # time of the last [T] line
        self.warned_silent = False

    def now(self):
        return self.clock() - self.t0

    def log(self, event, **data):
        self.out.write(json.dumps({"event": event, "t": round(self.now(), 4), **data},
                                  ensure_ascii=False) + "\n")
        self.out.flush()

    def poll(self):
        raw = self.port.readline()
        if not raw:
            return None
        line = raw.decode("utf-8", errors="replace").rstrip()
        if not line:
            return None
        self.log("serial", line=line)
        if line.startswith("[T]"):
            self.last_t = self.now()
            self.warned_silent = False
        elif line.startswith(("[BOOT]", "ERROR", "=== BOOT")) and self.t0 is not None:
            self.say(f"  serial: {line}")
        return line

    def spin(self, until):
        """Read the port until session time `until`."""
        while self.now() < until:
            self.poll()
            if (self.last_t is not None and not self.warned_silent
                    and self.now() - self.last_t > 3.0):
                self.say("  WARNING: no inference from the board for 3 s (check the cable)")
                self.warned_silent = True

    def wait_for_board(self, timeout=20.0):
        """Opening the port resets the ESP32-S3: wait for [BOOT], then for a [T] line."""
        booted = False
        while self.now() < timeout:
            line = self.poll()
            if line and line.startswith("ERROR"):
                raise SystemExit(f"The board reported: {line}")
            if line and line.startswith("[BOOT]"):
                booted = True
                self.say(f"  {line.split(' arena_size')[0]}")
            if booted and line and line.startswith("[T]"):
                return
        raise SystemExit("No [BOOT] and [T] lines from the board. Is the inference "
                         "firmware (esp32s3_inference) flashed and the port right?")

    def trial(self, index, label, total, practice):
        tag = "practice" if practice else f"{index + 1}/{total}"
        p, a, s = self.timing["prep"], self.timing["act"], self.timing["still"]
        start = self.now()
        self.say(f"[{tag:>8}]  next: {ARROWS[label]} {label.upper():<10} (hold still)")
        self.spin(start + p)
        self.log("trial_start", trial=index, label=label, practice=practice)
        self.say(f"{'':12}>>> {ARROWS[label]} {label.upper()} NOW <<<\a")
        self.spin(start + p + a)
        self.say(f"{'':12}hold still")
        self.spin(start + p + a + s)
        self.log("trial_end", trial=index)

    def pause(self):
        self.log("pause")
        self.say("\nBreak. Press Enter to continue.")
        self.wait()
        self.port.reset_input_buffer()   # lines buffered during the break are stale
        self.log("resume")
        self.say("Hold still...")
        self.spin(self.now() + 2.0)

    def run(self):
        self.t0 = self.clock()
        self.log("session", version=FORMAT_VERSION, person=self.person, seed=self.seed,
                 schedule=self.schedule, practice_trials=len(self.practice),
                 timing=self.timing, threshold=self.threshold,
                 started=datetime.now().isoformat(timespec="seconds"))
        aborted = True
        done = 0
        try:
            self.say("Waiting for the board (opening the port resets it)...")
            self.wait_for_board()
            total = len(self.schedule)
            for i, label in enumerate(self.practice):
                self.trial(-(len(self.practice) - i), label, total, practice=True)
            if self.practice:
                self.say("\nPractice over. The test starts now.")
                self.spin(self.now() + 2.0)
            for i, label in enumerate(self.schedule):
                if i and self.break_every and i % self.break_every == 0:
                    self.pause()
                self.trial(i, label, total, practice=False)
                done = i + 1
            aborted = False
        except KeyboardInterrupt:
            self.say("\nStopped. The trials done so far are saved.")
        finally:
            self.log("end", completed=done, aborted=aborted)
        return done


def trial_prediction(session, trial, threshold=THRESHOLD):
    """decide() for one trial of a session read with read_session()."""
    decisions = trial["decisions"] if session.get("decides_on_board") else None
    return decide(trial["inferences"], threshold, decisions)


def summary_line(session, threshold=THRESHOLD):
    """One line for the console at the end of a session."""
    scored = [t for t in session["trials"] if not t["practice"] and t["complete"]]
    preds = [trial_prediction(session, t, threshold)[0] for t in scored]
    correct = sum(p == t["label"] for p, t in zip(preds, scored))
    none = sum(p is None for p in preds)
    n = len(scored) or 1
    return (f"{session['person']} ({session['model']}): {correct}/{len(scored)} correct "
            f"({100 * correct / n:.1f}%), {none} without decision, {session['resets']} board resets")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", required=True, help="e.g. COM3 or /dev/ttyUSB0")
    ap.add_argument("--person", required=True,
                    help="anonymous ID such as P1 (letters, digits, - and _; no names: the results are public)")
    ap.add_argument("--seed", type=int, help="seed for the gesture order (default: random, saved in the file)")
    ap.add_argument("--reps", type=int, default=20, help="repetitions of each gesture (default 20)")
    ap.add_argument("--practice", type=int, default=5, help="unscored practice trials first (default 5)")
    ap.add_argument("--break-every", type=int, default=50, help="pause every N trials (0 = never)")
    ap.add_argument("--prep", type=float, default=DEFAULT_TIMING["prep"])
    ap.add_argument("--act", type=float, default=DEFAULT_TIMING["act"])
    ap.add_argument("--still", type=float, default=DEFAULT_TIMING["still"])
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out-dir", type=Path,
                    default=RESULTS / f"on_device_{datetime.now():%Y%m%d}")
    args = ap.parse_args(argv)

    if not PERSON_ID.match(args.person):
        ap.error("--person must be 1-16 letters, digits, '-' or '_' (e.g. P1)")
    if args.act + args.still + args.prep < 2.0:
        ap.error("prep + act + still must be at least 2 s (protocol: >= 2 s between gestures)")
    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(1_000_000)
    schedule = make_schedule(seed, args.reps)
    practice = make_schedule(seed + 1_000_000, -(-args.practice // len(LABELS)))[:args.practice]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.person}_{datetime.now():%H%M%S}.jsonl"

    import serial  # pyserial; only needed with the board connected

    print(f"Person {args.person}, seed {seed}, {len(schedule)} trials "
          f"({args.reps} per gesture) after {len(practice)} practice trials.")
    print("Mount the IMU exactly as during data capture. Gestures are done once, "
          "on 'NOW', then hold still.")
    print(f"Raw data: {path}")
    input("Press Enter to open the port and start...")

    with serial.Serial(args.port, args.baud, timeout=0.05) as port, \
            open(path, "x", encoding="utf-8") as out:
        Session(port, out, person=args.person, seed=seed, schedule=schedule,
                practice=practice, break_every=args.break_every,
                timing={"prep": args.prep, "act": args.act, "still": args.still}).run()

    print("\n" + summary_line(read_session(path)))
    print(f"Saved {path}")
    print("When all sessions are done: python tools/on_device_eval.py "
          f"{args.out_dir.as_posix()} --out {args.out_dir.as_posix()}.md")


if __name__ == "__main__":
    main(sys.argv[1:])
