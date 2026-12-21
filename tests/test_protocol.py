"""tools/protocol.py and tools/on_device_eval.py, the software of the on-device test (GR-T1).

A fake board stands in for the ESP32-S3: it prints [BOOT] and one [T] line per
1 s window in the old firmware's format, and "sees" a gesture when the session
announces it. A second fake prints what the current firmware prints: a [T] line
every 100 ms and one [G] decision per gesture. Everything here is synthetic;
none of it is a measurement.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import on_device_eval  # noqa: E402
from protocol import (LABELS, Session, decide, make_schedule, parse_g_line,  # noqa: E402
                      parse_t_line, read_session, summary_line)

TIMING = {"prep": 1.0, "act": 2.0, "still": 1.2}


class FakeBoard:
    """Serial port + clock. Windows end every second; a gesture done at NOW + 0.4 s
    for 0.8 s is classified as `confuse.get(label, label)` in the window that holds
    most of it, at low confidence in the window with the rest, and rest otherwise.
    For `silent_labels` every window of the trial is below the threshold."""

    def __init__(self, confuse=None, silent_labels=(), boot_at=0.5, first_window=1.5):
        self.t = 0.0
        self.confuse = confuse or {}
        self.silent = set(silent_labels)
        self.queue = [(boot_at, "=== BOOT ==="),
                      (boot_at, "[BOOT] model=int8 model_bytes=122208 arena_size=307200 "
                                "psram_size=8388608 heap_int_free=1 heap_int_min=1 psram_free=1 "
                                "arena_used=1 stack_free=1")]
        self.next_window = first_window
        self.n = 0
        self.gestures = []   # (time of NOW, label)
        self.resets = 0

    def clock(self):
        return self.t

    def say(self, msg):
        if "NOW" in msg:
            label = msg.split()[2].lower()
            self.gestures.append((self.t, label))

    def _window(self, end):
        start = end - 1.0
        for go, label in self.gestures:
            if label in self.silent and go < end <= go + 3.4:
                return label.capitalize(), 0.55   # unsure during the whole trial
            overlap = min(end, go + 1.2) - max(start, go + 0.4)
            if overlap > 0:
                shown = self.confuse.get(label, label).capitalize()
                return shown, 0.97 if overlap >= 0.4 else 0.62
        return "Reposo", 0.995

    def readline(self):
        self.t += 0.05
        while self.next_window <= self.t:
            self.n += 1
            cls, score = self._window(self.next_window)
            self.queue.append((self.next_window + 0.02,
                               f"[T] n={self.n} pre_us=900 invoke_us=12000 window_us=990000 "
                               f"class={cls} score={score:.4f}"))
            self.next_window += 1.0
        if self.queue and self.queue[0][0] <= self.t:
            return (self.queue.pop(0)[1] + "\r\n").encode()
        return b""

    def reset_input_buffer(self):
        self.resets += 1


class FakeSlidingBoard(FakeBoard):
    """The current firmware: [BOOT] with hop=, a [T] line every 100 ms (rest; the
    window-level classes do not matter for the scoring) and one [G] decision per
    gesture `delay[label]` s after NOW (default 2.2 s), as `confuse.get(label, label)`.
    Labels in `missed` get no decision; rest never does."""

    def __init__(self, confuse=None, missed=(), delay=None):
        super().__init__(confuse=confuse, first_window=1.5)
        self.queue[1] = (self.queue[1][0], self.queue[1][1] + " hop=10 vote_threshold=0.90 "
                         "end_quiet=4 max_event=30")
        self.missed, self.delay = set(missed), delay or {}

    def say(self, msg):
        if "NOW" in msg:
            label = msg.split()[2].lower()
            if label != "reposo" and label not in self.missed:
                shown = self.confuse.get(label, label).capitalize()
                t = self.t + self.delay.get(label, 2.2)
                self.queue.append((t, f"[G] n=1 class={shown} score=0.9700 votes=5 windows=12"))
                self.queue.sort(key=lambda q: q[0])

    def readline(self):
        self.t += 0.05
        while self.next_window <= self.t:
            self.n += 1
            self.queue.append((self.next_window + 0.01,
                               f"[T] n={self.n} pre_us=900 invoke_us=12000 window_us=990000 "
                               f"class=Reposo score=0.9950"))
            self.queue.sort(key=lambda q: q[0])
            self.next_window += 0.1
        if self.queue and self.queue[0][0] <= self.t:
            return (self.queue.pop(0)[1] + "\r\n").encode()
        return b""


def run_session(tmp_path, person="P1", seed=7, reps=2, practice=3, board=None, **kw):
    board = board or FakeBoard()
    path = tmp_path / f"{person}.jsonl"
    schedule = make_schedule(seed, reps)
    with open(path, "w", encoding="utf-8") as out:
        Session(board, out, person=person, seed=seed, schedule=schedule,
                practice=make_schedule(seed + 1, 1)[:practice], timing=TIMING,
                clock=board.clock, say=board.say, wait=lambda: None, **kw).run()
    return path, schedule, board


def test_schedule_is_balanced_and_reproducible():
    s = make_schedule(3)
    assert len(s) == 100 and all(s.count(label) == 20 for label in LABELS)
    assert s == make_schedule(3) and s != make_schedule(4)


def test_parse_t_line():
    line = "[T] n=4 pre_us=1000 invoke_us=12000 window_us=990000 class=Izquierda score=0.9312"
    assert parse_t_line(line) == ("izquierda", 0.9312)
    assert parse_t_line("Gesture: Arriba | Confidence: 0.9500") is None
    assert parse_t_line("[BENCH] n=10 model=int8") is None


@pytest.mark.parametrize("inferences, expected", [
    ([("reposo", 0.99), ("arriba", 0.97), ("reposo", 0.99)], "arriba"),      # gesture beats rest
    ([("arriba", 0.62), ("arriba", 0.95)], "arriba"),
    ([("abajo", 0.91), ("arriba", 0.98)], "arriba"),                         # highest confident score
    ([("reposo", 0.99), ("reposo", 0.98)], "reposo"),
    ([("arriba", 0.89), ("reposo", 0.70)], None),                            # nothing confident
    ([], None),
])
def test_decide(inferences, expected):
    assert decide(inferences)[0] == expected


def test_decide_counts_conflicting_gestures():
    assert decide([("abajo", 0.91), ("arriba", 0.98)])[2] == 2


def test_session_labels_every_trial(tmp_path):
    path, schedule, _ = run_session(tmp_path)
    s = read_session(path)
    assert s["person"] == "P1" and s["seed"] == 7 and s["model"] == "int8"
    assert s["resets"] == 0 and not s["aborted"]
    scored = [t for t in s["trials"] if not t["practice"]]
    assert [t["label"] for t in scored] == schedule
    assert len([t for t in s["trials"] if t["practice"]]) == 3
    for t in scored:
        assert 2 <= len(t["inferences"]) <= 4      # 3.2 s of windows per trial
        assert decide(t["inferences"])[0] == t["label"]


def test_raw_file_keeps_every_serial_line(tmp_path):
    path, _, board = run_session(tmp_path, reps=1, practice=0)
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    serial = [e for e in events if e["event"] == "serial"]
    assert sum(e["line"].startswith("[T]") for e in serial) == board.n - len(board.queue)
    assert events[0]["event"] == "session" and events[-1]["event"] == "end"
    assert all(a["t"] <= b["t"] for a, b in zip(events, events[1:]))


def test_breaks_flush_stale_serial_input(tmp_path):
    _, _, board = run_session(tmp_path, reps=2, practice=0, break_every=4)
    assert board.resets == 2   # after trials 4 and 8 of 10


def test_eval_report(tmp_path):
    # P1 perfect; P2's board confuses arriba with abajo and never decides on derecha
    p1, _, _ = run_session(tmp_path, person="P1", seed=1)
    p2, _, _ = run_session(tmp_path, person="P2", seed=2,
                           board=FakeBoard(confuse={"arriba": "abajo"}, silent_labels={"derecha"}))
    out = tmp_path / "on_device_test.md"
    text = on_device_eval.main([str(tmp_path), "--out", str(out)])   # a directory: every .jsonl

    rows = list(csv.DictReader(open(tmp_path / "on_device_test_trials.csv", encoding="utf-8")))
    assert len(rows) == 20
    p2_rows = [r for r in rows if r["person"] == "P2"]
    assert all(r["prediction"] == "abajo" for r in p2_rows if r["label"] == "arriba")
    assert all(r["prediction"] == "no decision" for r in p2_rows if r["label"] == "derecha")

    m = on_device_eval.metrics(on_device_eval.score_sessions([read_session(p2)]))
    assert (m["n"], m["correct"], m["none"]) == (10, 6, 2)
    assert m["acc"] == 60.0 and m["none_rate"] == 20.0 and m["acc_decided"] == 75.0

    assert "| P1 | 1 | 10 | 10 | 100.0% | 0.0% (0) | 100.0% |" in text
    assert "| P2 | 2 | 10 | 6 | 60.0% | 20.0% (2) | 75.0% |" in text
    assert "| arriba | 2 | 2 | 0 | 0 | 0 | 0 | 50.0% |" in text     # true arriba: 2 right, 2 as abajo
    assert "| derecha | 0 | 0 | 2 | 0 | 0 | 2 | 50.0% |" in text
    assert "[`P2.jsonl`](P2.jsonl)" in text
    assert "Accuracy 80.0%" in text and out.read_text(encoding="utf-8") == text


def test_parse_g_line():
    assert parse_g_line("[G] n=40 class=Izquierda score=0.9731 votes=6 windows=13") == ("izquierda", 0.9731)
    assert parse_g_line("[T] n=1 class=Arriba score=0.99") is None
    assert parse_g_line("Gesture: Arriba | Confidence: 0.9700") is None


def test_decide_with_board_decisions():
    rest = [("reposo", 0.99)]
    assert decide(rest, decisions=[("arriba", 0.97)]) == ("arriba", 0.97, 1)
    assert decide(rest, decisions=[("abajo", 0.95), ("arriba", 0.99)]) == ("abajo", 0.95, 2)
    assert decide(rest, decisions=[]) == ("reposo", None, 0)          # board saw no gesture
    assert decide([], decisions=[]) == (None, None, 0)                # board silent
    # the window-level lines do not override the board's decision
    assert decide([("derecha", 0.99)], decisions=[]) == ("reposo", None, 0)


def test_board_decisions_score_the_session(tmp_path):
    # izquierda decided late (after the trial's still phase, before the next trial),
    # derecha never decided, arriba decided as abajo
    board = FakeSlidingBoard(confuse={"arriba": "abajo"}, missed={"derecha"},
                             delay={"izquierda": 3.6})
    path, schedule, _ = run_session(tmp_path, reps=2, practice=0, board=board)
    session = read_session(path)
    assert session["decides_on_board"]
    rows = on_device_eval.score_sessions([session])
    expect = {"abajo": "abajo", "arriba": "abajo", "derecha": "reposo",
              "izquierda": "izquierda", "reposo": "reposo"}
    assert [r["prediction"] for r in rows] == [expect[label] for label in schedule]
    assert all(r["decided_on_board"] == 1 for r in rows)
    assert summary_line(session).startswith("P1 (int8): 6/10 correct")
    text = on_device_eval.report([session], rows, 0.9, "t.csv")
    assert "first `[G]` decision" in text and "old firmware" not in text


def test_old_sessions_keep_the_old_rule(tmp_path):
    path, _, _ = run_session(tmp_path, reps=1, practice=0)
    session = read_session(path)
    assert not session["decides_on_board"]
    text = on_device_eval.report([session], on_device_eval.score_sessions([session]), 0.9, "t.csv")
    assert "old firmware" in text and "`[G]`" not in text


def test_wilson_interval():
    lo, hi = on_device_eval.wilson(290, 300)
    assert 93.9 < lo < 94.1 and 97.9 < hi < 98.2
