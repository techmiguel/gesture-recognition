"""The host side of tools/qemu_run.py (no QEMU needed): how the recorded streams
are turned into the firmware's input and how its decisions are mapped back to
trials. The QEMU run itself is the "QEMU" workflow."""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qemu_run  # noqa: E402
import stream_sim  # noqa: E402

HOP, WINDOW = 10, 100


def test_trials_start_on_the_hop_and_keep_their_samples():
    rng = np.random.default_rng(1)
    streams = [rng.normal(size=(n, 6)).astype(np.float32) for n in (437, 512, 380, 401)]
    stream, starts = qemu_run.assemble(streams, HOP)
    assert starts[0] == 0
    for s, start in zip(streams, starts):
        assert start % HOP == 0
        np.testing.assert_array_equal(stream[start:start + len(s)], s)
    # the firmware windows inside a trial are the simulation's windows of that trial
    ends, wins = stream_sim.sliding_windows(stream, HOP)
    for s, start in zip(streams, starts):
        sim_ends, sim_wins = stream_sim.sliding_windows(s, HOP)
        k = np.searchsorted(ends, start + WINDOW)
        np.testing.assert_array_equal(wins[k:k + len(sim_wins)], sim_wins)
    # the run ends on a [BENCH] line, whose dropped= counts the whole run
    assert len(ends) % qemu_run.BENCH_EVERY == 0
    assert ends[-1] == len(stream)


def test_raw_registers_round_trip_within_half_an_lsb():
    X, _ = stream_sim.load_dataset()
    v = X.reshape(-1, 6)[::7]
    back = qemu_run.from_raw(qemu_run.to_raw(v))
    assert np.max(np.abs(back[:, :3] - v[:, :3])) <= 0.5 / 16384 + 1e-6
    assert np.max(np.abs(back[:, 3:] - v[:, 3:])) <= 0.5 / 131 + 3e-5   # float32 rounding of values up to 250


def test_sketch_normalization_matches_norm_params():
    mean, std = qemu_run.sketch_norm()
    p = np.load(ROOT / "server_python_capture_data" / "norm_params.npz")
    np.testing.assert_allclose(mean, p["mean"].reshape(6), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(std, p["std"].reshape(6), rtol=1e-5, atol=1e-6)


def test_class_names_are_the_sketchs():
    text = (ROOT / "esp32s3_inference" / "esp32s3_inference.ino").read_text(encoding="utf-8")
    names = re.search(r"GESTURE_NAMES\[NUM_CLASSES\]\s*=\s*\{([^}]*)\}", text).group(1)
    assert [n.strip().strip('"') for n in names.split(",") if n.strip()] == qemu_run.CLASS_NAMES


def test_decisions_go_to_the_trial_where_their_event_started():
    starts, lengths = [0, 500, 1000], [495, 497, 500]
    # [G] n = inference count; window n ends at sample WINDOW + (n - 1) * HOP
    decisions = [
        dict(n=30, cls=1, votes=5, windows=8),    # event from window 23 (ends at 320): trial 0
        dict(n=52, cls=2, votes=3, windows=6),    # first window ends at 560: trial 1
        dict(n=93, cls=0, votes=4, windows=10),   # first window ends at 930: trial 1, decided in trial 2
    ]
    per = qemu_run.attribute(decisions, starts, lengths, HOP)
    assert per[0] == [("arriba", 390, 5)]
    assert per[1] == [("derecha", 110, 3), ("abajo", 520, 4)]
    assert per[2] == []
