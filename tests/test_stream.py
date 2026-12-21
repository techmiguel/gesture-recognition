"""The inference firmware's sliding window and gesture decision, run on the host.

esp32s3_inference/gesture_stream.h is compiled with tests/host/stream_harness.cpp,
so these tests exercise the firmware's own C++, not a Python copy of it. The last
test replays the published holdout windows as continuous IMU streams
(tools/stream_sim.py) with both published models; it is a simulation on recorded
data, not a measurement on the board.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import stream_sim  # noqa: E402

DATA = ROOT / "server_python_capture_data"


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    return stream_sim.build_harness(tmp_path_factory.mktemp("harness"))


def decide(harness, rows):
    """rows: (class, score) per window of one stream."""
    probs = []
    for c, score in rows:
        p = np.full(5, (1 - score) / 4, dtype=np.float32)
        p[c] = score
        probs.append(p)
    return stream_sim.harness_decide(harness, [np.array(probs)])[0]


ARRIBA, DERECHA, REST = 1, 2, 4


def test_ring_gives_the_last_100_samples_every_hop(harness):
    stream = np.random.default_rng(0).normal(size=(437, 6)).astype(np.float32)
    counts, windows = stream_sim.harness_windows(harness, stream)
    hop = stream_sim.hop_from_header()
    ends, expected = stream_sim.sliding_windows(stream, hop)
    assert hop == 10
    assert list(counts) == list(ends) == list(range(100, 438, 10))
    np.testing.assert_array_equal(windows, expected)   # oldest sample first, no gaps


def test_one_decision_per_gesture(harness):
    rows = [(REST, 0.99)] * 5 + [(ARRIBA, 0.97)] * 6 + [(REST, 0.99)] * 10
    # opened by the first vote (window 5), closed by the 4th window without one (14)
    assert decide(harness, rows) == [(14, ARRIBA, 6, 10, pytest.approx(0.97, abs=1e-6))]


def test_majority_wins_over_misaligned_windows(harness):
    # start and end of the gesture seen as derecha, the aligned windows as arriba
    rows = ([(DERECHA, 0.95)] * 2 + [(ARRIBA, 0.92)] * 5 + [(REST, 0.6)]
            + [(DERECHA, 0.99)] * 2 + [(REST, 0.99)] * 4)
    (d,) = decide(harness, rows)
    assert d[1] == ARRIBA and d[2] == 5


def test_ties_go_to_the_higher_summed_score(harness):
    rows = [(DERECHA, 0.91)] * 3 + [(ARRIBA, 0.99)] * 3 + [(REST, 0.99)] * 4
    assert decide(harness, rows)[0][1] == ARRIBA


def test_unsure_and_rest_windows_decide_nothing(harness):
    rows = [(REST, 0.99)] * 20 + [(ARRIBA, 0.89)] * 10 + [(REST, 0.5)] * 5
    assert decide(harness, rows) == []


def test_short_gaps_do_not_split_a_gesture(harness):
    rows = [(ARRIBA, 0.97)] * 3 + [(REST, 0.99)] * 3 + [(ARRIBA, 0.97)] * 3 + [(REST, 0.99)] * 4
    assert len(decide(harness, rows)) == 1


def test_long_movement_is_cut_at_max_event(harness):
    rows = [(DERECHA, 0.97)] * 65 + [(REST, 0.99)] * 4
    assert [(w, c, windows) for w, c, _, windows, _ in decide(harness, rows)] == [
        (29, DERECHA, 30), (59, DERECHA, 30), (68, DERECHA, 9)]


@pytest.fixture(scope="module")
def simulation(harness):
    models = [stream_sim.TFLiteModel(DATA / "gesture_model_float32.tflite"),
              stream_sim.TFLiteModel(DATA / "gesture_model_int8.tflite")]
    return stream_sim.run(models, harness)


@pytest.mark.parametrize("model", ["float32", "int8"])
def test_sliding_window_on_recorded_gestures(simulation, model, capsys):
    m = simulation[("captured", model)]
    with capsys.disabled():   # the figures for results/streaming_sim.md, in the CI log
        print(f"\n[stream_sim] {model}: " + ", ".join(f"{k}={v}" for k, v in m.items()))
    assert m["n"] == 201
    # Gestures as captured for training: the sliding window has to find them all
    # (the model gets 198/201 of these windows right when it sees them whole)
    assert m["correct"] >= 196
    assert m["false_on_rest"] == 0 and m["extra"] <= 2
    # and clearly beat the back-to-back windows, which cut the gesture
    assert m["correct"] - m["old_correct"] >= 20
    # a decision within 1.5 s of the end of the recorded gesture, so before the
    # next trial of tools/protocol.py starts
    assert m["latency_p95"] < 1.5


def test_hop_20_is_a_working_fallback(tmp_path, capsys):
    """If Invoke() is too slow for a window every 100 ms, -DGR_HOP=20 is the way out."""
    exe = stream_sim.build_harness(tmp_path, hop=20)
    stream = np.random.default_rng(1).normal(size=(250, 6)).astype(np.float32)
    counts, _ = stream_sim.harness_windows(exe, stream)
    assert list(counts) == [100, 120, 140, 160, 180, 200, 220, 240]
    model = stream_sim.TFLiteModel(DATA / "gesture_model_float32.tflite")
    m = stream_sim.run([model], exe, modes=("captured",), hop=20)[("captured", "float32")]
    with capsys.disabled():
        print("\n[stream_sim] hop=20 float32: " + ", ".join(f"{k}={v}" for k, v in m.items()))
    assert m["correct"] >= 196 and m["false_on_rest"] == 0 and m["latency_p95"] < 2.0


def test_report_covers_both_streams_and_models(simulation, capsys):
    text = stream_sim.report(simulation, stream_sim.hop_from_header())
    for row in ("| captured | float32 |", "| captured | int8 |",
                "| isolated | float32 |", "| isolated | int8 |"):
        assert row in text
    with capsys.disabled():
        print("\n" + text)
    # The committed report, which the README and the model card quote, is this run
    committed = (DATA / "results" / "streaming_sim.md").read_text()
    assert text.strip() == committed.strip(), (
        "results/streaming_sim.md is out of date: python tools/stream_sim.py "
        "--out server_python_capture_data/results/streaming_sim.md")
