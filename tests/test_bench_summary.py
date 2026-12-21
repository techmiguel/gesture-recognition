"""tools/bench_summary.py parses the firmware's [BOOT]/[T]/[BENCH] lines.

The log below is synthetic (made-up numbers in the firmware's exact format),
not a measurement.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from bench_summary import row, summarize  # noqa: E402

SYNTHETIC_LOG = """\
=== BOOT ===
[BOOT] model=int8 model_bytes=122208 arena_size=307200 psram_size=8388608 heap_int_free=300000 heap_int_min=290000 psram_free=8000000 arena_used=20480 stack_free=30000
[T] n=1 pre_us=900 invoke_us=10000 window_us=1500000 class=Reposo score=0.9990
[T] n=2 pre_us=1000 invoke_us=12000 window_us=990000 class=Arriba score=0.8000
Gesture: Arriba | Confidence: 0.9500
[T] n=3 pre_us=1100 invoke_us=30000 window_us=990000 class=Arriba score=0.9500
[BENCH] n=3 model=int8 pre_us_mean=1000 pre_us_max=1100 invoke_us_mean=17333 invoke_us_max=30000 heap_int_free=299000 heap_int_min=280000 psram_free=7990000 arena_used=20480 stack_free=29000
"""


def test_summary_of_synthetic_log(tmp_path):
    log = tmp_path / "bench_int8.log"
    log.write_text("garbage before reset\n" + SYNTHETIC_LOG, encoding="utf-8")
    s = summarize(log)
    assert s["model"] == "int8" and s["n"] == 3
    assert s["invoke_med_ms"] == 12.0 and s["invoke_max_ms"] == 30.0
    assert s["pre_med_ms"] == 1.0 and s["pre_max_ms"] == 1.1
    assert s["arena_kb"] == 20.0
    assert s["heap_int_min_kb"] == 280000 / 1024
    assert s["stack_free_b"] == 29000
    assert round(s["sample_hz"], 1) == 100.0  # 99 intervals in 0.99 s, first window skipped


SLIDING_LOG = """\
[BOOT] model=float32 model_bytes=447224 arena_size=307200 psram_size=8388608 hop=10 vote_threshold=0.90 end_quiet=4 max_event=30 heap_int_free=300000 heap_int_min=290000 psram_free=8000000 arena_used=20480 stack_free=30000
[T] n=1 pre_us=900 invoke_us=20000 window_us=990000 class=Reposo score=0.9990
[T] n=2 pre_us=900 invoke_us=21000 window_us=990000 class=Arriba score=0.9700
[G] n=2 class=Arriba score=0.9700 votes=5 windows=12
Gesture: Arriba | Confidence: 0.9700
[BENCH] n=2 model=float32 pre_us_mean=900 pre_us_max=900 invoke_us_mean=20500 invoke_us_max=21000 dropped=0 backlog=1 heap_int_free=299000 heap_int_min=280000 psram_free=7990000 arena_used=20480 stack_free=29000
[BENCH] n=4 model=float32 pre_us_mean=900 pre_us_max=900 invoke_us_mean=20500 invoke_us_max=21000 dropped=3 backlog=0 heap_int_free=299000 heap_int_min=280000 psram_free=7990000 arena_used=20480 stack_free=29000
"""


def test_dropped_samples_column(tmp_path):
    new, old = tmp_path / "sliding.log", tmp_path / "old.log"
    new.write_text(SLIDING_LOG, encoding="utf-8")
    old.write_text(SYNTHETIC_LOG, encoding="utf-8")
    assert summarize(new)["dropped"] == 3
    assert summarize(old)["dropped"] is None
    assert row(summarize(new)).endswith("| 3 | `sliding.log` |")
    assert row(summarize(old)).endswith("| – | `old.log` |")
