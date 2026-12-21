# Bench day

Everything that is still `TBD` in this repository comes from three tests on the board. This page says how to run each one, which file it produces and what to update afterwards. `pytest tests/test_claims.py` enforces the last part: once a test's result file is committed, it fails until every `TBD` with that test's ID is replaced.

```bash
grep -rn "TBD (GR-" README.md docs     # every figure still to fill, by test
```

Before any test: the inference firmware built with PlatformIO from `main`, the MPU6050 mounted exactly as during capture, the serial monitor closed (the scripts read the port themselves). Replace `COM3` with your port.

## GR-C4: latency and memory (about 15 minutes)

```bash
cd esp32s3_inference && pio run -e esp32s3_inference -t upload && cd ..
python tools/serial_log.py --port COM3 --seconds 300 --out server_python_capture_data/results/bench_float32.log
cd esp32s3_inference && pio run -e esp32s3_inference_int8 -t upload && cd ..
python tools/serial_log.py --port COM3 --seconds 300 --out server_python_capture_data/results/bench_int8.log
python tools/bench_summary.py server_python_capture_data/results/bench_*.log \
    --out server_python_capture_data/results/on_device_bench.md
```

Move the hand now and then during the 5 minutes, so the log has gestures as well as rest. Check the `dropped=` column first: if either build drops samples, `Invoke()` is too slow for a window every 100 ms. Rebuild that build with `-DGR_HOP=20` (add it to `build_flags` in `platformio.ini`), log it again and say in the results which hop was used.

Update: the "On-device latency and memory" table in the README, stage 4 of "Results at a glance", the two GR-C4 rows of `docs/MODEL_CARD.md`, the GR-C4 table of `docs/release-notes/v1.0.0.md` and the tensor-arena paragraph of `docs/ARCHITECTURE.md` (if the int8 arena is well under the internal heap left at boot, say so: that build would not need PSRAM). Commit the two logs and `on_device_bench.md` with them.

## GR-T1: accuracy with three people (about 30 minutes per build)

Three people, anonymous IDs only (`P1`, `P2`, `P3`): the session files are committed. Each session is 5 practice trials and 100 scored ones, with a break halfway.

```bash
python tools/protocol.py --port COM3 --person P1 --seed 1
python tools/protocol.py --port COM3 --person P2 --seed 2
python tools/protocol.py --port COM3 --person P3 --seed 3
python tools/on_device_eval.py server_python_capture_data/results/on_device_YYYYMMDD \
    --out server_python_capture_data/results/on_device_YYYYMMDD.md
```

The README and the release notes have a column for each build. Running both is the stronger result; if only one is run, say which and delete the other column rather than leaving it empty. To keep both builds apart, give each its own folder with `--out-dir`, for example `server_python_capture_data/results/on_device_YYYYMMDD_int8`, and pass that folder to `on_device_eval.py`.

Update: the "On-device accuracy" table in the README (accuracy, lowest per person, trials with no decision, and the confusion matrix from the report), stage 5 of "Results at a glance", the GR-T1 row of `docs/MODEL_CARD.md`, the GR-T1 table of `docs/release-notes/v1.0.0.md`, and the GR-T1 line of "Known limits" in `docs/DATASET.md`. Compare the result with stage 3 (87.6 % and 89.1 % from rest in simulation) and say in one sentence whether the board matches it.

## GR-D1: photo and demo clip

| File | What | Limit |
|---|---|---|
| `docs/img/setup.jpg` | The devkit and MPU6050 with the wiring visible, and the sensor's orientation readable | 1600 px wide, under 400 KB |
| `docs/img/demo.gif` | 5 to 10 s: one or two gestures and the board's `Gesture:` line appearing on screen | under 3 MB |

Update: replace the `**Demo:**` line near the top of the README (and the HTML comment above it) with both images. The same photo, cropped to 1280 × 640, makes a good social preview for the repository.

## After all three

1. `pytest tests` passes with no skipped `test_no_tbd_left_once_the_evidence_is_in`.
2. Tag `v1.0.0` as [RELEASING.md](RELEASING.md) says, and add `version: 1.0.0` and `date-released` to `CITATION.cff` in the same change that fills the release notes.
3. Update anything outside the repository that quotes these figures, so it gives the same numbers.
