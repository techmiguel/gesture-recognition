[![CI](https://github.com/techmiguel/gesture-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/techmiguel/gesture-recognition/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Platform-ESP32--S3-blue)](https://www.espressif.com/en/products/socs/esp32-s3)
[![Framework](https://img.shields.io/badge/Framework-TFLite--Micro-green)](https://github.com/tensorflow/tflite-micro)
[![Language](https://img.shields.io/badge/Language-C%2B%2B%20%7C%20Python-orange)](.)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

# Gesture recognition on an ESP32-S3 with TFLite Micro

A five-class hand-gesture classifier (down, up, right, left, rest) that runs entirely on an ESP32-S3 with an MPU6050. A Conv1D model of 110K parameters reads the last second of 6-axis IMU data every 100 ms and the firmware gives one decision per gesture. Everything needed to rebuild it is here: the capture firmware, the dataset, training, int8 quantization, the inference firmware, host tests, release images and a custom board.

What this repository adds to the usual TinyML demo is the evidence. Accuracy is reported on a split with no shared samples between training and test, next to the optimistic random split. The firmware's windowing and decision code is plain C++ that also compiles on a PC, so it is tested on recorded gestures before it touches a board. CI checks that the C arrays in the firmware are byte-for-byte the published models, that the firmware's normalization constants and class order match training, and that every figure quoted in this README, the [model card](docs/MODEL_CARD.md) and the release notes matches the result file it comes from. What has not been measured yet says so, with the ID of the test that will measure it.

<!-- GR-D1: replace the next line with the demo GIF and the setup photo (docs/img/demo.gif, docs/img/setup.jpg) -->
**Demo:** TBD (GR-D1)

## Results at a glance

Each stage is a harder test than the one before it. The offline stages are on the published data; the last two are on the board.

| Stage | What is measured | float32 | int8 | Evidence |
|---|---|---|---|---|
| 1. Offline, random split | 201 held-out windows, published model | 98.5% (198/201) | 98.5% (198/201) | [`int8_holdout.json`](server_python_capture_data/results/int8_holdout.json) |
| 2. Offline, no shared samples | Time-block split, 5 training seeds | **98.0% ± 0.4%** | 98.2% ± 0.3% (float32 of the same retrained runs: 98.3% ± 0.5%) | [`block_split.md`](server_python_capture_data/results/block_split.md), [`int8.md`](server_python_capture_data/results/int8.md) |
| 3. Firmware logic on recorded streams | Sliding window and decision in the firmware's C++, gestures as captured / done from rest | 98.0% / 87.6% | 98.0% / 89.1% | [`streaming_sim.md`](server_python_capture_data/results/streaming_sim.md) |
| 4. On the ESP32-S3 | `Invoke()` time, tensor arena used | TBD (GR-C4) | TBD (GR-C4) | `results/on_device_bench.md` |
| 5. On the device, three people | Accuracy over 300 prompted trials | TBD (GR-T1) | TBD (GR-T1) | `results/on_device_<date>.md` |
| | Model size | 437 KB | 119 KB | `.tflite` files |

Stage 2 is the figure to quote offline. Stage 3 already shows the main risk for stage 5: the training windows were captured during back-to-back gestures, so a gesture done from rest is harder for the model ([why](#streaming-simulation-the-firmwares-windowing-on-recorded-gestures)).

## How it works

```
╔═══════════════════════════ PHASE 1 — DATA CAPTURE ════════════════════════════╗
║                                                                                ║
║  [MPU6050] ──I2C 400kHz──► [ESP32-S3]  ──WiFi WebSocket :8765──► [capture_server.py]
║   ±2g / ±250°/s             100 Hz, 6 axes                        deque(maxlen=100)
║                              micros()-timed                        50% overlap
║                                                                    keypress → CSV
╚════════════════════════════════════════════════════════════════════════════════╝

╔═══════════════════════════ PHASE 2 — TRAINING ═════════════════════════════════╗
║                                                                                ║
║  data_*.csv ──► [train.py] ──► gesture_model.h  (C array, 437 KB)             ║
║                  Z-score norm    norm_params.npz  (mean/std → hardcoded in fw) ║
║                  Conv1D ×2       gesture_model_float32.tflite                  ║
║                  TFLite float32 export                                         ║
╚════════════════════════════════════════════════════════════════════════════════╝

╔═══════════════════════════ PHASE 3 — ON-DEVICE INFERENCE ══════════════════════╗
║                                                                                ║
║  [MPU6050] ──I2C──► [ESP32-S3 TFLite Micro] ──Serial 115200──► [inference_server.py]
║   100 Hz              300 KB tensor arena in PSRAM              CSV log + console
║                        ps_malloc(), Invoke() every 100 ms       1 decision per gesture
╚════════════════════════════════════════════════════════════════════════════════╝
```

The capture firmware streams 100 Hz IMU data over Wi-Fi to a Python labeling server; `train.py` trains and exports the model as a C array; the inference firmware samples the IMU in its own FreeRTOS task, classifies the last 100 samples every 10 samples with TFLite Micro (tensor arena in PSRAM) and groups the confident windows into one decision per gesture. The model, the training pipeline, the TFLite Micro setup, float32 against int8 and the sliding window are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Hardware

| Component | Part | Role |
|---|---|---|
| MCU | ESP32-S3 DevKit with 8 MB octal (OPI) PSRAM | Inference, Wi-Fi during capture, I2C master |
| IMU | MPU6050 | Accelerometer ±2 g and gyroscope ±250 °/s, DLPF ~44 Hz |
| Bus | I2C at 400 kHz | SDA to GPIO 8, SCL to GPIO 9, 3.3 V |

The sensor must be mounted as it was during capture: the model has only seen one orientation.

A custom board for it, [GR-H1](hardware/RESULTS.md) (ESP32-S3-WROOM-1-N8R8, MPU-6050, USB-C, 1S LiPo charger, 34 × 54 mm), is designed in KiCad with fabrication files and passes the `fab` gate of its automated design checks in CI. It is a design only: not fabricated or tested.

<img src="hardware/docs/pcb-front.png" alt="GR-H1 board, front (render)" width="360">

## Quick start

Check every published figure on a PC, no board needed (`g++` is needed for the streaming test):

```bash
git clone https://github.com/techmiguel/gesture-recognition && cd gesture-recognition
pip install -r tests/requirements.txt
pytest tests
python tools/stream_sim.py          # the firmware's windowing on the recorded gestures
```

Flash the inference firmware and watch the decisions (PlatformIO, pinned versions):

```bash
pip install platformio
cd esp32s3_inference
pio run -e esp32s3_inference -t upload       # or -e esp32s3_inference_int8
pio device monitor                           # 115200 baud: [T] per window, [G] and Gesture: per gesture
```

Arduino IDE works too. Capturing your own data, training and the PC-side tools are in [docs/USAGE.md](docs/USAGE.md). From v1.0.0 on, each release carries ready-to-flash factory images of both builds, built by CI from the tag ([docs/RELEASING.md](docs/RELEASING.md)).

## How the numbers are checked

Every figure in this README has a file behind it in [`server_python_capture_data/results/`](server_python_capture_data/results/) and a command that rebuilds that file:

| Figure | Command | Result file | Checked in CI by |
|---|---|---|---|
| Random holdout, float32 | `python train.py` (retrains) | `gesture_model_float32.tflite` | `tests/test_model.py` reruns the published model |
| Random holdout, int8 | `python quantize.py` | `results/int8_holdout.json` | `tests/test_model.py` |
| Time-block split | `python train.py --split block --seed N`, N = 1..5 | `results/block_split_runs.jsonl` | `tests/test_claims.py` |
| float32 against int8, retrained | the same with `--int8` | `results/int8_block_runs.jsonl` | `tests/test_claims.py` |
| Streaming simulation | `python tools/stream_sim.py --out …` | `results/streaming_sim.md` | `tests/test_stream.py` reruns it |
| Dataset facts (overlap, movement at the window edges) | `python tools/dataset_stats.py --out …` | `results/dataset_stats.md` | `tests/test_claims.py` recomputes them |
| Latency and memory on the board | `tools/serial_log.py`, `tools/bench_summary.py` | `results/on_device_bench.md` | `tests/test_claims.py` |
| Accuracy on the device | `tools/protocol.py`, `tools/on_device_eval.py` | `results/on_device_<date>.md` | `tests/test_claims.py` |

`tests/test_claims.py` recomputes each quoted figure from its result file and fails if the README, the model card, the dataset card or the release notes say something else. A figure not measured yet is written `TBD (<test ID>)`, and once the result file for that test is committed the same test fails until every `TBD` with its ID is replaced. Training reruns are not bit-for-bit identical across TensorFlow versions, so the published runs are kept as data and the tests check the published models, not a retrain.

`pytest tests` runs on a PC, without the board, and in CI on every push. It checks that:

- the published `gesture_model_float32.tflite` reproduces the holdout result above (198 of 201, same split as `train.py`);
- the C array in `esp32s3_inference/gesture_model.h` is byte-for-byte that model;
- `NORM_MEAN`, `NORM_STD` and `GESTURE_NAMES` in the inference firmware match `norm_params.npz` and the label encoder;
- the time-block split shares no IMU sample between training, validation and test;
- the int8 model, run with the firmware's quantization math, scores 198 of 201 on the same holdout, and `gesture_model_int8.h` is byte-for-byte `gesture_model_int8.tflite`;
- the firmware registers every TFLite op that either model uses;
- `tools/bench_summary.py` parses the firmware's `[BOOT]`, `[T]` and `[BENCH]` lines (synthetic log);
- `tests/test_stream.py` compiles `gesture_stream.h` on the host: the ring gives the last 100 samples every 10, the decider gives one decision per gesture (synthetic votes), and on the holdout replayed as streams the sliding window finds the captured gestures with both models and beats back-to-back windows, and the report it prints is the committed `results/streaming_sim.md` (needs `g++`);
- `tools/protocol.py` and `tools/on_device_eval.py` score fake sessions of the old and the current firmware;
- every figure quoted in the documentation matches its result file, and no `TBD` outlives its result file (`tests/test_claims.py`, above).

CI also builds both firmwares with PlatformIO, runs the board's design checks ([`hw-verify.yml`](.github/workflows/hw-verify.yml)) and, on a version tag, builds the release images ([`release.yml`](.github/workflows/release.yml)).

## Results in detail

### Test accuracy

| Split | Test windows | Accuracy |
|---|---|---|
| **Time blocks, no shared samples** (`--split block`, 5 seeds) | 198 | **98.0% ± 0.4%** (97.5–98.5%) |
| Random stratified, `random_state=42` (published model) | 201 | 98.5% (198/201) |

The time-block figure is the one to quote. The random split puts windows that share IMU samples on both sides of the split (see the [dataset card](docs/DATASET.md)); the block split takes the last 20% of each class's captures as test and drops every window that shares a sample with training or validation. Details, per-seed results and the summed confusion matrix: [`server_python_capture_data/results/block_split.md`](server_python_capture_data/results/block_split.md). Most errors are between `abajo` and `arriba` in both splits: all 3 on the random split, and 16 of the 20 summed over the five block-split runs (the other 4 went to `derecha`).

The per-class metrics and confusion matrix below are for the published model on the random split.

All data was captured with the MPU6050 in one fixed orientation. The model has not been tested with the sensor mounted any other way, and it is not expected to generalise to another mount without data that covers rotation.

### float32 vs int8

| | Model size | Random holdout (201) | Time-block split, retrained (5 seeds, 990 test predictions) |
|---|---|---|---|
| float32 | 437 KB | 198 (98.5%) | 973 correct (98.3% ± 0.5%) |
| int8 | 119 KB | 198 (98.5%) | 972 correct (98.2% ± 0.3%) |

On the random holdout both models predict the same class for all 201 windows. On the block split, quantization costs one window in 990. The block runs here were retrained with TensorFlow 2.22 and land slightly above the published 98.0% ± 0.4% (training is not bit-for-bit reproducible across TensorFlow versions); the comparison is between the float32 and int8 conversions of the same trained model in each run. Details: [`server_python_capture_data/results/int8.md`](server_python_capture_data/results/int8.md). Latency and memory on the ESP32-S3: TBD (GR-C4).

### Streaming simulation: the firmware's windowing on recorded gestures

`gesture_stream.h` has no Arduino dependency. `tests/host/stream_harness.cpp` compiles it on the PC, and `tools/stream_sim.py` replays each of the 201 holdout windows as a continuous stream (recorded rest, the window, recorded rest) through that same C++ with both published models. Results in [`results/streaming_sim.md`](server_python_capture_data/results/streaming_sim.md):

| Stream | Model | Back-to-back correct | Sliding correct | Missed | Wrong gesture | Gesture on rest | Extra decisions | Decision after the gesture (median / p95) |
|---|---|---|---|---|---|---|---|---|
| captured | float32 | 153/201 (76.1%) | **197/201 (98.0%)** | 0 | 4 | 0 of 40 | 0 | 0.90 / 1.11 s |
| captured | int8 | 153/201 (76.1%) | **197/201 (98.0%)** | 0 | 4 | 0 of 40 | 0 | 0.90 / 1.11 s |
| isolated | float32 | 104/201 (51.7%) | **176/201 (87.6%)** | 9 | 16 | 0 of 40 | 4 | 0.90 / 1.10 s |
| isolated | int8 | 104/201 (51.7%) | **179/201 (89.1%)** | 8 | 14 | 0 of 40 | 3 | 0.90 / 1.10 s |

*Captured* puts the whole recorded window in the stream, so the gesture looks as it did in training. *Isolated* keeps only its last movement, after rest, which is how the person in the on-device test does it (hold still, gesture, hold still) and is not what the training windows look like: most of the drop there is the model, not the windowing, and only new captures of isolated gestures can fix it. These are simulations on recorded data with spliced streams (the recorded windows end mid-movement, so what follows them is a 10-sample blend into rest); the figure that counts is the on-device test below.

### On-device latency and memory

ESP32-S3 DevKit with 8 MB octal PSRAM, 5 minutes of serial log per build, summarized by `tools/bench_summary.py` into `results/on_device_bench.md`.

| | float32 | int8 |
|---|---|---|
| `Invoke()` median / max | TBD (GR-C4) | TBD (GR-C4) |
| Preprocessing median / max | TBD (GR-C4) | TBD (GR-C4) |
| Tensor arena used (of 300 KB) | TBD (GR-C4) | TBD (GR-C4) |
| Lowest free internal heap | TBD (GR-C4) | TBD (GR-C4) |
| Free PSRAM | TBD (GR-C4) | TBD (GR-C4) |
| Effective sample rate | TBD (GR-C4) | TBD (GR-C4) |
| Samples dropped | TBD (GR-C4) | TBD (GR-C4) |

How the figures are taken: every inference (one per 100 ms) prints a `[T]` line (preprocessing and `Invoke()` time from `esp_timer_get_time()`, the time the 100-sample window took, the top class and its score), every 100 inferences a `[BENCH]` line with mean and maximum times, the samples lost so far because inference fell behind and the samples waiting in the queue, plus free internal heap (current and lowest), free PSRAM, `arena_used_bytes()` and free loop-task stack, and boot prints a `[BOOT]` line with the same memory figures and the windowing settings. To measure both models (5 minutes each, serial monitor closed):

```bash
cd esp32s3_inference && pio run -e esp32s3_inference -t upload && cd ..
python tools/serial_log.py --port COM3 --seconds 300 --out server_python_capture_data/results/bench_float32.log
cd esp32s3_inference && pio run -e esp32s3_inference_int8 -t upload && cd ..
python tools/serial_log.py --port COM3 --seconds 300 --out server_python_capture_data/results/bench_int8.log
python tools/bench_summary.py server_python_capture_data/results/bench_*.log \
    --out server_python_capture_data/results/on_device_bench.md
```

`bench_summary.py` gives one row per log: median and maximum `Invoke()` and preprocessing time, arena used, the lowest free internal heap, free PSRAM, free loop stack, the effective sample rate and the samples dropped.

### On-device accuracy

Three people (anonymous IDs P1 to P3), 100 scored trials each (20 per class, random order), next to the offline 98.0% ± 0.4%. Results in `results/on_device_<date>.md`.

| | float32 | int8 |
|---|---|---|
| Accuracy over all three people | TBD (GR-T1) | TBD (GR-T1) |
| Lowest per-person accuracy | TBD (GR-T1) | TBD (GR-T1) |
| Trials with no decision | TBD (GR-T1) | TBD (GR-T1) |
| Confusion matrix | TBD (GR-T1) | TBD (GR-T1) |

How the test runs: `tools/protocol.py` runs one person's session: it announces each gesture in a seeded random order (20 of each class, after 5 unscored practice trials), gives 2 s to do it once and 1.2 s to hold still, and saves every line the firmware prints, with a PC timestamp, next to the gesture that was asked for. It reads the serial port itself rather than through `inference_server.py`, because that script keeps only the `Gesture:` decisions and adds its own timestamps, while the test also keeps every per-window line and the time each line arrived. With the inference firmware flashed, the IMU mounted as during capture and the serial monitor closed:

```bash
python tools/protocol.py --port COM3 --person P1 --seed 1   # about 8 minutes, a break halfway
python tools/protocol.py --port COM3 --person P2 --seed 2
python tools/protocol.py --port COM3 --person P3 --seed 3
python tools/on_device_eval.py server_python_capture_data/results/on_device_YYYYMMDD \
    --out server_python_capture_data/results/on_device_YYYYMMDD.md
```

Use anonymous IDs: the session files are meant to be committed. `on_device_eval.py` writes the confusion matrix (with a "no decision" column), accuracy per person, the no-decision rate and every trial, plus a CSV with one row per trial. A trial's prediction is the board's own first `[G]` decision while it runs (or before the next trial starts, since the decision comes about 1 s after the gesture); a trial without one is rest, and a trial in which no inference arrived at all is "no decision" and counts as an error. Sessions recorded with the old firmware (back-to-back windows, no `[G]` lines) are still scored with the old rule: the highest-scoring gesture at or above 0.90 among the inferences of the trial.

Expect the figure to come out below the offline one: the simulation above drops to 88–89 % when the gesture is done after holding still, as in this test, because the training windows were captured differently (see [Streaming simulation](#streaming-simulation-the-firmwares-windowing-on-recorded-gestures)).

### Per-class metrics (derived from confusion matrix)

| Class | Precision | Recall | F1-score | Test samples |
|-------|-----------|--------|----------|-------------|
| abajo | 95.1% | 97.5% | 96.3% | 40 |
| arriba | 97.5% | 95.1% | 96.3% | 41 |
| derecha | 100% | 100% | 100% | 40 |
| izquierda | 100% | 100% | 100% | 40 |
| reposo | 100% | 100% | 100% | 40 |

### Confusion matrix

```
              Predicted →
              abajo  arriba  derecha  izquierda  reposo
Actual abajo     39       1        0          0       0
       arriba     2      39        0          0       0
      derecha     0       0       40          0       0
    izquierda     0       0        0         40       0
       reposo     0       0        0          0      40
```

All 3 misclassifications occur between `abajo` and `arriba` only. `derecha`, `izquierda`, and `reposo` achieve perfect separation. Accuracy and validation curves are in `server_python_capture_data/training_results.png`.

## Limits

- **One person, one mount.** All 1001 training windows were recorded by one person with the sensor in one orientation. How the model does for other people is the GR-T1 test; a rotated sensor is expected to fail.
- **Gestures from rest are harder** than the back-to-back gestures the model was trained on (stage 3 above). The fix is new captures from rest, which is on the roadmap.
- **`abajo` and `arriba` are the weak pair**: all 3 errors on the random holdout and 16 of the 20 on the block split are between them.
- **Nothing has run on the board yet** in this version of the firmware: stages 4 and 5 are pending, and the sliding window has only been tested on recorded data.
- **MPU6050** is not recommended by its maker for new designs; another IMU would need new data.

More in the [model card](docs/MODEL_CARD.md) and the [dataset card](docs/DATASET.md).

## Repository map

```
esp32s3_inference/            inference firmware (Arduino IDE and PlatformIO), model headers, gesture_stream.h
firmware_esp32s3/firmware/
  esp32s3_capture/            capture firmware: 100 Hz IMU over Wi-Fi WebSocket
server_python_capture_data/   dataset (data_*.csv), train.py, quantize.py, capture and inference servers, models
  results/                    every published figure, as data and as Markdown
tools/                        bench logging, on-device test protocol and analysis, streaming simulation, dataset facts
tests/                        host tests run in CI, and the C++ harness that builds gesture_stream.h on a PC
hardware/                     GR-H1 board: KiCad project, fabrication files, design checks (design only)
docs/                         architecture, usage, model card, dataset card, bench checklist, releasing
.github/                      CI, board design checks, release workflow
```

| Document | What it covers |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Model, training pipeline, TFLite Micro setup, float32 and int8, sliding window, tensor arena |
| [docs/USAGE.md](docs/USAGE.md) | Capture, training and inference step by step, Arduino IDE and PlatformIO |
| [docs/MODEL_CARD.md](docs/MODEL_CARD.md) | Both models: intended use, results with their evidence, limits |
| [docs/DATASET.md](docs/DATASET.md) | The dataset: collection, format, overlap, splits, known limits |
| [docs/BENCH_DAY.md](docs/BENCH_DAY.md) | The bench tests that fill every `TBD`, and what to update after each |
| [docs/RELEASING.md](docs/RELEASING.md) | How a release is built and published |
| [hardware/RESULTS.md](hardware/RESULTS.md) | The GR-H1 board and how it was checked |

## Roadmap

- [ ] Measure and document on-device inference latency and memory (the firmware prints them; see [On-device latency and memory](#on-device-latency-and-memory))
- [x] Classify a sliding window every 100 ms with one decision per gesture, instead of back-to-back 1 s windows (simulated on recorded data, not yet run on the board)
- [ ] Capture gestures done from rest, as in the on-device test, and retrain
- [x] Evaluate int8 quantization with explicit `input->data.int8[]` handling: 119 KB, same offline accuracy (latency on the chip still to measure)
- [ ] Extend dataset to 8+ gesture classes
- [x] Port firmware to PlatformIO for reproducible dependency pinning (built in CI)
- [ ] Replace USB Serial output with BLE notifications for untethered operation
- [ ] Custom board with battery: designed in KiCad ([`hardware/`](hardware/RESULTS.md), design only, not fabricated yet)

## Citation

If you use the code, the dataset or the measurements, GitHub's **Cite this repository** button gives a reference from [`CITATION.cff`](CITATION.cff).

## License

MIT — see [LICENSE](LICENSE).
