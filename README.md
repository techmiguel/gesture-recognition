[![CI](https://github.com/techmiguel/gesture-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/techmiguel/gesture-recognition/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Platform-ESP32--S3-blue)](https://www.espressif.com/en/products/socs/esp32-s3)
[![Framework](https://img.shields.io/badge/Framework-TFLite--Micro-green)](https://github.com/tensorflow/tflite-micro)
[![Language](https://img.shields.io/badge/Language-C%2B%2B%20%7C%20Python-orange)](.)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

# Gesture Recognition — ESP32-S3 + MPU6050 + TFLite Micro

5-class directional gesture classifier running fully on-device on an ESP32-S3: a two-block Conv1D model (~110K parameters, float32, 437 KB) classifies a sliding 1-second window of 6-axis MPU6050 data every 100 ms, with one decision per gesture, and reaches **98.0% ± 0.4% test accuracy on a time-block holdout with no shared samples** (98.5% on the original random split; offline, IMU in one fixed mount), deploying via TFLite Micro with a 300 KB tensor arena allocated in OPI PSRAM using `ps_malloc()` — required because the model overflows the ESP32-S3's internal DRAM heap. An int8 version (119 KB) keeps the same offline accuracy; on-device latency and memory are not yet measured for either model.

The pipeline is fully self-contained: a dedicated capture firmware streams 100 Hz IMU data over WebSocket to a Python labeling server; `train.py` trains, evaluates, and exports the model as a C byte array; the inference firmware embeds that array, applies hardcoded Z-score normalization, and writes float32 values directly into `input->data.f[]` — a design constraint that drives the deliberate choice of float32 over int8 quantization.

---

## Hardware & System Overview

| Component | Part | Role |
|-----------|------|------|
| MCU | ESP32-S3 DevKit (OPI PSRAM 8 MB) | On-device inference, WiFi (capture phase), I2C master |
| IMU | MPU6050 | 6-axis inertial sensing: accelerometer ±2g + gyroscope ±250°/s |
| Bus | I2C Fast Mode (400 kHz) | SDA → GPIO 8 · SCL → GPIO 9 |
| Power | 3.3 V | — |

### System architecture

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

---

## Dataset

### Gesture classes

| Index | Class | Direction | CSV file | Test samples |
|-------|-------|-----------|----------|-------------|
| 0 | abajo | Down sweep | `data_abajo.csv` | 40 |
| 1 | arriba | Up sweep | `data_arriba.csv` | 41 |
| 2 | derecha | Right sweep | `data_derecha.csv` | 40 |
| 3 | izquierda | Left sweep | `data_izquierda.csv` | 40 |
| 4 | reposo | Rest / idle | `data_reposo.csv` | 40 |

Index ordering is set by `sklearn.LabelEncoder` with `fit(["arriba","abajo","izquierda","derecha","reposo"])`, which sorts alphabetically. The identical ordering is hardcoded in `GESTURE_NAMES[5]` in `esp32s3_inference.ino`.

### Sample counts

| Class | Total samples |
|-------|--------------|
| arriba | 201 |
| abajo | 200 |
| derecha | 200 |
| izquierda | 200 |
| reposo | 200 |
| **Total** | **1001** |

Split: `TEST_SIZE = 0.20`, `VAL_SIZE = 0.15` (of the training portion), stratified by class, `random_state=42`.

### Data format

Each CSV row is a flattened sliding window: 100 timesteps × 6 axes = **600 float columns**, timestep-major: `ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, …, gz_99`. That is the order `reshape(-1, 100, 6)` in `train.py` and `window_buf[t][axis]` in the firmware expect. Values are in physical units — accelerometer in **g** (`ACC_SCALE = 1/16384`), gyroscope in **°/s** (`GYR_SCALE = 1/131`).

### Collection procedure (`capture_server.py` + `esp32s3_capture.ino`)

`esp32s3_capture.ino` samples the MPU6050 at 100 Hz using `micros()`-based timing (not `delay()`), converts raw 16-bit ADC counts to physical units in a single I2C transaction (`getMotion6()`), and streams comma-separated readings over WebSocket to port 8765.

`capture_server.py` maintains a circular `deque(maxlen=100)` buffer. When the operator performs a gesture and presses an arrow key or spacebar, it flushes the current 100-sample window to the matching CSV (`data_<label>.csv`) and drops the oldest 50 samples (`popleft()` × 50). Two saved windows therefore share samples only when the keys are pressed less than 1 s apart.

**Overlap in the published dataset, and what it does to the test score.** Comparing each saved window with the previous one in the same CSV: 195 of the 200 `reposo` windows share samples with their neighbour (the space bar was pressed in quick succession), against 1, 2, 0 and 7 for `abajo`, `arriba`, `derecha` and `izquierda`. Because `train.py` splits windows at random, overlapping `reposo` windows land on both sides of the split, so that class's 100 % is optimistic. The directional classes are almost free of overlap, and all three test errors are between them (up/down), so the 98.5 % is not inflated by this in any material way. The time-block split in [Results](#results) removes the doubt: 98.0 % ± 0.4 %.

---

## Model Architecture

### Layer stack

```
Input      shape=(100, 6)   — 100 timesteps × 6 IMU axes (ax, ay, az, gx, gy, gz)

Conv1D     filters=32, kernel_size=5, padding=same, activation=relu  → (100, 32)
MaxPool1D  pool_size=2                                                → (50,  32)
Dropout    rate=0.3

Conv1D     filters=64, kernel_size=3, padding=same, activation=relu  → (50,  64)
MaxPool1D  pool_size=2                                                → (25,  64)
Dropout    rate=0.3

Flatten                                                               → (1600,)
Dense      units=64, activation=relu                                  → (64,)
Dropout    rate=0.3

Dense      units=5,  activation=softmax                               → (5,)   ← output
```

### Parameter count

| Layer | Calculation | Parameters |
|-------|-------------|-----------|
| Conv1D(32, k=5) | 5 × 6 × 32 + 32 | 992 |
| Conv1D(64, k=3) | 3 × 32 × 64 + 64 | 6,208 |
| Dense(64) | 1600 × 64 + 64 | 102,464 |
| Dense(5) | 64 × 5 + 5 | 325 |
| **Total** | | **109,989** |

The `Dense(64)` layer accounts for 93% of all parameters (the 1600-unit flattened output of `MaxPool1D` is the bottleneck). Applying global average pooling instead of `Flatten` before `Dense` would reduce this substantially at the cost of some accuracy.

### Why Conv1D rather than MLP or Conv2D

An MLP would flatten the `(100, 6)` input to a 600-element vector immediately, discarding temporal order — the distinguishing feature of a directional sweep is the *sequence* of accelerations, not their histogram. Conv2D would impose spatial adjacency across the 6 sensor axes, which have no geometric relationship. Conv1D slides a 1D kernel along the time axis: a kernel of size 5 at 100 Hz covers 50 ms and learns local motion patterns (onset, peak, deceleration of a sweep) regardless of their position within the window.

---

## Training Pipeline

**Script:** `server_python_capture_data/train.py`

1. **Load**: reads five `data_<label>.csv` files, concatenates, warns if class imbalance ratio exceeds 1.5×.
2. **Reshape**: each CSV row (600 floats) is reshaped to `(100, 6)` → dataset shape `(N, 100, 6)`.
3. **Label encode**: `sklearn.LabelEncoder.fit(["arriba","abajo","izquierda","derecha","reposo"])` — alphabetical sort determines final integer labels.
4. **Stratified split**: `train_test_split(test_size=0.20, stratify=y, random_state=42)`.
5. **Z-score normalization**: mean and std computed from `X_train` only (axes 0 and 1, i.e., per-feature across all train windows). Saved to `norm_params.npz`. These six mean and std values are hardcoded verbatim in `esp32s3_inference.ino` as `NORM_MEAN[6]` and `NORM_STD[6]`.
6. **Train**: Adam optimizer, `sparse_categorical_crossentropy`, `batch_size=32`, up to `EPOCHS=100`. Callbacks: `EarlyStopping(monitor=val_loss, patience=12, restore_best_weights=True)` and `ReduceLROnPlateau(patience=6, factor=0.5, min_lr=1e-6)`.
7. **Evaluate**: computes per-class `classification_report` and saves `training_results.png` (accuracy + validation curves, confusion matrix).
8. **Export TFLite (float32)**: `TFLiteConverter.from_keras_model()` with no quantization directives. Output: `gesture_model_float32.tflite` (437 KB).
9. **Generate C header**: serializes the `.tflite` bytes as a hex array into `gesture_model.h`. The variable is named `gesture_model_int8_tflite` — a legacy name preserved for compatibility with an earlier EloquentTinyML-based revision of the firmware. The model content is float32.

### Generated outputs

| File | Description |
|------|-------------|
| `gesture_model.keras` | Full Keras model for inspection or fine-tuning |
| `gesture_model_float32.tflite` | TFLite graph, float32, no quantization, 437 KB |
| `gesture_model.h` | `const uint8_t gesture_model_int8_tflite[]` — embed in firmware |
| `norm_params.npz` | Per-axis Z-score parameters (copy values into firmware manually) |
| `training_results.png` | Accuracy/loss curves and confusion matrix |

`quantize.py` makes the int8 version of the published model, without retraining:

| File | Description |
|------|-------------|
| `gesture_model_int8.tflite` | Full-integer TFLite graph (int8 in and out), 119 KB |
| `esp32s3_inference/gesture_model_int8.h` | `const uint8_t gesture_model_int8_quant[]`, used when the firmware is built with `GR_MODEL_INT8=1` |
| `results/int8_holdout.json` | float32 vs int8 on the 201 holdout windows |

---

## Deployment

### Embedding the model in firmware

`gesture_model.h` declares an `alignas(8) const uint8_t gesture_model_int8_tflite[]` array that is linked directly into the firmware image. TFLite Micro parses it at runtime with `tflite::GetModel(gesture_model_int8_tflite)` — no filesystem (SPIFFS/LittleFS) or SD card is required. Array alignment to 8 bytes satisfies TFLite Micro's internal alignment requirements.

### TFLite Micro initialization (`esp32s3_inference.ino`)

The firmware uses the `TensorFlowLite_ESP32` library (TFLite Micro). A `MicroMutableOpResolver<9>` registers exactly the ops the exported graph requires:

```cpp
op_resolver->AddConv2D();       // Conv1D is lowered to ExpandDims + Conv2D internally
op_resolver->AddMaxPool2D();    // MaxPool1D → MaxPool2D, same reason
op_resolver->AddFullyConnected();
op_resolver->AddSoftmax();
op_resolver->AddReshape();
op_resolver->AddExpandDims();   // ┐
op_resolver->AddShape();        // │ required for the Conv1D→Conv2D lowering
op_resolver->AddStridedSlice(); // │
op_resolver->AddPack();         // ┘
```

TFLite Micro has no native Conv1D kernel; it lowers `Conv1D → ExpandDims + Conv2D + Squeeze`, requiring the auxiliary shape-manipulation ops. Registering only the ops actually used (rather than `AllOpsResolver`) keeps the firmware binary smaller.

All TFLite objects (`MicroErrorReporter`, `MicroMutableOpResolver`, `MicroInterpreter`) are allocated on the heap inside `setup()` rather than as global-scope constructors, avoiding C++ static initialization-order issues at boot. The loop task stack is raised to 32 KB via `SET_LOOP_TASK_STACK_SIZE(32 * 1024)` to accommodate TFLite Micro's operator call depth during `Invoke()`.

### float32 or int8

The firmware builds with either model. The default is the published float32 model, which takes the normalized window directly:

```cpp
input->data.f[i * NUM_AXES + j] = x;   // x = (ring.at(i)[j] - NORM_MEAN[j]) / NORM_STD[j]
```

Built with `GR_MODEL_INT8=1` (PlatformIO env `esp32s3_inference_int8`, or change the `#define` at the top of the sketch in Arduino IDE), it uses `gesture_model_int8.h` and quantizes the same value with the input tensor's own scale and zero point, then dequantizes the output scores:

```cpp
int q = (int)lroundf(x / input->params.scale) + input->params.zero_point;
input->data.int8[i * NUM_AXES + j] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
// ...
float score = (output->data.int8[i] - output->params.zero_point) * output->params.scale;
```

At boot the firmware checks that the tensor types match the build and halts with a Serial error if they do not. Offline, the int8 model is 27 % of the float32 size with the same holdout accuracy (see [Results](#float32-vs-int8)).

### Sliding window: one decision per gesture

The training windows were not cut around the gesture by any rule: `capture_server.py` saves the last 100 samples when the operator presses the key. In the published dataset the key was pressed while the hand was still moving (in over 80 % of the directional windows the gyroscope is still above 40 °/s in the last 5 samples), the last movement starts between about 5 and 65 samples before the end of the window depending on class and window, and more than half of the windows begin with the tail of an earlier movement. So no single point of the gesture (its start, its end) is where the training windows end, which rules out waiting for the movement to stop, and a motion trigger with a fixed delay would need a different delay per class. Back-to-back 1 s windows on the device, on the other hand, cut most gestures in two.

The firmware therefore classifies the last 100 samples every 10 samples (100 ms). Some of those windows always line up with the gesture as in training; the ones that only catch its start or its end sometimes give a confident wrong class, but in fewer windows. `gr::GestureDecider` (`esp32s3_inference/gesture_stream.h`) turns the stream of predictions into one decision per gesture:

- a window **votes** for a class when its top class is a gesture (not `reposo`) with a score of at least 0.90;
- the first vote opens an **event**; 4 windows in a row without a vote (400 ms) close it, or 30 windows (3 s) in total;
- the event is decided for the class with the most votes (ties: the higher summed score), printed as a `[G]` line and as the `Gesture:` line that `inference_server.py` reads, with the mean score of the winning votes as its confidence.

The decision comes about 1 s after the gesture ends, when the gesture has left the window. Sampling runs in its own FreeRTOS task on core 0 every 10 ms and hands samples to `loop()` through a 64-sample queue, so `Invoke()` never delays a sample; `[BENCH]` reports any sample lost because inference fell behind (`dropped=`) and the queue backlog. If `Invoke()` turns out to take more than about 100 ms on the board, build with `-DGR_HOP=20` (or `python tools/stream_sim.py --hop 20` to see it on the host): a window every 200 ms still finds the captured gestures in the simulation below, and decides about 0.3 s later (`tests/test_stream.py` checks it). `GR_HOP`, `GR_END_QUIET` and `GR_MAX_EVENT` can be set the same way; `[BOOT]` prints the values in use.

`gesture_stream.h` has no Arduino dependency. `tests/host/stream_harness.cpp` compiles it on the PC, and `tools/stream_sim.py` replays each of the 201 holdout windows as a continuous stream (recorded rest, the window, recorded rest) through that same C++ with both published models. Results in [`results/streaming_sim.md`](server_python_capture_data/results/streaming_sim.md):

| Stream | Model | Back-to-back correct | Sliding correct | Missed | Wrong gesture | Gesture on rest | Extra decisions | Decision after the gesture (median / p95) |
|---|---|---|---|---|---|---|---|---|
| captured | float32 | 153/201 (76.1%) | **197/201 (98.0%)** | 0 | 4 | 0 of 40 | 0 | 0.90 / 1.11 s |
| captured | int8 | 153/201 (76.1%) | **197/201 (98.0%)** | 0 | 4 | 0 of 40 | 0 | 0.90 / 1.11 s |
| isolated | float32 | 104/201 (51.7%) | **176/201 (87.6%)** | 9 | 16 | 0 of 40 | 4 | 0.90 / 1.10 s |
| isolated | int8 | 104/201 (51.7%) | **179/201 (89.1%)** | 8 | 14 | 0 of 40 | 3 | 0.90 / 1.10 s |

*Captured* puts the whole recorded window in the stream, so the gesture looks as it did in training. *Isolated* keeps only its last movement, after rest, which is how the person in the on-device test does it (hold still, gesture, hold still) and is not what the training windows look like: most of the drop there is the model, not the windowing, and only new captures of isolated gestures can fix it. These are simulations on recorded data with spliced streams (the recorded windows end mid-movement, so what follows them is a 10-sample blend into rest); the figure that counts is the on-device test below.

### Why `ps_malloc()` is required for the tensor arena

`TENSOR_ARENA_SIZE = 300 * 1024 = 307,200 bytes`. After FreeRTOS, the Arduino runtime, and the loop task stack, the ESP32-S3's internal DRAM free heap is typically under 250 KB — insufficient for the arena alone. `ps_malloc()` allocates from the 8 MB OPI PSRAM, which is accessible as heap when the board is configured with **PSRAM: OPI PSRAM** in Arduino IDE. The firmware checks the return value immediately:

```cpp
tensor_arena = (uint8_t*)ps_malloc(TENSOR_ARENA_SIZE);
if (!tensor_arena) {
    Serial.println("ERROR: ps_malloc failed");
    while (true) { delay(1000); }
}
```

A `nullptr` return (PSRAM not enabled or not present) causes an immediate halt with a Serial error, rather than a silent crash later inside `AllocateTensors()`.

---

## Results

### Test accuracy

| Split | Test windows | Accuracy |
|---|---|---|
| **Time blocks, no shared samples** (`--split block`, 5 seeds) | 198 | **98.0% ± 0.4%** (97.5–98.5%) |
| Random stratified, `random_state=42` (published model) | 201 | 98.5% (198/201) |

The time-block figure is the one to quote. The random split puts windows that share IMU samples on both sides of the split (see [Dataset](#dataset)); the block split takes the last 20% of each class's captures as test and drops every window that shares a sample with training or validation. Details, per-seed results and the summed confusion matrix: [`server_python_capture_data/results/block_split.md`](server_python_capture_data/results/block_split.md). Errors stay between `abajo` and `arriba` in both splits.

The per-class metrics and confusion matrix below are for the published model on the random split.

All data was captured with the MPU6050 in one fixed orientation. The model has not been tested with the sensor mounted any other way, and it is not expected to generalise to another mount without data that covers rotation.

### float32 vs int8

| | Model size | Random holdout (201) | Time-block split, retrained (5 seeds, 990 test predictions) |
|---|---|---|---|
| float32 | 437 KB | 198 (98.5%) | 973 correct (98.3% ± 0.5%) |
| int8 | 119 KB | 198 (98.5%) | 972 correct (98.2% ± 0.3%) |

On the random holdout both models predict the same class for all 201 windows. On the block split, quantization costs one window in 990. The block runs here were retrained with TensorFlow 2.22 and land slightly above the published 98.0% ± 0.4% (training is not bit-for-bit reproducible across TensorFlow versions); the comparison is between the float32 and int8 conversions of the same trained model in each run. Details: [`server_python_capture_data/results/int8.md`](server_python_capture_data/results/int8.md). Latency and memory on the ESP32-S3 are not yet measured.

### On-device latency and memory

**Not yet measured.** The inference firmware prints what is needed; the numbers go here once logs from the board are in `server_python_capture_data/results/`.

Every inference (one per 100 ms) prints a `[T]` line (preprocessing and `Invoke()` time from `esp_timer_get_time()`, the time the 100-sample window took, the top class and its score), every 100 inferences a `[BENCH]` line with mean and maximum times, the samples lost so far because inference fell behind and the samples waiting in the queue, plus free internal heap (current and lowest), free PSRAM, `arena_used_bytes()` and free loop-task stack, and boot prints a `[BOOT]` line with the same memory figures and the windowing settings. To measure both models (5 minutes each, serial monitor closed):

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

**Not yet measured.** The figure goes here, next to the offline 98.0% ± 0.4%, once three people have done the test below.

`tools/protocol.py` runs one person's session: it announces each gesture in a seeded random order (20 of each class, after 5 unscored practice trials), gives 2 s to do it once and 1.2 s to hold still, and saves every line the firmware prints, with a PC timestamp, next to the gesture that was asked for. It reads the serial port itself rather than through `inference_server.py`, because that script keeps only the `Gesture:` decisions and adds its own timestamps, while the test also keeps every per-window line and the time each line arrived. With the inference firmware flashed, the IMU mounted as during capture and the serial monitor closed:

```bash
python tools/protocol.py --port COM3 --person P1 --seed 1   # about 8 minutes, a break halfway
python tools/protocol.py --port COM3 --person P2 --seed 2
python tools/protocol.py --port COM3 --person P3 --seed 3
python tools/on_device_eval.py server_python_capture_data/results/on_device_YYYYMMDD \
    --out server_python_capture_data/results/on_device_YYYYMMDD.md
```

Use anonymous IDs: the session files are meant to be committed. `on_device_eval.py` writes the confusion matrix (with a "no decision" column), accuracy per person, the no-decision rate and every trial, plus a CSV with one row per trial. A trial's prediction is the board's own first `[G]` decision while it runs (or before the next trial starts, since the decision comes about 1 s after the gesture); a trial without one is rest, and a trial in which no inference arrived at all is "no decision" and counts as an error. Sessions recorded with the old firmware (back-to-back windows, no `[G]` lines) are still scored with the old rule: the highest-scoring gesture at or above 0.90 among the inferences of the trial.

Expect the figure to come out below the offline one: the simulation above drops to 88–89 % when the gesture is done after holding still, as in this test, because the training windows were captured differently (see [Sliding window](#sliding-window-one-decision-per-gesture)).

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

All 3 misclassifications occur between `abajo` and `arriba` only. `derecha`, `izquierda`, and `reposo` achieve perfect separation. Training converged in approximately 28 epochs before `EarlyStopping` triggered. Accuracy and validation curves are in `server_python_capture_data/training_results.png`.

### Host tests

`tests/test_model.py` runs on a PC, without the board, and in CI on every push:

- the published `gesture_model_float32.tflite` reproduces the holdout result above (198 of 201, same split as `train.py`);
- the C array in `esp32s3_inference/gesture_model.h` is byte-for-byte that model;
- `NORM_MEAN`, `NORM_STD` and `GESTURE_NAMES` in the inference firmware match `norm_params.npz` and the label encoder;
- the time-block split shares no IMU sample between training, validation and test;
- the int8 model, run with the firmware's quantization math, scores 198 of 201 on the same holdout, and `gesture_model_int8.h` is byte-for-byte `gesture_model_int8.tflite`;
- the firmware registers every TFLite op that either model uses;
- `tools/bench_summary.py` parses the firmware's `[BOOT]`, `[T]` and `[BENCH]` lines (synthetic log);
- `tests/test_stream.py` compiles `gesture_stream.h` on the host: the ring gives the last 100 samples every 10, the decider gives one decision per gesture (synthetic votes), and on the holdout replayed as streams the sliding window finds the captured gestures with both models and beats back-to-back windows (it prints the table in `results/streaming_sim.md`; needs `g++`);
- `tools/protocol.py` and `tools/on_device_eval.py` score fake sessions of the old and the current firmware.

```bash
pip install -r tests/requirements.txt
pytest -v tests
```

---

## Usage

### Prerequisites

**Python:**
```bash
pip install -r requirements.txt
# tensorflow>=2.13, numpy, pandas, scikit-learn, matplotlib, websockets, pynput, pyserial
```

**Arduino IDE libraries** (Tools → Manage Libraries):
- `WebSockets` by Markus Sattler (arduinoWebSockets)
- `MPU6050` by Electronic Cats
- `TensorFlowLite_ESP32`

**Arduino IDE board settings** (Tools menu):

| Setting | Value |
|---------|-------|
| Board | ESP32S3 Dev Module |
| PSRAM | OPI PSRAM |

**Or PlatformIO** (pinned platform and libraries, the same build CI runs): each sketch folder has its own `platformio.ini`, so no library has to be installed by hand.

```bash
pip install platformio
cd esp32s3_inference          # or firmware_esp32s3/firmware/esp32s3_capture
pio run -t upload             # inference: pio run -e esp32s3_inference -t upload (or esp32s3_inference_int8)
pio device monitor            # 115200 baud
```

| | Pinned in `platformio.ini` |
|---|---|
| Platform | `espressif32@6.9.0` (Arduino-ESP32 2.0.17), board `esp32-s3-devkitc-1`, OPI PSRAM (`qio_opi`) |
| Inference | `electroniccats/MPU6050@1.3.0`, `tanakamasayuki/TensorFlowLite_ESP32@1.0.0` |
| Capture | `electroniccats/MPU6050@1.3.0`, `links2004/WebSockets@2.6.1` |

The CI `firmware` job builds both sketches with `pio run` on every push. The `.ino` files are unchanged, so Arduino IDE keeps working.

**Wiring:**

| MPU6050 | ESP32-S3 |
|---------|---------|
| SDA | GPIO 8 |
| SCL | GPIO 9 |
| VCC | 3.3 V |
| GND | GND |

---

### Phase 1 — Capture training data  *(skip if using the included dataset)*

**1. Configure WiFi credentials:**

```bash
cp firmware_esp32s3/firmware/esp32s3_capture/secrets.h.template \
   firmware_esp32s3/firmware/esp32s3_capture/secrets.h
# Edit secrets.h: fill SECRET_WIFI_SSID, SECRET_WIFI_PASSWORD, SECRET_SERVER_IP
# (SECRET_SERVER_IP is the local IP of the PC running capture_server.py)
```

**2. Start the capture server on the PC:**

```bash
cd server_python_capture_data
python capture_server.py
```

**3. Flash and connect the ESP32-S3:**

Open `firmware_esp32s3/firmware/esp32s3_capture/esp32s3_capture.ino` in Arduino IDE and flash (or `pio run -t upload` in that folder). Monitor Serial at 115200 baud — a `[WS] Connected` message confirms the WebSocket link.

**4. Label gestures:**

Perform a gesture, then immediately press the matching key:

| Key | Gesture |
|-----|---------|
| ↑ | arriba (up) |
| ↓ | abajo (down) |
| ← | izquierda (left) |
| → | derecha (right) |
| `Space` | reposo (rest/idle) |
| `Esc` | quit and flush CSV files |

Each keypress saves one 1-second window (100 samples); leave at least 1 s between keypresses so windows do not overlap. Aim for ≥ 150 samples per class before training.

---

### Phase 2 — Train the model

```bash
cd server_python_capture_data
python train.py
```

`python train.py --split block --seed 1` evaluates on the time-block split instead: it appends the result to `results/block_split_runs.jsonl` and leaves the published model files untouched. Adding `--int8` also converts that run's model to float32 and int8 TFLite and appends both scores to `results/int8_block_runs.jsonl`.

`python quantize.py` writes the int8 version of the published model (`gesture_model_int8.tflite` and `esp32s3_inference/gesture_model_int8.h`). Run it again after retraining.

When training completes, the script prints the normalization parameters:

```
  ax: mean=0.646844  std=0.296141
  ay: mean=0.202382  std=0.310030
  ...
```

Copy `gesture_model.h` to `esp32s3_inference/` and update `NORM_MEAN[6]` and `NORM_STD[6]` in `esp32s3_inference.ino` with the printed values.

---

### Phase 3 — Run on-device inference

**1. Flash the inference firmware:**

Open `esp32s3_inference/esp32s3_inference.ino` in Arduino IDE and flash (or `pio run -t upload` in `esp32s3_inference/`). Successful boot prints:

```
=== BOOT ===
MPU6050 OK
Model loaded OK (float32)
[BOOT] model=float32 model_bytes=447224 arena_size=307200 ...
```

Every 100 ms the firmware prints a `[T]` line for the window it just classified. About 1 s after each gesture it prints one decision, as a `[G]` line (class, mean score, votes) and a `Gesture:` line.

If `ps_malloc` fails, Serial will print `ERROR: ps_malloc failed` — verify that PSRAM is set to `OPI PSRAM` in board settings.

**2. Read predictions on the PC:**

```bash
cd server_python_capture_data

# Auto-detect COM port (looks for Silicon Labs / CH340 / CP210x descriptors)
python inference_server.py

# Or specify manually
python inference_server.py --port COM3         # Windows
python inference_server.py --port /dev/ttyUSB0 # Linux/macOS
```

`inference_server.py` reads only the decisions, one per gesture:

```
Gesture: Arriba | Confidence: 0.9821
```

`inference_server.py` displays a per-class confidence bar with running counts and saves a timestamped log to `inference_log_YYYYMMDD_HHMMSS.csv`.

---

## Roadmap

- [ ] Measure and document on-device inference latency and memory (the firmware prints them; see [On-device latency and memory](#on-device-latency-and-memory))
- [x] Classify a sliding window every 100 ms with one decision per gesture, instead of back-to-back 1 s windows (simulated on recorded data, not yet run on the board)
- [ ] Capture gestures done from rest, as in the on-device test, and retrain
- [x] Evaluate int8 quantization with explicit `input->data.int8[]` handling: 119 KB, same offline accuracy (latency on the chip still to measure)
- [ ] Extend dataset to 8+ gesture classes
- [x] Port firmware to PlatformIO for reproducible dependency pinning (built in CI)
- [ ] Replace USB Serial output with BLE notifications for untethered operation
- [ ] Custom board with battery: designed in KiCad ([`hardware/`](hardware/RESULTS.md), design only, not fabricated yet)

---

## License

MIT — see [LICENSE](LICENSE).
