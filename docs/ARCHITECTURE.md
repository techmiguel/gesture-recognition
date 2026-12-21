# Architecture

How the model is built, trained and run on the ESP32-S3. The README has the results and the quick start; this page has the internals. Every figure here is backed by a file in `server_python_capture_data/results/` (see [How the numbers are checked](../README.md#how-the-numbers-are-checked)).

- [Model architecture](#model-architecture)
- [Training pipeline](#training-pipeline)
- [Deployment](#deployment): embedding the model, TFLite Micro setup, float32 or int8, the sliding window, the tensor arena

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

At boot the firmware checks that the tensor types match the build and halts with a Serial error if they do not. Offline, the int8 model is 27 % of the float32 size with the same holdout accuracy (see [Results](../README.md#float32-vs-int8)).

### Sliding window: one decision per gesture

The training windows were not cut around the gesture by any rule: `capture_server.py` saves the last 100 samples when the operator presses the key. In the published dataset the key was pressed while the hand was still moving (in 90.5 % of the directional windows the gyroscope magnitude is still above 40 °/s in one of the last 5 samples), how far before the end of the window the last movement starts varies with the class and from window to window, and 81.3 % of the directional windows begin with the tail of an earlier movement ([results/dataset_stats.md](../server_python_capture_data/results/dataset_stats.md)). So no single point of the gesture (its start, its end) is where the training windows end, which rules out waiting for the movement to stop, and a motion trigger with a fixed delay would need a different delay per class. Back-to-back 1 s windows on the device, on the other hand, cut most gestures in two.

The firmware therefore classifies the last 100 samples every 10 samples (100 ms). Some of those windows always line up with the gesture as in training; the ones that only catch its start or its end sometimes give a confident wrong class, but in fewer windows. `gr::GestureDecider` (`esp32s3_inference/gesture_stream.h`) turns the stream of predictions into one decision per gesture:

- a window **votes** for a class when its top class is a gesture (not `reposo`) with a score of at least 0.90;
- the first vote opens an **event**; 4 windows in a row without a vote (400 ms) close it, or 30 windows (3 s) in total;
- the event is decided for the class with the most votes (ties: the higher summed score), printed as a `[G]` line and as the `Gesture:` line that `inference_server.py` reads, with the mean score of the winning votes as its confidence.

The decision comes about 1 s after the gesture ends, when the gesture has left the window. Sampling runs in its own FreeRTOS task on core 0 every 10 ms and hands samples to `loop()` through a 64-sample queue, so `Invoke()` never delays a sample; `[BENCH]` reports any sample lost because inference fell behind (`dropped=`) and the queue backlog. If `Invoke()` turns out to take more than about 100 ms on the board, build with `-DGR_HOP=20` (or `python tools/stream_sim.py --hop 20` to see it on the host): a window every 200 ms still finds the captured gestures in the simulation below, and decides about 0.3 s later (`tests/test_stream.py` checks it). `GR_HOP`, `GR_END_QUIET` and `GR_MAX_EVENT` can be set the same way; `[BOOT]` prints the values in use.

`gesture_stream.h` has no Arduino dependency, so `tests/host/stream_harness.cpp` compiles it on the PC and `tools/stream_sim.py` replays the 201 holdout windows as continuous streams through that same C++ with both published models. The results are in the README: [Streaming simulation](../README.md#streaming-simulation-the-firmwares-windowing-on-recorded-gestures).

### Why the tensor arena is in PSRAM

`TENSOR_ARENA_SIZE = 300 * 1024 = 307,200 bytes`. The firmware puts the arena in PSRAM so that the internal heap stays free for the runtime, the task stacks and the sample queue. Whether either model would fit in internal RAM instead is not measured yet: the `[BOOT]` and `[BENCH]` lines print the free internal heap and `arena_used_bytes()` for each build, TBD (GR-C4). If the int8 arena turns out to be small enough, PSRAM stops being a requirement for that build. `ps_malloc()` allocates from the 8 MB OPI PSRAM, which is accessible as heap when the board is configured with **PSRAM: OPI PSRAM** in Arduino IDE. The firmware checks the return value immediately:

```cpp
tensor_arena = (uint8_t*)ps_malloc(TENSOR_ARENA_SIZE);
if (!tensor_arena) {
    Serial.println("ERROR: ps_malloc failed");
    while (true) { delay(1000); }
}
```

A `nullptr` return (PSRAM not enabled or not present) causes an immediate halt with a Serial error, rather than a silent crash later inside `AllocateTensors()`.
