# Model card

Two versions of one model: the published float32 model and its full-integer int8 conversion. Both classify 1 s of MPU6050 data into five classes and both run on the ESP32-S3 inference firmware. Figures written as `TBD (<test ID>)` come from the bench tests in [BENCH_DAY.md](BENCH_DAY.md) and are not measured yet.

## Model details

| | float32 | int8 |
|---|---|---|
| File | `gesture_model_float32.tflite` | `gesture_model_int8.tflite` |
| Size | 447,224 B (437 KB) | 122,208 B (119 KB) |
| Firmware header | `esp32s3_inference/gesture_model.h` | `esp32s3_inference/gesture_model_int8.h` |
| Firmware build | `pio run -e esp32s3_inference` | `pio run -e esp32s3_inference_int8` |
| Made by | `train.py` (Keras 3.12.1, saved 26 March 2026) | `quantize.py` from the same `gesture_model.keras`, no retraining |
| Input | float32 `(1, 100, 6)`, Z-score normalized | int8 `(1, 100, 6)`, the same values quantized with the tensor's scale and zero point |
| Output | 5 softmax scores | 5 int8 scores, dequantized by the firmware |

Architecture: two Conv1D blocks (32 filters k=5, 64 filters k=3, each with max pooling and dropout), a dense layer of 64 and a softmax of 5; 109,989 parameters, 93 % of them in the first dense layer. Details and the reasons for Conv1D: [ARCHITECTURE.md](ARCHITECTURE.md#model-architecture).

Classes, in the firmware's order: `abajo` (down sweep), `arriba` (up sweep), `derecha` (right), `izquierda` (left), `reposo` (rest).

## Intended use

Recognising four hand sweeps and rest from an MPU6050 held in the same mount and orientation as during capture, on an ESP32-S3, one decision per gesture. It is a worked example of the whole TinyML path (capture, training, quantization, firmware, measurement), meant to be read, rebuilt and measured.

Not intended for: any safety-related control, other sensors or mounts without new data, people whose way of making the gestures is far from the author's (unmeasured: GR-T1), or continuous activity recognition.

## Training data

1001 windows recorded by one person: [DATASET.md](DATASET.md). The published model was trained on the random stratified split (`random_state=42`, 201 windows held out); normalization statistics come from its training part only and are stored in `norm_params.npz` and hardcoded in the firmware.

## Results

Each line names the evidence. A host test in CI checks the offline figures against the published models on every push.

| Measure | float32 | int8 | Evidence |
|---|---|---|---|
| Random holdout, published model | 198/201 (98.5 %) | 198/201 (98.5 %) | `results/int8_holdout.json` |
| Time-block split, no shared samples, 5 seeds | 98.0 % ± 0.4 % | | `results/block_split.md` |
| Time-block split, retrained with int8 conversion, 990 predictions | 973 correct | 972 correct | `results/int8.md` |
| Streaming simulation, gestures as captured | 197/201 (98.0%) | 197/201 (98.0%) | `results/streaming_sim.md` |
| Streaming simulation, gestures from rest | 176/201 (87.6%) | 179/201 (89.1%) | `results/streaming_sim.md` |
| `Invoke()` time on the ESP32-S3, median / max | TBD (GR-C4) | TBD (GR-C4) | `results/on_device_bench.md` |
| Tensor arena used | TBD (GR-C4) | TBD (GR-C4) | `results/on_device_bench.md` |
| Accuracy on the device, three people | TBD (GR-T1) | TBD (GR-T1) | `results/on_device_<date>.md` |

The streaming simulation runs the firmware's own windowing and decision code (`gesture_stream.h`, compiled on the PC) over recorded data; it is not a measurement on the board. All result files are in `server_python_capture_data/results/`.

## Limits and risks

- **One person, one mount.** Accuracy for other people is what GR-T1 measures; a rotated or moved sensor is expected to fail.
- **`abajo` and `arriba` are the weak pair.** All 3 errors on the random holdout are between them, and 16 of the 20 errors summed over the five block-split runs; the other 4 went to `derecha` (`results/block_split_runs.jsonl`).
- **Gestures from rest are harder** (87.6 % and 89.1 % in simulation against 98.0 %), because the training windows were captured during back-to-back gestures. Expect the on-device figure to be lower than the offline one for that reason; the fix is new captures from rest, not a different threshold.
- **Confidence is not calibrated.** The firmware's 0.90 vote threshold was chosen, not fitted; 199 of 201 holdout windows score above it with either model.
- **Training is not bit-for-bit reproducible across TensorFlow versions**: retraining the block split with TensorFlow 2.22 gives seeds within one window of the published runs, not identical ones (`results/int8.md`).
