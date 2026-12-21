# int8 vs float32

Full-integer post-training quantization (int8 weights and activations, int8 input
and output), calibrated on normalized training windows. Code: `quant.py`.

## Published model (`quantize.py`)

The published `gesture_model.keras` quantized as is, no retraining. Calibration:
the 800 training windows of the published random split (`random_state=42`).
Evaluated on the same 201 holdout windows as the published float32 model, with
the firmware's input quantization (`round(x / scale) + zero_point`, clipped) and
output dequantization. Raw numbers: `int8_holdout.json`.

| | `.tflite` size | Holdout (201) | Predictions ≥ 0.90 |
|---|---|---|---|
| float32 (`gesture_model_float32.tflite`) | 447,224 B (436.7 KB) | 198 (98.5 %) | 199 |
| int8 (`gesture_model_int8.tflite`) | 122,208 B (119.3 KB) | 198 (98.5 %) | 199 |

int8 is 27 % of the float32 size. Both models predict the same class for all 201
windows, and the confusion matrix is identical (3 errors between `abajo` and
`arriba`). Input quantization: scale 0.0633, zero point −9; output: scale 1/256,
zero point −128.

## Time-block split, retrained (`train.py --split block --seed N --int8`)

Each seed trains a new model on the block split, then converts it to float32 and
int8 TFLite and evaluates both on the 198 block test windows. Calibration uses
that run's training windows. Raw runs: `int8_block_runs.jsonl`.

```bash
cd server_python_capture_data
for s in 1 2 3 4 5; do python train.py --split block --seed $s --int8; done
```

| seed | float32 / 198 | int8 / 198 |
|---|---|---|
| 1 | 195 | 195 |
| 2 | 194 | 194 |
| 3 | 194 | 194 |
| 4 | 196 | 195 |
| 5 | 194 | 194 |
| **total / 990** | **973 (98.3 % ± 0.5 %)** | **972 (98.2 % ± 0.3 %)** |

Mean ± sample standard deviation over seeds. Summed confusion matrices (rows
actual, columns predicted; abajo, arriba, derecha, izquierda, reposo):

```
float32                      int8
189   5   1   0   0          189   5   1   0   0
 10 189   1   0   0           11 188   1   0   0
  0   0 200   0   0            0   0 200   0   0
  0   0   0 200   0            0   0   0 200   0
  0   0   0   0 195            0   0   0   0 195
```

Quantization costs one `arriba` window in 990 (seed 4).

These runs used TensorFlow 2.22 on a CPU. The same seeds gave 195, 193, 194, 194,
194 in `block_split_runs.jsonl` (98.0 % ± 0.4 %): training is not bit-for-bit
reproducible across TensorFlow versions and machines, so seeds 2 and 4 landed one
and two windows higher here. The published block figure stays 98.0 % ± 0.4 %; the
point of this table is the paired float32/int8 comparison inside each run.

## Firmware image

From the CI build (`pio run`, Arduino-ESP32 2.0.17, same sketch, only the model
changes): float32 811,545 bytes of flash, int8 486,777 bytes (325 KB less).
Static RAM is 21,400 bytes in both; the tensor arena is allocated at runtime.

## Not measured yet

Latency of `Invoke()`, tensor arena actually used and free heap on the ESP32-S3,
for both models. The firmware prints them (task GR-C4); until a log from the
board is in `results/`, they are unknown, including whether the int8 arena fits
in internal RAM without PSRAM.
