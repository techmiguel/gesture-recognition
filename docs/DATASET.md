# Dataset card

The five CSV files in `server_python_capture_data/` are the whole training and test set: 1001 windows of 1 s of 6-axis IMU data, one file per class. This page says what is in them, how they were made and what they cannot be used for. The [model card](MODEL_CARD.md) covers the model trained on them.

## Summary

| | |
|---|---|
| Files | `data_abajo.csv`, `data_arriba.csv`, `data_derecha.csv`, `data_izquierda.csv`, `data_reposo.csv` |
| Windows | 1001 (200 per class, 201 for `arriba`) |
| Window | 100 samples × 6 axes at 100 Hz (1 s), physical units |
| Sensor | MPU6050, ±2 g, ±250 °/s, DLPF ~44 Hz, I2C 400 kHz, on an ESP32-S3 DevKit |
| People | One (the author) |
| Sensor mounts | One fixed mount and orientation |
| Captured | Before 26 March 2026, when the published model was saved (`gesture_model.keras` metadata); exact capture dates are not recorded |
| License | The repository's MIT license ([LICENSE](../LICENSE)) |


## Gesture classes

| Index | Class | Direction | CSV file | Test samples |
|-------|-------|-----------|----------|-------------|
| 0 | abajo | Down sweep | `data_abajo.csv` | 40 |
| 1 | arriba | Up sweep | `data_arriba.csv` | 41 |
| 2 | derecha | Right sweep | `data_derecha.csv` | 40 |
| 3 | izquierda | Left sweep | `data_izquierda.csv` | 40 |
| 4 | reposo | Rest / idle | `data_reposo.csv` | 40 |

Index ordering is set by `sklearn.LabelEncoder` with `fit(["arriba","abajo","izquierda","derecha","reposo"])`, which sorts alphabetically. The identical ordering is hardcoded in `GESTURE_NAMES[5]` in `esp32s3_inference.ino`.

## Sample counts

| Class | Total samples |
|-------|--------------|
| arriba | 201 |
| abajo | 200 |
| derecha | 200 |
| izquierda | 200 |
| reposo | 200 |
| **Total** | **1001** |

Split: `TEST_SIZE = 0.20`, `VAL_SIZE = 0.15` (of the training portion), stratified by class, `random_state=42`.

## Data format

Each CSV row is a flattened sliding window: 100 timesteps × 6 axes = **600 float columns**, timestep-major: `ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, …, gz_99`. That is the order `reshape(-1, 100, 6)` in `train.py` and `window_buf[t][axis]` in the firmware expect. Values are in physical units — accelerometer in **g** (`ACC_SCALE = 1/16384`), gyroscope in **°/s** (`GYR_SCALE = 1/131`).

## Collection procedure (`capture_server.py` + `esp32s3_capture.ino`)

`esp32s3_capture.ino` samples the MPU6050 at 100 Hz using `micros()`-based timing (not `delay()`), converts raw 16-bit ADC counts to physical units in a single I2C transaction (`getMotion6()`), and streams comma-separated readings over WebSocket to port 8765.

`capture_server.py` maintains a circular `deque(maxlen=100)` buffer. When the operator performs a gesture and presses an arrow key or spacebar, it flushes the current 100-sample window to the matching CSV (`data_<label>.csv`) and drops the oldest 50 samples (`popleft()` × 50). Two saved windows therefore share samples only when the keys are pressed less than 1 s apart.

**Overlap in the published dataset, and what it does to the test score.** Comparing each saved window with the previous one in the same CSV ([results/dataset_stats.md](../server_python_capture_data/results/dataset_stats.md)): 195 of the 200 `reposo` windows share samples with their neighbour (the space bar was pressed in quick succession), against 1, 2, 0 and 7 for `abajo`, `arriba`, `derecha` and `izquierda`. Because `train.py` splits windows at random, overlapping `reposo` windows land on both sides of the split, so that class's 100 % is optimistic. The directional classes are almost free of overlap, and all three test errors are between them (up/down), so the 98.5 % is not inflated by this in any material way. The time-block split in [Results](../README.md#test-accuracy) removes the doubt: 98.0 % ± 0.4 %.

## Splits

Two splits are used, both reproducible from the CSV files alone:

- **Random, stratified** (`train.py`, `random_state=42`): 20 % test (201 windows), then 15 % of the rest for validation. The published models come from this split. Windows that share samples can fall on both sides of it, so it is optimistic for `reposo` (see above).
- **Time blocks** (`train.py --split block`, `splits.py`): per class, the last 20 % of captures to test and the 15 % before them to validation, then every window that shares a sample with an earlier set is dropped (4 of 1001). `tests/test_model.py::test_block_split_shares_no_samples` checks that no sample is in two sets. This is the split to quote: [results/block_split.md](../server_python_capture_data/results/block_split.md).

## Known limits

- **One person, one mount.** Every window was recorded by the same person with the MPU6050 fixed in one orientation. Nothing here measures how the model does for other people (that is the GR-T1 test: TBD (GR-T1)) or with the sensor rotated (not planned; it would need new data).
- **Where a window ends depends on a key press.** `capture_server.py` saves the last 100 samples when the key is pressed, and in this dataset the key was often pressed while the hand was still moving: in 725 of the 801 directional windows (90.5 %) the gyroscope magnitude is still above 40 °/s in one of the last 5 samples, and 651 (81.3 %) start with the tail of an earlier movement ([results/dataset_stats.md](../server_python_capture_data/results/dataset_stats.md), from `tools/dataset_stats.py`). The windows are therefore not centred on the gesture, and a gesture done from rest looks different from what the model saw. The streaming simulation measures the effect (87.6 % float32 and 89.1 % int8 from rest, against 98.0 % for the gestures as captured): [results/streaming_sim.md](../server_python_capture_data/results/streaming_sim.md).
- **Gestures were done back to back.** Most windows were captured in quick succession, which is why `reposo` windows overlap and why gestures from rest are harder for the model. Capturing gestures from rest and retraining is on the roadmap.
- **No per-window metadata.** The CSV files have no timestamps, session IDs or person IDs; capture order is the row order.
- **MPU6050.** The sensor is not recommended for new designs by its maker. Moving to another IMU changes the signal (noise, filtering, axes) and would need new captures; the GR-H1 board keeps the MPU-6050 for that reason.

## Personal data

The files hold accelerometer and gyroscope readings only: no names, no audio or video, no location. The on-device test (GR-T1) records anonymous person IDs (`P1`, `P2`, `P3`) and the serial output of the board; it should not record anything else about the people taking part.
