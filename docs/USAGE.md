# Usage

Full instructions for the three phases: capture your own data, train, and run on the board. The README has a shorter quick start.

- [Prerequisites](#prerequisites)
- [Phase 1: capture training data](#phase-1-capture-training-data)
- [Phase 2: train the model](#phase-2-train-the-model)
- [Phase 3: run on-device inference](#phase-3-run-on-device-inference)

## Prerequisites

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

## Phase 1: capture training data

Skip this phase to use the included dataset.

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

## Phase 2: train the model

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

Copy `gesture_model.h` to `esp32s3_inference/` and update `NORM_MEAN[6]` and `NORM_STD[6]` in `esp32s3_inference.ino` with the printed values. `pytest tests` fails until the firmware array and constants match the new `gesture_model_float32.tflite` and `norm_params.npz`, so a half-updated firmware cannot reach `main` unnoticed.

## Phase 3: run on-device inference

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
