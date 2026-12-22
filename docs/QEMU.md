# Firmware in QEMU

`tools/qemu_run.py` runs the inference firmware in Espressif's QEMU fork (machine `esp32s3`), with no board. The **QEMU** workflow (`.github/workflows/qemu.yml`) does it on every change to the firmware, the models or the simulation.

## What QEMU emulates, and what it does not

Checked on QEMU 9.2.2 `esp_develop_9.2.2_20260417`, the build ESP-IDF pins:

| Part | In QEMU | Used by the firmware |
|---|---|---|
| Both Xtensa LX7 cores, FreeRTOS, systimer, timer groups | yes | sampler task on core 0, `loop()` on core 1, `esp_timer` |
| Octal PSRAM (`-m 8M -global ssi_psram.is_octal=true`) | yes | tensor arena (`ps_malloc`) |
| UART0, UART1 | yes | serial log; recorded samples in the test build |
| SPI flash | yes, but with the 8 MB chip the switch to QIO fails and the app asserts at start-up; the image is padded to 16 MB, which QEMU serves with a chip that accepts it (the header still says 8 MB) | |
| I2C | **no**: the `esp32s3` machine has no I2C controller | MPU6050 |

So the unmodified firmware boots, allocates the arena and stops at `ERROR: MPU6050 not responding`. To get further, the `*_qemu` PlatformIO envs build the same sketch with `-DGR_IMU_SOURCE_UART=1`, which swaps the `MPU6050` object for `esp32s3_inference/imu_uart.h`: it returns, per call, one recorded sample received on UART1, as the int16 registers the sensor would give. Everything else (sampler task, queue, sliding window, TFLite Micro, decision, `[T]`/`[G]`/`[BENCH]` lines) is the board firmware; with the flag off, the board build is unchanged (same code and data sections).

## What it checks

- `qemu_run.py boot --image <factory image>`: the release image boots up to the sensor check.
- `qemu_run.py stream --model float32|int8 --image <factory image of the *_qemu env>`: replays the trial streams of `tools/stream_sim.py` (same holdout windows, same rest, same seed) and compares, on the same input, the firmware with the host pipeline window by window, decision by decision, and each trial's outcome with the published simulation. `--check` fails on dropped samples or on a trial decided differently from the simulation; `--exact` also requires every window and decision to match the host.

Results of the full run (201 trials, both models): `server_python_capture_data/results/qemu.md`. In short:

- **float32**: every one of the 10,200 windows gets the host's class (scores equal to the 4 decimals the firmware prints), every decision is the host's, and 197/201 trials are correct, as in the published simulation, with the same decided classes in all 201.
- **int8**: the same 197/201 and the same decided classes in all 201 trials, but the window scores are not the host's: 38 of 10,200 windows get another class and 1,748 differ by more than 0.01, so decisions sometimes come a window earlier or later or with other vote counts. The difference stays with LiteRT's reference kernels, so it is not an x86 optimization; it is in how TFLite Micro (TensorFlowLite_ESP32 1.0.0) computes the int8 ops, not pinned down further. CI checks int8 on trial outcomes only (no `--exact`).
- **Memory**: arena 28.7 KB (float32) and 9.6 KB (int8) of the 300 KB allocated; 322 KB of internal heap and 7.7 MB of PSRAM left; about 30 KB of the 32 KB loop stack unused.
- **Time**: about 42.3 M instructions per `Invoke()` with either model, so at least 176 ms at 240 MHz: longer than the 100 ms hop. On the board the sample queue will fill and samples will be dropped (with `--shift 2`, 40 % of them, and each window then spans about 1.7 s instead of 1 s). GR-C4 measures the real figure.

## Time in QEMU

QEMU runs with `-icount shift=0`: one guest instruction is 1 ns of guest time, so `invoke_us` in the firmware's log is the number of instructions of `Invoke()` divided by 1000. The LX7 issues at most one instruction per cycle, so instructions / 240 MHz is a lower bound for the board; cache misses (weights in flash, arena in PSRAM) only add to it. It is not a measurement: that is GR-C4.

At 1 ns per instruction the emulated CPU is fast enough that no sample is dropped, which is what lets the firmware's windows be compared with the simulation's. `--shift 2` (4 ns, about 250 MHz at one instruction per cycle) shows what happens when `Invoke()` is longer than the hop.

## Running it locally

```bash
# Espressif QEMU: the archive and SHA-256 are in .github/workflows/qemu.yml
# (on Ubuntu: apt install libgcrypt20 libglib2.0-0 libpixman-1-0 libsdl2-2.0-0 libslirp0)
export QEMU=/path/to/qemu/bin/qemu-system-xtensa
pip install -r tests/requirements.txt platformio==6.2.0 esptool==4.8.1
(cd esp32s3_inference && pio run -e esp32s3_inference_qemu)
python .github/release/package_firmware.py --project esp32s3_inference \
    --env esp32s3_inference_qemu --name esp32s3_inference_qemu --out build/qemu
python tools/qemu_run.py stream --model float32 \
    --image build/qemu/esp32s3_inference_qemu-factory.bin --trials 5 --jobs 4
```

A QEMU instance takes about a minute to boot and then classifies a few windows per second; all 201 trials are about 10,200 windows per model.
