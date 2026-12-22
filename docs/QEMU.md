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

Results of the full run (201 trials, both models): `server_python_capture_data/results/qemu_*.md`.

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
