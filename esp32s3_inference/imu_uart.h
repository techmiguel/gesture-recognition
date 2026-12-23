// Test-only IMU driver: replays recorded MPU6050 samples received on UART1.
//
// Built only with -DGR_IMU_SOURCE_UART=1 (PlatformIO envs *_qemu). It replaces the
// MPU6050 object in esp32s3_inference.ino and nothing else, so the sampler task,
// the queue, the sliding window, TFLite and the decision run exactly as in the
// normal firmware. It exists because the Espressif QEMU machine for the ESP32-S3
// emulates no I2C controller (see tools/qemu_run.py): the real sensor cannot be
// reached there, so its samples arrive on a UART instead.
//
// Frame, one per getMotion6() call: 'I' 'M' then ax ay az gx gy gz as int16
// little-endian, the raw register values the MPU6050 would return (±2 g, ±250 °/s).
// The firmware scales them with the same factors as with the real sensor.
// UART flow control comes from QEMU: when the guest RX buffer is full, QEMU stops
// reading the host side, so no sample is lost and one sample is consumed per 10 ms
// tick of the sampler task, as with the real sensor.
#pragma once

#include <Arduino.h>

namespace gr {

class UartImu {
public:
    static const int RX_PIN = 18;   // UART1 default pins on the ESP32-S3 DevKitC-1
    static const int TX_PIN = 17;

    void initialize() {
        Serial1.setRxBufferSize(4096);
        Serial1.begin(921600, SERIAL_8N1, RX_PIN, TX_PIN);
        Serial1.setTimeout(5000);
    }
    bool testConnection() { return true; }
    // Same calls as the MPU6050 driver; the replayed samples already carry the
    // capture settings (±2 g, ±250 °/s, DLPF 42 Hz).
    void setFullScaleAccelRange(uint8_t) {}
    void setFullScaleGyroRange(uint8_t) {}
    void setDLPFMode(uint8_t) {}

    // One recorded sample. Blocks until it arrives; if the host stops sending,
    // repeats the last sample after the timeout (the run is over by then).
    void getMotion6(int16_t* ax, int16_t* ay, int16_t* az,
                    int16_t* gx, int16_t* gy, int16_t* gz) {
        uint8_t prev = 0;
        for (;;) {
            uint8_t c;
            if (Serial1.readBytes(&c, 1) != 1) break;
            if (prev == 'I' && c == 'M') {
                uint8_t b[12];
                if (Serial1.readBytes(b, sizeof(b)) == sizeof(b)) {
                    for (int i = 0; i < 6; i++) last_[i] = (int16_t)(b[2 * i] | (b[2 * i + 1] << 8));
                }
                break;
            }
            prev = c;
        }
        *ax = last_[0]; *ay = last_[1]; *az = last_[2];
        *gx = last_[3]; *gy = last_[4]; *gz = last_[5];
    }

private:
    int16_t last_[6] = {0, 0, 16384, 0, 0, 0};
};

}  // namespace gr
