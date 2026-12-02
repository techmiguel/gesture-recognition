// =============================================================================
// ESP32-S3 gesture capture firmware (MPU6050 → WebSocket → PC)
// Mode: CAPTURE (streams raw samples to the Python server)
//
// Hardware:
//   - Microcontroller  : ESP32-S3
//   - Sensor           : MPU6050
//   - I2C SDA          : GPIO 8
//   - I2C SCL          : GPIO 9
//
// Dependencies (install from Arduino IDE > Library Manager):
//   - "WebSockets" by Markus Sattler      (arduinoWebSockets)
//   - "MPU6050" by Electronic Cats        (ElectronicCats/MPU6050)
//
// Board settings in Arduino IDE:
//   Tools > Board > ESP32S3 Dev Module
//   Tools > PSRAM > OPI PSRAM (for 8 MB PSRAM modules)
//
// Usage:
//   1. Set WIFI_SSID, WIFI_PASSWORD and SERVER_IP in secrets.h.
//   2. Upload this sketch to the ESP32-S3.
//   3. Open the Serial Monitor at 115200 baud for logs.
//   4. Start capture_server.py on the PC BEFORE powering the ESP32-S3.
// =============================================================================

#include <Wire.h>
#include <WiFi.h>
#include <WebSocketsClient.h>   // arduinoWebSockets
#include <MPU6050.h>            // ElectronicCats/MPU6050

// -----------------------------------------------------------------------------
// CONFIGURATION: copy secrets.h.template to secrets.h and fill in the values
// -----------------------------------------------------------------------------
#include "secrets.h"

static const char*    WIFI_SSID       = SECRET_WIFI_SSID;
static const char*    WIFI_PASSWORD   = SECRET_WIFI_PASSWORD;
static const char*    SERVER_IP       = SECRET_SERVER_IP;   // local IP of the PC
static const uint16_t SERVER_PORT     = 8765;
static const char*    WS_PATH         = "/";

// Sampling
static const int      SAMPLE_RATE_HZ  = 100;             // target rate
static const uint32_t SAMPLE_INTERVAL_US = 1000000UL / SAMPLE_RATE_HZ;

// I2C pins
static const int      PIN_SDA         = 8;
static const int      PIN_SCL         = 9;

// MPU6050 conversion factors
//   Accelerometer ±2g → 16384 LSB/g
//   Gyroscope ±250°/s → 131 LSB/(°/s)
static const float    ACC_SCALE       = 1.0f / 16384.0f;
static const float    GYR_SCALE       = 1.0f / 131.0f;

// -----------------------------------------------------------------------------
// Global variables
// -----------------------------------------------------------------------------
MPU6050          mpu;
WebSocketsClient ws;

volatile bool    wsConnected    = false;
uint32_t         lastSampleUs   = 0;
uint32_t         sampleCount    = 0;
uint32_t         lastStatsMs    = 0;

// Message buffer: "±X.XXXX,±X.XXXX,±X.XXXX,±XXX.XX,±XXX.XX,±XXX.XX\0"
// ~50 characters at most; 128 leaves margin
char             msgBuf[128];

// -----------------------------------------------------------------------------
// Callback WebSocket
// -----------------------------------------------------------------------------
void onWebSocketEvent(WStype_t type, uint8_t* payload, size_t length) {
    switch (type) {

        case WStype_CONNECTED:
            wsConnected = true;
            Serial.printf("[WS] Connected to ws://%s:%u%s\n",
                          SERVER_IP, SERVER_PORT, WS_PATH);
            break;

        case WStype_DISCONNECTED:
            wsConnected = false;
            Serial.println("[WS] Disconnected, retrying...");
            break;

        case WStype_TEXT:
            // The server may send control messages; they are ignored
            Serial.printf("[WS] Server: %s\n", payload);
            break;

        case WStype_ERROR:
            Serial.printf("[WS] Error: %s\n", payload ? (char*)payload : "unknown");
            break;

        default:
            break;
    }
}

// -----------------------------------------------------------------------------
// Wi-Fi initialization with retries
// -----------------------------------------------------------------------------
void initWiFi() {
    Serial.printf("[WiFi] Connecting to '%s'", WIFI_SSID);
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    uint8_t attempts = 0;
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
        if (++attempts >= 40) {   // 20 s maximum
            Serial.println("\n[WiFi] ERROR: could not connect. Restarting...");
            delay(1000);
            ESP.restart();
        }
    }
    Serial.printf("\n[WiFi] Connected. Local IP: %s\n",
                  WiFi.localIP().toString().c_str());
}

// -----------------------------------------------------------------------------
// MPU6050 initialization
// -----------------------------------------------------------------------------
void initMPU() {
    Wire.begin(PIN_SDA, PIN_SCL);
    Wire.setClock(400000);   // I2C Fast Mode (400 kHz)

    mpu.initialize();

    if (!mpu.testConnection()) {
        Serial.println("[MPU] ERROR: MPU6050 not responding on I2C.");
        Serial.println("      Check wiring: SDA→GPIO8, SCL→GPIO9, VCC→3.3V, GND.");
        while (true) {
            delay(1000);
        }
    }

    // Highest-resolution ranges
    mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_2);    // ±2g
    mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_250);    // ±250 °/s

    // Digital low-pass filter to reduce high-frequency noise
    // DLPF_CFG = 3 → BW ≈ 44 Hz (enough for hand movements)
    mpu.setDLPFMode(MPU6050_DLPF_BW_42);

    Serial.println("[MPU] MPU6050 initialized.");
    Serial.printf("      Accelerometer: ±2g     | Scale: %.6f g/LSB\n", ACC_SCALE);
    Serial.printf("      Gyroscope    : ±250°/s | Scale: %.6f (°/s)/LSB\n", GYR_SCALE);
}

// -----------------------------------------------------------------------------
// setup()
// -----------------------------------------------------------------------------
void setup() {
    Serial.begin(115200);
    delay(500);   // give the serial monitor time to attach

    Serial.println("==============================================");
    Serial.println("  ESP32-S3 | Gesture Capture v1.0");
    Serial.println("==============================================");

    initMPU();
    initWiFi();

    ws.begin(SERVER_IP, SERVER_PORT, WS_PATH);
    ws.onEvent(onWebSocketEvent);
    ws.setReconnectInterval(3000);   // retry every 3 s if the connection drops

    lastSampleUs = micros();
    lastStatsMs  = millis();

    Serial.printf("[INIT] Target sample rate: %d Hz\n", SAMPLE_RATE_HZ);
    Serial.println("[INIT] Waiting for the WebSocket connection...");
}

// -----------------------------------------------------------------------------
// loop()
// -----------------------------------------------------------------------------
void loop() {
    // Keep the WebSocket alive (automatic reconnection included)
    ws.loop();

    // Timing with micros() for better precision than delay()
    uint32_t now = micros();
    if ((now - lastSampleUs) >= SAMPLE_INTERVAL_US) {
        lastSampleUs = now;

        // Read all 6 axes in a single I2C transaction
        int16_t ax_raw, ay_raw, az_raw, gx_raw, gy_raw, gz_raw;
        mpu.getMotion6(&ax_raw, &ay_raw, &az_raw,
                       &gx_raw, &gy_raw, &gz_raw);

        // Convert to physical units
        float ax = ax_raw * ACC_SCALE;
        float ay = ay_raw * ACC_SCALE;
        float az = az_raw * ACC_SCALE;
        float gx = gx_raw * GYR_SCALE;
        float gy = gy_raw * GYR_SCALE;
        float gz = gz_raw * GYR_SCALE;

        // Serialize as compact CSV: ax,ay,az,gx,gy,gz
        // Format: 4 decimals for the accelerometer (~0.0001 g resolution)
        //         2 decimals for the gyroscope     (~0.01 °/s resolution)
        snprintf(msgBuf, sizeof(msgBuf),
                 "%.4f,%.4f,%.4f,%.2f,%.2f,%.2f",
                 ax, ay, az, gx, gy, gz);

        // Send only while connected; otherwise samples are dropped
        // (avoids a backlog that would desynchronize the capture)
        if (wsConnected) {
            ws.sendTXT(msgBuf);
            sampleCount++;
        }
    }

    // Statistics on Serial every 5 seconds
    uint32_t nowMs = millis();
    if (nowMs - lastStatsMs >= 5000) {
        float elapsed = (nowMs - lastStatsMs) / 1000.0f;
        float actualHz = sampleCount / elapsed;
        Serial.printf("[STATS] Samples sent: %u | Actual rate: %.1f Hz | Wi-Fi RSSI: %d dBm\n",
                      sampleCount, actualHz, WiFi.RSSI());
        sampleCount  = 0;
        lastStatsMs  = nowMs;
    }
}
