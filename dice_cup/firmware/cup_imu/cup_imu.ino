// Cup IMU streamer: ESP32 + MPU6050 -> Mac (UDP over Wi-Fi and/or USB serial)
//
// Wiring (ESP32 DevKit): MPU6050 VCC-3V3, GND-GND, SDA-GPIO21, SCL-GPIO22
// Mount the board firmly on the outside of the cup (hot glue or double-sided tape).
//
// Output: one text line per sample, batched 25 lines per UDP packet
//   I,<micros>,<ax>,<ay>,<az>,<gx>,<gy>,<gz>\n
// Raw counts: +-16 g (2048 LSB/g), +-2000 deg/s (16.4 LSB/(deg/s)). The Mac converts units.
// 500 Hz sampling, DLPF 184 Hz: fast enough to catch the slam and dice hitting the cup wall.

#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>

// ---- edit these --------------------------------------------------------------
const char* WIFI_SSID = "YOUR_WIFI";
const char* WIFI_PASS = "YOUR_PASSWORD";
const char* TARGET_IP = "255.255.255.255";  // broadcast; or your Mac's IP, e.g. "192.168.0.10"
const uint16_t TARGET_PORT = 4210;
const bool SERIAL_STREAM = true;            // also print samples on USB serial (921600 baud)
// -------------------------------------------------------------------------------

const int SDA_PIN = 21;
const int SCL_PIN = 22;
const uint8_t MPU = 0x68;
const uint32_t SAMPLE_US = 2000;  // 500 Hz
const int BATCH = 25;             // 25 samples = 50 ms per packet

WiFiUDP udp;
bool wifiOk = false;
char buf[BATCH * 64];
int bufLen = 0;
int bufCount = 0;
uint32_t nextUs = 0;

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

uint8_t readReg(uint8_t reg) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)1);
  return Wire.available() ? Wire.read() : 0xFF;
}

bool readSample(int16_t v[6]) {
  Wire.beginTransmission(MPU);
  Wire.write(0x3B);  // ACCEL_XOUT_H; 14 bytes: accel xyz, temp, gyro xyz
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU, (uint8_t)14) != 14) return false;
  uint8_t b[14];
  for (int i = 0; i < 14; i++) b[i] = Wire.read();
  v[0] = (b[0] << 8) | b[1];
  v[1] = (b[2] << 8) | b[3];
  v[2] = (b[4] << 8) | b[5];
  v[3] = (b[8] << 8) | b[9];
  v[4] = (b[10] << 8) | b[11];
  v[5] = (b[12] << 8) | b[13];
  return true;
}

void setup() {
  Serial.begin(921600);
  delay(200);
  Wire.begin(SDA_PIN, SCL_PIN, 400000);

  writeReg(0x6B, 0x01);  // PWR_MGMT_1: wake up, clock = gyro X PLL
  delay(50);
  writeReg(0x1A, 0x01);  // CONFIG: DLPF 184 Hz (accel) / 188 Hz (gyro), 1 kHz internal rate
  writeReg(0x19, 0x00);  // SMPLRT_DIV: 1 kHz output, we poll at 500 Hz
  writeReg(0x1B, 0x18);  // GYRO_CONFIG: +-2000 deg/s
  writeReg(0x1C, 0x18);  // ACCEL_CONFIG: +-16 g
  uint8_t who = readReg(0x75);
  Serial.printf("# WHO_AM_I = 0x%02X (0x68 expected; clones may differ)\n", who);

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // Wi-Fi power save adds 100 ms+ jitter
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  uint32_t t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(200);
  wifiOk = WiFi.status() == WL_CONNECTED;
  if (wifiOk) {
    udp.begin(TARGET_PORT + 1);
    Serial.printf("# Wi-Fi OK, IP %s, sending to %s:%u\n",
                  WiFi.localIP().toString().c_str(), TARGET_IP, TARGET_PORT);
  } else {
    Serial.println("# Wi-Fi failed: serial only");
  }
  nextUs = micros();
}

void loop() {
  uint32_t now = micros();
  if ((int32_t)(now - nextUs) < 0) return;
  if ((int32_t)(now - nextUs) > 50000) nextUs = now;  // fell behind (e.g. Wi-Fi stall): resync
  nextUs += SAMPLE_US;

  int16_t v[6];
  if (!readSample(v)) return;
  bufLen += snprintf(buf + bufLen, sizeof(buf) - bufLen, "I,%lu,%d,%d,%d,%d,%d,%d\n",
                     (unsigned long)now, v[0], v[1], v[2], v[3], v[4], v[5]);
  if (++bufCount < BATCH) return;

  if (wifiOk) {
    udp.beginPacket(TARGET_IP, TARGET_PORT);
    udp.write((const uint8_t*)buf, bufLen);
    udp.endPacket();
  }
  if (SERIAL_STREAM) Serial.write((const uint8_t*)buf, bufLen);
  bufLen = 0;
  bufCount = 0;
}
