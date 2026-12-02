// Stand-alone replay of recorded SECOM units. The PC is only needed for flashing and for check_m5.py.
// Button A: pause / run.  Button B: switch page.  Serial 'v': score the whole stream and print it.
#include <M5Unified.h>
#include "scorer.h"

static const uint32_t PERIOD_MS = 500;
static const char* TRUTH_NAME[] = {"normal", "spike", "relation", "drift"};

M5Canvas canvas(&M5.Display);
Scorer scorer;
int unit = 0, page = 0;
bool paused = false;
uint32_t last = 0, us = 0;
Result res = {0, 0, 0, 0};
float hist_maha[N_UNITS], hist_mewma[N_UNITS];

// Data source. Replace this to read USB, I2C or CAN instead of the stored stream.
const float* read_unit(int i) { return &STREAM[i * N_MEAS]; }

void verdict(int y, const char* name, float score, float thr, const char* bad) {
  bool alarm = score > thr;
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(6, y);
  canvas.print(name);
  int w = (int)(fminf(score / thr / 2.0f, 1.0f) * 80);
  canvas.drawRect(96, y, 82, 14, TFT_DARKGREY);
  canvas.fillRect(97, y + 1, w, 12, alarm ? TFT_RED : TFT_GREEN);
  canvas.drawFastVLine(137, y - 2, 18, TFT_WHITE);  // threshold
  canvas.setTextColor(alarm ? TFT_RED : TFT_GREEN);
  canvas.setCursor(186, y);
  canvas.print(alarm ? bad : "OK");
}

void plot(const float* h, float thr, int y0, int height, const char* name) {
  canvas.setTextColor(TFT_WHITE);
  canvas.setCursor(4, y0);
  canvas.print(name);
  int base = y0 + height;
  canvas.drawFastHLine(0, base - height / 2, 240, TFT_DARKGREY);  // threshold
  int from = unit > 239 ? unit - 239 : 0;
  for (int i = from; i <= unit; i++) {
    int v = (int)(fminf(h[i] / thr / 2.0f, 1.0f) * height);
    canvas.drawPixel(i - from, base - v, h[i] > thr ? TFT_RED : TFT_GREEN);
  }
}

void draw() {
  canvas.fillScreen(TFT_BLACK);
  canvas.setTextSize(1);
  canvas.setFont(&fonts::Font2);
  if (page == 0) {
    canvas.setTextColor(TFT_LIGHTGREY);
    canvas.setCursor(6, 2);
    canvas.printf("SECOM replay  %03d/%d %s", unit + 1, N_UNITS, paused ? "PAUSED" : "");
    verdict(26, "Limits", res.limits, THR_LIMITS, "NOK");
    verdict(50, "Mahalanobis", res.maha, THR_MAHA, "NOK");
    verdict(74, "MEWMA", res.mewma, THR_MEWMA, "DRIFT");
    canvas.setTextColor(TFT_WHITE);
    canvas.setCursor(6, 98);
    if (res.maha > THR_MAHA) canvas.printf("top: m%03d", MEAS_ID[res.top]);
    canvas.setTextColor(TFT_LIGHTGREY);
    canvas.setCursor(150, 98);
    canvas.printf("%lu us", (unsigned long)us);
    canvas.setCursor(6, 117);
    canvas.printf("injected: %s", TRUTH_NAME[TRUTH[unit]]);
    if (TRUTH_MEAS[unit] >= 0) canvas.printf(" m%03d", MEAS_ID[TRUTH_MEAS[unit]]);
  } else {
    plot(hist_maha, THR_MAHA, 0, 64, "Mahalanobis");
    plot(hist_mewma, THR_MEWMA, 68, 64, "MEWMA");
  }
  canvas.pushSprite(0, 0);
}

void process() {
  if (unit == 0) scorer.reset();
  uint32_t t = micros();
  res = scorer.step(read_unit(unit));
  us = micros() - t;
  hist_maha[unit] = res.maha;
  hist_mewma[unit] = res.mewma;
}

void verify() {
  Scorer s;
  Serial.println("BEGIN");
  for (int i = 0; i < N_UNITS; i++) {
    uint32_t c0 = ESP.getCycleCount();
    Result r = s.step(read_unit(i));
    uint32_t c1 = ESP.getCycleCount();
    Serial.printf("%d,%.9g,%.9g,%.9g,%d,%d,%d,%d,%.2f\n", i, r.limits, r.maha, r.mewma, r.top,
                  r.limits > THR_LIMITS, r.maha > THR_MAHA, r.mewma > THR_MEWMA,
                  (float)(c1 - c0) / ESP.getCpuFreqMHz());
  }
  Serial.printf("END,%u,%u\n", (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getCpuFreqMHz());
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);
  canvas.createSprite(240, 135);
  process();
  draw();
}

void loop() {
  M5.update();
  bool dirty = false;
  if (Serial.available() && Serial.read() == 'v') verify();
  if (M5.BtnA.wasPressed()) { paused = !paused; dirty = true; }
  if (M5.BtnB.wasPressed()) { page ^= 1; dirty = true; }
  if (!paused && millis() - last >= PERIOD_MS) {
    last = millis();
    unit = (unit + 1) % N_UNITS;
    process();
    dirty = true;
  }
  if (dirty) draw();
  delay(5);
}
