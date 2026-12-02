// Stand-alone demo on recorded SECOM units. The PC is only needed for flashing and for check_m5.py.
// Button A: next scene.  Button B: details.  Serial 'v': score the whole stream and print it.
// Scenes show selected units; every score is computed live, from unit 0 on (the MEWMA has memory).
#include <M5Unified.h>
#include "scorer.h"

static const uint32_t FRAME_MS = 30;   // drift scene: one unit per frame, 200 units = about 6 s
static const int DRIFT_START = 200;

M5Canvas canvas(&M5.Display);
Scorer scorer;
int scene = 0, unit = 0, first_alarm = -1;
bool details = false;
uint32_t last = 0, us = 0;
Result res = {0, 0, 0, 0};
float hist[N_UNITS];

// Data source. Replace this to read USB, I2C or CAN instead of the stored stream.
const float* read_unit(int i) { return &STREAM[i * N_MEAS]; }

void score_unit(int i) {
  uint32_t t = micros();
  res = scorer.step(read_unit(i));
  us = micros() - t;
  unit = i;
  hist[i] = res.mewma;
}

bool limits_nok() { return res.limits > THR_LIMITS; }
bool maha_nok() { return res.maha > THR_MAHA; }
bool mewma_nok() { return res.mewma > THR_MEWMA; }

bool is_scene_unit() {
  if (scene == 0) return TRUTH[unit] == 0 && !limits_nok() && !maha_nok() && !mewma_nok();
  if (scene == 1) return TRUTH[unit] == 2 && !limits_nok() && maha_nok();
  return unit == DRIFT_START - 1;
}

void start_scene() {
  scorer.reset();
  first_alarm = -1;
  for (int i = 0; i < N_UNITS; i++) {
    score_unit(i);
    if (is_scene_unit()) return;
  }
}

void half(int x, const char* title, bool nok) {
  canvas.fillRect(x, 0, 120, 106, nok ? TFT_RED : TFT_DARKGREEN);
  canvas.setTextColor(TFT_WHITE);
  canvas.setFont(&fonts::FreeSansBold9pt7b);
  canvas.drawString(title, x + 60, 22);
  canvas.setFont(&fonts::FreeSansBold24pt7b);
  canvas.drawString(nok ? "NOK" : "OK", x + 60, 66);
}

void draw_details() {
  canvas.setTextDatum(textdatum_t::top_left);
  canvas.setFont(&fonts::FreeSans9pt7b);
  const char* names[] = {"Limits", "Mahalanobis", "MEWMA"};
  float ratio[] = {res.limits / THR_LIMITS, res.maha / THR_MAHA, res.mewma / THR_MEWMA};
  for (int i = 0; i < 3; i++) {
    canvas.setTextColor(ratio[i] > 1 ? TFT_RED : TFT_GREEN);
    canvas.drawString(names[i], 6, 6 + 26 * i);
    char b[32];
    snprintf(b, sizeof b, "%.2f x thr", ratio[i]);
    canvas.drawString(b, 130, 6 + 26 * i);
  }
  char b[48];
  canvas.setTextColor(TFT_WHITE);
  snprintf(b, sizeof b, "unit %d   %lu us", unit + 1, (unsigned long)us);
  canvas.drawString(b, 6, 86);
  snprintf(b, sizeof b, "SECOM replay  injected: %s",
           TRUTH[unit] == 0 ? "no" : TRUTH[unit] == 1 ? "spike" : TRUTH[unit] == 2 ? "relation" : "drift");
  canvas.setFont(&fonts::Font2);
  canvas.drawString(b, 6, 113);
}

void draw_drift() {
  canvas.setFont(&fonts::FreeSansBold18pt7b);
  bool seen = first_alarm >= 0;
  canvas.fillRect(0, 0, 240, 40, seen ? TFT_RED : TFT_DARKGREEN);
  canvas.setTextColor(TFT_WHITE);
  canvas.drawString(seen ? "DRIFT" : "OK", 120, 20);
  const int base = 133, h = 88;
  canvas.drawFastHLine(0, base - h / 2, 240, TFT_WHITE);  // threshold
  int px = 0, py = base;
  for (int i = DRIFT_START; i <= unit; i++) {
    int x = (i - DRIFT_START) * 239 / (N_UNITS - DRIFT_START - 1);
    int y = base - (int)(fminf(hist[i] / THR_MEWMA / 2.0f, 1.0f) * h);
    if (i > DRIFT_START) canvas.drawLine(px, py, x, y, hist[i] > THR_MEWMA ? TFT_RED : TFT_GREEN);
    px = x;
    py = y;
  }
}

void draw() {
  canvas.fillScreen(TFT_BLACK);
  canvas.setTextSize(1);
  canvas.setTextDatum(textdatum_t::middle_center);
  if (details) {
    draw_details();
  } else if (scene == 2) {
    draw_drift();
  } else {
    half(0, "LIMITS", limits_nok());
    half(120, "MODEL", maha_nok());
    canvas.drawFastVLine(120, 0, 106, TFT_BLACK);
    canvas.setFont(&fonts::FreeSansBold9pt7b);
    canvas.setTextColor(TFT_WHITE);
    char b[32] = "healthy unit";
    if (maha_nok()) snprintf(b, sizeof b, "check sensor m%03d", MEAS_ID[res.top]);
    canvas.drawString(b, 120, 121);
  }
  canvas.pushSprite(0, 0);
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
  M5.Display.setBrightness(200);
  canvas.createSprite(240, 135);
  start_scene();
  draw();
}

void loop() {
  M5.update();
  bool dirty = false;
  if (Serial.available() && Serial.read() == 'v') verify();
  if (M5.BtnA.wasPressed()) {
    scene = (scene + 1) % 3;
    details = false;
    start_scene();
    last = millis();
    dirty = true;
  }
  if (M5.BtnB.wasPressed()) { details = !details; dirty = true; }
  if (scene == 2 && unit < N_UNITS - 1 && millis() - last >= FRAME_MS) {  // stops at the end
    last = millis();
    score_unit(unit + 1);
    if (first_alarm < 0 && mewma_nok()) first_alarm = unit;
    dirty = true;
  }
  if (dirty) draw();
  delay(2);
}
