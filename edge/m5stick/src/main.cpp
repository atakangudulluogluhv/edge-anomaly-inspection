// Stand-alone demo on recorded SECOM units. The PC is only needed for flashing and for check_m5.py.
// Button A: next scene.  Button B: details.  Serial 'v': score the whole stream and print it,
// 'a' / 'b': same as the buttons, 's': dump the screen (RGB565).
// Scenes show selected units; every score is computed live, from unit 0 on (the MEWMA has memory).
#include <M5Unified.h>
#include "scorer.h"

static const uint32_t FRAME_MS = 30;   // drift scene: one unit per frame, 200 units = about 6 s
static const int DRIFT_START = 200;

M5Canvas canvas(&M5.Display);
Scorer scorer;
int scene = 0, unit = 0, first_alarm = -1;
bool details = false;
uint32_t last = 0;
Result res = {0, 0, 0, 0};
float hist[N_UNITS];

// Data source. Replace this to read USB, I2C or CAN instead of the stored stream.
const float* read_unit(int i) { return &STREAM[i * N_MEAS]; }

void score_unit(int i) {
  res = scorer.step(read_unit(i));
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

static const uint16_t C_BG = 0x0000, C_DIM = 0x9CD3, C_LINE = 0x4A49, C_OK = 0x5E8B, C_NOK = 0xF9C7,
                      C_CLOUD = 0x5C95, C_INJ = 0xFDA6;
float max_ratio = 1.0f;  // largest MEWMA / threshold of the drift part, sets the chart scale

void text(const char* t, int x, int y, uint16_t c, textdatum_t d = textdatum_t::top_left,
          const lgfx::IFont* f = &fonts::Font2) {
  canvas.setFont(f);
  canvas.setTextDatum(d);
  canvas.setTextColor(c);
  canvas.drawString(t, x, y);
}

void header() {
  char b[40];
  snprintf(b, sizeof b, "Unit %d  SECOM replay", unit + 1);
  text(b, 4, 1, C_DIM);
  static const char* kind[] = {"", "inj: spike", "inj: relation", "inj: drift"};
  text(kind[TRUTH[unit]], 236, 1, C_INJ, textdatum_t::top_right);
  canvas.drawFastHLine(0, 19, 240, C_LINE);
}

void status(int y, const char* name, float ratio) {
  text(name, 148, y, C_DIM);
  text(ratio > 1 ? "NOK" : "OK", 148, y + 16, ratio > 1 ? C_NOK : C_OK, textdatum_t::top_left,
       &fonts::FreeSansBold9pt7b);
  char b[16];
  snprintf(b, sizeof b, "%.2fx", ratio);
  text(b, 236, y + 18, TFT_WHITE, textdatum_t::top_right);
}

// Two measurements of the unit against healthy units (dots) and the limits (box), in robust sigmas.
void draw_unit() {
  header();
  const int cx = 70, cy = 78;
  const float k = 14.0f;  // pixels per sigma
  for (int i = 0; i < N_CLOUD; i++) {
    int x = cx + (int)(CLOUD[2 * i] * k), y = cy - (int)(CLOUD[2 * i + 1] * k);
    if (x > 2 && x < 138 && y > 22 && y < 118) canvas.fillCircle(x, y, 1, C_CLOUD);
  }
  int bx = (int)(LIMIT[PAIR_X] * THR_LIMITS * k), by = (int)(LIMIT[PAIR_Y] * THR_LIMITS * k);
  canvas.drawRect(cx - bx, cy - by, 2 * bx, 2 * by, C_DIM);
  const float* u = read_unit(unit);
  float zx = isnan(u[PAIR_X]) ? 0 : (u[PAIR_X] - MEDIAN[PAIR_X]) / SCALE[PAIR_X];
  float zy = isnan(u[PAIR_Y]) ? 0 : (u[PAIR_Y] - MEDIAN[PAIR_Y]) / SCALE[PAIR_Y];
  int x = cx + (int)(zx * k), y = cy - (int)(zy * k);
  uint16_t c = maha_nok() ? C_NOK : C_OK;
  canvas.fillCircle(x, y, 3, c);
  canvas.drawCircle(x, y, 6, c);
  char b[24];
  snprintf(b, sizeof b, "m%03d", MEAS_ID[PAIR_Y]);
  text(b, 4, 22, C_DIM, textdatum_t::top_left, &fonts::Font0);
  snprintf(b, sizeof b, "m%03d  (box: limits)", MEAS_ID[PAIR_X]);
  text(b, cx, 125, C_DIM, textdatum_t::top_center, &fonts::Font0);
  canvas.drawFastVLine(142, 20, 115, C_LINE);
  status(24, "Limits", res.limits / THR_LIMITS);
  status(66, "Mahalanobis", res.maha / THR_MAHA);
  if (maha_nok()) {
    snprintf(b, sizeof b, "top: m%03d", MEAS_ID[res.top]);
    text(b, 148, 110, TFT_WHITE);
  }
}

void draw_details() {
  header();
  const char* names[] = {"Limits", "Mahalanobis", "MEWMA"};
  float ratio[] = {res.limits / THR_LIMITS, res.maha / THR_MAHA, res.mewma / THR_MEWMA};
  text("score / threshold", 236, 23, C_DIM, textdatum_t::top_right);
  char b[48];
  for (int i = 0; i < 3; i++) {
    int y = 42 + 22 * i;
    text(names[i], 4, y, TFT_WHITE);
    text(ratio[i] > 1 ? "NOK" : "OK", 130, y, ratio[i] > 1 ? C_NOK : C_OK);
    snprintf(b, sizeof b, "%.2f", ratio[i]);
    text(b, 236, y, TFT_WHITE, textdatum_t::top_right);
  }
  snprintf(b, sizeof b, "largest contribution: m%03d", MEAS_ID[res.top]);
  text(b, 4, 114, C_DIM);
}

void draw_drift() {
  header();
  char b[48];
  float now = res.mewma / THR_MEWMA;
  snprintf(b, sizeof b, "MEWMA %s  %.2fx", now > 1 ? "NOK" : "OK", now);
  text(b, 4, 22, now > 1 ? C_NOK : C_OK);
  const int base = 133, h = 92, n = N_UNITS - DRIFT_START - 1;
  const float px_ratio = h / (max_ratio * 1.05f);
  int lim = base - (int)px_ratio;
  canvas.drawFastHLine(0, lim, 240, C_DIM);
  text("threshold", 236, lim + 3, C_DIM, textdatum_t::top_right, &fonts::Font0);
  if (first_alarm >= 0) {
    canvas.drawFastVLine((first_alarm - DRIFT_START) * 239 / n, 42, base - 42, C_LINE);
    snprintf(b, sizeof b, "first alarm: %d", first_alarm + 1);
    text(b, 236, 22, TFT_WHITE, textdatum_t::top_right);
  }
  int px = 0, py = base;
  for (int i = DRIFT_START; i <= unit; i++) {
    int x = (i - DRIFT_START) * 239 / n, y = base - (int)(hist[i] / THR_MEWMA * px_ratio);
    if (i > DRIFT_START) {
      uint16_t c = hist[i] > THR_MEWMA ? C_NOK : C_OK;
      canvas.drawLine(px, py, x, y, c);
      canvas.drawLine(px, py + 1, x, y + 1, c);
    }
    px = x;
    py = y;
  }
}

void draw() {
  canvas.fillScreen(C_BG);
  canvas.setTextSize(1);
  canvas.setTextDatum(textdatum_t::middle_center);
  if (details) {
    draw_details();
  } else if (scene == 2) {
    draw_drift();
  } else {
    draw_unit();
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
  for (int i = 0; i < N_UNITS; i++) {
    float r = scorer.step(read_unit(i)).mewma / THR_MEWMA;
    if (i >= DRIFT_START) max_ratio = fmaxf(max_ratio, r);
  }
  start_scene();
  draw();
}

void loop() {
  M5.update();
  bool dirty = false;
  int cmd = Serial.available() ? Serial.read() : -1;
  if (cmd == 'v') verify();
  if (cmd == 's') {
    Serial.print("SHOT");
    for (int y = 0; y < 135; y++)
      for (int x = 0; x < 240; x++) {
        uint16_t c = canvas.readPixel(x, y);
        Serial.write(c >> 8);
        Serial.write(c & 255);
      }
  }
  if (M5.BtnA.wasPressed() || cmd == 'a') {
    scene = (scene + 1) % 3;
    details = false;
    start_scene();
    last = millis();
    dirty = true;
  }
  if (M5.BtnB.wasPressed() || cmd == 'b') { details = !details; dirty = true; }
  if (scene == 2 && unit < N_UNITS - 1 && millis() - last >= FRAME_MS) {  // stops at the end
    last = millis();
    score_unit(unit + 1);
    if (first_alarm < 0 && mewma_nok()) first_alarm = unit;
    dirty = true;
  }
  if (dirty) draw();
  delay(2);
}
