// Float32 inference of the exported station. No Arduino dependencies, no heap.
#pragma once
#include <math.h>
#include "model_data.h"

struct Result {
  float limits, maha, mewma;
  int top;  // measurement with the largest Mahalanobis contribution
};

class Scorer {
 public:
  void reset() {
    for (int j = 0; j < N_MEAS; j++) e_[j] = 0.0f;
  }

  // x: one unit in original units, NaN = missing.
  Result step(const float* x) {
    Result r = {0.0f, 0.0f, 0.0f, 0};
    float c[N_MEAS], d[N_MEAS];
    for (int j = 0; j < N_MEAS; j++) {
      float z = isnan(x[j]) ? 0.0f : (x[j] - MEDIAN[j]) / SCALE[j];  // missing -> median -> z = 0
      r.limits = fmaxf(r.limits, fabsf(z) / LIMIT[j]);               // limits use unclipped z
      c[j] = fminf(fmaxf(z, -CLIP_Z), CLIP_Z);
      d[j] = c[j] - MEAN_FIT[j];
      e_[j] = (1.0f - LAMBDA) * e_[j] + LAMBDA * (c[j] - MEAN_REF[j]);
    }
    float best = -INFINITY;
    for (int j = 0; j < N_MEAS; j++) {
      float pd = 0.0f, pe = 0.0f;
      for (int k = 0; k < N_MEAS; k++) {
        pd += PREC[j * N_MEAS + k] * d[k];
        pe += PREC[j * N_MEAS + k] * e_[k];
      }
      float contrib = d[j] * pd;
      r.maha += contrib;
      r.mewma += e_[j] * pe;
      if (contrib > best) { best = contrib; r.top = j; }
    }
    r.mewma *= (2.0f - LAMBDA) / LAMBDA;
    return r;
  }

 private:
  float e_[N_MEAS] = {0};
};
