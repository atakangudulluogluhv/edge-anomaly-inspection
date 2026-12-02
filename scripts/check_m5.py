"""Compare the scores computed on the device with the Python reference.

    python scripts/check_m5.py --port COM3        (needs pyserial)

Fails unless every alarm decision and every top measurement is identical and
the largest relative score difference is below 1e-3. Writes
results/tabular/m5_check.csv (device output, including time per unit).
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    import serial

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    args = ap.parse_args()
    ref = pd.read_csv(REPO / "edge" / "m5stick" / "reference.csv")
    lines, inside = [], False
    with serial.Serial(args.port, 115200, timeout=5) as ser:
        time.sleep(3)                      # opening the port may reset the board
        ser.reset_input_buffer()
        ser.write(b"v")
        end = time.time() + 60
        while time.time() < end:
            s = ser.readline().decode(errors="replace").strip()
            if s.startswith("END"):
                print("free heap, MHz:", s[4:])
                break
            if inside:
                lines.append(s)
            inside = inside or s == "BEGIN"
        else:
            print("no END from the device")
            return 1
    names = ["unit", "limits", "mahalanobis", "mewma", "top",
             "limits_alarm", "maha_alarm", "mewma_alarm", "us"]
    dev = pd.read_csv(io.StringIO("\n".join(lines)), names=names)
    if len(dev) != len(ref):
        print(f"{len(dev)} rows from the device, expected {len(ref)}")
        return 1
    ok = True
    for c in ("limits", "mahalanobis", "mewma"):
        rel = float((np.abs(dev[c] - ref[c]) / np.maximum(np.abs(ref[c]), 1e-9)).max())
        ok &= rel < 1e-3
        print(f"{c:<12} max relative difference {rel:.2e}")
    for c in ("top", "limits_alarm", "maha_alarm", "mewma_alarm"):
        n = int((dev[c] != ref[c]).sum())
        ok &= n == 0
        print(f"{c:<12} {n} mismatches of {len(ref)}")
    print(f"time per unit: median {dev.us.median():.1f} us, p99 {dev.us.quantile(0.99):.1f} us")
    dev.to_csv(REPO / "results" / "tabular" / "m5_check.csv", index=False)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
