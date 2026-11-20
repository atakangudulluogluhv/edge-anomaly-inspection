# Few-shot visual anomaly detection for industrial inspection, on the edge

Work in progress. The full README will be written from real results at the end.
The ideas behind each milestone are explained in [docs/theory.md](docs/theory.md).

## Data

- **MVTec AD**: categories `metal_nut`, `screw`, `transistor`.
  Licence: CC BY-NC-SA 4.0 (non-commercial), per the
  [official dataset page](https://www.mvtec.com/company/research/datasets/mvtec-ad).
  Paper: Bergmann et al., "MVTec AD – A Comprehensive Real-World Dataset for
  Unsupervised Anomaly Detection", CVPR 2019.
- The data is not in this repo. `scripts/download.py` fetches it into `data_root`
  (from `configs/default.yaml`, or from the `ANOMALY_DATA_ROOT` env var). Keep it out of
  synced folders such as OneDrive.

## Split protocol

The official benchmark has only train (good) and test. Tuning thresholds on test
leaks information, so this project uses four fixed splits (seed 0, saved in `splits/*.json`):

| split | source | content | used for |
|---|---|---|---|
| fit | official train | 80% of good images | training |
| calib | official train | 20% of good images | setting thresholds at 1% / 5% false-reject rate |
| val | official test | 50% of each defect type and of good | choosing hyperparameters |
| test | official test | the other 50% | every reported number |

Thresholds come from `calib` and not from `val`. The official test set has only
22–60 good images per category, so a val half has 11–30. A 1% false-reject threshold
set on so few images is just the highest score seen. With 43–64 calib images the 1%
threshold is still close to the maximum, so 5% is the main operating point and 1% is
reported with a confidence interval.

## How to run (so far)

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
# install torch for your hardware first, see requirements.txt
pip install -r requirements.txt
pytest                             # a few seconds, no dataset needed
python scripts/download.py         # about 730 MB for the three categories
python scripts/make_splits.py
```
