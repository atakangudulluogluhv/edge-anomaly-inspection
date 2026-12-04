# Few-shot visual anomaly detection for industrial inspection, on the edge

[![tests](https://github.com/atakangudulluogluhv/edge-anomaly-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/atakangudulluogluhv/edge-anomaly-inspection/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![PatchCore on a bent metal nut: input with the true defect outlined, anomaly map, thresholded overlay](docs/examples/banner.png)

<sub>PatchCore on a bent `metal_nut` (MVTec AD). Left: input with the true defect
outlined in green. Middle: anomaly map. Right: overlay, flagged region in red.</sub>

Detect defective parts on a production line from camera images, using **only
images of good parts** for training, and do it fast enough to run on a small
CPU-only device next to the line.

The project compares methods of increasing complexity on three categories of
the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
benchmark (`metal_nut`, `screw`, `transistor`) under one shared, leak-free
evaluation protocol. Besides the usual AUROC it reports what a factory
actually runs on: the share of defects caught at a fixed false-reject rate,
with confidence intervals, and the CPU time per image.

The same one-class question is also studied on tabular
[end-of-line measurements](#end-of-line-measurements-secom), where a trained
model runs stand-alone on a [microcontroller](#edge-demo-m5stickc-plus2).

> **Status:** work in progress. Classical baseline, autoencoder, PatchCore, the
> tabular track and the microcontroller demo are done; robustness tests and
> edge deployment of the image models are next (see [Roadmap](#roadmap)).
>
> **Scope:** the image results use all good images of the fit split (80% of the
> official train set); few-shot runs with a handful of images are not done yet.
> Only the tabular model runs on an edge device so far; the image models are timed
> on the CPU of the development PC.

## Why one-class learning

On a real line, defective parts are rare and new defect types keep appearing,
so there is never enough labelled defect data to train a classifier. Every
method here learns what *normal* looks like from good images and gives each
new image an **anomaly score**; a part is rejected if the score is above a
threshold. The threshold is set from good parts only, as it would be in a
factory.

## Results so far

Test split, threshold set on the calibration split at a **5% false-reject
rate** (FRR). Recall is the share of defective parts caught; the brackets are
95% Wilson intervals. Inference time is measured on the CPU of the development PC
(averaged over the test split).

| Method | Category | Image AUROC | Pixel AUROC | AUPRO | Recall @ 5% FRR | Test FRR | ms / image (CPU) |
|---|---|---|---|---|---|---|---|
| Classical golden image | metal_nut | 0.836 | 0.765 | 0.631 | 29/46 (0.49–0.75) | 3/11 | 30.7 |
| | screw | 0.542 | 0.721 | 0.371 | 20/59 (0.23–0.47) | 4/21 | 94.5 |
| | transistor | 0.827 | 0.743 | 0.450 | 11/20 (0.34–0.74) | 0/30 | 2.9 |
| Convolutional autoencoder | metal_nut | 0.607 | 0.889 | 0.651 | 20/46 (0.30–0.58) | 2/11 | 10.3 |
| | screw | 0.894 | 0.983 | 0.918 | 30/59 (0.38–0.63) | 0/21 | 10.1 |
| | transistor | 0.790 | 0.903 | 0.719 | 10/20 (0.30–0.70) | 4/30 | 10.0 |
| PatchCore, 256 px | metal_nut | **0.998** | 0.987 | 0.953 | 45/46 (0.89–1.00) | 0/11 | 54.9 |
| | screw | **0.972** | 0.985 | 0.932 | 47/59 (0.68–0.88) | 0/21 | 19.8 |
| | transistor | **1.000** | 0.975 | 0.942 | 20/20 (0.84–1.00) | 5/30 | 91.3 |
| PatchCore, 512 px | metal_nut | 0.998 | 0.977 | 0.951 | 45/46 (0.89–1.00) | 1/11 | 76.6 |
| | screw | 0.976 | 0.993 | 0.969 | 54/59 (0.82–0.96) | 0/21 | 419.3 |
| | transistor | 0.965 | 0.876 | 0.791 | 19/20 (0.76–0.99) | 3/30 | 746.4 |

PatchCore times, especially at 512 px, were taken while other jobs were running and
need to be re-measured. Backbone and memory size were chosen on val, so they
differ between rows.

Source: [`results/main.csv`](results/main.csv). Recall per defect type is in
[`results/per_defect.csv`](results/per_defect.csv), and the validation score of every
hyperparameter tried is in [`results/tuning.csv`](results/tuning.csv).

**Key findings**

- **PatchCore has the best image AUROC in every category** (0.998 / 0.972 /
  1.000 at 256 px) without any training. A perfect ranking is not a perfect
  threshold: on transistor it still rejects 5/30 good parts.
- **Higher resolution helps only where defects are thin.** At 512 px screw
  recall rises from 47/59 to 54/59 (partly a larger backbone), transistor gets
  worse (cause not investigated), and every image costs more time.
- **Between the two simpler methods** the golden image is better where parts can
  be aligned exactly (metal_nut, transistor), the autoencoder on screw,
  where the threads never line up with a reference image.
- **Screw: 0.54 → 0.89.** The classical method compares every screw with
  one reference image, and the threads of a good screw land between the
  reference threads. The autoencoder compares each screw with its own
  reconstruction, so alignment no longer matters.
- **Subtle defects on shiny surfaces are the hardest case.** Metal nut
  scratches and colour defects are mostly missed by the golden image and the
  autoencoder, because specular highlights on good nuts score just as high.
  PatchCore catches 21 of these 22.
- **Pixel AUROC flatters the two simpler methods.** Most pixels are background and large
  defects contain most defect pixels, so pixel AUROC stays high even when small
  defects are missed. AUPRO (area under the per-region overlap curve up to a 30%
  false-positive rate on good pixels, every defect region weighted equally) is 0.07–0.35
  lower for them; on
  metal_nut the autoencoder drops from 0.889 pixel AUROC to 0.651 AUPRO, close
  to the classical method's 0.631. Only the autoencoder on screw keeps a high value (0.918).
- **Small samples matter.** transistor has 5 test images per defect type, and
  the test sets have 11–30 good images, so differences of a few percentage
  points are within noise. Every rate is reported with a confidence interval.

Example anomaly maps (left: image with the ground-truth defect outlined in
green; middle: anomaly map; right: overlay with the thresholded region in red):

| Classical, screw | Autoencoder, screw |
|---|---|
| ![classical screw](docs/examples/classical_screw.png) | ![autoencoder screw](docs/examples/autoencoder_screw.png) |

More figures are in [`docs/examples/`](docs/examples/).

## End-of-line measurements (SECOM)

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom): 1567 units, 590
measurements, pass/fail, timestamps. The split is ordered in time (train on
the past, test on the future). Full numbers and caveats:
[docs/notes.md](docs/notes.md); tables: [`results/tabular/`](results/tabular/).

- **Real fails are barely visible:** test AUROC 0.46–0.63 over five methods, 28
  test fails, so no method is clearly better.
- **Injected faults, 20-measurement stations, 5% target FRR:** a broken
  relation between two correlated measurements is detected 90% of the time by
  Mahalanobis and 8% by per-measurement limits. The faults are synthetic
  and the pairs have |r| ≥ 0.9, the structure Mahalanobis is built for.
- **One model over all 434 measurements is insensitive:** an 8σ spike is caught
  11–23% of the time. Model per station.
- **Slow drift needs memory.** On shuffled data MEWMA (λ = 0.05) alarms at a
  median drift of 0.65σ, EWMA at about 1σ, per-unit scores near 3σ. In real
  production order both λ = 0.05 monitors alarm on 5/5 stations without any
  injected fault: the process itself is not stationary.

## Edge demo (M5StickC Plus2)

One 20-measurement station is trained on the PC and scored on an ESP32
([`edge/m5stick/`](edge/m5stick/)). The device imputes, standardises, scores
and displays; the PC is not needed after flashing. It replays recorded SECOM
units with injected faults; it has not been tested on a live line.

| Check | Result |
|---|---|
| Decisions and top measurement equal to Python | 400/400 |
| Largest relative score difference | 1.2e-6 |
| Time per unit (scoring only) | median 164 µs, p99 200 µs (varied between firmware builds, cause unknown) |
| Firmware flash / static RAM | 532 KB / 27 KB |
| Alarms on the 191 units without an injected fault | limits 30, Mahalanobis 25 (5% target), MEWMA 5 |

The last row is a limitation. On this station sample size alone does not explain the
excess (random redraws give about 2–10%), so something changed over time; the cause
is not known. Over 20 stations the median false-reject rate is 4.5% (limits) and
5.8% (Mahalanobis), but 6 and 5 stations are clearly above what random redraws give
(`scripts/drift_cause.py`).

```bash
python scripts/export_m5.py                       # train, write model_data.h
pio run -d edge/m5stick -t upload --upload-port COM3
python scripts/check_m5.py --port COM3            # compare with Python
```

## Methods

| Method | Idea | Code |
|---|---|---|
| Classical golden image | Align each part (centroid + polar FFT + ECC), compare with the per-pixel median of good parts, normalise by per-pixel spread (z-score). | [`classical.py`](src/anomaly/methods/classical.py) |
| Convolutional autoencoder | Compress each image to a 64-number vector and reconstruct it; trained on good parts only, so defects are reconstructed badly and show up in the reconstruction error. | [`autoencoder.py`](src/anomaly/methods/autoencoder.py) |
| PatchCore | Compare patch features from an ImageNet CNN with a memory bank (coreset) of good-part features. | [`patchcore.py`](src/anomaly/methods/patchcore.py) |

Category-specific choices follow the physics of the part. For example,
transistor images are never aligned or rotated, because one defect type is a
misplaced transistor, and the autoencoder never uses flip augmentation,
because one metal nut defect is a mirrored nut. The reasoning for every choice is
in [docs/theory.md](docs/theory.md).

## Evaluation protocol

The official benchmark has only train (good images) and test. Choosing
thresholds or hyperparameters on test leaks information, so the project uses
four fixed splits (seed 0, committed in [`splits/`](splits/)):

| Split | Source | Content | Used for |
|---|---|---|---|
| fit | official train | 80% of good images | training |
| calib | official train | 20% of good images | thresholds at 1% and 5% FRR |
| val | official test | 50% of each defect type and of good | hyperparameters |
| test | official test | the other 50% | every reported number |

- **Thresholds come from calib, not val.** A val half has only 11–30 good
  images, calib has 43–64, and a threshold needs only good images.
- **5% FRR is the main operating point.** With about 50 calib images, a 1%
  threshold is simply the highest score seen; it is reported, but with a
  confidence interval.
- `check_no_leak` stops the run if any image appears in two splits.

Every method implements the same two-function interface
([`base.py`](src/anomaly/methods/base.py)): `fit(good_images)` and
`score(images) -> (image_scores, anomaly_maps)`. The evaluation code
([`evaluation.py`](src/anomaly/evaluation.py), [`evaluate.py`](scripts/evaluate.py))
is therefore written once and is the same for every method.

## Getting started

Requires Python 3.10+. An NVIDIA GPU speeds up autoencoder training; scoring
always runs on the CPU.

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate

# Install torch for your hardware first (CPU or CUDA; see requirements.txt), then:
pip install -r requirements.txt

pytest                              # unit tests on synthetic images, no dataset needed
python scripts/download.py          # MVTec AD, about 730 MB for the three categories
python scripts/make_splits.py       # rebuilds splits/*.json (already committed)

python scripts/evaluate.py --method classical
python scripts/evaluate.py --method autoencoder --categories screw
python scripts/evaluate.py --method patchcore
python scripts/evaluate.py --method patchcore --experiment res512 --image-size 512

# tabular track; put secom.data and secom_labels.data in tabular.data_root first
python scripts/evaluate_tabular.py
python scripts/inject_faults.py
python scripts/drift_experiment.py
python scripts/drift_cause.py
```

The data location is set by `data_root` in
[`configs/default.yaml`](configs/default.yaml) or by the `ANOMALY_DATA_ROOT`
environment variable. Keep it outside synced folders such as OneDrive.
Hyperparameter grids, per-category choices and the device are also set in
that file.

Each `evaluate.py` run writes or updates:

| Output | Content |
|---|---|
| `results/main.csv` | one row per method, category and FRR target |
| `results/per_defect.csv` | recall per defect type |
| `results/tuning.csv` | validation AUROC of every hyperparameter tried |
| `results/scores/<method>_<category>.csv` | score of every calib, val and test image |
| `docs/examples/<method>_<category>.png` | anomaly maps for one image per defect type and the two highest-scoring good images |

## Repository layout

```
configs/default.yaml        data path, splits, per-method settings and grids
scripts/
  download.py               fetch and verify MVTec AD
  make_splits.py            build the fixed fit/calib/val/test splits
  evaluate.py               fit -> tune on val -> threshold on calib -> report on test
  evaluate_tabular.py, inject_faults.py, drift_experiment.py   SECOM experiments
  drift_cause.py            false-reject rate: time order vs random redraws
  export_m5.py, check_m5.py   export to the microcontroller, compare with Python
edge/m5stick/               stand-alone ESP32 firmware (PlatformIO)
src/anomaly/
  data/                     dataset index, split logic, torch Dataset
  methods/                  base interface, classical, autoencoder, patchcore
  tabular/                  SECOM split, detectors, fault injection, drift monitors
  metrics.py                AUROC, thresholds at a fixed FRR, Wilson intervals
  evaluation.py             shared evaluation and CSV output
  viz.py                    anomaly map figures (OpenCV only)
splits/                     committed split files
results/                    committed result tables and per-image scores
tests/                      unit tests (synthetic data, run in CI)
docs/
  theory.md                 the ideas behind each method and metric
  notes.md                  working log: decisions, findings, bugs, open items
  faq.md                    design choices and their reasons
  examples/                 anomaly map figures
```

## Roadmap

- [x] Problem setup: data download, leak-free split protocol, metrics, tests
- [x] Classical golden-image baseline
- [x] Convolutional autoencoder
- [x] Pretrained-feature method (PatchCore), higher input resolution for thin screw defects
- [x] Tabular track: SECOM, injected faults, slow drift
- [x] Tabular model on a microcontroller
- [x] AUPRO metric
- [ ] Few-shot runs (5, 10 and 20 good images)
- [ ] Robustness to lighting changes
- [ ] ONNX export and edge benchmark of the image models
- [ ] Failure gallery and final write-up

## Data and licence

The code is released under the [MIT licence](LICENSE). It does not cover the
third-party data below.

- **MVTec AD:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
  (non-commercial use only). The dataset is not included. The figures in
  [`docs/examples/`](docs/examples/) are adapted from its images (resized, with
  anomaly maps and outlines added) and are shared under the same licence. Paper:
  Bergmann et al., "MVTec AD – A Comprehensive Real-World Dataset for
  Unsupervised Anomaly Detection", CVPR 2019.
- **SECOM:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode).
  McCann, M. & Johnston, A. (2008). SECOM [Dataset]. UCI Machine Learning
  Repository. https://doi.org/10.24432/C54305. Files in `edge/m5stick/` contain
  data derived from it: 20 measurements of 400 units, with injected faults.
