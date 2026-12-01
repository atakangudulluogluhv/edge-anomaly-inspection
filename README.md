# Few-shot visual anomaly detection for industrial inspection, on the edge

Detect defective parts on a production line from camera images, using **only
images of good parts** for training, and do it fast enough to run on a small
CPU-only device next to the line.

The project compares methods of increasing complexity on three categories of
the [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad)
benchmark (`metal_nut`, `screw`, `transistor`) under one shared, leak-free
evaluation protocol. Besides the usual AUROC it reports what a factory
actually runs on: the share of defects caught at a fixed false-reject rate,
with confidence intervals, and the CPU time per image.

> **Status:** work in progress. The classical baseline and the convolutional
> autoencoder are done; pretrained-feature methods and edge deployment are
> next (see [Roadmap](#roadmap)).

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
| Classical golden image | metal_nut | **0.836** | 0.765 | 0.631 | 29/46 (0.49–0.75) | 3/11 | 30.7 |
| | screw | 0.542 | 0.721 | 0.371 | 20/59 (0.23–0.47) | 4/21 | 94.5 |
| | transistor | **0.827** | 0.743 | 0.450 | 11/20 (0.34–0.74) | 0/30 | 2.9 |
| Convolutional autoencoder | metal_nut | 0.607 | 0.889 | 0.651 | 20/46 (0.30–0.58) | 2/11 | 10.3 |
| | screw | **0.894** | 0.983 | 0.918 | 30/59 (0.38–0.63) | 0/21 | 10.1 |
| | transistor | 0.790 | 0.903 | 0.719 | 10/20 (0.30–0.70) | 4/30 | 10.0 |

Source: [`results/main.csv`](results/main.csv). Recall per defect type is in
[`results/per_defect.csv`](results/per_defect.csv), and the validation score of every
hyperparameter tried is in [`results/tuning.csv`](results/tuning.csv).

**Key findings**

- **No single method wins.** The golden image is best where parts can be
  aligned exactly (metal_nut, transistor). The autoencoder is best on screw,
  where the threads never line up with a reference image.
- **Screw: 0.54 → 0.89.** The classical method compares every screw with
  one reference image, and the threads of a good screw land between the
  reference threads. The autoencoder compares each screw with its own
  reconstruction, so alignment no longer matters.
- **Subtle defects on shiny surfaces are the hardest case.** Metal nut
  scratches and colour defects are missed by both methods, because specular
  highlights on good nuts score just as high.
- **Pixel AUROC flatters every method.** Most pixels are background and large
  defects contain most defect pixels, so pixel AUROC stays high even when small
  defects are missed. AUPRO (area under the per-region overlap curve up to a 30%
  false-positive rate on good pixels, every defect region weighted equally) is 0.07–0.35
  lower everywhere; on
  metal_nut the autoencoder drops from 0.889 pixel AUROC to 0.651 AUPRO, close
  to the classical method's 0.631. Only screw keeps a high value (0.918).
- **Small samples matter.** transistor has 5 test images per defect type, and
  the test sets have 11–30 good images, so differences of a few percentage
  points are within noise. Every rate is reported with a confidence interval.

Example anomaly maps (left: image with the ground-truth defect outlined in
green; middle: anomaly map; right: overlay with the thresholded region in red):

| Classical, screw | Autoencoder, screw |
|---|---|
| ![classical screw](docs/examples/classical_screw.png) | ![autoencoder screw](docs/examples/autoencoder_screw.png) |

More figures are in [`docs/examples/`](docs/examples/).

## Methods

| Method | Idea | Code |
|---|---|---|
| Classical golden image | Align each part (centroid + polar FFT + ECC), compare with the per-pixel median of good parts, normalise by per-pixel spread (z-score). | [`classical.py`](src/anomaly/methods/classical.py) |
| Convolutional autoencoder | Compress each image to a 64-number vector and reconstruct it; trained on good parts only, so defects are reconstructed badly and show up in the reconstruction error. | [`autoencoder.py`](src/anomaly/methods/autoencoder.py) |
| Pretrained features (planned) | Compare patch features from an ImageNet CNN with a memory bank of good-part features (PatchCore). | – |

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
src/anomaly/
  data/                     dataset index, split logic, torch Dataset
  methods/                  base interface, classical, autoencoder
  metrics.py                AUROC, thresholds at a fixed FRR, Wilson intervals
  evaluation.py             shared evaluation and CSV output
  viz.py                    anomaly map figures (OpenCV only)
splits/                     committed split files
results/                    committed result tables and per-image scores
tests/                      unit tests (synthetic data, run in CI)
docs/
  theory.md                 the ideas behind each method and metric
  notes.md                  working log: decisions, findings, bugs, open items
  faq.md                    short answers to common design questions
  examples/                 anomaly map figures
```

## Roadmap

- [x] Problem setup: data download, leak-free split protocol, metrics, tests
- [x] Classical golden-image baseline
- [x] Convolutional autoencoder
- [ ] Pretrained-feature methods (PatchCore), higher input resolution for thin screw defects
- [x] AUPRO metric
- [ ] Robustness to lighting changes
- [ ] ONNX export and benchmark on an edge device
- [ ] Failure gallery and final write-up

## Data and licence

MVTec AD is licensed under CC BY-NC-SA 4.0 (non-commercial use only) and is
not included in this repository. Paper: Bergmann et al., "MVTec AD – A
Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
CVPR 2019.
