# Working notes

Findings and decisions collected while building the project. The README is
written from these notes and from `results/*.csv` at the end. Every number here
was produced by a script; the source file is named next to it.

## Decisions

- **Split protocol** (`splits/*.json`, seed 0):
  - fit = 80% of train/good, used for training.
  - calib = 20% of train/good, used only for thresholds.
  - val = 50% of each defect type in the official test set, used only for hyperparameters.
  - test = the other 50%, used for every reported number.
- **Thresholds come from calib, not val.** The val halves have only 11–30 good images, so a 1% FRR threshold there is just the max score. calib has 43–64 images. That is still small for 1%, so 5% is the main operating point and 1% is reported with Wilson confidence intervals.
- **Classical alignment per category:** metal_nut and screw use rigid alignment. transistor uses none, because the "misplaced" defect is a change in the transistor's position, and aligning it would remove the defect.
- **Classical score:** image NOK if max z > threshold, where z = (d − mean) / std. "Pixel NOK if d > mean + k·std" is the same rule, so k is the threshold calibrated at a fixed FRR. There is no separate k to tune.
- **Environment:**
  - venv at `C:\venvs\edge-anomaly`, data at `C:\data\mvtec_ad`, both outside OneDrive.
  - torch 2.7.1+cu128 on an RTX 5060.

## Dataset facts

- **Counts:** metal_nut 220/115, screw 320/160, transistor 213/100 (train/test). They match the official numbers (`scripts/download.py`).
- **transistor:** only 5 test images per defect type, so per-defect recall moves in 20% steps. Always report it with a CI.
- **screw:** defects are tiny. A scratch_neck example covers 141 pixels of a 256×256 mask, about 0.2%. Downscaling may erase thin defects, so try a higher resolution in M4.

## Classical baseline, metal_nut (results/main.csv, experiment "main")

- **Overall:** image AUROC 0.836, pixel AUROC 0.765, 31 ms/image on CPU. The best blur_sigma is 4, but val AUROC was almost flat across 1/2/4 (0.762–0.772).
- **Per defect type at 5% FRR:** bent 13/13, flip 11/11, scratch 4/11, color 1/11.
- **Why scratch and color are missed:** the map does fire at the right place (z ≈ 7), but specular highlights on good nuts reach z ≈ 8. Any threshold that passes good parts also passes these defects. This is a limit of the method, not a bug.
- **Why flip is caught:** a mirrored nut cannot be matched by any rotation.
- **Test FRR at the 5% target was 27% (3/11):**
  - Good images from the official test split score slightly higher than calib goods from train (AUROC 0.60 between the two; 0.5 would be no shift).
  - With n = 11 the CI is about 10–57%.
  - So it is a small distribution shift plus a tiny sample. This goes in Limitations; a factory sees the same thing from batch to batch.
- **Outlier:** one val good image scores 18.7, far above all other goods (max of the others ≈ 7.7). Check it in the failure gallery (M7).

## Classical baseline, screw (results/main.csv, experiment "main")

- **Overall:** image AUROC 0.542 (close to chance), pixel AUROC 0.721, 94 ms/image on CPU. Best blur_sigma 2. Val AUROC was below 0.5 for every sigma (0.45 / 0.47 / 0.29).
- **Per defect type at 5% FRR:** scratch_head 9/12, thread_top 6/11, scratch_neck 3/13, manipulated_front 2/12, thread_side 0/11. Test FRR 19% (4/21).
- **Why it fails** (seen in `docs/examples/classical_screw.png`):
  - Rotation alignment fixes the angle but not the thread phase or the position along the screw's axis. The threads of a good screw land between the threads of the golden image, so the thread region always has high z.
  - Large rotations bring background corners and uneven lighting into the frame, and these also score high.
  - Together these make good screws score as high as defective ones. Thin defects (thread_side, scratch_neck) are smaller than this noise.
- This was the expected result: screw needs a method that does not depend on pixel-exact alignment.

## Classical baseline, transistor (results/main.csv, experiment "main")

- **Overall:** image AUROC 0.827, pixel AUROC 0.743, 2.9 ms/image (no alignment, so it is fast). Best blur_sigma 1.
- **Per defect type at 5% FRR:** misplaced 5/5, bent_lead 3/5, damaged_case 3/5, cut_lead 0/5. Test FRR 0/30. n = 5 per type, so these are 20% steps.
- **misplaced 5/5** supports the choice of no alignment: a missing or shifted transistor is a large change at a fixed position.
- **Thresholds are high (≈26–27)** because the parts sit at a nearly fixed position, so the per-pixel std is very small and any change gives a large z.

## Convolutional autoencoder, all categories (results/main.csv, method "autoencoder")

Setup: five stride-2 convs to 8×8, dense bottleneck, mirrored decoder, 300
epochs, Adam 1e-3 with cosine decay, map blurred with sigma 4, image score = max
of map. Grid on val: loss {mse, ssim} × latent_dim {64, 256}. Trained on GPU
(75–185 s per config), scored on CPU.

| category | AE image AUROC | classical | AE pixel AUROC | classical | recall @5% FRR | test FRR | CPU ms/img |
|---|---|---|---|---|---|---|---|
| metal_nut | 0.607 | 0.836 | 0.889 | 0.765 | 20/46 | 2/11 | 10.3 |
| screw | **0.894** | 0.542 | 0.983 | 0.721 | 30/59 | 0/21 | 10.1 |
| transistor | 0.790 | 0.827 | 0.903 | 0.743 | 10/20 | 4/30 | 10.0 |

- **MSE with latent_dim 64 won on val in every category.** SSIM was clearly
  worse: on screw val AUROC was 0.52/0.55 for SSIM vs 0.78/0.78 for MSE
  (`results/tuning.csv`).
- **Why SSIM loses here:** the SSIM training loss stalls at about 0.18 (mean
  SSIM ≈ 0.82), while the MSE loss keeps falling. The bottleneck cannot
  reproduce fine texture (metal_nut surface, screw threads), and SSIM measures
  exactly that structure, so 1 − SSIM is high on every textured area of good
  parts too. MSE barely notices low-amplitude texture. This is a hypothesis
  from the loss curves; I have not checked the SSIM maps directly.
- **screw: 0.54 → 0.89.** The AE compares each screw with its own
  reconstruction, not with one golden image, so thread phase and position
  along the axis no longer matter. This is the result the classical baseline
  predicted. The thread region still has some error on good screws (the
  reconstruction is blurry there, see `docs/examples/autoencoder_screw.png`),
  which is why thread_side is only 2/11.
- **metal_nut: 0.84 → 0.61.** Per defect at 5% FRR: flip 11/11, bent 7/13,
  scratch 2/11, color 0/11. Color and scratch barely show in the map: a slight
  colour shift or a thin scratch is a small MSE, and the reconstruction is
  blurry anyway. The highest-scoring good nuts light up on bright rims
  (specular highlights again). The classical method was better here because
  aligned metal nuts match the golden image well.
- **transistor: 0.83 → 0.79**, misplaced still 5/5; leads (bent 2/5, cut 1/5)
  are thin and lost in the blur. n = 5 per type, so this is within noise.
- **Pixel AUROC is higher everywhere (0.89–0.98) even where image AUROC is
  worse.** Careful: pixel AUROC is dominated by the large, easy background,
  which the AE reconstructs almost perfectly. It does not mean the AE finds
  small defects better. An AUPRO metric would show this (open item).
- **Val/test disagreement:** metal_nut val 0.69 vs test 0.61, screw val 0.78
  vs test 0.89. The halves have 11–30 goods, so ±0.1 is expected noise.
- **Speed:** 10 ms/image on CPU, faster than classical with alignment
  (31 / 94 ms) because there is no per-image registration.

## AUPRO (results/main.csv, column "aupro")

Per-region overlap integrated up to 30% pixel FPR, normalised to [0, 1];
every connected defect region (8-connected) counts equally. Computed exactly
from sorted pixel scores (`metrics.aupro`). Existing rows were back-filled from
the saved float16 test maps (`scripts/add_aupro.py`); the saved maps reproduce
the stored pixel AUROC to 3 decimals.

| category | classical pixel AUROC | classical AUPRO | AE pixel AUROC | AE AUPRO |
|---|---|---|---|---|
| metal_nut | 0.765 | 0.631 | 0.889 | 0.651 |
| screw | 0.721 | 0.371 | 0.983 | 0.918 |
| transistor | 0.743 | 0.450 | 0.903 | 0.719 |

- AUPRO is 0.07–0.35 below pixel AUROC everywhere, as expected.
- **metal_nut confirms the suspicion:** the AE's 0.889 pixel AUROC came from
  the background and the large flip/bent regions. Region-weighted it is 0.651,
  barely above classical (0.631). Thin scratches and colour defects are missed.
- **screw holds up (0.918):** the AE really localises screw defects, not only
  the background.
- Random-map AUPRO is 0.15 (PRO = FPR), so classical screw at 0.371 is only
  modestly better than chance at localisation.

## Tabular track: SECOM end-of-line measurements (results/tabular/)

Why: the same one-class question on measurement vectors instead of images
(the setting of an end-of-line verification test). Data: UCI SECOM, 1567
units, 590 anonymised measurements, pass/fail from in-house line testing,
timestamps July to October 2008. Kept outside the repo (`C:/data/secom`).

**Split is ordered in time** (`tabular/data.py`): first 60% of rows =
development, last 40% = test (20 Sep to 17 Oct, strictly later). Development
passes: fit (oldest 60%), val goods (next 20%), calib (newest 20%);
development fails all go to val. fit 518 / val 249 (76 fails) / calib 173 /
test 627 (28 fails). A random split would hide drift.

**Preprocessing, fitted on fit only:** drop measurements missing in >50% of
fit rows (24) or constant on fit (122) → 444 left; median imputation; robust z
= (x − median) / (1.4826·MAD); clip to ±10. Some near-constant sensors spike
to |z| ≈ 1e5, which would dominate every distance. The limits method uses the
unclipped z: clipped, max |z| saturates at 10 for almost every unit (first run
caught 0 fails with threshold exactly 10).

Test results at 5% target FRR (thresholds from calib):

| method | test AUROC | avg precision (chance 0.045) | caught | false rejects |
|---|---|---|---|---|
| limits (max \|z\|) | 0.45 | 0.041 | 4/28 | 70/599 |
| mahalanobis (Ledoit-Wolf) | 0.52 | 0.050 | 3/28 | 74/599 |
| pca SPE (50% var) | 0.54 | 0.059 | 3/28 | 45/599 |
| isolation forest (max_features 0.1) | 0.61 | 0.073 | 4/28 | 36/599 |
| MLP autoencoder (latent 4) | 0.63 | 0.069 | 4/28 | 62/599 |

- **The fails are barely visible in these measurements.** The label is
  downstream yield, not "the measurement was abnormal"; many fails come from
  causes not measured here. With 28 test fails the recall intervals are about
  ±0.12, so no method is clearly better than another. Known for SECOM.
- **Drift is clearly visible.** Calib (8–20 Sep) passes are rejected at ~5% by
  construction, but in the week of 6 Oct the limits and Mahalanobis methods
  reject 22–23% of passes; PCA 10%, AE 11%, iforest 7%. Healthy behaviour
  moved, so a threshold set once goes stale. Recalibration / drift monitoring
  is needed, independent of the detector.
- **Isolation forest limitation (unit test):** a value far outside the
  training range is not more isolated than the most extreme training unit
  (splits are drawn within the range), and axis-parallel splits barely see a
  correlation break.
- Since real fails carry little signal here, the next step is a controlled
  experiment: inject known faults (spike, slow drift, correlation break) into
  test passes, so detection and "which measurement" can be scored exactly.

## Bugs found

- **cv2.warpPolar without WARP_FILL_OUTLIERS** left samples outside the image uninitialised, so the rotation estimate was randomly wrong for off-centre parts.
  - How it showed up: a flaky unit test that failed 151/200 times in a loop.
  - Fix: added the flag. The test now fails 0/200, and a regression test was added (`tests/test_classical.py`).
  - The metal_nut numbers above are from after the fix.
- **`.gitignore` rule `data/`** also hid `src/anomaly/data/`. It was changed to `/data/`.

## Open items

- ~~Run the classical method on screw and transistor.~~ Done; see the sections above.
- ~~M3: convolutional autoencoder.~~ Done; see the section above.
- Check the SSIM hypothesis by looking at SSIM maps of good images.
- ~~Add AUPRO, since pixel AUROC is dominated by background.~~ Done; see the AUPRO section above.
- M4: pretrained-feature methods.
