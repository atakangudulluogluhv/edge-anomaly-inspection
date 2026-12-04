# Working notes

Findings and decisions collected while building the project, in the order they
were made. The README summarises these notes and `results/*.csv`. Every number
here was produced by a script; the source file is named next to it.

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
- **screw:** defects are tiny. A scratch_neck example covers 141 pixels of a 256×256 mask, about 0.2%. Downscaling may erase thin defects, so PatchCore is also run at 512 px (see the PatchCore section).

## Classical baseline, metal_nut (results/main.csv, experiment "main")

- **Overall:** image AUROC 0.836, pixel AUROC 0.765, 31 ms/image on CPU. The best blur_sigma is 4, but val AUROC was almost flat across 1/2/4 (0.762–0.772).
- **Per defect type at 5% FRR:** bent 13/13, flip 11/11, scratch 4/11, color 1/11.
- **Why scratch and color are missed:** the map does fire at the right place (z ≈ 7), but specular highlights on good nuts reach z ≈ 8. Any threshold that passes good parts also passes these defects. This is a limit of the method, not a bug.
- **Why flip is caught:** a mirrored nut cannot be matched by any rotation.
- **Test FRR at the 5% target was 27% (3/11):**
  - Good images from the official test split score slightly higher than calib goods from train (AUROC 0.60 between the two; 0.5 would be no shift).
  - With n = 11 the CI is about 10–57%.
  - So it is a small distribution shift plus a tiny sample. This goes in Limitations; a factory sees the same thing from batch to batch.
- **Outlier:** one val good image scores 18.7, far above all other goods (max of the others ≈ 7.7). Not inspected yet (see Open items).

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
  small defects better. The AUPRO section below confirms this.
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
fit rows (24), constant on fit (122) or with MAD = 0 on fit (10) → 434 left;
median imputation; robust z = (x − median) / (1.4826·MAD); clip to ±10.

- **MAD = 0 rule, found the hard way.** m542–m545 report one fixed value
  until ~7 Sep 2008 and then start to vary: a measurement-system change, not a
  fault. Their fit scale was ~0, so normal variation afterwards became
  |z| ≈ 13 in every calib and test unit. The calib threshold rose to absorb
  it (limits: 34), and every method went blind to faults in the other 430
  measurements (injected 8σ spikes: limits AUROC exactly 0.50). Rule: a
  measurement whose healthy variation is unknown on fit is not modelled.
  Chosen from fit statistics only; it was found while diagnosing the
  injection experiment, which used test-period units.
- **Limits = one band per measurement:** L_j = 99.5% quantile of |z_j| on fit
  (floor 1), score = max_j |z_j| / L_j, threshold on calib. Unclipped z:
  clipped, max |z| saturates at 10 (first run caught 0 fails, threshold
  exactly 10).

Real fails, test, 5% target FRR (thresholds from calib):

| method | test AUROC | avg precision (chance 0.045) | caught | false rejects |
|---|---|---|---|---|
| limits (own band per measurement) | 0.46 | 0.042 | 1/28 | 43/599 |
| mahalanobis (Ledoit-Wolf) | 0.57 | 0.060 | 3/28 | 51/599 |
| pca SPE (50% var) | 0.60 | 0.070 | 4/28 | 50/599 |
| isolation forest (max_features 0.5) | 0.59 | 0.069 | 6/28 | 63/599 |
| MLP autoencoder (latent 4) | 0.63 | 0.073 | 3/28 | 52/599 |

- **The fails are barely visible in these measurements.** The label is
  downstream yield, not "the measurement was abnormal"; many fails come from
  causes not measured here. With 28 test fails the recall intervals are about
  ±0.12, so no method is clearly better than another. Known for SECOM.
- **Drift:** test false-reject rates are 7–10% against a 5% target; before the
  MAD fix the limits method rejected 22% of passes in the week of 6 Oct.
  Healthy behaviour moves, so a threshold set once goes stale.
- **Isolation forest limitation (unit test):** a value far outside the
  training range is not more isolated than the most extreme training unit
  (splits are drawn within the range), and axis-parallel splits barely see a
  correlation break.

### Injected faults (results/tabular/injection.csv, scripts/inject_faults.py)

Every healthy test unit gets a faulty copy with one known change (in robust
sigma units): **spike** +-8σ on one measurement; **shift** +-3σ; **corr_break**
for a pair with |r| ≥ 0.9 on fit, z_j := −sign(r)·z_k on units with
1.5 ≤ |z_k| ≤ 3 (both values in range, relation reversed). Same models,
hyperparameters (from val) and 5%-FRR calib thresholds as above. "Stations" of
20 and 50 measurements are built from random correlated pairs (5 seeds);
methods are refitted per subset. top1 = share of detected units whose largest
contribution is the changed measurement or its partner.

Detected at 5% target FRR (top-1 attribution in brackets), mean of 5 seeds:

| n | fault | limits | mahalanobis | autoencoder | pca | iforest |
|---|---|---|---|---|---|---|
| 20 | spike 8σ | 0.93 (0.98) | **0.99** (1.00) | 0.95 (0.95) | 0.87 (0.97) | 0.18 |
| 20 | shift 3σ | 0.38 (0.84) | **0.82** (0.88) | 0.28 (0.64) | 0.22 (0.52) | 0.15 |
| 20 | corr_break | 0.08 (0.13) | **0.90** (0.98) | 0.27 (0.67) | 0.16 (0.43) | 0.11 |
| 50 | spike 8σ | 0.81 | **1.00** | 0.58 | 0.67 | 0.15 |
| 50 | corr_break | 0.05 | **0.82** | 0.08 | 0.08 | 0.10 |
| 434 | spike 8σ | 0.12 | 0.23 | 0.11 | 0.11 | 0.11 |
| 434 | corr_break | 0.07 | 0.10 | 0.09 | 0.09 | 0.11 |

Clean test units are rejected at 5–11% (the drift above), so "detected" must
be read against that; for limits on corr_break, detected = clean rate, i.e.
completely blind.

- **Limits cannot see a broken relationship.** By construction: both values
  stay in their bands. This is the thesis claim, now with a number.
- **Mahalanobis wins everywhere** and its contributions name the right
  measurement 81–100% of the time (20 and 50 measurements). It also beats limits on a plain 3σ
  shift: in a station of correlated measurements a one-sensor shift also
  breaks the correlation with its partner.
- **PCA and the AE are weaker here** partly because their hyperparameters
  (50% variance, latent 4) were tuned on real fails in 434 dimensions, not
  per station. Not tuned again on purpose: tuning on injected faults would
  tune for the injection design.
- **Isolation forest is the weakest** on every fault: random axis-parallel
  splits over many measurements rarely pick the faulty one.
- **Dimension kills sensitivity.** At 434 measurements an 8σ single-sensor
  spike is caught 11–23% of the time. Summed scores dilute it; max scores
  need a high threshold because some of 434 healthy values are always far
  out (multiple testing). Implication for a real line: model per station or
  per group of related measurements, not one model over everything.
- Fair caveat: corr_break uses pairs with |r| ≥ 0.9 (often near-duplicate
  sensors), the structure Mahalanobis is built for.

### Slow drift (results/tabular/drift.csv, scripts/drift_experiment.py)

One measurement of a 20-measurement station drifts linearly to ±3σ over 200
units (onset at unit 100 of 400). 5 stations, 300 streams each. All monitors
get the same nominal budget: 10% chance of any false alarm per 400-unit stream,
threshold from resampled reference units. Parameters fixed in advance.

Shuffled background (no natural drift, idealised; mean of 5 stations):

| monitor | detected | clean streams with a false alarm | drift size at alarm (median) |
|---|---|---|---|
| limits, per unit | 0.26 (excess over clean: 0.00) | 0.30 | 2.8σ |
| mahalanobis, per unit | 0.46 | 0.13 | 2.9σ |
| EWMA λ=0.2 | 0.98 | 0.23 | 2.1σ |
| EWMA λ=0.05 | 1.00 | 0.20 | 1.1σ |
| MEWMA λ=0.2 | 0.99 | 0.18 | 1.2σ |
| MEWMA λ=0.05 | 1.00 | 0.19 | 0.65σ |

Real production order, reference = calib. One clean stream per station, so
false alarms are counted out of 5 stations:

| monitor | stations that alarm without any injected drift |
|---|---|
| limits, per unit | 2/5 |
| mahalanobis, per unit | 1/5 |
| EWMA λ=0.2 | 4/5 |
| MEWMA λ=0.2 | 1/5 |
| EWMA λ=0.05, MEWMA λ=0.05 | 5/5 |

- **Memory finds slow drift, single-unit scores do not.** Per-unit limits add
  nothing over their clean alarm rate.
- **Using correlations helps again:** MEWMA alarms at about 60% of the drift
  size EWMA needs at the same λ.
- **The most sensitive monitors are unusable as they are on the real order.**
  They alarm on every station without an injected fault. The process is not
  stationary (and serial correlation is not in the resampled thresholds), so
  "1.00 detected" there means nothing (excess 0.00). MEWMA λ=0.2 is the best
  compromise here: 1/5 false, and it detects 88–100% on the other 4 stations.
- Caveats: the actual shuffled false-alarm rates are 0.13–0.30 against the
  nominal 0.10 (few distinct reference rows, so tails are badly estimated);
  budgets are equal nominally, not exactly. λ=0.2 looks best after seeing the
  test period, so it is an observation, not a validated choice. A drift may also be
  legitimate (recalibration, new batch): an alarm needs a human decision.

### Why the false-reject rate misses 5% (scripts/drift_cause.py)

20 stations, healthy units only, 599 test units. Time order against 200 random redraws
of the same sizes (results/tabular/drift_cause.csv):

| method | ordered FRR, median (range) | stations above the 95th percentile of shuffled thresholds |
|---|---|---|
| limits | 4.5% (1.7-25.0%) | 6/20 |
| mahalanobis | 5.8% (1.5-21.7%) | 5/20 |

- **Most stations are near target; some are far off.** The demo station (seed 0,
  first, not picked by result) is one of the bad ones: 18% and 22% over all test units.
- **Demo station: sample size does not explain it.** On the first 200 test units
  (16% and 14%) the 95% range of shuffled draws is about 2-10%; p <= 0.01.
- So something changed with time on that station. It is not shown which measurement,
  whether the threshold or the model is stale, or why.
- Caveats: shuffled rates are 5% by construction; serial correlation is also
  destroyed; stations share units, so 6/20 and 5/20 are not independent counts;
  p-values are not corrected for 20 stations.

### Edge demo on an ESP32 (edge/m5stick/, scripts/export_m5.py, scripts/check_m5.py)

The seed-0 station (20 measurements) is trained on the PC and scored on an
ESP32-PICO-V3-02 (M5StickC Plus2, 240 MHz, float32). The stream is 400 healthy test
units in original units, with injected spikes, broken relations and a drift
from unit 200. It is a replay of recorded data, not a live sensor.

- **Same result as Python:** 400/400 decisions (all three monitors) and top
  measurements identical, largest relative score difference 1.2e-6.
- **Cost:** median 164 us, p99 200 us per unit (scoring only; 89 and 137 us in earlier builds, cause unknown); firmware 532 KB
  flash, 27 KB static RAM.
- **Alarms without an injected fault (191 units):** limits 30, Mahalanobis 25,
  MEWMA 5, against a 5% target for the first two. Time order matters on this station; the cause is not known (see the section above).
- Broken relation: limits 1/4, Mahalanobis 4/4 (illustration only; the numbers
  are in the injection section).
- MEWMA also reacts to single spikes and stays high for one more unit, so its
  alarm does not by itself mean drift.
- UCI Hydraulic Systems was checked first and rejected: 21 of 2205 cycles are
  healthy in all four components (10 of them stable).

## PatchCore (results/main.csv, method "patchcore")

Own implementation, layers 2+3, greedy coreset; grid on val: backbone
{resnet18, wide_resnet50_2} x memory_size {2000, 10000}.

| category | size | image AUROC | AUPRO | caught @5% FRR | false rejects | CPU ms/img |
|---|---|---|---|---|---|---|
| metal_nut | 256 | 0.998 | 0.953 | 45/46 | 0/11 | 55 |
| screw | 256 | 0.972 | 0.932 | 47/59 | 0/21 | 20 |
| transistor | 256 | 1.000 | 0.942 | 20/20 | 5/30 | 91 |
| metal_nut | 512 | 0.998 | 0.951 | 45/46 | 1/11 | 77 |
| screw | 512 | 0.976 | 0.969 | 54/59 | 0/21 | 419 |
| transistor | 512 | 0.965 | 0.791 | 19/20 | 3/30 | 746 |

- Best image AUROC and recall in every category. 512 px helps only screw
  (thread_side 5/11 to 8/11), partly with a larger backbone chosen on val.
- The transistor threshold from calib is too low for the test goods (5/30).
- Timings were taken while other jobs ran (see Open items). Why 512 px is worse on
  transistor has not been investigated.

## Bugs found

- **cv2.warpPolar without WARP_FILL_OUTLIERS** left samples outside the image uninitialised, so the rotation estimate was randomly wrong for off-centre parts.
  - How it showed up: a flaky unit test that failed 151/200 times in a loop.
  - Fix: added the flag. The test now fails 0/200, and a regression test was added (`tests/test_classical.py`).
  - The metal_nut numbers above are from after the fix.
- **`.gitignore` rule `data/`** also hid `src/anomaly/data/`. It was changed to `/data/`.

## Open items

- Check the SSIM hypothesis by looking at SSIM maps of good images.
- Re-measure PatchCore CPU timings on an idle machine.
- Find out why 512 px is worse than 256 px on transistor.
- Inspect the metal_nut val good image that scores 18.7 (classical baseline).
- Few-shot runs, lighting robustness, ONNX export and an edge benchmark of the
  image models (see the README roadmap).
