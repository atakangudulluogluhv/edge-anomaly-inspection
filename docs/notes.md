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

## Bugs found

- **cv2.warpPolar without WARP_FILL_OUTLIERS** left samples outside the image uninitialised, so the rotation estimate was randomly wrong for off-centre parts.
  - How it showed up: a flaky unit test that failed 151/200 times in a loop.
  - Fix: added the flag. The test now fails 0/200, and a regression test was added (`tests/test_classical.py`).
  - The metal_nut numbers above are from after the fix.
- **`.gitignore` rule `data/`** also hid `src/anomaly/data/`. It was changed to `/data/`.

## Open items

- ~~Run the classical method on screw and transistor.~~ Done; see the sections above.
- M3: convolutional autoencoder.
- Ask before every push (agreed with the user). Commit `ea3b7a2` (M2) is local only and not pushed yet.
