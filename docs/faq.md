# Design FAQ

The reasons behind the main design choices: problem framing, evaluation
protocol, metrics and the classical baseline. Numbers come from
`results/main.csv` and [notes.md](notes.md). The ideas themselves are explained
in more depth in [theory.md](theory.md).

## A. Problem framing

**1. Why one-class learning instead of a classifier on good and defective images?**
Defective samples are rare: a real line produces thousands of good parts and a
handful of defective ones, and defect types are not known in advance. A
classifier only recognises the defects it was trained on, so it misses a new
kind of scratch. A model of "normal" can flag defects it has never seen.

**2. What do "few-shot" and "edge" mean here?**
Few-shot: normal is learned from a few hundred good images per category or
fewer, so a new product line does not need a large data collection (runs with
5–20 images are on the roadmap). Edge: the model runs next to the line on a
device without a GPU, fast enough for the line speed. That is why every method
reports CPU time per image.

## B. Data and evaluation protocol

**3. How is the data split?**
Four parts, fixed seed. 80% of the good training images are *fit* (training)
and 20% are *calib*, used only for thresholds. Half of each defect type in the
official test set is *val*, used only for hyperparameters; the other half is
*test*, and every reported number comes from it. Test is never used for any
decision, otherwise the results would be optimistic.

**4. Why is the threshold set on calib and not on val?**
The threshold comes from the score distribution of good parts. val has only
11–30 good images per category, so a 1% FRR threshold there is just the maximum
score; calib has 43–64. It also matches a factory, where thresholds are
calibrated on good parts because defective ones are not available.

**5. Why is 5% FRR the main operating point and not 1%?**
With about 50 good samples, a 1% quantile is half a sample. 5% is the main
point; 1% is reported with a confidence interval so the uncertainty is visible.

## C. Metrics

**6. Why AUROC and not accuracy?**
AUROC is the probability that a random defective sample scores higher than a
random good one: 0.5 is chance, 1.0 is perfect separation. It does not depend
on a threshold, so it measures the ranking power of the model itself. Accuracy
depends on the threshold and the class ratio: with rare defects, a model that
accepts everything already scores high.

**7. Why report both image and pixel AUROC?**
Image AUROC answers "is this part defective?" with one score per image. Pixel
AUROC answers "where is the defect?" by comparing every pixel of the anomaly
map with the ground-truth mask. A model can flag the right part and point at
the wrong place. Because pixel AUROC is dominated by the large, easy background,
AUPRO is reported as well.

**8. Why Wilson confidence intervals?**
Some rates come from tiny samples: transistor has 5 test images per defect
type, so recall moves in 20% steps. The normal approximation breaks down when n
is small and the rate is near 0 or 1 (for 5/5 it gives an interval of zero
width). Wilson intervals stay meaningful there and make clear that 3/5 vs 4/5
is not a real difference.

## D. Classical golden-image baseline

**9. How does the golden-image method work?**
A per-pixel mean and standard deviation are computed from aligned good images.
A new image is aligned (the rotation comes from a polar transform), lightly
blurred, and each pixel gets a z-score: how many standard deviations it lies
from normal. The z map is the anomaly map; the image score is its maximum.

**10. How is k chosen in "pixel NOK if d > mean + k·std"?**
There is no separate k. The rule is the same as z > k, and since the image
score is max z, k is the threshold that is already calibrated on calib at a
fixed FRR.

**11. Why is transistor not aligned?**
One defect type is "misplaced": the transistor is shifted or missing, and
aligning the image would remove the defect. The parts already sit at a fixed
position. The result supports this: misplaced is caught 5/5.

**12. Why is screw close to chance (AUROC 0.54)?**
Rotation fixes the angle but not the thread phase or the shift along the axis,
so the threads of a good screw fall between those of the golden image and the
thread region always has a high z. Large rotations also bring background corners
and uneven lighting into the frame. Good screws look as unusual as defective
ones. This is a limit of the method, and the clearest reason for methods that
do not need pixel-exact alignment (the autoencoder reaches 0.89).

**13. On metal_nut, scratch (4/11) and color (1/11) are mostly missed. Is that a bug?**
No. The maps do fire at the defect, around z ≈ 7, but specular highlights on
good nuts reach z ≈ 8, so any threshold that passes good parts also passes
these defects. Pixel statistics cannot tell a reflection from a scratch.

**14. The FRR target was 5% but test FRR was 27%. Why?**
Two reasons. Good images in the official test set score slightly higher than
the calib goods from the training set (AUROC 0.60 between the two, where no
shift would be 0.5). And the test set has only 11 good images, so the interval
for 3/11 is about 10–57%. A factory sees the same batch-to-batch shift, which
is why thresholds need periodic recalibration.

**15. Hyperparameters are chosen on defective val images, which a factory would not have. Does that bias the results?**
Only slightly, and the search space is kept small on purpose. The classical
method tries 3 values of blur_sigma, and on metal_nut val AUROC barely moves
across them (0.76–0.77). In practice one would tune on a few collected or
synthetic defects. This is listed as a limitation.

## E. Engineering

**16. Why start with a classical method?**
It gives a reference point, so the gain of each learned method can be measured.
It exercises the evaluation code with a simple model, so metric bugs show up
without model complexity in the way. And for some categories it may be enough:
transistor reaches 0.83 AUROC at 2.9 ms per image.

**17. Which bugs were found along the way?**
A rotation-estimation unit test failed now and then (151 of 200 runs in a
loop). Without `WARP_FILL_OUTLIERS`, `cv2.warpPolar` left samples outside the
image uninitialised, so the angle was randomly wrong for off-centre parts. With
the flag the test passes 200/200, and a regression test was added. The full list
is in [notes.md](notes.md#bugs-found).

## F. Learned methods

**18. Why can an autoencoder do better, and where does it fail?**
A network trained only on good parts reconstructs good parts well and defects
poorly, so the reconstruction error shows where the defect is. Normal is a
learned distribution rather than one mean image, so small shifts and texture
variation are tolerated: screw rises from 0.54 to 0.89 image AUROC. Two known
weaknesses showed up as well. Blurry reconstructions leave error on fine texture
of good parts, and small, low-contrast defects give a small reconstruction
error: metal_nut drops from 0.84 to 0.61, with color caught 0/11. Details are
in [notes.md](notes.md#convolutional-autoencoder-all-categories-resultsmaincsv-method-autoencoder).
