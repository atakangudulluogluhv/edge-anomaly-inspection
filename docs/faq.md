# Design FAQ

Short answers to the questions a reviewer is most likely to ask about the
design choices in this project (problem framing, evaluation protocol, metrics
and the classical baseline). Numbers come from `results/main.csv` and
[notes.md](notes.md). Questions marked ⚠️ are the ones that most often draw
push-back.

## A. Problem framing

**1. Describe the project in one minute.**
I do anomaly detection for industrial visual inspection. The model only sees
good parts and flags anything that deviates from normal as a defect. I work on
three MVTec AD categories: metal_nut, screw and transistor. I first built a
classical golden-image baseline and then compare learned methods against it.
Besides accuracy, I measure the detection rate at a fixed false reject rate and
the inference time on a CPU, because the target is a cheap device on the line.

**2. Why not train a classifier on good and defective images?**
Defective samples are rare: a real line gives you thousands of good parts and a
handful of defective ones. And defect types are not known in advance. A
classifier only recognises the defects it has seen, so it misses tomorrow's new
scratch. Modelling normal can catch defects that were never seen.

**3. What do "few-shot" and "edge" mean here?**
Few-shot means learning normal from a few hundred good images per category, so
a new product line does not need a large data collection. Edge means the model
runs next to the line on a device without a GPU, fast enough for the line
speed. That is why every method reports CPU ms/image.

## B. Data and evaluation protocol

**4. How did you split the data, and why?**
Four parts, fixed seed. 80% of good train images are fit (training). 20% are
calib, used only for thresholds. Half of each defect type in the test set is
val, used only for hyperparameters. The other half is test, and every reported
number comes from it. The rule is that test is never used for any decision,
otherwise the results are optimistic.

**5. ⚠️ Why choose the threshold on calib and not on val?**
The threshold comes from the score distribution of good parts. val has only
11–30 good images per category, so a 1% FRR threshold there is just the maximum
score. calib has 43–64 good images, which is more reliable. It also matches the
factory: thresholds are calibrated on good parts, because defective ones are
not available.

**6. Why is 5% FRR the main operating point and not 1%?**
With about 50 good samples, a 1% quantile is half a sample, which is not
meaningful. 5% is the main point; 1% is reported with a confidence interval so
the uncertainty is visible.

## C. Metrics

**7. What is AUROC, and why not accuracy?**
AUROC is the probability that a random defective sample scores higher than a
random good one. 0.5 is a coin flip, 1.0 is perfect separation. It does not
depend on a threshold, so it shows the ranking power of the model itself.
Accuracy depends on the threshold and on the class ratio: with rare defects, a
model that says OK to everything gets high accuracy.

**8. Image AUROC vs pixel AUROC?**
Image AUROC answers "is this part defective?", with one score per image. Pixel
AUROC answers "where is the defect?", by comparing every pixel of the anomaly
map with the ground-truth mask. A model can flag the right part and point at
the wrong place, so both are reported.

**9. ⚠️ Why Wilson confidence intervals?**
Some rates come from tiny samples: transistor has 5 test images per defect
type, so recall moves in 20% steps. The normal approximation breaks when n is
small and the rate is near 0 or 1; for 5/5 it gives an interval of zero width.
Wilson gives an honest interval. It is the statistical way of saying "do not
read anything into 3/5 vs 4/5".

## D. Classical method (M2)

**10. Explain the golden-image method.**
From aligned good images I compute a per-pixel mean and standard deviation. A
new image is aligned first (the rotation angle comes from a polar transform),
lightly blurred, and then each pixel gets a z-score: how many standard
deviations it is from normal. The z map is the anomaly map, and the image score
is the maximum z.

**11. How did you choose k in "pixel NOK if d > mean + k·std"?**
There is no separate k. That rule is the same as z > k, and since the image
score is max z, k is the threshold I already calibrate on calib at a fixed FRR.

**12. ⚠️ Why no alignment for transistor?**
One defect type is "misplaced": the transistor is shifted or missing. Aligning
the image would remove the defect. The parts already sit at a fixed position,
so alignment is not needed. The result supports this: misplaced is 5/5.

**13. Screw got AUROC 0.54, close to chance. Why?**
Rotation fixes the angle, but not the thread phase or the shift along the
screw's axis. The threads of a good screw land between the threads of the
golden image, so the thread region always has a high z. Large rotations also
bring background corners and uneven lighting into the frame. Good screws end up
looking as unusual as defective ones. It is a limit of the method, not a bug,
and it is the clearest reason to use a method that does not need pixel-exact
alignment.

**14. ⚠️ On metal_nut, scratch (4/11) and color (1/11) are missed. Could it be a bug?**
I checked. The maps fire at the defect, around z ≈ 7, but specular highlights
on good nuts reach z ≈ 8. Any threshold that passes good parts also passes these
defects. Pixel statistics cannot tell a reflection from a real scratch.

**15. ⚠️ The FRR target was 5% but test FRR was 27%. Isn't that a failure?**
Two reasons. Good images in the official test set score slightly higher than
the calib goods from train: the AUROC between the two is 0.60, where no shift
would be 0.5. And the test set has only 11 good images, so the confidence
interval for 3/11 is about 10–57%. I report it in Limitations. A factory sees
the same batch-to-batch shift, which is why thresholds need periodic
recalibration.

## E. Engineering

**16. Tell me about an interesting bug.**
A unit test for rotation estimation failed now and then. Run 200 times in a
loop, it failed 151 times. Without `WARP_FILL_OUTLIERS`, `cv2.warpPolar` left
samples outside the image uninitialised, so the angle was randomly wrong for
off-centre parts. With the flag the test failed 0/200, and I added a regression
test. Lesson: a flaky test is usually a real bug.

**17. Why start with a classical method when deep learning exists?**
It gives a reference point, so I can say how much the deep model actually adds.
It tests the evaluation code with a simple method, so metric bugs show up
without model complexity in the way. And for some categories it may be enough:
transistor gets 0.83 AUROC at 2.9 ms per image, a real option for an edge device.

## F. Next steps

**18. Why could an autoencoder do better, and what are its weaknesses?**
Same idea: a network trained only on good parts reconstructs good parts well
and cannot reconstruct defects, so the error shows where the defect is. The
advantage is that normal is a learned distribution, not a single mean image, so
it can handle small shifts and texture variation. Two known weaknesses: if the
network generalises too well it also reconstructs defects and misses them, and
blurry reconstructions give high error on the edges of good parts. M3 measures
both.

**19. ⚠️ You chose hyperparameters on defective val images. A factory would not have them. Isn't that cheating?**
Fair point. I keep the search space small on purpose: the classical method
tries only 3 values of blur_sigma. On metal_nut, val AUROC barely moved across
them (0.76–0.77), so the result is not sensitive to the choice. In practice you
would tune on a few collected defects or on synthetic ones. This goes in
Limitations.
