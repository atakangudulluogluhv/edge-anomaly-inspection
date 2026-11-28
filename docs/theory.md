# Theory

This file explains the ideas behind each milestone: why the evaluation is set up
the way it is, and why each method works or fails. Numbers quoted here come
from `results/*.csv`; [notes.md](notes.md) has the full list of findings.

- [M1 — Problem setup and evaluation](#m1--problem-setup-and-evaluation)
- [M2 — Classical golden-image baseline](#m2--classical-golden-image-baseline)
- [M3 — Convolutional autoencoder](#m3--convolutional-autoencoder)

---

## M1 — Problem setup and evaluation

M1 contains no model. It builds the rules that every later method is measured
by, so that the comparison between methods is fair.

### One-class learning

On a production line defects are rare and new defect types keep appearing, so
there is not enough labelled defect data to train a classifier. We therefore
train only on **good** images: the method learns what "normal" looks like and
gives every new image an **anomaly score** `s(x)`. A higher score means "further
from normal". The decision rule is

```
NOK  if  s(x) > t,   otherwise OK
```

This splits the problem into two separate questions:

1. **Ranking:** how well does `s` separate defects from good parts? Measured by AUROC.
2. **Thresholding:** where do we put `t` on the real line? Measured at an operating point.

Most papers report only the first. A factory runs on the second.

### Splits and data leakage

MVTec AD has only `train` (good images only) and `test` (good + defects). If
you choose a threshold or a hyperparameter by looking at `test`, the reported
number is optimistic, because the test set took part in the choice. To avoid
this we use four fixed splits (seed 0, `splits/*.json`):

| split | source | used for | why it is separate |
|---|---|---|---|
| fit | 80% of train/good | training | – |
| calib | 20% of train/good | thresholds | good images the model never saw, so their scores are honest |
| val | 50% of test, per defect type | hyperparameters | AUROC needs defects, and defects exist only in test |
| test | the other 50% of test | every reported number | never used for any choice |

`evaluation.check_no_leak` fails if an image appears in two splits.

**Why thresholds come from calib and not from val:** a val half has only 11–30
good images, calib has 43–64. More good images give a more stable estimate of
the good-score distribution, and that is all a threshold needs.

### Metrics

**Image AUROC.** The probability that a random defect image scores higher than
a random good image. It does not depend on a threshold. 0.5 is a coin flip, 1.0
is perfect separation.

**Pixel AUROC.** The same idea per pixel: the anomaly map is compared with the
ground-truth mask, so it asks "does the map light up in the right place?".
Weak point: defect pixels are a tiny fraction of all pixels (on screw about
0.2% of a mask), so the many easy background pixels dominate it. A region-based
metric such as PRO / AUPRO is a good later addition.

**Threshold at a fixed false-reject rate (FRR).** FRR is the fraction of good
parts that get rejected. A line accepts a certain FRR (scrapping good parts
costs money), so we fix it and measure what we get:

- `threshold_at_frr`: with `n` calib scores and target FRR `f`, allow at most
  `k = floor(f·n)` good scores above `t`, i.e. `t = sorted_scores[n-1-k]`.
  Ties count as OK, so the realised calib FRR is never above the target.
- On test we report **recall** (fraction of defects caught; `1 − recall` is
  the escape rate) and the **realised FRR**.

This is the Neyman–Pearson view: fix one error type, minimise the other.

**Why 5% is the main operating point and not 1%.** With `n = 50` calib images,
`floor(0.01·50) = 0`, so the 1% threshold is simply the highest calib score. It
depends on a single image. 5% (`k = 2` for `n = 50`) is more stable, so 1% is
reported but with a confidence interval.

**Wilson confidence interval.** Counts are small: transistor has 5 test images
per defect type, so recall moves in steps of 20%. For `k` successes out of `n`:

```
p = k/n
centre = (p + z²/2n) / (1 + z²/n)
half   = z · sqrt( p(1−p)/n + z²/4n² ) / (1 + z²/n)        z = 1.96 for 95%
```

Example: 4/5 = 80% recall has a 95% interval of about 38–96%. The usual normal
approximation `p ± z·sqrt(p(1−p)/n)` breaks down for small `n` or `p` near 0
or 1 (for 5/5 it gives an interval of width zero). Wilson does not.

---

## M2 — Classical golden-image baseline

The idea: build an "ideal" image of a good part, compare every new part with
it, and flag large differences. Many factory vision systems still work this
way. In this project it is the reference line: a deep model has to beat it to
justify its cost. Code: `src/anomaly/methods/classical.py`.

### Step 1 — Alignment (registration)

A pixel-by-pixel comparison only works if all parts are in the same pose.
Metal nuts and screws lie at random angles, so they are aligned first.

1. **Translation.** Segment the object with Otsu's threshold (the background
   side is decided from the image border, so dark-on-light and light-on-dark
   both work). Move its centroid, from image moments, to the image centre.
2. **Coarse rotation: polar transform + FFT.**
   - Resample the image in polar coordinates (angle, radius) around the centre.
   - Key fact: a **rotation** in the image is a **circular shift** along the
     angle axis of the polar image.
   - The best shift is the peak of the circular cross-correlation with the
     reference, computed for all 720 angles (0.5° steps) at once with the FFT:
     `corr = IFFT( FFT(ref) · conj(FFT(img)) )`, summed over radius.
     That is O(N log N) instead of trying every angle one by one.
3. **Fine alignment: ECC.** OpenCV's ECC algorithm refines a rigid transform
   (rotation + translation), starting from the coarse result. It maximises a
   normalised correlation between the two images, so it tolerates global
   brightness changes.
4. **One interpolation.** The coarse matrix `M` and ECC's `W` are composed
   (`W⁻¹·M`) and the image is warped once. Warping twice would blur it twice.
   Pixels rotated in from outside the image copy the nearby background
   (`BORDER_REPLICATE`); black corners would look like defects.

**Transistor is not aligned.** One of its defect types is "misplaced", i.e. the
transistor is in the wrong position. Aligning it would remove exactly that
defect. Domain knowledge decides the method here, not the data.

### Step 2 — Golden image = pixel-wise median

The golden image `g` is the per-pixel **median** of the aligned good images.
The median is robust: one dirty or badly aligned image cannot move it (its
breakdown point is 50%; the mean's is 0%). Fitting runs two passes: first align
to one image, then re-align everything to the median, which is a cleaner
reference than any single image.

### Step 3 — Per-pixel statistics and the z-score

For each good image, the colour distance to the golden image is

```
d(p) = || x(p) − g(p) ||₂        (RGB, values in 0–1)
```

blurred with a Gaussian of width `blur_sigma`.

- **Colour, not grey**, because some defects are colour changes (metal_nut "color").
- **The blur** removes single-pixel sensor noise and small alignment errors.
  The price is that very thin defects fade too. `blur_sigma` ∈ {1, 2, 4} is
  chosen on val. For metal_nut, 4 won, but val AUROC was almost flat (0.762–0.772).

Over the good images we store, per pixel, the mean `μ(p)` and the standard
deviation `σ(p)` of `d`. For a new image:

```
z(p) = ( d(p) − μ(p) ) / σ(p)          image score = max_p z(p)
```

- **Why normalise by σ:** edges and shiny areas vary a lot even on good parts.
  There `σ` is large, so the same difference gives a smaller `z`. Each pixel
  is judged against its own normal variation.
- **`std_floor = 0.02`:** on flat background `σ ≈ 0`, and dividing by almost
  zero would turn sensor noise into a huge anomaly.
- **There is no separate `k` to tune.** "Pixel NOK if `d > μ + k·σ`" and
  "image NOK if `max z > k`" are the same rule. So `k` is exactly the image
  threshold, and it is set on calib at a fixed FRR like for every other method.
- **The map goes back to the original frame.** The comparison happens in the
  aligned frame, but the ground-truth mask lives in the original one. The `z`
  map is warped back with the inverse transform, otherwise pixel AUROC would
  compare misaligned maps.

`μ` and `σ` are computed on the same images the golden image came from, so
`σ` is slightly optimistic. This does not leak into the results, because the
threshold is set on the separate calib images.

### What the results say (metal_nut, test split)

Image AUROC 0.836, pixel AUROC 0.765, 31 ms/image on CPU.

| defect | caught at 5% FRR | why |
|---|---|---|
| flip | 11/11 | a mirrored nut cannot be matched by any rotation, so the whole part differs |
| bent | 13/13 | a large change in shape gives a large `d` |
| scratch | 4/11 | the map fires in the right place (z ≈ 7), but... |
| color | 1/11 | ...specular highlights on **good** nuts reach z ≈ 8 |

**The method's limit.** A highlight moves from nut to nut, so a per-pixel
Gaussian model cannot learn it. To this model a shiny spot and a scratch are
both "a pixel brighter than usual". Telling them apart needs a notion of
*what* the pattern is, not just *how much* it differs. That is the motivation
for the learned-feature methods in the next milestones.

**Realised test FRR was 27% (3/11) at the 5% target.** Two reasons together:

- **Distribution shift:** good images from the official test set score
  slightly higher than calib goods from train (AUROC 0.60 between the two
  groups; 0.5 would mean no shift).
- **Small sample:** with n = 11 the Wilson 95% interval for 3/11 is about 10–57%.

On a real line this is the batch-to-batch drift of lighting or material. It
means the threshold has to be re-calibrated from time to time, and it is
listed under Limitations.

---

## M3 — Convolutional autoencoder

The golden-image method compares every part with **one** reference image, so it
needs pixel-exact alignment. An autoencoder instead compares each part with
**its own reconstruction**. Code: `src/anomaly/methods/autoencoder.py`.

### The idea

An autoencoder is two networks in a row:

```
x  --encoder-->  z (a short vector)  --decoder-->  x̂ ≈ x
```

It is trained on good images only, to make `x̂` as close to `x` as possible.
Because `z` is much smaller than the image (64 numbers for 196,608 pixel
values), the network cannot copy the input. It has to learn what good parts
have in common and redraw the part from that. A defect was never seen, so it
is not in that "vocabulary": the reconstruction shows the part repaired, and

```
anomaly map  e(p) = || x(p) − x̂(p) ||²       image score = max_p blur(e)(p)
```

lights up where the defect is.

### Design choices

- **Dense bottleneck.** Five stride-2 convolutions shrink 256×256 to 8×8, then
  a linear layer makes one vector `z`. A purely convolutional 8×8 bottleneck
  keeps a spatial grid and can learn something close to the identity map,
  which also reconstructs defects. The size of `z` (`latent_dim`) is the main
  knob: too large and defects get reconstructed, too small and good parts are
  reconstructed badly.
- **Loss: MSE or SSIM.** MSE is the average squared pixel difference. SSIM
  compares local brightness, contrast and structure in a small window, and
  was proposed for autoencoder anomaly detection because MSE rewards blurry
  output (Bergmann et al., 2019). Both were tried on val; the map uses the
  same measure as the loss.
- **Augmentation follows the physics of each category.** Nuts and screws lie
  at any angle, so training images are rotated by a random angle (edge pixels
  copied into the corners). **No flips:** metal_nut's "flip" defect is a
  mirrored nut, and flipped training images would teach the network that a
  mirrored nut is good. transistor gets no augmentation, for the same reason
  it gets no alignment.
- **Train on GPU, score on CPU,** so ms/image is the edge number.

### What the results say (test split)

| category | AE image AUROC | classical |
|---|---|---|
| metal_nut | 0.607 | 0.836 |
| screw | 0.894 | 0.542 |
| transistor | 0.790 | 0.827 |

**screw is the win.** The golden image failed because the threads never line
up. The AE never lines anything up: each screw is compared with its own
redrawn copy, so thread phase does not matter. This confirms the diagnosis
from M2.

**metal_nut is the loss.** A slight colour change or a thin scratch is a
small squared error, and the reconstruction is blurry anyway, so these
defects stay below the error on bright rims of good nuts. Aligned nuts match
a golden image well, so the classical method had the advantage here.

**MSE beat SSIM everywhere.** The SSIM loss stalls at about 0.18: the small
bottleneck cannot reproduce fine texture, and SSIM measures exactly that
structure, so the map is high on all textured areas of good parts as well.

**A caution about pixel AUROC.** It rose to 0.89–0.98 in every category,
even where image AUROC fell. Most pixels are background, which the AE
reconstructs almost perfectly, so the many easy pixels dominate. That is why
a region-based metric (AUPRO) is planned.

**Known weakness of the approach.** The AE has to be good at reconstructing
good parts and bad at reconstructing defects, and both depend on the same
capacity. Fine texture is lost before defects are, so small defects on
textured surfaces are the hardest case. Methods built on pretrained features
(next milestone) avoid reconstruction entirely.
