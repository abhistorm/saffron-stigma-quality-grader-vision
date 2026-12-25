# Saffron Stigma Quality Grader Vision

A from-scratch computer-vision pipeline that grades individual saffron
threads on a tray into **Grade I / Grade II / Grade III / Reject** —
procedural synthetic tray rendering, hand-written colour segmentation and
connected components, per-thread colour/shape features with grey-world
white balancing, and a NumPy MLP grader trained with hand-derived
gradients and Adam. No OpenCV, no scikit-image, no deep-learning
framework: only NumPy and Matplotlib.

> **Honesty note — synthetic data.** Every image here is procedurally
> generated; no real saffron photograph was used. The grades are defined
> by the renderer's latent parameters (yellow-style contamination,
> paleness, length, brokenness), so the metrics below measure how well
> the pipeline recovers those parameters from pixels on this synthetic
> distribution. They do **not** establish performance on real saffron,
> which would need labelled real tray photographs and calibration
> against an accepted grading standard (e.g. ISO 3632 categories).

![Synthetic tray and its segmentation](docs/images/example_tray_segmentation.png)

## Results (real run, `results.json`)

Tray-disjoint split from disjoint RNG streams: 90 train / 20 validation /
30 test trays, 16 threads per tray. Grading is evaluated on components
matched one-to-one to a ground-truth thread (test: 471 matched threads;
support Grade I/II/III/Reject = 140/146/101/84). The lighting-shift slice
is the same 30 test trays re-rendered under warm, dimmer light (channel
gains 1.14/0.93/0.74, gamma 1.18, brightness −14). The MLP additionally
trains on one randomly re-lit copy of each training tray (random gains,
gamma and brightness; the exact test-shift settings are not used); the
colour-rule baseline receives no such augmentation. Training threads
after augmentation: 2860; train loss 0.8607 → 0.1981 over 140 epochs;
full experiment runtime 43.43 s.

| Split | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| Validation (318 threads) | MLP | 0.8868 | 0.8879 |
| Validation | Colour-rule baseline | 0.7264 | 0.7075 |
| **Test (471 threads)** | **MLP** | **0.8620** | **0.8600** |
| Test | Colour-rule baseline | 0.7389 | 0.7302 |
| **Lighting shift (471 threads)** | **MLP** | **0.8089** | **0.8024** |
| Lighting shift | Colour-rule baseline | 0.6667 | 0.6682 |

Test per-class F1 (MLP): Grade I 0.9071, Grade II 0.8472, Grade III
0.8098, Reject 0.8757. Lighting-shift per-class F1 (MLP): 0.8904 /
0.7835 / 0.7246 / 0.8112. Errors are almost entirely between neighbouring
grades (see confusion matrix), which is expected: neighbouring grades
have overlapping latent-parameter ranges by design.

Thread detection (component ↔ ground-truth matching):

| Split | Precision | Recall | F1 | Exact-count trays | Mean abs. count error |
|---|---:|---:|---:|---:|---:|
| Validation | 0.9969 | 0.9938 | 0.9953 | 0.9500 | 0.0500 |
| Test | 0.9916 | 0.9812 | 0.9864 | 0.8333 | 0.1667 |
| Lighting shift | 0.9916 | 0.9812 | 0.9864 | 0.8333 | 0.1667 |

Detection is identical under the lighting shift because the foreground
mask estimates the tray colour per image instead of using absolute
thresholds. Grading still degrades for both models — white balancing
cannot undo gamma and channel clipping — but the augmented MLP degrades
far less (−0.053 accuracy) than the fixed-threshold baseline (−0.072,
from a lower base).

![MLP confusion matrix on the test split](docs/images/confusion_matrix.png)

![MLP vs baseline, neutral vs shifted lighting](docs/images/metric_comparison.png)

## How it works

1. **Synthetic renderer** (`saffron_grader/synth.py`) — each thread is a
   curved, tapered stroke on a 256×256 light tray, running from its
   yellow style (base) to its deep-red stigma (tip). Grade-conditional
   ranges for yellow-style fraction, paleness, length and brokenness
   overlap between neighbouring grades, so grading requires combining
   several cues. Broken threads may shed a small detached fragment.
2. **Segmentation** (`saffron_grader/segmentation.py`) — the tray colour
   is estimated as the per-channel median; foreground is chromaticity
   distance from the tray (brightness cancels) or saturation well above
   the tray's own. Then hand-written 3×3 opening/closing and a two-pass
   union-find connected-components labelling (8-connectivity), with an
   area filter that rejects speckle and detached fragments.
3. **Features** (`saffron_grader/features.py`) — 18 per-thread features:
   PCA shape (length/width estimates, elongation, curvature, extent,
   perimeter ratio) and colour after grey-world white balancing by the
   tray colour (yellow/red/pale pixel fractions, redness and yellowness
   statistics). Yellow style is detected by `(G−B)/R`, which separates
   yellow (~0.58) from red (~−0.06) and pale pink (~0.06) and is nearly
   gamma-invariant, unlike a plain `G/R` ratio.
4. **Grader** (`saffron_grader/model.py`) — a 64→32 ReLU MLP in pure
   NumPy: He initialisation, hand-derived backprop (gradient-checked in
   the tests), Adam, cosine learning-rate decay, weight decay and label
   smoothing. The baseline is a hand-written penalty rule over yellow
   fraction, pale fraction, redness and length with fixed cut-offs —
   the kind of grader a classic machine-vision setup might ship.
5. **Evaluation** (`saffron_grader/evaluation.py`, `pipeline.py`) —
   greedy one-to-one centroid matching for detection precision/recall/F1
   and per-tray count accuracy, plus accuracy, macro-F1, per-class F1
   and confusion matrices, all implemented from scratch.

## How to run

```bash
pip install -r requirements.txt

python3 run_experiment.py     # full experiment -> results.json + docs/images/*.png (~45 s)
python3 demo.py               # segment and grade one synthetic tray
python3 -m saffron_grader demo --seed 9
python3 -m unittest discover -s tests -v   # 54 tests
```

## Project structure

```
saffron_grader/
  synth.py         procedural tray renderer + lighting shift
  segmentation.py  foreground mask, morphology, connected components
  features.py      white balancing + 18 per-thread features
  model.py         NumPy MLP grader + colour-rule baseline
  evaluation.py    matching, detection and classification metrics
  pipeline.py      tray-disjoint experiment orchestration
  plots.py         the three report figures
  cli.py           experiment / demo commands
tests/             54 unittest tests (incl. MLP gradient check)
run_experiment.py  demo.py  results.json
docs/images/       figures generated from the actual run
```

## Limitations

- Synthetic threads are cleaner than real saffron: no overlapping piles,
  no shadows or specular highlights, one thread per tray cell, and the
  grade definition is the renderer's own. Real deployment would need
  labelled photographs, instance segmentation for touching threads, and
  calibration against laboratory grading.
- Grading metrics cover detected threads only; missed/merged threads
  (detection recall 0.9812 on test) are reported separately rather than
  folded into the grade accuracy.
- The lighting augmentation covers a family of warm/cool shifts, so the
  lighting-shift result shows robustness within that family, not to an
  arbitrary unseen illuminant.

## Licence

MIT — see [LICENSE](LICENSE).
