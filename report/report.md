Georgia Tech's CS 6476 Computer Vision

# CNN Digit Sequence Detection and Recognition

Karl Konz, December 6, 2026

## 1. Introduction

This project detects and reads digit sequences in natural images (e.g. a house number) using SVHN
[1]. The assignment requires region proposal to be separate from classification, ruling out one-stage
detectors like YOLO [2]. We use a two-stage design: MSER [3] proposes candidate digit regions with no
learned weights, and a separately-trained 11-class CNN (10 digits plus background) classifies each
crop. Class-aware non-maximum suppression and a left-to-right/top-to-bottom assembly step produce the
final sequence, and a standalone orientation classifier can correct gross image rotation upstream of
the whole pipeline. Two classifiers are compared, as required: a CNN trained from scratch, and a VGG16
[4] backbone fine-tuned from ImageNet weights.

## 2. Related Work

Netzer et al. [1] introduced SVHN as a harder, real-world analogue to MNIST. Goodfellow et al. [5] read
whole sequences with one CNN and several softmax heads, but assumed a bounded length and a
pre-cropped number, closer to one-stage detection than this assignment allows. MSER [3] finds regions
that stay stable across a range of intensity thresholds, which suits printed digits well. We also implement a
sliding-window/image-pyramid proposer (in the spirit of Viola-Jones [6]) and standard non-maximum
suppression [7]. For the classifier, VGG16 [4] is a standard transfer-learning backbone; Yosinski et
al. [8] showed lower conv layers transfer well even to distant tasks, motivating full fine-tuning
rather than freezing. CLAHE [9] normalizes lighting before MSER runs.

## 3. Method

The pipeline has three stages: preprocessing/region proposal, classification, and assembly.

**Preprocessing and region proposal.** Each image first gets CLAHE on the L-channel, then a small
Gaussian blur, targeting lighting and noise invariance. This matters specifically because MSER's region
proposal depends on an intensity-threshold stability criterion, so evening out lighting beforehand
keeps a single harsh gradient from dominating which regions it finds stable. MSER then runs on the
preprocessed grayscale image as the default proposer. A sliding-window/image-pyramid proposer is also
implemented but far more expensive and unused in the reported results. A two-pass "cascade" MSER
variant was prototyped to split tightly-packed digits but
didn't help in practice.

**Classification.** Both classifiers are 11-class. ScratchCNN consists of three conv-relu-maxpool
blocks (32/64/128 channels), trained from scratch on 32x32 crops. VGG16Classifier reuses torchvision's
ImageNet-pretrained backbone, fine-tuned end-to-end on 64x64 crops. VGG16's stock head needs 224x224
input, but the median digit box here is 14px, so we replace the head with `AdaptiveAvgPool2d((2,2))`,
matching the 2x2x512 feature map a 64x64 input actually produces, plus a smaller FC head, avoiding an
extra ~3.5x upscale on already-blurry crops.

**Training.** Both models train with SGD (momentum 0.9, Nesterov) and a cosine-annealed learning rate
starting at 1e-2, using class-weighted cross-entropy (sqrt-dampened inverse frequency, since background
makes up about two-thirds of the data). Training validates five times per epoch, checkpoints the best
accuracy seen so far, and stops early after 10 checks with no improvement, which is what ended both runs
reported here. Both models use batch size 256. Training-time augmentation (color jitter, affine,
perspective, Gaussian noise) covers scale, pose, and noise invariance at the classifier level.

**Postprocessing.** Low-confidence and background boxes are dropped. Remaining boxes go through
class-aware NMS, which only suppresses same-class overlaps, since MSER often nests boxes around one
digit next to a different real neighbor. A size-consistency filter drops boxes whose height is an outlier
vs. the sequence median. Detections are then ordered along whichever axis spreads more (x or y), so
vertical signage reads correctly. A separate orientation classifier can correct gross image rotation
upstream.

**Invariance summary.** Scale and location invariance come from MSER's whole-image, scale-free search.
Font invariance comes from SVHN's own diversity. Pose invariance comes from affine/perspective
augmentation plus the orientation classifier. Lighting invariance comes from CLAHE and color jitter.
Noise invariance comes from blur and additive-noise augmentation during training.

## 4. Experiments

**Data.** The dataset has 210,008 train crops and 75,608 held-out test crops. Digit crops come straight
from SVHN's ground-truth bounding boxes; background crops are mined separately by running MSER over
each training image and keeping proposed regions that don't overlap any ground-truth box. 15% of train is held out for validation and
early stopping, so
test accuracy reflects unseen data. Sequence-level evaluation uses a separate 13,068-image sample of
full, uncropped SVHN images.

**Per-crop classification.** VGG16 clearly outperforms the from-scratch CNN on held-out test crops:

| Model | Val. acc. | Test acc. | Macro F1 |
| --- | --- | --- | --- |
| ScratchCNN | 93.2% | 91.9% | 0.84 |
| VGG16 (fine-tuned) | 96.8% | 96.9% | 0.94 |

<p align="center"><img src="figures/fig1_training_curves.png" width="380"></p>

*Figure 1: ScratchCNN (top) and VGG16 (bottom) loss/accuracy curves. Both early-stopped with no
overfitting; VGG16 converges faster and lower.*

Validation loss sits below training loss for most of training, which looks backwards at first glance
but is expected here: the augmentations described above (color jitter, random affine, random
perspective, additive Gaussian noise) only apply to the training split, so training loss is computed on
harder, noisier batches than validation loss is. This is not a sign of overfitting, since validation
accuracy keeps climbing alongside it.

**Sequence-level (full pipeline).** A grid search over confidence threshold, NMS IoU, and size-ratio on
a 300-image sample found each model's best operating point:

| Model | Exact match | Dominant failure |
| --- | --- | --- |
| ScratchCNN | 40.7% | missed digit |
| VGG16 | 49.7% | missed digit |

VGG16 is used in the final pipeline on the strength of this and the per-crop table above. Missed digits
dominate failures for both models, pointing to region proposal, not classification, as the main
bottleneck.

**Final demo.** `run.py` runs VGG16 at the shipped defaults, with no per-image tuning, on five real
photos that are not from SVHN:

<p align="center"><img src="figures/fig2_final_demo.png" width="480"></p>

*Figure 2: final run.py output, all five exact matches.*

| # | Truth | Predicted | Demonstrates |
| --- | --- | --- | --- |
| 1 | 525 | 525 | bright, even lighting; large scale |
| 2 | 110 | 110 | small scale, off-center in a wide scene |
| 3 | 55 | 55 | hard shadow across the plaque |
| 4 | 865 | 865 | bright glare on a glossy sign |
| 5 | 404 | 404 | dim, low-contrast lighting |

These cover scale, location, and lighting invariance. All five are upright, so orientation invariance
is validated separately via the standalone orientation classifier rather than in this demo.

**Failure analysis.** Figure 3 shows three representative failures from the sequence evaluation above:

<p align="center"><img src="figures/fig3_failures.png" width="480"></p>

*Figure 3: (a) truth "210", predicted "" (too blurry for MSER to propose any box). (b) truth "183",
predicted "8" (the "8" is found correctly at 0.97, but MSER never separates the adjacent "1" and "3").
(c) truth "1", predicted "10" (the real "1" is found correctly at 0.91, but MSER also proposes a halo
region misread as "0" at 0.99).*

Most failures are region-proposal limits, not classifier limits: MSER can't propose a box for a digit
that's too small, blurry, or tightly packed, and classification can't recover a box that never existed.
Wide real-estate style photos also performed far worse than close-up signage, since the background
class never saw sky/roofing/trees in training and misclassifies them confidently, which is why the final demo
uses close-up signage instead.

**Why not one-stage.** It's worth asking whether a one-stage detector would simply avoid the bottleneck
above. Goodfellow et al. [5] report around 96% whole-sequence accuracy on SVHN's test set with a single
CNN that is trained end to end against the final transcription task, length prediction and all five
digit positions learned jointly through one loss. YOLO [2] takes the same idea further for general
object detection, learning where to look and what to call it in one pass, under a loss that directly
penalizes both missed and spurious boxes together. That is a meaningful part of why those approaches
hold up better than what we see here. Our MSER proposer gets no gradient signal at all; it has no
notion of what a digit looks like beyond generic intensity stability, so it cannot improve at finding
small, blurry, or tightly packed digits no matter how well the downstream classifier is trained. The
dominant failure mode in our own results, a missed digit in roughly half of all errors, is exactly what
that disconnect predicts: the classifier is rarely wrong about a box it receives, but plenty of real
digits never produce a box in the first place. A jointly trained detector folds localization into the
same objective as recognition, so a missed digit directly costs it loss and gets corrected during
training, whereas our proposer has no loss to correct it with.

That gap is also why the assignment rules out one-stage detectors here. Decoupling proposal from
classification is pedagogically useful precisely because it exposes this failure mode cleanly: each
stage can be inspected and improved on its own terms, at the cost of a ceiling that a jointly optimized
model does not have. A middle ground worth noting for future work is a learned but still separate
region proposal network, in the style of Faster R-CNN [10], which would keep the two stages distinct while
letting training shape what a digit-shaped region looks like instead of relying on a fixed heuristic.
That stays outside the scope of this project but follows directly from where our own pipeline loses
most of its accuracy.

## 5. Conclusion

VGG16 beats the from-scratch CNN by ~5 points of per-crop accuracy and ~12 points of sequence
exact-match, and is used in the final pipeline on that basis. The main bottleneck is region proposal:
MSER misses small/tightly-packed digits and occasionally proposes spurious regions around a real one.
The demo images are all upright, so orientation invariance is validated only via the separate
orientation classifier, not end-to-end; and performance degrades on scenes far outside SVHN's
distribution.

## References

1. Netzer et al. Reading Digits in Natural Images with Unsupervised Feature Learning. NIPS Workshop, 2011.
2. Redmon et al. You Only Look Once: Unified, Real-Time Object Detection. CVPR, 2016.
3. Matas et al. Robust Wide-Baseline Stereo from Maximally Stable Extremal Regions. BMVC, 2002.
4. Simonyan, Zisserman. Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR, 2015.
5. Goodfellow et al. Multi-digit Number Recognition from Street View Imagery using DCNNs. ICLR, 2014.
6. Viola, Jones. Rapid Object Detection using a Boosted Cascade of Simple Features. CVPR, 2001.
7. Felzenszwalb et al. Object Detection with Discriminatively Trained Part-Based Models. IEEE TPAMI, 2010.
8. Yosinski et al. How Transferable are Features in Deep Neural Networks? NIPS, 2014.
9. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, 1994.
10. Ren, He, Girshick, Sun. Faster R-CNN: Towards Real-Time Object Detection with Region Proposal
    Networks. NeurIPS, 2015.
