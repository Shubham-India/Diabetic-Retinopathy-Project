# NETRA-DR v1.0 — Evaluation

All numbers here are research measurements of a prototype on public datasets.
They are not evidence of clinical performance, and NETRA-DR is not a medical device.

Machine-readable results live in [`docs/evaluation/`](evaluation/). The original
historical records in `docs/checkpoints/sealed_test_*.json` are kept unchanged.

## 1. What is evaluated, and on what

| Component | Evaluation data | Independent of model selection? |
|---|---|---|
| DR grading (ResNet-50) | IDRiD grading **test** split, 103 images (Porwal et al. 2018) | Mostly. One test image duplicates a training image (section 2). |
| DR grading, validation | 334-image internal split (326 APTOS + 8 IDRiD) | **No**: also used for early stopping and calibration fitting |
| Lesion U-Net (HE/EX/SE) | IDRiD segmentation test split, 27 images | **No**: best epoch selected on these images |
| MA detector | Same 27 images, lesion-level FROC | **No**: v1.0 operating point read off this curve |
| Vessel U-Net | 4 DRIVE training images held out | **No**: best epoch selected on these images |
| Quality gate | 103 IDRiD test images + synthetic/sample negatives | Thresholds are hand-set heuristics (section 5) |

Referable DR means ICDR grade ≥ 2. The grading model was frozen before any of the
work described here; no weights, thresholds or calibration were changed using the
IDRiD test split.

## 2. Data-integrity findings (corrections to earlier documents)

1. **Exact duplicate across train and test.** IDRiD test image `IDRiD_064` and
   IDRiD training image `IDRiD_118` are byte-identical (same SHA-256,
   `505330878f4d…4314708`, confirmed with a byte comparison). The labels differ:
   grade 3 in the test CSV, grade 0 in the training CSV. The training image was in
   the grading model's training pool. The IDRiD train and test folders reuse the
   same ID numbers, so `IDRiD_064` in the test split is a different photograph from
   `IDRiD_064` in the training split.
2. **Duplicates inside IDRiD-train.** 5 exact duplicate pairs: 021/391 (labels 1/2),
   028/327 (4/3), 045/333, 073/375, 079/279. Two pairs carry conflicting labels.
3. **The "~92% of test images are near-duplicates" claim is withdrawn.** It came from
   a 16×16 average hash at Hamming distance ≤ 4. On IDRiD, 27% of *random* image
   pairs fall within that distance and 365 of 413 training images have such a
   "match" inside the training split itself. The hash cannot separate fundus
   photographs, so it neither proves nor rules out overlap. A visual
   vessel-correlation check of one claimed pair (007↔073) scored below the 99.9th
   percentile of random pairs. One exact duplicate is confirmed; same-patient
   overlap between visits cannot be ruled out with the available metadata.
4. **"Zero near-duplicates / sealed" was also wrong.** The earlier evaluation script
   described the test split as verified independent; the duplicate above shows it
   was not checked with an exact comparison.

## 3. IDRiD grading test split — results

Two record sets are reported:

* **Original run**: the historical Windows run (pre-v1.0 code), records in
  `docs/checkpoints/sealed_test_raw_results.json`, re-analysed with
  `training/evaluate_idrid_test.py`. The re-analysis reproduces every original
  figure exactly.
* **v1.0 run (Linux)**: the v1.0 pipeline re-run on the same images in the Linux
  container (`docs/evaluation/v1_pipeline_run_linux_*.json`).
* **v1.0 run (Windows 11)**: the same run on Windows from a clean install
  (`docs/evaluation/v1_pipeline_run_windows_*.json`). It is bit-identical to the Linux
  run, so every "v1.0 Linux" figure below also holds for Windows.

Quality gate on this split (identical labels in both runs): 1 GOOD, 98 BORDERLINE,
4 REJECT (IDRiD_001 and 002, both grade 4; IDRiD_092 and 098, both grade 0; all for
focus). Because 98 of 99 gradable images are BORDERLINE, the quality-aware rule
applies its lower threshold (0.35) to almost every image here.

### 3.1 Gradable images (quality gate passed)

Sensitivity/specificity with Wilson 95% intervals. "Grade-alone" refers when
calibrated P(grade ≥ 2) ≥ 0.50 or the predicted grade is ≥ 2. "Quality-aware rule"
uses threshold 0.35 for BORDERLINE images and 0.50 for GOOD images.

| Record set | n (ref / non-ref) | QWK | ROC-AUC | Grade-alone sens | Grade-alone spec | Quality-aware sens | Quality-aware spec |
|---|---|---|---|---|---|---|---|
| Original, all 103 | 99 (62 / 37) | 0.713 | 0.912 | 0.871 (0.77–0.93) | 0.784 (0.63–0.89) | 0.919 (0.82–0.97) | 0.622 (0.46–0.76) |
| Original, excl. 064 | 98 (61 / 37) | 0.714 | 0.914 | 0.869 (0.76–0.93) | 0.784 (0.63–0.89) | 0.918 (0.82–0.96) | 0.622 (0.46–0.76) |
| v1.0 Linux, all 103 | 99 (62 / 37) | 0.714 | 0.912 | 0.871 (0.77–0.93) | 0.757 (0.60–0.87) | 0.919 (0.82–0.97) | 0.622 (0.46–0.76) |
| v1.0 Linux, excl. 064 | 98 (61 / 37) | 0.716 | 0.914 | 0.869 (0.76–0.93) | 0.757 (0.60–0.87) | 0.918 (0.82–0.96) | 0.622 (0.46–0.76) |

Confusion counts (original, all 103, gradable): grade-alone TP 54, TN 29, FP 8, FN 8;
quality-aware TP 57, TN 23, FP 14, FN 5. Macro-F1 (5-class) 0.441; exact 5-class
accuracy 0.535.

### 3.2 Including ungradable images (REJECT counted as REFER)

| Record set | n (ref / non-ref) | Grade-alone sens / spec | Quality-aware sens / spec |
|---|---|---|---|
| Original, all 103 | 103 (64 / 39) | 0.875 / 0.744 | 0.922 / 0.590 |
| Original, excl. 064 | 102 (63 / 39) | 0.873 / 0.744 | 0.921 / 0.590 |
| v1.0 Linux, all 103 | 103 (64 / 39) | 0.875 / 0.718 | 0.922 / 0.590 |
| v1.0 Linux, excl. 064 | 102 (63 / 39) | 0.873 / 0.718 | 0.921 / 0.590 |

### 3.3 Classifier only, all images, gate ignored (v1.0 run only)

The original records hold no model output for the 4 rejected images, so this view
exists only for the v1.0 run: 103 images, QWK 0.691, ROC-AUC 0.911, grade-alone
sensitivity 0.859 (0.75–0.92), specificity 0.769 (0.62–0.87). Excluding 064: QWK 0.693,
ROC-AUC 0.912, sensitivity 0.857, specificity 0.769.

### 3.4 Reading these numbers

* Excluding the duplicate changes every figure by ≤ 0.002. The model predicted grade
  2 for IDRiD_064 (test label 3) although its training copy was labelled 0, so the
  duplicate did not inflate the result here; it is excluded because it is not
  independent, not because of its outcome.
* The intervals are wide (specificity is estimated from 37 non-referable images).
* The quality-aware rule trades specificity for sensitivity: +3 true referrals,
  +6 false referrals compared with grade-alone.
* Neither output meets the original design target (sensitivity ≥ 0.90 *and*
  specificity ≥ 0.85).
* Internal validation figures (QWK 0.888, sens 0.894, spec 0.890) are higher but
  optimistic (section 1).

### 3.5 Platform consistency

**v1.0 on Windows 11 vs Linux: identical.** Maximum absolute difference in raw and
calibrated probabilities across all 103 images: 0. No image differs in quality label,
predicted grade or referral. For the two boundary images the decoded JPEG, the
preprocessed array and the model output are identical on both platforms (Pillow 13.0.0,
OpenCV 5.1.0, onnxruntime 1.32.0):

| Image | Label | Decoded / preprocessed SHA-256 (first 16 hex) | Calibrated P(grade ≥ 2) | Note |
|---|---|---|---|---|
| IDRiD_070 | 0 | 790d9d19b065a70a / 650bac3e540f3848 | 0.50038 | sits on the 0.50 grade-alone threshold |
| IDRiD_091 | 2 | 7994d03ffda35a01 / bcc8bbc08eadab74 | 0.95666 | P(2) 0.4065 vs P(3) 0.4052, near-tie |

**v1.0 vs the original (pre-v1.0) Windows run.** The v1.0 code and the pre-v1.0 code give
identical probabilities on the same machine, but the original Windows records differ
from today's results on all 99 gradable images, by up to 0.034 (IDRiD_046), and no single
temperature maps one onto the other, so the original model inputs or outputs differed.
Because the near-boundary cases above flip with such small shifts, this changed:

| Image | Original Windows run | v1.0 (Windows and Linux) | Effect |
|---|---|---|---|
| IDRiD_070 | P(ref) 0.483 → NO REFER (grade-alone) | 0.500 → REFER | one extra grade-alone false positive |
| IDRiD_091 | predicted grade 3 | predicted grade 2 | QWK +0.001; referral unchanged |

The original environment no longer exists and its records hold no raw outputs or image
hashes, so whether decoding, library versions or code state caused the drift cannot be
determined. It is not a Windows effect: current Windows matches Linux exactly. The
original records are kept unchanged.

## 4. Lesion, MA and vessel models

Reported in the model cards; summarised:

| Model | Metric | Value | Caveat |
|---|---|---|---|
| Lesion U-Net | Dice HE / EX / SE (27 images) | 0.363 / 0.598 / 0.248 | selection set |
| MA detector | FROC sensitivity at 1 / 8 FP per image | 0.167 / 0.334 | selection set; reproduced exactly on CPU/ONNX |
| Vessel U-Net | Dice / thin-vessel sensitivity (4 images) | 0.807 / 0.742 | selection set, n = 4 |

**MA operating point.** Before v1.0 the app kept candidates with P(MA) ≥ 0.5, which on
the 27 test images gives sensitivity 0.458 at **34.6 false positives per image**. v1.0
uses the 1 FP/image point (threshold 0.9918, sensitivity 0.167). Counts on the five
benchmark images fell from 15/42/109/10/53 to 0/1/0/0/5. Reproduce with
`python training/evaluate_ma_froc.py --seg-root <IDRiD A. Segmentation>`.

## 5. Quality gate

The gate is a set of hand-set rules (docs/model_cards/quality.md). It was not trained
or benchmarked on a labelled image-quality dataset.

* **Non-retinal inputs**: of 12 non-retinal test images (noise, checkerboard, text page,
  uniform black/white, gradient, 6 scikit-image photographs), the pre-v1.0 gate
  rejected 3 and labelled 7 GOOD. v1.0 rejects all 12
  (`docs/evaluation/quality_gate_robustness.json`).
* **Colour fundus images**: no label changed for any colour fundus image or
  transformation in that set (resize, JPEG q=30, centre crop, blur). Grayscale fundus
  images are now rejected (the gate accepts colour photographs only).
* **IDRiD test split**: labels identical before and after (1 / 98 / 4).
* The plausibility thresholds were set by inspecting these same images (103 IDRiD +
  the old demo images vs the negatives). They are not validated on independent data,
  and other non-fundus images with fundus-like colour statistics may pass.

## 6. Latency (CPU)

Same Linux container (4 vCPU), five IDRiD test images, 4 passes each, fresh process
per checkout (`scripts/benchmark_latency.py`, `docs/evaluation/latency_baseline_vs_v1_linux.json`):

| | Pre-v1.0 (e107d01) | v1.0 |
|---|---|---|
| First image in a fresh process | 2.28 s | 1.93 s |
| Warm median per image (n = 15) | 2.66 s | 1.24 s |
| MA stage (warm median) | 0.89 s | 0.07 s |
| Grading + CAM (warm median) | 0.41 s | 0.09 s |

**Windows 11** (AMD Ryzen 5 8645HS 6C/12T, 15.2 GB RAM, Python 3.13.5, onnxruntime
1.32.0 CPUExecutionProvider; same script, 4 IDRiD demo images + IDRiD_010, 2 fresh-process
runs; `docs/evaluation/bench_windows*.json`): first image cold 2.67 s / 1.61 s, warm
median 1.34 s / 1.47 s (n = 15 each). Warm stage medians (run 1): quality 0.37, vessel
0.32, lesion 0.33, MA 0.27, grading 0.036, CAM 0.038 s. Overall similar to Linux; the MA
stage is about 4× slower on this laptop (not profiled; power plan not controlled).
Model outputs were identical in both runs. No pre-v1.0 Windows latency was measured.

The gain comes from reusing ONNX sessions (pre-v1.0 created one session per MA
candidate patch, up to ~1,200 per image, plus separate sessions for grading and CAM).
Vessel and lesion masks, calibrated probabilities and quality labels were identical
between the two versions on all five images; the v1.0 vessel overlay equals the
pre-v1.0 overlay with red and blue swapped.

## 7. Reproducing

```bash
# Re-analyse the original records (no images needed)
python training/evaluate_idrid_test.py --records docs/checkpoints/sealed_test_raw_results.json --name original_run_reanalysed

# Run the v1.0 pipeline on the IDRiD grading test split
python training/evaluate_idrid_test.py --run-pipeline \
  --images "data/raw/idrid/B_grading/B. Disease Grading/1. Original Images/b. Testing Set" \
  --labels "data/raw/idrid/B_grading/B. Disease Grading/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv" \
  --name v1_pipeline_run_<platform>
```
