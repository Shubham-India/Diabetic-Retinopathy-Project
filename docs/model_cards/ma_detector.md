# Model Card — Microaneurysm (MA) Hybrid Detector

Source of truth: `models/ma_detector/metadata.json`. Weights unchanged in v1.0;
the **operating point changed** (see below). The MA count is an estimated,
experimental output. Research prototype — not validated for clinical use.

## Architecture (two-stage hybrid)
- **Stage A (classical):** morphological top-hat on the green channel —
  `pipeline.structure._extract_candidates_tophat()`, **imported directly, not
  reimplemented**, so candidate generation is byte-identical between training
  and inference. Parameters (`tophat_disk_radius=6`, `tophat_threshold_factor=2.0`)
  are written into `metadata.json` and read by the contract at inference —
  never hardcoded twice.
- **Stage B (CNN false-positive reducer):** small 3-conv-layer CNN, 32×32
  patches, softmax baked into the exported ONNX graph (matches contract
  `output_format: "softmax"`). Patch extraction also reuses
  `pipeline.structure._prepare_patch_input()` directly.

## Data & labelling
- IDRiD Segmentation MA masks: **54 train images** (1,263 positive / capped
  negative candidate patches after running the real classical extractor on
  each) for training the FP-reducer; **27 test images** (IDRiD's own
  published segmentation test split, a different image set from the 103-image
  grading test split) for lesion-level evaluation. 54+27=81 MA-masked images.
- A candidate is labelled TRUE MA if it falls within the ground-truth mask
  dilated by 3px (tolerance for the classical extractor's centroid not
  landing exactly on the annotated pixel), else FALSE POSITIVE.

## Training
- AdamW, lr=1e-3, class-weighted NLL loss (patches are ~72%
  negative/28% positive after the per-image negative cap of 60).
- Best epoch 13/30 by validation patch accuracy: **88.6%** patch-level
  train/val accuracy (held-out 15% of patches, not held-out images — this
  is a patch classification sanity check, not the headline metric).
- Training time: **0.2 minutes** (patch classifier is tiny; most of the
  script's wall time — several minutes — is spent on classical candidate
  extraction and patch preparation across 81 images, not the CNN training).

## Results — lesion-level FROC on the 27 IDRiD segmentation test images

Re-measured in v1.0 with the ONNX model on CPU (`training/evaluate_ma_froc.py`):
every operating point below reproduced exactly (867 ground-truth lesions).

| FP/image (target) | Sensitivity | Actual FP/image | Threshold |
|---|---|---|---|
| 1/8 | 0.065 | 0.11 | 0.998 |
| 1/4 | 0.097 | 0.22 | 0.997 |
| 1/2 | 0.137 | 0.48 | 0.995 |
| 1 | 0.167 | 1.00 | 0.992 |
| 2 | 0.225 | 2.00 | 0.982 |
| 4 | 0.272 | 4.00 | 0.967 |
| **8** | **0.334** | 8.00 | 0.921 |

## Operating point used by the app (v1.0)

| | Threshold on P(MA) | Sensitivity | FP / image |
|---|---|---|---|
| Before v1.0 (hard-coded 0.5) | 0.5 | 0.458 | **34.6** |
| **v1.0: 1 FP/image FROC point** | **0.9918** (`metadata.json["threshold"]`) | 0.167 | 1.0 |

At 0.5 the detector produced about 35 false detections per image, so the
displayed count was dominated by noise (the count on a grade-0 demo image was
15). At the 1 FP/image point roughly 5 of every 6 displayed detections are true
microaneurysms on this test set, at the cost of finding only 1 in 6 of them.
Typical counts are now 0–5 per image. **Caveat:** the point was read off the
FROC curve measured on the same 27 images, so it is not independently validated.
The count is shown as "estimated" and does not feed the referral output.

## Gap vs. the literature

Published classical+CNN approaches on IDRiD report sensitivities around 0.5 at
comparable FP/image rates (IDRiD challenge, Porwal et al. 2020). This model
measured **0.334 at 8 FP/image**, clearly lower. The most likely cause, in order of suspected impact:

1. **Resolution.** This pipeline resizes every image to 512×512 (the shared
   canonical space used across all NETRA-DR models) before candidate
   extraction. IDRiD's native resolution is 4288×2848 — an **~8.4x
   downsampling**. Microaneurysms are a few pixels wide even at native
   resolution; after this downsampling many are sub-pixel or destroyed
   entirely by the CLAHE/resize chain before the top-hat filter ever sees
   them. Native or near-native resolution with tiling would be needed; this
   run does not do that, and this is very likely the dominant cause of the gap.
2. Small training set for the FP-reducer (1,263 positive patches from 54
   images) — the reducer may be under-trained relative to more MA-typical
   texture variation than can be represented at this scale.
3. The GT-matching dilation radius (3px, at 512px scale) is itself a design
   choice that affects the measured FROC curve — a different fixed
   connected-component protocol would give different absolute numbers,
   though the qualitative gap vs. literature would likely persist given (1).

## ONNX export
Single input (32×32×3 patch), single 2-class softmax-probability output.
Parity vs PyTorch: max abs diff `0.0` (below float32 display precision).
Fresh-process validation (contract load → real image →
`pipeline.preprocessing.preprocess()` → `pipeline.structure.run_ma_detection()`)
confirmed working end-to-end. (The pre-v1.0 card called a count of 145 on a
demo image "plausible"; at threshold 0.5 most of those were false positives.)

## Known limitations
1. **Resolution mismatch is the primary known limitation** — see gap analysis
   above. A native-resolution, patch-tiled retrain is the main next step
   (docs/RESEARCH_ROADMAP.md).
4. Operating point chosen on its evaluation images (see above).
5. Before v1.0 the app built a new ONNX session for every candidate patch
   (up to ~1,200 per image). v1.0 scores candidates with one cached session;
   MA stage time fell from ~0.9 s to ~0.07 s per image (docs/EVALUATION.md).
2. No cross-check against e-ophtha-MA or other MA-labelled datasets (not
   downloaded).
3. FROC measured against a specific fixed protocol (this script's connected-
   component + dilation choices) — not directly comparable number-for-number
   to other papers' protocols, only qualitatively.

## Artifact paths
- `models/ma_detector/ma_fp_reducer.onnx`
- `models/ma_detector/metadata.json`
- `models/ma_detector/training_history.json`
- `models/ma_detector/_best_checkpoint.pt` — PyTorch training checkpoint (kept, not used at inference)
