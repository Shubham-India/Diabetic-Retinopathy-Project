# Model Card — DR Severity Grading (ICDR 0–4)

Source of truth: `models/grading/metadata.json` and `models/grading/training_history.json`.
The weights are unchanged in v1.0 (SHA-256 in docs/REPRODUCIBILITY.md); only this card
was corrected. Research prototype — not a medical device, not validated for clinical use.

## Architecture (current — v2.0.0)

- **ResNet-50, ImageNet-pretrained** (`torchvision.models.ResNet50_Weights.IMAGENET1K_V2`),
  as planned in the original project design.
- Body (conv1…layer4) → global average pool → single `Linear(2048, 5)` head.
  This GAP→FC structure makes the class activation mapping in
  `pipeline/explain.py` **exact** (Zhou et al. 2016 CAM), not an approximation:
  the FC layer's weight row for the predicted class is exported alongside the
  model (`gradcam_fc_weights.npy`, shape `(5, 2048)`) and used directly against
  the last conv block's feature map — no backward pass needed at inference.
- Trained on **GPU** (NVIDIA RTX 3050 Laptop, 6GB, CUDA 12.6) — see
  "Environment history" below for why this took two attempts.

## Environment history (why there was an earlier ResNet-18-from-scratch version)

An earlier session attempt trained ResNet-18 from scratch on CPU, because at
that time this machine had CPU-only PyTorch and no verified CUDA path. That
model was explicitly superseded, never shipped as final, and its checkpoint
was discarded before this run. The CUDA environment was then verified
end-to-end (`torch 2.14.0+cu126`, `torch.cuda.is_available()==True`,
`RTX 3050 6GB`, live GPU tensor test) before this ResNet-50 run — see
`docs/env_snapshots/` for the before/after package snapshots.

## Data

- **Combined split** (`training/prepare_grading_splits.py`): APTOS 2019
  (3,662 images) + IDRiD grading-**train** (413 images) = 4,075
  images. **DDR excluded** (not downloaded, per instruction). **IDRiD
  grading-test (103 images) excluded — that is the project's held-out external
  test split** and was not read by the split script or this training run.
  However, one IDRiD test image is a byte-identical copy of an IDRiD training
  image (test IDRiD_064 = train IDRiD_118, with different labels); see
  docs/EVALUATION.md.
- Cross-dataset near-duplicate check (average-hash, Hamming ≤ 4): 4,075 images
  → 1,647 dedup groups, 0 groups span both datasets. Every dedup group kept
  entirely in one split. Caveat (v1.0 audit): this 16×16 average hash is weakly
  discriminative on fundus photographs, so groups mix unrelated images and the
  check is not evidence of independence. IDRiD-train itself contains 5 exact
  duplicate pairs, 2 of them with conflicting labels (021/391: grades 1/2;
  028/327: grades 4/3).
- Split: **3,741 train / 334 val** (image-level — neither Kaggle's nor
  IDRiD's grading CSV exposes a patient/exam id; documented limitation, not
  claimed as patient-level). See `data/splits/grading_dedup_report.json`.
- Preprocessing: every image passes through `pipeline.preprocessing.preprocess()`
  (FOV crop → resize 512×512 → CLAHE → normalize) — **the exact function the
  live app calls at inference** — via `training/preprocessing_cache.py`, then
  resized to 224×224 and ImageNet-normalized for the model. This fixes a real
  train/serve mismatch bug in the previous version of this script (which used
  raw PIL resize with no FOV crop or CLAHE).

## Training

- Optimizer: AdamW, lr=3e-4, weight_decay=1e-4, cosine annealing schedule.
- Loss: class-weighted cross-entropy (inverse frequency: `[0.41, 2.27, 0.73, 3.24, 2.45]`
  for classes 0–4 — grade 0 is ~49% of the combined train set, grade 3 ~6%).
- Batch size: **48**, chosen empirically (`find_safe_batch_size()` — tried 64
  first, fit at 5.70GB peak, backed off one safety step to 48 for a 6GB card
  rather than run a multi-hour job at 95% VRAM).
- Mixed precision: not used for the shipped run (`--amp` flag exists and is
  validated-before-use if enabled; this run used fp32 and still trained a full
  epoch in ~60s, so AMP wasn't necessary).
- Seed: 42. Augmentation: horizontal/vertical flip, ±25° rotation, mild
  brightness/contrast jitter — no blur/heavy noise (would erase
  microaneurysm-scale signal relevant to the wider pipeline).
- Early stopping: patience=6 on validation QWK. **Stopped at epoch 27** (best
  at epoch 21); 30 epochs configured, 90-minute time budget configured but not
  needed. **Total training time: 27.3 minutes.**
- GPU smoke test (forward+backward+optimizer step+checkpoint write, real data,
  real pretrained weights) run and passed before the timed run.

## Results — internal validation split only (334 images)

These numbers are **optimistic**: the same 334-image split was used to choose
the checkpoint (early stopping on QWK), to fit the calibration temperature, and
to report these metrics. Only 8 of the 334 images are from IDRiD. The IDRiD
test-split results (docs/EVALUATION.md) are lower and are the better estimate.

| Metric | Value |
|---|---|
| QWK | **0.888** |
| Referable (Grade≥2) sensitivity | **89.4%** |
| Referable (Grade≥2) specificity | **89.0%** |
| Macro F1 | 0.715 |

Per-class sensitivity / specificity (support = validation count):

| Grade | Sensitivity | Specificity | Support |
|---|---|---|---|
| 0 (No DR) | 88.4% | 98.7% | 95 |
| 1 (Mild) | 70.0% | 89.8% | 60 |
| 2 (Moderate) | 77.1% | 86.0% | 105 |
| 3 (Severe) | 50.0% | 97.3% | 36 |
| 4 (Proliferative) | 68.4% | 95.9% | 38 |

Confusion matrix (rows=true, cols=predicted, order 0–4):
```
[[84 11  0  0  0]
 [ 1 42 17  0  0]
 [ 2 16 81  4  2]
 [ 0  0  8 18 10]
 [ 0  1  7  4 26]]
```
Grade 3 has the weakest per-class sensitivity (50%, n=36) — most Grade-3
errors are predicted as Grade 4 (10/36) or Grade 2 (8/36), i.e. adjacent-grade
confusion, which is the expected failure mode for ordinal grading and is
why the **referable (Grade≥2) binary output**, which does not distinguish
2 vs 3 vs 4, is the main reported figure.

## Calibration (temperature scaling, fit on the same validation split)

| | Before | After (T=2.80) |
|---|---|---|
| NLL | 1.167 | 0.720 |
| ECE | 0.166 | **0.046** |
| Brier | 0.420 | 0.374 |

All three metrics improve after calibration — the model was meaningfully
overconfident (T=2.8 is a substantial softening), consistent with training a
high-capacity pretrained backbone on ~3.7k images.

## ONNX export

- Two outputs: `logits` (5,) and `features` (2048×7×7, last conv block —
  consumed by `pipeline/explain.py` for exact CAM).
- Parity check (same input, PyTorch vs onnxruntime): logits max abs diff
  `4.5e-7`, features max abs diff `1.5e-5` — effectively exact (float32
  precision limit).
- Fresh-process validation (contract load → real image → `pipeline.preprocessing.preprocess()`
  → `pipeline.grading.run_grading()` → `pipeline.grading.apply_calibration()` →
  `pipeline.explain.run_cam()` (named `run_gradcam()` before v1.0)) confirmed working end-to-end, CAM mode
  `cam_fc_weighted` (exact, class-specific — not the degraded fallback).

## Known limitations

1. **IDRiD test split results** (docs/EVALUATION.md): 99 of 103 images gradable;
   QWK 0.713, ROC-AUC 0.912, grade-alone referral sensitivity 0.871 /
   specificity 0.784 (historical Windows run). Excluding the duplicated image
   IDRiD_064 changes these by at most 0.002. An earlier version of this card
   stated that ~92% of test images were near-duplicates of training images; that
   claim came from a perceptual hash that also matches 27% of random image pairs
   and is withdrawn. One exact duplicate is confirmed; other forms of overlap
   (same patient, different visit) cannot be ruled out with the data available.
2. Validation-split metrics above are optimistic (selection, calibration and
   reporting on one split).
3. Grade 1 and Grade 3 have the lowest per-class sensitivity (70%, 50%).
4. The referral output is a quality-aware threshold rule on the calibrated
   probabilities (see docs/ARCHITECTURE.md). No learned combination of lesion
   evidence and grade exists; lesion measurements are displayed but not used.
5. Single model; no ensemble or uncertainty estimate.
6. Image-level, not patient-level, split (neither source CSV exposes a
   patient/exam id).
7. Small train/serve difference: training resized 512→224 with PIL (antialiased),
   inference uses OpenCV bilinear. Not corrected in v1.0 (it would change
   predictions); listed in docs/RESEARCH_ROADMAP.md.
8. Outputs differ slightly between platforms (max calibrated-probability
   difference 0.034 between the Windows and Linux runs on the IDRiD test split,
   which changed one grade-alone referral and one predicted grade).

## Artifact paths

- `models/grading/grading_model.onnx` — inference artifact
- `models/grading/gradcam_fc_weights.npy` — CAM weight matrix (legacy file name; the
  method is CAM, not Grad-CAM)
- `models/grading/metadata.json` — model contract
- `models/grading/training_history.json` — full per-epoch log + run args
- `models/grading/_best_checkpoint.pt` — PyTorch training checkpoint (kept, not used at inference)
- `configs/calibration.json` — fitted temperature scaling

Future work is tracked in docs/RESEARCH_ROADMAP.md.
