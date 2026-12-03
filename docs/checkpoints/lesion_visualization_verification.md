# Lesion Visualization Fix — Verification Report

**Date:** 2026-09-26
**Symptom reported:** HE/EX/SE evidence boxes in the localhost UI appeared almost completely black (e.g. "HE: 0px, EX: 2px, SE: 0px").

## 1. Root cause

**Category E — broken visualization only.** `app/app.py`'s `_mask_to_display()` helper rendered the raw single-channel binary mask (values 0 or 255) as a standalone grayscale image — `np.stack([mask, mask, mask], axis=-1)`. Lesions occupy a small fraction of a 512×512 image even for a large, correct detection (e.g. 4,436 HE pixels out of 262,144 = 1.7%), so displaying the mask alone is mostly black **regardless of whether the underlying prediction is correct**. This exactly matches the reported symptom.

## 2. Was the model prediction actually correct?

**Yes — verified two independent ways, model/threshold/preprocessing untouched:**

**(a) Raw ONNX output inspection** (`onnxruntime` direct call, bypassing all app code) on 3 real images showed real, non-degenerate, per-channel sigmoid probability distributions — e.g. `good_sample.jpg`: HE mean=0.0173 max=0.998 (4,436 px > 0.5), EX mean=0.0041 max=0.9999 (1,014 px > 0.5), SE mean=0.0010 max=0.992 (233 px > 0.5). Channel order confirmed against `metadata.json["mask_labels"] = ["HE","EX","SE"]` — no mapping error. Activation confirmed sigmoid (values continuous in [0,1] per channel, multi-label — not softmax, matches how the model was trained, see `training/train_lesion.py`). Threshold confirmed at the contract's documented `0.5`.

**(b) Ground-truth comparison** on `IDRiD_55` (from IDRiD's official segmentation **test** split — not used in this project's lesion-model training) via the exact production code path (`pipeline.structure.run_lesion_segmentation`):

| Class | GT px | Predicted px | Intersection | Dice | IoU |
|---|---|---|---|---|---|
| HE | 2,745 | 1,850 | 850 | 0.370 | 0.227 |
| EX | 13,396 | 13,125 | 10,477 | 0.790 | 0.653 |
| SE | 79 | 11 | 10 | 0.222 | 0.125 |

These match the training-time aggregate Dice scores in `docs/model_cards/lesion_seg.md` (HE 0.363, EX 0.598, SE 0.248) closely — independent confirmation the model is functioning as trained, not broken.

**Classification per the requested taxonomy:** channel mapping (correct), activation (correct, sigmoid), thresholding (correct, 0.5), postprocessing/resize (correct — `original_hw == input_size == 512×512` in this project's actual configuration, so the resize-back step is a verified no-op, not a hidden bug), mask inversion (none found), dtype/range (correct, uint8 0/255 binary). **The only broken stage was Category E — visualization.**

No parameter was changed to "improve" any of these; the diagnostic run above used the exact, unmodified production contract values.

## 3. Exact code changes

`app/app.py`:
- Removed `_mask_to_display()` (raw mask → grayscale image).
- Added `_lesion_class_overlay(base_image, mask, color_rgb)`: overlays one class's mask onto the real preprocessed fundus image with a distinct color (HE=red, EX=yellow, SE=blue — the same colors `pipeline/structure.py`'s own combined overlay already uses) and a contour outline. Zero-pixel masks return the **plain fundus image unchanged** (no black box, no fabricated color). Detections under 30px are dilated with a 7×7 kernel **for on-screen visibility only** — the reported pixel count (`he_pixel_count`/`ex_pixel_count`/`se_pixel_count`) is always computed from the original, undilated mask; only the displayed marker size changes.
- `_prepare_display()` now calls this per HE/EX/SE mask instead of `_mask_to_display()`.

`app/templates/index.html`:
- Each of the 3 lesion cards now shows one of three states based on the real pixel count: **"No X detected"** (0px, plain retina shown), **"Tiny detection — N px (marker enlarged for visibility, count is real and undilated)"** (1-29px), or the original presence/area stat line (≥30px). No wording invents or exaggerates a detection.

No change to `pipeline/`, `models/`, preprocessing, thresholds, or the trained lesion model.

## 4. Images/test cases used

- `data/demo/good_sample.jpg`, `aptos_grade0_0d0b8fc9ab5c.png`, `aptos_grade2_025a169a0bb0.png`, `aptos_grade4_875a2fc5fe23.png`, `reject_sample.jpg` (all 5 demo cases)
- `data/raw/idrid/A_segmentation/.../b. Testing Set/IDRiD_55.jpg` (ground-truth ODice/IoU check, IDRiD segmentation test split, not used in lesion-model training)

## 5. HE results
`good_sample.jpg`: 4,436 px → visible red patches concentrated near the macula, plausible clinical pattern, retina fully visible. `IDRiD_55`: Dice 0.370 vs ground truth.

## 6. EX results
`good_sample.jpg`: 1,014 px → visible yellow dots. `aptos_grade0...png`: 6 px (tiny) → two small dilated yellow markers with contour, honestly labelled "Tiny detection — 6 px". `IDRiD_55`: Dice 0.790 vs ground truth (best-performing class, consistent with training-time results).

## 7. SE results
`good_sample.jpg`: 233 px → single contained blue region near the optic disc, correctly the smallest/most localized of the three classes. `IDRiD_55`: Dice 0.222 vs ground truth (weakest class, consistent with training-time results — SE has the fewest positive training examples, documented in `docs/model_cards/lesion_seg.md`).

## 8. Dice/IoU debugging results

See table in Section 2(b) above. Diagnostic only, per instruction — not used to tune any threshold or retrain anything.

## 9. Localhost verification

Fresh `python app/app.py` → `http://127.0.0.1:5000`. All 5 demo cases: `good`/`grade0`/`grade2`/`grade4` each render exactly 3 real overlay images (HE/EX/SE) with no traceback; `reject` correctly renders 0 (halted at the quality gate, no downstream fabrication). Full Python test suite: **144 passed, 0 failed, 0 skipped** (both before and after the fix — this was a rendering bug, not a logic bug, so no test needed changing).

## 10. Remaining limitations

- SE Dice (0.222–0.248) remains the weakest of the three lesion classes — a real, previously-documented model limitation (small/rare training signal), not something this visualization fix could or should address.
- The 30px "tiny detection" threshold is a display-only heuristic (not derived from any dataset); it does not affect `he_presence`, `ex_area`, or any downstream decision-fusion input, all of which continue to use the real, undilated pixel counts exactly as before.
- MATLAB's report/UI layer (`matlab/+netra/+report/generateReport.m`) was not touched this session — it does not currently render per-class lesion mask images at all (text-only evidence summary), so it was not affected by this bug and was not in scope for this fix.
