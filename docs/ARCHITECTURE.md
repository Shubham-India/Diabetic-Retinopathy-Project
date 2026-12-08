# NETRA-DR v1.0 — Architecture

NETRA-DR is a Python-only research prototype. All inference runs on the CPU with
ONNX Runtime; PyTorch is needed only to retrain (training/). It is not a medical
device and its outputs are not clinical findings.

## 1. Pipeline

```
upload (JPG/PNG)
  │
  ▼  Phase 1  pipeline/quality.py         rule-based plausibility + quality gate
  │           REJECT → stop: no grading, show criterion-specific retake guidance
  ▼           GOOD / BORDERLINE ↓
  preprocessing  pipeline/preprocessing.py  FOV crop → 512×512 (bilinear) → CLAHE on L → float32 [0,1], RGB
  │
  ├─ Phase 2  pipeline/structure.py       vessel U-Net, lesion U-Net (HE/EX/SE), MA top-hat + CNN
  │           "estimated evidence", displayed only
  │
  ├─ Phase 3  pipeline/grading.py         ResNet-50 ICDR 0–4 (224×224, ImageNet norm.) → logits
  │           temperature scaling T = 2.8 (configs/calibration.json)
  │           pipeline/decision.py        quality-aware referral rule → REFER / NO REFER + trigger
  │
  └─ Phase 4  pipeline/explain.py         CAM from the same ONNX run (features × FC weights)
  ▼
pipeline/report.py → dict consumed by app/app.py (Flask UI + /api/grade)
```

`pipeline/report.py::run_full_pipeline` runs the phases, times each one, and turns a
failure in one phase into a labelled error instead of an exception. A missing or
corrupted model makes only its own phase "unavailable"; it never produces a
fabricated result.

## 2. Components

| Phase | Module | Model / rule | Artifact |
|---|---|---|---|
| 1 | quality.py | Hand-set thresholds (no learned model) | models/quality/iqa_thresholds.json |
| 2 | structure.py | Compact U-Net, 1-channel sigmoid | models/vessel_seg/vessel_model.onnx |
| 2 | structure.py | Compact U-Net, 3-channel sigmoid (HE, EX, SE) | models/lesion_seg/lesion_model.onnx |
| 2 | structure.py | Green-channel top-hat candidates + 32×32 CNN, P(MA) ≥ 0.9918 | models/ma_detector/ma_fp_reducer.onnx |
| 3 | grading.py | ResNet-50 (ImageNet init), outputs `logits` [1,5] and `features` [1,2048,7,7] | models/grading/grading_model.onnx |
| 3 | decision.py | Threshold rule (below) | configs/decision_rule.json |
| 4 | explain.py | CAM: FC weight row of the predicted class × last conv features | models/grading/gradcam_fc_weights.npy |

### Quality gate (Phase 1)

Each criterion reports measured value, rule and PASS / BORDERLINE / FAIL. Any FAIL →
REJECT; any BORDERLINE → BORDERLINE; otherwise GOOD.

1. *Plausibility* (rejects non-fundus input): red/green ≥ 1.4 and red/blue ≥ 2.0;
   Laplacian variance ≤ 500 (noise, text and natural photos are far more textured);
   dark corners around the field of view (warning only).
2. *Quality*: field-of-view area, focus (Laplacian variance), near-black and near-white
   fractions, mean brightness.

The "heuristic index" shown in the UI summarises distance from the GOOD thresholds.
It is not a probability. On the IDRiD test split nearly every image is BORDERLINE
because of the focus criterion (Laplacian variance 25–90 at 512 px). See
docs/model_cards/quality.md.

### Quality-aware referral rule (Phase 3)

```
P_ref = P(2) + P(3) + P(4)              calibrated
REFER if P_ref ≥ t(quality)  OR  argmax grade ≥ 2
t(GOOD) = 0.50, t(BORDERLINE) = 0.35;  REJECT never reaches the rule
```

The output carries `trigger` ∈ {probability, predicted_grade, both, none} and a reason
sentence naming the values and threshold, so a REFER for a grade-0 prediction (high
P_ref) is explained. `grade_alone_decision` applies 0.50 to every image for
comparison. MA count, haemorrhage presence and exudate area are logged with the
decision but **do not influence it**; no learned fusion model exists. (Before v1.0 this
was called "decision fusion" and contained an unused logistic-regression branch; the
rule itself is unchanged.)

### Explainability (Phase 4)

The grader ends in global average pooling + one linear layer, so the class activation
map (Zhou et al. 2016) is exact: `CAM_c = Σ_k W[c,k] · F_k`, computed from the same ONNX
run that produced the logits. No gradients are used, so it is CAM, not Grad-CAM; the
weights file keeps its legacy name `gradcam_fc_weights.npy`. `cam_mode`
(`cam_fc_weighted`, class-specific) is passed through to the report and UI. If the
weights file is missing, a class-agnostic channel-mean map is used
(`cam_mode = unweighted_channel_mean`, `is_class_specific = false`) and the UI says so.
The UI labels the map "model attention"; it is not evidence of a lesion.

## 3. Contracts and invariants

* **Model contracts.** Each `models/<stage>/metadata.json` declares input size,
  normalisation, preprocessing, class/mask labels, output format and threshold.
  `pipeline/contract.py` validates the mandatory fields; code never hard-codes them.
  The MA contract must contain `threshold` (no silent default).
* **Colour space.** Images are RGB from loading to display. Overlay functions in
  `structure.py` return RGB uint8 (`VESSEL_COLOR_RGB`, `LESION_COLORS_RGB` = HE red,
  EX yellow, SE blue, `MA_COLOR_RGB`), and the Flask layer encodes them without channel
  conversion. Regression tests check pixel values on synthetic images.
* **Paths.** `pipeline/paths.py::project_path` resolves every relative model/config
  path against the repository root, so the app and scripts work from any working
  directory, including paths with spaces.
* **ONNX sessions.** `pipeline/onnx_session.py::get_session` caches one CPU
  InferenceSession per model file, keyed by resolved path, size and modification time,
  so a replaced or deleted model is never served from the cache. All MA candidate
  patches of an image share one session; CAM reuses the grading session.
* **Web API.** `/api/grade` accepts a multipart `image` upload only. Server file paths
  are refused (400), uploads are checked to be decodable images, and internal error
  messages are not echoed to the client.

## 4. Repository layout

```
app/            Flask app, template, CSS
pipeline/       inference code (imported by the app)
models/         ONNX artifacts + metadata.json contracts; PyTorch checkpoints (*.pt, training only)
configs/        preprocessing, calibration, referral-rule thresholds
training/       training and evaluation scripts (never imported by the app)
scripts/        smoke test, latency benchmark, synthetic demo generator
data/demo/      bundled demo images (IDRiD CC-BY-4.0 + one synthetic image)
data/splits/    training/validation split lists
data/raw/       local datasets (not tracked)
docs/           this file, evaluation, reproducibility, roadmap, model/dataset cards
tests/          pytest suite
```
