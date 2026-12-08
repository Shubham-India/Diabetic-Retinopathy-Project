# NETRA-DR v1.0

**A reproducible, explainable AI-based research prototype for diabetic retinopathy screening.**

> **Research prototype only.** NETRA-DR is not a medical device, has not been
> clinically validated or approved by any regulator, and must not be used to make
> decisions about patients. Its outputs are experimental model behaviour.

## 1. What it does

NETRA-DR takes a colour fundus photograph and, entirely offline on a CPU:

1. checks that the image is a plausible colour fundus photograph of usable quality,
   and stops with specific retake guidance if not;
2. segments retinal vessels and estimates haemorrhages, hard and soft exudates and
   microaneurysms (displayed as estimated evidence);
3. predicts the ICDR diabetic retinopathy grade (0–4) with a ResNet-50 and
   temperature-scaled probabilities;
4. shows a class activation map (CAM) of where the grading network's evidence is
   concentrated;
5. applies a transparent, quality-aware referral rule (REFER / NO REFER) and states
   which condition triggered it.

Everything is Python. Inference uses ONNX Runtime on the CPU; PyTorch is only needed
to retrain.

## 2. Screenshots

| Graded case (IDRiD, label grade 2) | Rejected input (not a fundus photograph) |
|---|---|
| ![graded case](docs/screenshots/02_demo_grade2.jpg) | ![rejected input](docs/screenshots/05_demo_not_fundus.jpg) |

More in [`docs/screenshots/`](docs/screenshots/) (captured from the running app in
headless Chrome on Linux).

## 3. Quick start

Python 3.13 is recommended for new installations. The launchers accept Python
3.10–3.13, but only 3.13 has been verified (3.13.5 on Windows 11, 3.13.18 on Linux;
see [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) §2). Internet is needed
only for the first dependency install; inference then runs offline on the CPU.

```bat
:: Windows (verified on Windows 11, Python 3.13.5) - double-click run_demo.bat, or:
cd /d "C:\path\to\NETRA-DR"
run_demo.bat
```

```bash
bash run_demo.sh          # Linux / macOS (verified on Linux)
```

The launcher creates `.venv`, installs the pinned dependencies, checks the model
files against their SHA-256 values, and starts the app at **http://127.0.0.1:5000**.
Manual equivalent:

```bash
python -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/smoke_test.py      # optional full self-check
.venv/bin/python app/app.py
```

On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`. If your default
Python is not 3.13, run `set PYTHON=py -3.13` before `run_demo.bat`.

The app works from any working directory.

## 4. Demo cases

Five bundled images (buttons on the start page), selected by a fixed rule, not by
outcome ([`data/demo/README.md`](data/demo/README.md)):

| Demo | Label | What happens |
|---|---|---|
| IDRiD grade 0 | 0 | GOOD quality, grade 0, NO REFER |
| IDRiD grade 2 | 2 | grade **4** predicted (over-graded), REFER |
| IDRiD grade 4 | 4 | grade **0** predicted, but REFER because P(grade ≥ 2) = 0.54 ≥ 0.35 |
| IDRiD low focus | 4 | REJECT (focus); not graded |
| Not a fundus image | — | REJECT (not a plausible fundus photograph) |

## 5. Pipeline

| Phase | What | How |
|---|---|---|
| 1 | Plausibility & quality gate | hand-set rules on colour ratios, texture, field of view, focus, exposure |
| — | Preprocessing | FOV crop → 512×512 → CLAHE → [0,1] |
| 2 | Estimated evidence | vessel U-Net; lesion U-Net (HE/EX/SE); MA top-hat + CNN at 1 false positive/image |
| 3 | Grading + referral | ResNet-50 → temperature scaling (T = 2.8) → quality-aware referral rule |
| 4 | Model attention | exact CAM from the grader's final layer |

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**Referral rule.** REFER if calibrated P(grade ≥ 2) ≥ 0.50 (GOOD quality) or ≥ 0.35
(BORDERLINE quality), or if the predicted grade is ≥ 2. Rejected images never get a
referral output. Lesion measurements are shown but do not affect the rule.

## 6. Results (summary)

### 6.1 v1.0 pipeline (primary results)

Released v1.0 pipeline on the IDRiD grading test split (103 images; Porwal et al. 2018),
images passing the quality gate. The outputs are bit-identical on Windows 11 and
Linux (`docs/evaluation/v1_pipeline_run_{windows,linux}_metrics.json`). Full tables,
95% confidence intervals and caveats: [`docs/EVALUATION.md`](docs/EVALUATION.md) §3.

| | All 103 (99 gradable) | Excluding duplicate IDRiD_064 (98 gradable) |
|---|---|---|
| QWK (5-class) | 0.714 | 0.716 |
| ROC-AUC, P(grade ≥ 2) | 0.912 | 0.914 |
| Grade-alone sensitivity / specificity | 0.871 / 0.757 | 0.869 / 0.757 |
| Quality-aware rule sensitivity / specificity | 0.919 / 0.622 | 0.918 / 0.622 |

The IDRiD test split is not a fully independent external test set: one test image
duplicates a training image (see below). Specificity is estimated from only 37
non-referable images (grade-alone 95% CI ≈ 0.60–0.87).

### 6.2 Historical (pre-v1.0) results

The original Windows run with the pre-v1.0 code, re-analysed with
`training/evaluate_idrid_test.py` (`docs/evaluation/original_run_reanalysed_metrics.json`),
gave QWK 0.713 / 0.714 and grade-alone specificity 0.784 (95% CI ≈ 0.63–0.89). All
other figures match the v1.0 run. The specificity differs by one image that sits
exactly at the 0.50 decision boundary (docs/EVALUATION.md §3.5). These figures are
kept for traceability. They are not the current results.

**Important:** one test image (IDRiD_064) is a byte-identical copy of a training image
with a different label, and an earlier claim that ~92% of test images were
near-duplicates has been withdrawn as a measurement artefact. Internal validation
figures (QWK 0.888) are optimistic because the same split was used for model
selection and calibration.

## 7. Intended use and non-use

Intended: research, teaching and demonstration of an explainable, quality-aware
screening pipeline on public data. Not intended: any clinical, diagnostic or
screening use on real patients; use with non-fundus images; use as evidence of
clinical performance.

## 8. Key limitations

* Evaluated on ~100 images from one public dataset; no independent external test.
* Quality-gate thresholds are heuristic; nearly all IDRiD images are BORDERLINE.
* Microaneurysm detection finds about 1 in 6 annotated microaneurysms at the
  operating point used; lesion Dice is modest (HE 0.36, EX 0.60, SE 0.25).
* The CAM has not been compared with lesion annotations.
* Single model, no uncertainty estimate.

Full list: model cards and [`docs/EVALUATION.md`](docs/EVALUATION.md).

## 9. Web API

`POST /api/grade` with a multipart field `image` (JPG/PNG) returns JSON with quality
criteria and retake guidance, grade, calibrated probabilities, referral output with
trigger, estimated lesion measurements and `cam_mode`. Server file paths are not
accepted. `GET /api/status` reports model readiness.

## 10. Testing

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest              # 187 tests (pass on Windows 11 and Linux)
.venv/bin/python scripts/smoke_test.py  # post-install check, exits non-zero on failure
```

## 11. Reproducibility

Pinned dependencies, artifact checksums, verified vs unverified commands and platform
notes: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## 12. Models

| Model | Card |
|---|---|
| Plausibility & quality gate (rule-based) | [`docs/model_cards/quality.md`](docs/model_cards/quality.md) |
| Vessel U-Net (DRIVE) | [`docs/model_cards/vessel_seg.md`](docs/model_cards/vessel_seg.md) |
| Lesion U-Net (IDRiD) | [`docs/model_cards/lesion_seg.md`](docs/model_cards/lesion_seg.md) |
| MA detector (IDRiD) | [`docs/model_cards/ma_detector.md`](docs/model_cards/ma_detector.md) |
| DR grading ResNet-50 (APTOS 2019 + IDRiD) | [`docs/model_cards/grading.md`](docs/model_cards/grading.md) |

Model weights are unchanged from the pre-v1.0 version. PyTorch training checkpoints
(`models/*/_best_checkpoint.pt`) are kept for retraining and are not used at inference.

## 13. Datasets and licensing

| Dataset | Licence | In this repository |
|---|---|---|
| IDRiD | CC BY 4.0 | 4 unmodified test images (demo) + 1 test fixture, with attribution |
| APTOS 2019 (Kaggle) | redistribution not confirmed | image IDs only |
| DRIVE | research use after registration | nothing |

Details and provenance: [`docs/dataset_cards/DATASET_CARD.md`](docs/dataset_cards/DATASET_CARD.md).
Files removed in v1.0 for licensing reasons still exist in earlier Git commits.

## 14. Retraining (optional)

```bash
pip install -r training/requirements-train.txt
python training/prepare_grading_splits.py --val-fraction 0.15
python training/train_grading.py --epochs 25 --backbone resnet50
python training/train_vessel.py --epochs 150
python training/train_lesion.py --epochs 150
python training/train_ma_detector.py --epochs 30
```

Retraining needs the datasets under `data/raw/` and an NVIDIA GPU; it overwrites the
released artifacts. It was not re-run for v1.0.

## 15. Repository layout

```
app/        Flask web app            pipeline/   inference code
models/     ONNX models + contracts  configs/    preprocessing, calibration, referral thresholds
training/   training & evaluation    scripts/    smoke test, benchmark, demo generator
data/demo/  demo images              docs/       architecture, evaluation, reproducibility, cards
tests/      pytest suite
```

## 16. What changed in v1.0

Colour-correct overlays, a validated MA operating point, ONNX session reuse (≈2×
faster), a fundus plausibility check, honest quality-gate output, accurate CAM naming,
a documented referral rule, a safer upload API, working-directory-independent paths,
licence-clean demo images, pinned dependencies, and corrected evaluation documents.
Record: [`docs/RELEASE_RECORD_v1.0.md`](docs/RELEASE_RECORD_v1.0.md). Future work:
[`docs/RESEARCH_ROADMAP.md`](docs/RESEARCH_ROADMAP.md).

## 17. Acknowledgements and citation

Data: IDRiD (Porwal P. et al., *Data* 3(3):25, 2018, CC BY 4.0), APTOS 2019 Blindness
Detection (Kaggle), DRIVE (Staal J. et al., *IEEE TMI* 23(4):501–509, 2004). Method
references: He et al. 2016 (ResNet), Zhou et al. 2016 (CAM), Guo et al. 2017
(temperature scaling), Ronneberger et al. 2015 (U-Net).

No licence file has been chosen for the NETRA-DR code itself yet; until one is added,
all rights are reserved by the authors.
