# NETRA-DR v1.0 — Reproducibility

## 1. Verification status

| Item | Status | Where |
|---|---|---|
| Fresh install from the tracked files into a new venv (Python 3.13.18, Linux x86-64, path containing spaces) | **Verified** | Linux container, `pip install -r requirements-dev.txt` |
| `python scripts/smoke_test.py` (6 checks) | **Verified** (Linux), exit 0; exits 1 when an artifact is missing or altered | same |
| `python -m pytest` — 187 tests | **Verified** (Linux), 187 passed | same |
| `bash run_demo.sh` → venv creation, install, artifact check, server on 127.0.0.1:5000, upload via `/api/grade` | **Verified** (Linux) | same |
| UI rendering of all demo cases (headless Chrome, screenshots in docs/screenshots/) | **Verified** (Linux, Chrome 158) | same |
| Clean Windows copy (136 release files, path with spaces, no datasets, no existing venv) | **Verified** | Windows 11 Home 10.0.26300, AMD Ryzen 5 8645HS (6C/12T), 15.2 GB RAM, Python 3.13.5 |
| `run_demo.bat` first run, started from another directory: version check → .venv → pinned install (≈40 s) → artifact check → HTTP 200 at 57.5 s | **Verified** (Windows) | same |
| `run_demo.bat` second run reuses .venv, HTTP 200 at 3.2 s | **Verified** (Windows) | same |
| Launcher failure handling: missing interpreter, Python 3.14, unsatisfiable requirement → clear error, exit 1, app not started | **Verified** (Windows) | same |
| Smoke test (6/6) and full test suite (**187 passed**, 33.4 s) | **Verified** (Windows) | same |
| Offline inference after install (invalid proxy + socket audit hook: no network connection attempted; adapter not physically disconnected) | **Verified** (Windows) | same |
| All 5 demo cases, file upload, `/api/grade`, print output in Microsoft Edge 158 | **Verified** (Windows, screenshots inspected) | same |
| IDRiD test split (103 images) with v1.0 code | **Verified**: bit-identical to Linux | same |
| macOS | **Not verified** | — |
| Retraining any model | **Not attempted** (out of scope; weights unchanged) | — |

## 2. Environment

* Python: **3.13 is recommended for new installations.**

  | Python | Status | Evidence |
  |---|---|---|
  | 3.13 | **Verified**: 3.13.5 (Windows 11), 3.13.18 (Linux x86-64) | §1 above; docs/RELEASE_RECORD_v1.0.md |
  | 3.10–3.12 | Accepted by `run_demo.sh` / `run_demo.bat`; **not verified** | launcher version check only |
  | 3.14 and later, ≤ 3.9 | **Not supported**: the launchers stop with an error (3.14 rejection verified on Windows) | §1 above |
* Runtime (`requirements.txt`, pinned): numpy 2.5.5, opencv-python-headless 5.1.0.95,
  Pillow 13.0.0, onnxruntime 1.32.0, Flask 3.1.3, Werkzeug 3.1.9, Jinja2 3.1.6.
* Tests (`requirements-dev.txt`): + pytest 9.2.0.
* Training (`training/requirements-train.txt`): PyTorch etc. Not needed for inference.
* CPU only. No GPU or network access is needed at run time.

## 3. Commands

```bash
# Linux / macOS
bash run_demo.sh                        # creates .venv, installs, checks artifacts, serves http://127.0.0.1:5000
.venv/bin/python scripts/smoke_test.py  # full post-install check
.venv/bin/python -m pip install -r requirements-dev.txt && .venv/bin/python -m pytest

# Windows (verified on Windows 11)
run_demo.bat
.venv\Scripts\python scripts\smoke_test.py
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

Evaluation and benchmark commands: docs/EVALUATION.md §7 and
`scripts/benchmark_latency.py` (needs a second checkout of the comparison commit).
The IDRiD and DRIVE datasets are not included; place them under `data/raw/` as listed in
docs/dataset_cards/DATASET_CARD.md.

## 4. Artifact checksums (SHA-256)

Inference artifacts (checked by `scripts/smoke_test.py`), unchanged from the pre-v1.0
release:

| File | SHA-256 |
|---|---|
| models/grading/grading_model.onnx | 2321f34c75cf33ed8738c0cf9a5e469cfebecede5369f767871fcd04bdcd6a7a |
| models/grading/gradcam_fc_weights.npy | 9fbfa0fd5677d3f5e59067c58daca0a5a104f26e10189a246281e3ae3646bbc5 |
| models/lesion_seg/lesion_model.onnx | 90ece72413848bac78b8a8797a23ef336f86b7a3859d59cea59b9aebe4697003 |
| models/ma_detector/ma_fp_reducer.onnx | 6482eb3226e9f4c243d407ae3428f536d21cd27b45805b2d5c009ddfeeb4537b |
| models/vessel_seg/vessel_model.onnx | c9257fa9d49602f0ff1f7770075db9068d2633c2e576eaf5e0ba92275d8074da |

PyTorch training checkpoints (kept in the repository, not used at inference):

| File | SHA-256 |
|---|---|
| models/grading/_best_checkpoint.pt | 9daf4819fa81f74f438ca9f7e074138944670e898710f3529de893a31114cc2e |
| models/lesion_seg/_best_checkpoint.pt | 68eb02a7a86a86c8cad63b4f8d68005e600b46e38174fa8918f7f9a4132fc084 |
| models/ma_detector/_best_checkpoint.pt | 48645a40d8d61e5dbcb3f1e2405c098ec314647935269edf42d512214eea3ab2 |
| models/vessel_seg/_best_checkpoint.pt | 27a1b0edf821fd41533266fb5483be4d67bdcccc23fd4c0d24e1edc091ee33d1 |

Demo images (identical to the IDRiD originals):

| File | IDRiD source | SHA-256 |
|---|---|---|
| data/demo/idrid_test_090_grade0.jpg (= tests/fixtures/sample_fundus.jpg) | IDRiD_090.jpg | d2cf3460aeae65cfba63c3c1421d447250d1c838f919addaba87423cb50bd489 |
| data/demo/idrid_test_008_grade2.jpg | IDRiD_008.jpg | cc78a7f8b78c6f16e0dfe0cd3c621033f2acc18459712e2892fc1d2d1c5669ac |
| data/demo/idrid_test_003_grade4.jpg | IDRiD_003.jpg | 12814a53de19536e5137631b8c9d250e06f354da846ff447091d425b6ac67b3b |
| data/demo/idrid_test_001_grade4_lowfocus.jpg | IDRiD_001.jpg | 59e7d08b451d8ce4d53e964b5f9a186e7922b249cd912a74eb4783ea005fad3e |

## 5. Determinism and platform differences

Inference is deterministic. With the pinned dependencies, Windows 11 and Linux produce
**bit-identical** raw and calibrated probabilities, quality labels, grades and referral
outputs on all 103 IDRiD test images (identical decoded-image and preprocessed-array
hashes for the boundary cases IDRiD_070 and IDRiD_091). The pre-v1.0 Windows records
differ from both by up to 0.034 in calibrated probability; that run's environment no
longer exists, so its cause (decoder, library versions or earlier code) cannot be
determined. See docs/EVALUATION.md §3.5.

`onnxruntime` on Windows also lists `AzureExecutionProvider` as available; NETRA-DR
requests `CPUExecutionProvider` only.
