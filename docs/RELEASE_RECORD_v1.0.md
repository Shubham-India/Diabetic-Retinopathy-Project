# NETRA-DR v1.0 — Release record

Baseline: branch `shubham`, commit `e107d01` (pre-v1.0). This file is the single
implementation record for v1.0; evaluation detail is in docs/EVALUATION.md.
No model was retrained; all ONNX, `.npy` and `.pt` files are byte-identical to the
baseline (docs/REPRODUCIBILITY.md §4). No Git history was rewritten.

Repository status: the v1.0 changes are committed on branch `shubham` as nine
Conventional Commits (`6956792` … `abaa452`) on top of `e107d01`, and pushed to
`origin/shubham`. A follow-up commit aligning this documentation with the verification
records exists locally and has not been pushed. Nothing has been merged into `main` or
published as a release.

## Behaviour changes a user will notice

| Area | Before | v1.0 |
|---|---|---|
| Overlays | red/blue swapped (retina drawn blue; haemorrhages blue, soft exudates red) | RGB throughout; HE red, EX yellow, SE blue, vessels green |
| MA count | P(MA) ≥ 0.5 → ~35 false detections/image (e.g. 109 on a grade-4 image) | documented 1 FP/image point (0.9918); typically 0–5, labelled "estimated" |
| Non-fundus input | noise/photos often GOOD and graded | rejected before grading with a specific reason |
| Quality output | three "probabilities" derived from the label | per-criterion measured value, rule, status and retake instruction |
| Referral output | called "decision fusion"; reason text could contradict the trigger | "quality-aware referral rule" with `trigger` and accurate reason |
| Explainability | labelled Grad-CAM; `cam_mode` dropped before the UI | labelled CAM; `cam_mode` shown |
| API | `/api/grade` accepted a JSON server path | multipart upload only; 400 for paths; no internal errors echoed |
| Start-up | only worked from the repository root | works from any directory |
| Speed | 2.66 s/image warm (Linux) | 1.24 s/image warm; identical masks and probabilities |
| Demo images | 3 APTOS + 2 unknown-source images | 4 IDRiD (CC BY 4.0) + 1 synthetic |
| Printed report | dark boxes / unreadable text when "background graphics" printing is on | print stylesheet forces light boxes and dark text (CSS only) |

Unchanged on purpose: preprocessing, all model weights, calibration (T = 2.8),
referral thresholds (0.50 / 0.35) and the referral decision itself, the existing
quality thresholds.

## Audit items

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Evaluation claims; duplicate analysis | **Done** | docs/EVALUATION.md §2–3: 103 and 102-image results, withdrawn 92% claim, platform differences; `training/evaluate_idrid_test.py`; corrected cards, metadata note, historical-record notes |
| 2 | BGR/RGB overlays | **Done** | `structure.py` RGB colour constants; tests check pixel values and that masks are unchanged |
| 3 | MA operating point | **Done** (operating point chosen on its own FROC data; caveat documented) | `models/ma_detector/metadata.json` `operating_point`; `training/evaluate_ma_froc.py` reproduces FROC exactly; boundary tests |
| 4 | Non-retinal input; fake quality probabilities | **Done** (heuristic, not validated on independent data) | 12/12 negatives rejected; no colour-fundus label changes; docs/model_cards/quality.md |
| 5 | Working-directory-dependent paths | **Done** | `pipeline/paths.py`; subprocess test from a directory with spaces |
| 6 | Launchers | **Done** (verified on Windows 11 and Linux) | `run_demo.sh`, `run_demo.bat`: .venv, version check, stop on failure, artifact check |
| 7 | MATLAB/Simulink/SIH on active surfaces | **Done** | removed `matlab/`, SIH planning docs, Simulink UI card/CSS, MATLAB error strings, MATLAB `.gitattributes` rules |
| 8 | Licensing / attribution | **Done**, with a history caveat | APTOS and unknown-source images removed; IDRiD attribution in UI footer, README, demo README, dataset card. Removed files remain in Git history |
| 9 | CAM naming / `cam_mode` | **Done** | `run_cam`, report and UI carry `cam_mode`, `is_class_specific` |
| 10 | Referral rule naming and reason text | **Done** | `pipeline/decision.py`; 14 unit tests incl. argmax-triggered case |
| 11 | Selection/calibration reuse in cards | **Done** | grading, lesion, MA and vessel cards state it |
| 12 | Dead EyeQ path, gitlinks, stray files, quality card | **Done** | removed `pipeline/quality_service.py`, `external/EyeQ`, `external/FGR-NET`, `Untitled-1.txt`, `data/eyeq_test/`; new quality card |
| 13 | ONNX session per call | **Done** | `pipeline/onnx_session.py`; 1 session per model per process (tests); latency table |
| 14 | Unpinned deps, smoke test | **Done** | pinned `requirements.txt`, `requirements-dev.txt`, `scripts/smoke_test.py` |
| 15 | `/api/grade` server path | **Done** | JSON/path requests → 400 (tests) |

Deferred (P2/P3, documented in docs/RESEARCH_ROADMAP.md): resolution-dependent focus
metric, train/serve resize difference, backslash paths in split CSVs, external test,
learned referral model, ensemble, CAM-vs-lesion scoring.

## Files

Added: `pipeline/paths.py`, `pipeline/onnx_session.py`, `pytest.ini`,
`requirements-dev.txt`, `scripts/{smoke_test,benchmark_latency,make_synthetic_demo}.py`,
`training/{evaluate_idrid_test,evaluate_ma_froc}.py`, `tests/test_v1_regressions.py`,
`docs/{ARCHITECTURE,EVALUATION,REPRODUCIBILITY,RESEARCH_ROADMAP,RELEASE_RECORD_v1.0}.md`,
`docs/model_cards/quality.md`, `docs/dataset_cards/DATASET_CARD.md`, `docs/evaluation/*`,
`docs/screenshots/*`, `data/demo/README.md` and the five demo images.

Removed from the working tree (still in Git history): `matlab/` (MATLAB port and
tests), SIH/hackathon planning documents (`docs/SIH26038_*`, `docs/IMPLEMENTATION_SCHEMA (1).md`,
`docs/Problem Statement ID.txt`, two planning PDFs incl. the Final Model Stack, whose
open items are carried into the roadmap), `docs/HANDOFF.md`, `docs/TASKS.md`,
`docs/model_contract_spec.md`, `docs/demo_set.md` (content consolidated into the new
docs), MATLAB/Simulink/phase checkpoint reports, `docs/matlab_*.md`,
`docs/dataset_cards/audit_summary.md`, `pipeline/quality_service.py`, the `external/`
gitlinks, `Untitled-1.txt`, `data/eyeq_test/`, unused dataset placeholder folders,
`tests/checkpoint_phase*_run.py`, `tests/fixtures/output/*`, old demo images.

Kept: `docs/checkpoints/ml_training_report.md` and `final_system_verification.md`
(with historical-record notes), `docs/checkpoints/sealed_test_*.json` (unchanged
original records), `docs/dataset_cards/audit_report.json`, `docs/env_snapshots/`,
all `.pt` checkpoints, `training/evaluate_sealed_test.py` (historical, docstring
corrected; does not run against v1.0).

## Verification (Linux container, Python 3.13)

* 187 tests pass (156 existing, updated for renamed APIs and new demo files without
  weakening assertions, + 31 regression tests).
* Clean venv from the tracked files in a path with spaces: install, smoke test (exit 0;
  exit 1 with a missing or altered artifact), pytest, `run_demo.sh`, HTTP upload.
* Headless Chrome: all five demo cases render; no page errors (one 404 for the absent
  favicon).
* Output equivalence vs baseline on 5 images: identical masks, probabilities, quality
  labels; on 103 images: identical probabilities.
* Not verified on Linux: anything on Windows (see below).

## Windows verification (Windows 11 Home 10.0.26300, Ryzen 5 8645HS, 15.2 GB, Python 3.13.5)

* Clean copy of the 136 release files in `C:\Users\hp\NETRA verify\NETRA DR v1` (no
  datasets, no existing venv); all 9 model/checkpoint SHA-256 values match.
* `run_demo.bat` started from another directory: first run (venv + pinned install +
  artifact check + server) HTTP 200 at 57.5 s; second run 3.2 s; missing interpreter,
  Python 3.14 and an unsatisfiable requirement each stop with a clear error and exit 1.
* Smoke test 6/6; **187 tests passed** (33.4 s); smoke test passes with network blocked.
* Microsoft Edge 158: all 5 demo cases, a real file upload, `/api/grade` multipart (200)
  and server-path JSON (400) behave as on Linux. Screenshots inspected: correct overlay
  colours, CAM visible, no broken images; only console error is the absent favicon.
* Print output: sections 1–8 print; reviewer and print controls are hidden. With
  background graphics enabled, text in the dark cards was unreadable; fixed in
  `app/static/style.css` (print rules only) and re-checked in headless Chrome on Linux
  and in Edge on Windows.
* IDRiD test split: bit-identical to the Linux run (docs/EVALUATION.md §3.5).
* Latency: warm median 1.34–1.47 s per image (docs/EVALUATION.md §6).
* No Windows compatibility defect was found; no source file needed a Windows fix.
* Demo images and test fixture are byte-identical to the IDRiD originals (SHA-256 checked on Windows).
