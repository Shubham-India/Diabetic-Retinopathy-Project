# NETRA-DR — Research Roadmap

Open problems found while preparing v1.0, in rough priority order. None of these is
implemented in v1.0. Items 1–4 are about measuring the current system honestly; later
items would change it.

The original project plan ("Final Model Stack", a planning PDF from the project's
hackathon phase, removed from the working tree in v1.0 and still available in Git
history at commit e107d01) is the source for the items marked *(original plan)*.
Training-script docstrings that cite "blueprint" or "Final Model Stack" refer to those
planning documents.

## A. Evaluation

1. **Independent external test.** Evaluate the frozen system once on a dataset never
   used in any form (e.g. Messidor-2 with published adjudicated grades), reporting
   gradable-only and including-ungradable results with confidence intervals
   *(original plan)*. Check licences before downloading.
2. **Exact and near-duplicate screening by default.** Add a SHA-256 check plus a
   discriminative image-similarity measure (validated against known duplicate and
   random pairs) to the split scripts, and resolve the 5 IDRiD-train duplicate pairs
   and their label conflicts.
3. **Separate selection, calibration and reporting data.** The grading validation
   split currently does all three; the lesion and MA models were selected on their
   reporting images. Re-split so each has its own held-out set, then re-report.
4. **Validate the quality gate** against human gradability labels on a public dataset
   with such labels; replace the focus threshold that marks 98/103 IDRiD images
   BORDERLINE.
5. **Score the CAM against lesion masks** (e.g. pointing game / overlap with IDRiD
   lesion annotations) before making any statement about what it highlights *(original
   plan)*.
6. ~~**Verify on Windows** with the v1.0 code and record the results next to the Linux run.~~
   **Done.** Windows 11 (Python 3.13.5): clean install, launchers, smoke test (6/6) and
   187 tests pass; the IDRiD test-split run is bit-identical to Linux (docs/RELEASE_RECORD_v1.0.md,
   `docs/evaluation/v1_pipeline_run_windows_*.json`, docs/EVALUATION.md §3.5).

## B. Models

7. **Native-resolution lesion and MA models.** Patch-based training at or near IDRiD's
   native resolution is the most likely way to raise MA sensitivity (0.33 at 8 FP/image)
   and HE/SE Dice.
8. **Resolve the train/serve resize difference** (PIL antialiased resize in training vs
   OpenCV bilinear at inference) by retraining or by matching inference to training,
   then re-evaluating; this changes predictions and therefore needs a new evaluation.
9. **Learned referral model.** Fit a small, transparent model combining calibrated
   grade probability, lesion evidence and quality on a held-out calibration split (not
   the test set) and compare it with grade-alone and the current rule *(original
   plan)*. Only promote it if it is better on held-out data.
10. **Uncertainty.** A 3–5 member ensemble with different seeds as a confidence signal
    *(original plan)*.
11. **Explanation-consistency flag.** Flag cases where model attention and detected
    lesions disagree, after item 5 shows the CAM is meaningful *(original plan)*.

## C. Engineering

12. Make the training scripts cross-platform (some split CSV paths use Windows
    backslashes).
13. Review Git history for files with unconfirmed redistribution rights before any
    public release (docs/dataset_cards/DATASET_CARD.md).
