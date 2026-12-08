# Model Card — Fundus Plausibility & Image-Quality Gate (rule-based)

`models/quality/metadata.json` (v1.1.0), thresholds in `models/quality/iqa_thresholds.json`,
code in `pipeline/quality.py`. There is no learned model: every decision is a
hand-set threshold on a measured image statistic. Research prototype — not
validated for clinical use.

## Purpose
Stop images that are not colour fundus photographs, or are too poor to grade, before
any model runs, and tell the user why and what to change.

## Criteria (in the order shown in the UI)

| Key | Measures | Rule | Effect |
|---|---|---|---|
| fundus_colour | mean red/green and red/blue ratio | ≥ 1.4 and ≥ 2.0 | FAIL → REJECT (not plausible fundus) |
| texture | Laplacian variance (upper limit) | ≤ 500 | FAIL → REJECT (not plausible fundus) |
| dark_border | corners darker than 25 (of 4) | ≥ 1 | BORDERLINE only (warning) |
| field_of_view | FOV area / frame | FAIL < 0.28, BORDERLINE < 0.42 | |
| focus | Laplacian variance (lower limit) | FAIL < 25, BORDERLINE < 90 | |
| underexposure | near-black fraction in FOV | FAIL > 0.35, BORDERLINE > 0.15 | |
| overexposure | near-white fraction in FOV | FAIL > 0.20, BORDERLINE > 0.08 | |
| brightness | mean intensity | ideal 60–200, FAIL beyond ±40 | |

Label: any FAIL → REJECT; any BORDERLINE → BORDERLINE; else GOOD. Each non-PASS
criterion carries its own retake instruction (e.g. focus → "refocus on the retina";
fundus_colour → "upload a colour fundus photograph"). The output has no class
probabilities: the pre-v1.0 output showed three "probabilities" that were derived from
the label, not measured; they were removed. The displayed "heuristic index" (0–1) is a
summary of distance from the GOOD thresholds and is not a probability.

## Where the thresholds come from
* Quality thresholds: unchanged from the pre-v1.0 rule-based baseline (hand-set).
* Plausibility thresholds (new in v1.0): set by measuring 103 IDRiD test images and the
  old demo images (red/green ≥ 1.60, red/blue ≥ 2.17, Laplacian ≤ 178, all with dark
  corners) against non-retinal images (noise, documents, natural photos: red/green
  ≤ 1.34 or Laplacian ≥ 374). Thresholds sit between the two groups with margin.
  They were fixed on these same images and are not independently validated.

## Measured behaviour (docs/EVALUATION.md §5)
* 12/12 non-retinal test images rejected (pre-v1.0: 3/12).
* No label change on any colour fundus image or transformation tested; grayscale fundus
  images are now rejected.
* IDRiD grading test split: 1 GOOD, 98 BORDERLINE (focus), 4 REJECT (focus).

## Limitations
* Not benchmarked against a labelled image-quality dataset; agreement with human
  gradability judgements is unknown.
* The focus thresholds label almost every IDRiD image BORDERLINE, so the label carries
  little information on that dataset and the referral rule's BORDERLINE threshold
  applies to nearly all images.
* Fundus-coloured non-fundus images (e.g. other red-dominant medical images) may pass.
* Thresholds assume 8-bit colour photographs of typical clinical fundus cameras.
