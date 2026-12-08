"""
training/evaluate_ma_froc.py — re-measure the microaneurysm (MA) detector's
lesion-level FROC curve using the exported ONNX model on CPU (no PyTorch).

Why this script exists: the original FROC numbers in
models/ma_detector/metadata.json were computed inside train_ma_detector.py with
the PyTorch model. This script repeats the same protocol with the ONNX file the
app actually runs, so the reported operating points can be checked
independently, and also reports the operating point the app uses.

Protocol (identical to train_ma_detector.py):
  * IDRiD Segmentation "b. Testing Set" (27 images) with MA masks.
  * Image + mask -> FOV crop -> 512x512 -> CLAHE (same as pipeline preprocessing).
  * Candidates: black-hat top-hat on the green channel (pipeline.structure).
  * Ground-truth "lesions" = connected components of the MA mask dilated by 3 px.
  * A kept candidate inside a lesion counts as a hit for that lesion, otherwise
    as one false positive.

Caveat: this 27-image split is the only lesion-level evaluation data. The
FROC thresholds were derived on it, so any operating point chosen from this
curve is selected on the same data it is reported on (see the model card).

Usage:
    python training/evaluate_ma_froc.py
    python training/evaluate_ma_froc.py --seg-root "D:/data/IDRiD/A. Segmentation"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.contract import load_contract
from pipeline.onnx_session import get_session
from pipeline.structure import _extract_candidates_tophat, _prepare_patch_input
from training.train_ma_detector import (
    GT_MATCH_RADIUS,
    connected_components,
    load_canonical_image_and_ma_mask,
)

DEFAULT_SEG_ROOT = PROJECT_ROOT / "data" / "raw" / "idrid" / "A_segmentation" / "A. Segmentation"
FP_TARGETS = [1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8]


def score_test_set(seg_root: Path, model_dir: Path):
    import cv2

    contract = load_contract(model_dir, "ma_detector")
    session = get_session(model_dir / contract["fp_reducer_model_file"])
    input_name = session.get_inputs()[0].name
    img_dir = seg_root / "1. Original Images" / "b. Testing Set"
    mask_dir = seg_root / "2. All Segmentation Groundtruths" / "b. Testing Set" / "1. Microaneurysms"
    config = PROJECT_ROOT / "configs" / "preprocessing.json"

    results = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        mask_path = mask_dir / f"{img_path.stem}_MA.tif"
        img, mask = load_canonical_image_and_ma_mask(img_path, mask_path if mask_path.is_file() else None, config)
        candidates = _extract_candidates_tophat(img, disk_radius=int(contract["tophat_disk_radius"]),
                                                threshold_factor=float(contract["tophat_threshold_factor"]))
        k = 2 * GT_MATCH_RADIUS + 1
        lesions = connected_components(cv2.dilate(mask, np.ones((k, k), np.uint8)))
        scored = []
        for (row, col) in candidates:
            patch = _prepare_patch_input(img, row, col, int(contract["patch_size"]), contract)
            if patch is None:
                continue
            prob = float(session.run(None, {input_name: patch})[0].flatten()[int(contract["ma_positive_class_index"])])
            scored.append((row, col, prob))
        results.append({"image_id": img_path.stem, "lesions": lesions, "scored": scored})
    return results


def sensitivity_and_fp(results, threshold: float):
    total_lesions = detected = total_fp = 0
    for r in results:
        hit = np.zeros(len(r["lesions"]), dtype=bool)
        for (row, col, score) in r["scored"]:
            if score < threshold:
                continue
            for i, lesion in enumerate(r["lesions"]):
                if lesion[row, col]:
                    hit[i] = True
                    break
            else:
                total_fp += 1
        total_lesions += len(r["lesions"])
        detected += int(hit.sum())
    return detected / max(total_lesions, 1), total_fp / max(len(results), 1), total_lesions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seg-root", type=Path, default=DEFAULT_SEG_ROOT)
    ap.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "models" / "ma_detector")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    args = ap.parse_args()

    results = score_test_set(args.seg_root, args.model_dir)
    contract = load_contract(args.model_dir, "ma_detector")
    recorded = contract["eval_metrics"]["froc"]

    report = {"n_images": len(results), "recorded_operating_points": {}, "app_threshold": {}}
    print(f"{len(results)} images scored.")
    print(f"{'target FP/img':>13} {'recorded thr':>12} {'recorded sens':>13} | {'re-measured sens':>16} {'re-measured FP/img':>18}")
    for target in FP_TARGETS:
        rec = recorded.get(f"sens_at_{target}_fp_per_image")
        if not rec:
            continue
        sens, fp, n_lesions = sensitivity_and_fp(results, float(rec["threshold"]))
        report["recorded_operating_points"][str(target)] = {
            "threshold": rec["threshold"], "recorded_sensitivity": rec["sensitivity"],
            "recorded_fp_per_image": rec["actual_fp_per_image"],
            "remeasured_sensitivity": sens, "remeasured_fp_per_image": fp, "n_lesions": n_lesions}
        print(f"{target:>13} {rec['threshold']:>12.4f} {rec['sensitivity']:>13.3f} | {sens:>16.3f} {fp:>18.3f}")

    thr = float(contract["threshold"])
    sens, fp, n_lesions = sensitivity_and_fp(results, thr)
    report["app_threshold"] = {"threshold": thr, "sensitivity": sens, "fp_per_image": fp, "n_lesions": n_lesions}
    print(f"App threshold {thr}: sensitivity {sens:.3f}, {fp:.2f} FP/image ({n_lesions} GT lesions)")
    sens, fp, _ = sensitivity_and_fp(results, 0.5)
    report["argmax_equivalent_0.5"] = {"threshold": 0.5, "sensitivity": sens, "fp_per_image": fp}
    print(f"Threshold 0.5 (pre-v1.0 behaviour): sensitivity {sens:.3f}, {fp:.2f} FP/image")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
