"""
training/evaluate_idrid_test.py — evaluation on the IDRiD grading test split (103 images).

Two jobs, both measurement-only (nothing is fitted, tuned or selected here):

1. Re-analyse an existing set of per-image records, for example the original
   historical run in docs/checkpoints/sealed_test_raw_results.json:

       python training/evaluate_idrid_test.py --records docs/checkpoints/sealed_test_raw_results.json \
           --name original_run_reanalysed

2. Run the current (v1.0) pipeline over the images, save per-image records,
   then analyse them:

       python training/evaluate_idrid_test.py --run-pipeline \
           --images "<IDRiD>/B. Disease Grading/1. Original Images/b. Testing Set" \
           --labels "<IDRiD>/B. Disease Grading/2. Groundtruths/b. IDRiD_Disease Grading_Testing Labels.csv" \
           --name v1_pipeline_run

Every analysis is reported twice:
  * all_103       — all 103 test images (the original denominator)
  * excluding_064 — 102 images. IDRiD_064 (test, labelled grade 3) is byte-for-byte
                    identical to IDRiD_118 in the IDRiD training split (labelled
                    grade 0), which was used to train the grading model. The two
                    labels disagree, so the image is neither independent nor
                    consistently labelled. See docs/EVALUATION.md.

Within each, these views are reported with their denominators:
  * gradable_only        images the quality gate did not REJECT
  * including_ungradable REJECT images counted as REFER (the "retake = refer" convention)
  * classifier_all       the grading model on every image, ignoring the gate
                         (only available when the records hold predictions for
                         REJECT images; the original historical records do not)

Two referral outputs are compared: grade-alone (P(grade>=2) >= 0.50 or predicted
grade >= 2) and the quality-aware rule (threshold 0.35 for BORDERLINE images).
Sensitivity and specificity carry Wilson 95% intervals: with ~100 images the
intervals are wide and should be read as such.

Outputs go to docs/evaluation/ and never overwrite the historical records.
This script is not imported by app/ or pipeline/.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.metrics import confusion_matrix, macro_f1, quadratic_weighted_kappa  # noqa: E402

REFERABLE_GRADES = {2, 3, 4}
DUPLICATE_EXCLUSIONS = {
    "IDRiD_064": "byte-identical to IDRiD-train IDRiD_118 (SHA-256 5053308...4314708); "
                 "test label grade 3, train label grade 0",
}
OUT_DIR = ROOT / "docs" / "evaluation"


# ---------------------------------------------------------------------------
# Metrics (dependency-free; same definitions as the original evaluation script)
# ---------------------------------------------------------------------------

def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    return {
        "TP": int(np.sum((y_true == 1) & (y_pred == 1))),
        "TN": int(np.sum((y_true == 0) & (y_pred == 0))),
        "FP": int(np.sum((y_true == 0) & (y_pred == 1))),
        "FN": int(np.sum((y_true == 1) & (y_pred == 0))),
    }


def wilson(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _ratio(a: int, b: int) -> Optional[float]:
    return a / b if b else None


def binary_metrics(c: Dict[str, int]) -> Dict[str, object]:
    tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
    sens, spec = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    prec = _ratio(tp, tp + fp)
    f1 = 2 * prec * sens / (prec + sens) if prec and sens else None
    return {
        "sensitivity": sens, "sensitivity_ci95": wilson(tp, tp + fn),
        "specificity": spec, "specificity_ci95": wilson(tn, tn + fp),
        "precision": prec, "npv": _ratio(tn, tn + fn),
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn), "f1": f1,
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    """Mann-Whitney U formulation with average ranks for ties."""
    n_pos, n_neg = int(np.sum(y_true == 1)), int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    avg = (sums / counts)[inv]
    return float((avg[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> Optional[float]:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return None
    y = y_true[np.argsort(-scores)]
    tp, fp = np.cumsum(y == 1), np.cumsum(y == 0)
    recall = np.concatenate([[0.0], tp / n_pos])
    precision = np.concatenate([[1.0], tp / (tp + fp)])
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(precision, recall))


def grade_alone(probs) -> str:
    p = np.asarray(probs, float)
    p = p / p.sum()
    return "REFER" if (p[2:].sum() >= 0.50 or int(np.argmax(p)) >= 2) else "NO REFER"


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def _is_reject(r) -> bool:
    return str(r["quality_label"]).upper() == "REJECT"


def _decisions(r, key) -> int:
    return 1 if r[key] == "REFER" else 0


def _referral_view(gradable, ungradable, include_ungradable, label):
    rows = list(gradable) + (list(ungradable) if include_ungradable else [])
    y = np.array([1 if r["true_grade"] in REFERABLE_GRADES else 0 for r in rows])
    view = {"label": label, "n_images": len(rows), "n_referable_ground_truth": int(y.sum()),
            "n_non_referable_ground_truth": int(len(y) - y.sum())}
    for out_key, rec_key in (("grade_alone", "grade_alone_decision"),
                             ("quality_aware_rule", "quality_aware_decision")):
        pred = np.array([_decisions(r, rec_key) for r in gradable] +
                        ([1] * len(ungradable) if include_ungradable else []))
        c = confusion_counts(y, pred)
        view[out_key] = {"confusion": c, "metrics": binary_metrics(c)}
    if not include_ungradable:
        s = np.array([r["referable_probability"] for r in gradable])
        view["roc_auc_referable_probability"] = roc_auc(y, s)
        view["pr_auc_referable_probability"] = pr_auc(y, s)
    return view


def _five_class(rows):
    yt = np.array([r["true_grade"] for r in rows])
    yp = np.array([r["predicted_grade"] for r in rows])
    cm = confusion_matrix(yt, yp, 5)
    return {"n_images": len(rows), "qwk": float(quadratic_weighted_kappa(yt, yp, 5)),
            "macro_f1": float(macro_f1(cm)), "exact_accuracy": float(np.mean(yt == yp)),
            "confusion_matrix_5class_rows_true_cols_pred": cm.tolist()}


def analyse_subset(records: List[dict]) -> dict:
    gradable = [r for r in records if not _is_reject(r)]
    ungradable = [r for r in records if _is_reject(r)]
    out = {
        "n_total": len(records), "n_gradable": len(gradable), "n_rejected": len(ungradable),
        "rejected_images": [{"image_id": r["image_id"], "true_grade": r["true_grade"]} for r in ungradable],
        "quality_label_counts": {k: sum(1 for r in records if str(r["quality_label"]).upper() == k)
                                 for k in ("GOOD", "BORDERLINE", "REJECT")},
        "five_class_on_gradable": _five_class(gradable),
        "gradable_only": _referral_view(gradable, ungradable, False,
                                        "Images not rejected by the quality gate"),
        "including_ungradable": _referral_view(gradable, ungradable, True,
                                               "All images; REJECT counted as REFER"),
    }
    if all(r.get("predicted_grade") is not None for r in records):
        y = np.array([1 if r["true_grade"] in REFERABLE_GRADES else 0 for r in records])
        pred = np.array([1 if grade_alone(r["calibrated_probabilities"]) == "REFER" else 0 for r in records])
        s = np.array([r["referable_probability"] for r in records])
        c = confusion_counts(y, pred)
        out["classifier_all"] = {
            "label": "Grading model on every image, quality gate ignored (grade-alone output)",
            "n_images": len(records), "five_class": _five_class(records),
            "grade_alone": {"confusion": c, "metrics": binary_metrics(c)},
            "roc_auc_referable_probability": roc_auc(y, s),
            "pr_auc_referable_probability": pr_auc(y, s),
        }
    else:
        out["classifier_all"] = None
        out["classifier_all_note"] = ("Not available: these records hold no model output for REJECT images.")
    return out


def analyse(records: List[dict], source: str) -> dict:
    return {
        "source_records": source,
        "duplicate_exclusions": DUPLICATE_EXCLUSIONS,
        "referable_definition": "ICDR grade >= 2",
        "all_103": analyse_subset(records),
        "excluding_064": analyse_subset([r for r in records if r["image_id"] not in DUPLICATE_EXCLUSIONS]),
    }


# ---------------------------------------------------------------------------
# Pipeline run (v1.0 code path)
# ---------------------------------------------------------------------------

def run_pipeline(images: Path, labels: Path) -> List[dict]:
    from pipeline.decision import apply_referral_rule
    from pipeline.grading import apply_calibration, run_grading
    from pipeline.preprocessing import preprocess
    from pipeline.quality import run_quality_gate

    with open(labels, encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("Image name", "").strip()]
    records = []
    for r in rows:
        iid = r["Image name"].strip()
        path = images / f"{iid}.jpg"
        q = run_quality_gate(path)
        pre = q.get("preprocessed_image")
        if pre is None:
            pre = preprocess(path)
        g = run_grading(pre)
        cal = apply_calibration(g["probabilities"])["calibrated_probabilities"]
        rec = {"image_id": iid, "true_grade": int(r["Retinopathy grade"]),
               "quality_label": q["quality_label"], "quality_reasons": q.get("reasons"),
               "predicted_grade": int(np.argmax(cal)),
               "raw_probabilities": [float(x) for x in g["probabilities"]],
               "calibrated_probabilities": [float(x) for x in cal],
               "referable_probability": float(np.sum(cal[2:]))}
        if q["quality_label"].upper() != "REJECT":
            d = apply_referral_rule(cal, quality_label=q["quality_label"])
            rec["grade_alone_decision"] = d["grade_alone_decision"]
            rec["quality_aware_decision"] = d["referable_decision"]
            rec["trigger"] = d["trigger"]
        records.append(rec)
    return records


def _load_records(path: Path) -> List[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    recs = data["records"] if isinstance(data, dict) else data
    for r in recs:   # the historical records call the quality-aware output "fused_decision"
        if "quality_aware_decision" not in r and "fused_decision" in r:
            r["quality_aware_decision"] = r["fused_decision"]
    return recs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--records", type=Path, help="existing per-image records JSON to analyse")
    ap.add_argument("--run-pipeline", action="store_true", help="run the current pipeline first")
    ap.add_argument("--images", type=Path)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--name", required=True, help="output name, e.g. v1_pipeline_run")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "platform": platform.platform()}
    if args.run_pipeline:
        if not (args.images and args.labels):
            ap.error("--run-pipeline needs --images and --labels")
        import onnxruntime
        env["onnxruntime"] = onnxruntime.__version__
        env["numpy"] = np.__version__
        t0 = time.time()
        records = run_pipeline(args.images, args.labels)
        env["wall_time_s"] = round(time.time() - t0, 1)
        rec_path = args.out_dir / f"{args.name}_records.json"
        rec_path.write_text(json.dumps({"environment": env, "records": records}, indent=1), encoding="utf-8")
        source = str(rec_path.relative_to(ROOT) if rec_path.is_relative_to(ROOT) else rec_path)
    elif args.records:
        records = _load_records(args.records)
        source = str(args.records)
    else:
        ap.error("give --records or --run-pipeline")

    report = analyse(records, source)
    report["environment"] = env
    out = args.out_dir / f"{args.name}_metrics.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    for key in ("all_103", "excluding_064"):
        s = report[key]
        g = s["gradable_only"]
        print(f"[{key}] n={s['n_total']} gradable={s['n_gradable']} QWK={s['five_class_on_gradable']['qwk']:.3f} "
              f"AUC={g['roc_auc_referable_probability']:.3f} "
              f"grade-alone sens/spec={g['grade_alone']['metrics']['sensitivity']:.3f}/"
              f"{g['grade_alone']['metrics']['specificity']:.3f} "
              f"quality-aware sens/spec={g['quality_aware_rule']['metrics']['sensitivity']:.3f}/"
              f"{g['quality_aware_rule']['metrics']['specificity']:.3f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
