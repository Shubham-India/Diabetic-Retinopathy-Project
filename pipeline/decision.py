"""
pipeline/decision.py — Phase 3: quality-aware referral rule.

What this rule does (and does not do)
-------------------------------------
It turns the calibrated ICDR grade probabilities into a REFER / NO REFER
output for an image that passed the quality gate:

    P_ref = P(grade 2) + P(grade 3) + P(grade 4)     (calibrated)
    REFER if  P_ref >= threshold(quality)  OR  predicted grade >= 2

    threshold(GOOD)       = 0.50   (configs/decision_rule.json)
    threshold(BORDERLINE) = 0.35   (lower = refers more readily on poorer images)

A second, quality-independent output (``grade_alone_decision``) applies the
0.50 threshold to every image, so the effect of the quality tier is visible.

Microaneurysm count, haemorrhage presence and exudate area are passed in only
so they can be logged next to the decision. They do NOT influence it. A learned
model combining lesion evidence with the grade has not been built (earlier
versions called this rule "decision fusion", which overstated it).

REJECT-quality images never reach this function's decision: passing one raises
ValueError. The output is experimental model behaviour for research
demonstration, not a clinical recommendation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from pipeline.paths import project_path

logger = logging.getLogger(__name__)

RULE_NAME = "quality_aware_referral_rule"
GRADE_ALONE_THRESHOLD = 0.50
_DEFAULT_THRESHOLDS = {"good_quality": 0.50, "borderline_quality": 0.35}


def _load_thresholds(config_path: Union[str, Path]) -> Dict[str, float]:
    """Read the per-quality-tier thresholds from configs/decision_rule.json."""
    cfg_file = project_path(config_path)
    if not cfg_file.is_file():
        logger.warning("Referral-rule config %s not found; using built-in defaults %s", cfg_file, _DEFAULT_THRESHOLDS)
        return dict(_DEFAULT_THRESHOLDS)
    with open(cfg_file, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    th = cfg.get("thresholds", {})
    return {
        "good_quality": float(th.get("good_quality", {}).get("referable_prob_threshold", 0.50)),
        "borderline_quality": float(th.get("borderline_quality", {}).get("referable_prob_threshold", 0.35)),
    }


def _validate_probabilities(calibrated_probabilities) -> np.ndarray:
    if isinstance(calibrated_probabilities, dict):
        key = "calibrated_probabilities" if "calibrated_probabilities" in calibrated_probabilities else "probabilities"
        if key not in calibrated_probabilities:
            raise ValueError("Input dictionary must contain 'calibrated_probabilities' or 'probabilities'.")
        calibrated_probabilities = calibrated_probabilities[key]
    probs = np.asarray(calibrated_probabilities, dtype=np.float64)
    if probs.ndim != 1 or len(probs) != 5:
        raise ValueError(f"calibrated_probabilities must have 5 elements (ICDR grades 0-4), got shape {probs.shape}.")
    if np.any(np.isnan(probs)) or np.any(probs < 0.0):
        raise ValueError(f"All probabilities must be valid non-negative numbers, got {probs}.")
    total = float(probs.sum())
    if total <= 0.0:
        raise ValueError("Sum of probabilities must be strictly positive.")
    return probs / total


def apply_referral_rule(
    calibrated_probabilities: Union[List[float], np.ndarray, Dict[str, Any]],
    quality_label: str = "GOOD",
    ma_count: int = 0,
    he_presence: Union[bool, int] = False,
    ex_area: float = 0.0,
    config_path: Union[str, Path] = "configs/decision_rule.json",
) -> Dict[str, Any]:
    """
    Apply the quality-aware referral rule (see module docstring).

    Returns a dict with:
        referable_decision     "REFER" | "NO REFER"  (quality-aware rule)
        grade_alone_decision   "REFER" | "NO REFER"  (same rule, fixed 0.50 threshold)
        is_referable, grade_alone_referable (bool)
        trigger                "probability" | "predicted_grade" | "both" | "none"
        predicted_grade, referable_probability, threshold_applied, quality_tier
        calibrated_probabilities (normalised list)
        evidence               lesion measurements, logged only
        rule_name, reason
    """
    tier = str(quality_label).strip().upper()
    if tier == "REJECT":
        raise ValueError(
            "A REJECT-quality image cannot receive a referral output; the quality gate requires a retake."
        )
    if tier not in ("GOOD", "BORDERLINE"):
        raise ValueError(f"Invalid quality_label '{quality_label}'. Must be 'GOOD', 'BORDERLINE' or 'REJECT'.")

    probs = _validate_probabilities(calibrated_probabilities)
    predicted_grade = int(np.argmax(probs))
    p_ref = float(probs[2:].sum())

    thresholds = _load_thresholds(config_path)
    threshold = thresholds["borderline_quality" if tier == "BORDERLINE" else "good_quality"]

    by_probability = p_ref >= threshold
    by_grade = predicted_grade >= 2
    is_referable = by_probability or by_grade
    trigger = "both" if (by_probability and by_grade) else "probability" if by_probability else \
              "predicted_grade" if by_grade else "none"
    grade_alone_referable = (p_ref >= GRADE_ALONE_THRESHOLD) or by_grade

    tier_text = tier.capitalize()
    if trigger == "both":
        why = (f"calibrated P(grade>=2) = {p_ref:.3f} >= threshold {threshold:.2f} "
               f"and predicted grade {predicted_grade} >= 2")
    elif trigger == "probability":
        why = (f"calibrated P(grade>=2) = {p_ref:.3f} >= threshold {threshold:.2f} "
               f"(predicted grade {predicted_grade} is below 2)")
    elif trigger == "predicted_grade":
        why = (f"predicted grade {predicted_grade} >= 2 (calibrated P(grade>=2) = {p_ref:.3f} "
               f"is below threshold {threshold:.2f})")
    else:
        why = (f"calibrated P(grade>=2) = {p_ref:.3f} < threshold {threshold:.2f} "
               f"and predicted grade {predicted_grade} < 2")
    reason = (f"{'REFER' if is_referable else 'NO REFER'} ({tier_text} quality, threshold {threshold:.2f}): {why}. "
              f"Lesion measurements are shown for information only and are not used by this rule.")

    return {
        "rule_name": RULE_NAME,
        "referable_decision": "REFER" if is_referable else "NO REFER",
        "grade_alone_decision": "REFER" if grade_alone_referable else "NO REFER",
        "is_referable": bool(is_referable),
        "grade_alone_referable": bool(grade_alone_referable),
        "trigger": trigger,
        "predicted_grade": predicted_grade,
        "calibrated_probabilities": [float(p) for p in probs],
        "referable_probability": p_ref,
        "quality_tier": tier,
        "threshold_applied": float(threshold),
        "evidence": {
            "ma_count": int(max(0, ma_count)),
            "he_presence": bool(he_presence),
            "ex_area": float(max(0.0, min(1.0, ex_area))),
        },
        "reason": reason,
    }
