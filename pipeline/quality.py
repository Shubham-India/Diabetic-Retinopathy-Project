"""
pipeline/quality.py — Phase 1: fundus plausibility and image-quality gate.

This stage is RULE-BASED. It does not use a trained model. It measures a few
interpretable properties of the uploaded image and compares each one with a
threshold stored in ``models/quality/iqa_thresholds.json``:

  Plausibility (is this a colour fundus photograph at all?)
    * red/green and red/blue colour ratios inside the field of view
      (fundus photographs are strongly red/orange; documents, noise and most
      everyday photos are not)
    * an upper limit on fine texture (Laplacian variance); text, noise and
      patterns are far sharper than any fundus image
    * dark corners around the circular field of view (absence only gives a
      BORDERLINE warning, because cropped fundus images do exist)

  Quality (is the fundus image usable?)
    * field-of-view area, focus (Laplacian variance), under/over-exposure,
      mean brightness

Each criterion is reported as PASS / BORDERLINE / FAIL together with the
measured value, the threshold and a criterion-specific retake instruction.
Overall label: any FAIL -> REJECT, else any BORDERLINE -> BORDERLINE, else GOOD.
REJECT stops the pipeline before any disease grading (see pipeline/report.py).

The thresholds are heuristic and were NOT fitted or validated on a labelled
image-quality dataset (see docs/model_cards/quality.md).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from pipeline.contract import (
    ModelArtifactNotFoundError,
    ModelContractError,
    load_contract,
    resolve_model_path,
)
from pipeline.paths import project_path
from pipeline.preprocessing import crop_fov, load_image, preprocess

logger = logging.getLogger(__name__)

# Focus and colour are measured after resizing the cropped field of view to
# this size, because raw Laplacian variance depends on image resolution.
_CANONICAL_SIZE = (512, 512)

# Criterion-specific retake instructions shown to the user.
RETAKE_GUIDANCE = {
    "fundus_colour": (
        "This does not look like a colour fundus (retina) photograph. Upload a colour fundus "
        "image; red-free, grayscale, OCT, external-eye or other photographs are not supported."
    ),
    "texture": (
        "The image contains far more fine detail than a fundus photograph (e.g. text, a pattern "
        "or noise). Upload a colour fundus photograph."
    ),
    "dark_border": (
        "No dark background was found around the retina. If this is a cropped image, upload the "
        "full, uncropped fundus photograph."
    ),
    "field_of_view": (
        "Centre the eye and move the camera closer so that the retina fills the circular field of view."
    ),
    "focus": (
        "The retina is out of focus. Refocus on the retina, keep the camera steady, ask the patient "
        "to keep still, and check that the lens is clean."
    ),
    "underexposure": (
        "Too much of the retina is dark. Increase illumination/flash, check pupil dilation, and make "
        "sure eyelids or eyelashes are not blocking the view."
    ),
    "overexposure": (
        "Too much of the retina is washed out. Reduce flash intensity and adjust the camera angle "
        "and working distance to avoid glare and reflections."
    ),
    "brightness": (
        "Overall brightness is outside the expected range. Adjust illumination/exposure and retake."
    ),
}


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def _measure_quality_features(raw_rgb: np.ndarray, fov_bg_threshold: int,
                              dark_corner_intensity: float = 25.0,
                              corner_fraction: float = 0.05) -> Dict[str, float]:
    """
    Compute deterministic plausibility / focus / illumination / FOV features.

    * ``fov_area_fraction`` and ``dark_corner_count`` are measured on the raw
      frame (they describe framing).
    * Focus, brightness, clipping and colour ratios are measured inside the
      field of view after resizing the cropped FOV to 512x512.
    """
    import cv2

    gray_full = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
    fov_mask_full = gray_full > fov_bg_threshold
    total_px = int(gray_full.size)
    fov_px = int(np.count_nonzero(fov_mask_full))
    fov_area_fraction = float(fov_px) / float(total_px) if total_px > 0 else 0.0

    h, w = gray_full.shape
    k = max(2, int(corner_fraction * min(h, w)))
    corners = [gray_full[:k, :k], gray_full[:k, -k:], gray_full[-k:, :k], gray_full[-k:, -k:]]
    dark_corner_count = int(sum(float(c.mean()) <= dark_corner_intensity for c in corners))

    features = {
        "fov_area_fraction": fov_area_fraction,
        "dark_corner_count": dark_corner_count,
        "laplacian_variance": 0.0,
        "mean_intensity": 0.0,
        "dark_clipped_fraction": 1.0,
        "bright_clipped_fraction": 0.0,
        "red_green_ratio": 0.0,
        "red_blue_ratio": 0.0,
    }
    if fov_px == 0:
        return features  # entirely black frame

    try:
        cropped = crop_fov(raw_rgb, threshold=fov_bg_threshold, margin=0)
    except ValueError:
        cropped = raw_rgb
    canonical = cv2.resize(cropped, _CANONICAL_SIZE, interpolation=cv2.INTER_AREA)
    gray_c = cv2.cvtColor(canonical, cv2.COLOR_RGB2GRAY)
    fov_mask_c = gray_c > fov_bg_threshold
    n_fov_c = int(np.count_nonzero(fov_mask_c))
    if n_fov_c < 2:
        return features

    fov_gray = gray_c[fov_mask_c]
    laplacian = cv2.Laplacian(gray_c, cv2.CV_64F)
    rgb_means = canonical[fov_mask_c].astype(np.float64).mean(axis=0)
    eps = 1e-6
    features.update({
        "laplacian_variance": float(np.var(laplacian[fov_mask_c])),
        "mean_intensity": float(np.mean(fov_gray)),
        "dark_clipped_fraction": float(np.count_nonzero(fov_gray < 15)) / n_fov_c,
        "bright_clipped_fraction": float(np.count_nonzero(fov_gray > 245)) / n_fov_c,
        "red_green_ratio": float(rgb_means[0] / (rgb_means[1] + eps)),
        "red_blue_ratio": float(rgb_means[0] / (rgb_means[2] + eps)),
    })
    return features


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

def _criterion(key: str, name: str, measured: float, rule: str, status: str) -> Dict[str, Any]:
    return {
        "key": key,
        "name": name,
        "measured": measured,
        "rule": rule,
        "status": status,  # "PASS" | "BORDERLINE" | "FAIL"
        "guidance": RETAKE_GUIDANCE.get(key, "") if status != "PASS" else "",
    }


def _rule_based_quality_decision(features: Dict[str, float], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the threshold rules. Returns label, criteria, reasons, guidance and a heuristic index."""
    plaus = thresholds.get("plausibility", {})
    fov_cfg = thresholds.get("fov", {})
    focus_cfg = thresholds.get("focus", {})
    illum_cfg = thresholds.get("illumination", {})
    f = features
    criteria: List[Dict[str, Any]] = []

    # ---- 1. Fundus plausibility ----
    min_rg = float(plaus.get("min_red_green_ratio", 1.4))
    min_rb = float(plaus.get("min_red_blue_ratio", 2.0))
    colour_ok = f["red_green_ratio"] >= min_rg and f["red_blue_ratio"] >= min_rb
    criteria.append(_criterion(
        "fundus_colour", "Fundus colour (red/green, red/blue)",
        round(min(f["red_green_ratio"], 1e6), 2),
        f"red/green >= {min_rg}, red/blue >= {min_rb} (measured red/blue {min(f['red_blue_ratio'], 1e6):.2f})",
        "PASS" if colour_ok else "FAIL"))

    max_lap = float(plaus.get("max_laplacian_variance", 500.0))
    criteria.append(_criterion(
        "texture", "Texture plausibility (Laplacian variance upper limit)",
        round(f["laplacian_variance"], 1), f"<= {max_lap:.0f}",
        "PASS" if f["laplacian_variance"] <= max_lap else "FAIL"))

    min_dark_corners = int(plaus.get("min_dark_corners", 1))
    criteria.append(_criterion(
        "dark_border", "Dark background around the field of view",
        f["dark_corner_count"], f">= {min_dark_corners} of 4 corners dark (warning only)",
        "PASS" if f["dark_corner_count"] >= min_dark_corners else "BORDERLINE"))

    # ---- 2. Image quality ----
    reject_fov = float(fov_cfg.get("reject_min_area_fraction", 0.28))
    borderline_fov = float(fov_cfg.get("borderline_min_area_fraction", 0.42))
    fov = f["fov_area_fraction"]
    criteria.append(_criterion(
        "field_of_view", "Field-of-view area (fraction of frame)", round(fov, 3),
        f"FAIL < {reject_fov}, BORDERLINE < {borderline_fov}",
        "FAIL" if fov < reject_fov else "BORDERLINE" if fov < borderline_fov else "PASS"))

    reject_focus = float(focus_cfg.get("reject_max_laplacian_variance", 25.0))
    borderline_focus = float(focus_cfg.get("borderline_max_laplacian_variance", 90.0))
    lap = f["laplacian_variance"]
    criteria.append(_criterion(
        "focus", "Focus (Laplacian variance)", round(lap, 1),
        f"FAIL < {reject_focus:.0f}, BORDERLINE < {borderline_focus:.0f}",
        "FAIL" if lap < reject_focus else "BORDERLINE" if lap < borderline_focus else "PASS"))

    r_dark = float(illum_cfg.get("reject_max_dark_clipped_fraction", 0.35))
    b_dark = float(illum_cfg.get("borderline_max_dark_clipped_fraction", 0.15))
    d = f["dark_clipped_fraction"]
    criteria.append(_criterion(
        "underexposure", "Near-black pixels in field of view", round(d, 3),
        f"FAIL > {r_dark}, BORDERLINE > {b_dark}",
        "FAIL" if d > r_dark else "BORDERLINE" if d > b_dark else "PASS"))

    r_bright = float(illum_cfg.get("reject_max_bright_clipped_fraction", 0.20))
    b_bright = float(illum_cfg.get("borderline_max_bright_clipped_fraction", 0.08))
    b = f["bright_clipped_fraction"]
    criteria.append(_criterion(
        "overexposure", "Near-white pixels in field of view", round(b, 3),
        f"FAIL > {r_bright}, BORDERLINE > {b_bright}",
        "FAIL" if b > r_bright else "BORDERLINE" if b > b_bright else "PASS"))

    lo, hi = illum_cfg.get("ideal_mean_range", [60, 200])
    slack = float(illum_cfg.get("borderline_mean_slack", 40))
    m = f["mean_intensity"]
    far = m < float(lo) - slack or m > float(hi) + slack
    near = m < float(lo) or m > float(hi)
    criteria.append(_criterion(
        "brightness", "Mean brightness (0-255)", round(m, 1),
        f"ideal {lo}-{hi}; FAIL beyond +/-{slack:.0f}",
        "FAIL" if far else "BORDERLINE" if near else "PASS"))

    # ---- Overall label ----
    statuses = [c["status"] for c in criteria]
    label = "REJECT" if "FAIL" in statuses else "BORDERLINE" if "BORDERLINE" in statuses else "GOOD"
    is_plausible_fundus = all(c["status"] != "FAIL" for c in criteria if c["key"] in ("fundus_colour", "texture"))

    flagged = [c for c in criteria if c["status"] == ("FAIL" if label == "REJECT" else "BORDERLINE")]
    if label == "GOOD":
        reasons = ["all plausibility and quality criteria are within their thresholds"]
    else:
        reasons = [f"{c['name']}: measured {c['measured']} ({c['rule']})" for c in flagged]
    guidance = [c["guidance"] for c in flagged if c["guidance"]]

    # Heuristic index in [0, 1] summarising distance from the GOOD thresholds.
    # It is a display aid, NOT a probability; the label comes from the rules above.
    margins = [
        min(1.0, fov / borderline_fov) if borderline_fov > 0 else 1.0,
        min(1.0, lap / borderline_focus) if borderline_focus > 0 else 1.0,
        1.0 - min(1.0, d / max(b_dark, 1e-6)),
        1.0 - min(1.0, b / max(b_bright, 1e-6)),
    ]
    heuristic_index = float(np.clip(np.mean(margins), 0.0, 1.0)) if is_plausible_fundus else 0.0

    return {
        "quality_label": label,
        "quality_score": heuristic_index,
        "is_plausible_fundus": is_plausible_fundus,
        "criteria": criteria,
        "reasons": reasons,
        "retake_guidance": guidance,
        "measured": features,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_quality_gate(
    image_path: Union[str, Path],
    model_dir: Union[str, Path] = "models/quality",
    preprocessing_config: Union[str, Path] = "configs/preprocessing.json",
) -> Dict[str, Any]:
    """
    Phase 1 entry point: assess plausibility and quality of a raw fundus image.

    Returns a dict with:
        quality_label       "GOOD" | "BORDERLINE" | "REJECT"
        quality_score       heuristic index in [0, 1] (display aid, not a probability)
        is_plausible_fundus False when the colour or texture checks fail
        criteria            list of per-criterion dicts (measured, rule, status, guidance)
        reasons             human-readable reasons for the label
        retake_guidance     instructions for the criteria that caused the label
        measured            raw feature values
        preprocessed_image  float32 RGB (512x512); None only for a REJECT image that cannot be preprocessed
        model_name          name from models/quality/metadata.json

    Raises FileNotFoundError / ModelContractError / ModelArtifactNotFoundError if
    the threshold file or its metadata is missing, and ValueError for an
    unreadable image.
    """
    model_dir = project_path(model_dir)
    try:
        contract = load_contract(model_dir, "classifier")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"model artifact missing — Phase 1 cannot run: metadata.json not found in '{model_dir}'. ({exc})"
        ) from exc
    try:
        thresholds_path = resolve_model_path(model_dir, contract)
    except ModelArtifactNotFoundError as exc:
        raise ModelArtifactNotFoundError(
            f"model artifact missing — Phase 1 cannot run: threshold file '{contract.get('model_file')}' "
            f"not found in '{model_dir}'. ({exc})"
        ) from exc

    framework = str(contract.get("framework", "")).lower()
    if framework != "rule_based":
        raise ModelContractError(
            f"models/quality/metadata.json declares framework '{framework}', but this release only "
            "implements the rule-based quality gate ('rule_based')."
        )

    img_path = Path(image_path)
    if not img_path.is_file():
        raise FileNotFoundError(f"Input image not found: {img_path}")

    with open(thresholds_path, "r", encoding="utf-8") as fh:
        thresholds = json.load(fh)
    plaus = thresholds.get("plausibility", {})
    fov_bg_threshold = int(thresholds.get("fov", {}).get("background_intensity_threshold", 10))

    raw_rgb = load_image(img_path)
    features = _measure_quality_features(
        raw_rgb, fov_bg_threshold,
        dark_corner_intensity=float(plaus.get("dark_corner_intensity", 25)),
        corner_fraction=float(plaus.get("corner_fraction", 0.05)),
    )
    decision = _rule_based_quality_decision(features, thresholds)

    # Preprocessed image for later phases (and for display). For a rejected
    # image that cannot be preprocessed at all (e.g. an all-black frame) it is None.
    try:
        preprocessed_image = preprocess(img_path, config_path=preprocessing_config)
    except ValueError:
        if decision["quality_label"] != "REJECT":
            raise
        preprocessed_image = None

    decision["preprocessed_image"] = preprocessed_image
    decision["model_name"] = str(contract.get("model_name", "unknown"))
    return decision
