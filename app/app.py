"""
app/app.py — NETRA-DR research-prototype web server (local, offline, CPU).

Routes:
  GET  /            → Upload page
  POST /            → Runs the full pipeline (pipeline.report.run_full_pipeline)
                       on an uploaded image or a bundled demo image and renders the results page
  POST /api/grade   → JSON API. Accepts ONLY an uploaded file (multipart field "image").
                       Server-side file paths are not accepted (removed in v1.0).
  GET  /api/status  → Per-model readiness report

Start with:  python app/app.py   (from any directory)  →  http://127.0.0.1:5000

Flow:
  USER UPLOADS FUNDUS IMAGE
          ↓
  INPUT VALIDATION
          ↓
  PHASE 1 — Fundus plausibility + quality gate (rule-based; REJECT → halt, retake guidance)
          ↓
  PHASE 2 — Retinal structure analysis (vessels, HE/EX/SE, estimated MA)
          ↓
  PHASE 3 — DR grading (ICDR 0–4) + temperature calibration + quality-aware referral rule
          ↓
  PHASE 4 — Class activation map (CAM, "model attention")
          ↓
  Single results page

Any phase whose model artifact is not yet delivered shows as "unavailable" in
the UI (pipeline.report.run_full_pipeline never fabricates a missing result) —
it does not crash the request.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, render_template, request
from PIL import Image as PILImage
import numpy as np

from pipeline.startup_check import run_startup_check
from pipeline.report import run_full_pipeline
from pipeline.structure import LESION_COLORS_RGB

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB upload limit

# Model readiness check (does not block startup — missing models show as
# "unavailable" per-phase in the UI; see docs/ARCHITECTURE.md).
_STARTUP_REPORT = run_startup_check(verbose=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
# Bundled demo images (see data/demo/README.md for provenance and licences).
DEMO_DIR = PROJECT_ROOT / "data" / "demo"
DEMO_IMAGES = {
    "grade0": DEMO_DIR / "idrid_test_090_grade0.jpg",
    "grade2": DEMO_DIR / "idrid_test_008_grade2.jpg",
    "grade4": DEMO_DIR / "idrid_test_003_grade4.jpg",
    "reject": DEMO_DIR / "idrid_test_001_grade4_lowfocus.jpg",
    "not_fundus": DEMO_DIR / "synthetic_not_fundus_document.png",
}

ICDR_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}


def _allowed(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _ndarray_to_data_uri(image: Optional[np.ndarray]) -> str:
    """Convert an HWC uint8/float RGB numpy array to a base64-encoded PNG data URI."""
    if image is None:
        return ""
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    pil = PILImage.fromarray(image, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# Same RGB colours as pipeline/structure.py's combined lesion overlay.
_LESION_COLORS = LESION_COLORS_RGB

# A raw binary mask displayed alone is mostly black by construction (lesions
# are a small fraction of pixels) even for a real, correct detection — this
# was the actual bug behind the "almost completely black" evidence boxes
# (see docs/checkpoints/lesion_visualization_verification.md). Every lesion
# mask is now rendered as a semi-transparent overlay on the real preprocessed
# fundus image instead, so the retina stays visible and a real detection is
# actually visible. Detections below _TINY_PIXEL_THRESHOLD are dilated purely
# for on-screen visibility (a handful of true-positive pixels can be smaller
# than one screen pixel after browser scaling) — the reported pixel COUNT
# is always the real, undilated count; only the visual marker size changes.
_TINY_PIXEL_THRESHOLD = 30

try:  # MA operating point, shown next to the estimated MA count
    import json as _json
    _MA_OPERATING_POINT = _json.loads((PROJECT_ROOT / "models" / "ma_detector" / "metadata.json")
                                      .read_text(encoding="utf-8")).get("operating_point", {}).get("name")
except (OSError, ValueError):
    _MA_OPERATING_POINT = None
_TINY_DILATION_KERNEL = np.ones((7, 7), dtype=np.uint8)


def _lesion_class_overlay(base_image: Optional[np.ndarray], mask: Optional[np.ndarray],
                           color_rgb: tuple, alpha: float = 0.55) -> str:
    """Overlay ONE lesion class's binary mask onto the real fundus image, with a
    distinct color and an outline contour. Zero detected pixels -> the plain
    fundus image is returned unchanged (never a black placeholder). A tiny
    but real detection is dilated for visibility only, never fabricated."""
    if base_image is None:
        return ""
    if np.issubdtype(base_image.dtype, np.floating):
        base = (np.clip(base_image, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        base = np.clip(base_image, 0, 255).astype(np.uint8)
    base = base.copy()

    if mask is None:
        return _ndarray_to_data_uri(base)

    import cv2

    binary = (mask > 0).astype(np.uint8)
    pixel_count = int(binary.sum())
    if pixel_count == 0:
        return _ndarray_to_data_uri(base)  # real "no detection" — plain retina, no color, no black box

    display_mask = binary
    if pixel_count < _TINY_PIXEL_THRESHOLD:
        # Visibility-only dilation for a handful of true pixels — the reported
        # count (he_pixel_count / ex_pixel_count / se_pixel_count) is computed
        # from the ORIGINAL undilated mask, never from this display copy.
        display_mask = cv2.dilate(binary, _TINY_DILATION_KERNEL, iterations=1)

    overlay = base.astype(np.float32)
    color_layer = np.zeros_like(overlay)
    color_layer[:, :] = color_rgb
    mask_bool = display_mask.astype(bool)
    overlay[mask_bool] = (1 - alpha) * overlay[mask_bool] + alpha * color_layer[mask_bool]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(display_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color_rgb, 1)

    return _ndarray_to_data_uri(overlay)


_QUALITY_SUMMARY = {
    "REJECT": ("Retake required", "badge-reject",
               "Analysis stopped after the quality gate. No grade or referral output is produced for this image."),
    "BORDERLINE": ("Usable with caution", "badge-borderline",
                   "The image passed the gate, but at least one criterion is outside its ideal range. "
                   "Results on lower-quality images are less reliable."),
    "GOOD": ("Quality gate passed", "badge-good",
             "All plausibility and quality criteria are within their thresholds."),
}


def _quality_summary(quality_label: Optional[str]) -> Dict[str, str]:
    title, badge, summary = _QUALITY_SUMMARY.get(
        (quality_label or "").upper(),
        ("Quality assessment unavailable", "badge-borderline", "The quality gate could not run."))
    return {"title": title, "badge_class": badge, "summary": summary}


def _prepare_display(result: dict) -> dict:
    """Prepare pipeline.report.run_full_pipeline() output for template rendering."""
    display: Dict[str, Any] = {
        "stopped_at_phase1": result.get("stopped_at_phase1", False),
        "error": result.get("error"),
        "startup_report": _STARTUP_REPORT,
    }

    # ---- Phase 1 ----
    p1 = result.get("phase1") or {}
    q_label = p1.get("quality_label")
    q_index = p1.get("quality_score")
    display["phase1"] = {
        "available": q_label is not None,
        "quality_label": q_label,
        "heuristic_index": f"{q_index:.2f}" if q_index is not None else None,
        "is_plausible_fundus": p1.get("is_plausible_fundus", True),
        "criteria": p1.get("criteria") or [],
        "reasons": p1.get("reasons") or [],
        "retake_guidance": p1.get("retake_guidance") or [],
        "model_name": p1.get("model_name", "unknown"),
        "preprocessed_image": _ndarray_to_data_uri(p1.get("preprocessed_image")),
        "summary": _quality_summary(q_label),
    }

    # ---- Phase 2 (each lesion type gets its own card/image — never merged) ----
    p2 = result.get("phase2") or {}
    base_image = (result.get("phase1") or {}).get("preprocessed_image")

    display["phase2"] = {
        "vessel_overlay": _ndarray_to_data_uri(p2.get("vessel_overlay")),
        "vessel_available": p2.get("vessel_mask") is not None,
        "he_mask_img": _lesion_class_overlay(base_image, p2.get("he_mask"), _LESION_COLORS["HE"]),
        "ex_mask_img": _lesion_class_overlay(base_image, p2.get("ex_mask"), _LESION_COLORS["EX"]),
        "se_mask_img": _lesion_class_overlay(base_image, p2.get("se_mask"), _LESION_COLORS["SE"]),
        "lesion_overlay": _ndarray_to_data_uri(p2.get("lesion_overlay")),
        "lesion_available": p2.get("he_mask") is not None,
        "ma_overlay": _ndarray_to_data_uri(p2.get("ma_overlay")),
        "ma_available": p2.get("ma_overlay") is not None,
        "ma_count": p2.get("ma_count", 0),
        "ma_threshold": _MA_OPERATING_POINT,
        "he_presence": p2.get("he_presence", False),
        "he_pixel_count": int((p2.get("he_mask") > 0).sum()) if p2.get("he_mask") is not None else None,
        "ex_area": f"{p2['ex_area']:.4f}" if p2.get("ex_area") is not None else "N/A",
        "ex_pixel_count": int((p2.get("ex_mask") > 0).sum()) if p2.get("ex_mask") is not None else None,
        "se_pixel_count": int((p2.get("se_mask") > 0).sum()) if p2.get("se_mask") is not None else None,
        # Neovascularization is out of the trained scope for this build (FGADR-only per
        # the project spec, FGADR not downloaded) — always report unavailable, never fabricate.
        "nv_available": False,
    }

    # ---- Phase 3 ----
    p3 = result.get("phase3") or {}
    sc = p3.get("severity_class")
    cal_probs = p3.get("calibrated_probabilities")
    display["phase3"] = {
        "available": sc is not None,
        "severity_class": sc,
        "severity_label": ICDR_LABELS.get(sc) if sc is not None else None,
        "probabilities": p3.get("probabilities"),
        "probabilities_pct": (
            [round(float(p) * 100, 1) for p in p3["probabilities"]] if p3.get("probabilities") else None
        ),
        "calibrated_probabilities": cal_probs,
        "calibrated_probabilities_pct": (
            [round(float(p) * 100, 1) for p in cal_probs] if cal_probs else None
        ),
        "confidence": (f"{p3['confidence']:.1%}" if p3.get("confidence") is not None else None),
        "referable_decision": p3.get("referable_decision"),
        "grade_alone_decision": p3.get("grade_alone_decision"),
        "decisions_agree": (
            p3.get("referable_decision") == p3.get("grade_alone_decision")
            if p3.get("referable_decision") is not None else None
        ),
        "referral_trigger": p3.get("referral_trigger"),
        "threshold_applied": p3.get("threshold_applied"),
        "referable_probability": (
            f"{p3['referable_probability']:.3f}" if p3.get("referable_probability") is not None else None
        ),
        "reason": p3.get("reason"),
        "model_name": p3.get("model_name"),
        "model_version": p3.get("model_version"),
        "calibration_temperature": p3.get("calibration_temperature"),
        "calibration_fitted": p3.get("calibration_fitted"),
    }

    # ---- Phase 4 ----
    p4 = result.get("phase4") or {}
    display["phase4"] = {
        "available": p4.get("heatmap_overlay") is not None,
        "label": p4.get("label", "model attention"),
        "heatmap_overlay": _ndarray_to_data_uri(p4.get("heatmap_overlay")),
        "cam_mode": p4.get("cam_mode"),
        "is_class_specific": p4.get("is_class_specific"),
    }

    # ---- Uncertainty (honest — single model per stage, no ensemble anywhere) ----
    display["uncertainty"] = {
        "ensemble_available": False,
        "status": "Single model per stage — no deterministic ensemble trained. "
                  "Confidence above is calibrated probability, not an ensemble-spread uncertainty estimate.",
    }

    # ---- Timings (measured, never estimated) ----
    timings = result.get("timings") or {}
    display["timings"] = {k: round(v * 1000, 1) for k, v in timings.items()}  # ms

    return display


def _validate_image_file(path: str) -> Optional[str]:
    """Return None if ``path`` is a decodable JPG/PNG of at least 50x50 px, else a user-facing message.

    The message never contains the server-side temporary path.
    """
    try:
        with PILImage.open(path) as img:
            img.verify()
        with PILImage.open(path) as img:
            img.load()
            w, h = img.size
    except Exception:
        return "The file could not be read as an image (corrupted, truncated or unsupported format)."
    if w < 50 or h < 50:
        return f"Image resolution too small ({w}x{h} px). Expected a fundus photograph."
    return None


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template(
            "index.html",
            display=None,
            startup_report=_STARTUP_REPORT,
        )

    demo_choice = request.form.get("demo_image")
    file = request.files.get("image")

    temp_path: Optional[str] = None
    suffix = ".jpg"
    original_filename = "unknown"

    try:
        if demo_choice in DEMO_IMAGES and DEMO_IMAGES[demo_choice].is_file():
            source_path = DEMO_IMAGES[demo_choice]
            suffix = source_path.suffix.lower() or ".jpg"
            original_filename = source_path.name
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                shutil.copyfile(source_path, tmp.name)
                temp_path = tmp.name
        else:
            if file is None or file.filename == "":
                return render_template(
                    "index.html",
                    display=None,
                    upload_error="No image file was selected. Please choose a fundus image or click a demo sample.",
                    startup_report=_STARTUP_REPORT,
                )

            if not _allowed(file.filename):
                return render_template(
                    "index.html",
                    display=None,
                    upload_error="Unsupported file format. Please upload a JPG or PNG retinal fundus photograph.",
                    startup_report=_STARTUP_REPORT,
                )

            suffix = Path(file.filename).suffix.lower()
            original_filename = file.filename
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                file.save(tmp.name)
                temp_path = tmp.name

            problem = _validate_image_file(temp_path)
            if problem:
                return render_template(
                    "index.html",
                    display=None,
                    upload_error=f"Invalid image file: {problem}",
                    startup_report=_STARTUP_REPORT,
                )

        with PILImage.open(temp_path) as dims_img:
            original_width, original_height = dims_img.size

        # ---- Run the full four-phase pipeline ----
        result = run_full_pipeline(temp_path)
        display = _prepare_display(result)
        display["intake"] = {
            "is_demo": demo_choice in DEMO_IMAGES,
            "filename": original_filename,
            "width": original_width,
            "height": original_height,
        }

        with open(temp_path, "rb") as f:
            ext_mime = "jpeg" if suffix in (".jpg", ".jpeg") else "png"
            orig_b64 = base64.b64encode(f.read()).decode("ascii")
            display["original_image"] = f"data:image/{ext_mime};base64,{orig_b64}"

        return render_template("index.html", display=display, startup_report=_STARTUP_REPORT)

    except Exception as exc:
        logger.exception("Error running pipeline")
        return render_template(
            "index.html",
            display=None,
            upload_error=("The analysis failed with an internal error "
                          f"({type(exc).__name__}). See the server console for details."),
            startup_report=_STARTUP_REPORT,
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Programmatic JSON API endpoints
# ---------------------------------------------------------------------------

@app.route("/api/grade", methods=["POST"])
def api_grade():
    """
    POST /api/grade — run the full pipeline on an uploaded image.

    Request: multipart/form-data with the image file in the field "image" (JPG or PNG).
    Server-side file paths (the former JSON {"image_path": ...} mode) are NOT
    accepted: the API never reads files chosen by the client from the server's disk.
    """
    if request.is_json or "image" not in request.files:
        return jsonify({
            "status": "error",
            "error": "Upload the image as multipart/form-data in the field 'image'. "
                     "Server file paths are not accepted.",
        }), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"status": "error", "error": "No 'image' file provided in request."}), 400
    if not _allowed(file.filename):
        return jsonify({"status": "error", "error": "Invalid file type. Expected JPG or PNG."}), 400

    temp_path: Optional[str] = None
    try:
        suffix = Path(file.filename).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            file.save(tmp.name)
            temp_path = tmp.name

        problem = _validate_image_file(temp_path)
        if problem:
            return jsonify({"status": "error", "error": problem}), 400

        result = run_full_pipeline(temp_path)
        p1, p3, p4 = result.get("phase1") or {}, result.get("phase3") or {}, result.get("phase4") or {}
        p2 = result.get("phase2") or {}

        response_payload = {
            "status": "success",
            "stopped_at_phase1": result.get("stopped_at_phase1", False),
            "error": result.get("error"),
            "quality": {
                "label": p1.get("quality_label"),
                "is_plausible_fundus": p1.get("is_plausible_fundus"),
                "heuristic_index": p1.get("quality_score"),
                "reasons": p1.get("reasons"),
                "retake_guidance": p1.get("retake_guidance"),
            },
            "grading": {
                "severity_class": p3.get("severity_class"),
                "severity_label": ICDR_LABELS.get(p3.get("severity_class")),
                "raw_probabilities": p3.get("probabilities"),
                "calibrated_probabilities": p3.get("calibrated_probabilities"),
                "referable_decision": p3.get("referable_decision"),
                "grade_alone_decision": p3.get("grade_alone_decision"),
                "referral_rule": p3.get("referral_rule"),
                "referral_trigger": p3.get("referral_trigger"),
            },
            "lesions_estimated": {
                "ma_count": p2.get("ma_count") if not result.get("stopped_at_phase1") else None,
                "he_presence": p2.get("he_presence") if not result.get("stopped_at_phase1") else None,
                "ex_area": p2.get("ex_area") if not result.get("stopped_at_phase1") else None,
            },
            "explainability": {
                "label": p4.get("label"),
                "method": "CAM (class activation mapping)",
                "cam_mode": p4.get("cam_mode"),
            },
            "disclaimer": "Research prototype output. Not clinically validated; not a diagnosis or clinical recommendation.",
        }
        return jsonify(response_payload), 200

    except Exception as exc:
        logger.exception("API grade endpoint error")
        return jsonify({"status": "error", "error": f"Internal error ({type(exc).__name__})."}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


@app.route("/api/status", methods=["GET"])
def api_status():
    """GET /api/status — Check server and per-model readiness."""
    return jsonify({
        "status": "operational",
        "startup_report": _STARTUP_REPORT,
    })


if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  NETRA-DR v1.0 research prototype (not for clinical use)")
    print("  Open in your browser:  http://127.0.0.1:5000")
    print("  Stop with Ctrl+C")
    print("=" * 65 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
