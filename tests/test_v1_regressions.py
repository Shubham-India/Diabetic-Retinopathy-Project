"""
tests/test_v1_regressions.py — regression tests for the defects fixed in NETRA-DR v1.0.

Each test names the audit item it protects:
  #2  RGB/BGR colour contract of all overlays
  #3  MA operating point read from metadata and applied as P(MA) >= threshold
  #13 ONNX session reuse and stale-cache protection
  #4  non-retinal inputs rejected before grading; criterion-specific retake guidance
  #5  model/config paths independent of the current working directory
  #9  CAM terminology and cam_mode propagation
  plus missing/corrupted artifact handling.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "sample_fundus.jpg"
sys.path.insert(0, str(ROOT))

from pipeline import onnx_session, structure  # noqa: E402
from pipeline.contract import ModelContractError  # noqa: E402
from pipeline.preprocessing import preprocess  # noqa: E402
from pipeline.quality import run_quality_gate  # noqa: E402
from pipeline.report import run_full_pipeline  # noqa: E402


# ---------------------------------------------------------------------------
# #2 Colour contract — synthetic image with very different R and B channels
# ---------------------------------------------------------------------------

def _reddish_image(h=64, w=64):
    """float32 RGB image in [0,1]: R=0.8, G=0.2, B=0.04 (a fundus-like orange-red)."""
    img = np.zeros((h, w, 3), np.float32)
    img[..., 0], img[..., 1], img[..., 2] = 0.8, 0.2, 0.04
    return img


def _mask(h=64, w=64, rows=slice(10, 20), cols=slice(10, 20)):
    m = np.zeros((h, w), np.uint8)
    m[rows, cols] = 255
    return m


def test_vessel_overlay_is_rgb():
    img = _reddish_image()
    out = structure._draw_vessel_overlay(img, _mask())
    bg, fg = out[40, 40], out[15, 15]
    assert bg[0] > bg[2], "background must keep RGB order (red > blue), not be BGR-swapped"
    assert tuple(bg) == (204, 51, 10)
    assert fg[1] > bg[1], "vessel pixels are blended towards green"


def test_lesion_overlay_semantic_colours():
    img = _reddish_image()
    empty = np.zeros((64, 64), np.uint8)
    he = structure._draw_lesion_overlay(img, _mask(), empty, empty)[15, 15]
    se = structure._draw_lesion_overlay(img, empty, empty, _mask())[15, 15]
    ex = structure._draw_lesion_overlay(img, empty, _mask(), empty)[15, 15]
    bg = structure._draw_lesion_overlay(img, empty, empty, empty)[40, 40]
    assert tuple(bg) == (204, 51, 10)
    assert he[0] >= bg[0] and he[2] <= bg[2], "HE must be drawn red"
    assert se[2] > bg[2] + 50, "SE must be drawn blue"
    assert ex[1] > bg[1] + 50 and ex[0] >= bg[0] - 1, "EX must be drawn yellow (R and G high)"


def test_ma_overlay_is_red_on_rgb_background():
    img = _reddish_image(100, 100)
    out = structure._draw_ma_overlay(img, [(50, 50)], dot_radius=5)
    assert tuple(out[0, 0]) == (204, 51, 10)
    ring = out[50, 55]                      # a pixel on the circle
    assert tuple(ring) == structure.MA_COLOR_RGB


def test_web_rendering_preserves_channel_order():
    from app.app import _lesion_class_overlay, _ndarray_to_data_uri
    img = _reddish_image()
    uri = _ndarray_to_data_uri(structure._draw_vessel_overlay(img, np.zeros((64, 64), np.uint8)))
    decoded = np.array(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB"))
    assert tuple(decoded[5, 5]) == (204, 51, 10)
    he_uri = _lesion_class_overlay(img, _mask(), structure.LESION_COLORS_RGB["HE"])
    he = np.array(Image.open(io.BytesIO(base64.b64decode(he_uri.split(",", 1)[1]))).convert("RGB"))
    assert he[15, 15, 0] > 200 and he[15, 15, 2] < 20


def test_overlay_fix_does_not_change_masks_or_counts():
    """Visualisation-only change: masks equal direct thresholding of the raw model output."""
    pre = preprocess(FIXTURE)
    out = structure.run_lesion_segmentation(pre)
    contract = json.loads((ROOT / "models/lesion_seg/metadata.json").read_text())
    raw = structure._run_onnx_inference(str(ROOT / "models/lesion_seg/lesion_model.onnx"),
                                        structure._prepare_segmentation_input(pre, contract))[0]
    for idx, key in enumerate(["he_mask", "ex_mask", "se_mask"]):
        expected = (raw[idx] >= contract["threshold"]).astype(np.uint8) * 255
        assert np.array_equal(out[key], expected)
    assert out["ex_area"] == pytest.approx(float((expected := out["ex_mask"] > 0).sum()) / expected.size)


# ---------------------------------------------------------------------------
# #3 MA operating point
# ---------------------------------------------------------------------------

def _ma_model_dir(tmp_path, threshold):
    d = tmp_path / "ma"
    d.mkdir()
    meta = json.loads((ROOT / "models/ma_detector/metadata.json").read_text())
    if threshold is None:
        meta.pop("threshold")
    else:
        meta["threshold"] = threshold
    (d / "metadata.json").write_text(json.dumps(meta))
    shutil.copy(ROOT / "models/ma_detector/ma_fp_reducer.onnx", d / "ma_fp_reducer.onnx")
    return d


def test_ma_threshold_boundary(tmp_path):
    d = _ma_model_dir(tmp_path, 0.9)
    pre = _reddish_image(200, 200)
    cands = [(50, 50), (60, 60), (70, 70)]
    probs = iter([0.9, 0.8999, 0.95])        # at, just below, above
    with patch.object(structure, "_extract_candidates_tophat", return_value=cands), \
         patch.object(structure, "_run_onnx_inference",
                      side_effect=lambda *_a, **_k: np.array([[1 - (p := next(probs)), p]], np.float64)):
        out = structure.run_ma_detection(pre, model_dir=d)
    assert out["ma_count"] == 2              # P >= 0.9 kept, 0.8999 dropped


def test_ma_contract_without_threshold_is_an_error(tmp_path):
    d = _ma_model_dir(tmp_path, None)
    with pytest.raises(ModelContractError):
        structure.run_ma_detection(_reddish_image(200, 200), model_dir=d)


def test_shipped_ma_threshold_is_the_documented_froc_point():
    meta = json.loads((ROOT / "models/ma_detector/metadata.json").read_text())
    froc = meta["eval_metrics"]["froc"]["sens_at_1_fp_per_image"]
    assert meta["threshold"] == froc["threshold"] == meta["operating_point"]["threshold"]


# ---------------------------------------------------------------------------
# #13 ONNX session reuse
# ---------------------------------------------------------------------------

class _CountingSessions:
    def __init__(self):
        import onnxruntime as ort
        self.real = ort.InferenceSession
        self.paths = []

    def __call__(self, path, *a, **k):
        self.paths.append(Path(path).name)
        return self.real(path, *a, **k)


def test_ma_detection_builds_at_most_one_session():
    onnx_session.clear_cache()
    counter = _CountingSessions()
    with patch("onnxruntime.InferenceSession", side_effect=counter):
        structure.run_ma_detection(preprocess(FIXTURE))
    assert counter.paths.count("ma_fp_reducer.onnx") == 1


def test_full_pipeline_reuses_sessions():
    onnx_session.clear_cache()
    counter = _CountingSessions()
    with patch("onnxruntime.InferenceSession", side_effect=counter):
        run_full_pipeline(FIXTURE)
        first = len(counter.paths)
        run_full_pipeline(FIXTURE)
    assert first == 4                         # vessel, lesion, MA, grading (CAM reuses grading)
    assert len(counter.paths) == first        # second request creates no new session


def test_replaced_or_deleted_model_is_not_served_from_cache(tmp_path):
    src = ROOT / "models/ma_detector/ma_fp_reducer.onnx"
    f = tmp_path / "m.onnx"
    shutil.copy(src, f)
    s1 = onnx_session.get_session(f)
    assert onnx_session.get_session(f) is s1
    os.utime(f, ns=(f.stat().st_atime_ns, f.stat().st_mtime_ns + 10**9))   # file "replaced"
    assert onnx_session.get_session(f) is not s1
    f.unlink()
    with pytest.raises(FileNotFoundError):
        onnx_session.get_session(f)


# ---------------------------------------------------------------------------
# #4 Plausibility gate and retake guidance
# ---------------------------------------------------------------------------

def _save(tmp_path, name, arr):
    p = tmp_path / f"{name}.png"
    Image.fromarray(arr).save(p)
    return p


def _non_retinal_images():
    rng = np.random.default_rng(1234)
    page = np.full((400, 300, 3), 235, np.uint8)
    for i in range(14):
        cv2.putText(page, "text line %d" % i, (10, 20 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1)
    return {
        "noise": rng.integers(0, 256, (300, 300, 3), dtype=np.uint8),
        "checkerboard": (np.indices((300, 300)).sum(0) // 20 % 2 * 200 + 30).astype(np.uint8)[..., None].repeat(3, 2),
        "text": page,
        "black": np.zeros((200, 200, 3), np.uint8),
        "white": np.full((200, 200, 3), 255, np.uint8),
        "gray": np.full((200, 200, 3), 128, np.uint8),
    }


@pytest.mark.parametrize("name", list(_non_retinal_images()))
def test_non_retinal_inputs_rejected(tmp_path, name):
    q = run_quality_gate(_save(tmp_path, name, _non_retinal_images()[name]))
    assert q["quality_label"] == "REJECT"


def test_non_retinal_input_never_reaches_grading(tmp_path):
    p = _save(tmp_path, "noise", _non_retinal_images()["noise"])
    r = run_full_pipeline(p)
    assert r["stopped_at_phase1"] is True
    assert r["phase1"]["is_plausible_fundus"] is False
    assert r["phase3"]["severity_class"] is None
    assert r["phase3"]["referable_decision"] is None
    assert "grading" not in r["timings"]


def test_retake_guidance_is_criterion_specific(tmp_path):
    blurred = cv2.GaussianBlur(np.array(Image.open(FIXTURE).convert("RGB")), (0, 0), 6)
    q_blur = run_quality_gate(_save(tmp_path, "blur", blurred))
    q_noise = run_quality_gate(_save(tmp_path, "noise", _non_retinal_images()["noise"]))
    assert q_blur["quality_label"] == "REJECT" and q_blur["is_plausible_fundus"] is True
    assert any("out of focus" in g for g in q_blur["retake_guidance"])
    assert not any("colour fundus" in g for g in q_blur["retake_guidance"])
    assert any("colour fundus" in g for g in q_noise["retake_guidance"])


def test_quality_output_has_no_fabricated_probabilities():
    q = run_quality_gate(FIXTURE)
    assert "probabilities" not in q
    assert {c["status"] for c in q["criteria"]} <= {"PASS", "BORDERLINE", "FAIL"}
    assert all({"measured", "rule", "name"} <= set(c) for c in q["criteria"])


def test_valid_fundus_still_accepted():
    assert run_quality_gate(FIXTURE)["quality_label"] in ("GOOD", "BORDERLINE")


# ---------------------------------------------------------------------------
# #5 Working-directory independence (including a path with spaces)
# ---------------------------------------------------------------------------

def test_runs_from_other_directory_with_spaces(tmp_path):
    workdir = tmp_path / "dir with spaces"
    workdir.mkdir()
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from pipeline.startup_check import run_startup_check\n"
        "from pipeline.report import run_full_pipeline\n"
        "rep = run_startup_check(verbose=False)\n"
        "r = run_full_pipeline(%r)\n"
        "print(rep['all_ready'], r['error'], r['phase3']['severity_class'] is not None)\n"
    ) % (str(ROOT), str(FIXTURE))
    out = subprocess.run([sys.executable, "-c", code], cwd=workdir, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "True None True"


# ---------------------------------------------------------------------------
# Missing / corrupted artifacts
# ---------------------------------------------------------------------------

def test_corrupted_onnx_reports_error_not_result(tmp_path):
    d = tmp_path / "grading"
    d.mkdir()
    shutil.copy(ROOT / "models/grading/metadata.json", d / "metadata.json")
    (d / "grading_model.onnx").write_bytes(b"this is not an onnx model")
    r = run_full_pipeline(FIXTURE, grading_model_dir=d)
    assert r["phase3"]["severity_class"] is None
    assert r["phase4"]["heatmap_overlay"] is None
    assert "Phase 3 error" in r["error"]


def test_missing_model_directory_reports_unavailable(tmp_path):
    r = run_full_pipeline(FIXTURE, vessel_model_dir=tmp_path / "nope")
    assert r["phase2"]["vessel_mask"] is None
    assert "vessel segmentation error" in r["error"]


def test_corrupted_metadata_is_a_contract_error(tmp_path):
    from pipeline.contract import load_contract
    (tmp_path / "metadata.json").write_text("{not json")
    with pytest.raises(ModelContractError):
        load_contract(tmp_path, "segmentation")


# ---------------------------------------------------------------------------
# #9 CAM terminology and mode propagation
# ---------------------------------------------------------------------------

def test_cam_mode_reaches_report():
    r = run_full_pipeline(FIXTURE)
    assert r["phase4"]["cam_mode"] == "cam_fc_weighted"
    assert r["phase4"]["is_class_specific"] is True
    assert r["phase4"]["label"] == "model attention"


@pytest.mark.parametrize("rel", ["app/templates/index.html", "app/app.py", "pipeline/report.py",
                                 "pipeline/startup_check.py", "README.md"])
def test_no_grad_cam_claim_in_active_files(rel):
    text = (ROOT / rel).read_text(encoding="utf-8")
    for line in text.splitlines():
        if "Grad-CAM" in line:
            assert "not" in line.lower(), f"{rel}: '{line.strip()}' presents the method as Grad-CAM"
