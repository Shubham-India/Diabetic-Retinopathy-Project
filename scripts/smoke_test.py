"""
scripts/smoke_test.py — post-install check for NETRA-DR v1.0. Exits non-zero on any failure.

    python scripts/smoke_test.py           full check (about 10-20 s on a laptop CPU)
    python scripts/smoke_test.py --quick   imports + artifact presence + SHA-256 only

Full check:
  1. runtime imports (numpy, cv2, PIL, onnxruntime, flask)
  2. every inference artifact present with the released SHA-256
  3. each ONNX model loads on the CPU provider and runs on a dummy input
  4. Flask app starts (test client) and serves the index page
  5. one real inference on a bundled IDRiD demo image through /api/grade
  6. the bundled non-fundus image is rejected before grading
Works from any working directory.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

ARTIFACTS = {
    "models/grading/grading_model.onnx": "2321f34c75cf33ed8738c0cf9a5e469cfebecede5369f767871fcd04bdcd6a7a",
    "models/grading/gradcam_fc_weights.npy": "9fbfa0fd5677d3f5e59067c58daca0a5a104f26e10189a246281e3ae3646bbc5",
    "models/lesion_seg/lesion_model.onnx": "90ece72413848bac78b8a8797a23ef336f86b7a3859d59cea59b9aebe4697003",
    "models/ma_detector/ma_fp_reducer.onnx": "6482eb3226e9f4c243d407ae3428f536d21cd27b45805b2d5c009ddfeeb4537b",
    "models/vessel_seg/vessel_model.onnx": "c9257fa9d49602f0ff1f7770075db9068d2633c2e576eaf5e0ba92275d8074da",
}
CONFIGS = ["models/grading/metadata.json", "models/lesion_seg/metadata.json",
           "models/ma_detector/metadata.json", "models/vessel_seg/metadata.json",
           "models/quality/metadata.json", "models/quality/iqa_thresholds.json",
           "configs/preprocessing.json", "configs/calibration.json", "configs/decision_rule.json"]
DEMO_FUNDUS = ROOT / "data/demo/idrid_test_008_grade2.jpg"
DEMO_NOT_FUNDUS = ROOT / "data/demo/synthetic_not_fundus_document.png"

_failures: list = []


def check(name: str, fn) -> None:
    t = time.perf_counter()
    try:
        detail = fn()
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else "") + f"  [{time.perf_counter() - t:.1f}s]")
    except Exception as exc:  # noqa: BLE001 - report every failure, keep going
        _failures.append(name)
        print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def t_imports():
    import cv2, flask, numpy, onnxruntime, PIL  # noqa: E401,F401
    return f"numpy {numpy.__version__}, opencv {cv2.__version__}, onnxruntime {onnxruntime.__version__}"


def t_artifacts():
    for rel, digest in ARTIFACTS.items():
        p = ROOT / rel
        if not p.is_file():
            raise FileNotFoundError(rel)
        if _sha256(p) != digest:
            raise ValueError(f"{rel}: SHA-256 differs from the v1.0 release value")
    for rel in CONFIGS:
        if not (ROOT / rel).is_file():
            raise FileNotFoundError(rel)
    return f"{len(ARTIFACTS)} artifacts, {len(CONFIGS)} configs"


def t_onnx():
    import numpy as np
    from pipeline.onnx_session import get_session
    for rel in ARTIFACTS:
        if not rel.endswith(".onnx"):
            continue
        s = get_session(ROOT / rel)
        inp = s.get_inputs()[0]
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        s.run(None, {inp.name: np.zeros(shape, np.float32)})
    return "4 models ran on CPUExecutionProvider"


def _client():
    from app.app import app
    app.config["TESTING"] = True
    return app.test_client()


def t_app():
    r = _client().get("/")
    if r.status_code != 200 or b"NETRA-DR" not in r.data:
        raise RuntimeError(f"index returned HTTP {r.status_code}")
    return "GET / -> 200"


def _post(path: Path):
    with open(path, "rb") as fh:
        r = _client().post("/api/grade", data={"image": (fh, path.name)}, content_type="multipart/form-data")
    return r.status_code, r.get_json()


def t_inference():
    code, j = _post(DEMO_FUNDUS)
    if code != 200 or j.get("stopped_at_phase1"):
        raise RuntimeError(f"HTTP {code}: {j}")
    g = j["grading"]
    if g.get("severity_class") is None or g.get("referable_decision") not in ("REFER", "NO REFER"):
        raise RuntimeError(f"no grading output: {g}")
    return f"grade {g['severity_class']}, {g['referable_decision']}, quality {j['quality']['label']}"


def t_rejection():
    code, j = _post(DEMO_NOT_FUNDUS)
    if code != 200 or not j.get("stopped_at_phase1") or j["quality"]["label"] != "REJECT":
        raise RuntimeError(f"non-fundus image was not rejected: HTTP {code}")
    return "REJECT, grading not run"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="imports and artifact checksums only")
    quick = ap.parse_args().quick
    print(f"NETRA-DR v1.0 smoke test ({'quick' if quick else 'full'}) — Python {sys.version.split()[0]}")
    check("runtime imports", t_imports)
    check("artifacts present, SHA-256 match", t_artifacts)
    if not quick:
        check("ONNX models execute on CPU", t_onnx)
        check("web app starts", t_app)
        check("real inference via /api/grade", t_inference)
        check("non-fundus image rejected", t_rejection)
    if _failures:
        print(f"SMOKE TEST FAILED: {len(_failures)} check(s): {', '.join(_failures)}")
        return 1
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
