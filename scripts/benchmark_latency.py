"""
scripts/benchmark_latency.py — per-image latency and output fingerprints for one checkout.

Usage (run once per checkout, each in a fresh process, same machine):
    python scripts/benchmark_latency.py <repo_dir> <out.json> <image> [<image> ...]

Each image is processed 4 times in order. Round 1 is the "cold" pass (the first
image also pays ONNX session creation); rounds 2-4 are "warm". Round 1 also
records SHA-256 fingerprints of the vessel and lesion masks and the calibrated
probabilities, so two checkouts can be compared for identical model outputs.
The process changes directory into <repo_dir> because pre-v1.0 code resolved
model paths relative to the working directory.
"""
import sys, os, time, json, hashlib
repo, out, imgs = sys.argv[1], sys.argv[2], sys.argv[3:]
os.chdir(repo); sys.path.insert(0, repo)
import numpy as np
t_imp=time.perf_counter()
from pipeline.report import run_full_pipeline
res = {"import_s": time.perf_counter()-t_imp, "images": {}}
def h(a): return None if a is None else hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
for rnd in range(4):
    for p in imgs:
        t=time.perf_counter(); r=run_full_pipeline(p); dt=time.perf_counter()-t
        e=res["images"].setdefault(os.path.basename(p), {"times": [], "stage_timings": []})
        e["times"].append(dt); e["stage_timings"].append(r.get("timings"))
        if rnd==0:
            p2,p3=r["phase2"],r["phase3"]
            e["vessel_mask"]=h(p2.get("vessel_mask")); e["he"]=h(p2.get("he_mask")); e["ex"]=h(p2.get("ex_mask")); e["se"]=h(p2.get("se_mask"))
            e["ma_count"]=p2.get("ma_count"); e["cal"]=p3.get("calibrated_probabilities"); e["grade"]=p3.get("severity_class")
            vo=p2.get("vessel_overlay")
            e["vessel_overlay"]=h(vo); e["vessel_overlay_swapped"]=h(vo[...,::-1]) if vo is not None else None
            e["quality"]=r["phase1"]["quality_label"]
json.dump(res, open(out,"w"), indent=1, default=str)
