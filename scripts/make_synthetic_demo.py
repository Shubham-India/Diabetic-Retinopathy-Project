"""Regenerate data/demo/synthetic_not_fundus_document.png (a synthetic text page used to
demonstrate that non-fundus images are rejected by the quality gate). Deterministic."""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "data" / "demo" / "synthetic_not_fundus_document.png"

page = np.full((800, 600, 3), 235, np.uint8)
for i in range(30):
    cv2.putText(page, f"Synthetic document line {i:02d} - not a fundus image", (20, 25 + i * 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
cv2.imwrite(str(OUT), page)
print(f"Wrote {OUT}")
