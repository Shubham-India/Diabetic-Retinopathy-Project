"""
pipeline/onnx_session.py — small cache of onnxruntime inference sessions.

Creating an ``onnxruntime.InferenceSession`` parses the whole model file, which
takes far longer than running one inference. Earlier versions created a new
session on every call — including once per microaneurysm candidate (several
hundred per image). This module keeps one session per model file and reuses it.

Staleness: the cache key includes the file's size and modification time, so if
a model file is replaced on disk a new session is created. If the file is
missing, ``FileNotFoundError`` is raised (a cached session is never used to
hide a deleted artifact).

Inference always runs on CPU (``CPUExecutionProvider``); no GPU/CUDA is needed.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, Tuple, Union

_CACHE: Dict[Tuple[str, int, int], Any] = {}
_LOCK = threading.Lock()


def get_session(model_path: Union[str, Path]):
    """Return a cached CPU ``InferenceSession`` for ``model_path``."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is not installed. Install the runtime requirements: "
            "pip install -r requirements.txt"
        ) from exc

    path = Path(model_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"ONNX model file not found: {path}")
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)

    with _LOCK:
        session = _CACHE.get(key)
        if session is None:
            # Drop any older session for the same file (it was replaced on disk).
            for old_key in [k for k in _CACHE if k[0] == key[0]]:
                del _CACHE[old_key]
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            _CACHE[key] = session
    return session


def clear_cache() -> None:
    """Forget all cached sessions (used by tests)."""
    with _LOCK:
        _CACHE.clear()
